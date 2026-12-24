"""RBF kernel in which columns are multiplied by the square root of their ridge weights."""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import all_scores, urgency_score

NAME = "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the RBF kernel on unweighted columns, on every fold. (A check inside the
experiment with full ridge weights already pointed this way on these rows, so the check that counts is the one on new samples of rows.)
Why: with full ridge weights, earlier inpatient visits and discharge disposition make up half of the distance and the other columns are almost
ignored; with no weights, irrelevant columns hide the relevant ones. The square root lies in between: it favours relevant columns and keeps
the others.
Wrong if: the urgency score is lower on every fold. The reason is wrong if the gain over unweighted columns disappears on two other random samples of
20,000 rows, or if the score does not peak at a middle strength of weighting when the power of the weights goes from 0 to 1."""
COMPARE_TO = ["kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
              "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
LECTURES = [2, 5, 6]
MEMORY_GB = 6
GPU = True

ROWS = 20_000
WEIGHT_PENALTY = 100.0    # won in all 5 folds of the ridge reference
# sigma^2 as a multiple of the median squared distance between two training rows. If the winner is at an edge,
# the grid is extended in that direction until it is not, or until the limits below.
WIDTHS = [0.125, 0.5, 2.0, 8.0]
PENALTIES = [0.1, 1.0, 10.0, 100.0]
WIDTH_LIMITS, PENALTY_LIMITS = (0.001, 200.0), (0.05, 2000.0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts))


def sample(X, y, seed):
    keep = np.sort(np.random.default_rng(seed).permutation(len(X))[:ROWS])
    return X.iloc[keep], y.iloc[keep]


class Weighted:
    """The encoder, followed by multiplying each column by the size of its ridge weight to some power."""

    def __init__(self, power=0.5):
        self.power = power

    def fit(self, X, y):
        self.encoder = encoder(X).fit(X)
        A = self.encoder.transform(X)
        T = targets(y)
        w = Ridge(alpha=WEIGHT_PENALTY).fit(A, T).coef_ / T.std(axis=0)[:, None]
        self.weights = np.sqrt((w ** 2).sum(axis=0)) ** self.power    # one size per column, over the three classes
        return self

    def transform(self, X):
        return self.encoder.transform(X) * self.weights


def targets(y):
    return np.column_stack([(np.asarray(y) == c).astype(float) for c in CLASSES])


def choose(scores, shares):
    return np.array(CLASSES)[(scores / shares).argmax(axis=1)]


def gpu(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEVICE)


def distances(A, B):
    """Squared distance between every row of A and every row of B."""
    d = A @ B.T
    d.mul_(-2).add_((A * A).sum(1)[:, None]).add_((B * B).sum(1)[None, :])
    return d.clamp_(min=0)


def typical_distance(A):
    rows = torch.as_tensor(np.random.default_rng(SEED).permutation(len(A))[:3000], device=A.device)
    d = distances(A[rows], A[rows])
    i, j = torch.triu_indices(len(d), len(d), 1, device=d.device)
    return d[i, j].median().item()


def solve(D, T, width, penalty):
    """Row weights (K + penalty I)^-1 T, for K = exp(-D / 2 width)."""
    K = torch.exp(D / (-2 * width))
    K.diagonal().add_(penalty)
    L = torch.linalg.cholesky(K)
    del K
    return torch.cholesky_solve(T, L)


def fit(X_train, y_train, power=0.5, seed=SEED):
    X, y = sample(X_train, y_train, seed)
    inner = {}
    splits = inner_splits(X, y)

    def evaluate(cells):
        cells = [c for c in cells if c not in inner]
        found = {c: [] for c in cells}
        for a, b in splits:
            enc = Weighted(power).fit(X.iloc[a], y.iloc[a])
            A, B, T = gpu(enc.transform(X.iloc[a])), gpu(enc.transform(X.iloc[b])), targets(y.iloc[a])
            shares = T.mean(axis=0)
            typical, D, E = typical_distance(A), distances(A, A), distances(B, A)
            for w, p in cells:
                weights = solve(D, gpu(T - shares), w * typical, p)
                s = (torch.exp(E / (-2 * w * typical)) @ weights).cpu().numpy() + shares
                found[w, p].append([urgency_score(y.iloc[b], choose(s, shares)),
                                    roc_auc_score(y.iloc[b] == "<30", s[:, 2])])
            del D, E
        inner.update({c: np.mean(v, axis=0) for c, v in found.items()})

    widths, penalties = list(WIDTHS), list(PENALTIES)
    while True:
        evaluate([(w, p) for w in widths for p in penalties])
        width, penalty = max(inner, key=lambda c: inner[c][0])
        before = len(widths), len(penalties)
        if width == min(widths) and width / 4 >= WIDTH_LIMITS[0]:
            widths.append(width / 4)
        if width == max(widths) and width * 4 <= WIDTH_LIMITS[1]:
            widths.append(width * 4)
        if penalty == min(penalties) and penalty / 10 >= PENALTY_LIMITS[0]:
            penalties.append(penalty / 10)
        if penalty == max(penalties) and penalty * 10 <= PENALTY_LIMITS[1]:
            penalties.append(penalty * 10)
        if before == (len(widths), len(penalties)):
            break
    enc = Weighted(power).fit(X, y)
    A, T = gpu(enc.transform(X)), targets(y)
    shares, typical = T.mean(axis=0), typical_distance(A)
    weights = solve(distances(A, A), gpu(T - shares), width * typical, penalty)
    return {"enc": enc, "A": A.cpu(), "weights": weights.cpu(), "sigma2": width * typical, "typical": typical,
            "shares": shares, "width": width, "penalty": penalty, "inner": inner, "rows": X.index}


def rows_used(model):
    return model["rows"]


def raw(model, X):
    A, B, w = model["A"].to(DEVICE), gpu(model["enc"].transform(X)), model["weights"].to(DEVICE)
    parts = [torch.exp(distances(b, A) / (-2 * model["sigma2"])) @ w for b in B.split(4000)]
    return torch.cat(parts).cpu().numpy() + model["shares"]


def predict(model, X):
    s = raw(model, X)
    return choose(s, model["shares"]), s


def pairs(y, s, shares):
    y, r, out = np.asarray(y), s / shares, {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        out[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], r[keep, a] - r[keep, b])
    return out


def aucs(y, s):
    return [roc_auc_score(np.asarray(y) == c, s[:, i]) for i, c in enumerate(CLASSES)]


def explain(folds):
    saved = {name: load(full) for name, full in zip(("unweighted kernel", "full weights", "ridge"), COMPARE_TO)}
    columns = [f"score {c}" for c in CLASSES]
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()

        def line(scores, shares):
            return [urgency_score(y, choose(scores, shares)), *aucs(y, scores), *pairs(y, scores, shares).values()]

        train = raw(m, f.X_train.loc[m["rows"]])
        t = f.y_train.loc[m["rows"]]
        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30; <30 against NO, <30 against >30, >30 against NO",
                 "width": m["width"], "penalty": m["penalty"],
                 "inner urgency and ROC-AUC <30": {f"width {w}, penalty {p}": v for (w, p), v in sorted(m["inner"].items())},
                 "training: urgency, ROC-AUC NO, >30, <30": [urgency_score(t, choose(train, m["shares"])), *aucs(t, train)],
                 "this model": line(s, m["shares"])}
        for name, table in saved.items():
            found[name] = line(table.loc[f.X_valid.index, columns].to_numpy(), m["shares"])
        # Strength of the weighting, each with its own full model selection. Powers 0 and 1 are the compared experiments.
        for power in (0.25, 0.75):
            k = fit(f.X_train, f.y_train, power)
            found[f"power {power}"] = line(raw(k, f.X_valid), k["shares"])
        # New random samples of training rows: everything is chosen and trained again.
        for seed in (SEED + 101, SEED + 102):
            for power in (0.0, 0.5):
                k = fit(f.X_train, f.y_train, power, seed)
                found[f"sample {seed}, power {power}"] = line(raw(k, f.X_valid), k["shares"])
            X, t = sample(f.X_train, f.y_train, seed)
            enc = encoder(X).fit(X)
            r = Ridge(alpha=WEIGHT_PENALTY).fit(enc.transform(X), targets(t)).predict(enc.transform(f.X_valid))
            found[f"sample {seed}, ridge"] = line(r, targets(t).mean(axis=0))
        out[f"fold {f.number}"] = found
    return out
