"""RBF kernel in which a column counts for the distance as much as it counts for ridge regression."""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import all_scores, urgency_score

NAME = "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the RBF kernel on unweighted columns, on every fold.
Why: an RBF kernel gives every column the same say in who is similar. Most of the one-hot columns say little about
readmission, so the most similar patients are alike in things that do not matter. Multiplying every column by the size of its ridge
weight makes patients similar when they agree on what matters.
Wrong if: the urgency score is lower on every fold. The reason is wrong if the 20 most similar training patients of a real <30
patient do not contain a larger share of <30 patients than with unweighted columns, or if the same ridge weights handed to the wrong
columns (shuffled) work as well."""
COMPARE_TO = ["kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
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


def sample(X, y):
    keep = np.sort(np.random.default_rng(SEED).permutation(len(X))[:ROWS])
    return X.iloc[keep], y.iloc[keep]


class Weighted:
    """The encoder, followed by multiplying each column by the size of its ridge weight."""

    def __init__(self, mode="ridge"):
        self.mode = mode

    def fit(self, X, y):
        self.encoder = encoder(X).fit(X)
        A = self.encoder.transform(X)
        if self.mode == "none":
            self.weights = np.ones(A.shape[1])
            return self
        T = targets(y)
        w = Ridge(alpha=WEIGHT_PENALTY).fit(A, T).coef_ / T.std(axis=0)[:, None]
        self.weights = np.sqrt((w ** 2).sum(axis=0))    # one size per column, over the three classes
        if self.mode == "square root":
            self.weights = np.sqrt(self.weights)
        if self.mode == "shuffled":
            self.weights = np.random.default_rng(SEED).permutation(self.weights)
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


def fit(X_train, y_train, mode="ridge"):
    X, y = sample(X_train, y_train)
    inner = {}
    splits = inner_splits(X, y)

    def evaluate(cells):
        cells = [c for c in cells if c not in inner]
        found = {c: [] for c in cells}
        for a, b in splits:
            enc = Weighted(mode).fit(X.iloc[a], y.iloc[a])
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
    enc = Weighted(mode).fit(X, y)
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


def neighbours(model, X, y_valid, t):
    """Classes of the 20 most similar training patients. This only inspects the kernel; it is not used to predict."""
    A, t = model["A"].to(DEVICE), np.asarray(t)
    d = [torch.topk(distances(b, A), 20, largest=False) for b in gpu(model["enc"].transform(X)).split(4000)]
    near, dist = torch.cat([v.indices for v in d]).cpu().numpy(), torch.cat([v.values for v in d]).cpu().numpy()
    share = {c: (t[near] == c).mean(axis=1) for c in CLASSES}
    return {"share of <30 near real <30, >30, NO": [share["<30"][y_valid == c].mean() for c in ("<30", ">30", "NO")],
            "share of >30 near real >30, NO": [share[">30"][y_valid == c].mean() for c in (">30", "NO")],
            "median distance to them / median distance": np.median(dist) / model["typical"]}


def explain(folds):
    plain_rbf, linear_all = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    columns = [f"score {c}" for c in CLASSES]
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        X, t = f.X_train.loc[m["rows"]], f.y_train.loc[m["rows"]]
        train = raw(m, X)
        linear = linear_all.loc[f.X_valid.index, columns].to_numpy()
        rbf = plain_rbf.loc[f.X_valid.index, columns].to_numpy()
        found = {"width": m["width"], "penalty": m["penalty"],
                 "inner urgency and ROC-AUC <30": {f"width {w}, penalty {p}": v for (w, p), v in sorted(m["inner"].items())}}
        found["training: urgency, ROC-AUC NO, >30, <30"] = [urgency_score(t, choose(train, m["shares"])), *aucs(t, train)]
        for name, scores in (("this model", s), ("unweighted kernel", rbf), ("ridge", linear)):
            found[f"{name}: ROC-AUC NO, >30, <30"] = aucs(y, scores)
            found[f"{name}: ROC-AUC by pair"] = pairs(y, scores, m["shares"])
        found["average with ridge: urgency, ROC-AUC NO, >30, <30"] = [
            urgency_score(y, choose((linear + s) / 2, m["shares"])), *aucs(y, (linear + s) / 2)]
        found["rank correlation of <30 scores with ridge, with unweighted kernel"] = [
            spearmanr(linear[:, 2], s[:, 2])[0], spearmanr(rbf[:, 2], s[:, 2])[0]]

        w = m["enc"].weights
        names, order = m["enc"].encoder.get_feature_names_out(), np.argsort(-w)
        found["largest weights"] = {names[i]: w[i] for i in order[:20]}
        # Share of the average squared distance that comes from each original column, weighted and unweighted.
        for name, z in (("weighted", m["enc"].transform(X)), ("unweighted", m["enc"].encoder.transform(X))):
            parts = {}
            for n, v in zip(names, z.var(axis=0)):
                original = n.split("__", 1)[1]
                original = next(c for c in sorted(X, key=len, reverse=True) if original.startswith(c))
                parts[original] = parts.get(original, 0) + v / z.var(axis=0).sum()
            found[f"share of the distance, {name}"] = dict(sorted(parts.items(), key=lambda p: -p[1])[:10])

        # Other ways to weight, each with its own full model selection.
        found["neighbours, this model"] = neighbours(m, f.X_valid, y, t)
        found["base share of <30, >30 in training"] = m["shares"][[2, 1]]
        for mode in ("none", "shuffled", "square root"):
            k = fit(f.X_train, f.y_train, mode)
            r = raw(k, f.X_valid)
            found[f"weights {mode}: width, penalty"] = [k["width"], k["penalty"]]
            found[f"weights {mode}: urgency, ROC-AUC NO, >30, <30"] = [urgency_score(y, choose(r, k["shares"])), *aucs(y, r)]
            found[f"neighbours, weights {mode}"] = neighbours(k, f.X_valid, y, t)
        out[f"fold {f.number}"] = found
    return out
