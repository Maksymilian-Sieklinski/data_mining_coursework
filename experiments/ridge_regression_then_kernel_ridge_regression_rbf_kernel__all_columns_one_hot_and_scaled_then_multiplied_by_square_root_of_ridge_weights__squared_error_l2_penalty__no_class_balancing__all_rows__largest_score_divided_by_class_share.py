"""The weighted RBF kernel on all training rows. The kernel matrix (about 73,000 x 73,000) is never stored: the equations
(K + penalty I) alpha = y are solved by conjugate gradients, which only need products of K with a vector."""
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

NAME = "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: the urgency score is higher than that of ridge regression on all rows, on every fold.
Why: (a) the kernel's advantage on 20,000 rows came from combinations of columns that a sum cannot express, and these do not go away with
more rows; (b) combinations are rarer than single values, so the kernel should gain at least as much from the extra rows as ridge.
Wrong if: the urgency score is lower on every fold. Part (a) is wrong if ridge with a separate weight for each value of the number columns ranks >30
as well as the kernel does. Part (b) is wrong if ROC-AUC of >30 rises less for the kernel than for ridge between 20,000 rows and all."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
USES = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5, 6]
MEMORY_GB = 8
GPU = True

WEIGHT_PENALTY = 100.0    # won in all 5 folds of the ridge reference
# sigma^2 as a multiple of the median squared distance between two training rows. If the winner is at an edge,
# the grid is extended in that direction until it is not, or until the limits below.
WIDTHS = [0.125, 0.5, 2.0]
PENALTIES = [1.0, 3.0, 10.0, 30.0, 100.0]
WIDTH_LIMITS, PENALTY_LIMITS = (0.03, 40.0), (0.3, 1000.0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts))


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


def times(A, widths, P, B=None):
    """exp(-D(B, A) / 2 width) @ P[width] for several widths, in blocks, so that the matrix is never stored."""
    B = A if B is None else B
    out = {w: [] for w in widths}
    for b in B.split(2000):
        D = distances(b, A)
        for w in widths:
            out[w].append(torch.exp(D / (-2 * w)) @ P[w])
    return {w: torch.cat(v) for w, v in out.items()}


def solve(A, T, widths, penalties, tolerance, most=400):
    """Row weights for every width and penalty at once. Returns {width: rows x (penalties x 3)}, steps, largest error left."""
    shift = torch.tensor(np.repeat(penalties, T.shape[1]), dtype=torch.float32, device=DEVICE)
    b = T.repeat(1, len(penalties))
    x = {w: torch.zeros_like(b) for w in widths}
    r, p = {w: b.clone() for w in widths}, {w: b.clone() for w in widths}
    rr = {w: (b * b).sum(0) for w in widths}
    start = (b * b).sum(0)
    for step in range(1, most + 1):
        q = times(A, widths, p)
        for w in widths:
            q[w] += p[w] * shift
            a = rr[w] / (p[w] * q[w]).sum(0).clamp(min=1e-30)
            x[w] += a * p[w]
            r[w] -= a * q[w]
            new = (r[w] * r[w]).sum(0)
            p[w] = r[w] + new / rr[w].clamp(min=1e-30) * p[w]
            rr[w] = new
        left = max((v / start).sqrt().max().item() for v in rr.values())
        if left < tolerance:
            break
    return x, step, left


def fit(X_train, y_train, power=0.5):
    X, y = X_train, y_train
    # One inner split instead of five: each solution on all rows takes minutes.
    a, b = inner_splits(X, y)[0]
    enc = Weighted(power).fit(X.iloc[a], y.iloc[a])
    A, V, T = gpu(enc.transform(X.iloc[a])), gpu(enc.transform(X.iloc[b])), targets(y.iloc[a])
    shares, typical = T.mean(axis=0), typical_distance(A)
    inner, steps = {}, []

    def evaluate(widths, penalties):
        real = [w * typical for w in widths]
        x, step, left = solve(A, gpu(T - shares), real, penalties, 2e-3)
        steps.append([step, left])
        s = times(A, real, x, V)
        for w, k in zip(widths, real):
            for i, p in enumerate(penalties):
                z = s[k][:, 3 * i:3 * i + 3].cpu().numpy() + shares
                inner[w, p] = [urgency_score(y.iloc[b], choose(z, shares)), *aucs(y.iloc[b], z)]

    widths, penalties = list(WIDTHS), list(PENALTIES)
    evaluate(widths, penalties)
    while True:
        width, penalty = max(inner, key=lambda c: inner[c][0])
        if width == min(widths) and width / 4 >= WIDTH_LIMITS[0]:
            widths.append(width / 4)
            evaluate([width / 4], penalties)
        elif width == max(widths) and width * 4 <= WIDTH_LIMITS[1]:
            widths.append(width * 4)
            evaluate([width * 4], penalties)
        elif penalty == min(penalties) and penalty / 3 >= PENALTY_LIMITS[0]:
            penalties.append(penalty / 3)
            evaluate(widths, [penalty / 3])
        elif penalty == max(penalties) and penalty * 3 <= PENALTY_LIMITS[1]:
            penalties.append(penalty * 3)
            evaluate(widths, [penalty * 3])
        else:
            break
    del A, V
    model = train(X, y, width, penalty, power)
    return {**model, "inner": inner, "inner steps": steps}


def train(X, y, width, penalty, power=0.5):
    enc = Weighted(power).fit(X, y)
    A, T = gpu(enc.transform(X)), targets(y)
    shares, typical = T.mean(axis=0), typical_distance(A)
    x, step, left = solve(A, gpu(T - shares), [width * typical], [penalty], 5e-4)
    return {"enc": enc, "A": A.cpu(), "weights": x[width * typical].cpu(), "sigma2": width * typical, "typical": typical,
            "shares": shares, "width": width, "penalty": penalty, "steps": [step, left]}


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


def nearest(model, X):
    A = model["A"].to(DEVICE)
    d = [distances(b, A).min(1).values for b in gpu(model["enc"].transform(X)).split(2000)]
    return float(torch.cat(d).median()) / model["typical"]


def explain(folds):
    names = ("ridge, all rows", "this kernel, 20,000 rows", "ridge, 20,000 rows", "ridge with number levels, all rows")
    saved = {name: load(full) for name, full in zip(names, [*COMPARE_TO, *USES])}
    columns = [f"score {c}" for c in CLASSES]
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()

        def line(scores):
            return [urgency_score(y, choose(scores, m["shares"])), *aucs(y, scores), *pairs(y, scores, m["shares"]).values()]

        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30; <30 against NO, <30 against >30, >30 against NO",
                 "width": m["width"], "penalty": m["penalty"], "steps and error left": m["steps"],
                 "steps and error left, inner": m["inner steps"],
                 "inner urgency, ROC-AUC NO, >30, <30": {f"width {w}, penalty {p}": v for (w, p), v in sorted(m["inner"].items())},
                 "this model": line(s)}
        table = {name: t.loc[f.X_valid.index, columns].to_numpy() for name, t in saved.items()}
        for name, scores in table.items():
            found[name] = line(scores)
        found["average with ridge, all rows"] = line((s + table["ridge, all rows"]) / 2)
        found["average with ridge with number levels"] = line((s + table["ridge with number levels, all rows"]) / 2)
        found["rank correlation of <30 scores with ridge, all rows"] = spearmanr(s[:, 2], table["ridge, all rows"][:, 2])[0]
        training = raw(m, f.X_train)
        found["training: urgency, ROC-AUC NO, >30, <30"] = [
            urgency_score(f.y_train, choose(training, m["shares"])), *aucs(f.y_train, training)]

        # Is the nearest training patient closer with more rows? Same encoder, fewer rows.
        found["median distance to nearest / median: all rows"] = nearest(m, f.X_valid)
        few = np.random.default_rng(SEED).permutation(len(m["A"]))[:20_000]
        found["median distance to nearest / median: 20,000 rows"] = nearest({**m, "A": m["A"][few]}, f.X_valid)

        # Do conjugate gradients find the same solution as the formula? On 10,000 rows, where both are possible.
        if f.number == 1:
            few = few[:10_000]
            A, T = m["A"][few].to(DEVICE), gpu(targets(f.y_train.iloc[few]) - m["shares"])
            x, step, left = solve(A, T, [m["sigma2"]], [m["penalty"]], 5e-4)
            K = torch.exp(distances(A, A) / (-2 * m["sigma2"]))
            exact = torch.linalg.solve(K + m["penalty"] * torch.eye(len(A), device=DEVICE), T)
            found["conjugate gradients against formula: largest difference in scores, spread of scores"] = [
                (K @ (exact - x[m["sigma2"]])).abs().max().item(), (K @ exact).std(0).cpu().numpy()]
        found.update(checks_of_the_solution(f, line))
        out[f"fold {f.number}"] = found
    return out


def checks_of_the_solution(f, line):
    """Added later, to look for mistakes: is the solver exact enough, and does the choice from one inner split matter?"""
    m, found = f.model, {}
    A, T = m["A"].to(DEVICE), gpu(targets(f.y_train) - m["shares"])
    s2, x = m["sigma2"], m["weights"].to(DEVICE)
    V = gpu(m["enc"].transform(f.X_valid))
    # The solver only updates its error step by step, in 32 bits. Here the error is calculated anew.
    r = T - times(A, [s2], {s2: x})[s2] - m["penalty"] * x
    found["solver error calculated anew, per class"] = ((r * r).sum(0) / (T * T).sum(0)).sqrt().cpu().numpy()
    exact, step, left = solve(A, T, [s2], [m["penalty"]], 2e-5)
    s = times(A, [s2], exact, V)[s2].cpu().numpy() + m["shares"]
    found["25 times stricter solver: steps, error left"] = [step, left]
    found["25 times stricter solver: scores"] = line(s)
    found["25 times stricter solver: largest change of a score, share of changed classes"] = [
        np.abs(s - f.class_scores).max(), (choose(s, m["shares"]) != f.predicted).mean()]
    # One setting for all folds instead of the winner of a single inner split.
    same = f.model if (m["width"], m["penalty"]) == (0.5, 10.0) else train(f.X_train, f.y_train, 0.5, 10.0)
    found["width 0.5 and penalty 10 instead of the chosen ones"] = line(raw(same, f.X_valid))
    if f.number == 1:
        # Labels shuffled between training rows: anything above chance would mean that validation labels leak in.
        wrong = f.y_train.sample(frac=1, random_state=SEED).set_axis(f.y_train.index)
        found["trained on shuffled labels"] = line(raw(train(f.X_train, wrong, m["width"], m["penalty"]), f.X_valid))
        # Does the loose solver of the model selection change the order of the settings?
        a, b = inner_splits(f.X_train, f.y_train)[0]
        enc = Weighted().fit(f.X_train.iloc[a], f.y_train.iloc[a])
        A, V, t = gpu(enc.transform(f.X_train.iloc[a])), gpu(enc.transform(f.X_train.iloc[b])), targets(f.y_train.iloc[a])
        shares, w, tried = t.mean(axis=0), 2.0 * typical_distance(A), [1.0, 3.0, 10.0]
        x, step, left = solve(A, gpu(t - shares), [w], tried, 1e-4)
        z = times(A, [w], x, V)[w].cpu().numpy()
        found["inner scores for width 2 with a 20 times stricter solver"] = {
            f"penalty {p}": [urgency_score(f.y_train.iloc[b], choose(z[:, 3 * i:3 * i + 3] + shares, shares)),
                             *aucs(f.y_train.iloc[b], z[:, 3 * i:3 * i + 3] + shares)] for i, p in enumerate(tried)}
        found["inner scores with a stricter solver: steps, error left"] = [step, left]
    return found
