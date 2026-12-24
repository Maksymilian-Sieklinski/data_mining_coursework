"""Ridge regression predicts first; the weighted RBF kernel then only learns the errors that ridge leaves. The equations are
solved by conjugate gradients, exactly as for the same kernel without the first step."""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score

NAME = "ridge_regression_then_kernel_ridge_regression_rbf_kernel_on_ridge_errors__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same kernel without the ridge step on every fold.
Why: far from all training patients every RBF kernel value goes to 0, so the kernel alone predicts little more than the class average, whatever
the patient's history says. This would explain why it ranks patients with 4 or more earlier inpatient visits far worse than ridge on the two folds with
a narrow width. If the kernel learns the errors of ridge instead, an unusual patient falls back to the ridge prediction.
Wrong if: ROC-AUC of <30 is lower on every fold. The reason is wrong if the scores of the kernel alone do not spread less, relative to those of ridge,
in the fifth of patients farthest from their nearest training patient than in the closest fifth, or if the gain in ROC-AUC of <30 is not
larger among patients with 4 or more earlier inpatient visits than among the others."""
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
              "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share"]
USES = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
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
        self.ridge = Ridge(alpha=WEIGHT_PENALTY).fit(A, T)
        w = self.ridge.coef_ / T.std(axis=0)[:, None]
        self.weights = np.sqrt((w ** 2).sum(axis=0)) ** self.power    # one size per column, over the three classes
        return self

    def transform(self, X):
        return self.encoder.transform(X) * self.weights

    def linear(self, X):
        """The ridge prediction, which the kernel only corrects."""
        return self.ridge.predict(self.encoder.transform(X))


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
    errors, start = gpu(T - enc.linear(X.iloc[a])), enc.linear(X.iloc[b])
    inner, steps = {}, []

    def evaluate(widths, penalties):
        real = [w * typical for w in widths]
        x, step, left = solve(A, errors, real, penalties, 2e-3)
        steps.append([step, left])
        s = times(A, real, x, V)
        for w, k in zip(widths, real):
            for i, p in enumerate(penalties):
                z = s[k][:, 3 * i:3 * i + 3].cpu().numpy() + start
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


def train(X, y, width, penalty, power=0.5, alone=False):
    enc = Weighted(power).fit(X, y)
    A, T = gpu(enc.transform(X)), targets(y)
    shares, typical = T.mean(axis=0), typical_distance(A)
    first = shares if alone else enc.linear(X)
    x, step, left = solve(A, gpu(T - first), [width * typical], [penalty], 5e-4)
    return {"enc": enc, "A": A.cpu(), "weights": x[width * typical].cpu(), "sigma2": width * typical, "typical": typical,
            "shares": shares, "width": width, "penalty": penalty, "steps": [step, left], "alone": alone}


def raw(model, X):
    A, B, w = model["A"].to(DEVICE), gpu(model["enc"].transform(X)), model["weights"].to(DEVICE)
    parts = [torch.exp(distances(b, A) / (-2 * model["sigma2"])) @ w for b in B.split(4000)]
    return torch.cat(parts).cpu().numpy() + (model["shares"] if model["alone"] else model["enc"].linear(X))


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
    """Distance from each patient to the nearest training patient, as a share of the typical distance."""
    A = model["A"].to(DEVICE)
    d = [distances(b, A).min(1).values for b in gpu(model["enc"].transform(X)).split(2000)]
    return torch.cat(d).cpu().numpy() / model["typical"]


def explain(folds):
    names = ("kernel alone", "ridge", "products of two columns")
    saved = {name: load(full) for name, full in zip(names, [*COMPARE_TO, *USES])}
    columns = [f"score {c}" for c in CLASSES]
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()

        def line(scores, use=slice(None)):
            t, s = y[use], scores[use]
            return [urgency_score(t, choose(s, m["shares"])), *aucs(t, s), *pairs(t, s, m["shares"]).values()]

        scores = {"this model": f.class_scores, **{n: t.loc[f.X_valid.index, columns].to_numpy() for n, t in saved.items()}}
        # The same width and penalty with and without the ridge step: only that step differs.
        alone = train(f.X_train, f.y_train, m["width"], m["penalty"], alone=True)
        scores["kernel alone, settings of this model"] = raw(alone, f.X_valid)
        scores["average of this model and products"] = (f.class_scores + scores["products of two columns"]) / 2
        training = raw(m, f.X_train)
        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30; <30 against NO, <30 against >30, >30 against NO",
                 "width": m["width"], "penalty": m["penalty"], "steps and error left": m["steps"],
                 "steps and error left, inner": m["inner steps"],
                 "inner urgency, ROC-AUC NO, >30, <30": {f"width {w}, penalty {p}": v for (w, p), v in sorted(m["inner"].items())},
                 "training: urgency, ROC-AUC NO, >30, <30": [
                     urgency_score(f.y_train, choose(training, m["shares"])), *aucs(f.y_train, training)],
                 "all patients": {n: line(s) for n, s in scores.items()}}

        visits, d = f.X_valid["number_inpatient"].to_numpy(), nearest(m, f.X_valid)
        fifth = np.digitize(d, np.quantile(d, [0.2, 0.4, 0.6, 0.8]))
        groups = {"fewer than 4 earlier inpatient visits": visits < 4, "4 or more earlier inpatient visits": visits >= 4,
                  **{f"fifth {i + 1} by distance to the nearest training patient": fifth == i for i in range(5)}}
        for g, use in groups.items():
            if min((y[use] == c).sum() for c in CLASSES) < 5:    # only in a quick check
                continue
            found[g] = {"rows, share of <30, median distance": [int(use.sum()), (y[use] == "<30").mean(), np.median(d[use])],
                        # How far scores of <30 lie from the class share, compared with ridge. 0 means: always the class average.
                        "size of the <30 score around the class share, relative to ridge": {
                            n: np.sqrt(((s[use, 2] - m["shares"][2]) ** 2).mean() / ((scores["ridge"][use, 2] - m["shares"][2]) ** 2).mean())
                            for n, s in scores.items()},
                        "average score of <30": {n: s[use, 2].mean() for n, s in scores.items()},
                        **{n: line(s, use) for n, s in scores.items()}}
        out[f"fold {f.number}"] = found
    return out
