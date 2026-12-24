"""RBF kernel ridge regression on exactly the rows, columns and class choice of the ridge reference."""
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

NAME = "kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of ridge regression on the same 20,000 rows, on every fold.
Why: ridge adds up one effect per column. If readmission depends on combinations of columns or on curved effects, patients who
are similar in all columns share an outcome that no sum can express, and the RBF kernel can use it.
Wrong if: ROC-AUC of <30 is lower on every fold. The reason is wrong if the part of the kernel's scores that a linear
function of the same columns cannot reproduce does not itself rank <30 patients better than chance, or if adding the kernel's
scores to those of ridge does not raise the ridge ROC-AUC."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
LECTURES = [2, 5, 6]
MEMORY_GB = 12
GPU = True

ROWS = 20_000
# sigma^2 as a multiple of the median squared distance between two training rows. If the winner is at an edge,
# the grid is extended in that direction until it is not, or until the limits below.
WIDTHS = [0.125, 0.5, 2.0, 8.0]
PENALTIES = [0.1, 1.0, 10.0, 100.0]
WIDTH_LIMITS, PENALTY_LIMITS = (0.03, 200.0), (0.05, 2000.0)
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


def fit(X_train, y_train, width=None, penalty=None, rows=None):
    X, y = sample(X_train, y_train) if rows is None else (X_train.loc[rows], y_train.loc[rows])
    inner = {}
    if width is None:
        splits = inner_splits(X, y)

        def evaluate(cells):
            cells = [c for c in cells if c not in inner]
            found = {c: [] for c in cells}
            for a, b in splits:
                enc = encoder(X).fit(X.iloc[a])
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
    enc = encoder(X).fit(X)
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
    linear_all = load(COMPARE_TO[0])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        X, t = f.X_train.loc[m["rows"]], f.y_train.loc[m["rows"]]
        A, B = m["enc"].transform(X), m["enc"].transform(f.X_valid)
        train = raw(m, X)
        found = {"width": m["width"], "penalty": m["penalty"], "median squared distance": m["typical"],
                 "inner urgency and ROC-AUC <30": {f"width {w}, penalty {p}": v for (w, p), v in sorted(m["inner"].items())}}
        found["training: urgency, ROC-AUC NO, >30, <30"] = [urgency_score(t, choose(train, m["shares"])), *aucs(t, train)]
        found["ROC-AUC by pair"] = pairs(y, s, m["shares"])

        # Does the kernel add anything to ridge? `linear` holds the saved ridge scores of the same rows.
        linear = linear_all.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy()
        found["ridge: ROC-AUC NO, >30, <30"] = aucs(y, linear)
        found["average of ridge and kernel: urgency, ROC-AUC NO, >30, <30"] = [
            urgency_score(y, choose((linear + s) / 2, m["shares"])), *aucs(y, (linear + s) / 2)]
        found["rank correlation with ridge scores of <30"] = spearmanr(linear[:, 2], s[:, 2])[0]

        # The part of the kernel's scores that is not a linear function of the same columns. The linear function is
        # learned from the kernel's scores on training patients whom this kernel model never used.
        others = f.X_train.index.difference(m["rows"])[:20_000]
        if len(others):
            copy = Ridge(alpha=1.0).fit(m["enc"].transform(f.X_train.loc[others]), raw(m, f.X_train.loc[others]))
            rest = s - copy.predict(B)
            found["share of the kernel's variation that is not linear (NO, >30, <30)"] = rest.var(0) / s.var(0)
            found["ROC-AUC of the part that is not linear (NO, >30, <30)"] = aucs(y, rest)
            found["ROC-AUC of the part that is linear (NO, >30, <30)"] = aucs(y, copy.predict(B))

        # How close is the most similar training patient, and does the kernel gain where one is close?
        nearest = torch.cat([distances(b, gpu(A)).min(1).values for b in gpu(B).split(4000)]).cpu().numpy()
        found["nearest squared distance / median, by tenth"] = np.quantile(nearest / m["typical"], np.arange(0.1, 1, 0.1))
        found["kernel minus ridge, ROC-AUC <30, closest to farthest third"] = [
            aucs(y[r], s[r])[2] - aucs(y[r], linear[r])[2] for r in np.array_split(np.argsort(nearest), 3)]

        # Which gets more out of extra rows? The chosen settings stay fixed.
        found["ROC-AUC <30 by training rows: ridge, kernel"] = {}
        order = np.random.default_rng(SEED).permutation(m["rows"].to_numpy())
        for n in (2500, 5000, 10000, len(order)):
            k = fit(f.X_train, f.y_train, m["width"], m["penalty"], np.sort(order[:n]))
            Xn, yn = f.X_train.loc[k["rows"]], f.y_train.loc[k["rows"]]
            r = Ridge(alpha=100.0).fit(k["enc"].transform(Xn), targets(yn)).predict(k["enc"].transform(f.X_valid))
            found["ROC-AUC <30 by training rows: ridge, kernel"][len(Xn)] = [aucs(y, r)[2], aucs(y, raw(k, f.X_valid))[2]]

        # Added after the first run, where the kernel gained on NO and >30 but not on <30: are these gains curved effects of
        # single number columns, or combinations of columns? Ridge that also gets every number as a category can follow
        # any curve of one column, but no combination.
        numbers = [c for c in X if X[c].dtype != object]

        def with_curves(X):
            return X.assign(**{f"{c} as category": X[c].astype(str).astype(object) for c in numbers})

        curved = encoder(with_curves(X)).fit(with_curves(X))
        for p in (100.0, m["penalty"]):
            r = Ridge(alpha=p).fit(curved.transform(with_curves(X)), targets(t)).predict(curved.transform(with_curves(f.X_valid)))
            found[f"ridge with curves, penalty {p}: urgency, ROC-AUC NO, >30, <30"] = [
                urgency_score(y, choose(r, m["shares"])), *aucs(y, r)]
            found[f"ridge with curves, penalty {p}: ROC-AUC by pair"] = pairs(y, r, m["shares"])
        found["ridge: ROC-AUC by pair"] = pairs(y, linear, m["shares"])

        # The equations are solved in 32-bit numbers. Does 64-bit give the same scores?
        if f.number == 1:
            a64, b64 = torch.as_tensor(A, dtype=torch.float64), torch.as_tensor(B, dtype=torch.float64)
            w64 = solve(distances(a64, a64), torch.as_tensor(targets(t) - m["shares"]), m["sigma2"], m["penalty"])
            s64 = (torch.exp(distances(b64[:4000], a64) / (-2 * m["sigma2"])) @ w64).numpy() + m["shares"]
            found["largest difference between 32-bit and 64-bit scores"] = np.abs(s64 - s[:4000]).max()
        out[f"fold {f.number}"] = found
    return out
