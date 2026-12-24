"""Polynomial kernel ridge regression: products of up to `degree` columns, on the rows of the ridge reference."""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score

NAME = "kernel_ridge_regression_polynomial_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: the urgency score is higher than that of ridge regression on the same 20,000 rows, on every fold.
Why: the RBF kernel beat ridge through curved effects and combinations of columns. If these are mostly combinations of two columns, a
polynomial kernel of degree 2, which contains exactly the squares and products of pairs, must find them too.
Wrong if: the urgency score is lower on every fold. The reason is wrong if degree 2 gains less than half of what the RBF kernel gains
over ridge in ROC-AUC of >30, or if degree 3 is better than degree 2 on every fold."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
              "kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
LECTURES = [2, 5, 6]
MEMORY_GB = 8
GPU = True

ROWS = 20_000
DEGREES = [1, 2, 3]
# kernel = (1 + x.x' / scale)^degree, with the scale as a multiple of the average squared length of a row.
SCALES = [0.25, 1.0, 4.0]
PENALTIES = [0.1, 1.0, 10.0, 100.0, 1000.0]
SCALE_LIMITS, PENALTY_LIMITS = (0.01, 300.0), (0.05, 200000.0)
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


def solve(G, T, scale, degree, penalty):
    """Row weights (K + penalty I)^-1 T, for K = (1 + G / scale)^degree."""
    K = (1 + G / scale) ** degree
    K.diagonal().add_(penalty)
    L = torch.linalg.cholesky(K)
    del K
    return torch.cholesky_solve(T, L)


def fit(X_train, y_train, degrees=DEGREES):
    X, y = sample(X_train, y_train)
    inner, splits = {}, inner_splits(X, y)

    def evaluate(cells):
        cells = [c for c in cells if c not in inner]
        found = {c: [] for c in cells}
        for a, b in splits:
            enc = encoder(X).fit(X.iloc[a])
            A, B, T = gpu(enc.transform(X.iloc[a])), gpu(enc.transform(X.iloc[b])), targets(y.iloc[a])
            shares, length = T.mean(axis=0), (A * A).sum(1).mean().item()
            G, H = A @ A.T, B @ A.T
            for d, c, p in cells:
                try:
                    weights = solve(G, gpu(T - shares), c * length, d, p)
                except torch.linalg.LinAlgError:    # penalty too small for 32-bit numbers
                    found[d, c, p].append([0.0, 0.5])
                    continue
                s = ((1 + H / (c * length)) ** d @ weights).cpu().numpy() + shares
                found[d, c, p].append([urgency_score(y.iloc[b], choose(s, shares)),
                                       roc_auc_score(y.iloc[b] == "<30", s[:, 2])])
            del G, H
        inner.update({c: np.mean(v, axis=0) for c, v in found.items()})

    grid = {d: (list(SCALES), list(PENALTIES)) for d in degrees}
    while True:
        evaluate([(d, c, p) for d, (scales, penalties) in grid.items() for c in scales for p in penalties])
        grew = False
        for d, (scales, penalties) in grid.items():
            _, c, p = max((k for k in inner if k[0] == d), key=lambda k: inner[k][0])
            for values, best, step, (low, high) in ((scales, c, 4, SCALE_LIMITS), (penalties, p, 10, PENALTY_LIMITS)):
                if best == min(values) and best / step >= low:
                    values.append(best / step)
                    grew = True
                elif best == max(values) and best * step <= high:
                    values.append(best * step)
                    grew = True
        if not grew:
            break
    degree, scale, penalty = max(inner, key=lambda k: inner[k][0])
    enc = encoder(X).fit(X)
    A, T = gpu(enc.transform(X)), targets(y)
    shares, length = T.mean(axis=0), (A * A).sum(1).mean().item()
    weights = solve(A @ A.T, gpu(T - shares), scale * length, degree, penalty)
    return {"enc": enc, "A": A.cpu(), "weights": weights.cpu(), "c": scale * length, "shares": shares, "degree": degree,
            "scale": scale, "penalty": penalty, "inner": inner, "rows": X.index}


def rows_used(model):
    return model["rows"]


def raw(model, X):
    A, B, w = model["A"].to(DEVICE), gpu(model["enc"].transform(X)), model["weights"].to(DEVICE)
    parts = [(1 + b @ A.T / model["c"]) ** model["degree"] @ w for b in B.split(4000)]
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
    saved = {name: load(full) for name, full in zip(("ridge", "RBF kernel"), COMPARE_TO)}
    columns = [f"score {c}" for c in CLASSES]
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        X, t = f.X_train.loc[m["rows"]], f.y_train.loc[m["rows"]]

        def line(scores):
            return [urgency_score(y, choose(scores, m["shares"])), *aucs(y, scores), *pairs(y, scores, m["shares"]).values()]

        train = raw(m, X)
        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30; <30 against NO, <30 against >30, >30 against NO",
                 "degree": m["degree"], "scale": m["scale"], "penalty": m["penalty"],
                 "inner urgency and ROC-AUC <30": {f"degree {d}, scale {c}, penalty {p}": v for (d, c, p), v in sorted(m["inner"].items())},
                 "training: urgency, ROC-AUC NO, >30, <30": [urgency_score(t, choose(train, m["shares"])), *aucs(t, train)]}
        for name, table in saved.items():
            found[name] = line(table.loc[f.X_valid.index, columns].to_numpy())
        found["this model"] = line(f.class_scores)
        models = {}
        for d in DEGREES:
            models[d] = m if m["degree"] == d else fit(f.X_train, f.y_train, [d])
            found[f"degree {d} (scale, penalty)"] = [models[d]["scale"], models[d]["penalty"]]
            found[f"degree {d}"] = line(raw(models[d], f.X_valid))

        # Degree 2 can be written out: f(x) = constant + 2/c sum_i a_i x_i.x + 1/c^2 x' (sum_i a_i x_i x_i') x.
        # So the contribution of every pair of original columns can be calculated, removed and measured.
        k = models[2]
        A, B, w = k["A"].double(), torch.as_tensor(k["enc"].transform(f.X_valid), dtype=torch.float64), k["weights"].double()
        names, original = k["enc"].get_feature_names_out(), []
        for n in names:
            n = n.split("__", 1)[1]
            original.append(next(c for c in sorted(X, key=len, reverse=True) if n.startswith(c)))
        original = np.array(original)
        W = [(A * w[:, [j]]).T @ A / k["c"] ** 2 for j in range(3)]
        single = np.stack([(B @ (2 / k["c"] * (A.T @ w[:, j])) + (w[:, j].sum())).numpy() for j in range(3)], axis=1)
        groups = {c: np.flatnonzero(original == c) for c in dict.fromkeys(original)}
        groups = {c: i for c, i in groups.items()}
        total = raw(k, f.X_valid)
        pair_scores = {}
        for a, i in groups.items():
            half = [B[:, i] @ W[j][i] for j in range(3)]
            for b in groups:
                if b < a:
                    continue
                part = np.stack([(half[j][:, groups[b]] * B[:, groups[b]]).sum(1).numpy() for j in range(3)], axis=1)
                pair_scores[a, b] = part if a == b else 2 * part
        rebuilt = single + sum(pair_scores.values()) + k["shares"]
        found["largest error of the written-out degree 2 model"] = np.abs(rebuilt - total).max()
        full = aucs(y, total)
        own = sum(v for (a, b), v in pair_scores.items() if a == b)
        found["degree 2 without products of different columns"] = line(single + own + k["shares"])
        # A pair also carries effects of its single columns. Remove those first: what is left of the products after an additive
        # fit on the validation rows' own columns would need labels, so only the loss from removing a pair is reported.
        loss = {f"{a} x {b}": np.array(full) - aucs(y, total - v) for (a, b), v in pair_scores.items() if a != b}
        for i, c in ((1, ">30"), (2, "<30")):
            top = sorted(loss, key=lambda p: -loss[p][i])[:12]
            found[f"pairs whose removal lowers ROC-AUC of {c} most"] = {p: loss[p][i] for p in top}
        found["all pair losses for >30"] = {p: float(v[1]) for p, v in loss.items()}
        out[f"fold {f.number}"] = found
    if len(out) > 1:
        lists = [o.pop("all pair losses for >30") for o in out.values()]
        common = set.intersection(*(set(v) for v in lists))
        mean = {p: float(np.mean([v[p] for v in lists])) for p in common}
        summary = {p: [mean[p], int(sum(v[p] > 0 for v in lists))] for p in sorted(mean, key=lambda p: -mean[p])[:15]}
        next(iter(out.values()))["pairs over all folds: mean loss of ROC-AUC >30, folds with a loss"] = summary
    return out
