"""The products of common columns with an L1 instead of an L2 penalty: are a few products enough?"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from sklearn.linear_model import lasso_path
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, brief, choose, targets
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products, apply, equations, ranking

NAME = "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: with an L1 instead of an L2 penalty on the products, ROC-AUC of <30 is lower on every fold.
Why: the signal of the products is spread over many small effects (the strongest pair of columns holds 2% of the squared weight),
and L1 sets small weights to exactly 0. L1 suits a few strong effects; L2 suits many weak ones.
Wrong if: ROC-AUC of <30 is equal or higher on any fold. The reason is wrong if 50 or fewer products per class already give half of
the gain that the L2 products have over the additive model, or if the products chosen in different folds are mostly
the same (then they are a few clear effects)."""
COMPARE_TO = ["ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5]
MEMORY_GB = 8

MAIN_PENALTY = 300.0    # chosen in 4 of 5 folds by the compared model
L1 = np.geomspace(1500, 30, 14)    # largest correlation with the residual a product may have and still get weight 0


def solve_path(parts, n):
    """Minimises squared error/2 + 300/2 |main|^2 + L1 |products|_1. The best main weights are written as a function of the
    product weights, which leaves an ordinary LASSO in the products."""
    gram, right, mean, share = parts
    gram, right = gram.astype(np.float64), right.astype(np.float64)
    M = gram[:n, :n] + MAIN_PENALTY * np.eye(n)
    main = cho_factor(M, lower=True)
    back = cho_solve(main, np.column_stack([gram[:n, n:], right[:n]]))
    G, B = back[:, :-3], back[:, -3:]
    A = gram[n:, n:] - gram[n:, :n] @ G
    A = (A + A.T) / 2 + np.eye(len(A))    # a tiny ridge (1) only for one stable solution
    b = right[n:] - gram[n:, :n] @ B
    L = cholesky(A, lower=True)
    size = len(A)
    W = np.zeros((len(L1), size, 3))
    for k in range(3):
        _, path, _ = lasso_path(L.T, solve_triangular(L, b[:, k], lower=True), alphas=L1 / size, precompute=np.asfortranarray(A),
                                Xy=b[:, k].copy(), max_iter=5000, tol=1e-5)
        W[:, :, k] = path.T
    found = {}
    for l1, w in zip(L1, W):
        full = np.vstack([B - G @ w, w])
        found[float(l1)] = (full, share - mean @ full)
    return found


def fit(X_train, y_train):
    T, held_out = targets(y_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = Products().fit(X_train.iloc[train])
        parts = equations(columns.transform(X_train.iloc[train]), T[train])
        H = columns.transform(X_train.iloc[held])
        for k, w in solve_path(parts, columns.n_main).items():
            held_out.setdefault(k, np.zeros((len(X_train), 3)))[held] = apply(w, H)
        del parts, H
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, "squared error": ((s - T) ** 2).sum(axis=1).mean(),
                    **{f"ROC-AUC {c}": roc_auc_score(y_train == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = Products().fit(X_train)
    path = solve_path(equations(columns.transform(X_train), T), columns.n_main)
    return {"columns": columns, "path": path, "weights": path[best], "penalty": best, "factors": tried[best]["factors"], "tried": tried}


def outputs(model, X):
    return apply(model["weights"], model["columns"].transform(X))


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def chosen_products(model, k):
    c, w = model["columns"], model["weights"][0][model["columns"].n_main:, k]
    label = lambda i: c.items[i][0] if c.items[i][1] is None else f"{c.items[i][0]}={c.items[i][1]}"
    return {f"{label(i)} x {label(j)}": float(v) for (i, j), v in zip(c.products, w) if v != 0}


def explain(folds):
    l2, additive = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    chosen = {f.number: chosen_products(f.model, 2) for f in folds}
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        n = m["columns"].n_main
        get = lambda t: t.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        fitted = outputs(m, f.X_train)
        base, best = ranking(y, get(additive)), ranking(y, get(l2))
        found = {"chosen penalty": m["penalty"], "chosen factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()},
                 "products in total": len(m["columns"].products),
                 "products used for NO, >30, <30": (m["weights"][0][n:] != 0).sum(axis=0),
                 "training": {**brief(f.y_train, fitted, m["factors"]), **ranking(f.y_train.to_numpy(), fitted)},
                 "ranking": ranking(y, s), "gain of L2 products over additive": {k: best[k] - base[k] for k in base}}
        V = m["columns"].transform(f.X_valid)
        rows = []
        for l1, w in m["path"].items():
            r = ranking(y, apply(w, V))
            rows.append([l1, int((w[0][n:, 2] != 0).sum()), *[r[k] - base[k] for k in ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30")]])
        found["path: penalty, products used for <30, gain over additive in ROC-AUC NO, >30, <30, <30 against >30"] = rows
        mine = chosen[f.number]
        found["share of its <30 products also chosen in each other fold"] = [
            len(mine.keys() & other.keys()) / max(len(mine), 1) for k, other in chosen.items() if k != f.number]
        found["<30 products chosen in every fold"] = [
            {k: v for k, v in mine.items() if all(k in o for o in chosen.values())}]
        out[f"fold {f.number}"] = found
    return out
