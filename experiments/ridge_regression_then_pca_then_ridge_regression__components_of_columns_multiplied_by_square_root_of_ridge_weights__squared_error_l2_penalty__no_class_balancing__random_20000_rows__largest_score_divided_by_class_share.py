"""Ordinary PCA on weighted columns, then ridge on the components. The straight partner of kernel PCA, on the same rows."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import urgency_score
from explorations.directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum import eigen
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share import (
    Weighted, aucs, choose, gpu, sample, targets)

NAME = "ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
MOTIVATED_BY = """`directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum` showed that kernel directions 1 to 50 are
mostly copies of the columns and that curved signal comes later. To say what bending is worth, kernel PCA needs a partner that differs only in
the kernel: ordinary PCA of the same weighted columns on the same rows. No such model exists on 20,000 rows, so it comes before kernel PCA."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: the urgency score stays within 0.01 of ridge regression on all columns of the same rows, on every fold.
Why: ordinary components are sums of columns, so ridge on them can say nothing that ridge on the columns cannot; and because the columns were
weighted first, rare facts such as died are kept in the leading components, so little is lost either.
Wrong if: the difference is larger than 0.01 on any fold. The reason is wrong if PCA of the same columns without weights, with 50
components, ranks <30 as well as with weights on every fold."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
LECTURES = [2, 5, 8]
MEMORY_GB = 5
GPU = True

CUTS = [10, 20, 50, 100, 200, 300, 400]
PENALTIES = [0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def components(A, power_of_ten=1e-6):
    """Principal components scaled to length 1 over the training rows, and what is needed to place other rows."""
    mean = A.mean(0)
    values, W = eigen((A - mean).T @ (A - mean))
    keep = values > power_of_ten * values[0]
    values, W = values[keep], W[:, keep]
    return {"mean": mean, "values": values, "W": W / values.sqrt()}


def place(space, B):
    return (B - space["mean"]) @ space["W"]


def outputs(values, Z, c, d, penalty):
    """Ridge on the first d components. In terms of components of length 1, each is multiplied by value / (value + penalty)."""
    return Z[:, :d] @ ((values[:d] / (values[:d] + penalty))[:, None] * c[:d])


def fit(X_train, y_train, power=0.5, seed=SEED):
    X, y = sample(X_train, y_train, seed)
    inner = {}
    for a, b in inner_splits(X, y):
        enc = Weighted(power).fit(X.iloc[a], y.iloc[a])
        A, B, T = gpu(enc.transform(X.iloc[a])), gpu(enc.transform(X.iloc[b])), targets(y.iloc[a])
        shares, space = T.mean(axis=0), components(A)
        c, Z = place(space, A).T @ gpu(T - shares), place(space, B)
        for d in CUTS:
            for p in PENALTIES:
                s = outputs(space["values"], Z, c, d, p).cpu().numpy() + shares
                inner.setdefault((d, p), []).append([urgency_score(y.iloc[b], choose(s, shares)), *aucs(y.iloc[b], s)])
    inner = {k: np.mean(v, axis=0) for k, v in inner.items()}
    d, p = max(inner, key=lambda k: inner[k][0])
    enc = Weighted(power).fit(X, y)
    A, T = gpu(enc.transform(X)), targets(y)
    space, shares = components(A), T.mean(axis=0)
    c = place(space, A).T @ gpu(T - shares)
    return {"enc": enc, "space": space, "c": c, "shares": shares, "d": d, "penalty": p, "inner": inner, "rows": X.index}


def rows_used(model):
    return model["rows"]


def raw(m, X, d=None, penalty=None):
    Z = place(m["space"], gpu(m["enc"].transform(X)))
    d, penalty = m["d"] if d is None else d, m["penalty"] if penalty is None else penalty
    return outputs(m["space"]["values"], Z, m["c"], d, penalty).cpu().numpy() + m["shares"]


def predict(model, X):
    s = raw(model, X)
    return choose(s, model["shares"]), s


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()

        def line(s, shares):
            return [urgency_score(y, choose(s, shares)), *aucs(y, s)]

        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30", "components": m["d"], "penalty": m["penalty"],
                 "this model": line(f.class_scores, m["shares"]),
                 "inner scores, best penalty for each number of components": {
                     d: [max(PENALTIES, key=lambda p: m["inner"][d, p][0]), *max((m["inner"][d, p] for p in PENALTIES), key=lambda v: v[0])]
                     for d in CUTS}}
        train = raw(m, f.X_train.loc[m["rows"]])
        found["training"] = [urgency_score(f.y_train.loc[m["rows"]], choose(train, m["shares"])), *aucs(f.y_train.loc[m["rows"]], train)]
        found["with weights, penalty 10, by number of components"] = {d: line(raw(m, f.X_valid, d, 10.0), m["shares"]) for d in CUTS}
        plain = fit(f.X_train, f.y_train, 0.0)
        found["without weights, chosen components and penalty"] = [plain["d"], plain["penalty"]]
        found["without weights, chosen settings"] = line(raw(plain, f.X_valid), plain["shares"])
        found["without weights, penalty 100, by number of components"] = {
            d: line(raw(plain, f.X_valid, d, 100.0), plain["shares"]) for d in CUTS}
        out[f"fold {f.number}"] = found
    return out
