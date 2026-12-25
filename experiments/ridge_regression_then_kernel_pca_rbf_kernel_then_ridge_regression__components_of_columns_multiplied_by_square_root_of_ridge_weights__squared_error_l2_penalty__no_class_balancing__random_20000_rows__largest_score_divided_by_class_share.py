"""Kernel PCA with an RBF kernel on weighted columns, then ridge on the leading components."""
import numpy as np
import torch
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import urgency_score
from explorations.directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum import (
    centred_kernel, leading, project)
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share import (
    DEVICE, Weighted, aucs, choose, gpu, sample, targets, typical_distance)

NAME = "ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
MOTIVATED_BY = """`directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum` showed that the curved signal which ridge
misses is spread over kernel directions 3 to 1000 and more, while the first 50 are mostly copies of the columns. So kernel PCA should be able to
beat ordinary PCA, but only with hundreds of components. That was read off a spectrum with fixed settings; here everything is
chosen on the training rows. More useful now than feeding components to other classifiers: first it must be clear what the components hold."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: the urgency score is higher than with ordinary PCA of the same weighted columns and rows, on every fold, but not
higher than kernel ridge on every fold.
Why: (a) the components are curved, so they hold combinations of columns that no sum expresses; (b) kernel ridge uses the same directions and
only shrinks the small ones, so cutting them off can at best tie, and signal spread over many small directions gives no natural place to cut.
Wrong if: the urgency score is lower than with ordinary PCA on any fold, or higher than kernel ridge on every fold. Reason (a) is wrong if the gain in
ROC-AUC of NO and >30 survives when each component is replaced by its best approximation from single columns (each with any curve); reason (b) is wrong if
a cut without a penalty does as well as shrinking, comparing the best number of components of each on inner splits."""
COMPARE_TO = ["ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
              "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"]
LECTURES = [2, 5, 6, 8]
MEMORY_GB = 5
GPU = True

WIDTHS = [0.125, 0.5, 2.0, 8.0]          # times the median squared distance
CUTS = [10, 20, 50, 100, 200, 500, 1000, 2000]
PENALTIES = [0.0, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]


def components(A, width):
    K, mean, total = centred_kernel(A, width)
    d = min(CUTS[-1], len(A) // 3)
    # At wide widths the last directions are tiny and converge slowly; 30 steps are enough, because the penalty silences them.
    values, V, steps, error = leading(lambda P: K @ P, len(A), d, d // 2, most=30)
    keep = values > 1e-3
    return {"values": values[keep], "V": V[:, keep], "mean": mean, "total": total, "width": width, "error": error}


def place(space, A, B):
    return project(B, A, space["width"], space["mean"], space["total"], space["V"] / space["values"])


def outputs(values, Z, c, d, penalty):
    return Z[:, :d] @ ((values[:d] / (values[:d] + penalty))[:, None] * c[:d])


def fit(X_train, y_train, seed=SEED):
    X, y = sample(X_train, y_train, seed)
    inner = {}
    for a, b in inner_splits(X, y):
        enc = Weighted(0.5).fit(X.iloc[a], y.iloc[a])
        A, B, T = gpu(enc.transform(X.iloc[a])), gpu(enc.transform(X.iloc[b])), targets(y.iloc[a])
        shares, typical = T.mean(axis=0), typical_distance(A)
        for w in WIDTHS:
            space = components(A, w * typical)
            c, Z = space["V"].T @ gpu(T - shares), place(space, A, B)
            for d in CUTS:
                for p in PENALTIES:
                    s = outputs(space["values"], Z, c, d, p).cpu().numpy() + shares
                    inner.setdefault((w, d, p), []).append([urgency_score(y.iloc[b], choose(s, shares)), *aucs(y.iloc[b], s)])
    inner = {k: np.mean(v, axis=0) for k, v in inner.items()}
    w, d, p = max(inner, key=lambda k: inner[k][0])
    enc = Weighted(0.5).fit(X, y)
    A, T = gpu(enc.transform(X)), targets(y)
    shares = T.mean(axis=0)
    space = components(A, w * typical_distance(A))
    return {"enc": enc, "A": A, "space": space, "c": space["V"].T @ gpu(T - shares), "shares": shares,
            "width": w, "d": d, "penalty": p, "inner": inner, "rows": X.index}


def rows_used(model):
    return model["rows"]


def predict(m, X):
    Z = place(m["space"], m["A"], gpu(m["enc"].transform(X)))
    s = outputs(m["space"]["values"], Z, m["c"], m["d"], m["penalty"]).cpu().numpy() + m["shares"]
    return choose(s, m["shares"]), s


def single_columns(X, m, X_v):
    """All columns, plus one column per value of each number: anything a sum of single columns can say."""
    numbers = [c for c in X if X[c].dtype != object]
    levels = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False).fit(X[numbers])
    plain = m["enc"].encoder
    return [torch.cat([gpu(plain.transform(R)), gpu(levels.transform(R[numbers])), torch.ones(len(R), 1, device=DEVICE)], 1)
            for R in (X, X_v)]


def explain(folds):
    out = {}
    for f in folds:
        m, y, space = f.model, f.y_valid.to_numpy(), f.model["space"]
        X, shares = f.X_train.loc[m["rows"]], m["shares"]
        t = f.y_train.loc[m["rows"]]
        values, V, d, p = space["values"], space["V"], m["d"], m["penalty"]
        Z = place(space, m["A"], gpu(m["enc"].transform(f.X_valid)))

        def line(s, real=y):
            s = s.cpu().numpy() + shares
            return [urgency_score(real, choose(s, shares)), *aucs(real, s)]

        inner = m["inner"]
        best = lambda keys: max(keys, key=lambda k: inner[k][0])
        found = {"order of the numbers": "urgency; ROC-AUC NO, >30, <30", "width, components, penalty": [m["width"], d, p],
                 "largest relative error of a direction": space["error"], "this model": line(outputs(values, Z, m["c"], d, p)),
                 "training": line(outputs(values, V, m["c"], d, p), t.to_numpy())}
        found["inner, best setting for each number of components"] = {
            n: [str(best([k for k in inner if k[1] == n])), *inner[best([k for k in inner if k[1] == n])]] for n in CUTS}
        found["inner, best setting for each width"] = {
            w: [str(best([k for k in inner if k[0] == w])), *inner[best([k for k in inner if k[0] == w])]] for w in WIDTHS}
        # Cutting against shrinking, both at the chosen width, each with its own best number of components from the inner splits.
        cut = best([k for k in inner if k[0] == m["width"] and k[2] == 0])
        found["cut without penalty: components"] = cut[1]
        found["cut without penalty"] = line(outputs(values, Z, m["c"], cut[1], 0.0))
        found["same penalty, by number of components"] = {n: line(outputs(values, Z, m["c"], n, p)) for n in CUTS}

        # Straightened: each component replaced by what single columns, each with any curve, can say about it.
        L, L_v = single_columns(X, m, f.X_valid)
        G = L.T @ L
        G.diagonal().add_(1.0)
        W = torch.linalg.solve(G, L.T @ V[:, :d])
        straight, straight_v = L @ W, L_v @ W
        H = straight.T @ straight
        shrink = values[:d] / (values[:d] + p)
        # Ridge refitted on the straightened components, with the scale the original ones had.
        root = shrink.sqrt()
        H = root[:, None] * H * root[None, :]
        for size in (0.01, 0.1, 1.0):
            R = H.clone()
            R.diagonal().add_(size)
            coef = torch.linalg.solve(R, root[:, None] * (straight.T @ gpu(targets(t) - shares)))
            found[f"straightened components, refitted, penalty {size}"] = line(straight_v @ (root[:, None] * coef))
        found["straightened components, same weights"] = line(straight_v @ (shrink[:, None] * m["c"][:d]))
        found["only what straightening removes, same weights"] = line((Z[:, :d] - straight_v) @ (shrink[:, None] * m["c"][:d]))

        # Is it a weakness that kernel PCA ignores the label? The same number of components, chosen by their link with the classes.
        link = ((m["c"] ** 2) / gpu((targets(t) - shares).std(axis=0) ** 2)).sum(1)
        order = link.argsort(descending=True)
        for n in (20, 50, 100, 200):
            pick = order[:n]
            found[f"{n} components with the closest link to the classes"] = line(outputs(values[pick], Z[:, pick], m["c"][pick], n, p))
            found[f"{n} components: median position when chosen by link"] = float(pick.float().median()) + 1
        out[f"fold {f.number}"] = found
    return out
