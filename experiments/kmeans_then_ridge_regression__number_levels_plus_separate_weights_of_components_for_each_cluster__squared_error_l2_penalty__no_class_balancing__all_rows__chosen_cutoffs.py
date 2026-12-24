"""Additive ridge regression plus, for every k-means cluster, its own level and its own weights of 60 principal components."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, brief, choose, pairs, targets)
from experiments.pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import MAIN, Space, aucs, grams, solve

NAME = "kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher on every fold than when each cluster only gets its own level.
Why: cluster membership added almost nothing, while products of principal components of the very same scaled columns added about 0.008. A
level per cluster says that a kind of visit has a higher or lower risk, which the single columns already say. Products say that
the effect of one column depends on others, which needs separate weights for each cluster, not separate levels.
Wrong if: ROC-AUC of NO is equal or lower on any fold. The reason is wrong if levels of clusters can reproduce half or more of what
products of components change in the additive score, if separate weights do not reproduce more of it than levels do, or if clusters
handed to the wrong visits gain as much."""
COMPARE_TO = ["kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 7, 8]
MEMORY_GB = 10
GPU = True

COMPONENTS = 60
CLUSTERS = [2, 5, 10, 20, 50]
PENALTIES = [100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]


def kmeans(U, k, seed=SEED):
    return KMeans(min(k, len(U) // 5), n_init=2, max_iter=60, random_state=seed).fit(U)


class Parts:
    """The additive columns, the space in which clusters are formed, and the components (all from the training rows)."""
    def __init__(self, X, T):
        self.space = Space(0.0).fit(X, T)

    def split(self, X):
        M = self.space.main.transform(X)
        M = np.asarray(M.todense() if hasattr(M, "todense") else M, dtype=np.float32)
        return M, self.space.columns.transform(X), self.space.components(X)[:, :COMPONENTS]


def separate(S, g, k, slopes=True):
    """One column per cluster, then the components inside each cluster (0 for visits of other clusters)."""
    S = np.hstack([np.ones((len(S), 1), np.float32), S]) if slopes else np.ones((len(S), 1), np.float32)
    out = np.zeros((len(S), k * S.shape[1]), np.float32)
    for j in range(k):
        out[g == j, j * S.shape[1]:(j + 1) * S.shape[1]] = S[g == j]
    return out


def ridge(M, E, T, penalties):
    """{penalty of the extra columns: weights}; the additive columns keep the penalty 300."""
    Z = np.hstack([M, E])
    g = grams(Z, T)
    return {q: solve(g, Z.shape[1], np.r_[np.full(M.shape[1], MAIN), np.full(E.shape[1], q)]) for q in penalties}


def apply(weights, *parts):
    return np.hstack(parts) @ weights[0] + weights[1]


def fit(X_train, y_train):
    T = targets(y_train)
    held_out = {(k, q): np.zeros((len(T), 3)) for k in CLUSTERS for q in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        parts = Parts(X_train.iloc[a], T[a])
        (M, U, S), (N, V, R) = parts.split(X_train.iloc[a]), parts.split(X_train.iloc[b])
        for k in CLUSTERS:
            m = kmeans(U, k)
            found = ridge(M, separate(S, m.labels_, k), T[a], PENALTIES)
            H = separate(R, m.predict(V), k)
            for q in PENALTIES:
                held_out[k, q][b] = apply(found[q], N, H)
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    k, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    parts = Parts(X_train, T)
    M, U, S = parts.split(X_train)
    m = kmeans(U, k)
    return {"parts": parts, "clusters": m, "k": k, "penalty": q, "factors": tried[best]["factors"], "tried": tried,
            "weights": ridge(M, separate(S, m.labels_, k), T, [q])[q]}


def outputs(model, X):
    M, U, S = model["parts"].split(X)
    return apply(model["weights"], M, separate(S, model["clusters"].predict(U), model["k"]))


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explained(real, guess):
    return 1 - ((real - guess) ** 2).sum(axis=0) / ((real - real.mean(axis=0)) ** 2).sum(axis=0)


def explain(folds):
    out = {}
    for f in folds:
        m, y, T, k, q = f.model, f.y_valid.to_numpy(), targets(f.y_train), f.model["k"], f.model["penalty"]
        (M, U, S), (N, V, R) = m["parts"].split(f.X_train), m["parts"].split(f.X_valid)
        none, none_valid = np.zeros((len(M), 0), np.float32), np.zeros((len(N), 0), np.float32)
        additive = ridge(M, none, T, [MAIN])[MAIN]
        plain = aucs(y, apply(additive, N))
        gain = lambda s: {c: v - plain[c] for c, v in aucs(y, s).items()}
        found = {"chosen k": k, "chosen penalty": q, "chosen factors": m["factors"],
                 "inner: urgency, ROC-AUC NO, >30, <30, best penalty by k": {str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (d, p), t in m["tried"].items() if d == e) for e in CLUSTERS},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "additive": plain, "gain": gain(f.class_scores)}
        # What do products of the same 60 components change in the additive score?
        i, j = np.triu_indices(COMPONENTS)
        w = ridge(M, S[:, i] * S[:, j], T, [10000.0])[10000.0]
        change = apply(w, M, S[:, i] * S[:, j]) - apply(additive, M)
        change_valid = apply(w, N, R[:, i] * R[:, j]) - apply(additive, N)
        found["gain of products of the same components"] = gain(apply(w, N, R[:, i] * R[:, j]))
        # Which part of this change can other columns reproduce? Learned on training rows, measured on validation rows.
        reproduce = lambda E, H: dict(zip(CLASSES, explained(change_valid, apply(ridge(M, E, change, [30.0])[30.0], N, H))))
        found["share of that change reproduced by"] = {"additive columns only": reproduce(none, none_valid)}
        found["gain by k: levels only, then separate weights at penalty 1000 and 10000"] = {}
        for e in (2, 5, 20, 50, 200, 1000):
            c = kmeans(U, e)
            g, h = c.labels_, c.predict(V)
            L, LV = separate(S, g, e, False), separate(R, h, e, False)
            found["share of that change reproduced by"][f"levels of {e} clusters"] = reproduce(L, LV)
            levels = gain(apply(ridge(M, L, T, [300.0])[300.0], N, LV))
            entry = {"levels": levels}
            if e <= 50:
                E, H = separate(S, g, e), separate(R, h, e)
                found["share of that change reproduced by"][f"separate weights in {e} clusters"] = reproduce(E, H)
                for p, w in ridge(M, E, T, [1000.0, 10000.0]).items():
                    entry[f"weights, penalty {p:.0f}"] = gain(apply(w, N, H))
            found["gain by k: levels only, then separate weights at penalty 1000 and 10000"][str(e)] = entry
        # Are the clusters needed, or would any split of the visits do?
        random = np.random.default_rng(SEED)
        g, h = random.permutation(m["clusters"].labels_), random.permutation(m["clusters"].predict(V))
        found["gain with clusters handed to the wrong visits"] = gain(apply(ridge(M, separate(S, g, k), T, [q])[q], N, separate(R, h, k)))
        # Groups cut from one direction only: the same number of equally large groups along the first component.
        cut = np.quantile(S[:, 0], np.linspace(0, 1, k + 1)[1:-1])
        g, h = np.searchsorted(cut, S[:, 0]), np.searchsorted(cut, R[:, 0])
        found["gain with groups cut along the first component"] = gain(apply(ridge(M, separate(S, g, k), T, [q])[q], N, separate(R, h, k)))
        out[f"fold {f.number}"] = found
    return out
