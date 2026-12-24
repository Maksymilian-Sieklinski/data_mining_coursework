"""Additive ridge regression that also knows which k-means cluster a visit belongs to."""
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, apply, brief, choose, pairs, solve, targets)
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import columns_with_levels
from explorations.principal_components_and_kmeans_clusters__compared_with_readmission_under_three_scalings import SCALINGS, Scaled, binned

NAME = "kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: adding the k-means cluster of a visit raises ROC-AUC of NO on every fold, compared with the same additive ridge
regression without it.
Why: the additive model already allows any shape per column, so a cluster can only add combinations of columns. Products showed
that combinations help NO (+0.0085) through hundreds of small effects, and a cluster is a combination of many columns at once.
For <30 nearly all of the gain of products came from the discharge destination, which the clusters are hardly about, so <30 should
gain less than half of what products gave (0.006).
Wrong if: ROC-AUC of NO is equal or lower on any fold. The reason is wrong if clusters handed to the wrong visits help as much, if
<30 gains 0.003 or more, or if <30 does not gain more once clusters are formed inside each discharge destination."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 7]
MEMORY_GB = 6
CLUSTERS = [5, 20, 50, 100, 200, 500]    # 10 and 1000 were dropped before the first run, to keep it under about 30 minutes
PENALTIES = [100.0, 300.0, 1000.0, 3000.0]


def member(groups, k):
    return sp.csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), groups)), shape=(len(groups), k))


def kmeans(Z, k, seed=SEED):
    return KMeans(min(k, len(Z) // 5), n_init=2, max_iter=60, random_state=seed).fit(Z)


def join(*parts):
    return sp.hstack([sp.csr_matrix(p) for p in parts]).tocsr()


def fit(X_train, y_train):
    T = targets(y_train)
    held_out = {(k, q): np.zeros((len(T), 3)) for k in CLUSTERS for q in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        columns, space = columns_with_levels(X_train.iloc[a]), Scaled(SCALINGS[0]).fit(X_train.iloc[a])
        A, B = columns.fit_transform(X_train.iloc[a]), columns.transform(X_train.iloc[b])
        U, V = space.transform(X_train.iloc[a]), space.transform(X_train.iloc[b])
        for k in CLUSTERS:
            m = kmeans(U, k)
            found = solve(join(A, member(m.labels_, k)), T[a], PENALTIES)
            H = join(B, member(m.predict(V), k))
            for q in PENALTIES:
                held_out[k, q][b] = apply(found[q], H)
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    k, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    columns, space = columns_with_levels(X_train), Scaled(SCALINGS[0]).fit(X_train)
    A = columns.fit_transform(X_train)
    m = kmeans(space.transform(X_train), k)
    return {"columns": columns, "space": space, "clusters": m, "k": k, "penalty": q, "factors": tried[best]["factors"], "tried": tried,
            "weights": solve(join(A, member(m.labels_, k)), T, [q])[q]}


def outputs(model, X):
    g = model["clusters"].predict(model["space"].transform(X))
    return apply(model["weights"], join(model["columns"].transform(X), member(g, model["k"])))


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def aucs(y, s):
    return {c: roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}


def explain(folds):
    products = load(COMPARE_TO[1])
    out = {}
    for f in folds:
        m, y, T, q, k = f.model, f.y_valid.to_numpy(), targets(f.y_train), f.model["penalty"], f.model["k"]
        A, B = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        U, V = m["space"].transform(f.X_train), m["space"].transform(f.X_valid)
        plain = aucs(y, apply(solve(A, T, [q])[q], B))    # same penalty, no clusters
        gain = lambda g, h, n: {c: v - plain[c] for c, v in aucs(y, apply(solve(join(A, member(g, n)), T, [q])[q], join(B, member(h, n)))).items()}
        g, h = m["clusters"].labels_, m["clusters"].predict(V)
        found = {"chosen k": k, "chosen penalty": q, "chosen factors": m["factors"],
                 "inner: urgency, ROC-AUC NO, >30, <30, best penalty by k": {str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (d, p), t in m["tried"].items() if d == e) for e in CLUSTERS},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "same penalty, no clusters": plain, "gain of clusters": gain(g, h, k)}
        p = aucs(y, products.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy())
        found["gain of products"] = {c: p[c] - plain[c] for c in CLASSES}
        random = np.random.default_rng(SEED)
        found["gain of clusters handed to the wrong visits"] = gain(random.permutation(g), random.permutation(h), k)
        found["gain by k"] = {}
        for e in (5, 20, 100, 500):
            c = kmeans(U, e)
            found["gain by k"][str(e)] = gain(c.labels_, c.predict(V), e)
        # Another start gives other clusters. Does the gain survive?
        c = kmeans(U, k, SEED + 1)
        found["gain with another random start"] = gain(c.labels_, c.predict(V), k)
        about = {c: normalized_mutual_info_score(g, binned(f.X_train[c])) for c in f.X_train}
        found["what clusters are about"] = dict(sorted(about.items(), key=lambda t: -t[1])[:10])
        # The same clustering inside home, care facility (3, 6, 22 ...) and other destinations, so that a cluster can carry the destination.
        place = lambda X: np.select([X["discharge_disposition_id"] == "1", X["discharge_disposition_id"] == "6", X["discharge_disposition_id"] == "3", X["discharge_disposition_id"] == "22"], [0, 1, 2, 3], 4)
        a, b = place(f.X_train), place(f.X_valid)
        found["gain of clusters inside each destination, by k"] = {}
        found["gain of clusters times destination, by k"] = {}
        for e in (2, 5, 10, 20, 50):
            gg, hh = np.zeros(len(a), int), np.zeros(len(b), int)
            for i in range(5):
                c = kmeans(U[a == i], e)
                gg[a == i] = i * e + c.labels_
                if (b == i).any():
                    hh[b == i] = i * e + c.predict(V[b == i])
            found["gain of clusters inside each destination, by k"][str(e)] = gain(gg, hh, 5 * e)
            c = kmeans(U, e)
            found["gain of clusters times destination, by k"][str(e)] = gain(a * e + c.labels_, b * e + c.predict(V), 5 * e)
        out[f"fold {f.number}"] = found
    return out
