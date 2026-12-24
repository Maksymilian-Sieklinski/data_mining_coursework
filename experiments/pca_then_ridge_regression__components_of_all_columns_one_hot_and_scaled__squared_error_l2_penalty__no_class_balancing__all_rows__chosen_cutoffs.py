"""Ridge regression on the leading principal components instead of all columns: what does compression lose?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, PENALTIES, brief, choose, make_columns, pairs, targets)

NAME = "pca_then_ridge_regression__components_of_all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is lower than that of the same ridge regression on all columns, on every fold.
Why: PCA keeps directions by their variance and ignores the label. In the exploration 50 components held 83% of the variance but
65% of the linear signal for <30. Rare categories have little variance, and rare discharge destinations (died, rehabilitation)
matter for <30, so they should be what is lost.
Wrong if: ROC-AUC of <30 is equal or higher on any fold. The reason is wrong if giving the discharge columns back to a model with 50
components does not recover at least half of its loss, or if another original column recovers more."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 8]
MEMORY_GB = 6
SIZES = [2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600]


def dense(columns, X):
    Z = columns.transform(X)
    return np.asarray(Z.todense() if hasattr(Z, "todense") else Z, dtype=np.float64)


class Components:
    """PCA through the eigenvectors of the covariance matrix, largest variance first."""
    def fit(self, X):
        self.columns = make_columns(X).fit(X)
        Z = dense(self.columns, X)
        self.mean = Z.mean(axis=0)
        Z -= self.mean
        values, vectors = np.linalg.eigh(Z.T @ Z / len(Z))
        order = np.argsort(values)[::-1]
        order = order[values[order] > values.max() * 1e-7]
        self.values, self.vectors = values[order], vectors[:, order]
        return self

    def transform(self, X):
        return (dense(self.columns, X) - self.mean) @ self.vectors


def weights(S, T, values, penalty):
    """Ridge regression on components has one formula per component, because they are uncorrelated."""
    return S.T @ (T - T.mean(axis=0)) / (len(S) * values + penalty)[:, None]


def likelihood(S, values, d):
    """Average log-likelihood of rows under probabilistic PCA with d components."""
    m, noise = len(values), values[d:].mean()
    inside = (S[:, :d] ** 2 / values[:d]).sum(axis=1)
    outside = (S[:, d:] ** 2).sum(axis=1) / noise
    return -0.5 * (m * np.log(2 * np.pi) + np.log(values[:d]).sum() + (m - d) * np.log(noise) + (inside + outside).mean())


def fit(X_train, y_train):
    T = targets(y_train)
    held_out = {(d, k): np.zeros((len(T), 3)) for d in SIZES for k in PENALTIES}
    fits = {d: [] for d in SIZES}
    for a, b in inner_splits(X_train, y_train, 3):
        pca = Components().fit(X_train.iloc[a])
        S, H = pca.transform(X_train.iloc[a]), pca.transform(X_train.iloc[b])
        for k in PENALTIES:
            w = weights(S, T[a], pca.values, k)
            for d in SIZES:
                held_out[d, k][b] = H[:, :d] @ w[:d] + T[a].mean(axis=0)
        for d in SIZES:
            if d < len(pca.values):
                fits[d].append(likelihood(H, pca.values, d))
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    best = max(tried, key=lambda s: tried[s]["urgency"])
    pca = Components().fit(X_train)
    w = weights(pca.transform(X_train), T, pca.values, best[1])[:best[0]]
    return {"pca": pca, "weights": w, "base": T.mean(axis=0), "size": best[0], "penalty": best[1],
            "factors": tried[best]["factors"], "tried": tried, "likelihood": {d: np.mean(v) for d, v in fits.items() if v}}


def outputs(model, X):
    return model["pca"].transform(X)[:, :model["size"]] @ model["weights"] + model["base"]


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def aucs(y, s):
    return {c: roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}


def ridge(Z, T, H, penalty):
    mean = Z.mean(axis=0)
    A = Z - mean
    w = np.linalg.solve(A.T @ A + penalty * np.eye(A.shape[1]), A.T @ (T - T.mean(axis=0)))
    return (H - mean) @ w + T.mean(axis=0)


def explain(folds):
    out = {}
    for f in folds:
        m, y, T = f.model, f.y_valid.to_numpy(), targets(f.y_train)
        pca, k = m["pca"], m["penalty"]
        S, H = pca.transform(f.X_train), pca.transform(f.X_valid)
        found = {"chosen components": m["size"], "chosen penalty": k, "chosen factors": m["factors"], "all components": len(pca.values),
                 "inner scores": {f"{d}": max((t["urgency"], t["ROC-AUC <30"], q) for (e, q), t in m["tried"].items() if e == d) for d in SIZES},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "probabilistic PCA: held-out log-likelihood by d": m["likelihood"]}
        # Curve by number of components, at the penalty of the compared ridge regression.
        w = weights(S, T, pca.values, 300.0)
        base = T.mean(axis=0)
        found["ROC-AUC by components, penalty 300"] = {
            str(d): {"variance": pca.values[:d].sum() / pca.values.sum(), **aucs(y, H[:, :d] @ w[:d] + base)}
            for d in [d for d in SIZES if d < len(w)] + [len(w)]}
        # Same number of components, but chosen by their link with the label in the training folds.
        link = ((w * np.sqrt(pca.values)[:, None]) ** 2 / T.var(axis=0))
        found["ROC-AUC with components picked by the label"] = {}
        for d in (10, 20, 50, 100, 200):
            pick = [np.argsort(-link[:, i])[:d] for i in range(3)]
            s = np.column_stack([H[:, p] @ w[p, i] for i, p in enumerate(pick)])
            found["ROC-AUC with components picked by the label"][str(d)] = aucs(y, s)
        # What did 50 components lose? Give back one original column at a time.
        names = pca.columns.get_feature_names_out()
        Z, V = dense(pca.columns, f.X_train), dense(pca.columns, f.X_valid)
        small, small_valid = S[:, :50], H[:, :50]
        full, less = aucs(y, H @ w + base), aucs(y, ridge(small, T, small_valid, 300.0))
        found["all components"], found["50 components"] = full, less
        back = {}
        for c in f.X_train:
            block = [j for j, n in enumerate(names) if n.split("__", 1)[1] == c or n.split("__", 1)[1].startswith(c + "_")]
            s = aucs(y, ridge(np.hstack([small, Z[:, block]]), T, np.hstack([small_valid, V[:, block]]), 300.0))
            back[c] = {q: s[q] - less[q] for q in CLASSES}
        found["50 components: ROC-AUC gained by giving back one column"] = {
            q: dict(sorted(((c, b[q]) for c, b in back.items()), key=lambda t: -t[1])[:6]) for q in CLASSES}
        # Added after the first run: the discharge columns repair most of the loss, but are the rare destinations the reason?
        # For each code: its share of rows, how much of its variance 50 components keep, and what giving back only this code gains.
        found["50 components: single discharge codes"] = {}
        for j in [j for j, n in enumerate(names) if n.split("__", 1)[1].startswith("discharge_disposition_id_")]:
            s = aucs(y, ridge(np.hstack([small, Z[:, [j]]]), T, np.hstack([small_valid, V[:, [j]]]), 300.0))
            kept = (pca.vectors[j, :50] ** 2 * pca.values[:50]).sum() / (pca.vectors[j] ** 2 * pca.values).sum()
            found["50 components: single discharge codes"][names[j].rsplit("_id_", 1)[1]] = {
                "share of rows": Z[:, j].mean(), "variance kept": kept, **{f"gain {q}": s[q] - less[q] for q in CLASSES}}
        # Does compression lose signal because the variance of a column is small? Kept variance of every 0/1 column by how common it is.
        hot = np.array([j for j, n in enumerate(names) if n.startswith("onehot")])
        kept = ((pca.vectors[hot, :50] ** 2 * pca.values[:50]).sum(axis=1) / np.maximum((pca.vectors[hot] ** 2 * pca.values).sum(axis=1), 1e-12))
        rare = np.minimum(Z[:, hot].mean(axis=0), 1 - Z[:, hot].mean(axis=0))
        found["50 components: median variance kept of 0/1 columns, by share of the rarer value"] = {
            t: [int(g.sum()), np.median(kept[g])] for t, g in (("under 1%", rare < 0.01), ("1-5%", (rare >= 0.01) & (rare < 0.05)), ("5-20%", (rare >= 0.05) & (rare < 0.2)), ("over 20%", rare >= 0.2)) if g.any()}
        # Lecture: compression removes noise. That should help most when there are few patients.
        people = patients_of(f.X_train)
        ids = np.random.default_rng(SEED).permutation(np.unique(people))
        few = np.isin(people, ids[:len(ids) // 10])
        p = Components().fit(f.X_train[few])
        A, B = p.transform(f.X_train[few]), p.transform(f.X_valid)
        found["a tenth of the patients: ROC-AUC <30 by components and penalty"] = {
            str(q): {str(d): roc_auc_score(y == "<30", (B[:, :d] @ weights(A, T[few], p.values, q)[:d])[:, 2]) for d in (10, 20, 50, 100, 200, 300, len(p.values))}
            for q in (1.0, 30.0, 100.0, 300.0, 1000.0)}
        out[f"fold {f.number}"] = found
    return out
