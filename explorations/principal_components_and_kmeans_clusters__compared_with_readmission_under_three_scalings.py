"""Does structure found without labels (directions of large variance, groups of similar visits) line up with readmission?"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, mutual_info_score, normalized_mutual_info_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES
from common.folds import SEED, outer_folds

NAME = "principal_components_and_kmeans_clusters__compared_with_readmission_under_three_scalings"
QUESTION = """Do the directions along which visits vary most, and the groups k-means finds, carry information about readmission? How does
that depend on the scaling of the 0/1 columns? What are the clusters about, and are they stable?"""
MEMORY_GB = 6
VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]
SCALINGS = ["0/1 columns as they are", "every column to variance 1", "every original column to variance 1"]
K = [2, 5, 10, 20, 50, 100, 200, 500]


class Scaled:
    """Numbers scaled to variance 1 (visit counts as logarithms), the rest one-hot, then one of three scalings of the 0/1 columns.
    Everything is centred, so a plain matrix comes out."""
    def __init__(self, scaling):
        self.scaling = scaling

    def raw(self, X):
        N = X[self.numbers].to_numpy(np.float32).copy()
        for j, c in enumerate(self.numbers):
            if c in VISITS:
                N[:, j] = np.log1p(N[:, j])
        return np.hstack([N, self.hot.transform(X[self.texts]).toarray().astype(np.float32)])

    def fit(self, X):
        self.numbers = [c for c in X if X[c].dtype != object]
        self.texts = [c for c in X if X[c].dtype == object]
        self.hot = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist").fit(X[self.texts])
        Z = self.raw(X)
        self.names = np.concatenate([self.numbers, self.hot.get_feature_names_out(self.texts)])
        # get the block of every column from the encoder itself, because names can be prefixes of each other
        sizes = [len(c) - (0 if i is None else len(i) - 1) for c, i in zip(self.hot.categories_, self.hot.infrequent_categories_)]
        self.block = np.concatenate([np.arange(len(self.numbers)), len(self.numbers) + np.repeat(np.arange(len(sizes)), sizes)])
        assert len(self.block) == Z.shape[1] == len(self.names)
        self.mean, variance = Z.mean(axis=0, dtype=np.float64), Z.var(axis=0, dtype=np.float64)
        scale = np.ones(len(variance))
        n = len(self.numbers)
        one = 1 / np.sqrt(np.maximum(variance, 1e-12))
        one[variance < 1e-9] = 0
        if self.scaling == SCALINGS[1]:
            scale = one
        elif self.scaling == SCALINGS[2]:
            total = np.bincount(self.block, variance)[self.block]
            scale = np.where(total > 1e-9, 1 / np.sqrt(np.maximum(total, 1e-12)), 0)
        scale[:n] = one[:n]
        self.scale = scale
        return self

    def transform(self, X):
        return ((self.raw(X) - self.mean) * self.scale).astype(np.float32)


def directions(Z):
    values, vectors = np.linalg.eigh((Z.T @ Z).astype(np.float64) / len(Z))
    order = np.argsort(values)[::-1]
    good = values[order] > values.max() * 1e-7
    return values[order][good], vectors[:, order][:, good].astype(np.float32)


def shares(groups, T, k, extra=20):
    """Class shares of every group, pulled towards the overall shares by 20 extra rows."""
    n = np.bincount(groups, minlength=k)[:, None]
    s = np.column_stack([np.bincount(groups, T[:, i], minlength=k) for i in range(3)])
    return (s + extra * T.mean(axis=0)) / (n + extra)


def information(P, T):
    """ROC-AUC per class, and the reduction of the cross-entropy against always giving the class shares (in %)."""
    base = -(T * np.log(T.mean(axis=0))).sum(axis=1).mean()
    return {**{f"ROC-AUC {c}": roc_auc_score(T[:, i], P[:, i]) for i, c in enumerate(CLASSES)},
            "cross-entropy removed, %": 100 * (1 + (T * np.log(P)).sum(axis=1).mean() / base)}


def binned(column):
    return pd.factorize(pd.qcut(column, 5, duplicates="drop"))[0] if column.dtype != object else pd.factorize(column)[0]


def explore(X, y):
    T = np.column_stack([(y == c).to_numpy(float) for c in CLASSES])
    random = np.random.default_rng(SEED)
    out = {}
    folds = outer_folds(X, y)[:2]
    # Yardstick: groups made by one or two original columns.
    out["groups made by original columns"] = {}
    for columns in (["discharge_disposition_id"], ["number_inpatient"], ["diag_1"], ["discharge_disposition_id", "number_inpatient"]):
        g = pd.factorize(X[columns].astype(str).agg(" ".join, axis=1))[0]
        r = [information(shares(g[a], T[a], g.max() + 1)[g[b]], T[b]) for a, b in folds]
        out["groups made by original columns"][" and ".join(columns)] = {"groups": int(g.max() + 1), **{k: np.mean([q[k] for q in r]) for k in r[0]}}
    for scaling in SCALINGS:
        found = {}
        # 1. Principal components, all rows. Components are uncorrelated, so their R squared for a 0/1 target add up.
        columns = Scaled(scaling).fit(X)
        Z = columns.transform(X)
        values, vectors = directions(Z)
        S = Z @ vectors
        n = len(S)
        r2 = (((S.T @ (T - T.mean(axis=0))) / n) ** 2 / values[:, None] / T.var(axis=0))
        real = r2 - (1 - r2.sum(axis=0)) / n    # what a component without information would get by chance is removed
        found["components"] = len(values)
        steps = [d for d in (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600) if d < len(values)] + [len(values)]
        found["first d components: share of variance, share of linear signal for NO, >30, <30"] = {
            str(d): [values[:d].sum() / values.sum(), *(real[:d].sum(axis=0) / real.sum(axis=0))] for d in steps}
        found["R squared of all components, chance removed: NO, >30, <30"] = real.sum(axis=0)
        best = np.argsort(real[:, 2])[::-1][:10]
        found["10 most informative components for <30: rank by variance, share of signal, main columns"] = [
            [int(j) + 1, real[j, 2] / real[:, 2].sum(), [f"{columns.names[q]} {vectors[q, j]:+.2f}" for q in np.argsort(-np.abs(vectors[:, j]))[:5]]] for j in best]
        found["first 5 components: main columns"] = [[f"{columns.names[q]} {vectors[q, j]:+.2f}" for q in np.argsort(-np.abs(vectors[:, j]))[:7]] for j in range(5)]
        # 2. k-means clusters, trained on the training folds and used on the validation fold.
        found["clusters"] = {}
        for k in K:
            rows = []
            for a, b in folds:
                m = KMeans(k, n_init=2, max_iter=60, random_state=SEED).fit(Z[a])
                g, h = m.labels_, m.predict(Z[b])
                p = shares(g, T[a], k)
                size = np.bincount(g, minlength=k) / len(g)
                large = p[size * len(g) >= min(200, size.max() * len(g)), 2]
                rows.append({**information(p[h], T[b]), "variance inside clusters": m.inertia_ / (Z[a] ** 2).sum(),
                             "largest cluster": size.max(), "clusters under 0.5% of rows": int((size < 0.005).sum()),
                             "lowest and highest share of <30 in clusters of 200 or more": [large.min(), large.max()]})
            entry = {q: np.mean([r[q] for r in rows], axis=0) for q in rows[0]}
            if k in (5, 20, 100):
                a, b = folds[0]
                half = random.permutation(a)
                one, two = (KMeans(k, n_init=2, max_iter=60, random_state=SEED).fit(Z[q]).predict(Z[b]) for q in np.array_split(half, 2))
                entry["agreement of clusters from two halves (1 same, 0 chance)"] = adjusted_rand_score(one, two)
                m = KMeans(k, n_init=2, max_iter=60, random_state=SEED).fit(Z[a]).labels_
                about = {c: normalized_mutual_info_score(m, binned(X[c].iloc[a])) for c in X}
                entry["what clusters are about: shared information with columns"] = dict(sorted(about.items(), key=lambda q: -q[1])[:8])
                entry["shared information with readmitted"] = normalized_mutual_info_score(m, y.iloc[a])
            found["clusters"][str(k)] = entry
        out[scaling] = found
    return out
