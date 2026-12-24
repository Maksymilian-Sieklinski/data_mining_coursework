"""How much of readmission can the columns explain at best? Estimated from pairs of almost identical visits."""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.folds import SEED, inner_splits, outer_folds

NAME = "outcomes_of_most_similar_patients__compared_with_what_ridge_regression_expects"
QUESTION = """If two different patients look almost the same, how much more alike are their outcomes than those of two random patients, and is that
more than a linear model already expects? For two visits with the same columns, the covariance of their outcomes equals the variance of
the true probability, which is the most any model could explain. If it is not above what ridge regression explains, the columns lack the
information; if it is, the model misses it. Asked for returning against NO, <30 against the rest, and <30 against >30 among returning visits."""
MEMORY_GB = 6
GPU = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANKS = {"most similar": (0, 1), "2nd to 5th": (1, 5), "6th to 20th": (5, 20), "21st to 100th": (20, 100)}


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts))


def nearest(B, A, k):
    """Positions in A and squared distances of the k rows most similar to each row of B."""
    A = torch.as_tensor(A, dtype=torch.float32, device=DEVICE)
    near, dist = [], []
    for b in torch.as_tensor(B, dtype=torch.float32, device=DEVICE).split(3000):
        d = (b * b).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2 * b @ A.T
        top = torch.topk(d, k, largest=False)
        near.append(top.indices.cpu().numpy())
        dist.append(top.values.clamp(min=0).cpu().numpy())
    return np.concatenate(near), np.concatenate(dist)


def covariance(a, b):
    return float(((a - a.mean()) * (b - b.mean())).mean())


def explore(X, y):
    questions = {"returning against NO": (np.ones(len(y), bool), (y != "NO").to_numpy()),
                 "<30 against the rest": (np.ones(len(y), bool), (y == "<30").to_numpy()),
                 "<30 against >30, returning visits only": ((y != "NO").to_numpy(), (y == "<30").to_numpy())}
    if len(X) == 91589:
        splits = outer_folds(X, y)
    else:    # quick check
        splits = inner_splits(X, y)
    out = {}
    for name, (use, label) in questions.items():
        rows = {metric: [] for metric in ("equal columns", "columns times square root of ridge weights")}
        explained = []
        for train, valid in splits:
            train, valid = train[use[train]], valid[use[valid]]
            t = label[train].astype(float)
            enc = encoder(X).fit(X.iloc[train])
            A, V = enc.transform(X.iloc[train]), enc.transform(X.iloc[valid])
            model = Ridge(alpha=100.0).fit(A, t)
            f, v = model.predict(V), label[valid].astype(float)
            explained.append([1 - ((v - f) ** 2).mean() / v.var(), np.corrcoef(v, f)[0, 1] ** 2])
            for metric, w in zip(rows, (np.ones(A.shape[1]), np.sqrt(np.abs(model.coef_)))):
                Z = V * w
                spread = 2 * Z.var(axis=0).sum()    # average squared distance between two random visits
                # Pairs are formed inside the validation fold, between groups that share no patient. So neither the ridge
                # model nor the weights of the columns have seen either visit of a pair.
                Xv, yv = X.iloc[valid], y.iloc[valid]
                for a, b in inner_splits(Xv, yv):
                    k = min(100, len(a))
                    near, dist = nearest(Z[b], Z[a], k)
                    other = np.random.default_rng(SEED).integers(0, len(a), (len(b), 1))
                    a_of = a[near]
                    rows[metric].append((v[b], v[a_of], f[b], f[a_of], dist / spread, v[a[other]], f[a[other]]))
        out[name] = {"visits": int(use.sum()), "share": float(label[use].mean()),
                     "ridge, share of variance explained on validation (R2, squared correlation), by fold": explained}
        for metric, parts in rows.items():
            own, others, fown, fothers, dist, rv, rf = (np.concatenate(p) for p in zip(*parts))
            variance, table = own.var(), {}

            def describe(o, n, fo, fn):
                n_visits = len(o)
                o2, fo2 = np.repeat(o, n.shape[1]), np.repeat(fo, n.shape[1])
                n, fn = n.ravel(), fn.ravel()
                real = covariance(o2, n) / variance
                per_visit = ((o2 - o2.mean()) * (n - n.mean()) / variance).reshape(n_visits, -1).mean(axis=1)
                # The same pairs, but with ridge scores: what it expects (both scores), and what it gets right (score and outcome).
                return {"outcomes agree": real, "standard error": per_visit.std() / np.sqrt(n_visits),
                        "ridge expects": covariance(fo2, fn) / variance,
                        "ridge score of one with outcome of other": (covariance(fo2, n) + covariance(o2, fn)) / 2 / variance,
                        # What is left after ridge: do the errors of ridge agree in similar patients?
                        "errors of ridge agree": covariance(o2 - fo2, n - fn) / variance}

            for r, (lo, hi) in RANKS.items():
                hi = min(hi, others.shape[1])
                table[r] = {"median distance / average": float(np.median(dist[:, lo:hi])),
                            **describe(own, others[:, lo:hi], fown, fothers[:, lo:hi])}
            table["random visit"] = describe(own, rv, fown, rf)
            order = np.argsort(dist[:, 0])
            table["most similar visit, by distance, closest to farthest fifth"] = [
                {"median distance / average": float(np.median(dist[q, 0])), **describe(own[q], others[q][:, :1], fown[q], fothers[q][:, :1])}
                for q in np.array_split(order, 5)]
            out[name][metric] = table
    return out
