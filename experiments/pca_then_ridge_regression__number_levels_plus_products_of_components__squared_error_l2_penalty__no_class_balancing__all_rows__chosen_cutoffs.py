"""Additive ridge regression plus all products of a few principal components: compression makes every pair affordable."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, brief, choose, pairs, targets)
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import columns_with_levels
from explorations.principal_components_and_kmeans_clusters__compared_with_readmission_under_three_scalings import SCALINGS, Scaled

NAME = "pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: adding all products and squares of the leading principal components raises ROC-AUC of NO on every fold,
compared with the same additive ridge regression without them.
Why: all products of 900 columns are too many, but a few components mix all columns, so their products cover combinations of
everything with few weights. For NO, products of columns helped through hundreds of small effects, which such mixtures can
describe. For <30 the gain came from the discharge destination, and 50 components keep only about a tenth of the variance of died
and rehabilitation, so <30 should gain less than half of what chosen products of columns gave (0.006).
Wrong if: ROC-AUC of NO is equal or lower on any fold. The reason is wrong if products of as many random directions help NO as
much, if <30 gains 0.003 or more, or if adding products of the discharge codes with the components does not raise <30 by 0.002."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 8]
MEMORY_GB = 10
GPU = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SIZES = [5, 20, 40, 60, 100]    # the first run stopped at 60, which won in every fold, so 100 was added (and 10 dropped)
OFF = 1e9
PENALTIES = [100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, OFF]    # for products; OFF removes them
MAIN = 300.0    # chosen by the additive ridge regression in 3 of 5 folds, and by the products model in 4
CODES = ["11", "22", "3", "6", "18", "2", "5"]    # discharge: died, rehabilitation, nursing facility, home care, unknown, other hospital, other care


class Space:
    """Leading directions of the columns. power = 0: plain PCA. power > 0: each column is first multiplied by the size of
    its ridge weight to this power, and all columns together keep their total variance."""
    def __init__(self, power=0.0, kind="leading"):
        self.power, self.kind = power, kind

    def fit(self, X, T):
        self.main = columns_with_levels(X).fit(X)
        self.columns = Scaled(SCALINGS[0]).fit(X)
        Z = self.columns.transform(X)
        C = (Z.T @ Z).astype(np.float64) / len(Z)
        self.size = np.ones(len(C))
        if self.power or self.kind == "shuffled weights":
            w = np.linalg.solve(C * len(Z) + MAIN * np.eye(len(C)), Z.T.astype(np.float64) @ (T - T.mean(axis=0))) / T.std(axis=0)
            size = np.sqrt((w ** 2).sum(axis=1)) ** self.power
            if self.kind == "shuffled weights":
                size = np.random.default_rng(SEED).permutation(size)
            self.size = size * np.sqrt(np.trace(C) / (np.diag(C) * size ** 2).sum())
        self.C = C * self.size[:, None] * self.size
        values, vectors = np.linalg.eigh(self.C)
        self.values, self.vectors = values[::-1][:max(SIZES)], vectors[:, ::-1][:, :max(SIZES)]
        if self.kind == "random":    # directions that ignore the variance, stretched to the variances of the leading ones
            Q = np.linalg.qr(np.random.default_rng(SEED).normal(size=self.vectors.shape))[0]
            self.vectors = Q * np.sqrt(self.values / np.maximum((Q * (self.C @ Q)).sum(axis=0), 1e-12))
        i, j = np.triu_indices(max(SIZES))
        order = np.argsort(j, kind="stable")    # so that the products of the first d components come first
        self.i, self.j = i[order], j[order]
        return self

    def components(self, X):
        return (self.columns.transform(X) * self.size.astype(np.float32)) @ self.vectors.astype(np.float32)

    def transform(self, X):
        S, M = self.components(X), self.main.transform(X)
        M = np.asarray(M.todense() if hasattr(M, "todense") else M, dtype=np.float32)
        return np.hstack([M, S[:, self.i] * S[:, self.j]])

    def width(self, Z):
        return Z.shape[1] - len(self.i)


def count(d):
    return d * (d + 1) // 2


def grams(Z, T):
    """Centred X'X and X'y, added up in blocks of rows on the graphics card."""
    mean, base = Z.mean(axis=0, dtype=np.float64), T.mean(axis=0)
    m = torch.as_tensor(mean, dtype=torch.float32, device=DEVICE)
    G = torch.zeros((Z.shape[1], Z.shape[1]), dtype=torch.float64, device=DEVICE)
    right = torch.zeros((Z.shape[1], 3), dtype=torch.float64, device=DEVICE)
    for k in range(0, len(Z), 8000):
        A = torch.as_tensor(Z[k:k + 8000], device=DEVICE) - m
        G += (A.T @ A).double()
        right += (A.T @ torch.as_tensor(T[k:k + 8000] - base, dtype=torch.float32, device=DEVICE)).double()
    return G, right, mean, base


def solve(g, keep, penalty):
    """Ridge regression on the first `keep` columns, with one penalty per column."""
    G, right, mean, base = g
    A = G[:keep, :keep].clone()
    A.diagonal().add_(torch.as_tensor(penalty, dtype=torch.float64, device=DEVICE))
    w = np.zeros((len(G), 3))
    w[:keep] = torch.cholesky_solve(right[:keep], torch.linalg.cholesky(A)).cpu().numpy()
    return w, base - mean @ w


def solve_size(g, main, d, penalty):
    if penalty == OFF:
        return solve(g, main, np.full(main, MAIN))
    return solve(g, main + count(d), np.r_[np.full(main, MAIN), np.full(count(d), penalty)])


def settings():
    return [(d, q) for d in SIZES for q in PENALTIES if q != OFF] + [(SIZES[0], OFF)]


def fit_products(X_train, y_train, power):
    T = targets(y_train)
    held_out = {s: np.zeros((len(T), 3)) for s in settings()}
    for a, b in inner_splits(X_train, y_train, 3):
        space = Space(power).fit(X_train.iloc[a], T[a])
        Z = space.transform(X_train.iloc[a])
        g, main = grams(Z, T[a]), space.width(Z)
        del Z
        H = space.transform(X_train.iloc[b])
        for d, q in held_out:
            w, c = solve_size(g, main, d, q)
            held_out[d, q][b] = H @ w + c
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    d, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    space = Space(power).fit(X_train, T)
    Z = space.transform(X_train)
    return {"space": space, "weights": solve_size(grams(Z, T), space.width(Z), d, q), "size": d, "penalty": q,
            "factors": tried[best]["factors"], "tried": tried}


def fit(X_train, y_train):
    return fit_products(X_train, y_train, 0.0)


def outputs(model, X):
    return model["space"].transform(X) @ model["weights"][0] + model["weights"][1]


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def aucs(y, s):
    return {c: roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}


def gains(space, f, T, y, chosen=None, penalties=(1000.0, 10000.0, 100000.0)):
    """ROC-AUC gained over the additive model with the same main penalty, by number of components and penalty."""
    Z, V = space.transform(f.X_train), space.transform(f.X_valid)
    g, main = grams(Z, T), space.width(Z)
    del Z
    w, c = solve_size(g, main, 5, OFF)
    plain = aucs(y, V @ w + c)
    out = {}
    for d, q in [(d, q) for d in SIZES for q in penalties] + ([chosen] if chosen else []):
            w, c = solve_size(g, main, d, q)
            out["chosen settings" if (d, q) == chosen else f"{d} components, penalty {q:.0f}"] = {k: v - plain[k] for k, v in aucs(y, V @ w + c).items()}
    return out, plain


def kept(space, d):
    """Share of the variance of single discharge codes held by the first d directions."""
    names = list(space.columns.names)
    out = {}
    for code in CODES + ["1"]:
        n = f"discharge_disposition_id_{code}"
        if n in names:
            j = names.index(n)
            out[code] = (space.vectors[j, :d] ** 2 * space.values[:d]).sum() / space.C[j, j]
    return out


def describe(f, other=None):
    m, y, T = f.model, f.y_valid.to_numpy(), targets(f.y_train)
    space, d, q = m["space"], m["size"], m["penalty"]
    found = {"chosen components": d, "chosen penalty": q, "chosen factors": m["factors"],
             "inner: urgency, ROC-AUC NO, >30, <30, best penalty, by components": {
                 str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (k, p), t in m["tried"].items() if k == e and p != OFF) for e in SIZES},
             "inner urgency without products": m["tried"][SIZES[0], OFF]["urgency"],
             "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
             "variance of discharge codes kept": {str(e): kept(space, e) for e in SIZES},
             "share of variance kept": {str(e): space.values[:e].sum() / np.trace(space.C) for e in SIZES},
             "main columns of the first 6 directions": [[f"{space.columns.names[j]} {space.vectors[j, i]:+.2f}" for j in np.argsort(-np.abs(space.vectors[:, i] * np.sqrt(np.diag(space.C))))[:6]] for i in range(6)]}
    q = 10000.0 if q == OFF else q
    found["gain"], found["additive"] = gains(space, f, T, y, (d, q))
    # Products handed to the wrong patients.
    random = np.random.default_rng(SEED)
    Z, V = space.transform(f.X_train), space.transform(f.X_valid)
    main = space.width(Z)
    Z[:, main:], V[:, main:] = Z[random.permutation(len(Z)), main:], V[random.permutation(len(V)), main:]
    w, c = solve_size(grams(Z, T), main, d, q)
    found["gain with products of the wrong patients"] = {k: v - found["additive"][k] for k, v in aucs(y, V @ w + c).items()}
    # Discharge codes multiplied with the chosen components, next to the products of components.
    del Z, V
    def more(X, products=True):
        Z, S = space.transform(X), space.components(X)[:, :d]
        codes = np.column_stack([(X["discharge_disposition_id"] == k).to_numpy(np.float32) for k in CODES])
        return np.hstack([Z[:, :main + (count(d) if products else 0)], (codes[:, :, None] * S[:, None, :]).reshape(len(X), -1)])
    for name, products in (("products of components and of discharge codes with components", True), ("only products of discharge codes with components", False)):
        Z, V = more(f.X_train, products), more(f.X_valid, products)
        g = grams(Z, T)
        found[f"gain of {name}"] = {}
        for r in (100.0, 1000.0, 10000.0):
            penalty = np.r_[np.full(main, MAIN), np.full(count(d) if products else 0, q), np.full(len(CODES) * d, r)]
            w, c = solve(g, Z.shape[1], penalty)
            found[f"gain of {name}"][str(r)] = {k: v - found["additive"][k] for k, v in aucs(y, V @ w + c).items()}
    return found


def explain(folds):
    products = load(COMPARE_TO[1])
    out = {}
    for f in folds:
        found, y, T = describe(f), f.y_valid.to_numpy(), targets(f.y_train)
        found["gain of products of random directions"] = gains(Space(0.0, "random").fit(f.X_train, T), f, T, y)[0]
        p = aucs(y, products.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy())
        found["gain of chosen products of columns"] = {c: p[c] - found["additive"][c] for c in CLASSES}
        out[f"fold {f.number}"] = found
    return out
