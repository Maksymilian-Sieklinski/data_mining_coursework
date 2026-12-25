"""Additive ridge regression plus the leading components of kernel PCA, on all rows. The kernel matrix is never stored: its leading
eigenvectors are found by multiplying a block of vectors with it again and again, which gives the kernel PCA solution itself."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from explorations.directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum import leading
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, NAMES, OneDistance, aucs, by_group, choose_factors, distances, gpu, groups_of, line, squared_error, targets)
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import columns_with_levels

NAME = "ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share`
beat ordinary PCA by 0.011 on 20,000 rows, but more than half of its gain for NO and >30 survived when each component was replaced by curves of single
columns. So part of what looked like combinations is something an additive model with number levels does more cheaply. The model gets
those levels here, and all rows, so that whatever the components add beyond them is combinations. More useful now than trying other classifiers on the
components, which would inherit the same waste."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of >30 is higher than that of the additive model with number levels on every fold, and lower than that of kernel ridge on
every fold.
Why: (a) components after about the 50th hold combinations of columns, which the additive model lacks; (b) most of the components are spent on
repeating single columns, and those combinations are spread over more directions than the 1,000 that are kept.
Wrong if: it is not higher than the additive model on every fold, or not lower than kernel ridge on every fold. Reason (a) is wrong if the first 50 components
give more than half of the gain of 1,000. Reason (b) is wrong if the gain has levelled off, so that going from 500 to 1,000 components adds less than a tenth
of it."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5, 6, 8]
MEMORY_GB = 8
GPU = True

WIDTHS = [0.125, 0.25, 0.5, 1.0]    # times the median squared distance; extended downwards twice, because the smallest had won in all folds (2 lost in all)
SIZES = [20, 50, 100, 200, 500, 1000]
PENALTIES = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
MAIN = 300.0                        # penalty of the additive part, as chosen by the additive model in 3 of 5 folds


class Components:
    """Leading directions of the kernel. remove=True: first takes out of the feature space everything that a sum of single columns, each
    with any curve, can express. Ordinary kernel PCA only takes out the mean (centring); this takes out a regression."""

    def __init__(self, width, remove):
        self.width, self.remove = width, remove

    def fit(self, sim, Z, F, d):
        """Z: weighted columns. F: single columns with a column of ones, for the same rows."""
        self.real, self.Z = self.width * sim.typical, Z
        self.F = F if self.remove else F[:, -1:]
        # An orthonormal basis of the single columns. One-hot columns depend on each other, and inverting their matrix directly would
        # multiply rounding errors by a thousand; directions without any variation are dropped instead.
        G = sum(part.double().T @ part.double() for part in self.F.split(8000))
        e, U = torch.linalg.eigh(G)
        self.R = U[:, e > 0.01] / e[e > 0.01].sqrt()
        N = torch.cat([(part.double() @ self.R).float() for part in self.F.split(8000)])

        def without(P):
            for _ in range(2):              # twice, because one pass in 32 bits leaves a little behind
                P = P - N @ (N.T @ P)
            return P

        self.values, V, self.steps, self.error = leading(lambda P: without(self.kernel(Z, without(P))), len(Z), d, d // 2, most=25, tolerance=0.05)
        self.V = without(V)
        S = self.kernel(Z, self.V)          # what single columns say about K V, to be taken out for new rows as well
        self.W = N.T @ S
        return self

    def kernel(self, B, P):
        return torch.cat([torch.exp_(distances(b, self.Z).div_(-2 * self.real)) @ P for b in B.split(2000)])

    def place(self, B, F):
        """Components of new rows, scaled so that training rows have length 1 per component."""
        return (self.kernel(B, self.V) - ((F if self.remove else F[:, -1:]).double() @ self.R).float() @ self.W) / self.values


def single(columns, X):
    M = columns.transform(X)
    M = np.asarray(M.todense() if hasattr(M, "todense") else M, dtype=np.float32)
    return torch.cat([gpu(M), torch.ones(len(M), 1, device=DEVICE)], 1)


class Joint:
    """Ridge regression on single columns (penalty MAIN) and components (their own penalty), for many settings at once."""

    def __init__(self, F, V, values, T):
        self.f, self.root = F.shape[1], values.clamp(min=1e-6).sqrt()
        D = torch.cat([F, V * self.root], 1)
        self.G = torch.zeros(D.shape[1], D.shape[1], dtype=torch.float64, device=DEVICE)
        for part in D.split(8000):
            self.G += part.double().T @ part.double()
        self.right = D.double().T @ T.double()

    def solve(self, d, penalty):
        n = min(self.f + d, len(self.G))      # a quick check has fewer components
        G = self.G[:n, :n].clone()
        p = torch.full((n,), MAIN, dtype=torch.float64, device=DEVICE)
        p[self.f - 1], p[self.f:] = 1e-6, penalty
        G.diagonal().add_(p)
        return torch.linalg.solve(G, self.right[:n])

    def outputs(self, w, F, Z):
        d = len(w) - self.f
        return (torch.cat([F, Z[:, :d] * self.root[:d]], 1).double() @ w).cpu().numpy()


def prepare(X, y):
    T = targets(y)
    sim, columns = OneDistance().fit(X, T), columns_with_levels(X).fit(X)
    return sim, columns, sim.transform(X)["Z"], single(columns, X), T


def fit_components(X, y, remove, widths=WIDTHS):
    held_out, T_all = {}, targets(y)
    for a, b in inner_splits(X, y, 3):
        sim, columns, Z, F, T = prepare(X.iloc[a], y.iloc[a])
        Z_v, F_v = sim.transform(X.iloc[b])["Z"], single(columns, X.iloc[b])
        for w in widths:
            space = Components(w, remove).fit(sim, Z, F, min(SIZES[-1], len(Z) // 3))
            joint, C = Joint(F, space.V, space.values, gpu(T)), space.place(Z_v, F_v)
            for d in SIZES:
                for p in PENALTIES:
                    held_out.setdefault((w, d, p), np.zeros((len(X), 3)))[b] = joint.outputs(joint.solve(d, p), F_v, C)
            del space, joint, C
            torch.cuda.empty_cache()
    tried = {k: squared_error(T_all, S) for k, S in held_out.items()}
    best = min(tried, key=tried.get)
    factors, inner = choose_factors(y, held_out[best])
    sim, columns, Z, F, T = prepare(X, y)
    space = Components(best[0], remove).fit(sim, Z, F, min(SIZES[-1], len(Z) // 3))
    joint = Joint(F, space.V, space.values, gpu(T))
    model = {"sim": sim, "columns": columns, "space": space, "joint": joint, "w": joint.solve(*best[1:]), "best": best, "factors": factors,
             "tried": tried, "inner urgency": inner, "shares": T.mean(0),
             "inner ROC-AUC, best penalty for each number": {
                 d: [str(k := min((k for k in tried if k[1] == d), key=tried.get)), tried[k], *aucs(y, held_out[k])] for d in SIZES}}
    for name in ("Z", "F", "V"):            # models of all folds are kept, so they wait outside the graphics card
        setattr(space, name, getattr(space, name).cpu())
    return model


def back(space):
    for name in ("Z", "F", "V"):
        setattr(space, name, getattr(space, name).to(DEVICE))
    return space


def fit(X_train, y_train):
    return fit_components(X_train, y_train, False)


def place(m, X):
    space, F = back(m["space"]), single(m["columns"], X)
    return F, space.place(m["sim"].transform(X)["Z"], F)


def predict(m, X):
    F, C = place(m, X)
    s = m["joint"].outputs(m["w"], F, C)
    m["space"].Z, m["space"].F, m["space"].V = m["space"].Z.cpu(), m["space"].F.cpu(), m["space"].V.cpu()
    return NAMES[(s * m["factors"]).argmax(axis=1)], s


def by_number(m, F, C, y, penalty):
    """Ranking with the first d components at one penalty. d = 0 is the additive model."""
    joint, out = m["joint"], {}
    for d in [0, *SIZES]:
        out[d] = aucs(y, joint.outputs(joint.solve(d, penalty), F, C))
    return out


def describe(f):
    m, y, space = f.model, f.y_valid.to_numpy(), f.model["space"]
    F, C = place(m, f.X_valid)
    d = m["best"][1]
    fitted = m["joint"].outputs(m["w"], space.F if space.remove else single(m["columns"], f.X_train), space.V)
    found = {"order of the numbers": "ROC-AUC NO, >30, <30", "width, components, penalty": m["best"], "factors": m["factors"],
             "steps and largest relative error of a direction": [space.steps, space.error],
             "inner: setting, squared error, ROC-AUC NO, >30, <30, by number of components": m["inner ROC-AUC, best penalty for each number"],
             "inner squared error, best for each width": {w: min(v for k, v in m["tried"].items() if k[0] == w) for w in WIDTHS},
             "training ROC-AUC": aucs(f.y_train, fitted), "ranking": line(y, f.class_scores, m["shares"]),
             "by number of components, penalty 3": by_number(m, F, C, y, 3.0),
             "eigenvalue number": {k: float(space.values[k - 1]) for k in [1, 2, 5, 10, *SIZES] if k <= len(space.values)}}
    # How much of each component can single columns say, for patients not used in training?
    train_F = space.F if space.remove else single(m["columns"], f.X_train)
    G = (train_F.T @ train_F).double()
    G.diagonal().add_(1.0)
    W = torch.linalg.solve(G, (train_F.T @ space.V).double()).float()
    left = 1 - ((C - F @ W) ** 2).sum(0) / (C ** 2).sum(0)
    edges = [0, *SIZES]
    found["share of components explained by single columns, on validation patients"] = {
        f"{a + 1}-{b}": float(left[a:b].mean()) for a, b in zip(edges[:-1], edges[1:])}
    return found, F, C


def explain(folds):
    kernel, additive, out = load(COMPARE_TO[1]), load(COMPARE_TO[0]), {}
    columns = [f"score {c}" for c in CLASSES]
    for f in folds:
        found, F, C = describe(f)
        m, y = f.model, f.y_valid.to_numpy()
        groups = groups_of(f.X_valid)
        for name, s in (("this model", f.class_scores), ("kernel ridge", kernel.loc[f.X_valid.index, columns].to_numpy()),
                        ("additive", additive.loc[f.X_valid.index, columns].to_numpy())):
            found[f"{name}: ranking"] = line(y, s, m["shares"])
            found[f"{name}: within groups"] = by_group(y, s, groups)
        out[f"fold {f.number}"] = found
        del F, C
        torch.cuda.empty_cache()
    return out
