"""What a trained RBF kernel says about each patient, column by column, and whether its combinations of columns follow a few themes.

The RBF kernel is a product over the original columns: K(x, a) = k_1(x_1, a_1) k_2(x_2, a_2) ... So the prediction for patient x with column j set to
any other value v can be calculated exactly, without a new model: sum over training patients a of alpha_a K(x, a) k_j(v, a_j) / k_j(x_j, a_j).
Two tables of patients by columns come out of this (each for the three classes):
  effect:    prediction minus the average prediction when column j takes the values of the other training patients, minus the same number averaged
             over the training patients with the same value of j. An additive model leaves only zeros.
  strength:  how strongly column j acts on this patient, whatever value it has: the predictions over all values v, projected on the usual curve of the
             column (the average over patients). An additive model gives every patient the same strength, so the average is subtracted."""
import numpy as np
import torch

from common.data import CLASSES, patients_of
from common.folds import SEED, assign_folds
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import columns_with_levels
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import apply, solve as solve_ridge
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, OneDistance, aucs, distances, gpu, raw, targets, train)

NAME = "combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients"
MOTIVATED_BY = """Kernel PCA found the combinations of columns spread over hundreds of directions, but it looks for directions in which patients differ. A PCA of
what each destination would change found three themes. So the spread may come from describing patients instead of what matters for them. Before
clusters are built on this, we must know whether such themes exist and are real. This was more useful first than an experiment, because groups
made of noise would fail for a reason that says nothing about the idea."""
MODE = "BROAD"
QUESTION = """If PCA is given the effect of each column on a patient, or the strength with which the column acts on the patient, do the combinations form a few themes?
Fixed before running: 'a few themes' means that the first 5 components hold at least half of the variation that two kernels trained on different patients agree on.
A theme 'matches' if its scores for the same new patients correlate by at least 0.8 with those of one theme found with the other kernel.
Themes count as real only if the kernels agree on clearly more variation than two kernels trained on simulated classes that follow an additive model, because
an RBF kernel makes some combinations by itself (its prediction fades for unusual patients)."""
MEMORY_GB = 8
GPU = True

SETTING, PENALTY = (1.0,), 3.0      # width and penalty chosen on inner splits in all 5 folds of the kernel experiment
RARE = 50


class Opened:
    """A trained kernel, taken apart by original column."""

    def __init__(self, model, X_train):
        self.model, sim = model, model["sim"]
        self.v = 2 * model["setting"][0] * sim.typical
        self.A = model["rows"]["Z"].to(DEVICE)
        numbers = list(sim.encoder.transformers_[0][2])
        texts, hot = list(sim.encoder.transformers_[1][2]), sim.encoder.transformers_[1][1]
        sizes = [1] * len(numbers) + [len(c) - (0 if i is None else len(i) - 1) for c, i in zip(hot.categories_, hot.infrequent_categories_)]
        assert sum(sizes) == self.A.shape[1]
        self.names, self.numeric = numbers + texts, len(numbers)
        ends = np.cumsum(sizes)
        self.block = [slice(e - s, e) for s, e in zip(sizes, ends)]
        self.levels, self.shares, codes, at = [], [], [], 0
        self.places = []
        for b in self.block:
            values, code, n = torch.unique(self.A[:, b], dim=0, return_inverse=True, return_counts=True)
            self.levels.append(values)
            self.shares.append(n / n.sum())
            codes.append(code)
            self.places.append(slice(at, at + len(values)))
            at += len(values)
        self.total = at
        alpha = model["alpha"].to(DEVICE)
        self.H = torch.zeros(len(self.A), at * 3, device=DEVICE)      # row weights, sorted by the value each training patient has in each column
        rows = torch.arange(len(self.A), device=DEVICE)
        for code, p in zip(codes, self.places):
            for t in range(3):
                self.H[rows, (p.start + code) * 3 + t] = alpha[:, t]
        self.alpha = alpha
        self.between = [torch.exp(-distances(u, u) / self.v) for u in self.levels]
        self.spread = gpu(np.sqrt(model["shares"] * (1 - model["shares"])))
        self.groups = [self._groups(j) for j in range(len(self.names))]
        self._learn(X_train)

    def _groups(self, j):
        """Values of numeric columns with under 50 patients share one group, as the rare values of the other columns already do."""
        n = self.shares[j] * len(self.A)
        g = torch.arange(len(n), device=DEVICE)
        if j < self.numeric:
            g[n < RARE] = len(n)
        return g

    def parts(self, Z, size=1500):
        """For blocks of patients: prediction, and for every column what each value of the training patients contributes when column j is left out."""
        for z in torch.split(Z, size):
            D = distances(z, self.A) / self.v
            K = torch.exp(-D)
            W = (K @ self.H).view(len(z), self.total, 3)
            f = K @ self.alpha
            for j, (b, p) in enumerate(zip(self.block, self.places)):
                d = distances(z[:, b], self.levels[j]) / self.v
                far = (d.max(1).values > 50).nonzero().ravel()          # too far for division in 32 bits: leave the column out before exp
                W[:, p] *= torch.exp(d.clamp(max=50))[:, :, None]
                for i in range(0, len(far), 200):
                    r = far[i:i + 200]
                    self.far += len(r)
                    left = torch.exp(-(D[r] - distances(z[r][:, b], self.A[:, b]) / self.v).clamp(min=0))
                    W[r, p] = (left @ self.H[:, p.start * 3:p.stop * 3]).view(len(r), -1, 3)
            yield z, f, W

    def _learn(self, X_train):
        """The usual curve of every column (from 6,000 training patients) and the average effect by value (from all training patients)."""
        self.far = 0
        some = self.A[torch.as_tensor(np.random.default_rng(SEED).permutation(len(self.A))[:6000], device=DEVICE)]
        mean = sum(W.sum(0) for _, _, W in self.parts(some)) / len(some)
        self.effect_map = torch.zeros(self.total, device=DEVICE)
        self.strength_map = torch.zeros(self.total, 3, device=DEVICE)
        self.usual, self.curves = torch.zeros(len(self.names), 3, device=DEVICE), []
        for j, p in enumerate(self.places):
            q, B = self.shares[j], self.between[j]
            self.effect_map[p] = q @ B
            curve = B @ mean[p]
            curve = curve - q @ curve
            sd = (q @ curve ** 2).sqrt()
            self.usual[j] = sd
            self.strength_map[p] = B.T @ (q[:, None] * curve) / sd.clamp(min=1e-9)
            self.curves.append(curve)
        self.usual = self.usual / self.spread
        effect, own, strength = self._tables(self.A)
        self.by_value = []
        for j in range(len(self.names)):
            m = int(self.groups[j].max()) + 1
            total = torch.zeros(m, 3, device=DEVICE).index_add_(0, own[:, j], effect[:, j])
            self.by_value.append(total / torch.bincount(own[:, j], minlength=m).clamp(min=1)[:, None])
        self.mean_strength = strength.mean(0)

    def _tables(self, Z):
        E, O, S = [], [], []
        for z, f, W in self.parts(Z):
            e = torch.stack([f - torch.einsum("c,nct->nt", self.effect_map[p], W[:, p]) for p in self.places], 1)
            s = torch.stack([torch.einsum("ct,nct->nt", self.strength_map[p], W[:, p]) for p in self.places], 1)
            o = torch.stack([g[distances(z[:, b], u).argmin(1)] for b, u, g in zip(self.block, self.levels, self.groups)], 1)
            E.append(e / self.spread), S.append(s / self.spread), O.append(o)
        return torch.cat(E), torch.cat(O), torch.cat(S)

    def tables(self, Z):
        """Effects and strengths beyond an additive model, both patients x columns x classes, in units of the spread of each class."""
        effect, own, strength = self._tables(Z)
        average = torch.stack([m[own[:, j]] for j, m in enumerate(self.by_value)], 1)
        return {"effect": effect - average, "strength": strength - self.mean_strength}

    def forget(self):
        del self.H


def additive_scores(X, y):
    columns = columns_with_levels(X)
    Z = columns.fit_transform(X)
    return apply(solve_ridge(Z, targets(y), [300.0])[300.0], Z)


def simulated(X, y):
    """Classes drawn from an additive model with weights learned from the real classes: nothing in them comes from combinations."""
    p = np.clip(additive_scores(X, y), 0.005, None)
    p /= p.sum(1, keepdims=True)
    u = np.random.default_rng(SEED).random(len(p))
    return np.array(CLASSES)[(u[:, None] > p.cumsum(1)[:, :2]).sum(1)]


def themes(M):
    M = M - M.mean(0)
    values, vectors = torch.linalg.eigh((M.T @ M).double() / len(M))
    return values.flip(0).cpu().numpy(), vectors.flip(1).float()


def explained_by_column(score, X):
    """Share of the variation of a theme that each single column of the patient explains (numbers in at most 10 groups)."""
    out, s = {}, score - score.mean()
    for c in X:
        x = X[c]
        g = np.unique(np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1])), x), return_inverse=True)[1] if x.dtype != object else np.unique(x, return_inverse=True)[1]
        n = np.bincount(g)
        r = 1 - ((s - (np.bincount(g, s) / n)[g]) ** 2).sum() / (s ** 2).sum()
        out[c] = float(1 - (1 - r) * (len(s) - 1) / max(len(s) - len(n), 1))
    return dict(sorted(out.items(), key=lambda t: -t[1])[:6])


def check(opened, X, rows=40, others=400):
    """The same effects by brute force: put the values of other patients into a column and predict again."""
    rng = np.random.default_rng(SEED)
    Z, A = opened.model["sim"].transform(X.iloc[:rows])["Z"], opened.A
    effect, _, _ = opened._tables(Z)
    worst = {}
    for name in ("discharge_disposition_id", "number_inpatient", "diag_1", "number_emergency", "insulin"):
        j = opened.names.index(name)
        b, q = opened.block[j], opened.shares[j]
        total = torch.zeros(rows, 3, device=DEVICE)
        for i, u in enumerate(opened.levels[j]):
            changed = Z.clone()
            changed[:, b] = u
            total += q[i] * (torch.exp(-distances(changed, A) / opened.v) @ opened.alpha)
        slow = (torch.exp(-distances(Z, A) / opened.v) @ opened.alpha - total) / opened.spread
        worst[name] = [float((slow - effect[:, j]).abs().max()), float(effect[:, j].abs().mean())]
    return worst


def explore(X, y):
    y = np.asarray(y)
    part = assign_folds(patients_of(X), y, 5, SEED + 2)
    A, B, C = np.isin(part, [0, 1]), np.isin(part, [2, 3]), part == 4
    halves = {"A": A, "B": B}
    out = {"rows": {"A": int(A.sum()), "B": int(B.sum()), "new patients": int(C.sum())}}
    for kind, labels in (("real classes", y), ("simulated additive classes", simulated(X, y))):
        found, new = {}, {}
        for h, rows in halves.items():
            m = train(X[rows], labels[rows], OneDistance, SETTING, PENALTY)
            o = Opened(m, X[rows])
            Z = m["sim"].transform(X[C])["Z"]
            new[h] = {k: v.reshape(len(v), -1) for k, v in o.tables(Z).items()}
            found[f"kernel {h}"] = {"ROC-AUC on new patients": aucs(labels[C], raw(m, X[C])), "patients x columns left out before exp": o.far,
                                    "usual strength of the columns": {n: o.usual[j].cpu().numpy() for j, n in enumerate(o.names) if o.usual[j].max() > 0.02}}
            if h == "A" and kind == "real classes":
                found["effects by brute force: largest difference, average size"] = check(o, X[C])
            names = o.names
            o.forget()
            del o, m
            torch.cuda.empty_cache()
        n = int(C.sum())
        first = torch.as_tensor(np.isin(np.arange(n), np.random.default_rng(SEED).permutation(n)[:n // 2]), device=DEVICE)
        for table in ("effect", "strength"):
            a, b = new["A"][table], new["B"][table]
            a, b = a - a.mean(0), b - b.mean(0)
            r = {"variation of the table: kernel A, kernel B": [float((t ** 2).sum(1).mean()) for t in (a, b)],
                 "variation both agree on": float((a * b).sum(1).mean())}
            # Themes from the first half of the new patients, measured on the second half as what the two kernels agree on.
            values, V = themes(torch.cat([a[first], b[first]]))
            both = ((a[~first] @ V) * (b[~first] @ V)).mean(0).cpu().numpy()
            for k in (1, 2, 3, 5, 10, 20, 50):
                r[f"first {k} themes: share of variation, share of what both agree on"] = [values[:k].sum() / values.sum(), both[:k].sum() / both.sum()]
            r["one theme alone: agreement of the two kernels (correlation)"] = [float(torch.corrcoef(torch.stack([a[~first] @ V[:, k], b[~first] @ V[:, k]]))[0, 1]) for k in range(10)]
            # Every kernel finds its own themes.
            Va, Vb = themes(a[first])[1][:, :10], themes(b[first])[1][:, :10]
            sa, sb = a[~first] @ Va, b[~first] @ Vb
            link = torch.corrcoef(torch.cat([sa, sb], 1).T)[:10, 10:].abs().cpu().numpy()
            r["themes found separately: best partner and correlation of scores"] = [[int(link[k].argmax()) + 1, link[k].max()] for k in range(10)]
            r["themes found separately: similarity of the weights with that partner"] = [float((Va[:, k] @ Vb[:, link[k].argmax()]).abs()) for k in range(10)]
            shuffled = b[torch.as_tensor(np.random.default_rng(SEED).permutation(n), device=DEVICE)]
            r["variation both agree on, patients of kernel B shuffled"] = float((a * shuffled).sum(1).mean())
            X_new, second = X[C], (~first).cpu().numpy()
            W = V[:, :6].view(len(names), 3, 6)
            r["themes"] = []
            for k in range(6):
                size = (W[:, :, k] ** 2).sum(1)
                top = size.argsort(descending=True)[:6].cpu().numpy()
                s = ((a + b) / 2 @ V[:, k]).cpu().numpy()
                r["themes"].append({"columns (share of the theme, weights for NO, >30, <30)": {names[j]: [float(size[j]), *W[j, :, k].cpu().numpy()] for j in top},
                                    "what the patient's columns explain of it": explained_by_column(s, X_new),
                                    "class shares by fifth of the theme": [[float((labels[C][g] == c).mean()) for c in CLASSES] for g in np.array_split(np.argsort(s), 5)]})
            # Yardstick: which columns hold the agreed variation?
            agreed = (a * b).mean(0).view(len(names), 3).sum(1).cpu().numpy()
            r["share of the agreed variation by column"] = {names[j]: agreed[j] / agreed.sum() for j in np.argsort(-agreed)[:10]}
            found[table] = r
        out[kind] = found
    return out
