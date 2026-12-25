"""Kernel PCA of what single columns cannot say: before the leading directions are looked for, everything that a sum of single columns (each
with any curve) can express is taken out of the feature space. Then ridge on number levels plus these components, on all rows."""
from itertools import combinations

import numpy as np
import torch

from common.data import CLASSES
from common.predictions import load
from experiments.ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    SIZES, Components, Joint, aucs, by_group, describe, fit_components, gpu, groups_of, line, place, targets, predict as place_and_choose)

NAME = "ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """In `ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
single columns explained 96% of components 1 to 20 and still 59% of components 101 to 200, so ordinary kernel PCA spends its best places on what the additive part
already says, and only 17% of its gain for >30 came from the first 50 components. This attacks that waste directly. More useful than keeping more
components, which only moves towards kernel ridge, and than another classifier, which would get the same components."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of >30 is higher on every fold than with components of ordinary kernel PCA.
Why: when everything that single columns can say is taken out before the directions are looked for, no component is spent on it, so the same 1,000
places hold more combinations of columns.
Wrong if: ROC-AUC of >30 is equal or lower on any fold. The reason is wrong if single columns still explain more than 5% of the new components on validation
patients, or if with 100 components (penalty 3) the gain in ROC-AUC of >30 over the additive model is less than twice that of ordinary kernel PCA. If the
second check fails, the combinations are not hidden behind the single columns but really spread thinly."""
COMPARE_TO = ["ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5, 6, 8]
MEMORY_GB = 8
GPU = True
KEEP_MODELS = True


def fit(X_train, y_train):
    return fit_components(X_train, y_train, True)


def predict(m, X):
    return place_and_choose(m, X)


def coded(X, X_v):
    """Every column as whole numbers; numbers are cut into at most 6 groups at training quantiles, categories under 200 rows are joined."""
    out = {}
    for c in X:
        if X[c].dtype != object:
            edges = np.unique(np.quantile(X[c], [1 / 6, 1 / 3, 1 / 2, 2 / 3, 5 / 6]))
            out[c] = [np.searchsorted(edges, R[c], side="left") for R in (X, X_v)]
        else:
            counts = X[c].value_counts()
            code = {v: i + 1 for i, v in enumerate(counts.index[counts >= 200])}
            out[c] = [R[c].map(code).fillna(0).to_numpy(int) for R in (X, X_v)]
    return out


def pairs_behind(X, X_v, V, C, most=10):
    """For each of the first components, the pairs of columns whose combinations (mean per combination on training rows) explain most of it on
    validation patients. Single columns explain nothing by construction, so this is what the direction is about."""
    codes = coded(X, X_v)
    V, C = V[:, :most].cpu().numpy(), C[:, :most].cpu().numpy()
    found = []
    for a, b in combinations(codes, 2):
        size = max(codes[b][0].max(), codes[b][1].max()) + 1
        cell, cell_v = codes[a][0] * size + codes[b][0], codes[a][1] * size + codes[b][1]
        n = max(cell.max(), cell_v.max()) + 1
        rows = np.bincount(cell, minlength=n)
        share = []
        for k in range(V.shape[1]):
            mean = np.bincount(cell, V[:, k], minlength=n) / (rows + 20)
            share.append(1 - ((C[:, k] - mean[cell_v]) ** 2).sum() / (C[:, k] ** 2).sum())
        found.append((a, b, share))
    return [[f"{a} with {b}: {s[k]:.2f}" for a, b, s in sorted(found, key=lambda t: -t[2][k])[:4]] for k in range(V.shape[1])]


def surprise(f, F_v, C):
    """Added after the first complete run, in which the prediction was refuted on all folds. Were the repeats of single columns useful, because
    they let columns that matter escape the common penalty of the additive part? Or do the new directions rest on a few unusual patients?"""
    m, y, space = f.model, f.y_valid.to_numpy(), f.model["space"]
    T = gpu(targets(f.y_train))
    sim, F, Z = m["sim"], space.F, space.Z
    other = Components(m["best"][0], False).fit(sim, Z, F, SIZES[-1] if len(Z) > 3 * SIZES[-1] else len(Z) // 3)
    O = other.place(sim.transform(f.X_valid)["Z"], F_v)
    N = (F.double() @ space.R).float()
    link = N.T @ other.V
    single, single_v = N @ link, (F_v.double() @ space.R).float() @ link
    r, q = space.values.clamp(min=1e-6).sqrt(), other.values.clamp(min=1e-6).sqrt()
    sets = {"new components": (space.V * r, C * r), "ordinary components": (other.V * q, O * q),
            "single-column part of ordinary components": (single * q, single_v * q),
            "rest of ordinary components": ((other.V - single) * q, (O - single_v) * q)}
    sets["new components and single-column part of ordinary ones"] = tuple(
        torch.cat([a, b], 1) for a, b in zip(sets["new components"], sets["single-column part of ordinary components"]))
    found, none = {}, None
    for name, (V, V_v) in sets.items():
        joint = Joint(F, V, torch.ones(V.shape[1], device=V.device), T)
        if none is None:
            none = [aucs(t, joint.outputs(joint.solve(0, 1.0), G, W)) for t, G, W in ((f.y_train, F, V), (y, F_v, V_v))]
        for penalty in (3.0, 10.0):
            w = joint.solve(V.shape[1], penalty)
            gain = [np.subtract(aucs(t, joint.outputs(w, G, W)), base) for t, G, W, base in
                    ((f.y_train, F, V, none[0]), (y, F_v, V_v, none[1]))]
            found[f"{name}, penalty {penalty:.0f}: gain in ROC-AUC over the additive model, training then validation"] = gain
        del joint
    edges = [0, *SIZES]
    for name, V in (("new", space.V), ("ordinary", other.V)):
        top = max(1, len(V) // 100)
        share = (V ** 2).topk(top, dim=0).values.sum(0) / (V ** 2).sum(0)
        found[f"{name} components: share of their length held by 1% of patients"] = {
            f"{a + 1}-{b}": float(share[a:b].mean()) for a, b in zip(edges[:-1], edges[1:])}
    return found


def explain(folds):
    saved, out = {name: load(full) for name, full in zip(("ordinary kernel PCA", "additive", "kernel ridge"), COMPARE_TO)}, {}
    columns = [f"score {c}" for c in CLASSES]
    for f in folds:
        found, F, C = describe(f)
        m, y, groups = f.model, f.y_valid.to_numpy(), groups_of(f.X_valid)
        for name, s in (("this model", f.class_scores), *((n, t.loc[f.X_valid.index, columns].to_numpy()) for n, t in saved.items())):
            found[f"{name}: ranking"] = line(y, s, m["shares"])
            found[f"{name}: within groups"] = by_group(y, s, groups)
        found["pairs of columns behind the first 10 components"] = pairs_behind(f.X_train, f.X_valid, m["space"].V, C)
        found.update(surprise(f, F, C))
        out[f"fold {f.number}"] = found
        del F, C
        torch.cuda.empty_cache()
    return out
