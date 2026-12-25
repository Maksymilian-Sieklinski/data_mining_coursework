"""The RBF kernel is an endless sum: single columns, products of two, of three, and so on. Here the sum stops after products of two."""
import numpy as np
import torch
from scipy.stats import spearmanr

from common.data import CLASSES
from common.predictions import load
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    DEVICE, OneDistance, aucs, by_group, fit_with, gpu, groups_of, line, predict, raw, squared_error, standard, targets, train)

NAME = "ridge_then_kernel_ridge_regression_rbf_kernel_cut_after_combinations_of_two_columns__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """Two kernels built from our findings gained almost nothing, and the check on the first showed why: the general distance already holds what the
destination changes (taking that out costs 0.006 ROC-AUC of <30). So the question becomes what the general kernel holds. This was more useful than
building a third similarity, because it says which ones can still add something."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 differs from that of the complete RBF kernel by less than 0.002 on every fold.
Why: (1) exp(-|x-z|^2 / 2s) = n(x) n(z) (1 + x.z/s + (x.z/s)^2/2 + (x.z/s)^3/6 + ...). The width that wins is about the typical distance, where the later terms are
small. So the kernel that wins is almost a polynomial of degree 2, and needs no resemblance in many columns at once. (2) What it holds beyond
single columns is therefore pairs of columns, and the pairs that matter most for <30 include the discharge destination.
Wrong if: the difference is 0.002 or more on any fold. Reason 1 is wrong if stopping after single columns loses less than 0.004 on average, or if
adding products of three gains on every fold. Reason 2 is wrong if, on average over the folds, removing the pairs of the destination with other groups of
columns from the finished model costs less ROC-AUC of <30 than removing all pairs without the destination."""
LECTURES = [1, 2, 5, 6]
MEMORY_GB = 8
GPU = True

WIDTHS = [0.25, 0.5, 1.0, 2.0, 4.0]
GROUPS = {"destination": ["discharge_disposition_id"],
          "way of recording": ["admission_type_id", "admission_source_id", "payer_code", "medical_specialty"],
          "earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"],
          "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"],
          "person": ["race", "gender", "age", "weight"], "treatment": []}


class CutKernel(OneDistance):
    """Every power of x.z is a valid kernel (polynomial, L6), so are their sum with positive factors and its product with n(x) n(z)."""
    degree = 2

    def fit(self, X, T):
        super().fit(X, T)
        self.middle = (self.encoder.transform(X) * self.weights).mean(axis=0)    # does not change any distance, only where the sum is centred
        return self

    def transform(self, X):
        return {"Z": gpu(self.encoder.transform(X) * self.weights - self.middle)}

    def blocks(self, b, a, settings):
        G = b["Z"] @ a["Z"].T
        nb, na = (b["Z"] ** 2).sum(1), (a["Z"] ** 2).sum(1)
        for s in settings:
            v = s[0] * self.typical
            total, term = 1 + G / v, G / v
            for j in range(2, self.degree + 1):
                term = term * G / (v * j)
                total += term
            yield s, total.mul_(torch.exp(-nb / (2 * v))[:, None]).mul_(torch.exp(-na / (2 * v))[None, :])


class SingleColumns(CutKernel):
    degree = 1


class ThreeColumns(CutKernel):
    degree = 3


def fit(X_train, y_train):
    return fit_with(X_train, y_train, CutKernel, [(w,) for w in WIDTHS])


def group_numbers(names):
    out = []
    for n in names:
        column = n.split("__", 1)[1]
        out.append(next((i for i, cs in enumerate(GROUPS.values()) if any(column == c or column.startswith(c + "_") for c in cs)), len(GROUPS) - 1))
    return np.array(out)


def opened(model, X):
    """The finished model written out: a constant, one weight per column and one per pair of columns. Returns the part of every pair of groups."""
    sim, v = model["sim"], model["setting"][0] * model["sim"].typical
    A, x = model["rows"]["Z"].to(DEVICE), model["alpha"].to(DEVICE)
    Z = sim.transform(X)["Z"]
    c = x * torch.exp(-(A ** 2).sum(1) / (2 * v))[:, None]
    n = torch.exp(-(Z ** 2).sum(1) / (2 * v))[:, None]
    g = torch.as_tensor(group_numbers(sim.encoder.get_feature_names_out()), device=DEVICE)
    parts = {"constant": n * c.sum(0), "single columns": n * (Z @ (A.T @ c)) / v}
    pairs = [A.T @ (A * c[:, i:i + 1]) / (2 * v * v) for i in range(3)]
    names = list(GROUPS)
    for i in range(len(names)):
        for j in range(i, len(names)):
            a, b = g == i, g == j
            twice = 1 if i == j else 2
            parts[names[i], names[j]] = torch.stack([twice * n[:, 0] * ((Z[:, a] @ B[a][:, b]) * Z[:, b]).sum(1) for B in pairs], 1)
    return {k: p.cpu().numpy() for k, p in parts.items()}


def explain(folds):
    columns, general, out = [f"score {c}" for c in CLASSES], load(COMPARE_TO[0]), {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = standard(f)
        old = general.loc[f.X_valid.index, columns].to_numpy()
        found["complete RBF kernel: ranking"] = line(y, old, m["shares"])
        found["complete RBF kernel: within groups"] = by_group(y, old, groups_of(f.X_valid))
        found["rank correlation with the complete kernel: NO, >30, <30"] = [spearmanr(s[:, i], old[:, i])[0] for i in range(3)]

        # Reason 1: stop earlier or later. Each degree gets three penalties, and the best is taken on the validation fold, in favour of all degrees alike.
        for name, make in (("single columns only", SingleColumns), ("up to two columns", CutKernel), ("up to three columns", ThreeColumns), ("complete", OneDistance)):
            found[f"{name}, same width, by penalty"] = {}
            for p in (m["penalty"] / 3, m["penalty"], m["penalty"] * 3):
                z = raw(train(f.X_train, f.y_train, make, m["setting"], p), f.X_valid)
                found[f"{name}, same width, by penalty"][f"{p / m['penalty']:.2f} times"] = [*aucs(y, z), squared_error(targets(y), z)]

        # Reason 2: open the model.
        parts = opened(m, f.X_valid)
        whole = sum(parts.values()) + m["shares"]
        found["largest difference between the opened model and its predictions"] = float(np.abs(whole - s).max())
        pairs = [k for k in parts if isinstance(k, tuple)]

        def without(removed):
            z = whole - sum(parts[k] - parts[k].mean(0) for k in removed)
            return [a - b for a, b in zip(aucs(y, z), aucs(y, whole))]

        found["change of ROC-AUC (NO, >30, <30) without: all pairs"] = without(pairs)
        found["change of ROC-AUC (NO, >30, <30) without: pairs of destination with other groups"] = without([k for k in pairs if (k[0] == "destination") != (k[1] == "destination")])
        found["change of ROC-AUC (NO, >30, <30) without: all pairs without destination"] = without([k for k in pairs if "destination" not in k])
        for k in pairs:
            found[f"pair {k[0]} x {k[1]}: change of ROC-AUC without it; spread of its part"] = [without([k]), (parts[k].std(0))]
        found["spread of the part of single columns"] = parts["single columns"].std(0)
        out[f"fold {f.number}"] = found
    return out
