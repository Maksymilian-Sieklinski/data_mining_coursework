"""k-means groups patients by how strongly each column acts on them in a trained RBF kernel. Only the table given to k-means differs from the
experiment with groups made of effects: a strength does not depend on the patient's own value of the column."""
import numpy as np

from common.data import CLASSES
from experiments.ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    apply, aucs, controls, fit_groups, kmeans, predict, ridge, separate, tables_for, targets)

NAME = "ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """In `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
groups made of effects gained as much from their levels alone as from levels and weights (0.0082 and 0.0075 for NO), and groups cut from the kernel's own score did as
well: they pass on the kernel's prediction. An effect mixes how strongly a column acts with the patient's own value, so they never tested whether patients who need the
same weights can be grouped. Strengths test exactly that. More useful than more themes of effects, because it decides whether our explanation of
why clusters fail (they do not say how effects change) is enough."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher on every fold than with groups of look-alike patients. (A control of the previous experiment, 20 groups with fixed settings, already
points this way: 0.0063 against 0.0028 over the additive model. The uncertain part is the reason.)
Why: (1) patients of one group need similar weights, so separate weights in these groups describe combinations better than in groups of look-alikes.
(2) What is still missing to the kernel is lost because every group has to learn its weights from its own patients.
Wrong if: ROC-AUC of NO is equal or lower on any fold. Reason 1 is wrong if, with 20 groups, the step from levels to levels and weights gains no more than in groups of look-alikes on any
fold, or if weights fitted without noise (to the kernel's score instead of the classes) do not reproduce at least 0.10 more of what the kernel changes than those of look-alikes.
Reason 2 is wrong if weights fitted without noise gain less than half of what is missing to the additive model that knows the kernel's score."""
COMPARE_TO = ["kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 7, 8]
MEMORY_GB = 12
GPU = True
KEEP_MODELS = True


def fit(X_train, y_train):
    return fit_groups(X_train, y_train, "strength")


def without_noise(f, n=20):
    """Weights fitted to a finished score instead of the classes: what could the groups express if learning were easy?"""
    m, y, T = f.model, f.y_valid.to_numpy(), targets(f.y_train)
    F, G = m["unseen"], tables_for(m, f.X_valid)
    (M, U, S), (N, V, R) = m["parts"].split(f.X_train), m["parts"].split(f.X_valid)
    none, none_valid = np.zeros((len(M), 0), np.float32), np.zeros((len(N), 0), np.float32)
    additive = ridge(M, none, T, [300.0])[300.0]
    i, j = np.triu_indices(S.shape[1])
    P, Q = S[:, i] * S[:, j], R[:, i] * R[:, j]
    products = ridge(M, P, T, [10000.0])[10000.0]
    aims = {"the kernel": (F["score"].astype(float), G["score"].astype(float)), "products of 60 components": (apply(products, M, P), apply(products, N, Q))}
    out = {}
    for aim, (s, s_valid) in aims.items():
        base = ridge(M, none, s, [30.0])[30.0]
        left = s_valid - apply(base, N, none_valid)
        plain = aucs(y, apply(additive, N, none_valid))
        r = {"gain of the score itself": [aucs(y, s_valid)[c] - plain[c] for c in CLASSES]}
        sets = {}
        for name, A, B in (("strengths", F["strength"], G["strength"]), ("look-alikes", U, V), ("effects", F["effect"], G["effect"])):
            c = kmeans(A, n)
            g, h, k = c.labels_, c.predict(B), c.n_clusters
            sets[f"{name}: levels"] = separate(S, g, k, False), separate(R, h, k, False)
            sets[f"{name}: levels and weights"] = separate(S, g, k), separate(R, h, k)
        sets["products of 60 components"] = P, Q
        for name, (A, B) in sets.items():
            z = apply(ridge(M, A, s, [30.0])[30.0], N, B)
            r[f"{name}: share of the change reproduced"] = 1 - ((s_valid - z) ** 2).sum(0) / (left ** 2).sum(0)
            r[f"{name}: gain in ROC-AUC"] = [aucs(y, z)[c] - plain[c] for c in CLASSES]
        out[f"20 groups, fitted to {aim}"] = r
    return out


def explain(folds):
    out = controls(folds, "strength")
    for f in folds:
        out[f"fold {f.number}"]["without noise"] = without_noise(f)
    return out
