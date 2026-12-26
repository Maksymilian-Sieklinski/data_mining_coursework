"""PCA of what a trained RBF kernel says about each patient: the effect of every column beyond an additive model is compressed to a few themes, and these few
numbers are added to an additive ridge regression. No products and no kernel in the final model."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from experiments.ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, Parts, apply, aucs, brief, choose, choose_factors, pairs, ridge, tables_for, targets, unseen)
from experiments.ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Themes
from experiments.ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import pairs_behind

NAME = "ridge_then_rbf_kernel_then_pca_of_effects_of_columns_then_ridge_regression__number_levels_plus_effect_themes__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """A control in `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
surprised us: only 5 themes of effects, without any product, gained as much over the additive model as the whole kernel (0.0115 for NO, 0.0118 for >30, 0.0088 for <30), and still added
0.0011 to 0.0018 when the kernel's own score was already a column. Kernel PCA needed hundreds of directions of the same kernel. It was a control inside another
experiment, so it needs its own test with its own choice of settings. More useful than other modulators, because it asks how many themes the combinations really have."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of >30 is higher on every fold than with 1,000 components of kernel PCA after removing single columns.
Why: (1) kernel PCA orders directions by how much patients differ, the effects are ordered by how much they change a prediction, so a handful of themes holds what matters.
(2) They add to the kernel's own score because the kernel trusts all combinations equally (one penalty), while the themes let each kind of combination get its own weight.
Wrong if: ROC-AUC of >30 is equal or lower on any fold. Reason 1 is wrong if 5 themes give less than 90% of the gain (average of the three classes) of 50 themes. Reason 2 is wrong if themes do not
raise ROC-AUC of >30 on every fold when the kernel's score is a column, or if no column among the six with the largest effects gets, on all 5 folds, a weight that is more than 1.25 times or less than 0.8 times
the weight the kernel gives it (both weights fitted in the same way on the same training patients, to the classes and to the kernel's score)."""
COMPARE_TO = ["ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 8]
MEMORY_GB = 10
GPU = True
KEEP_MODELS = True

THEMES = [1, 2, 3, 5, 10, 20, 50]
PENALTIES = [30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]


def fit(X_train, y_train):
    T, F = targets(y_train), unseen(X_train, y_train)
    held_out = {(d, q): np.zeros((len(T), 3)) for d in THEMES for q in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        parts, t = Parts(X_train.iloc[a], T[a]), Themes().fit(F["effect"][a], max(THEMES))
        M, N = parts.split(X_train.iloc[a])[0], parts.split(X_train.iloc[b])[0]
        H, J = t.place(F["effect"][a]), t.place(F["effect"][b])
        for d in THEMES:
            found = ridge(M, H[:, :d], T[a], PENALTIES)
            for q in PENALTIES:
                held_out[d, q][b] = apply(found[q], N, J[:, :d])
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, "squared error": float(((p - T) ** 2).sum(1).mean()),
                    **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    d, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    parts, t = Parts(X_train, T), Themes().fit(F["effect"], max(THEMES))
    M = parts.split(X_train)[0]
    return {"parts": parts, "themes": t, "d": d, "penalty": q, "factors": tried[best]["factors"], "tried": tried,
            "weights": ridge(M, t.place(F["effect"])[:, :d], T, [q])[q], "unseen": F, "index": X_train.index, "data": (X_train, y_train), "new": {}}


def outputs(model, X):
    M = model["parts"].split(X)[0]
    return apply(model["weights"], M, model["themes"].place(tables_for(model, X)["effect"])[:, :model["d"]])


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explain(folds):
    out = {}
    for f in folds:
        m, y, T, d, q = f.model, f.y_valid.to_numpy(), targets(f.y_train), f.model["d"], f.model["penalty"]
        F, G = m["unseen"], tables_for(m, f.X_valid)
        M, N = m["parts"].split(f.X_train)[0], m["parts"].split(f.X_valid)[0]
        spread = F["score"].std(0)
        Ms, Ns = np.hstack([M, F["score"] / spread]), np.hstack([N, G["score"] / spread])
        none, none_valid = np.zeros((len(M), 0), np.float32), np.zeros((len(N), 0), np.float32)
        plain, plain_s = (aucs(y, apply(ridge(A, none, T, [300.0])[300.0], B, none_valid)) for A, B in ((M, N), (Ms, Ns)))
        found = {"chosen themes": d, "chosen penalty": q, "chosen factors": m["factors"],
                 "inner: urgency, ROC-AUC NO, >30, <30, best penalty by themes": {str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (k, p), t in m["tried"].items() if k == e) for e in THEMES},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "additive": plain, "additive with the kernel's score": plain_s, "kernel alone": aucs(y, G["score"]),
                 "variation of the effects held by 1, 2, 3, 5, 10, 20, 50 themes": m["themes"].values.cumsum()[[e - 1 for e in THEMES]] / m["themes"].values.sum()}
        H, J = m["themes"].place(F["effect"]), m["themes"].place(G["effect"])
        gains = {}
        for e in THEMES:
            for base, A, B, p in (("", M, N, plain), (", over the additive model with the kernel's score", Ms, Ns, plain_s)):
                a = aucs(y, apply(ridge(A, H[:, :e], T, [300.0])[300.0], B, J[:, :e]))
                gains[f"{e} themes{base}"] = [a[c] - p[c] for c in CLASSES]
        # As few numbers, but chosen without knowing what matters for the prediction: random directions of the same table.
        rng = np.random.default_rng(0)
        for e in (5, 20):
            r = []
            for _ in range(5):
                Q = np.linalg.qr(rng.normal(size=(F["effect"].shape[1], e)))[0].astype(np.float32)
                A, B = (F["effect"] - m["themes"].mean) @ Q, (G["effect"] - m["themes"].mean) @ Q
                a = aucs(y, apply(ridge(M, A / A.std(), T, [300.0])[300.0], N, B / A.std()))
                r.append([a[c] - plain[c] for c in CLASSES])
            gains[f"{e} random directions of the effects, average of 5 draws"] = np.mean(r, 0)
        found["gain in ROC-AUC (NO, >30, <30)"] = gains

        # Reason 2: how much does the kernel trust the combinations of a column, and how much do the classes say it should?
        names = kernel_columns(f.X_train)
        E = F["effect"].reshape(len(M), len(names), 3)
        size = (E ** 2).mean(0).sum(1)
        top = np.argsort(-size)[:6]
        trust = {}
        for t, c in enumerate(CLASSES):
            A = np.column_stack([E[:, j, t] for j in top] + [np.delete(E[:, :, t], top, axis=1).sum(1)])
            A = A / A.std()
            real, kernel = (ridge(M, A, Z, [30.0])[30.0][0][-A.shape[1]:, t] for Z in (T, F["score"].astype(float)))
            trust[c] = {names[j]: [real[i], kernel[i]] for i, j in enumerate(top)} | {"all other columns together": [real[-1], kernel[-1]]}
        found["weight of a column's effects fitted to the classes, and to the kernel's score"] = trust
        found["columns of the themes (share, weights for NO, >30, <30)"] = [
            {names[j]: [float((W[j] ** 2).sum()), *W[j]] for j in np.argsort(-(W ** 2).sum(1))[:5]}
            for W in (m["themes"].V[:, k].reshape(len(names), 3) * np.sqrt(m["themes"].values[0]) for k in range(5))]
        found["pairs of columns behind the first 5 themes"] = pairs_behind(f.X_train, f.X_valid, torch.as_tensor(H[:, :5] - H[:, :5].mean(0)), torch.as_tensor(J[:, :5] - H[:, :5].mean(0)), 5)
        found["class shares by fifth of each theme"] = [[[float((y[g] == c).mean()) for c in CLASSES] for g in np.array_split(np.argsort(J[:, k]), 5)] for k in range(5)]
        out[f"fold {f.number}"] = found
    return out


def kernel_columns(X):
    """Order of the columns inside the kernel: numbers first."""
    return [c for c in X if X[c].dtype != object] + [c for c in X if X[c].dtype == object]
