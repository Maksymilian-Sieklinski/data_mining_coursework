"""PCA instead of k-means: the strengths with which columns act on a patient are compressed to a few themes, and the weights of 60 principal components of the
patient's columns change gradually along these themes, instead of jumping between groups."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments.ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, PENALTIES, Parts, apply, aucs, brief, choose, choose_factors, kmeans, pairs, ridge, separate, tables_for, targets, unseen)

NAME = "ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """In `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
separate weights gained the same in groups made of strengths as in groups of look-alikes (0.0029 and 0.0028 for NO beyond levels). Fitting without noise hardly helped
(0.0070 against 0.0063), so the groups do not fail for lack of patients: 20 groups can express only half of what the kernel changes. The strengths themselves are
real and lie along few themes. So the suspect is the cutting into groups. Replacing k-means by PCA changes only that. More useful than more or other groups."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher on every fold than with groups made of the same strengths.
Why: (1) strengths change gradually from patient to patient. A group replaces them by one value for all its patients, and all columns must share the same few cuts.
Weights that follow the themes keep the differences inside a group. (2) Few themes are enough, because 5 themes held 92% of the variation two kernels agreed on.
Wrong if: ROC-AUC of NO is equal or lower on any fold. Reason 1 is wrong if, for the same 5 themes, 20 k-means groups gain at least as much as the themes on average, or if themes fitted
without noise do not reproduce at least 0.10 more of what the kernel changes than those groups. Reason 2 is wrong if 5 themes give less than 80% of the gain of 20 themes.
Themes of strengths are nothing special if as many principal components of the patients' own columns in their place gain as much on average, and only pass on the kernel's
prediction if the themes without products give more than half of the gain."""
COMPARE_TO = ["ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5, 6, 8]
MEMORY_GB = 12
GPU = True
KEEP_MODELS = True

THEMES = [1, 2, 3, 5, 10, 20]


class Themes:
    """PCA without scaling the columns, because their units are already changes of the prediction. All themes are divided by the spread of the first."""

    def fit(self, F, most=max(THEMES)):
        self.mean = F.mean(0)
        C = np.cov((F - self.mean).T.astype(np.float64))
        values, vectors = np.linalg.eigh(C)
        self.values = values[::-1]
        self.V = (vectors[:, ::-1][:, :most] / np.sqrt(self.values[0])).astype(np.float32)
        return self

    def place(self, F):
        return (F - self.mean) @ self.V


def times(H, S):
    """The themes, then every product of a theme and a component."""
    return np.hstack([H, (H[:, :, None] * S[:, None, :]).reshape(len(H), -1)]).astype(np.float32)


def fit_themes(X_train, y_train, table):
    T, F = targets(y_train), unseen(X_train, y_train)
    held_out = {(d, q): np.zeros((len(T), 3)) for d in THEMES for q in PENALTIES}
    for a, b in inner_splits(X_train, y_train, 3):
        parts, t = Parts(X_train.iloc[a], T[a]), Themes().fit(F[table][a])
        (M, _, S), (N, _, R) = parts.split(X_train.iloc[a]), parts.split(X_train.iloc[b])
        H, J = t.place(F[table][a]), t.place(F[table][b])
        for d in THEMES:
            found, E = ridge(M, times(H[:, :d], S), T[a], PENALTIES), times(J[:, :d], R)
            for q in PENALTIES:
                held_out[d, q][b] = apply(found[q], N, E)
    tried = {}
    for s, p in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(p, FLOOR))
        tried[s] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, p[:, i]) for i, c in enumerate(CLASSES)}}
    d, q = best = max(tried, key=lambda s: tried[s]["urgency"])
    parts, t = Parts(X_train, T), Themes().fit(F[table])
    M, _, S = parts.split(X_train)
    return {"parts": parts, "themes": t, "d": d, "penalty": q, "factors": tried[best]["factors"], "tried": tried, "table": table,
            "weights": ridge(M, times(t.place(F[table])[:, :d], S), T, [q])[q], "unseen": F, "index": X_train.index, "data": (X_train, y_train), "new": {}}


def outputs(model, X):
    M, _, S = model["parts"].split(X)
    return apply(model["weights"], M, times(model["themes"].place(tables_for(model, X)[model["table"]])[:, :model["d"]], S))


def fit(X_train, y_train):
    return fit_themes(X_train, y_train, "strength")


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explain(folds):
    out = {}
    for f in folds:
        m, y, T, d, q = f.model, f.y_valid.to_numpy(), targets(f.y_train), f.model["d"], f.model["penalty"]
        F, G = m["unseen"], tables_for(m, f.X_valid)
        (M, U, S), (N, V, R) = m["parts"].split(f.X_train), m["parts"].split(f.X_valid)
        spread = F["score"].std(0)
        Ms, Ns = np.hstack([M, F["score"] / spread]), np.hstack([N, G["score"] / spread])
        none, none_valid = np.zeros((len(M), 0), np.float32), np.zeros((len(N), 0), np.float32)
        additive = ridge(M, none, T, [300.0])[300.0]
        plain, plain_s = aucs(y, apply(additive, N, none_valid)), aucs(y, apply(ridge(Ms, none, T, [300.0])[300.0], Ns, none_valid))
        found = {"chosen themes": d, "chosen penalty": q, "chosen factors": m["factors"],
                 "inner: urgency, ROC-AUC NO, >30, <30, best penalty by themes": {str(e): max((t["urgency"], t["ROC-AUC NO"], t["ROC-AUC >30"], t["ROC-AUC <30"], p) for (k, p), t in m["tried"].items() if k == e) for e in THEMES},
                 "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]), "pairs": pairs(y, f.class_scores),
                 "additive": plain, "additive with the kernel's score": plain_s, "kernel alone": aucs(y, G["score"]),
                 "variation of the strengths held by 1, 2, 3, 5, 10, 20 themes": m["themes"].values[:20].cumsum()[[e - 1 for e in THEMES]] / m["themes"].values.sum()}
        H, J = m["themes"].place(F["strength"]), m["themes"].place(G["strength"])
        e_themes = Themes().fit(F["effect"])
        scale = S[:, 0].std()
        rng = np.random.default_rng(SEED)
        Q = np.linalg.qr(rng.normal(size=(F["strength"].shape[1], 5)))[0]
        random_, random_valid = (F["strength"] - m["themes"].mean) @ Q, (G["strength"] - m["themes"].mean) @ Q
        c = kmeans(H[:, :5], 20)
        g, h, n = c.labels_, c.predict(J[:, :5]), c.n_clusters
        w, z = rng.permutation(len(H)), rng.permutation(len(J))
        sets = {f"{e} themes and products": (times(H[:, :e], S), times(J[:, :e], R)) for e in THEMES}
        sets |= {"5 themes only": (H[:, :5], J[:, :5]), "20 themes only": (H, J),
                 "20 groups of the same 5 themes: levels and weights": (separate(S, g, n), separate(R, h, n)),
                 "20 groups of the same 5 themes: levels": (separate(S, g, n, False), separate(R, h, n, False)),
                 "5 themes of effects and products": (times(e_themes.place(F["effect"])[:, :5], S), times(e_themes.place(G["effect"])[:, :5], R)),
                 "5 themes of effects only": (e_themes.place(F["effect"])[:, :5], e_themes.place(G["effect"])[:, :5]),
                 "first 5 components of the patients in place of themes": (times(S[:, :5] / scale, S), times(R[:, :5] / scale, R)),
                 "first 20 components of the patients in place of themes": (times(S[:, :20] / scale, S), times(R[:, :20] / scale, R)),
                 "the kernel's 3 scores in place of themes": (times((F["score"] - F["score"].mean(0)) / spread, S), times((G["score"] - F["score"].mean(0)) / spread, R)),
                 "5 random directions of the strengths": (times(random_ / random_.std(), S), times(random_valid / random_.std(), R)),
                 "5 themes of the wrong patients": (times(H[w, :5], S), times(J[z, :5], R))}
        gains, shares = {}, {}
        s, s_valid = F["score"].astype(float), G["score"].astype(float)
        left = s_valid - apply(ridge(M, none, s, [30.0])[30.0], N, none_valid)
        for name, (A, B) in sets.items():
            for penalty, W in ridge(M, A, T, [300.0, 1000.0, 3000.0]).items():
                a = aucs(y, apply(W, N, B))
                gains[f"{name}, penalty {penalty:.0f}"] = [a[k] - plain[k] for k in CLASSES]
            a = aucs(y, apply(ridge(Ms, A, T, [3000.0])[3000.0], Ns, B))
            gains[f"{name}, over the additive model with the kernel's score, penalty 3000"] = [a[k] - plain_s[k] for k in CLASSES]
            p = apply(ridge(M, A, s, [30.0])[30.0], N, B)
            shares[name] = 1 - ((s_valid - p) ** 2).sum(0) / (left ** 2).sum(0)
        found["gain in ROC-AUC (NO, >30, <30)"] = gains
        found["share of what the kernel changes that is reproduced without noise"] = shares
        out[f"fold {f.number}"] = found
    return out
