"""Do the themes of effects still help when naive Bayes with pairs and kernels are already joined?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors, fast_urgency

NAME = "themes_of_what_a_kernel_says_about_patients__by_what_they_add_to_the_best_joined_models_and_to_naive_bayes"
SHORT = ["join of naive Bayes and kernels", "the same join told which codes are alike", "naive Bayes with pairs", "kernel", "themes of effects", "groups by effects", "kernel PCA without single columns"]
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_then_rbf_kernel_then_pca_of_effects_of_columns_then_ridge_regression__number_levels_plus_effect_themes__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """Themes of effects correct how far the kernel trusts combinations: about twice the kernel's weight for effects of the destination on <30, and under two thirds for earlier inpatient visits, on all folds.
Naive Bayes with pairs also learns how far to trust each pair, so the correction may already be in the joined models. Saved predictions answer that in a minute, while a new join would take
much longer and only makes sense if the answer is yes."""
MODE = "FOCUS"
QUESTION = """Do the best joined models gain on every fold from the themes of effects? And does the kernel gain less from the themes once naive Bayes is there?
Expected: no gain in the joins, because naive Bayes with pairs already learned how far to trust each pair. Fixed before running: a useful gain is a higher ROC-AUC of <30 and lower log loss on all 5 folds."""


def explore(X, y):
    label = y.to_numpy()
    code = np.select([label == "NO", label == ">30"], [0, 1], 2)
    back, soon, part = code > 0, code == 2, np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    odds = {}
    for n, u in zip(SHORT, USES):
        p = np.maximum(load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float), 0.005)
        odds[n] = {"whether": np.log((p[:, 1] + p[:, 2]) / p[:, 0]), "when": np.log(p[:, 2] / p[:, 1])}
    asked = {"whether": (np.ones(len(X), bool), back), "when": (back, soon)}

    def score(names):
        """Weights of the join and cut-offs are learned on the held-out predictions of the other folds."""
        p = {}
        for q, (use, target) in asked.items():
            Z, p[q] = np.column_stack([odds[n][q] for n in names]), np.zeros(len(X))
            for k in range(5):
                t = (part != k) & use
                p[q][part == k] = LogisticRegression(C=1000, max_iter=5000).fit(Z[t], target[t]).predict_proba(Z[part == k])[:, 1]
        r, e = p["whether"], p["when"]
        s, rows = np.column_stack([1 - r, r * (1 - e), r * e]), {}
        for k in range(5):
            h = part == k
            new = {**{f"ROC-AUC {c}": roc_auc_score(code[h] == i, s[h, i]) for i, c in enumerate(("NO", ">30", "<30"))},
                   "<30 against >30": roc_auc_score(soon[h & back], e[h & back]), "log loss": log_loss(code[h], s[h]),
                   "urgency": fast_urgency(code[h], s[h], choose_factors(label[~h], s[~h])[0])}
            for c, v in new.items():
                rows.setdefault(c, []).append(float(v))
        return rows

    alone, out = {n: score([n]) for n in SHORT}, {}
    out["alone, averages"] = {n: {c: float(np.mean(v)) for c, v in r.items()} for n, r in alone.items()}
    change = lambda a, b: {c: [float(np.mean(np.subtract(a[c], b[c]))), np.subtract(a[c], b[c]).tolist()] for c in a}
    gains = {}
    for base in SHORT[:4]:
        for extra in SHORT[3:]:
            if extra != base:
                gains[f"{base}, adding {extra}"] = change(score([base, extra]), alone[base])
    three = score(["naive Bayes with pairs", "kernel"])
    gains["naive Bayes with pairs and kernel, adding themes of effects"] = change(score(["naive Bayes with pairs", "kernel", "themes of effects"]), three)
    gains["naive Bayes with pairs: themes of effects instead of kernel as partner"] = change(score(["naive Bayes with pairs", "themes of effects"]), three)
    out["gain: average, folds"] = gains
    return out
