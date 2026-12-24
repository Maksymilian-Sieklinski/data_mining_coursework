"""Does any kind of model tell <30 from >30 among patients sent home without an earlier inpatient visit?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.predictions import load

NAME = "early_against_late_return__by_every_kind_of_model_inside_groups_of_history_and_destination"
QUESTION = """Linear models cannot tell <30 from >30 among patients sent home without an earlier inpatient visit. Is that a limit of linear models,
or do a kernel, a neural network, products and naive Bayes with pairs fail there too, although they do better in the other groups? The
ranking uses the score of <30 against that of >30, not the score of <30 alone. Also: where are the <30 patients that each model misses?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
SHORT = ["logistic regression", "products", "naive Bayes with pairs", "kernel", "network", "logistic regression in two stages"]


def explore(X, y):
    real = y.to_numpy()
    none, home = (X["number_inpatient"] == 0).to_numpy(), (X["discharge_disposition_id"] == "1").to_numpy()
    cells = {"home, no earlier visit": home & none, "home, some": home & ~none, "elsewhere, no earlier visit": ~home & none, "elsewhere, some": ~home & ~none}
    tables = {s: load(n).loc[X.index] for s, n in zip(SHORT, USES)}
    fold = tables[SHORT[0]]["fold"].to_numpy()
    early, late, out, average = real == "<30", real == ">30", {}, {}

    def by_fold(score, rows, positive):
        a = [roc_auc_score(positive[r], score[r]) for r in (rows & (fold == f) for f in np.unique(fold))]
        return [float(np.mean(a)), a]

    for name, t in tables.items():
        s = np.maximum(t[[f"score {c}" for c in CLASSES]].to_numpy(float), 0.001)    # outputs of regressions can be negative
        when, whether = np.log(s[:, 2] / s[:, 1]), np.log((s[:, 1] + s[:, 2]) / s[:, 0])
        average[name] = when
        called = (t["predicted"] == "<30").to_numpy()
        out[name] = {c: {"when: <30 against >30": by_fold(when, r & (early | late), early), "whether: returning against NO": by_fold(whether, r, early | late),
                         "<30 against all others": by_fold(s[:, 2], r, early), "recall <30": called[r & early].mean(),
                         "part of all missed <30": (r & early & ~called).sum() / (early & ~called).sum()} for c, r in cells.items()}
    # The average of standardised scores: do the models hold different pieces?
    mean = sum((v - v.mean()) / v.std() for v in average.values())
    out["average of all models"] = {c: {"when: <30 against >30": by_fold(mean, r & (early | late), early)} for c, r in cells.items()}
    out["the groups"] = {c: {"rows": int(r.sum()), "real <30": int((r & early).sum()), "part of all <30": (r & early).sum() / early.sum(),
                             "share <30": early[r].mean(), "share <30 among returning": early[r & (early | late)].mean()} for c, r in cells.items()}
    return out
