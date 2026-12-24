"""Three of the best models tie on known ways of recording. Which of them keeps most on a way of recording it never saw?"""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from common.scores import all_scores
import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
import experiments.linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs as linear
import experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as before
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import inside_patterns
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import chance, combine
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    pairs_of, transferred, with_products)
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training"
MOTIVATED_BY = """`ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them`: the order of three logistic regressions turned around on ways of recording they
never saw. The one with products of administrative columns was the best in ROC-AUC of >30 on known ways and the worst on new ones. Our best models use the same columns and tie on known ways,
so this can separate them where our folds cannot. Only more variants of logistic regression would be the alternative, and they are not the models we would choose."""
MODE = "BROAD"
QUESTION = """How much urgency and ROC-AUC do linear regression with products of common columns, naive Bayes with pairs, and the two-question model with corrections and products after a transfer
lose when a patient's whole way of recording is left out of training? Expected: all lose more than plain logistic regression with all columns, because each can combine administrative columns,
and the two-question model loses least of the three, because it combines them only after a transfer. Settings and class factors are those each model chose in the same fold."""
MEMORY_GB = 8
SAVED = {"products of common columns": "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
         "naive Bayes with pairs": "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
         "two questions": "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"}
USES = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
# Copied from the results files of the three experiments, one entry per fold. Factors are for >30 and <30.
L1_PLACE = 8    # linear.L1[8] = 135.07 was chosen on every fold
A, E = "administrative", "everything"
FACTORS = {"products of common columns": [(1.4918, 4.1579), (1.3840, 3.9551), (1.5296, 4.3710), (1.4918, 4.3710), (1.4550, 4.0552)],
           "naive Bayes with pairs": [(1.4550, 4.2631), (1.4918, 4.2631), (1.4918, 4.1579), (1.4550, 4.1579), (1.4918, 4.1579)],
           "two questions": [(1.4918, 4.3710), (1.4918, 4.3710), (1.4550, 3.9551), (1.5296, 4.2631), (1.4550, 4.1579)]}
BAYES = [(10, 100), (10, 300), (10, 300), (10, 300), (50, 300)]
QUESTIONS = [(3.0, (A, 3.0, 0.03), (E, 0.1, 0.1)), (1.0, (E, 0.3, 0.03), (E, 0.1, 0.1)), (3.0, (A, 3.0, 0.03), (E, 0.1, 0.1)), (3.0, (A, 3.0, 0.03), (E, 0.1, 0.1)), (1.0, (A, 3.0, 0.03), (E, 0.3, 0.03))]


def products(X, y, new, i):
    columns = linear.Products().fit(X)
    path = linear.solve_path(linear.equations(columns.transform(X), linear.targets(y)), columns.n_main)
    return linear.apply(path[float(linear.L1[L1_PLACE])], columns.transform(new))


def naive_bayes(X, y, new, i):
    caution, pairs = BAYES[i]
    data = bayes.prepare(X, y, [caution])
    w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, caution, pairs=pairs), data["k"], data["E"].shape[1], 1e-3)
    return bayes.scores_of(bayes.with_pairs(data, caution, data["encoder"](new), pairs), w, bias)


def two_questions(X, y, new, i):
    freedom, when, whether = QUESTIONS[i]
    columns, kinds, there = make_columns(X), kind_of(X), kind_of(new)
    Z = sp.csr_matrix(columns.fit_transform(X))
    V, back, soon = sp.csr_matrix(columns.transform(new)), (y != "NO").to_numpy(), (y == "<30").to_numpy()
    first = chance(before.train_one(columns, Z, kinds, back, whether[:2], whether[2]), before.add(columns, V, there, whether[:2]))
    pairs = pairs_of(columns, Z, back & transferred(kinds))
    Q = with_products(before.add(columns, Z, kinds, when[:2]), columns, Z, pairs, transferred(kinds), freedom)
    W = with_products(before.add(columns, V, there, when[:2]), columns, V, pairs, transferred(there), freedom)
    return combine(first, chance(LogisticRegression(C=when[2], max_iter=3000).fit(Q[back], soon[back]), W))


def explore(X, y):
    G, out, groups = group_of(X), {}, {}
    real = y.to_numpy()

    def measure(rows, q, factors):
        s = all_scores(real[rows], choose(q, factors), q)
        return {**{k: s[k] for k in ("urgency", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "recall <30")}, **{f"inside ways of recording, {k}": v for k, v in inside_patterns(real[rows], q, G[rows]).items()},
                **{f"{c} observed over expected": float((real[rows] == c).sum() / q[:, i].sum()) for i, c in enumerate(CLASSES)}}

    for name, run in (("products of common columns", products), ("naive Bayes with pairs", naive_bayes), ("two questions", two_questions)):
        saved = load(SAVED[name])[[f"score {c}" for c in CLASSES]]
        for i, (train, new) in enumerate(outer_folds(X, y)):
            new = new[G[new] != "other"]
            q, factors = np.zeros((len(new), 3)), np.array([1, *FACTORS[name][i]])
            for g in np.unique(G[new]):
                rows = train[G[train] != g]
                q[G[new] == g] = run(X.iloc[rows], y.iloc[rows], X.iloc[new[G[new] == g]], i)
            known = saved.reindex(X.index[new]).to_numpy()
            for how, s in (("known", known), ("never seen", q)):
                for k, v in measure(new, s, factors).items():
                    out.setdefault(name, {}).setdefault(k, {}).setdefault(how, []).append(v)
                for g in np.unique(G):
                    if g != "other":
                        at = G[new] == g
                        groups.setdefault(g, {}).setdefault(name, {}).setdefault(how, []).append(float((real[new][at] == ">30").sum() / s[at, 1].sum()))
    return {"scores, 5 folds": out, ">30 observed over expected in each way of recording": {g: {n: {h: float(np.mean(v)) for h, v in e.items()} for n, e in d.items()} for g, d in groups.items()}}
