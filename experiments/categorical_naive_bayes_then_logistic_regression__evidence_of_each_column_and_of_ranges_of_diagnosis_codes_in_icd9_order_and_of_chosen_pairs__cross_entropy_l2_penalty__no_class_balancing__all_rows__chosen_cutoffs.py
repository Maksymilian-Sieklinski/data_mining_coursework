"""Naive Bayes with pairs also counts ranges of neighbouring diagnosis codes, alone and in pairs with other columns."""
import numpy as np

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.predictions import load
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import DIAGNOSES, closes_the_gap, edges_of, place, random_deal
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, ranking

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it`: the little that boosting (not taught, comparison only) adds to the best model falls to 15% when it cannot use the order of the
diagnosis codes. Naive Bayes holds half of the weight in the best model, and its pairs with diagnoses are what the other parts lack, but it counts every code by itself and puts codes under 50 rows together. The networks get the
same ranges in an experiment submitted together with this one; here the pairs can be read, so it can be seen whether ranges are used and with which columns."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same naive Bayes without the ranges on every fold.
Why: a pair of a single code and another value holds few patients, so its evidence is mostly pulled to zero. A range of 20 in ICD-9 order holds about 5% of the patients, so its pairs can be counted well, and related illnesses change
the meaning of other columns in the same way.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if ranges of codes in a random order gain half as much or more, or if the ranges gain as much without their pairs."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 9


class Ranges:
    def __init__(self, X, deal=None):
        self.deal, self.edges = deal, {c: edges_of(place(X[c], deal)) for c in DIAGNOSES}

    def __call__(self, X):
        """One more column per diagnosis: the number of its range as text, or ? if there is no diagnosis."""
        new = {}
        for c, e in self.edges.items():
            v = place(X[c], self.deal).to_numpy()
            new[c + " range"] = np.where(np.isnan(v), "?", np.searchsorted(e, v, side="right").astype(str)).astype(object)
        return X.assign(**new)


def fit(X_train, y_train):
    ranges = Ranges(X_train)    # limits use only the places of the training codes, no classes
    with neutral_smoothing():
        return {"ranges": ranges, "bayes": bayes.fit(ranges(X_train), y_train)}


def predict(model, X):
    with neutral_smoothing():
        return bayes.predict(model["bayes"], model["ranges"](X))


def explain(folds):
    out, old = {}, load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]]
    for f in folds:
        m, t = f.model["bayes"], codes(f.y_valid)
        names, order = m["data"]["encoder"].columns, m["data"]["screen"][m["caution"]][1][:m["pairs"]]
        weights = m["weights"][len(names):]
        with_range = [(names[a], names[b], float(w)) for (a, b), w in zip(order, weights) if "range" in names[a] + names[b]]
        found = {"chosen": {k: m[k] for k in ("caution", "pairs", "penalty", "converged")}, "factors": m["factors"],
                 "inner urgency [caution][pairs][penalty]": m["inner urgency [caution][pairs][penalty]"],
                 "weights of single columns": {n: float(w) for n, w in zip(names, m["weights"]) if "diag" in n},
                 "pairs chosen with a range, with a code": [len(with_range), sum("diag" in names[a] + names[b] and "range" not in names[a] + names[b] for a, b in order)],
                 "first pairs with a range, best first": with_range[:12]}

        def run(make, drop_pairs=False):
            """Same settings for all."""
            A, V = (f.X_train, f.X_valid) if make is None else (make(f.X_train), make(f.X_valid))
            with neutral_smoothing():
                data = bayes.prepare(A, f.y_train, [m["caution"]])
                if drop_pairs:
                    n = data["encoder"].columns
                    z, chosen = data["screen"][m["caution"]]
                    ranked = sorted(z, key=lambda q: -z[q])
                    data["screen"][m["caution"]] = (z, [q for q in ranked if "range" not in n[q[0]] + n[q[1]]][:m["pairs"]])
                w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, m["caution"], pairs=m["pairs"]), data["k"], data["E"].shape[1], m["penalty"])
                return ranking(t, bayes.scores_of(bayes.with_pairs(data, m["caution"], data["encoder"](V), m["pairs"]), w, bias).astype(float))

        ranges = f.model["ranges"]
        found["same settings"] = {"codes only": run(None), "ranges in ICD-9 order": run(ranges), "ranges in random order": run(Ranges(f.X_train, random_deal(f.X_train))),
                                  "ranges without their pairs": run(ranges, True)}
        out[f"fold {f.number}"] = found
    out["with the best model and boosting"] = closes_the_gap(folds, [f.class_scores.astype(float) for f in folds], old)
    return out
