"""Naive Bayes with pairs, where the different codes that all mean "not recorded" become one value in each column."""
import numpy as np

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.predictions import load
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import inside_patterns, short
from experiments.logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import hide_empty
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
counting inside patterns beat ordinary naive Bayes with pairs on ways never seen on every fold (0.466 against 0.461), but its control with one single pattern did equally well. That control differs from
the ordinary model only in its smoothing and in that all codes for an empty field are one value. So the planned reason is wrong, and one of these two must be the cause. Finding it is more useful now
than another way of counting."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: on ways of recording left out of training, the urgency score is higher on every fold than that of the same model with separate codes.
Why: admission type and source have several codes that all mean "not recorded" (5, 6, 8 and 9, 15, 17, 20, 21). Which one is written is a habit of a place. When that place is left out, few and unusual
patients remain to say what its code means, and the evidence of the code and of its pairs misleads. As one value, "not recorded" is learned from many places.
Wrong if: urgency on ways never seen is equal or lower on any fold; then the smoothing was the cause. The reason is wrong if patients whose type and source are both recorded gain as much log loss on
ways never seen as those with an empty type or source, or if merging changes nothing on ways whose codes are written elsewhere too. On known ways urgency should show no clear difference."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 8


def fit(X_train, y_train):
    return bayes.fit(hide_empty(X_train), y_train)


def predict(model, X):
    return bayes.predict(model, hide_empty(X))


def only_type(X):
    c = "admission_type_id"
    return X.assign(**{c: np.where(X[c].isin(EMPTY[c]), "empty", X[c])})


def explain(folds):
    saved, out = load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]], {}
    for f in folds:
        m, y, G, H = f.model, f.y_valid.to_numpy(), group_of(f.X_train), group_of(f.X_valid)
        t, use = bayes.class_numbers(y), H != "other"
        caution, pairs, penalty = m["caution"], m["pairs"], m["penalty"]

        def without_way(prepare):
            q = np.zeros((len(y), 3))
            for g in np.unique(H[use]):
                data = bayes.prepare(prepare(f.X_train[G != g]), f.y_train[G != g], [caution])
                w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, caution, pairs=pairs), data["k"], data["E"].shape[1], penalty)
                q[H == g] = bayes.scores_of(bayes.with_pairs(data, caution, data["encoder"](prepare(f.X_valid[H == g])), pairs), w, bias)
            return q

        kinds = {"known": {"merged": f.class_scores.astype(float), "separate codes": saved.loc[f.X_valid.index].to_numpy(float)},
                 "never seen": {"merged": without_way(hide_empty), "separate codes": without_way(lambda X: X), "only the codes of admission type merged": without_way(only_type)}}
        found = {"chosen": {k: m[k] for k in ("caution", "pairs", "penalty", "converged")}, "factors": m["factors"]}
        for how, d in kinds.items():
            found[how] = {k: {**short(y[use], p[use], m["factors"]), **{f"inside ways, {s}": a for s, a in inside_patterns(y[use], p[use], H[use]).items()},
                              "<30 observed over expected": float((t[use] == 2).sum() / p[use, 2].sum()), ">30 observed over expected": float((t[use] == 1).sum() / p[use, 1].sum())} for k, p in d.items()}
        # Who gains from merging? Log loss saved, times 1000.
        empty = {c: f.X_valid[c].isin(EMPTY[c]).to_numpy() for c in ("admission_type_id", "admission_source_id")}
        kind, source = empty.values()
        # How many of the remaining training patients carry the same codes for empty fields? The smaller number of both columns.
        others = np.full(len(y), np.inf)
        for g in np.unique(H[use]):
            for c, e in empty.items():
                n = f.X_train.loc[G != g, c].value_counts()
                rows = (H == g) & e
                others[rows] = np.minimum(others[rows], f.X_valid[c][rows].map(n).fillna(0))
        groups = {"type and source recorded": use & ~kind & ~source, "only type empty": use & kind & ~source, "only source empty": use & ~kind & source, "both empty": use & kind & source,
                  "code for empty in fewer than 500 other training rows": use & (others < 500), "code for empty in 500 or more": use & (others >= 500) & np.isfinite(others), **{f"way {g}": H == g for g in np.unique(H[use])}}
        for how in kinds:
            gain = 1000 * (losses(kinds[how]["separate codes"], t) - losses(kinds[how]["merged"], t))
            found[f"{how}: log loss saved by merging, times 1000"] = {k: [int(r.sum()), float(gain[r].mean()) if r.any() else 0.0] for k, r in groups.items()}
        out[f"fold {f.number}"] = found
    return out
