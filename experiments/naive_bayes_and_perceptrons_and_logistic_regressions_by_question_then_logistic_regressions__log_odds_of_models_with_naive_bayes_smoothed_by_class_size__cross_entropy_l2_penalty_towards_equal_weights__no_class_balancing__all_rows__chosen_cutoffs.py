"""The best model so far (three models joined with weights for each question), where naive Bayes says nothing about a value it has never counted."""
import numpy as np
import torch

import experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as joined
from common.data import CLASSES
from common.folds import inner_splits
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PARTS, SPLITS
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, returning, timing
from explorations.three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen import everything, measure
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
sharing the rows added by smoothing like the class sizes raised urgency on ways never seen from 0.460 to 0.464 without a cost on known ways, all of it on patients with a value that training never showed.
Naive Bayes has half of the weight in the best model, which falls to urgency 0.38 on the same patients. It is the candidate for the final model, so it is repaired before anything new is built."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: on ways of recording left out of training, the urgency score is higher on every fold than that of the same joined model with one row added per class in naive Bayes.
Why: a value without training rows makes naive Bayes speak for <30, and the two other parts give it no evidence, so they can only dilute this error by the weight of naive Bayes, not remove it.
Wrong if: urgency on ways never seen is equal or lower on any fold. The reason is wrong if less than three quarters of the log loss saved comes from the patients whose weight is recorded, the only way
that brings values without any row, or if the neutral naive Bayes gets another weight in the join (a change of more than 0.05 on average). On known ways urgency should show no clear difference."""
COMPARE_TO = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 9]
MEMORY_GB = 7
GPU = True
BAYES = PARTS[0]


def fit(X_train, y_train):
    with neutral_smoothing():
        return joined.fit(X_train, y_train)


def predict(model, X):
    with neutral_smoothing():
        return joined.predict(model, X)


def explain(folds):
    out = {}
    for f in folds:
        m, X, y, t = f.model, f.X_train, f.y_valid.to_numpy(), f.y_train.to_numpy()
        G, H = group_of(X), group_of(f.X_valid)
        use = H != "other"
        ways = np.unique(H[use])
        # Two joins that share the networks and the two questions model, and differ only in the smoothing of naive Bayes.
        held = {"neutral": [m["held out"][k] for k in PARTS]}
        old = np.zeros((len(t), 3))
        for a, b in inner_splits(X, f.y_train, SPLITS):
            old[b] = train_kind(BAYES, X.iloc[a], f.y_train.iloc[a])(X.iloc[b])
        held["one row per class"] = [old, *held["neutral"][1:]]
        tops = {"neutral": m["top"], "one row per class": joined.fit_weights(X, f.y_train, held["one row per class"])}
        own, away = ({s: [np.zeros((n, 3)) for _ in PARTS] for s in held} for n in (len(t), len(y)))

        def fill(place, j, run, g):
            place_own, place_away = place
            place_away[j][H == g] = run(f.X_valid[H == g])
            if (G == g).any():
                place_own[j][G == g] = run(X[G == g])

        for g in ways:
            A, a = X[G != g], f.y_train[G != g]
            for j, k in enumerate(PARTS):
                torch.cuda.empty_cache()
                if k == BAYES:
                    with neutral_smoothing():
                        fill((own["neutral"], away["neutral"]), j, train_kind(k, A, a), g)
                    fill((own["one row per class"], away["one row per class"]), j, train_kind(k, A, a), g)
                else:
                    run = train_kind(k, A, a)
                    for s in held:
                        fill((own[s], away[s]), j, run, g)
        found, q = {}, {}
        for s, top in tops.items():
            factors = {k: top["factors"] if k == "joined" else choose_factors(t, p)[0] for k, p in everything(top["models"], held[s]).items()}
            never, unseen = everything(top["models"], away[s]), everything(top["models"], own[s])
            q[s] = never["joined"]
            fixed = never["joined"].copy()
            for g in ways:
                a, b = G == g, H == g
                if a.sum() >= 20:
                    label = np.array([CLASSES.index(v) for v in t[a]])
                    back = best(returning, unseen["joined"][a], label)
                    fixed[b] = timing(returning(fixed[b], back), best(timing, returning(unseen["joined"][a], back), label))
            found[s] = {"penalties": top["C"], "factors": factors, "weights": {w: joined.part_weights(c).tolist() for w, c in top["models"].items()},
                        "never seen": {k: measure(y[use], p[use], factors[k], H[use]) for k, p in never.items()},
                        "never seen, two numbers per way repaired": {"joined": measure(y[use], fixed[use], factors["joined"], H[use])},
                        "never seen, joined, urgency in each way": {g: measure(y[H == g], never["joined"][H == g], factors["joined"], H[H == g])["urgency"] for g in ways if len(np.unique(y[H == g])) == 3}}
        found["known, joined"] = measure(y[use], f.class_scores[use], m["top"]["factors"], H[use])
        code = np.array([CLASSES.index(v) for v in y])
        saved = np.array([np.log(np.maximum(q["neutral"][np.arange(len(y)), code], 1e-9)) - np.log(np.maximum(q["one row per class"][np.arange(len(y)), code], 1e-9))])[0]
        found["log loss saved on ways never seen: sum over the patients with recorded weight, sum over all"] = [float(saved[H == "weight recorded"].sum()), float(saved[use].sum())]
        out[f"fold {f.number}"] = found
    return out
