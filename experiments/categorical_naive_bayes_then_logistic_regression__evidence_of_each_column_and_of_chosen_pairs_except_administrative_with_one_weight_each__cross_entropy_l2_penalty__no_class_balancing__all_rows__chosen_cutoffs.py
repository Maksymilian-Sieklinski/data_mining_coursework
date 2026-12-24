"""Naive Bayes with pairs, without payer, specialty, admission type, admission source and weight: does it carry over better, and what does that cost here?"""
import numpy as np

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.predictions import load
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    inside_patterns, never_seen, short, without)
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_except_administrative_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training`: naive Bayes with pairs kept the highest urgency on ways of recording it never saw (0.460), but it
gave too much probability to <30 there (observed 0.87 of expected). Logistic regression gained 0.007 on new ways by giving up the administrative columns. If this also holds for the strongest of
the tied models, the choice between the two versions depends on where the model will be used. This matters more than another way of using the columns."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of >30 is lower on every fold than with the administrative columns, for patients whose way of recording is known.
Why: naive Bayes with pairs learns the habits of each way of recording from these columns. The same habits mislead it on a new way, so without them it should do better there.
Wrong if: ROC-AUC of >30 is equal or higher on any fold. The reason is wrong if urgency on ways of recording never seen is not higher on every fold than the 0.4657, 0.4649, 0.4534, 0.4578 and 0.4599
which the model with these columns reached in that exploration, or if the ratio of observed to expected <30 there does not come closer to 1 than 0.87."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [3, 4, 5]
MEMORY_GB = 8


def fit(X_train, y_train):
    return bayes.fit(without(X_train), y_train)


def predict(model, X):
    return bayes.predict(model, without(X))


def explain(folds):
    saved, out = {k: load(n) for k, n in zip(("with administrative columns", "logistic regression without them"), COMPARE_TO)}, {}
    for f in folds:
        m, y, H = f.model, f.y_valid.to_numpy(), group_of(f.X_valid)
        ratio = lambda rows, q: {f"{c} observed over expected": float((y[rows] == c).sum() / q[:, i].sum()) for i, c in enumerate(CLASSES)}

        def run(A, t, B):
            A, B = without(A), without(B)
            data = bayes.prepare(A, t, [m["caution"]])
            w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, m["caution"], pairs=m["pairs"]), data["k"], data["E"].shape[1], m["penalty"])
            q = bayes.scores_of(bayes.with_pairs(data, m["caution"], data["encoder"](B), m["pairs"]), w, bias)
            kept.append((B.index.to_numpy(), q))
            return q

        kept = []
        found = {"chosen": {k: m[k] for k in ("caution", "pairs", "penalty", "converged")}, "chosen factors": m["factors"], "inner urgency [caution][pairs][penalty]": m["inner urgency [caution][pairs][penalty]"]}
        found["never seen way of recording"] = never_seen(f, {"this model": run}, {"this model": m["factors"]})["this model"]
        place = f.X_valid.index.get_indexer(np.concatenate([i for i, _ in kept]))
        q = np.concatenate([p for _, p in kept])
        found["never seen way of recording"] |= ratio(place, q)
        found["never seen, inside ways of recording"] = inside_patterns(y[place], q, H[place])
        get = lambda k: saved[k].reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        every = {"this model": f.class_scores, **{k: get(k) for k in saved}}
        use = H != "other"
        found["known way of recording, same patients"] = {k: {**short(y[use], v[use], m["factors"]), **{f"inside ways, {s}": a for s, a in inside_patterns(y[use], v[use], H[use]).items()}} for k, v in every.items()}
        # The strongest pairs that are left, for the log.
        names = m["data"]["encoder"].columns
        found["strongest pairs"] = [" x ".join(names[j] for j in q_) for q_ in m["data"]["screen"][m["caution"]][1][:8]]
        out[f"fold {f.number}"] = found
    return out
