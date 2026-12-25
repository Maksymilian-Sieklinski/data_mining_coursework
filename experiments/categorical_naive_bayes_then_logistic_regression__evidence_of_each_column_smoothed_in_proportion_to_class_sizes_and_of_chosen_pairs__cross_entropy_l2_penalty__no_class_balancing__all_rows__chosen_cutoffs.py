"""Naive Bayes with pairs, where a value without training rows says nothing: the rows added by smoothing are shared among the classes like the real rows."""
from contextlib import contextmanager

import numpy as np

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.predictions import load
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import inside_patterns, short
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:
merging the codes for an empty field gave only 0.001 of the 0.005 urgency that the control with one single pattern gained on ways never seen, so the smoothing must give the rest. In
`three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen` naive Bayes also fell to urgency 0.20 when no patient with a recorded weight was in training.
Adding one row per class is not neutral when classes differ in size: a value without rows gets p = 1 / class size, which speaks for the smallest class, <30. This comes before any
change of the joined model, because half of that model is naive Bayes."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: on ways of recording left out of training, the urgency score is higher on every fold than that of the same model with one row added per class.
Why: with one row per class, a value without training rows gives evidence for <30 (about log of 4.8 against NO, from the class sizes alone). New ways bring such values. Sharing the same number of
added rows among the classes like the real rows makes such a value say nothing.
Wrong if: urgency on ways never seen is equal or lower on any fold. The reason is wrong if patients without any value that has fewer than 50 remaining training rows gain as much log loss as those with
one, or if making only the values without any row silent in the old model gives less than half of the gain. On known ways urgency should show no clear difference, because values there have many rows."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 6
usual = bayes.column_evidence


def column_evidence(codes, k, sizes, new):
    """As in the compared model, but the 3 rows added to each value are split like the classes instead of one each."""
    out, of_class = np.empty((*new.shape, 3), dtype=np.float32), np.bincount(k, minlength=3)
    added = 3 * bayes.ALPHA * of_class / of_class.sum()
    for j, s in enumerate(sizes):
        n = np.bincount(codes[:, j] * 3 + k, minlength=3 * s).reshape(s, 3)
        t = np.log((n + added) / (n.sum(0) + added * s))
        out[:, j] = (t - t.mean(1, keepdims=True))[new[:, j]]
    return out


@contextmanager
def neutral_smoothing():
    bayes.column_evidence = column_evidence
    try:
        yield
    finally:
        bayes.column_evidence = usual


def fit(X_train, y_train):
    with neutral_smoothing():
        return bayes.fit(X_train, y_train)


def predict(model, X):
    with neutral_smoothing():
        return bayes.predict(model, X)


def explain(folds):
    saved, out = load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]], {}
    for f in folds:
        m, y, G, H = f.model, f.y_valid.to_numpy(), group_of(f.X_train), group_of(f.X_valid)
        t, use, caution, pairs = bayes.class_numbers(y), H != "other", m["caution"], m["pairs"]
        names = ("this model", "one row per class", "one row per class, values without any row silent")
        q, fewest, speaks = {k: np.zeros((len(y), 3)) for k in names}, np.zeros(len(y)), {}
        for g in np.unique(H[use]):
            A, a, B = f.X_train[G != g], f.y_train[G != g], f.X_valid[H == g]

            def trained():
                data = bayes.prepare(A, a, [caution])
                w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, caution, pairs=pairs), data["k"], data["E"].shape[1], m["penalty"])
                return data, w, bias, bayes.with_pairs(data, caution, data["encoder"](B), pairs)

            with neutral_smoothing():
                _, w, bias, V = trained()
            q[names[0]][H == g] = bayes.scores_of(V, w, bias)
            data, w, bias, V = trained()
            q[names[1]][H == g] = bayes.scores_of(V, w, bias)
            new = data["encoder"](B)
            rows = np.column_stack([np.bincount(data["codes"][:, j], minlength=s)[new[:, j]] for j, s in enumerate(data["encoder"].sizes)])
            fewest[H == g] = rows.min(axis=1)
            for j in np.flatnonzero((rows == 0).any(axis=0)):    # what such a value says for <30 against NO, after its weight
                at = rows[:, j] == 0
                speaks[f"{g}: {data['encoder'].columns[j]}"] = [int(at.sum()), float(w[j] * (V[at, j, 2] - V[at, j, 0]).mean())]
            V = V.copy()
            V[:, :rows.shape[1]][rows == 0] = 0
            q[names[2]][H == g] = bayes.scores_of(V, w, bias)
        found = {"chosen": {k: m[k] for k in ("caution", "pairs", "penalty", "converged")}, "factors": m["factors"],
                 "values without any row: patients, weighted evidence for <30 against NO": speaks}
        for how, d in (("known", {"this model": f.class_scores.astype(float), "one row per class": saved.loc[f.X_valid.index].to_numpy(float)}), ("never seen", q)):
            found[how] = {k: {**short(y[use], p[use], m["factors"]), **{f"inside ways, {s}": a for s, a in inside_patterns(y[use], p[use], H[use]).items()},
                              "<30 observed over expected": float((t[use] == 2).sum() / p[use, 2].sum())} for k, p in d.items()}
        ways = [g for g in np.unique(H[use]) if len(np.unique(y[H == g])) == 3]
        found["never seen, urgency in each way"] = {g: {k: short(y[H == g], p[H == g], m["factors"])["urgency"] for k, p in q.items()} for g in ways}
        gain = 1000 * (losses(q["one row per class"], t) - losses(q["this model"], t))
        found["never seen: patients and log loss saved, times 1000, by the fewest remaining training rows behind any of their values"] = {
            k: [int(r.sum()), float(gain[r].mean()) if r.any() else 0.0]
            for k, r in {"none": use & (fewest == 0), "1 to 49": use & (fewest > 0) & (fewest < 50), "50 to 499": use & (fewest >= 50) & (fewest < 500), "500 or more": use & (fewest >= 500)}.items()}
        out[f"fold {f.number}"] = found
    return out
