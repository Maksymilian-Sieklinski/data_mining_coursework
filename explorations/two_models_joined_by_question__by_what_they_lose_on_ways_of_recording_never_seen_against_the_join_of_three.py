"""Naive Bayes joined with kernels ties with the join of three models. Does it lose more or less on ways of recording that no part has seen?"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import PARTS, bayes, kernels
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join, log_odds
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, returning, timing
from explorations.three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen import measure
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three"
MOTIVATED_BY = """naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
ties with the join of three models (0.4892 against 0.4894) but was never tried on ways of recording it had not seen, where the join of three falls to 0.467. This comes before the stability of the two,
because a larger loss on new ways would decide the choice whatever the stability."""
MODE = "BROAD"
QUESTION = """Does the join of two models (B: naive Bayes and kernels) lose more or less than the join of three (A) when all patients with one way of recording are left out of training?
Rule written before the run: urgency on ways never seen higher for one model on all 5 folds favours that model. If the folds disagree, a model is favoured only if both log loss and ROC-AUC of <30 inside ways
agree on all 5 folds; otherwise neither is favoured, and stability and simplicity must decide.
Expected: B loses more ranking than A. An RBF kernel multiplies over the columns, so a value never seen makes a patient less similar to everybody, and the answer shrinks towards the average.
That reason is wrong if the spread of the log-odds of the kernels inside a way does not shrink, on all folds, by more than that of naive Bayes when the way is left out."""
TWO = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
THREE = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10
GPU = True
LARGEST = "P-TO-"
MAKE = dict(zip(PARTS, (bayes, kernels)))


def everything(models, tables):
    return {**dict(zip(PARTS, tables)), "plain average": np.mean(tables, axis=0), "joined": join(models, tables)}


def spread(p, G):
    """Standard deviation of the log-odds inside each way, averaged over its patients: small means everybody gets nearly the same answer."""
    return {q: float(np.sqrt(sum(log_odds(p, q)[G == g].var() * (G == g).sum() for g in np.unique(G)) / len(G))) for q in ("whether", "when")}


def explore(X, y):
    with neutral_smoothing():
        return all_folds(X, y)


def all_folds(X, y):
    G, real, out = group_of(X), y.to_numpy(), {}
    ways = [g for g in np.unique(G) if g != "other"]
    old = json.loads((Path("results") / f"{THREE}.json").read_text())["explain"]
    for number, (train, new) in enumerate(outer_folds(X, y), start=1):
        start = time.monotonic()
        new = new[G[new] != "other"]
        A, t, H, T = X.iloc[train], real[train], G[new], G[train]
        held = [np.zeros((len(train), 3)) for _ in PARTS]
        for a, b in inner_splits(A, y.iloc[train], 3):
            for j, k in enumerate(PARTS):
                held[j][b] = MAKE[k](A.iloc[a], y.iloc[train[a]])(A.iloc[b])
                torch.cuda.empty_cache()
        top = fit_weights(A, y.iloc[train], held)
        factors = {k: top["factors"] if k == "joined" else choose_factors(t, p)[0] for k, p in everything(top["models"], held).items()}
        known = [MAKE[k](A, y.iloc[train])(X.iloc[new]).astype(float) for k in PARTS]
        base = time.monotonic() - start

        own, away, control = [np.zeros((len(train), 3)) for _ in PARTS], [np.zeros((len(new), 3)) for _ in PARTS], [p.copy() for p in known]
        for g in ways:
            a, b = T == g, H == g
            fewer = np.sort(np.random.default_rng(SEED).permutation(train)[a.sum():])    # as many random rows left out as the largest way has
            for j, k in enumerate(PARTS):
                run = MAKE[k](X.iloc[train[~a]], y.iloc[train[~a]])
                if a.any():
                    own[j][a] = run(X.iloc[train[a]])
                if b.any():
                    away[j][b] = run(X.iloc[new[b]])
                del run
                torch.cuda.empty_cache()
                if g == LARGEST and b.any():
                    control[j][b] = MAKE[k](X.iloc[fewer], y.iloc[fewer])(X.iloc[new[b]])
                    torch.cuda.empty_cache()
        tables = {"known": everything(top["models"], known), "never seen": everything(top["models"], away)}
        unseen = everything(top["models"], own)
        tables["never seen, two numbers per way repaired"] = {}
        for k, p in tables["never seen"].items():
            fixed = p.copy()
            for g in ways:
                a, b = T == g, H == g
                if a.sum() >= 20 and b.any():
                    label = np.array([CLASSES.index(v) for v in t[a]])
                    back = best(returning, unseen[k][a], label)
                    fixed[b] = timing(returning(fixed[b], back), best(timing, returning(unseen[k][a], back), label))
            tables["never seen, two numbers per way repaired"][k] = fixed
        z = real[new]
        found = {how: {k: measure(z, p, factors[k], H) for k, p in d.items()} for how, d in tables.items()}
        found["spread of log-odds inside ways"] = {how: {k: spread(p, H) for k, p in tables[how].items()} for how in ("known", "never seen")}
        b = H == LARGEST
        found[f"{LARGEST} only"] = {how: {k: measure(z[b], d[k][b], factors[k], H[b])["urgency"] for k in d}
                                    for how, d in {**tables, "random rows left out": everything(top["models"], control)}.items()}
        in_way = {g: {how: measure(z[H == g], tables[how]["joined"][H == g], factors["joined"], H[H == g])["urgency"] for how in ("known", "never seen")}
                  for g in ways if len(np.unique(z[H == g])) == 3}
        found["urgency in each way, joined"] = in_way

        # The join of three on the same patients, from its own saved run. Naive Bayes is part of both: a difference of 0 shows that patients and cut-offs are the same.
        three = old[f"fold {number}"]
        a = three["neutral"]
        found["B minus A"] = {
            "naive Bayes alone, never seen, urgency (should be 0)": found["never seen"][PARTS[0]]["urgency"] - a["never seen"][PARTS[0]]["urgency"],
            "known": {s: v - three["known, joined"][s] for s, v in found["known"]["joined"].items()},
            "never seen": {s: v - a["never seen"]["joined"][s] for s, v in found["never seen"]["joined"].items()},
            "never seen, two numbers per way repaired": {s: v - a["never seen, two numbers per way repaired"]["joined"][s]
                                                       for s, v in found["never seen, two numbers per way repaired"]["joined"].items()},
            "never seen, urgency in each way": {g: v["never seen"] - a["never seen, joined, urgency in each way"][g] for g, v in in_way.items() if g in a["never seen, joined, urgency in each way"]}}
        found["rows of each way, training and validation"] = {g: [int((T == g).sum()), int((H == g).sum())] for g in ways}
        found["factors"], found["C"], found["seconds, usual models and all"] = factors, top["C"], [base, time.monotonic() - start]
        out[f"fold {number}"] = found
    return out
