"""Naive Bayes joined with two kernels, both told which diagnosis codes are alike. Does it hold on ways of recording that no part has seen, with learned weights and as a plain average?"""
import time

import numpy as np
import torch

import experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as two
from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from explorations.join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2 import judged
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, returning, timing
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_1_and_2"
MOTIVATED_BY = """candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101 and its partner with seed 102: by the rule written before them, naive Bayes joined with kernels, both told which codes are
alike (B told), is proposed as final model instead of the same model without the knowledge (B): it ranks <30 better on all 10 new folds and does not lose urgency. It was never tried on ways of recording it had not seen. The knowledge kept 84% of its
gain there in the join of three models, but there a linear model carried most of it, here a kernel does, and the kernels are the part that suffers most on new ways. This can still overturn the proposal; giving the plain average of the two parts an
experiment of its own is the alternative, but it would not change which parts go into the model."""
MODE = "FOCUS"
QUESTION = """Does naive Bayes joined with kernels keep the gain from knowing which codes are alike when all patients with one way of recording are left out of training?
Rules written before the run, for all 5 folds together (this script holds folds 1 and 2, its partner the others). B and the join of three told models (C) are read from their own runs on the same patients.
(1) The proposal of B told is withdrawn in favour of B if on ways never seen its urgency is lower than that of B on all 5 folds, or if its gain in ROC-AUC of <30 over B is below a quarter of the gain on the same patients with known ways.
(2) It is withdrawn in favour of C if C has the higher urgency on ways never seen on all 5 folds.
(3) Otherwise the proposal stands. The plain average may replace the learned weights if it is not worse in urgency on ways never seen on all 5 folds.
Expected: at least half of the gain in ROC-AUC of <30 is kept and urgency ties, because the places of the codes are learned from illnesses and care, which a way of recording hardly changes."""
MEMORY_GB = 10
GPU = True


def explore(X, y):
    return some_folds(X, y, [1, 2])


def some_folds(X, y, numbers):
    G, real, out = group_of(X), y.to_numpy(), {}
    ways = [g for g in np.unique(G) if g != "other"]
    make = {"whether": lambda X, y: two.kernel_for_whether(X, y.to_numpy()), **two.makers("similar")}
    for number, (train, new) in enumerate(outer_folds(X, y), start=1):
        if number not in numbers:
            continue
        start = time.monotonic()
        new = new[G[new] != "other"]
        H, T, t, z = G[new], G[train], real[train], real[new]
        full, held = two.train_parts(X.iloc[train], y.iloc[train], make)
        known = two.Parts(full)(X.iloc[new])
        del full
        usual = time.monotonic() - start
        own, away = {k: np.zeros(len(train) if v.ndim == 1 else (len(train), 3)) for k, v in held.items()}, {k: np.zeros(len(new) if v.ndim == 1 else (len(new), 3)) for k, v in held.items()}
        for g in ways:
            a, b = np.flatnonzero(T == g), np.flatnonzero(H == g)
            for k, m in make.items():
                part = m(X.iloc[train[T != g]], y.iloc[train[T != g]])
                for table, at, rows in ((own, a, train[a]), (away, b, new[b])):
                    if len(rows):
                        table[k][at] = part(X.iloc[rows])
                del part
                torch.cuda.empty_cache()

        said = {n: two.tables(d, "similar", "similar") for n, d in (("held", held), ("known", known), ("own", own), ("never seen", away))}
        top = two.fit_weights(X.iloc[train], y.iloc[train], said["held"])
        learned, mean = lambda p: two.join(top["models"], p), lambda p: np.mean(p, axis=0)
        ways_to_join = {"learned weights": (learned, top["factors"]), "plain average": (mean, choose_factors(y.iloc[train], mean(said["held"]))[0]),
                        "naive Bayes alone": (lambda p: p[0], choose_factors(y.iloc[train], said["held"][0])[0]), "kernels alone": (lambda p: p[1], choose_factors(y.iloc[train], said["held"][1])[0])}
        found = {}
        for name, (combine, factors) in ways_to_join.items():
            tables = {"known": combine(said["known"]), "never seen": combine(said["never seen"])}
            unseen, fixed = combine(said["own"]), tables["never seen"].copy()
            for g in ways:
                a, b = T == g, H == g
                if a.sum() >= 20 and b.any():
                    label = np.array([CLASSES.index(v) for v in t[a]])
                    back = best(returning, unseen[a], label)
                    fixed[b] = timing(returning(fixed[b], back), best(timing, returning(unseen[a], back), label))
            tables["never seen, two numbers per way repaired"] = fixed
            found[name] = {**{how: judged(z, p, factors, H) for how, p in tables.items()}, "factors": np.asarray(factors).tolist()}
        found["seconds: usual models, all"] = [usual, time.monotonic() - start]
        out[f"fold {number}"] = found
    return out
