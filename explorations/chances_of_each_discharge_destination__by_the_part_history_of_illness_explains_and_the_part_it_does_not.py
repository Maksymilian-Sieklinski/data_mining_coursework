"""Resembling patients of another destination helps to rank <30. Is this only the history of illness in another form, the way of recording, or something else?"""
from types import SimpleNamespace

import numpy as np

from common.folds import SEED, outer_folds
from experiments import logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as first
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import HISTORY, OTHERS, curves, numbers
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import ADMINISTRATIVE, KINDS, log_chances

NAME = "chances_of_each_discharge_destination__by_the_part_history_of_illness_explains_and_the_part_it_does_not"
MOTIVATED_BY = """logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
four history columns weighted by the real destination gain 0.0034 in ROC-AUC of <30, the nine chances of destination 0.0054. The open question of this direction is what the resemblance carries beyond the
history. Putting the new numbers into a stronger model would test their use, but not explain them, and other directions already combine corrections with stronger models."""
MODE = "FOCUS"
QUESTION = """All new numbers have one weight for each real destination. (1) Do the chances and the history gain the same or different things? (2) Split each chance into the part that curves of eight numeric columns
explain and the rest: which part gains? (3) Is what remains next to the history medical or administrative? (4) Which chances are needed?"""
MEMORY_GB = 5

K = len(KINDS)
GROUPS = {"home, home with care": [0, 1], "nursing facility, rehabilitation, other hospital": [2, 3, 4], "hospice, died": [5, 6], "left against advice, unknown or outpatient": [7, 8]}


def explore(X, y):
    out, keep = {}, first.others(X)
    sets = {"all": keep, "medical": [c for c in keep if c not in ADMINISTRATIVE], "administrative": [c for c in keep if c in ADMINISTRATIVE]}
    for number, (a, b) in enumerate(outer_folds(X, y), 1):
        A, B, ya = X.iloc[a], X.iloc[b], y.iloc[a]
        L, V = (np.hstack(p) for p in zip(*((first.chances_without_own_patient(A, ya, 0.3, k), log_chances(A, B, 0.3, k)) for k in sets.values())))
        cuts = [np.unique(np.quantile(v, np.linspace(0, 1, 21)))[1:] for v in numbers(A, HISTORY).T]
        cuts[0], cuts[1] = np.arange(1, 7), np.arange(1, 5)
        others = [np.unique(np.quantile(v, np.linspace(0, 1, 11)))[1:] for v in numbers(A, OTHERS).T]
        steps = lambda M: np.hstack([np.ones((len(M), 1)), curves(M, cuts), *((v[:, None] >= c).astype(float) for v, c in zip(numbers(M, OTHERS).T, others))])
        SA, SB = steps(A), steps(B)
        w = np.linalg.lstsq(SA, L[:, :K], rcond=None)[0]
        TA, TB = SA @ w, SB @ w
        left_A, left_B = L[:, :K] - TA, V[:, :K] - TB
        P = np.hstack([L, numbers(A), TA, left_A])
        Q = np.hstack([V, numbers(B), TB, left_B])
        every, medical, administrative, history = (list(range(i, i + n)) for i, n in ((0, K), (K, K), (2 * K, K), (3 * K, 4)))
        told, rest = list(range(3 * K + 4, 4 * K + 4)), list(range(4 * K + 4, 5 * K + 4))
        random = np.random.default_rng(SEED)
        choices = {"no new columns": [], "history": history, "chances": every, "chances and history": every + history,
                   "part explained by numeric columns": told, "part not explained": rest, "part not explained, and history": rest + history,
                   "medical chances and history": medical + history, "administrative chances and history": administrative + history,
                   **{f"history, and chances without {g}": [i for i in every if i not in js] + history for g, js in GROUPS.items()}}
        f = SimpleNamespace(X_train=A, y_train=ya, X_valid=B, y_valid=y.iloc[b], model={"C": 0.03})
        describe = lambda c: (lambda S, L, d: first.by_destination(S[:, c], d))
        found, _ = first.compare_descriptions(f, {n: (describe(c), P, Q) for n, c in choices.items()})
        d, there = first.destination_of(A), first.destination_of(B)
        both = describe(rest + history)
        shuffled_A, shuffled_B = P.copy(), Q.copy()
        shuffled_A[:, rest], shuffled_B[:, rest] = first.shuffle_within(P[:, rest], d, random), first.shuffle_within(Q[:, rest], there, random)
        found.update(first.compare_descriptions(f, {"part not explained but shuffled, and history": (both, shuffled_A, shuffled_B)})[0])
        out[f"fold {number}"] = {"ranking": found, "share of each chance explained by numeric columns": dict(zip(KINDS, 1 - left_B.var(0) / V[:, :K].var(0)))}
    return out
