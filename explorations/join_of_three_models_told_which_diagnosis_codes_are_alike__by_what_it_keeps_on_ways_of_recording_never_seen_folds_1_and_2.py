"""The join of three models gained from knowing which diagnosis codes are alike. Is that knowledge still worth something for patients recorded in a way that no part has seen?"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss

import experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as told
from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join, part_weights
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, best, returning, timing
from explorations.three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen import measure
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2"
MOTIVATED_BY = """naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
(C) ranks <30 better than the same join without that knowledge (A) and than naive Bayes joined with kernels (B) on all folds, but urgency ties. A and B were tried on ways of recording never seen, C was not. The profiles of the codes use payer,
specialty and weight, the very columns that define a way, so C could lose its lead exactly there. This comes before giving the knowledge to B, because knowledge that is lost on new ways would not be worth adding."""
MODE = "BROAD"
QUESTION = """Does C keep its lead in ranking <30 over A and B when all patients with one way of recording are left out of training, and is any loss due to payer, specialty, weight, type and source of admission in the profiles of the codes?
Rules written before the run, for all 5 folds together (this script holds folds 1 and 2, its partner folds 3, 4 and 5):
(1) The knowledge carries over if ROC-AUC of <30 on ways never seen is higher than that of A on all 5 folds and the average gain is at least half of the gain on the same patients with known ways. It is lost if the gain is below a quarter.
(2) C is favoured as final model over B if on ways never seen its urgency is higher on all 5 folds, or ROC-AUC of <30 and log loss are both better on all 5 folds. If C is worse than B in urgency on all 5 folds, or the knowledge is lost, B is
favoured, because it is simpler. Otherwise new ways do not decide, and the ranking on known ways stands against simplicity.
Expected: it carries over. How serious an illness is, and which care it needs, is much the same wherever it is recorded, and without payer and weight the profiles lost nothing on known ways.
That reason is wrong if profiles without the five columns that define the ways gain clearly more on new ways (on all folds) than the usual profiles."""
A = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 9
GPU = True
FOLDS = [1, 2]


class SturdyBayes(told.Bayes):
    """Groups of codes learned without the columns that define the ways of recording."""

    def __init__(self, X, y):
        usual = told.Groups
        told.Groups = lambda X, deal=None: usual(X.drop(columns=list(EMPTY)), deal=deal)
        try:
            super().__init__(X, y, "similar")
        finally:
            told.Groups = usual


class SturdyQuestions(told.Questions):
    def __init__(self, X, y):
        usual = told.Illness
        told.Illness = lambda X, deal=None: usual(X.drop(columns=list(EMPTY)), deal=deal)
        try:
            super().__init__(X, y, "similar")
        finally:
            told.Illness = usual


MAKE = {"naive Bayes": lambda X, y: told.Bayes(X, y, "similar"), "networks": lambda X, y: told.Networks(X, y, "similar"), "two questions": lambda X, y: told.Questions(X, y, "similar"),
        "sturdy naive Bayes": SturdyBayes, "sturdy two questions": SturdyQuestions}
JOINS = {"told": ["naive Bayes", "networks", "two questions"], "told without the columns that define the ways": ["sturdy naive Bayes", "networks", "sturdy two questions"]}


def judged(real, p, factors, G):
    late = real != "NO"
    early = np.clip(p[late, 2] / p[late, 1:].sum(1), 1e-6, 1 - 1e-6)
    return {**measure(real, p, factors, G), "log loss of when": log_loss(real[late] == "<30", early), "log loss of whether": log_loss(late, np.clip(p[:, 1:].sum(1), 1e-6, 1 - 1e-6))}


def explore(X, y):
    return some_folds(X, y, FOLDS)


def some_folds(X, y, numbers):
    G, real, out = group_of(X), y.to_numpy(), {}
    ways = [g for g in np.unique(G) if g != "other"]
    of_a = json.loads((Path("results") / f"{A}.json").read_text())["explain"]
    for number, (train, new) in enumerate(outer_folds(X, y), start=1):
        if number not in numbers:
            continue
        start = time.monotonic()
        new = new[G[new] != "other"]
        H, T, t, z = G[new], G[train], real[train], real[new]
        held, known, own, away = ({k: np.zeros((n, 3)) for k in MAKE} for n in (len(train), len(new), len(train), len(new)))

        def run(rows, places):
            """Trains all parts on some rows; places: list of (table, positions in it, rows of X)."""
            for k, make in MAKE.items():
                part = make(X.iloc[rows], y.iloc[rows])
                for table, at, which in places:
                    if len(which):
                        table[k][at] = part(X.iloc[which])
                del part
                torch.cuda.empty_cache()

        for a, b in inner_splits(X.iloc[train], y.iloc[train], 3):
            run(train[a], [(held, b, train[b])])
        run(train, [(known, np.arange(len(new)), new)])
        usual = time.monotonic() - start
        for g in ways:
            a, b = np.flatnonzero(T == g), np.flatnonzero(H == g)
            run(train[T != g], [(own, a, train[a]), (away, b, new[b])])

        found = {}
        for name, parts in JOINS.items():
            top = fit_weights(X.iloc[train], y.iloc[train], [held[k] for k in parts])
            tables = {how: join(top["models"], [d[k] for k in parts]) for how, d in (("known", known), ("never seen", away))}
            unseen, fixed = join(top["models"], [own[k] for k in parts]), tables["never seen"].copy()
            for g in ways:
                a, b = T == g, H == g
                if a.sum() >= 20 and b.any():
                    label = np.array([CLASSES.index(v) for v in t[a]])
                    back = best(returning, unseen[a], label)
                    fixed[b] = timing(returning(fixed[b], back), best(timing, returning(unseen[a], back), label))
            tables["never seen, two numbers per way repaired"] = fixed
            found[name] = {**{how: judged(z, p, top["factors"], H) for how, p in tables.items()}, "factors": top["factors"], "C": top["C"],
                           "weights": {q: part_weights(c).tolist() for q, c in top["models"].items()},
                           "never seen, urgency in each way": {g: measure(z[H == g], tables["never seen"][H == g], top["factors"], H[H == g])["urgency"] for g in ways if len(np.unique(z[H == g])) == 3}}
        one = np.array([1.0, 1.5, 4.2])
        found["parts, ROC-AUC <30 and when: known, never seen"] = {
            k: [[measure(z, d[k].astype(float), one, H)[s] for s in ("ROC-AUC <30", "when, ROC-AUC")] for d in (known, away)] for k in MAKE}

        # A on the same patients, from its own saved run. (B's numbers are in two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three.)
        # The networks are the same in A and C: a difference near 0 shows that the runs can be compared.
        a = of_a[f"fold {number}"]
        old = {"A": {"known": a["known, joined"], "never seen": a["neutral"]["never seen"]["joined"], "never seen, two numbers per way repaired": a["neutral"]["never seen, two numbers per way repaired"]["joined"]}}
        found["networks alone, never seen, ROC-AUC <30, minus the saved run of A (should be near 0)"] = found["parts, ROC-AUC <30 and when: known, never seen"]["networks"][1][0] - a["neutral"]["never seen"]["networks"]["ROC-AUC <30"]
        for name in JOINS:
            found[f"{name} minus"] = {m: {how: {s: found[name][how][s] - v for s, v in d.items()} for how, d in o.items()} for m, o in old.items()}
        found["seconds: usual models, all"] = [usual, time.monotonic() - start]
        out[f"fold {number}"] = found
    return out
