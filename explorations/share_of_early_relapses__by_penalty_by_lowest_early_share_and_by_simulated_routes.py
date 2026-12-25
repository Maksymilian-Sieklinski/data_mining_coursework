"""Why did the two-route model set the share q of early relapses to zero? Four checks, each of which could rescue the idea."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    cross_entropy, make_columns)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    KINDS, kind_of)
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import (
    compare_slopes, fit_story, readable, story_probabilities)

NAME = "share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes"
MOTIVATED_BY = """ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination: q fell to 0 from every start and in every
fold, yet held-out log loss was as good or slightly better with q fixed near 0.1. With q above 0 the planned route must become very unlikely for most
patients, which needs large weights, and the L2 penalty forbids those. So q = 0 may come from the penalty and not from the patients. Giving
up on the two routes for that reason would be wrong, so this comes before trying another explanation of the reversed effects."""
MODE = "FOCUS"
QUESTION = """Is q = 0 a fact about the patients or an effect of the penalty? (1) With few readable columns and almost no penalty, does q still fall to 0?
(2) If the planned route may have larger weights, does a two-route model with q above 0 beat q = 0, and does it beat two separate questions, on unseen
patients? (3) If labels are drawn from a model with q = 0.15, is 0.15 found again, with a strong and with almost no penalty? (4) q cannot be larger than the
early share of any group of patients: how low does the real early share get among the returning patients with the lowest predicted share? (5) With q
set to 0.15, are the slopes per destination reproduced, above all earlier inpatient visits and the number of diagnoses? The two routes are rescued if
(2) beats two separate questions on every fold and (5) reproduces clearly more than the 10 to 15% of the differences from home that additive models reach."""
MEMORY_GB = 5
USES = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
TWO = USES[0]
WEAK = 100.0


def two_questions(Z, back, soon, H, C):
    one = LogisticRegression(C=C, max_iter=5000).fit(Z, back).predict_proba(H)[:, 1]
    two = LogisticRegression(C=C, max_iter=5000).fit(Z[back], soon[back]).predict_proba(H)[:, 1]
    return np.column_stack([1 - one, one * (1 - two), one * two])


def draw(p, random):
    return (random.random((len(p), 1)) > p.cumsum(axis=1)[:, :2]).sum(axis=1)


def explore(X, y):
    label, kinds = y.to_numpy(), kind_of(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    code, back, soon = real.argmax(axis=1), label != "NO", label == "<30"
    A, names = readable(X)
    places = np.column_stack([kinds == k for k in list(KINDS)[1:]]).astype(float)
    few = np.column_stack([A, places])
    out, held_out = {"few readable columns, almost no penalty": {}, "all columns": {}, "simulated": {}}, {}

    def keep(name, held, p):
        held_out.setdefault(name, np.zeros((len(X), 3)))[held] = p
        return cross_entropy(label[held], p)

    for number, (train, held) in enumerate(outer_folds(X, y), 1):
        name = f"fold {number}"
        # (1) Few columns: the likelihood alone decides.
        F, G = few[train], few[held]
        a = {"two separate questions, held-out log loss": keep("few columns: two separate questions", held, two_questions(F, back[train], soon[train], G, WEAK))}
        for story in ("none", "constant", "clock"):
            tries = [fit_story(F, code[train], story, WEAK, WEAK, seed=s, max_iter=5000) for s in ((0, 1, 2, 3, 4) if story != "none" else (0,))]
            best = min(tries, key=lambda m: m["loss"])
            a[story] = {"q or c and training loss from every start": [[m["q or c"], m["loss"], m["converged"]] for m in tries],
                        "held-out log loss": keep(f"few columns: {story}", held, story_probabilities(best, G))}
            if story != "none":
                a[story]["training loss at fixed values"] = {str(q): fit_story(F, code[train], story, WEAK, WEAK, start=best["v"], fixed=q, max_iter=5000)["loss"] for q in (0.05, 0.1, 0.15, 0.2)}
        out["few readable columns, almost no penalty"][name] = a

        # (2) All columns: a planned route with more freedom.
        columns = make_columns(X)
        Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
        b = {"two separate questions": keep("two separate questions", held, two_questions(Z, back[train], soon[train], H, 0.03))}
        for Ca in (0.03, 0.1, 0.3):
            for Cr in ((0.03, 0.1) if Ca == 0.1 else (0.03,)):
                for story in ("constant", "clock"):
                    start = None
                    for q in (None, 0.05, 0.1, 0.15):
                        m = fit_story(Z, code[train], story, Ca, Cr, start=start, fixed=q)
                        start = m["v"] if q is not None else None
                        title = f"{story}, Ca {Ca}, Cr {Cr}, " + ("free" if q is None else f"fixed {q}")
                        b[title] = {"held-out log loss": keep(title, held, story_probabilities(m, H)), "q or c": m["q or c"], "converged": m["converged"]}
        out["all columns"][name] = b

        # (3) Is a known q found again?
        if number <= 2:
            random = np.random.default_rng(SEED + number)
            c = {}
            truth = fit_story(F, code[train], "constant", WEAK, WEAK, fixed=0.15, max_iter=5000)
            drawn = draw(story_probabilities(truth, F), random)
            c["few columns, almost no penalty: truth 0.15, found"] = [fit_story(F, drawn, "constant", WEAK, WEAK, seed=s, max_iter=5000)["q or c"] for s in (0, 1, 2)]
            truth = fit_story(Z, code[train], "constant", 0.1, 0.03, fixed=0.15)
            drawn = draw(story_probabilities(truth, Z), random)
            c["all columns: truth 0.15, found with Ca"] = {str(Ca): fit_story(Z, drawn, "constant", Ca, 0.03)["q or c"] for Ca in (0.03, 0.1, 0.3, 1.0)}
            out["simulated"][name] = c

    base = {t: (np.arange(len(X)), -np.log(p[np.arange(len(X)), code] + 1e-15)) for t, p in held_out.items()}
    part = np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    out["held-out log loss minus two separate questions: average, folds"] = {}
    for t, (_, e) in base.items():
        d = e - base["few columns: two separate questions" if t.startswith("few") else "two separate questions"][1]
        folds = [float(d[part == k].mean()) for k in range(5)]
        out["held-out log loss minus two separate questions: average, folds"][t] = [float(np.mean(folds)), folds]

    # (4) The floor: real early share among the returning patients with the lowest predicted share.
    p = load(TWO).loc[X.index]
    share = (p["score <30"] / (p["score <30"] + p["score >30"])).to_numpy()
    out["real and predicted early share among returning, lowest part by predicted share"] = {}
    for k in ("everybody", *KINDS):
        use = back & ((kinds == k) if k != "everybody" else True)
        order = np.flatnonzero(use)[np.argsort(share[use])]
        out["real and predicted early share among returning, lowest part by predicted share"][k] = {
            str(f): [float(soon[order[:max(1, int(f * len(order)))]].mean()), float(share[order[:max(1, int(f * len(order)))]].mean()), max(1, int(f * len(order)))]
            for f in (0.01, 0.03, 0.1, 0.25, 1.0)}

    # (5) Slopes per destination for the models that give the routes their best chance.
    show = ["two separate questions", "constant, Ca 0.1, Cr 0.03, fixed 0.1", "constant, Ca 0.1, Cr 0.03, fixed 0.15", "constant, Ca 0.3, Cr 0.03, fixed 0.15", "clock, Ca 0.1, Cr 0.03, fixed 0.1",
            "few columns: two separate questions", "few columns: none", "few columns: constant", "few columns: clock"]
    out["how well slopes are reproduced"], table = compare_slopes(A, names, kinds, real, {n: held_out[n] for n in show})
    out["slopes"] = {q: {c: table[q][c] for c in ("earlier inpatient visits (log)", "number of diagnoses", "payer not recorded", "days in hospital")} for q in table}
    return out
