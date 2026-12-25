"""Was the mixture with a clock rejected because of its narrow penalties, and could its test have found two routes if they existed?"""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import SEED, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import (
    compare_slopes, fit_story, log_probabilities, readable, routes, story_probabilities)
from verifications.two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions import free_scale, judge, reversals

NAME = "two_hidden_routes_give_no_gain__by_wider_penalties_and_labels_simulated_from_two_routes"
CONCLUSION = """The mixture of a planned route and a relapse with a clock gives no gain in prediction and does not explain the reversed effects.
WEAKNESSES TESTED: C of relapse was at the lower edge (0.03) in 4 of 5 folds, C of the planned route in 2; the likelihood or its derivatives could be wrong;
one start was used; and nobody checked that the test could have found two routes in all columns with this penalty.
(1) WIDER PENALTIES: C of relapse 0.003 to 1 and C of the planned route 0.01 to 1 at clock 0.1, and other clocks at two settings. The best setting is read from the
validation folds, which favours the mixture. If the conclusion is wrong, a setting gains at least 0.002 ROC-AUC of <30 on average with a rise on all 5 folds, or
gains urgency on all 5 folds. If it is right, even the best setting does not. A setting with numbers and destination nearly unpenalised in both routes is
included, because with few columns and almost no penalty the number of diagnoses did reverse.
(2) CAN THE TEST FIND TWO ROUTES? Labels for all patients are drawn from a fitted mixture (truth A: C 0.1 for both; truth B: numbers and destination nearly free) and
from two separate questions (truth C), then the same models are cross-validated on them. If the test is able to decide, the mixture beats two separate questions on
all 5 folds under A and B, and loses under C. If the gain under A or B is not visible, the failure on real labels says little.
The real result should look like C if there are no two routes of this form."""
MEMORY_GB = 8

GRID = [(Ca, Cr, 0.1, "plain") for Ca in (0.01, 0.03, 0.1, 0.3) for Cr in (0.003, 0.01, 0.03, 0.1, 0.3)] + [(1.0, 0.1, 0.1, "plain"), (0.1, 1.0, 0.1, "plain")]
GRID += [(0.1, Cr, c, "plain") for Cr in (0.01, 0.1) for c in (0.05, 0.2)] + [(0.03, 0.03, 0.1, "free"), (0.03, 0.03, 0.15, "free"), (0.03, 0.1, 0.1, "free")]
TWO = "two separate questions"


def name_of(g):
    return "planned C {}, relapse C {}, clock {}, {}".format(*g)


def two_questions(Z, code, H, C=0.03):
    back = code > 0
    one = LogisticRegression(C=C, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
    two = LogisticRegression(C=C, max_iter=3000).fit(Z[back], code[back] == 2).predict_proba(H)[:, 1]
    return np.column_stack([1 - one, one * (1 - two), one * two])


def both(X, train, held):
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    s = sp.diags(free_scale(columns))
    return {"plain": Z, "free": sp.csr_matrix(Z @ s)}, {"plain": H, "free": sp.csr_matrix(H @ s)}


def one_fold(X, code, drawn, train, held, number):
    Z, H = both(X, train, held)
    p, notes, last = {"real": {TWO: two_questions(Z["plain"], code[train], H["plain"])}}, {}, {}
    for g in GRID:
        Ca, Cr, c, kind = g
        m = fit_story(Z[kind], code[train], "clock", Ca, Cr, start=last.get(kind), fixed=c)
        last[kind] = m["v"]
        p["real"][name_of(g)] = story_probabilities(m, H[kind])
        notes[name_of(g)] = {"loss": m["loss"], "converged": m["converged"]}
        if g in ((0.1, 0.1, 0.1, "plain"), (0.03, 0.03, 0.1, "free")):
            notes[name_of(g)]["loss from three fresh starts"] = [fit_story(Z[kind], code[train], "clock", Ca, Cr, seed=s, fixed=c)["loss"] for s in range(3)]
    for truth, d in drawn.items():
        p[truth] = {TWO: two_questions(Z["plain"], d[train], H["plain"])}
        for g in ((0.1, 0.1, 0.1, "plain"), (0.03, 0.03, 0.1, "free")):
            p[truth][name_of(g)] = story_probabilities(fit_story(Z[g[3]], d[train], "clock", g[0], g[1], fixed=g[2]), H[g[3]])
    return held, p, notes


def derivative_error():
    random, h, worst = np.random.default_rng(SEED), 1e-6, 0.0
    ea, er = random.normal(-2, 1.5, 200), random.normal(0, 1.5, 200)
    for t in (-3.0, -2.2, -1.0):
        _, d = log_probabilities(ea, er, t, "clock")
        for j, k in enumerate(("no", "late", "soon")):
            for i, up in enumerate(((h, 0, 0), (0, h, 0), (0, 0, h))):
                numeric = (log_probabilities(ea + up[0], er + up[1], t + up[2], "clock")[0][:, j] - log_probabilities(ea - up[0], er - up[1], t - up[2], "clock")[0][:, j]) / (2 * h)
                worst = max(worst, float(np.abs(numeric - d[k][i]).max()))
    total = np.exp(log_probabilities(ea, er, -2.2, "clock")[0]).sum(axis=1)
    return {"largest error of a derivative": worst, "largest distance of the sum of the three chances from 1": float(np.abs(total - 1).max())}


def verify(X, y):
    label, kinds = y.to_numpy(), kind_of(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    code, fold, random = real.argmax(axis=1), np.zeros(len(X), int), np.random.default_rng(SEED)
    out = {"likelihood": derivative_error()}
    everybody = np.arange(len(X))
    Z, _ = both(X, everybody, everybody[:10])
    truths, drawn = {}, {}
    for title, g in (("truth A: mixture, plain", (0.1, 0.1, 0.1, "plain")), ("truth B: mixture, free numbers and destination", (0.03, 0.03, 0.1, "free"))):
        m = fit_story(Z[g[3]], code, "clock", g[0], g[1], fixed=g[2])
        truths[title], a = story_probabilities(m, Z[g[3]]), routes(m, Z[g[3]])[0]
        out[title] = {"average a by destination": {k: float(a[kinds == k].mean()) for k in np.unique(kinds)}, "share of early returns that are planned": float(a.sum() / truths[title][:, 2].sum())}
    truths["truth C: two separate questions"] = two_questions(Z["plain"], code, Z["plain"])
    for title, p in truths.items():
        drawn[title] = (random.random((len(p), 1)) > p.cumsum(axis=1)[:, :2]).sum(axis=1)
    done = Parallel(n_jobs=2, backend="multiprocessing")(delayed(one_fold)(X, code, drawn, tr, te, k) for k, (tr, te) in enumerate(outer_folds(X, y), 1))
    held_out, out["fits"] = {}, {}
    for k, (held, p, notes) in enumerate(done):
        fold[held], out["fits"][f"fold {k + 1}"] = k, notes
        for t in p:
            for n, v in p[t].items():
                held_out.setdefault(t, {}).setdefault(n, np.zeros((len(X), 3)))[held] = v
    out["scores"] = {}
    for t, models in held_out.items():
        c = code if t == "real" else drawn[t]
        out["scores"][t] = judge(np.array(CLASSES)[c], c, fold, models, lambda n: TWO)
    s = out["scores"]["real"]
    best = min((n for n in s if n != TWO), key=lambda n: s[n]["log loss"]["average"])
    A, names = readable(X)
    show = dict.fromkeys([TWO, best, name_of((0.1, 0.1, 0.1, "plain")), name_of((0.03, 0.03, 0.1, "free"))])
    out["slopes reproduced"], out["cells that truly reverse"] = {}, {}
    for t, models in held_out.items():
        c = code if t == "real" else drawn[t]
        use = {n: models[n] for n in show if n in models}
        if t != "real":
            use["the truth itself"] = truths[t]
        out["slopes reproduced"][t], table = compare_slopes(A, names, kinds, np.eye(3)[c], use)
        out["cells that truly reverse"][t] = reversals(table, use)
        if t == "real":
            out["slopes"] = {q: {k: table[q][k] for k in ("earlier inpatient visits (log)", "number of diagnoses", "payer not recorded")} for q in table}
    return out
