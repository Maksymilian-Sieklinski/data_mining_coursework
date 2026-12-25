"""The planned route gained once numbers and destination were almost unpenalised in it. Is the gain real, and is it due to a route that is always early?"""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    choose_factors, cross_entropy, fast_urgency, make_columns)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable
from verifications.two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions import chances, fit_general, free_scale, judge, reversals

NAME = "two_hidden_routes_give_no_gain__by_controls_for_the_freed_planned_route_and_nested_selection"
CONCLUSION = """The mixture of a planned route and a relapse gives no gain and does not explain the reversed effects.
SEEN BEFORE THIS SCRIPT (two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions): a planned route added to two separate questions fell to 0
with the usual penalty, but with numbers and destination almost unpenalised in it, ROC-AUC of <30 rose by 0.0070 (all folds), and by 0.0050 when added to
the product model. This script tries to destroy that rescue.
(1) FREEDOM ALONE: the same freedom in the two questions themselves, without a route. If this gains at least half as much, the penalty mattered and not the route.
(2) ALWAYS EARLY: the same extra route, but always LATE (classes >30 and <30 exchanged in the likelihood). If this gains at least half as much, any second hidden part does.
(3) DESTINATION ALONE freed in the route: says what the penalty had blocked.
(4) LOCAL OPTIMUM: the usual penalty (C 0.1), started at the solution of the freed route. A lower training loss than from the usual start means the
route had fallen to 0 because of its start, and not because the penalised likelihood prefers it.
(5) HONEST SELECTION on 3 inner splits with the product model: no route, or a freed route with C 0.01, 0.03 or 0.1, by inner log loss; factors by inner urgency.
The rescue fails if ROC-AUC of <30 is not higher than that of the product model on all 5 folds. Urgency on all 5 folds would make it "better" by the project's rule.
EXPECTED IF THE CONCLUSION HOLDS AFTER ALL: (1) or (2) gains at least half, or (5) fails. EXPECTED IF IT IS WRONG: (1) and (2) gain less than half and (5) passes."""
USES = ["product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 8
BASE = "two questions, no route"
CHOICES = [None, 0.01, 0.03, 0.1]


def tables(X, train, held):
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    names, s = columns.get_feature_names_out(), free_scale(columns)
    d = np.array([np.sqrt(30) if "discharge" in n else 1.0 for n in names])
    return names, s, {"plain": Z, "free": sp.csr_matrix(Z @ sp.diags(s)), "destination": sp.csr_matrix(Z @ sp.diags(d))}, \
        {"plain": H, "free": sp.csr_matrix(H @ sp.diags(s)), "destination": sp.csr_matrix(H @ sp.diags(d))}


def with_route(A, B, code, Ca, reach):
    m = fit_general(A["free"], A["plain"], A["plain"], code, Ca, 0.1 if reach else 0.03, 0.03, reach)
    if not m["converged"]:
        raise RuntimeError("no convergence")
    return m, *chances(m, B["free"], B["plain"], B["plain"], reach, Ca is not None)


def one_fold(X, y, code, kinds, train, held, number):
    names, s, A, B = tables(X, train, held)
    t, k, p, notes = code[train], A["plain"].shape[1], {}, {}
    m, p[BASE], _ = with_route(A, B, t, None, False)
    route, p["early route, freed"], a = with_route(A, B, t, 0.03, False)
    notes["average a by destination"] = {d: float(a[kinds[held] == d].mean()) for d in np.unique(kinds)}
    w = route["v"][:k] * s
    order = np.argsort(w)
    notes["largest weights of the route"] = [[names[i], float(w[i])] for i in (*order[-15:][::-1], *order[:10])]
    notes["weights of numbers in the route"] = {n: float(w[i]) for i, n in enumerate(names) if n.startswith("standardscaler")}
    # (1) freedom without a route
    m = fit_general(None, A["free"], A["free"], t, None, 0.03, 0.03)
    p["no route, two questions freed"] = chances(m, None, B["free"], B["free"], planned=False)[0]
    # (2) a route that is always late
    swapped = np.array([0, 2, 1])[t]
    m = fit_general(A["free"], A["plain"], A["plain"], swapped, 0.03, 0.03, 0.03)
    q, a = chances(m, B["free"], B["plain"], B["plain"])
    p["late route, freed"], notes["average chance of the late route"] = q[:, [0, 2, 1]], float(a.mean())
    # (3) only the destination freed
    m = fit_general(A["destination"], A["plain"], A["plain"], t, 0.03, 0.03, 0.03)
    p["early route, only destination freed"] = chances(m, B["destination"], B["plain"], B["plain"])[0]
    # (4) the usual penalty from the freed solution
    usual = fit_general(A["plain"], A["plain"], A["plain"], t, 0.1, 0.03, 0.03)
    start = route["v"].copy()
    start[:k] = w
    moved = fit_general(A["plain"], A["plain"], A["plain"], t, 0.1, 0.03, 0.03, start=start)
    p["early route, usual penalty C 0.1, started at the freed solution"], a = chances(moved, B["plain"], B["plain"], B["plain"])
    notes["usual penalty: training loss from the usual start, from the freed solution, average a"] = [usual["loss"], moved["loss"], float(a.mean())]
    # (5) nested selection
    held_out = {C: np.zeros((len(train), 3)) for C in CHOICES}
    for tr, te in inner_splits(X.iloc[train], y.iloc[train], 3):
        _, _, G, K = tables(X.iloc[train], tr, te)
        for C in CHOICES:
            held_out[C][te] = with_route(G, K, t[tr], C, True)[1]
    label = np.array(CLASSES)[t]
    loss = {C: cross_entropy(label, v) for C, v in held_out.items()}
    best = min(loss, key=loss.get)
    p["product, no route"] = with_route(A, B, t, None, True)[1]
    p["product with a route chosen on inner splits"] = with_route(A, B, t, best, True)[1] if best else p["product, no route"]
    notes["nested"] = {"inner log loss": {str(C): v for C, v in loss.items()}, "chosen": str(best), "urgency without and with the route": [
        float(fast_urgency(code[held], p[n], choose_factors(label, held_out[C])[0])) for n, C in (("product, no route", None), ("product with a route chosen on inner splits", best))]}
    return held, p, notes


def verify(X, y):
    label, kinds = y.to_numpy(), kind_of(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    code, fold = real.argmax(axis=1), np.zeros(len(X), int)
    done = Parallel(n_jobs=2, backend="multiprocessing")(delayed(one_fold)(X, y, code, kinds, tr, te, k) for k, (tr, te) in enumerate(outer_folds(X, y), 1))
    held_out, out = {}, {"fits": {}}
    for k, (held, p, notes) in enumerate(done):
        fold[held], out["fits"][f"fold {k + 1}"] = k, notes
        for n, v in p.items():
            held_out.setdefault(n, np.zeros((len(X), 3)))[held] = v
    out["scores"] = judge(label, code, fold, held_out, lambda n: "product, no route" if n.startswith("product") else BASE)
    out["saved models"] = {}
    for title, name in zip(("product with corrections by destination for when", "corrections by destination for both questions"), USES):
        saved = load(name)
        rows = np.flatnonzero(X.index.isin(saved.index))
        q, guess = saved.loc[X.index[rows]], None
        guess = np.array([CLASSES.index(c) for c in q["predicted"]])
        out["saved models"][title] = {"ROC-AUC <30 and urgency, by fold": [
            [float(roc_auc_score(label[rows][h] == "<30", q["score <30"].to_numpy()[h])), float(fast_urgency(code[rows][h], np.eye(3)[guess[h]], np.ones(3)))]
            for h in (fold[rows] == k for k in range(5)) if h.any() and (label[rows][h] == "<30").any()]}
    A, names = readable(X)
    show = {n: held_out[n] for n in (BASE, "early route, freed", "no route, two questions freed", "late route, freed", "early route, only destination freed")}
    out["slopes reproduced"], table = compare_slopes(A, names, kinds, real, show)
    out["cells that truly reverse"] = reversals(table, show)
    return out
