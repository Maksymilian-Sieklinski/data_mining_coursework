"""Leave a whole way of recording out of training: what do models lose on the patients recorded that way, and what repairs it?"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    choose, choose_factors, in_order, make_columns, new_classifier)
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    block, pairs_of)
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import (
    EMPTY, best, late_missing, losses, pattern_of, returning)

NAME = "ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them"
MOTIVATED_BY = """`patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them`: the group that lacks late returns has habits of care of its own
(drugs, tests and codes alone recognise it with ROC-AUC 0.94 to 0.96), while patients outside it who look alike do not lack them. So a way of recording stands for a narrow place
or period, and what a model learned about the others may not hold there. Our folds never show this, because each way of recording is in all of them."""
MODE = "FOCUS"
QUESTION = """If all patients with one way of recording are left out of training, how much worse are they predicted than when equally many random rows are left out? Expected: the ranking inside the
group hardly suffers, because what makes a patient sick is the same everywhere, but the level of >30 is wrong, so log loss suffers; the model without administrative columns loses less than the
one with them, and products lose most. Then: does one number per group, learned from a few of its patients, repair the loss, and is a share of missing late returns better than a shift of returning?"""
MEMORY_GB = 6
C = 0.03
MODELS = {"all columns": (False, False), "no administrative columns": (True, False), "all columns and administrative products": (False, True)}


def group_of(X):
    P = pattern_of(X)
    out = np.full(len(X), "other", dtype=object)
    for g in ("P-TO-", "PSTO-", "-STO-", "--TO-", "P--O-"):
        out[P == g] = g
    first, third, fourth, last = (np.array([p[k] for p in P]) for k in (0, 2, 3, 4))
    out[(first == "-") & (third == "-") & (fourth == "O")] = "payer and type empty, source filled"
    out[(first == "-") & (fourth == "-")] = "payer and source empty"
    out[(first == "P") & (fourth == "-")] = "payer filled, source empty"
    out[last == "W"] = "weight recorded"
    return out


def train_one(X, y, kind):
    drop, products = kind
    A = X.drop(columns=list(EMPTY)) if drop else X
    columns = make_columns(A)
    Z = sp.csr_matrix(columns.fit_transform(A))
    pairs = pairs_of(columns, Z, np.ones(len(A), bool)) if products else []
    if pairs:
        Z = sp.hstack([Z, block(columns, Z, pairs, np.ones(len(A), bool), 1.0)], format="csr")
    return columns, pairs, new_classifier().set_params(C=C).fit(Z, y), drop


def apply(m, X):
    columns, pairs, classifier, drop = m
    V = sp.csr_matrix(columns.transform(X.drop(columns=list(EMPTY)) if drop else X))
    if pairs:
        V = sp.hstack([V, block(columns, V, pairs, np.ones(len(X), bool), 1.0)], format="csr")
    return in_order(classifier, V)


def explore(X, y):
    t, G, rng = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), group_of(X), np.random.default_rng(SEED)
    names = [g for g in np.unique(G) if g != "other"]
    inside, whole, repair, unseen = {}, {}, {}, {}

    def measure(rows, q, factors):
        s = all_scores(y.iloc[rows], choose(q, factors), q)
        O = np.bincount(t[rows], minlength=3)
        return {"log loss": float(losses(q, t[rows]).mean()), **{k: np.nan if s[k] is None else s[k] for k in ("urgency", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "recall <30")},
                ">30 observed over expected": float(O[1] / q[:, 1].sum()), "<30 observed over expected": float(O[2] / q[:, 2].sum())}

    for train, new in outer_folds(X, y):
        jobs, kept = {}, {}
        for g in names:
            own = G[train] == g
            kept[g, "left out"] = train[~own]
            kept[g, "random rows left out"] = np.sort(rng.permutation(train)[own.sum():])
            left = X.iloc[train[~own]]
            rare = np.zeros((G[new] == g).sum(), bool)
            for c in list(EMPTY)[:4]:
                n = left[c].value_counts()
                rare |= X.iloc[new[G[new] == g]][c].map(n).fillna(0).to_numpy() < 50
            unseen.setdefault(g, []).append(float(rare.mean()))
        with ThreadPoolExecutor(2) as pool:
            for k, kind in MODELS.items():
                jobs[k, None, "everything"] = pool.submit(train_one, X.iloc[train], y.iloc[train], kind)
                for (g, how), rows in kept.items():
                    if not (kind[1] and how != "left out"):
                        jobs[k, g, how] = pool.submit(train_one, X.iloc[rows], y.iloc[rows], kind)
                for i, (a, b) in enumerate(inner_splits(X.iloc[train], y.iloc[train], 3)):
                    jobs[k, i, "inner"] = pool.submit(train_one, X.iloc[train[a]], y.iloc[train[a]], kind)
            models = {k: j.result() for k, j in jobs.items()}
        splits = inner_splits(X.iloc[train], y.iloc[train], 3)
        for k in MODELS:
            P = np.zeros((len(train), 3))
            for i, (_, b) in enumerate(splits):
                P[b] = apply(models[k, i, "inner"], X.iloc[train[b]])
            factors, _ = choose_factors(y.iloc[train], P)
            all_new = apply(models[k, None, "everything"], X.iloc[new])
            put = {how: all_new.copy() for how in ("left out", "random rows left out")}
            for g in names:
                at = G[new] == g
                rows = new[at]
                store = inside.setdefault(g, {}).setdefault(k, {})
                store.setdefault("everything", []).append(measure(rows, all_new[at], factors))
                for how in put:
                    if (k, g, how) in models:
                        put[how][at] = apply(models[k, g, how], X.iloc[rows])
                        store.setdefault(how, []).append(measure(rows, put[how][at], factors))
                # One number learned from some training patients of the group, on top of the model that never saw it.
                own = rng.permutation(train[G[train] == g])
                R, q = apply(models[k, g, "left out"], X.iloc[own]), put["left out"][at]
                for n in (100, 300, 1000, len(own)):
                    n = min(n, len(own))
                    for f, form in (("late returns missing", late_missing), ("odds of returning", returning)):
                        fixed = form(q, best(form, R[:n], t[own[:n]]))
                        repair.setdefault(k, {}).setdefault(g, {}).setdefault(f"{f}, from {n if n in (100, 300, 1000) else 'all'} patients", []).append(float(losses(fixed, t[rows]).mean()))
            use = G[new] != "other"
            whole.setdefault(k, {}).setdefault("everything", []).append(measure(new[use], all_new[use], factors))
            for how in put if not MODELS[k][1] else ("left out",):
                whole[k].setdefault(how, []).append(measure(new[use], put[how][use], factors))

    def turn(folds):
        return {s: [f[s] for f in folds] for s in folds[0]}

    return {"rows per group": {g: int((G == g).sum()) for g in names},
            "share of the group with an administrative value that fewer than 50 remaining rows have": unseen,
            "every patient predicted by a model that never saw their way of recording, 5 folds": {k: {h: turn(v) for h, v in d.items()} for k, d in whole.items()},
            "inside each group, average over folds": {g: {k: {h: {s: float(np.mean(v)) for s, v in turn(w).items()} for h, w in d.items()} for k, d in e.items()} for g, e in inside.items()},
            "inside each group, log loss of left out minus random rows left out, times 1000, 5 folds": {g: {k: [1000 * (a["log loss"] - b["log loss"]) for a, b in zip(d["left out"], d["random rows left out"])]
                                                                                                       for k, d in e.items() if "random rows left out" in d} for g, e in inside.items()},
            "log loss after repair, average over folds": {k: {g: {f: float(np.mean(v)) for f, v in e.items()} for g, e in d.items()} for k, d in repair.items()}}
