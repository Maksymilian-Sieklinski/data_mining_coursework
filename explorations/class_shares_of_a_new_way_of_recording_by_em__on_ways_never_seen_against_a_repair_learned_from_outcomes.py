"""EM for the class shares of a way of recording that the model never saw. Does it win back what two numbers learned from outcomes win back?"""
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, make_columns
from explorations.class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients import repairs
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import MODELS, apply, group_of, train_one

NAME = "class_shares_of_a_new_way_of_recording_by_em__on_ways_never_seen_against_a_repair_learned_from_outcomes"
MOTIVATED_BY = """`class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients`: EM recovers changed shares from 3,000 patients when its assumption
holds, but it takes different patients for different shares, and it gives absurd shares on real ways even when the model knows them and their level is right. That test did not cover the
case that matters, a way the model never saw, where the level really is wrong. Repairing EM before measuring how it fails there would be guessing."""
MODE = "FOCUS"
QUESTION = """On ways left out of training, do shares found by EM from the way's training patients, without outcomes, lower the log loss or raise urgency on its validation patients?
Expected: no, log loss rises on every fold. EM will fail in all nine ways, because their patients differ inside each class too. Worst: `weight recorded`, `P--O-` and `payer and type empty, source filled`,
where EM went to an edge (one share near 1) even with a known way. The one place where its direction may be right is `payer filled, source empty` (more NO), and there it will go too far. Without administrative columns EM errs less,
but still harms. If a way were only another mix of the same kinds of patients, two things would hold: (a) inside the class NO, medical columns could not recognise the way (ROC-AUC 0.5);
(b) the error of the model's level (real share minus average prediction) would point the same way as average prediction minus old share, over the nine ways. Expected: (a) is far above 0.5 and (b) shows no clear relation."""
MEMORY_GB = 6
KINDS = ("all columns", "no administrative columns")


def recognise(X, own, train, new):
    """How well medical columns tell patients of one way from the others, among patients of one class."""
    A = X.drop(columns=list(EMPTY))
    columns = make_columns(A)
    m = LogisticRegression(C=0.03, max_iter=3000).fit(sp.csr_matrix(columns.fit_transform(A.iloc[train])), own[train])
    return float(roc_auc_score(own[new], m.decision_function(sp.csr_matrix(columns.transform(A.iloc[new])))))


def relation(a, b):
    """Correlation over the ways, and the share of all orders of the ways that give one at least as large."""
    a, b = np.asarray(a), np.asarray(b)
    real, slope = np.corrcoef(a, b)[0, 1], np.polyfit(a, b, 1)[0]
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    orders = np.array(list(permutations(range(len(a)))))
    return {"correlation": float(real), "share of random orders at least as large": float(((a[orders] @ b) / len(a) >= real - 1e-12).mean()), "slope": float(slope)}


def explore(X, y):
    t, G, names = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), group_of(X), np.array(CLASSES)
    ways = [g for g in np.unique(G) if g != "other"]
    whole, inside, known_as = {}, {}, {}

    def measure(rows, p, factors):
        s = all_scores(names[t[rows]], choose(p, factors), p)
        return {"log loss": float(losses(p, t[rows]).mean()), **{k: s[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}}

    for train, new in outer_folds(X, y):
        new = new[G[new] != "other"]
        splits = inner_splits(X.iloc[train], y.iloc[train], 3)
        with ThreadPoolExecutor(2) as pool:
            jobs = {}
            for k in KINDS:
                jobs[k, "known"] = pool.submit(train_one, X.iloc[train], y.iloc[train], MODELS[k])
                for i, (a, _) in enumerate(splits):
                    jobs[k, i] = pool.submit(train_one, X.iloc[train[a]], y.iloc[train[a]], MODELS[k])
                for g in ways:
                    rows = train[G[train] != g]
                    jobs[k, g] = pool.submit(train_one, X.iloc[rows], y.iloc[rows], MODELS[k])
            seen = {}
            for g in ways:
                seen[g] = pool.submit(recognise, X, G == g, train[t[train] == 0], new[t[new] == 0])
            models, seen = {k: j.result() for k, j in jobs.items()}, {g: j.result() for g, j in seen.items()}
        for g in ways:
            known_as.setdefault(g, []).append(seen[g])
        for k in KINDS:
            P = np.zeros((len(train), 3))
            for i, (_, b) in enumerate(splits):
                P[b] = apply(models[k, i], X.iloc[train[b]])
            factors = choose_factors(y.iloc[train], P)[0]
            tables = {"way known": apply(models[k, "known"], X.iloc[new]), "never seen": np.zeros((len(new), 3))}
            for g in ways:
                r, s = train[G[train] == g], G[new] == g
                p, q = apply(models[k, g], X.iloc[r]), apply(models[k, g], X.iloc[new[s]])
                tables["never seen"][s] = q
                old = np.bincount(t[train[G[train] != g]], minlength=3) / (G[train] != g).sum()
                note = {"training patients of the way": len(r), "old shares": old, "real shares": np.bincount(t[r], minlength=3) / len(r)}
                for how, (f, shares) in repairs(p, t[r], old).items():
                    tables.setdefault(how, np.zeros((len(new), 3)))[s] = f(q)
                    note[f"shares believed by {how}"] = shares
                for how, p in tables.items():
                    note[f"log loss, {how}"] = float(losses(p[s], t[new[s]]).mean())
                for n, v in note.items():
                    inside.setdefault(k, {}).setdefault(g, {}).setdefault(n, []).append(np.asarray(v).tolist())
            for how, p in tables.items():
                for s, v in measure(new, p, factors).items():
                    whole.setdefault(k, {}).setdefault(how, {}).setdefault(s, []).append(v)
    mean = {k: {g: {n: np.mean(v, axis=0) for n, v in d.items()} for g, d in e.items()} for k, e in inside.items()}
    points = {}
    for k, e in mean.items():
        for c, name in enumerate(CLASSES):
            level = [d["real shares"][c] - d["shares believed by plain average"][c] for d in e.values()]
            points[f"{k}, {name}"] = {
                "level error against average prediction minus old share": relation([d["shares believed by plain average"][c] - d["old shares"][c] for d in e.values()], level),
                "level error against EM share minus average prediction": relation([d["shares believed by EM"][c] - d["shares believed by plain average"][c] for d in e.values()], level)}
    return {"all ways together, 5 folds": whole, "inside each way, average of 5 folds": {k: {g: {n: v.tolist() for n, v in d.items()} for g, d in e.items()} for k, e in mean.items()},
            "share of folds with lower log loss than never seen": {k: {g: {how: float(np.mean(np.array(d[f"log loss, {how}"]) < np.array(d["log loss, never seen"]))) for how in ("plain average", "EM", "two numbers learned from outcomes")}
                                                                       for g, d in e.items()} for k, e in inside.items()},
            "ROC-AUC of recognising the way from medical columns inside the class NO, 5 folds": known_as, "over the nine ways": points}
