"""The best model so far joins three models with learned weights. Does its lead survive on ways of recording that no part has seen?"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import (
    fit_weights, inputs, join, log_odds, part_weights)
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PARTS, fit_parts
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, losses, returning, timing
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen"
MOTIVATED_BY = """`models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training`: three models lose 0.024 to 0.029 urgency on ways of recording they never saw, and two of
them are parts of the best model so far. The lead of that model over its best part is only 0.005 on known ways, so a loss that is a little larger would remove it. The choice of the final
model depends on this. Building a sturdier model first would be the alternative, but it would not say whether the present one needs replacing."""
MODE = "BROAD"
QUESTION = """Does the joined model still beat each of its three parts, and their plain average, when all patients with one way of recording are left out of training? Is its loss one of level or of ranking,
which part and which question (whether, when) loses most, and would weights and cut-offs learned from ways left out serve better? Expected: the join keeps a lead over every part on all folds, because
averaging out the noise of the parts does not depend on the way, but it loses at least as much as naive Bayes (0.024), because its weights were learned where all parts knew the way."""
MEMORY_GB = 7
GPU = True
LARGEST = "P-TO-"    # the way for which equally many random rows are also left out, to see what the smaller training set costs
WHOLE = [*PARTS, "plain average", "joined"]


def join_with(C, tables, y):
    """The two joining regressions with penalties already chosen."""
    models, late = {}, y != "NO"
    for q, target, rows in (("whether", late, np.ones(len(y), bool)), ("when", y == "<30", late)):
        models[q] = LogisticRegression(C=C[q], max_iter=5000).fit(inputs([t[rows] for t in tables], q), target[rows])
    return models


def everything(models, tables):
    return {**dict(zip(PARTS, tables)), "plain average": np.mean(tables, axis=0), "joined": join(models, tables)}


def inside(real, score, G):
    """ROC-AUC inside each way of recording, averaged with its rows as weights: it does not see differences of level between ways."""
    rows, area = [], []
    for g in np.unique(G):
        r = real[G == g]
        if len(r) >= 50 and 0 < r.sum() < len(r):
            rows.append(len(r))
            area.append(roc_auc_score(r, score[G == g]))
    return float(np.average(area, weights=rows)) if rows else np.nan


def measure(y, p, factors, G):
    s, t, late = all_scores(y, choose(p, factors), p), np.array([CLASSES.index(v) for v in y]), y != "NO"
    whether, when = log_odds(p, "whether"), log_odds(p, "when")
    return {**{k: s[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}, "log loss": float(losses(p, t).mean()),
            "whether, ROC-AUC": roc_auc_score(late, whether), "when, ROC-AUC": roc_auc_score(y[late] == "<30", when[late]),
            "whether, ROC-AUC inside ways": inside(late, whether, G), "when, ROC-AUC inside ways": inside(y[late] == "<30", when[late], G[late]),
            "ROC-AUC <30 inside ways": inside(y == "<30", p[:, 2], G), "ROC-AUC >30 inside ways": inside(y == ">30", p[:, 1], G),
            **{f"{c} observed over expected": float((y == c).sum() / p[:, i].sum()) for i, c in enumerate(CLASSES)}}


def explore(X, y):
    G, real, out, by_way, weights = group_of(X), y.to_numpy(), {}, {}, {}
    ways = [g for g in np.unique(G) if g != "other"]

    for number, (train, new) in enumerate(outer_folds(X, y)):
        new = new[G[new] != "other"]
        model = fit_parts(X.iloc[train], y.iloc[train], PARTS)
        held, H, t = [model["held out"][k] for k in PARTS], G[new], real[train]
        top = fit_weights(X.iloc[train], y.iloc[train], held)
        factors = {k: top["factors"] if k == "joined" else choose_factors(t, p)[0] for k, p in everything(top["models"], held).items()}
        result = {"known": everything(top["models"], [model["full"][k](X.iloc[new]).astype(float) for k in PARTS])}
        del model["full"], model["inner"]

        # Models without one way: what they say about its training patients (for a repair, and to learn weights) and its validation patients.
        own, away = [np.zeros((len(train), 3)) for _ in PARTS], [np.zeros((len(new), 3)) for _ in PARTS]
        control = [result["known"][k].copy() for k in PARTS]
        rng = np.random.default_rng(SEED)
        for g in ways:
            a, b = G[train] == g, H == g
            for j, k in enumerate(PARTS):
                torch.cuda.empty_cache()
                run = train_kind(k, X.iloc[train[~a]], y.iloc[train[~a]])
                if a.any():
                    own[j][a] = run(X.iloc[train[a]])
                if b.any():
                    away[j][b] = run(X.iloc[new[b]])
                if g == LARGEST and b.any():
                    fewer = np.sort(rng.permutation(train)[a.sum():])
                    control[j][b] = train_kind(k, X.iloc[fewer], y.iloc[fewer])(X.iloc[new[b]])
        result["never seen"] = everything(top["models"], away)
        unseen = everything(top["models"], own)

        # The same models, joined and cut without the held-out predictions of the way that is tested.
        named = G[train] != "other"
        special = {k: np.zeros((len(new), 3)) for k in ("joined, weights and cut-offs learned without the way", "joined, weights and cut-offs learned from ways left out", "joined, weights from ways left out, usual cut-offs",
                                                        "naive Bayes with pairs, cut-offs learned without the way")}
        cut = {k: np.ones((len(new), 3)) for k in special}
        for g in ways:
            a, b = G[train] == g, H == g
            if not b.any():
                continue
            clean, taught = join_with(top["C"], [p[~a] for p in held], t[~a]), join_with(top["C"], [p[named & ~a] for p in own], t[named & ~a])
            here = [p[b] for p in away]
            for k, models, rows, tables in (("joined, weights and cut-offs learned without the way", clean, ~a, held), ("joined, weights and cut-offs learned from ways left out", taught, named & ~a, own)):
                special[k][b] = join(models, here)
                cut[k][b] = choose_factors(t[rows], join(models, [p[rows] for p in tables]))[0]
                weights.setdefault(k, {}).setdefault(g, []).append({q: part_weights(c).tolist() for q, c in models.items()})
            special["joined, weights from ways left out, usual cut-offs"][b], cut["joined, weights from ways left out, usual cut-offs"][b] = join(taught, here), factors["joined"]
            special["naive Bayes with pairs, cut-offs learned without the way"][b], cut["naive Bayes with pairs, cut-offs learned without the way"][b] = here[0], choose_factors(t[~a], held[0][~a])[0]

        # Two numbers per way learned from its training patients repair the level (of returning and of timing), but not the ranking inside the way.
        for k in WHOLE:
            fixed = result["never seen"][k].copy()
            for g in ways:
                a, b = G[train] == g, H == g
                if a.sum() >= 20 and b.any():
                    seen, label = unseen[k][a], np.array([CLASSES.index(v) for v in t[a]])
                    back = best(returning, seen, label)
                    early = best(timing, returning(seen, back), label)
                    fixed[b] = timing(returning(fixed[b], back), early)
            result.setdefault("never seen, two numbers per way repaired", {})[k] = fixed

        rows = {"all ways": np.ones(len(new), bool), "without payer filled, source empty": H != "payer filled, source empty", LARGEST: H == LARGEST}
        result[f"random rows left out instead of {LARGEST}"] = everything(top["models"], control)
        for where, use in rows.items():
            for how, tables in result.items():
                if (where == LARGEST or not how.startswith("random")) and use.any():
                    for k, p in tables.items():
                        for s, v in measure(real[new][use], p[use], factors[k], H[use]).items():
                            out.setdefault(where, {}).setdefault(how, {}).setdefault(k, {}).setdefault(s, []).append(v)
            for k, p in special.items():
                if where != LARGEST:
                    for s, v in measure(real[new][use], p[use], cut[k][use], H[use]).items():
                        out[where].setdefault("never seen, other ways to join", {}).setdefault(k, {}).setdefault(s, []).append(v)
        for g in ways:
            b = H == g
            if len(np.unique(real[new][b])) == 3:
                for how in ("known", "never seen", "never seen, two numbers per way repaired"):
                    for k, p in result[how].items():
                        s = measure(real[new][b], p[b], factors[k], H[b])
                        for q in ("urgency", "log loss", "whether, ROC-AUC", "when, ROC-AUC", ">30 observed over expected", "<30 observed over expected"):
                            by_way.setdefault(g, {}).setdefault(q, {}).setdefault(k, {}).setdefault(how, []).append(s[q])
        weights.setdefault("usual", []).append({q: part_weights(c).tolist() for q, c in top["models"].items()})
        weights.setdefault("usual factors", []).append({k: np.asarray(v).tolist() for k, v in factors.items()})
        weights.setdefault("penalties", []).append(top["C"])
    return {"scores, 5 folds": out, "average inside each way": {g: {q: {k: {h: float(np.mean(v)) for h, v in e.items()} for k, e in d.items()} for q, d in w.items()} for g, w in by_way.items()},
            f"weights of {PARTS}": weights}
