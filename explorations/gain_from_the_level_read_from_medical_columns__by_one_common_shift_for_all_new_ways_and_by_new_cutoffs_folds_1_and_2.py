"""Is the repaired level of a new way of recording knowledge about that way, or only one shift that every new way needs? Folds 1 and 2; another script runs folds 3 to 5."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import (
    fit_weights, join)
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PARTS, fit_parts
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind
from explorations.class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients import repairs, rescale
from explorations.level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties import match
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import MODELS, apply, group_of, train_one

NAME = "gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2"
MOTIVATED_BY = """`level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2` and its folds 3 to 5: the level from medical columns raises urgency of the joined model by 0.0054 on
all folds, but its log loss does not move, F1 of >30 rises and F2 of <30 falls. A better level should lower the log loss. The gain may therefore be one shift from <30 to >30 that every new way
needs, which is only another choice of cut-offs. This must be settled before the repair is recommended; more ways to guess a level would be read wrongly without it."""
MODE = "FOCUS"
QUESTION = """How much of the gain in urgency remains when (a) every new way gets the same class factors, the average of the factors of the other ways, and (b) the untouched and the repaired model both get cut-offs chosen on the
other ways left out? Expected for the joined model: the common shift gives more than half of the gain on average, and with new cut-offs for both the repaired model is no longer better on all folds. Expected for logistic regression with all columns,
whose log loss did fall: the common shift gives less than half, and the repaired model stays better on all folds with new cut-offs. Also: how many patients without outcomes the repair needs (expected: 100 are enough for 80% of its gain)."""
MEMORY_GB = 7
GPU = True
FOLDS = (0, 1)


def study(X, y, which):
    G, names = group_of(X), np.array(CLASSES)
    t = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    whole, shifts = {}, {}
    medical, plain = MODELS["no administrative columns"], MODELS["all columns"]
    folds = outer_folds(X, y)
    for number in [i for i in which if i < len(folds)]:
        train, new = folds[number]
        new = new[G[new] != "other"]
        rng = np.random.default_rng(SEED + number)
        Xt, yt = X.iloc[train], y.iloc[train]
        ways = [g for g in np.unique(G) if g != "other" and (G[train] == g).sum() >= 20 and (G[new] == g).any()]
        new = new[np.isin(G[new], ways)]
        parts = fit_parts(Xt, yt, PARTS)
        top = fit_weights(Xt, yt, [parts["held out"][k] for k in PARTS])
        del parts
        L = np.zeros((len(train), 3))
        for a, b in inner_splits(Xt, yt, 3):
            L[b] = apply(train_one(Xt.iloc[a], yt.iloc[a], plain), Xt.iloc[b])
        usual = {"joined": top["factors"], "logistic regression": choose_factors(yt, L)[0]}
        own, away, level, label = {}, {}, {}, {g: t[train[G[train] == g]] for g in ways}
        old = {g: np.bincount(t[train[G[train] != g]], minlength=3) / (G[train] != g).sum() for g in ways}
        for g in ways:
            a, b = G[train] == g, G[new] == g
            p, q = [], []
            for k in PARTS:
                torch.cuda.empty_cache()
                run = train_kind(k, Xt.iloc[~a], yt.iloc[~a])
                p.append(run(Xt.iloc[a]).astype(float))
                q.append(run(X.iloc[new[b]]).astype(float))
            own["joined", g], away["joined", g] = join(top["models"], p), join(top["models"], q)
            m = train_one(Xt.iloc[~a], yt.iloc[~a], plain)
            own["logistic regression", g], away["logistic regression", g] = apply(m, Xt.iloc[a]), apply(m, X.iloc[new[b]])
            level[g] = apply(train_one(Xt.iloc[~a], yt.iloc[~a], medical), Xt.iloc[a])
        for k in usual:
            factor = {g: match(own[k, g], level[g].mean(axis=0)) for g in ways}
            tables, cuts = {}, {}

            def put(how, g, p, cut):
                tables.setdefault(how, np.zeros((len(new), 3)))[G[new] == g] = p
                cuts.setdefault(how, np.ones((len(new), 3)))[G[new] == g] = cut

            for g in ways:
                q, others = away[k, g], [h for h in ways if h != g]
                common = np.exp(np.average([np.log(factor[h]) for h in others], axis=0, weights=[len(label[h]) for h in others]))
                put("never seen", g, q, usual[k])
                put("own level", g, rescale(q, factor[g]), usual[k])
                put("common shift", g, rescale(q, common), usual[k])
                put("own level without the common shift", g, rescale(q, factor[g] / common), usual[k])
                put("two numbers learned from outcomes", g, repairs(own[k, g], label[g], old[g])["two numbers learned from outcomes"][0](q), usual[k])
                truth = names[np.concatenate([label[h] for h in others])]
                put("never seen, new cut-offs", g, q, choose_factors(truth, np.vstack([own[k, h] for h in others]))[0])
                put("own level, new cut-offs", g, rescale(q, factor[g]), choose_factors(truth, np.vstack([rescale(own[k, h], factor[h]) for h in others]))[0])
                for n in (30, 100, 300):
                    few = rng.choice(len(label[g]), min(n, len(label[g])), replace=False)
                    put(f"own level, from {n} patients", g, rescale(q, match(own[k, g][few], level[g][few].mean(axis=0))), usual[k])
                shifts.setdefault(k, {}).setdefault(g, []).append(np.log(factor[g]).tolist())
            for how, p in tables.items():
                s = all_scores(names[t[new]], names[(p * cuts[how]).argmax(axis=1)], p)
                for n, v in {"log loss": float(losses(p, t[new]).mean()), **{n: s[n] for n in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC >30", "ROC-AUC <30")}}.items():
                    whole.setdefault(k, {}).setdefault(how, {}).setdefault(n, []).append(v)
    return {"scores, one value per fold": whole, "logarithms of the class factors NO, >30, <30 that set the level, one per fold": shifts}


def explore(X, y):
    return study(X, y, FOLDS)
