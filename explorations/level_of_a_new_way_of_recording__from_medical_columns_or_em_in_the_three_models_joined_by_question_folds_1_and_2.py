"""Does the level read from medical columns, without outcomes, also repair the best joined model on ways of recording it never saw? Folds 1 and 2; another script runs folds 3 to 5."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import (
    fit_weights, join)
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PARTS, fit_parts
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind
from explorations.class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients import repairs, rescale
from explorations.level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties import match, towards
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import losses
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import MODELS, apply, group_of, train_one

NAME = "level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2"
MOTIVATED_BY = """`level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties`: for logistic regression, giving a new way the average prediction of a model without
administrative columns raises urgency on all folds (0.451 to 0.459), half of what two numbers learned from outcomes give, while EM only does harm. The best joined model loses 0.0238 on new ways, half of it level, and errs in the
same direction in the large ways. If the repair works there too, the best model becomes sturdier without any outcome. More variants of EM were the alternative, but its smoothing chose to switch it off."""
MODE = "FOCUS"
QUESTION = """Three models joined by question, on ways of recording left out of training: how much urgency comes back when the level of a way is set, from its training patients without outcomes, to the average prediction of a logistic
regression without administrative columns? Expected: urgency rises on every fold by at least 0.004, a third of the 0.0119 that two numbers learned from outcomes win back; the old shares do nearly as well; EM and the plain average
harm on every fold. Control: when the join knows the way, the same step lowers urgency, because there the administrative columns say something true about the level."""
MEMORY_GB = 7
GPU = True
FOLDS = (0, 1)


def study(X, y, which):
    G, names = group_of(X), np.array(CLASSES)
    t = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ways, whole, inside = [g for g in np.unique(G) if g != "other"], {}, {}
    medical = MODELS["no administrative columns"]
    folds = outer_folds(X, y)
    for number in [i for i in which if i < len(folds)]:
        train, new = folds[number]
        new = new[G[new] != "other"]
        Xt, yt = X.iloc[train], y.iloc[train]
        model = fit_parts(Xt, yt, PARTS)
        held = [model["held out"][k] for k in PARTS]
        top = fit_weights(Xt, yt, held)
        inner = join(top["models"], held)    # the join on training patients that its parts did not see
        factors = top["factors"]
        known = join(top["models"], [model["full"][k](X.iloc[new]).astype(float) for k in PARTS])
        del model
        M = np.zeros((len(train), 3))
        for a, b in inner_splits(Xt, yt, 3):
            M[b] = apply(train_one(Xt.iloc[a], yt.iloc[a], medical), Xt.iloc[b])
        medical_factors = choose_factors(yt, M)[0]
        zero = lambda: np.zeros((len(new), 3))
        tables = {"way known": known, "way known, level: average from medical columns": zero(), "logistic regression without administrative columns, never seen": zero(), "never seen": zero(),
                  "level: old shares": zero(), "level: average from medical columns": zero()}
        for g in ways:
            a, b = G[train] == g, G[new] == g
            if a.sum() < 20 or not b.any():
                continue
            p, q = [], []
            for k in PARTS:
                torch.cuda.empty_cache()
                run = train_kind(k, Xt.iloc[~a], yt.iloc[~a])
                p.append(run(Xt.iloc[a]).astype(float))
                q.append(run(X.iloc[new[b]]).astype(float))
            p, q = join(top["models"], p), join(top["models"], q)
            m = train_one(Xt.iloc[~a], yt.iloc[~a], medical)
            old, average = np.bincount(t[train[~a]], minlength=3) / (~a).sum(), apply(m, Xt.iloc[a]).mean(axis=0)
            tables["way known, level: average from medical columns"][b] = rescale(known[b], match(inner[a], M[a].mean(axis=0)))
            tables["logistic regression without administrative columns, never seen"][b] = apply(m, X.iloc[new[b]])
            tables["never seen"][b] = q
            tables["level: old shares"][b] = rescale(q, towards(p, old, 0.0))
            tables["level: average from medical columns"][b] = rescale(q, match(p, average))
            note = {"old shares": old, "real shares": np.bincount(t[train[a]], minlength=3) / a.sum(), "average, the join": p.mean(axis=0), "average, medical columns": average, "validation patients": b.sum()}
            for how, (f, shares) in repairs(p, t[train[a]], old).items():
                tables.setdefault(how, zero())[b] = f(q)
                if how == "EM":
                    note["shares, EM"] = shares
            note.update({f"log loss, {h}": losses(v[b], t[new[b]]).mean() for h, v in tables.items()})
            for n, v in note.items():
                inside.setdefault(g, {}).setdefault(n, []).append(np.asarray(v, float).tolist())
        filled = tables["never seen"].sum(axis=1) > 0    # only a quick check has ways without enough patients
        for h, p in tables.items():
            s = all_scores(names[t[new][filled]], choose(p[filled], medical_factors if h.startswith("logistic") else factors), p[filled])
            for n, v in {"log loss": float(losses(p[filled], t[new][filled]).mean()), **{n: s[n] for n in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}}.items():
                whole.setdefault(h, {}).setdefault(n, []).append(v)
    return {"scores, one value per fold": whole, "inside each way, one value per fold": inside}


def explore(X, y):
    return study(X, y, FOLDS)
