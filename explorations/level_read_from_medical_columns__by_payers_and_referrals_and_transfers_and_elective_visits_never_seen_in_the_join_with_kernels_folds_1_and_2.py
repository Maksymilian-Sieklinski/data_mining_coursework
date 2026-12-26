"""The repair of the level was found on nine ways of recording. Does it hold for groups it was not found on? Folds 1 and 2; two other scripts run folds 3 and 4, and fold 5."""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.scores import all_scores
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose
from experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import PARTS, bayes, kernels
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import (
    fit_weights, join)
from explorations.class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients import rescale
from explorations.level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties import match
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, losses, returning, timing
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import MODELS, apply, train_one

NAME = "level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2"
MOTIVATED_BY = """`gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2` and its folds 3 to 5: the level from medical columns raises urgency on new ways on all folds, and a common shift
explains only 41% of it. But the repair was found and scored on the same nine ways, so it may fit only them. The main agent asked for groups it was not found on, in the candidate for the final model, the join of naive Bayes and kernels."""
MODE = "FOCUS"
QUESTION = """Does the unchanged repair (class factors that give a group the average prediction of a logistic regression without the five administrative columns, learned without outcomes) help on groups left out of training that it was not found on?
COUNTING groups, where the label is an office entry: (1) the nine payer codes with at least 900 patients, together; (2) admission by physician or clinic referral (sources 1 and 2), together.
CONTROLS, where patients really differ: (3) transferred in from a hospital, nursing or other facility (sources 4, 5, 6); (4) elective visits (type 3). Empty codes are not used, because empty fields defined the nine ways; the emergency room and
emergency type are not used, because over half of all rows would leave the training set.
Confirmed for a counting set if urgency rises on all 5 folds AND beats one common shift on average and on at least 4 folds. Both sets confirmed: the repair holds in general. One: partly. None: it does not carry over beyond empty fields.
In the controls it should not raise urgency on all 5 folds. If it does, the reason (administrative values push the level by accident, real differences of patients do not) is not supported.
Expected: both counting sets are confirmed, but with a smaller gain (about 0.002) than on the ways (0.005), because one unknown value among known administrative values misleads the level less. The five columns left out by the medical model stay the same,
since payer, source and type are already among them."""
MEMORY_GB = 10
GPU = True
FOLDS = (0, 1)
PAYERS = ("MC", "HM", "SP", "BC", "MD", "CP", "UN", "CM", "OG")
SETS = {"counting: payers": [("payer_code", v) for v in PAYERS], "counting: referrals": [("admission_source_id", v) for v in "12"],
        "control: transferred in": [("admission_source_id", v) for v in "456"], "control: elective": [("admission_type_id", "3")]}
MAKE = dict(zip(PARTS, (bayes, kernels)))


def study(X, y, which):
    with neutral_smoothing():
        return every_fold(X, y, which)


def every_fold(X, y, which):
    names, t = np.array(CLASSES), y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    medical, whole, inside = MODELS["no administrative columns"], {}, {}
    folds = outer_folds(X, y)
    for number in [i for i in which if i < len(folds)]:
        train, new = folds[number]
        Xt, yt, Xn = X.iloc[train], y.iloc[train], X.iloc[new]
        held = [np.zeros((len(train), 3)) for _ in PARTS]
        for a, b in inner_splits(Xt, yt, 3):
            for j, k in enumerate(PARTS):
                held[j][b] = MAKE[k](Xt.iloc[a], yt.iloc[a])(Xt.iloc[b])
                torch.cuda.empty_cache()
        top = fit_weights(Xt, yt, held)
        known = join(top["models"], [MAKE[k](Xt, yt)(Xn).astype(float) for k in PARTS])
        torch.cuda.empty_cache()
        own, away, factor, at = {}, {}, {}, {}
        for column, value in [g for groups in SETS.values() for g in groups]:
            g, a, b = (column, value), (Xt[column] == value).to_numpy(), (Xn[column] == value).to_numpy()
            if a.sum() < 20 or not b.any():    # only in a quick check
                continue
            p, q = [], []
            for k in PARTS:
                run = MAKE[k](Xt.iloc[~a], yt.iloc[~a])
                p.append(run(Xt.iloc[a]).astype(float))
                q.append(run(Xn.iloc[b]).astype(float))
                del run
                torch.cuda.empty_cache()
            own[g], away[g], at[g] = join(top["models"], p), join(top["models"], q), b
            average = apply(train_one(Xt.iloc[~a], yt.iloc[~a], medical), Xt.iloc[a]).mean(axis=0)
            factor[g] = match(own[g], average)
            label = t[train[a]]
            back = best(returning, own[g], label)
            early = best(timing, returning(own[g], back), label)
            note = {"training and validation patients": [a.sum(), b.sum()], "old shares": np.bincount(t[train[~a]], minlength=3) / (~a).sum(), "real shares": np.bincount(label, minlength=3) / len(label),
                    "average, the join": own[g].mean(axis=0), "average, medical columns": average, "two numbers": [back, early]}
            for n, v in note.items():
                inside.setdefault(f"{column} {value}", {}).setdefault(n, []).append(np.asarray(v, float).tolist())
        size = {g: len(own[g]) for g in own}

        def common(others):
            return np.exp(np.average([np.log(factor[h]) for h in others], axis=0, weights=[size[h] for h in others]))

        for name, groups in SETS.items():
            groups = [g for g in groups if g in own]
            if not groups:
                continue
            rows, tables = np.concatenate([np.flatnonzero(at[g]) for g in groups]), {}
            for g in groups:
                q, near, far = away[g], [h for h in groups if h != g], [h for h in own if h != g]
                back, early = inside[f"{g[0]} {g[1]}"]["two numbers"][-1]
                made = {"group known": known[at[g]], "never seen": q, "own level from medical columns": rescale(q, factor[g]), "two numbers learned from outcomes": timing(returning(q, back), early)}
                if near:
                    made["common shift of the other groups of the set"] = rescale(q, common(near))
                if far:
                    made["common shift of all other groups"] = rescale(q, common(far))
                for how, p in made.items():
                    tables.setdefault(how, []).append(p)
                    inside[f"{g[0]} {g[1]}"].setdefault(f"log loss, {how}", []).append(float(losses(p, t[new[at[g]]]).mean()))
            for how, p in tables.items():
                p = np.vstack(p)
                s = all_scores(names[t[new[rows]]], choose(p, top["factors"]), p)
                for n, v in {"log loss": float(losses(p, t[new[rows]]).mean()), **{n: s[n] for n in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC >30", "ROC-AUC <30")}}.items():
                    whole.setdefault(name, {}).setdefault(how, {}).setdefault(n, []).append(v)
    return {"scores, one value per fold": whole, "inside each group, one value per fold": inside}


def explore(X, y):
    return study(X, y, FOLDS)
