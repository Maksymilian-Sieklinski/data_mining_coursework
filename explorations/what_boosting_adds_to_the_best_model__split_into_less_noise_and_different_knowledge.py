"""Boosting (not taught, comparison only) adds a little to the best model. Is that knowledge, or would a second copy of the best model trained on other patients add as much?"""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, join, odds, ranking, show
from explorations.what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it import train_version

NAME = "what_boosting_adds_to_the_best_model__split_into_less_noise_and_different_knowledge"
MOTIVATED_BY = """`boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it`: joining boosting lowers the log loss of the best model on all folds by 0.0011. The taught models joined in the same way add nothing, but they are
relatives of its parts and repeat their errors, so they do not show how much any independent model of the same quality would add by averaging out noise. Two models trained on different patients settle this."""
MODE = "FOCUS"
QUESTION = """Boosting is not taught and is used only to understand the best model. In each fold the training patients are split into two halves. Is the best model of one half joined with boosting of the OTHER half
better than both joins of the same kind (best with best, boosting with boosting, one from each half)? Fixed before running: if it is better than both on all 5 folds in log loss, boosting has different knowledge. If it is worse than
best with best on all 5 folds, what boosting adds can be had by steadying the best model with more patients. Otherwise undecided. Whether and when are judged separately by the same rule."""
MEMORY_GB = 8
GPU = True
PARTS = ["naive Bayes with pairs", "networks", "two questions"]


def explore(X, y):
    t = codes(y)
    folds = outer_folds(X, y)
    # One row of scores per half and patient. "best" is the average log odds of the three parts of the best model with equal weights; its learned weights are pulled towards equal ones.
    made = {k: np.zeros((2, len(X), 3)) for k in ("best", "boosting")}
    for a, v in folds:
        for h, rows in enumerate(inner_splits(X.iloc[a], y.iloc[a], 2)[0]):
            A, b = X.iloc[a[rows]], y.iloc[a[rows]]
            tables = []
            for k in PARTS:
                torch.cuda.empty_cache()
                tables.append(train_kind(k, A, b)(X.iloc[v]))
            whether, when = (1 / (1 + np.exp(-np.mean([odds(p, q) for p in tables], axis=0))) for q in ("whether", "when"))
            made["best"][h][v] = np.column_stack([1 - whether, whether * (1 - when), whether * when])
            made["boosting"][h][v] = train_version(A, b, {}, seeds=5)[1](X.iloc[v])

    def scores(sets):
        """Each set of members is joined with weights learned on the 4 other folds; the average over the two ways to use the halves."""
        found = []
        for members in sets:
            found.append([ranking(t[v], join([made[k][h] for k, h in members], t, a, v)[0][v]) for a, v in folds])
        return [{k: float(np.mean([f[i][k] for f in found])) for k in found[0][0]} for i in range(len(folds))]

    r = {"best, one half": scores([[("best", 0)], [("best", 1)]]), "boosting, one half": scores([[("boosting", 0)], [("boosting", 1)]]),
         "best + best, different halves": scores([[("best", 0), ("best", 1)]]), "boosting + boosting, different halves": scores([[("boosting", 0), ("boosting", 1)]]),
         "best + boosting, different halves": scores([[("best", 0), ("boosting", 1)], [("best", 1), ("boosting", 0)]]),
         "best + boosting, same half": scores([[("best", 0), ("boosting", 0)], [("best", 1), ("boosting", 1)]]),
         "both of both halves": scores([[("best", 0), ("best", 1), ("boosting", 0), ("boosting", 1)]])}
    out = {"scores": {k: show(v) for k, v in r.items()}}
    mixed = "best + boosting, different halves"
    out["differences"] = {f"{mixed} minus {k}": show(r[mixed], r[k]) for k in ("best + best, different halves", "boosting + boosting, different halves")}
    out["differences"]["both of both halves minus best + best"] = show(r["both of both halves"], r["best + best, different halves"])
    out["differences"]["best + boosting, same half, minus best, one half"] = show(r["best + boosting, same half"], r["best, one half"])
    # What stays of the disagreement when the noise of the choice of patients is removed (as share of the variance of each 0/1 target).
    T = np.eye(3)[t]
    A, B = made["best"], made["boosting"]
    rows = []
    for _, v in folds:
        gap = ((A[:, v] - B[:, v]) ** 2).mean(axis=(0, 1)) / T[v].var(axis=0)
        lasting = ((A[0][v] - B[0][v]) * (A[1][v] - B[1][v])).mean(axis=0) / T[v].var(axis=0)
        rows.append({**{f"squared disagreement, {c}": gap[i] for i, c in enumerate(CLASSES)}, **{f"share of it that is lasting, {c}": lasting[i] / gap[i] for i, c in enumerate(CLASSES)}})
    out["disagreement between best and boosting trained on the same half"] = show(rows)
    return out
