"""Which young <30 patients are missed, do young women and men differ, and does the better ranking of the young rest on a few very frequent visitors?"""
import numpy as np

from common.predictions import load
from explorations.errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race import interval
from explorations.ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models import ages, cells, slope, weighted_auc

NAME = "early_returns_of_patients_below_50_years__by_sex_and_earlier_visits_and_with_frequent_visitors_left_out"
MOTIVATED_BY = """ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models: the young are ranked better because earlier inpatient visits separate their <30 patients far better. A young person with many visits
fills many rows, so a few patients could make this. The first exploration also showed recall 0.47 for women below 50 and 0.38 for men, seen by chance and not tested. Both must be checked before saying that young patients are served well.
The main alternative, pricing further repairs, was dropped because equal recall already turned out to cost no more than random groups do."""
MODE = "FOCUS"
QUESTION = """Patient numbers must not be used, so frequent visitors are recognised by their own row: rows with 4 or more earlier inpatient visits.
(1) Does ROC-AUC of <30 still fall with age when these rows are left out, or when only patients without any earlier inpatient visit are kept? The better ranking of the young rests on frequent visitors if less than half of the slope remains without them.
(2) Is the gap in recall between women and men below 50 real (same sign on all 5 folds, 95% interval over folds without 0), and does half of it remain when men are given the women's mix of earlier visits and destination?
(3) Where are the missed <30 patients below 50 and below 30: with or without earlier inpatient visits, at home or elsewhere?
Expected: (1) more than half of the slope remains among all rows with fewer than 4 visits, less among those with none; (2) the gap comes from the mix; (3) most missed young patients had no earlier inpatient visit and were sent home."""
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 3


def explore(X, y):
    t = load(MODEL).loc[X.index]
    early, called, chance, fold = (y == "<30").to_numpy(), (t["predicted"] == "<30").to_numpy(), t["score <30"].to_numpy(float), t["fold"].to_numpy()
    low, folds, visits = ages(X), np.unique(fold), X["number_inpatient"].astype(int).to_numpy()
    band, (mixes, place) = np.digitize(low, [30, 40, 50, 60, 70, 80, 90]), cells(X)
    out = {}
    for name, keep in {"all rows": visits >= 0, "fewer than 4 earlier inpatient visits": visits < 4, "fewer than 2": visits < 2, "none": visits == 0}.items():
        by = np.array([[weighted_auc(chance[r], early[r] * 1.0, ~early[r] * 1.0) for b in range(8) for r in [keep & (fold == f) & (band == b)]] for f in folds])
        out["ROC-AUC by age, " + name] = {"by age": by.mean(0).tolist(), "slope per ten years": interval([slope(v) for v in by]), "real <30 by age": [int((keep & early & (band == b)).sum()) for b in range(8)]}

    young, sex = low < 50, X["gender"].to_numpy()
    women, men = young & (sex == "Female"), young & (sex == "Male")
    gaps = {"as it is": interval([called[women & early & (fold == f)].mean() - called[men & early & (fold == f)].mean() for f in folds]),
            "ROC-AUC": interval([weighted_auc(chance[a], early[a] * 1.0, ~early[a] * 1.0) - weighted_auc(chance[b], early[b] * 1.0, ~early[b] * 1.0) for f in folds for a, b in [(women & (fold == f), men & (fold == f))]]),
            "fewer than 4 earlier inpatient visits": interval([called[women & early & (visits < 4) & (fold == f)].mean() - called[men & early & (visits < 4) & (fold == f)].mean() for f in folds])}
    for mix, cell in mixes.items():
        n = cell.max() + 1
        a, b = np.bincount(cell[women & early], minlength=n).astype(float), np.bincount(cell[men & early], minlength=n).astype(float)
        both = (a > 0) & (b >= min(5, b.max()))    # the second number only matters in quick checks
        w, inside = np.where(both, a / np.maximum(b, 1), 0)[cell], both[cell]
        gaps["men with the women's mix of " + mix] = {**interval([called[women & early & inside & (fold == f)].mean() - np.average(called[men & early & (fold == f)], weights=w[men & early & (fold == f)] + 1e-12) for f in folds]),
                                                      "share of women compared": float(inside[women & early].mean())}
    out["recall of women minus men below 50"] = gaps
    home = place == 0
    divisions = {"none, sent home": (visits == 0) & home, "none, elsewhere": (visits == 0) & ~home, "1 to 3, sent home": (visits > 0) & (visits < 4) & home, "1 to 3, elsewhere": (visits > 0) & (visits < 4) & ~home, "4 or more": visits >= 4}
    out["where the <30 patients are"] = {
        n: {d: {"rows": int((g & r).sum()), "share <30": float(early[g & r].mean()), "real <30": int((g & r & early).sum()), "missed": int((g & r & early & ~called).sum()),
                "recall": float(called[g & r & early].mean()), "part of the missed": float((g & r & early & ~called).sum() / (g & early & ~called).sum())} for d, r in divisions.items()}
        for n, g in {"below 30": low < 30, "women below 50": women, "men below 50": men, "below 50": young, "50 and older": ~young}.items()}
    return out
