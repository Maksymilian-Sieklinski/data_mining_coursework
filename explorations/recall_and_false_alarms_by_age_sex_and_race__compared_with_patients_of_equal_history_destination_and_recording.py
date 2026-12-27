"""Do gaps in recall and false alarms between groups of age, sex and race remain against patients with the same history, destination and way of recording, or if <30 were equally common?"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from explorations.errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race import groups_of, interval
from explorations.ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models import cells

NAME = "recall_and_false_alarms_by_age_sex_and_race__compared_with_patients_of_equal_history_destination_and_recording"
MOTIVATED_BY = """errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race: by its rule recall is really higher below 30 years, lower at 50 to 60 and much lower (0.24 against 0.39) when race is missing, and false alarms rise with age.
Chances are right in all groups. Pricing a repair is the main alternative, but what a repair should do depends on whether the gap belongs to the group or to the kind of visit."""
MODE = "FOCUS"
QUESTION = """Three checks for each of the 15 groups, written before the run.
(1) Base rate: if the classes were as common in the group as in everybody (Bayes' rule on the chances, same patients, same cut-offs), would the gap in recall to all others vanish?
(2) Kind of visit: all other patients are weighted so that they have the group's mix of earlier inpatient visits, then also destination, then also empty payer and specialty fields. Does the gap remain?
(3) Does the group say anything about <30 that the chances miss? A level for every group, learned on the other folds, is added to the log-odds of the chances. Log loss on the scored fold must fall on all 5 folds.
Rule: a gap is explained by a check if less than half of it remains and the 95% interval over folds then contains 0. A gap counts as unexplained if it keeps more than half and its interval excludes 0.
Expected: missing race and 50 to 60 years are explained by the base rate or the kind of visit; the high recall below 30 is not explained by the base rate, because those patients are ranked better. Check 3 finds nothing.
Limits known before: the chances of each fold come from models that saw the other folds, so check 3 is slightly generous; visits of one patient stay in one fold, so intervals over folds respect them, but 5 folds give wide intervals."""
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 3


def factors_of(p, predicted):
    """The cut-offs of a fold, recovered from its chances and classes: the box of log factors for >30 and <30 that every row allows. Returns its middle."""
    s, c = np.log(p), np.array([CLASSES.index(v) for v in predicted])
    low, high = np.full(2, -20.0), np.full(2, 20.0)
    for k in (1, 2):    # against NO, whose factor is 1
        gap = s[:, 0] - s[:, k]
        low[k - 1], high[k - 1] = gap[c == k].max(initial=-20), gap[c == 0].min(initial=20)
    return np.exp(np.r_[0, (low + high) / 2]), (high - low).tolist()


def explore(X, y):
    t = load(MODEL).loc[X.index]
    real = np.array([CLASSES.index(v) for v in y])
    early, called, fold = real == 2, (t["predicted"] == "<30").to_numpy(), t["fold"].to_numpy()
    p = np.maximum(t[[f"score {c}" for c in CLASSES]].to_numpy(float), 1e-9)
    folds, out = np.unique(fold), {}
    factors, width, again = np.ones((len(folds), 3)), [], np.zeros(len(y), int)
    for i, f in enumerate(folds):
        r = fold == f
        factors[i], w = factors_of(p[r], t["predicted"].to_numpy()[r])
        width.append(w)
        again[r] = (p[r] * factors[i]).argmax(1)
    row_factor = factors[np.searchsorted(folds, fold)]
    out["cut-offs"] = {"factors": factors.tolist(), "width of the log interval": width, "classes reproduced": float((np.array(CLASSES)[again] == t["predicted"]).mean())}
    mixes, _ = cells(X)
    share = np.bincount(real) / len(real)
    checked = {"recall": early, "false alarm rate": ~early}
    logit = np.log(p[:, 2] / (1 - p[:, 2]))
    for kind, groups in groups_of(X).items():
        known, result = np.any(list(groups.values()), axis=0), {}
        for name, g in groups.items():
            rest = known & ~g
            own = np.array([(real[g] == k).mean() for k in range(3)])
            others = np.array([(real[rest] == k).mean() for k in range(3)])
            moved = (p * row_factor * (others / own)).argmax(1) == 2    # the group's chances if its classes were as common as among the others
            entry = {"class shares": own.tolist()}
            for what, rows in checked.items():
                raw = [called[g & rows & (fold == f)].mean() - called[rest & rows & (fold == f)].mean() for f in folds]
                found = {"as it is": interval(raw), "group with the class shares of the others": interval(
                    [moved[g & rows & (fold == f)].mean() - called[rest & rows & (fold == f)].mean() for f in folds])}
                for mix, cell in mixes.items():
                    n = cell.max() + 1
                    a, b = np.bincount(cell[g & rows], minlength=n).astype(float), np.bincount(cell[rest & rows], minlength=n).astype(float)
                    both = (a > 0) & (b >= 5)
                    w = np.where(both, a / np.maximum(b, 1), 0)[cell]
                    ins = both[cell]
                    found["others with the group's mix of " + mix] = {
                        **interval([called[g & rows & ins & (fold == f)].mean() - np.average(called[rest & rows & (fold == f)], weights=w[rest & rows & (fold == f)]) for f in folds]),
                        "share of the group compared": float(ins[g & rows].mean())}
                entry[what] = found
            result[name] = entry
        # Check 3: a level for every group beside the chances.
        dummies = np.column_stack([g for g in groups.values()]).astype(float)
        gain, levels = [], []
        for f in folds:
            a, b = known & (fold != f), known & (fold == f)
            base = LogisticRegression(C=1e6, max_iter=1000).fit(logit[a, None], early[a])
            more = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit, dummies])[a], early[a])
            q0, q1 = base.predict_proba(logit[b, None])[:, 1], more.predict_proba(np.column_stack([logit, dummies])[b])[:, 1]
            gain.append(float(np.mean(np.log(np.where(early[b], q1, 1 - q1)) - np.log(np.where(early[b], q0, 1 - q0)))))
            levels.append(more.coef_[0][1:])
        # The size a gain can have by luck: the same with shuffled groups.
        random, fake = np.random.default_rng(SEED), []
        for _ in range(20):
            d, total = dummies[random.permutation(len(dummies))], []
            for f in folds:
                a, b = known & (fold != f), known & (fold == f)
                m = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit, d])[a], early[a])
                q = m.predict_proba(np.column_stack([logit, d])[b])[:, 1]
                base = LogisticRegression(C=1e6, max_iter=1000).fit(logit[a, None], early[a]).predict_proba(logit[b, None])[:, 1]
                total.append(np.mean(np.log(np.where(early[b], q, 1 - q)) - np.log(np.where(early[b], base, 1 - base))))
            fake.append(float(np.mean(total)))
        out[kind] = {"groups": result, "level of each group beside the chances": dict(zip(groups, np.mean(levels, 0).tolist())), "log loss gained by levels": interval(gain),
                     "gain with shuffled groups, lowest and highest of 20": [min(fake), max(fake)]}
    return out
