"""What does it cost to find the same share of <30 patients in every group of age, sex or race, with a cut-off for each group?"""
import numpy as np

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from common.scores import all_scores
from explorations.errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race import groups_of, interval
from explorations.recall_and_false_alarms_by_age_sex_and_race__compared_with_patients_of_equal_history_destination_and_recording import factors_of

NAME = "equal_recall_for_groups_of_age_sex_and_race__by_what_cutoffs_for_each_group_cost"
MOTIVATED_BY = """recall_and_false_alarms_by_age_sex_and_race__compared_with_patients_of_equal_history_destination_and_recording: the gaps at 50 to 60 years and with missing race shrink by more than half when the classes are made as common as in the
others, and levels for the groups add nothing to the chances. So the chances need no repair, and only the cut-offs can make recall equal. The alternative, models for each age, was ruled out: a model trained on the old alone ranks them worse."""
MODE = "FOCUS"
QUESTION = """Each rule learns one factor for <30 per group on four folds and is scored on the fifth. The factor for >30 stays that of the candidate, so only the choice of <30 changes.
Rules: (a) equal recall in all groups, as many patients called <30 as now; (b) only groups below the overall recall are raised to it; (c) equal false alarm rate, as many called as now; (d) the factors with the best urgency score.
Beside them: (e) one factor for everybody that calls as many as (b), to compare what the same alarms buy; and rule (a) with 20 random groupings of the same sizes, to see what the freedom alone costs.
Rule written before the run: a repair works if the range of recall between groups, pooled over the scored folds, falls by more than half. It has a clear price if the urgency score falls on all 5 folds.
Expected: (a) works for age and race and costs less than 0.003 urgency, because the gaps are small or in small groups; (b) buys fewer found patients than (e) with the same alarms, because the chances are right in every group; (d) gains nothing clear.
Reason to doubt: the smallest group has 169 <30 patients, so its factor may not carry over to the next fold."""
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 3
GRID = np.arange(-1.0, 1.01, 0.05)    # tried around the common log factor in rule (d)


def level(needed, share):
    """The log factor at which this share of the rows is called <30. `needed` is the log factor each row needs."""
    return float(np.quantile(needed, np.clip(share, 0, 1)))


def explore(X, y):
    t = load(MODEL).loc[X.index]
    real, fold = np.array([CLASSES.index(v) for v in y]), t["fold"].to_numpy()
    early, folds = real == 2, np.unique(fold)
    logs = np.log(np.maximum(t[[f"score {c}" for c in CLASSES]].to_numpy(float), 1e-9))
    second, needed, common = np.zeros(len(y), int), np.zeros(len(y)), {}
    for f in folds:
        r = fold == f
        factor, _ = factors_of(np.exp(logs[r]), t["predicted"].to_numpy()[r])
        late = logs[r, 1] + np.log(factor[1])
        second[r] = late > logs[r, 0]    # the class if it is not <30
        needed[r] = np.maximum(late, logs[r, 0]) - logs[r, 2]
        common[f] = float(np.log(factor[2]))
    now = needed <= np.array([common[f] for f in fold])

    def urgency(called, rows):
        guess = np.where(called, 2, second)
        n = np.bincount(real[rows] * 3 + guess[rows], minlength=9).reshape(3, 3)
        hits, are, said = np.diag(n), n.sum(1), n.sum(0)
        f1 = 2 * hits / (are + said)
        return (f1[0] + f1[1] + 5 * hits[2] / (4 * are[2] + said[2])) / 3

    def equal(label, k, a, rows):
        """Log factors that give every group the same share of `rows` called, with as many called in total as now."""
        by = [np.sort(needed[a & rows & (label == i)]) for i in range(k)]
        everyone, wanted = [np.sort(needed[a & (label == i)]) for i in range(k)], (now & a & (label >= 0)).sum()
        low, high = 0.0, 1.0
        for _ in range(40):
            q = (low + high) / 2
            found = [level(b, q) for b in by]
            if sum(np.searchsorted(e, v, "right") for e, v in zip(everyone, found)) > wanted:
                high = q
            else:
                low = q
        return found

    def raised(label, k, a, f):
        target, out = now[a & early].mean(), []
        for i in range(k):
            g = a & early & (label == i)
            out.append(max(level(needed[g], target), common[f]) if now[g].mean() < target else common[f])
        return out

    def best(label, k, a, f):
        levels = [common[f]] * k
        called = needed <= np.where(label >= 0, np.array([*levels, common[f]])[label], common[f])
        for _ in range(3):
            for i in range(k):
                g, scores = a & (label == i), []
                for step in GRID:
                    trial = np.where(g, needed <= common[f] + step, called)
                    scores.append(urgency(trial, a))
                levels[i] = common[f] + GRID[int(np.argmax(scores))]
                called = np.where(g, needed <= levels[i], called)
        return levels

    def apply(rule, label, k):
        called, chosen = np.zeros(len(y), bool), []
        for f in folds:
            a, b = fold != f, fold == f
            levels = rule(label, k, a, f)
            chosen.append((np.array(levels) - common[f]).tolist())
            called[b] = needed[b] <= np.array([*levels, common[f]])[label[b]]    # label -1 (unknown sex) keeps the common factor
        return called, chosen

    def described(called):
        gain = [urgency(called, fold == f) - urgency(now, fold == f) for f in folds]
        extra, alarms = int((called & early).sum() - (now & early).sum()), int((called & ~early).sum() - (now & ~early).sum())
        return {"urgency minus now": interval(gain), "folds lower": int(np.sum(np.array(gain) < 0)), "found <30 minus now": extra, "false alarms minus now": alarms,
                "recall": called[early].mean(), "precision": early[called].mean(), "called": called.mean()}

    def by_group(called, groups):
        return {n: {"recall": called[g & early].mean(), "false alarm rate": called[g & ~early].mean(), "precision": early[g & called].mean(),
                    "found minus now": int((called & g & early).sum() - (now & g & early).sum()), "false alarms minus now": int((called & g & ~early).sum() - (now & g & ~early).sum())}
                for n, g in groups.items()}

    out = {"now": {"urgency by fold": [urgency(now, fold == f) for f in folds], "same by the shared code": [all_scores(y[fold == f], t["predicted"][fold == f])["urgency"] for f in folds],
                   "recall": now[early].mean(), "found": int(now[early].sum()), "false alarms": int(now[~early].sum())}}
    random = np.random.default_rng(SEED)
    for kind, groups in groups_of(X).items():
        k, label = len(groups), np.full(len(y), -1)
        for i, g in enumerate(groups.values()):
            label[g] = i
        rules = {"a: equal recall, as many called": lambda l, k, a, f: equal(l, k, a, early), "b: low groups raised to the overall recall": raised,
                 "c: equal false alarm rate, as many called": lambda l, k, a, f: equal(l, k, a, ~early), "d: best urgency": best}
        results, calls = {"now": {"groups": by_group(now, groups)}}, {}
        for n, rule in rules.items():
            calls[n], chosen = apply(rule, label, k)
            results[n] = {**described(calls[n]), "groups": by_group(calls[n], groups), "log factor minus common, by fold": dict(zip(groups, np.array(chosen).T.tolist()))}
        # (e) one factor for everybody with as many calls as (b), set on the scored folds' own number of calls: it needs no outcomes.
        wide = np.zeros(len(y), bool)
        for f in folds:
            r = np.flatnonzero(fold == f)
            size = calls["b: low groups raised to the overall recall"][r].sum()
            wide[r[np.argsort(needed[r] , kind="stable")[:size]]] = True
        results["e: one factor, as many called as b"] = {**described(wide), "groups": by_group(wide, groups)}
        for n, v in results.items():
            shares = [g["recall"] for g in v["groups"].values()]
            v["range of recall"] = max(shares) - min(shares)
        chance = []
        for _ in range(20):
            shuffled = random.permutation(label)
            called, _ = apply(rules["a: equal recall, as many called"], shuffled, k)
            s = described(called)
            chance.append([s["urgency minus now"]["average"], s["found <30 minus now"], np.ptp([called[early & (shuffled == i)].mean() for i in range(k)])])
        results["a with 20 random groupings: urgency, found, range of recall (average, lowest, highest)"] = [np.mean(chance, 0).tolist(), np.min(chance, 0).tolist(), np.max(chance, 0).tolist()]
        out[kind] = results
    return out
