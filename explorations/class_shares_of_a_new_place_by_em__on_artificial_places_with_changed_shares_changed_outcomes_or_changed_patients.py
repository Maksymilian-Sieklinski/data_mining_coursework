"""Can EM read the shares of the three classes from patients without outcomes at all? Artificial places whose truth we know."""
import numpy as np

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    choose, choose_factors, in_order, make_columns, new_classifier)
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import best, losses, returning, timing
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients"
MOTIVATED_BY = """`three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`: two numbers per way learned from outcomes win back half of the loss
on a new way. EM could estimate them from the patients alone, but the classes overlap strongly (ROC-AUC about 0.70), so the shares may be too weakly determined. If EM fails on artificial
places that fulfil its assumption, its result on real ways means nothing. Trying it on real ways first would therefore not have been readable."""
MODE = "BROAD"
QUESTION = """Does EM with fixed class descriptions recover the shares of a place, how many patients does it need, and what does it do when its assumption is false? Four kinds of place are drawn from
known patients: (1) changed shares, same patients inside each class (the assumption holds); (2) the same patients, but part of the >30 labels turned into NO; (3) other patients (more with earlier
inpatient visits) with the usual outcome for each patient; (4) real ways of recording that the model knows. Expected: (1) with 3,000 patients EM closes at least 80% of the gap between the old and the
real shares and the plain average less than 25%, but with 300 patients EM is too noisy to lower the log loss; (2) EM closes less than 10%; (3) and (4) the model is already right, EM reads the different
patients as different shares, overshoots and raises the log loss."""
MEMORY_GB = 4
C = 0.03
SIZES = (300, 1000, 3000)
REPEATS = 10
SCORED = 3000
SHARES = {"late returns halved": (0.715, 0.175, 0.11), "late returns 1.4 times": (0.40, 0.49, 0.11), "early returns halved": (0.575, 0.37, 0.055), "early returns doubled": (0.47, 0.31, 0.22)}


def em(p, old, steps=5000):
    """Shares of the classes in a place, from the model's probabilities p there. Class descriptions stay fixed, so only the M-step for the mixing proportions is needed.
    The likelihood is concave in the shares, so the start does not matter."""
    ratio, new = p / old, np.asarray(old, float)
    for _ in range(steps):
        r = ratio * new
        after = (r / r.sum(axis=1, keepdims=True)).mean(axis=0)
        if np.abs(after - new).max() < 1e-8:
            return after
        new = after
    return new


def rescale(p, factors):
    q = p * factors
    return q / q.sum(axis=1, keepdims=True)


def repairs(p, t, old):
    """For the patients p of a place (classes t, hidden from the first two): a function for each way to adapt, and the shares it believes in."""
    real, step, final = np.bincount(t, minlength=3) / len(t), p.mean(axis=0), em(p, old)
    back = best(returning, p, t)
    early = best(timing, returning(p, back), t)
    return {"plain average": (lambda q: rescale(q, step / old), step), "EM": (lambda q: rescale(q, final / old), final), "real shares put into the formula of EM": (lambda q: rescale(q, real / old), real),
            "two numbers learned from outcomes": (lambda q: timing(returning(q, back), early), real)}


def place(kind, t, sick, n, rng):
    """Rows of an artificial place, and their classes."""
    if kind in SHARES:
        count = np.round(np.array(SHARES[kind]) * n).astype(int)
        rows = np.concatenate([rng.choice(np.flatnonzero(t == c), k, replace=False) for c, k in enumerate(count)])
        return rows, t[rows]
    if kind == "more patients with earlier inpatient visits":
        w = np.where(sick, 4.0, 1.0)
        rows = rng.choice(len(t), n, replace=False, p=w / w.sum())
        return rows, t[rows]
    rows = rng.choice(len(t), n, replace=False)
    u = t[rows].copy()
    if kind == "half of the late returns recorded as NO":
        u[(u == 1) & (rng.random(n) < 0.5)] = 0
    return rows, u


def tenths(p, t):
    """Calibration: observed and expected share in ten groups of patients ordered by the probability of the class."""
    out = {}
    for c, name in enumerate(CLASSES):
        parts = np.array_split(np.argsort(p[:, c], kind="stable"), 10)
        out[name] = [[float(p[r, c].mean()), float((t[r] == c).mean())] for r in parts]
    return out


def explore(X, y):
    t, G = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(), group_of(X)
    kinds = ["unchanged", *SHARES, "half of the late returns recorded as NO", "more patients with earlier inpatient visits"]
    out, ways, calibration = {}, {}, []
    for number, (train, _) in enumerate(outer_folds(X, y)):    # validation patients are never touched
        rng = np.random.default_rng(SEED + number)
        a, b = inner_splits(X.iloc[train], y.iloc[train], 3)[0]
        a, b = train[a], train[b]
        columns = make_columns(X)
        model = new_classifier().set_params(C=C).fit(columns.fit_transform(X.iloc[a]), y.iloc[a])
        one, two = inner_splits(X.iloc[b], y.iloc[b], 2)[0]    # patients to estimate from, and other patients to score
        one, two = b[one], b[two]
        P, Q = (in_order(model, columns.transform(X.iloc[r])) for r in (one, two))
        old, factors = np.bincount(t[a], minlength=3) / len(a), choose_factors(y.iloc[one], P)[0]
        calibration.append(tenths(np.vstack([P, Q]), t[np.concatenate([one, two])]))
        sick = X["number_inpatient"].to_numpy() > 0

        def judge(p, label, q, truth):
            """Estimate from p, score on q."""
            names, real, none = np.array(CLASSES), np.bincount(truth, minlength=3) / len(truth), losses(q, truth).mean()
            before = all_scores(names[truth], choose(q, factors), q)["urgency"]
            found = {"nothing": {"believed shares": q.mean(axis=0).tolist(), "real shares": real.tolist(), "log loss": float(none), "urgency": before}}
            for k, (f, shares) in repairs(p, label, old).items():
                r = f(q)
                gap = np.bincount(label, minlength=3) / len(label) - old
                found[k] = {"believed shares": shares.tolist(), "gap closed": float((shares - old) @ gap / (gap @ gap)), "largest error of a share": float(np.abs(shares - old - gap).max()),
                            "gain in log loss, times 1000": float(1000 * (none - losses(r, truth).mean())), "gain in urgency": all_scores(names[truth], choose(r, factors), r)["urgency"] - before}
            return found

        for kind in kinds:
            for n in SIZES:
                runs = []
                for _ in range(REPEATS):
                    n1, n2 = min(n, len(one) // 5), min(SCORED, len(two) // 5)
                    (r, label), (s, truth) = place(kind, t[one], sick[one], n1, rng), place(kind, t[two], sick[two], n2, rng)
                    runs.append(judge(P[r], label, Q[s], truth))
                store = out.setdefault(kind, {}).setdefault(f"{n} patients", {})
                for k in runs[0]:
                    for s in runs[0][k]:
                        values = np.array([v[k][s] for v in runs])
                        store.setdefault(k, {}).setdefault(s, []).append(values.mean(axis=0).tolist())
                        if s == "believed shares":
                            store[k].setdefault("spread of believed shares between draws", []).append(values.std(axis=0).tolist())
        for g in np.unique(G):    # the model has seen this way, so its level is right without any adaptation
            r, s = G[one] == g, G[two] == g
            if g != "other" and min(r.sum(), s.sum()) >= 100:
                for k, v in judge(P[r], t[one][r], Q[s], t[two][s]).items():
                    for name, value in v.items():
                        ways.setdefault(g, {}).setdefault(k, {}).setdefault(name, []).append(value)

    def average(d):
        return {k: average(v) if isinstance(v, dict) else {"average": np.mean(v, axis=0).tolist(), "folds": v} for k, v in d.items()}

    return {"artificial places": average(out), "real ways that the model knows": average(ways),
            "calibration on patients the model did not see: ten groups, [expected, observed], average of 5 folds": {c: np.mean([f[c] for f in calibration], axis=0).tolist() for c in CLASSES}}
