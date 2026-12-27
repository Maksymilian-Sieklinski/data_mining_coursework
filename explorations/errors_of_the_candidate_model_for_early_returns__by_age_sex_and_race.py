"""Are <30 patients of some age, sex or race missed more often by the candidate model, and is each group ranked as well and given the right chances?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.folds import SEED
from common.predictions import load

NAME = "errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race"
MOTIVATED_BY = """early_against_late_return__by_every_kind_of_model_inside_groups_of_history_and_destination: a group of patients can be ranked as well as others and still be missed. Whether this also happens to groups a hospital
would ask about was never measured. Measuring comes before the main alternative, separate cut-offs for each group, because without a real gap there is nothing to repair."""
MODE = "BROAD"
QUESTION = """For groups of age, sex and race: how many real <30 patients does the candidate find, how many false alarms does it raise, how well does it rank them, and are its chances of <30 right?
Groups, fixed after seeing only the number of rows and no outcomes: at least 1,500 rows, otherwise joined with a neighbour. So ages 0 to 30 are one group, and races Asian and Other are one group. '?' in race is its own group (missing).
3 rows of unknown sex are left out of the comparison by sex. Age by sex, in three wide bands, is only described.
Rule written before the run. A gap between a group and all other patients is called real if it has the same sign on all 5 folds and random groups of the same size reach it in fewer than 0.05 / 15 of 2,000 shuffles (15 groups are compared).
Expected: recall rises with age because <30 becomes more common, while ROC-AUC falls with age, as in the paper. Sex and race show no real gap in ROC-AUC. It is wrong if recall is equal across age, or if ROC-AUC is not lower for the old."""
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 3
SHUFFLES = 2000
T = 2.776    # 95% interval from 5 folds: t distribution with 4 degrees of freedom


def groups_of(X):
    """{kind: {group: rows}}. The groups of one kind do not overlap."""
    low = X["age"].str.extract(r"\[(\d+)-")[0].astype(int).to_numpy()
    band = np.where(low < 30, "0-30", np.where(low >= 90, "90-100", [f"{a}-{a + 10}" for a in low]))
    race = X["race"].replace({"Asian": "Asian or Other", "Other": "Asian or Other", "?": "missing"}).to_numpy()
    sex = X["gender"].to_numpy()
    return {"age": {g: band == g for g in sorted(set(band))}, "sex": {g: sex == g for g in ("Female", "Male")},
            "race": {g: race == g for g in sorted(set(race))}}


def measures(early, called, chance):
    """Everything about <30 for one set of rows."""
    hits = (early & called).sum()
    return {"recall": hits / early.sum(), "precision": hits / max(called.sum(), 1), "false alarm rate": (called & ~early).sum() / (~early).sum(), "called": called.mean(),
            "ROC-AUC": roc_auc_score(early, chance), "base rate": early.mean(), "mean chance": chance.mean(), "observed minus mean chance": early.mean() - chance.mean()}


def interval(values):
    v = np.asarray(values, float)
    half = T * v.std(ddof=1) / np.sqrt(len(v))
    return {"average": v.mean(), "low": v.mean() - half, "high": v.mean() + half, "folds": v.tolist()}


def explore(X, y):
    t = load(MODEL).loc[X.index]
    early, called, chance, fold = (y == "<30").to_numpy(), (t["predicted"] == "<30").to_numpy(), t["score <30"].to_numpy(float), t["fold"].to_numpy()
    folds, random, out = np.unique(fold), np.random.default_rng(SEED), {"everybody": measures(early, called, chance)}
    kinds = groups_of(X)
    keys = ("recall", "precision", "false alarm rate", "ROC-AUC", "observed minus mean chance")
    for kind, groups in kinds.items():
        known = np.any(list(groups.values()), axis=0)
        label = np.full(len(y), -1)
        for i, r in enumerate(groups.values()):
            label[r] = i
        found = {}
        for name, r in groups.items():
            rest = known & ~r
            inside = [measures(early[r & (fold == f)], called[r & (fold == f)], chance[r & (fold == f)]) for f in folds]
            outside = [measures(early[rest & (fold == f)], called[rest & (fold == f)], chance[rest & (fold == f)]) for f in folds]
            found[name] = {"rows": int(r.sum()), "real <30": int((r & early).sum()), "found <30": int((r & early & called).sum()), "missed <30": int((r & early & ~called).sum()),
                           "share of all missed <30": (r & early & ~called).sum() / (early & ~called).sum(), "all rows": measures(early[r], called[r], chance[r]),
                           "over folds": {k: interval([m[k] for m in inside]) for k in keys},
                           "minus all others": {k: interval([a[k] - b[k] for a, b in zip(inside, outside)]) for k in keys}}
        # Chance alone: labels of the groups shuffled within each fold and within <30 / not <30, so that every group keeps its size and its base rate.
        cells = [np.flatnonzero(known & (fold == f) & (early == e)) for f in folds for e in (True, False)]
        extreme = {k: np.zeros(len(groups)) for k in ("recall", "false alarm rate", "ROC-AUC")}
        spread = {k: 0 for k in extreme}

        order = np.flatnonzero(known)[np.argsort(chance[known], kind="stable")]

        def gaps(lab):
            result = {k: np.zeros(len(groups)) for k in ("recall", "false alarm rate")}
            for i in range(len(groups)):
                r = lab == i
                rest = known & ~r
                result["recall"][i] = called[r & early].mean() - called[rest & early].mean()
                result["false alarm rate"][i] = called[r & ~early].mean() - called[rest & ~early].mean()
            return result

        def fast_auc(e):
            """ROC-AUC when the rows are already sorted by chance: how many others stand below each <30 patient."""
            return np.cumsum(~e)[e].sum() / (e.sum() * (~e).sum())

        def auc_gaps(lab):
            l, e = lab[order], early[order]
            return np.array([fast_auc(e[l == i]) - fast_auc(e[(l != i)]) for i in range(len(groups))])

        real = gaps(label)
        real["ROC-AUC"] = auc_gaps(label)
        lab = label.copy()
        for s in range(SHUFFLES):
            for c in cells:
                lab[c] = random.permutation(label[c])
            fake = gaps(lab)
            fake["ROC-AUC"] = auc_gaps(lab)
            for k in extreme:
                extreme[k] += np.abs(fake[k]) >= np.abs(real[k])
                spread[k] += np.ptp(fake[k]) >= np.ptp(real[k])
        for i, name in enumerate(groups):
            found[name]["pooled gap to all others"] = {k: real[k][i] for k in extreme}
            found[name]["shuffles with a gap as large"] = {k: extreme[k][i] / SHUFFLES for k in extreme}
            found[name]["real gap by the rule"] = {k: bool(extreme[k][i] / SHUFFLES < 0.05 / 15 and abs(np.sign(found[name]["minus all others"][k]["folds"]).sum()) == 5) for k in extreme}
        out[kind] = {"groups": found, "shuffles with a range as large": {k: spread[k] / SHUFFLES for k in extreme}}
    # Described only: age by sex.
    low = X["age"].str.extract(r"\[(\d+)-")[0].astype(int).to_numpy()
    out["age by sex"] = {f"{s} {name}": {"rows": int(r.sum()), "real <30": int((r & early).sum()), **measures(early[r], called[r], chance[r]),
                                        "recall by fold": [called[r & early & (fold == f)].mean() for f in folds]}
                         for s in ("Female", "Male") for name, b in {"0-50": low < 50, "50-70": (low >= 50) & (low < 70), "70-100": low >= 70}.items()
                         for r in [b & (X["gender"] == s).to_numpy()]}
    return out
