"""The tuned logistic regression with its own class cut-offs for patients with and without an earlier inpatient visit."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, choose, choose_factors, cross_entropy, in_order, inner_probabilities, make_columns, new_classifier)

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__cutoffs_chosen_separately_for_patients_with_and_without_earlier_inpatient_visits"
HYPOTHESIS = """Prediction: the urgency score differs by less than 0.004 from that of the same model with common cut-offs on every fold.
Why: (1) the score counts a found patient or a false alarm the same whoever it is, so one loss matrix is best for everybody as
long as the probabilities are right in both groups. The low recall without earlier visits is then the correct answer to a low
probability, not a badly placed cut-off. (2) So a higher recall in this group must be paid for: patients who would be added by a lower
cut-off are less often <30 than those the common cut-off already calls <30.
Wrong if: any fold differs by 0.004 or more. Reason 1 is wrong if the mean probability of <30 differs from the observed share by more than
0.01 in either group, or if separate cut-offs that are best on the validation fold itself beat the best common ones by more than 0.004 on
average. Reason 2 is wrong if calling enough patients of the group <30 to reach the recall of the other group costs less than 0.01 urgency."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4
NAMES = np.array(CLASSES)


def has_visits(X):
    return (X["number_inpatient"] > 0).to_numpy().astype(int)


def numbers_of(y):
    return np.array([CLASSES.index(v) for v in y])


def urgency_of(counts):
    """Urgency score of many confusion matrices at once: (..., real class, called class)."""
    hits = np.diagonal(counts, axis1=-2, axis2=-1)
    are, said = counts.sum(axis=-1), counts.sum(axis=-2)
    f1 = 2 * hits / np.maximum(are + said, 1)
    return (f1[..., 0] + f1[..., 1] + 5 * hits[..., 2] / np.maximum(4 * are[..., 2] + said[..., 2], 1)) / 3


def count_all(real, p, logs):
    """One confusion matrix for every pair of factors in `logs`."""
    out = np.empty((len(logs), 3, 3))
    for i, l in enumerate(logs):
        out[i] = np.bincount(real * 3 + (p * np.r_[1, np.exp(l)]).argmax(axis=1), minlength=9).reshape(3, 3)
    return out


def choose_two(y, p, group):
    """Factors of >30 and <30 for each group that together give the best urgency score of all patients. Every combination of the two
    grids is tried. Grids and refinement are those of the common cut-offs."""
    real, centre, width = numbers_of(y), np.array([[0.5, 1.5]] * 2), 1.5
    for points, shrink in ((21, 0.15), (13, 0.0)):
        logs = [np.array([(a, b) for a in np.linspace(c[0] - width, c[0] + width, points)
                          for b in np.linspace(c[1] - width, c[1] + width, points)]) for c in centre]
        counts = [count_all(real[group == g], p[group == g], logs[g]) for g in (0, 1)]
        best, where = -1, None
        for i in range(len(logs[0])):
            s = urgency_of(counts[0][i] + counts[1])
            if s.max() > best:
                best, where = s.max(), (i, s.argmax())
        centre, width = np.array([logs[g][where[g]] for g in (0, 1)]), shrink
    return np.column_stack([np.ones(2), np.exp(centre)]), float(best)


def fit(X_train, y_train):
    # The penalty is chosen exactly as in the compared experiment, with common cut-offs.
    held_out = inner_probabilities(X_train, y_train, make_columns, new_classifier, PENALTIES)
    tried = {C: choose_factors(y_train, p) for C, p in held_out.items()}
    C = max(tried, key=lambda c: tried[c][1])
    factors, score = choose_two(y_train, held_out[C], has_visits(X_train))
    columns = make_columns(X_train)
    classifier = new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), y_train)
    return {"columns": columns, "classifier": classifier, "factors": factors, "common": tried[C][0], "C": C,
            "inner urgency": {"common": tried[C][1], "separate": score}}


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"][has_visits(X)]), p


def report(y, said, group):
    s = all_scores(y, said)
    out = {k: s[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30")}
    for g, name in ((0, "none"), (1, "some")):
        r = group == g
        alarms, is_ = said[r] == "<30", y[r] == "<30"
        out[f"{name}: recall, precision, called <30"] = [alarms[is_].mean(), is_[alarms].mean() if alarms.any() else 0.0, alarms.mean()]
    return out


def explain(folds):
    out = {}
    for f in folds:
        m, p, y, group = f.model, f.class_scores.astype(float), f.y_valid.to_numpy(), has_visits(f.X_valid)
        common = choose(p, m["common"])
        found = {"chosen C": m["C"], "factors without and with earlier visits": m["factors"], "common factors": m["common"],
                 "inner urgency": m["inner urgency"], "separate": report(y, f.predicted, group), "common": report(y, common, group)}
        # Reason 1: are the probabilities right in both groups, and is there anything to gain at all?
        found["predicted and observed share of <30"] = {n: [p[group == g, 2].mean(), (y[group == g] == "<30").mean()] for g, n in ((0, "none"), (1, "some"))}
        found["predicted and observed share of >30"] = {n: [p[group == g, 1].mean(), (y[group == g] == ">30").mean()] for g, n in ((0, "none"), (1, "some"))}
        found["log loss"] = cross_entropy(y, p)
        found["best on this fold itself: common, separate"] = [choose_factors(y, p)[1], choose_two(y, p, group)[1]]
        # The same search with groups shuffled between patients shows how much two more factors gain by fitting noise.
        random = np.random.default_rng(0)
        found["best on this fold itself: separate for shuffled groups"] = [choose_two(y, p, random.permutation(group))[1] for _ in range(3)]
        # Reason 2: the price of a higher recall in the group without earlier visits; the others keep the common cut-offs.
        none, early = group == 0, y == "<30"
        strength = np.log(p[:, 2] / np.maximum(p[:, 0], p[:, 1] * m["common"][1]))    # called <30 above a limit on this
        order = np.flatnonzero(none)[np.argsort(-strength[none])]
        other = NAMES[(p[:, :2] * m["common"][:2]).argmax(axis=1)]
        price, reached = {}, early[order].cumsum() / early[none].sum()
        for target in (0.1, 0.2, 0.3, 0.4, 0.5, float((common[~none & early] == "<30").mean()), 0.7):
            n = int(np.searchsorted(reached, target)) + 1
            said = np.where(none, other, common)
            said[order[:n]] = "<30"
            price[f"recall {target:.2f}"] = report(y, said, group)
        found["price of recall without earlier visits (the sixth is the recall of the others)"] = price
        # Who stands at the cut-off? The 500 patients just above and just below it in each group.
        line = np.log(1 / m["common"][2])
        near = {}
        for g, name in ((0, "none"), (1, "some")):
            r = np.flatnonzero(group == g)
            d = strength[r] - line
            above, below = r[d > 0][np.argsort(d[d > 0])[:500]], r[d <= 0][np.argsort(-d[d <= 0])[:500]]
            near[name] = [early[above].mean(), early[below].mean()]
        found["share of <30 just above and just below the common cut-off"] = near
        found["ROC-AUC <30 within none, some"] = [roc_auc_score(early[group == g], p[group == g, 2]) for g in (0, 1)]
        out[f"fold {f.number}"] = found
    return out
