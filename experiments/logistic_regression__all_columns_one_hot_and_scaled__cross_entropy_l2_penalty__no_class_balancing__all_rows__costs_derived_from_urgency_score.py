"""Which loss matrix does the urgency score itself imply? Derived with calculus instead of searched on a grid."""
import numpy as np

from common.data import CLASSES
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, fast_urgency, in_order, inner_probabilities, make_columns, new_classifier)

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__costs_derived_from_urgency_score"
HYPOTHESIS = """Prediction: the urgency score is within 0.003 of the searched factors on every fold, without a search.
Why: each part of the score is F = (1+b) hits / (b real + predicted), with b = 1 or 4. Predicting a class for one more patient with
probability p changes its F by about ((1+b) p - F) / (b real + predicted). The best rule is therefore a loss matrix: gain = a p - c
for each class, with a = (1+b) / (b real + predicted) and c = F a / (1+b). The searched factors leave out c, but c is similar
for the three classes, so leaving it out costs almost nothing.
Wrong if: any fold differs by 0.003 or more. The reason is wrong if, on the inner predictions, the derived rule scores more than 0.001
below the searched factors (then the derivation misses something), or if the largest c is over twice the smallest."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [3, 5]
MEMORY_GB = 4
WEIGHT = np.array([1, 1, 4])    # how many false alarms one missed patient of each class counts for
NAMES = np.array(CLASSES)


def derived_rule(real_counts, hits_and_said, start, rounds=100):
    """Repeats: predict with the current gains, recompute the gains from the resulting counts. Keeps the best round."""
    rule, best, history = start, None, []
    for _ in range(rounds):
        score, hits, said = hits_and_said(rule)
        history.append(score)
        if best is None or score > best[0]:
            best = (score, rule)
        size = WEIGHT * real_counts + said
        a = (1 + WEIGHT) / size
        c = a * hits / size
        fresh = (a / a[0], (c - c[0]) / a[0])
        rule = (0.5 * rule[0] + 0.5 * fresh[0], 0.5 * rule[1] + 0.5 * fresh[1])    # half steps, so that it settles
    return best[1], best[0], history


def guess(p, rule):
    return (p * rule[0] - rule[1]).argmax(axis=1)


def from_labels(y, p):
    real = np.array([CLASSES.index(v) for v in y])
    are = np.bincount(real, minlength=3)

    def count(rule):
        g = guess(p, rule)
        hits, said = np.bincount(real[g == real], minlength=3), np.bincount(g, minlength=3)
        return ((1 + WEIGHT) * hits / (WEIGHT * are + said)).mean(), hits, said
    return derived_rule(are, count, (np.ones(3), np.zeros(3)))


def from_probabilities(p):
    """The same without any labels: hits are expected from the probabilities."""
    are = p.sum(axis=0)

    def count(rule):
        g = guess(p, rule)
        hits, said = np.array([p[g == k, k].sum() for k in range(3)]), np.bincount(g, minlength=3)
        return ((1 + WEIGHT) * hits / (WEIGHT * are + said)).mean(), hits, said
    return derived_rule(are, count, (np.ones(3), np.zeros(3)))


def fit(X_train, y_train):
    out = inner_probabilities(X_train, y_train, make_columns, new_classifier, PENALTIES)
    searched = {C: choose_factors(y_train, p) for C, p in out.items()}
    C = max(searched, key=lambda c: searched[c][1])    # the same choice as in the compared experiment
    rule, score, history = from_labels(y_train, out[C])
    columns = make_columns(X_train)
    return {"columns": columns, "classifier": new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), y_train), "C": C,
            "rule": rule, "inner": score, "history": history, "factors": searched[C][0], "inner searched": searched[C][1],
            "label-free rule": from_probabilities(out[C])[0]}


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return NAMES[guess(p, model["rule"])], p


def explain(folds):
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"chosen C": m["C"], "derived factors a (NO = 1)": m["rule"][0], "derived constants c minus that of NO": m["rule"][1],
                 "searched factors": m["factors"], "inner urgency, derived": m["inner"], "inner urgency, searched": m["inner searched"],
                 "inner urgency by round": m["history"][:5] + m["history"][-3:]}
        s = f.scores
        real = np.array([(y == c).sum() for c in CLASSES])
        said = np.array([(f.predicted == c).sum() for c in CLASSES])
        a = (1 + WEIGHT) / (WEIGHT * real + said) * len(y)
        F = np.array([s["F1 NO"], s["F1 >30"], s["F2 <30"]])
        c = F * a / (1 + WEIGHT)
        found["gain a per correct patient (times rows)"], found["cost c per prediction (times rows)"] = a, c
        found["largest c over smallest c"] = c.max() / c.min()
        found["loss matrix, rows real, columns predicted"] = (a[:, None] * (1 - np.eye(3)) + c).round(3)
        found["searched factors on this fold"] = brief(y, choose(p, m["factors"]))
        found["derived rule on this fold"] = brief(y, f.predicted)
        found["derived factors without c"] = brief(y, choose(p, m["rule"][0]))
        found["rule derived without labels, inner predictions"] = brief(y, NAMES[guess(p, m["label-free rule"])])
        found["same class as with searched factors"] = (f.predicted == choose(p, m["factors"])).mean()
        # The usual reading: one miss costs 4 false alarms, so only <30 gets a factor of 4.
        found["factors 1, 1, 4"] = brief(y, choose(p, np.array([1, 1, 4.0])))
        out[f"fold {f.number}"] = found
    return out
