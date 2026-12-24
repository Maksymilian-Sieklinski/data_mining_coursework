"""Two logistic regressions: one for patients without an earlier inpatient visit, one for the others; common class cut-offs."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, make_columns, missed_by_history, new_classifier, pairs)

NAME = "logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of one logistic regression for everybody on every fold.
Why: (1) the columns mean something different for patients without earlier inpatient visits: second weights for this group explain 0.0039 more of the
variation of <30, on top of 0.054, mostly through discharge destination, diagnoses and age. Weights of their own can use this. (2) The group has
two thirds of the rows, so what it gains from its own weights is more than what it loses by not learning from the other patients.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if, inside the group, its own model does not rank <30 better than a model
trained on equally many random patients of both groups. Reason 2 is wrong if, inside the group, its own model does not rank <30 better than
the model trained on everybody."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4
PENALTIES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]    # C, the inverse of the strength
GROUPS = {"none": 0, "some": 1}


def has_visits(X):
    return (X["number_inpatient"] > 0).to_numpy().astype(int)


def fit(X_train, y_train):
    group, held_out = has_visits(X_train), {C: np.zeros((len(X_train), 3)) for C in PENALTIES}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)    # fitted on both groups, so that only the weights differ from the compared model
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        for g in (0, 1):
            classifier, a, b = new_classifier(), group[train] == g, group[held] == g
            for C in PENALTIES:
                classifier.set_params(C=C).fit(Z[a], y_train.iloc[train][a])
                held_out[C][held[b]] = in_order(classifier, H[b])
    tried = {}
    for C0 in PENALTIES:
        for C1 in PENALTIES:
            factors, score = choose_factors(y_train, np.where(group[:, None] == 0, held_out[C0], held_out[C1]))
            tried[C0, C1] = {"factors": factors, "urgency": score}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = make_columns(X_train)
    Z = columns.fit_transform(X_train)
    models = [new_classifier().set_params(C=best[g]).fit(Z[group == g], y_train[group == g]) for g in (0, 1)]
    by_group = {n: {str(C): [roc_auc_score(y_train[group == g] == "<30", held_out[C][group == g, 2]),
                             cross_entropy(y_train[group == g], held_out[C][group == g])] for C in PENALTIES} for n, g in GROUPS.items()}
    return {"columns": columns, "models": models, "chosen": best, "factors": tried[best]["factors"],
            "inner urgency": {str(k): v["urgency"] for k, v in tried.items()}, "inner ROC-AUC <30 and log loss by group": by_group}


def probabilities(model, X):
    Z, group, p = model["columns"].transform(X), has_visits(X), np.zeros((len(X), 3))
    for g in (0, 1):
        if (group == g).any():
            p[group == g] = in_order(model["models"][g], Z[group == g])
    return p


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def ranks(y, p):
    return {"ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]), **pairs(y, p)}


def explain(folds):
    before, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, y, group, there = f.model, f.y_valid.to_numpy(), has_visits(f.X_train), has_visits(f.X_valid)
        p, q = f.class_scores.astype(float), before.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy(float)
        found = {"chosen C without and with earlier visits": m["chosen"], "factors": m["factors"], "inner urgency": m["inner urgency"],
                 "inner ROC-AUC <30 and log loss by group": m["inner ROC-AUC <30 and log loss by group"]}
        found["everybody: own weights, common weights"] = [ranks(y, p), ranks(y, q)]
        found["log loss: own weights, common weights"] = [cross_entropy(y, p), cross_entropy(y, q)]
        for n, g in GROUPS.items():
            found[f"inside {n}: own weights, common weights"] = [ranks(y[there == g], s[there == g]) for s in (p, q)]
        # Reasons 1 and 2: who should a group learn from? All at the same C, so that only the training patients differ.
        Z, V, t = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid), f.y_train.to_numpy()
        random = np.random.default_rng(SEED)
        for n, g in GROUPS.items():
            size, inside = int((group == g).sum()), there == g
            samples = [random.permutation(len(t))[:size] for _ in range(3)]
            trained = {}
            for C in (0.01, 0.03):
                s = lambda rows: ranks(y[inside], in_order(new_classifier().set_params(C=C).fit(Z[rows], t[rows]), V[inside]))
                r = [s(rows) for rows in samples]
                trained[f"C = {C}"] = {"its own patients": s(group == g), "only the other group": s(group != g), "everybody": s(np.arange(len(t))),
                                       "random patients, as many as its own, average of 3": {k: float(np.mean([a[k] for a in r])) for k in r[0]}}
            found[f"ranking inside {n}, by training patients"] = trained
        found["training"] = {**brief(f.y_train, choose(probabilities(m, f.X_train), m["factors"])), **ranks(t, probabilities(m, f.X_train))}
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)
        # Which weights of <30 against the average class change most, for common columns?
        names = m["columns"].get_feature_names_out()
        w = [c.coef_[list(c.classes_).index("<30")] for c in m["models"]]
        common = np.asarray((Z != 0).mean(axis=0)).ravel() > 0.02
        order = [j for j in np.argsort(-np.abs(w[0] - w[1])) if common[j]][:20]
        found["largest differences of the weights of <30: none, some"] = {names[j]: [w[0][j], w[1][j]] for j in order}
        out[f"fold {f.number}"] = found
    return out
