"""Asks two questions one after the other: does the patient return, and if so, within 30 days?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, cross_entropy, make_columns, pairs)

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: <30 against >30 is ranked better than by the single softmax model on every fold (pair ROC-AUC), and the
urgency score is not lower on any fold by more than 0.002.
Why: whether a patient returns is easy to see (0.73) and when is hard (0.62). The single model must use one penalty strength for both,
which suits the easy question. A model trained only on returning patients can be penalised more strongly, so it fits less noise.
Wrong if: the pair ROC-AUC is not higher on any one fold, or the urgency score falls by more than 0.002 on a fold. The reason is wrong if the
second question does not choose a stronger penalty (smaller C) than the first, or if using the first question's C
for the second one ranks <30 against >30 equally well."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4


def new_classifier():
    return LogisticRegression(C=1.0, max_iter=3000, warm_start=True)


def chance(classifier, Z):
    return classifier.predict_proba(Z)[:, 1]


def combine(returns, early):
    return np.column_stack([1 - returns, returns * (1 - early), returns * early])


def binary_loss(real, p):
    return float(-np.log(np.where(real, p, 1 - p) + 1e-15).mean())


def fit(X_train, y_train):
    y = y_train.to_numpy()
    back, soon = y != "NO", y == "<30"
    first, second = {C: np.zeros(len(y)) for C in PENALTIES}, {C: np.zeros(len(y)) for C in PENALTIES}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        only = back[train]
        one, two = new_classifier(), new_classifier()
        for C in PENALTIES:
            first[C][held] = chance(one.set_params(C=C).fit(Z, back[train]), H)
            second[C][held] = chance(two.set_params(C=C).fit(Z[only], soon[train][only]), H)
    tried = {f"{a} then {b}": (*choose_factors(y, combine(first[a], second[b])), a, b) for a in PENALTIES for b in PENALTIES}
    factors, score, C1, C2 = max(tried.values(), key=lambda t: t[1])
    columns = make_columns(X_train)
    Z = columns.fit_transform(X_train)
    return {"columns": columns, "one": new_classifier().set_params(C=C1).fit(Z, back),
            "two": new_classifier().set_params(C=C2).fit(Z[back], soon[back]), "factors": factors, "C": (C1, C2), "score": score,
            "tried": {k: t[1] for k, t in tried.items()},
            "loss of question 1": {str(C): binary_loss(back, first[C]) for C in PENALTIES},
            "loss of question 2": {str(C): binary_loss(soon[back], second[C][back]) for C in PENALTIES},
            "ROC-AUC of question 2": {str(C): roc_auc_score(soon[back], second[C][back]) for C in PENALTIES}}


def probabilities(model, X):
    Z = model["columns"].transform(X)
    return combine(chance(model["one"], Z), chance(model["two"], Z))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"chosen C1": m["C"][0], "chosen C2": m["C"][1], **{k: m[k] for k in (
            "factors", "score", "tried", "loss of question 1", "loss of question 2", "ROC-AUC of question 2")}}
        found["log loss"], found["ROC-AUC by pair"] = cross_entropy(y, p), pairs(y, p)
        # Is a separate penalty the reason? Give the second question the C of the first.
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        back = (f.y_train != "NO").to_numpy()
        soon = (f.y_train == "<30").to_numpy()
        same = new_classifier().set_params(C=m["C"][0]).fit(Z[back], soon[back])
        q = combine(chance(m["one"], V), chance(same, V))
        found["second question with the C of the first"] = {**brief(y, choose(q, m["factors"])), **pairs(y, q), "log loss": cross_entropy(y, q)}
        # The mildest and strongest sensible penalties of the second question, on the validation fold.
        found["pair ROC-AUC <30 against >30 by C of the second question"] = {}
        for C in (0.001, 0.003, 0.01, 0.03, 0.1):
            two = new_classifier().set_params(C=C).fit(Z[back], soon[back])
            found["pair ROC-AUC <30 against >30 by C of the second question"][str(C)] = pairs(y, combine(chance(m["one"], V), chance(two, V)))["<30 against >30"]
        # Do the two questions rest on the same columns? Weights per one unit or category.
        a, b = m["one"].coef_[0], m["two"].coef_[0]
        names = m["columns"].get_feature_names_out()
        found["correlation of the weights of the two questions"] = np.corrcoef(a, b)[0, 1]
        for label, w in (("question 1", a), ("question 2", b)):
            order = np.argsort(w)
            found[f"strongest weights, {label}"] = {names[i]: w[i] for i in [*order[-8:][::-1], *order[:8]]}
        t = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **pairs(f.y_train.to_numpy(), t)}
        out[f"fold {f.number}"] = found
    return out
