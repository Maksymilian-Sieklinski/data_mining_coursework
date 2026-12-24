"""Does making mistakes on rare classes cost more during training add anything to choosing cut-offs afterwards?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, cross_entropy, in_order, inner_probabilities, make_columns, pairs)

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: compared with the same model without class weights, the urgency score differs by less than 0.005
on every fold: once the cut-offs are chosen, class weights add nothing.
Why: if the log-odds are about linear, weighting a class by w only multiplies its odds by w. That changes the
intercepts, which the cut-offs change anyway, and not the direction in which patients are ranked. Weights in training and
factors after training are then two ways of doing the same thing.
Wrong if: the difference is 0.005 or more on any fold. The reason is wrong if, after dividing by the weights, the
probabilities of <30 rank patients differently from the unweighted model (rank correlation below 0.98), or if
the weighted model with the most probable class agrees with the unweighted model divided by class shares on under 90% of patients."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4


def new_classifier():
    return LogisticRegression(C=1.0, max_iter=3000, warm_start=True, class_weight="balanced")


def fit(X_train, y_train):
    out = inner_probabilities(X_train, y_train, make_columns, new_classifier, PENALTIES)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y_train, p)
        tried[C] = {"factors": factors, "urgency": score, "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = make_columns(X_train)
    classifier = new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), y_train)
    return {"columns": columns, "classifier": classifier, "factors": tried[C]["factors"], "C": C, "tried": tried}


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        shares = np.array([(f.y_train == c).mean() for c in CLASSES])
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        found = {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()}}
        plain_model = LogisticRegression(C=m["C"], max_iter=3000).fit(Z, f.y_train)
        plain = in_order(plain_model, V)
        undone = p * shares
        undone /= undone.sum(axis=1, keepdims=True)
        rank = lambda v: np.argsort(np.argsort(v))
        found["weights undone against unweighted model, same C"] = {
            "rank correlation of <30": np.corrcoef(rank(undone[:, 2]), rank(plain[:, 2]))[0, 1],
            "rank correlation of <30 against >30": np.corrcoef(rank(undone[:, 2] / undone[:, 1]), rank(plain[:, 2] / plain[:, 1]))[0, 1],
            "mean absolute difference of probability of <30": np.abs(undone[:, 2] - plain[:, 2]).mean(),
            "log loss undone": cross_entropy(y, undone), "log loss unweighted": cross_entropy(y, plain),
            "ROC-AUC <30 undone": roc_auc_score(y == "<30", undone[:, 2]), "ROC-AUC <30 unweighted": roc_auc_score(y == "<30", plain[:, 2])}
        weighted_guess, divided_guess = choose(p, np.ones(3)), choose(plain, 1 / shares)
        found["same class from weighting and from dividing by shares"] = (weighted_guess == divided_guess).mean()
        found["weighted, most probable class"] = brief(y, weighted_guess)
        found["unweighted, divided by class shares"] = brief(y, divided_guess)
        found["ROC-AUC by pair, weighted"], found["ROC-AUC by pair, unweighted"] = pairs(y, p), pairs(y, plain)
        q = in_order(m["classifier"], Z)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), "ROC-AUC <30": roc_auc_score(f.y_train == "<30", q[:, 2])}
        found["training ROC-AUC <30, unweighted"] = roc_auc_score(f.y_train == "<30", in_order(plain_model, Z)[:, 2])
        out[f"fold {f.number}"] = found
    return out
