"""Does repairing the straight-line assumption for the numeric columns help logistic regression?"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common.data import CLASSES
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, cross_entropy, in_order, inner_probabilities, make_columns, missed_by_history,
    new_classifier, pairs)

NAME = "logistic_regression__all_columns_one_hot_numbers_as_logarithms_and_ranges__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: the urgency score is higher than with the scaled raw numbers on every fold, by less than 0.01.
Why: the exploration numeric_columns__shape_of_the_log_odds_of_each_class found that the log-odds rise steeply for the first
earlier visits and flatten later, and rise then fall for num_medications. A straight line therefore gives wrong probabilities for
patients with a few or very many earlier visits. A logarithm plus ranges can follow these curves.
Wrong if: any fold is not higher. The reason is wrong if the old model's mean probability of <30 already matches the observed
share within 0.02 in every group of earlier inpatient visits (0, 1, 2, 3-4, 5-7, 8+), or if the new model does not come closer."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4
HISTORY = ["number_inpatient", "number_emergency", "number_outpatient"]


class Ranges(BaseEstimator, TransformerMixin):
    """The number of the range of each value: at most 20 ranges of similar size, limits from the training rows."""
    def fit(self, X, y=None):
        self.limits_ = []
        for v in np.asarray(X, dtype=float).T:
            limits = np.unique(np.quantile(v, np.linspace(0, 1, 21), method="lower"))
            self.limits_.append(limits if (v == limits[0]).mean() >= 0.05 else limits[1:])
        return self

    def transform(self, X):
        return np.column_stack([np.minimum(np.searchsorted(limits, v), len(limits) - 1)
                                for limits, v in zip(self.limits_, np.asarray(X, dtype=float).T)])


def curved_columns(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), numbers),
        (make_pipeline(Ranges(), OneHotEncoder(handle_unknown="ignore")), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))


def fit(X_train, y_train, new_columns=curved_columns, settings=PENALTIES):
    out = inner_probabilities(X_train, y_train, new_columns, new_classifier, settings)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y_train, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y_train, p),
                    "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = new_columns(X_train)
    classifier = new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), y_train)
    return {"columns": columns, "classifier": classifier, "factors": tried[C]["factors"], "C": C, "tried": tried}


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def groups_right(X, y, p):
    """Mean predicted probability of <30 and observed share, by number of earlier inpatient visits."""
    v, out = X["number_inpatient"].to_numpy(), {}
    for low, high in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 99)):
        g = (v >= low) & (v <= high)
        out[f"{low} to {high}"] = {"rows": g.sum(), "predicted <30": p[g, 2].mean(), "observed <30": (y[g] == "<30").mean(),
                                   "predicted >30": p[g, 1].mean(), "observed >30": (y[g] == ">30").mean()}
    return out


def explain(folds):
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()}}
        found["log loss"] = cross_entropy(y, p)
        old_columns = make_columns(f.X_train)
        old = new_classifier().set_params(C=m["C"]).fit(old_columns.fit_transform(f.X_train), f.y_train)
        before = in_order(old, old_columns.transform(f.X_valid))
        found["log loss, old numbers, same C"] = cross_entropy(y, before)
        found["groups, old numbers"], found["groups, new numbers"] = groups_right(f.X_valid, y, before), groups_right(f.X_valid, y, p)
        found["ROC-AUC by pair"], found["ROC-AUC by pair, old numbers"] = pairs(y, p), pairs(y, before)
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)

        # Which part matters? Only the logarithm of the three history columns, everything else as before.
        X1, X2 = f.X_train.copy(), f.X_valid.copy()
        for X in (X1, X2):
            X[HISTORY] = np.log1p(X[HISTORY].astype(float))
        columns = make_columns(X1)
        part = in_order(new_classifier().set_params(C=m["C"]).fit(columns.fit_transform(X1), f.y_train), columns.transform(X2))
        found["only logarithms of the history columns"] = {
            **brief(y, choose(part, m["factors"])), "log loss": cross_entropy(y, part), "ROC-AUC <30": roc_auc_score(y == "<30", part[:, 2])}
        # How much of the ranking is within patients with the same history?
        v = f.X_valid["number_inpatient"].to_numpy()
        found["ROC-AUC <30 within patients with this many earlier inpatient visits"] = {
            str(k): roc_auc_score(y[v == k] == "<30", p[v == k, 2]) for k in (0, 1, 2)}
        q = in_order(m["classifier"], m["columns"].transform(f.X_train))
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), "ROC-AUC <30": roc_auc_score(f.y_train == "<30", q[:, 2])}
        out[f"fold {f.number}"] = found
    return out
