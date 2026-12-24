"""Ridge regression in which every column may have any shape, but columns still only add up (no products)."""
import numpy as np
import scipy.sparse as sp
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.predictions import load
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, apply, brief, choose, fit_ridge, outputs, pairs, selection, solve, targets)

NAME = "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: adding one 0/1 column for every value of the 8 numeric columns raises ROC-AUC of >30 on every fold,
compared with the same ridge regression without them.
Why: the share of >30 stops rising at about 0.5 for patients with many earlier visits, but a straight line keeps rising (0.73 for
the most frequent visitors), which spoils the ranking there. Levels let the output flatten. The gain should come from the
three visit counts, and sit among patients with 4 or more earlier visits.
Wrong if: ROC-AUC of >30 is equal or lower on any fold. The reason is wrong if levels for the visit counts alone give less than
half of the gain, or if the gain among patients with 4 or more earlier visits is not larger than among those with none."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5]
MEMORY_GB = 4
VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]


def columns_with_levels(X, levels=None):
    """The preprocessing of the compared experiment, plus the levels of the numbers. Values with under 50 training
    rows share one column; for the counts these are nearly all the highest values."""
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    one_hot = lambda: OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist")
    return make_column_transformer((StandardScaler(), numbers), (one_hot(), texts), (one_hot(), levels or numbers))


def fit(X_train, y_train):
    return fit_ridge(X_train, y_train, columns_with_levels, PENALTIES)


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def refit(f, new_columns, penalty):
    columns = new_columns(f.X_train)
    w = solve(columns.fit_transform(f.X_train), targets(f.y_train), [penalty])[penalty]
    return apply(w, sp.csr_matrix(columns.transform(f.X_valid)))


def explain(folds):
    plain = load(COMPARE_TO[0])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        before = plain.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        found = {**selection(m), "training": brief(f.y_train, outputs(m, f.X_train), m["factors"]),
                 "pairs": pairs(y, s), "pairs before": pairs(y, before)}
        # Which numeric columns need another shape than a line? Same penalty, levels for some columns only.
        others = [c for c in f.X_train if f.X_train[c].dtype != object and c not in VISITS]
        for name, levels in (("visit counts", VISITS), ("other numbers", others)):
            q = refit(f, lambda X: columns_with_levels(X, levels), m["penalty"])
            found[f"levels only for {name}"] = {f"ROC-AUC {c}": roc_auc_score(y == c, q[:, i]) for i, c in enumerate(CLASSES)}
        v = f.X_valid[VISITS].sum(axis=1).to_numpy()
        groups = {"0": v == 0, "1-3": (v >= 1) & (v <= 3), "4 or more": v >= 4}
        found["ROC-AUC >30 by earlier visits: before, after"] = {
            k: [roc_auc_score(y[g] == ">30", q[g, 1]) for q in (before, s)] for k, g in groups.items()}
        found["ROC-AUC <30 by earlier visits: before, after"] = {
            k: [roc_auc_score(y[g] == "<30", q[g, 2]) for q in (before, s)] for k, g in groups.items()}
        many = v >= 10
        found["10 or more visits: observed, before, after"] = [
            targets(y[many]).mean(axis=0), before[many].mean(axis=0), s[many].mean(axis=0)]
        out[f"fold {f.number}"] = found
    return out
