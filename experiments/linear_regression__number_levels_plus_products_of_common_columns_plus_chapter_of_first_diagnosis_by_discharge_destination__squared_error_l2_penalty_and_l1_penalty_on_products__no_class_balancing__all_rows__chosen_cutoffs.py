"""The best product model so far, plus a weight for every combination of illness chapter and discharge destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, brief, choose, targets
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import COMMON, Products, apply, equations, ranking
from experiments.linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs import solve_path
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import PLACE, by_destination

NAME = "linear_regression__number_levels_plus_products_of_common_columns_plus_chapter_of_first_diagnosis_by_discharge_destination__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same model without the combinations of illness and destination on every fold.
Why: the products only use categories with 1,000 rows or more, which leaves out most first diagnoses, such as rehabilitation care
(V57). Grouping illnesses into chapters brings these patients in. The gain should be small (under 0.003), because the products already
hold the destination with the common illnesses, and because all other columns with the destination leave only 0.0013 to the illness.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if combinations for patients with a common first diagnosis
(1,000 rows or more) alone gain as much as combinations for patients with a rarer one."""
COMPARE_TO = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5]
MEMORY_GB = 8


class Both:
    """The main columns of the compared model, and the one-hot combinations, as one block with the same L2 penalty."""
    def __init__(self, main, extra):
        self.main, self.extra = main, extra

    def fit_more(self, X):
        self.more = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist").fit(self.extra(X))
        return self

    def transform(self, X):
        return sp.hstack([self.main.transform(X), self.more.transform(self.extra(X))], format="csr")

    def get_feature_names_out(self):
        return np.r_[self.main.get_feature_names_out(), self.more.get_feature_names_out()]


def new_columns(X, extra=by_destination):
    columns = Products().fit(X)
    if extra is not None:
        columns.main = Both(columns.main, extra).fit_more(X)
    return columns


def fit(X_train, y_train):
    T, held_out = targets(y_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = new_columns(X_train.iloc[train])
        parts = equations(columns.transform(X_train.iloc[train]), T[train])
        H = columns.transform(X_train.iloc[held])
        for k, w in solve_path(parts, columns.n_main).items():
            held_out.setdefault(k, np.zeros((len(X_train), 3)))[held] = apply(w, H)
        del parts, H
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, **{f"ROC-AUC {c}": roc_auc_score(y_train == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = new_columns(X_train)
    path = solve_path(equations(columns.transform(X_train), T), columns.n_main)
    return {"columns": columns, "weights": path[best], "penalty": best, "factors": tried[best]["factors"], "tried": tried}


def outputs(model, X):
    return apply(model["weights"], model["columns"].transform(X))


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explain(folds):
    saved, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, s, y, X = f.model, f.class_scores, f.y_valid.to_numpy(), f.X_train
        before = saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        fitted = outputs(m, X)
        found = {"chosen penalty": m["penalty"], "chosen factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()},
                 "training": {**brief(f.y_train, fitted, m["factors"]), **ranking(f.y_train.to_numpy(), fitted)},
                 "ranking": ranking(y, s), "ranking of the compared model": ranking(y, before)}

        def run(extra):
            columns = new_columns(X, extra)
            w = solve_path(equations(columns.transform(X), targets(f.y_train)), columns.n_main)[m["penalty"]]
            return ranking(y, apply(w, columns.transform(f.X_valid)))
        found["same penalty: without combinations"] = run(None)
        counts = X["diag_1"].value_counts()
        common = set(counts.index[counts >= min(COMMON, len(X) // 20)])
        found["share of patients with a common first diagnosis"] = float(X["diag_1"].isin(common).mean())
        for name, inside in (("common", True), ("rarer", False)):
            found[f"same penalty: combinations only for patients with a {name} first diagnosis"] = run(
                lambda X, i=inside: by_destination(X).where(X["diag_1"].isin(common) == i, "none"))

        def shuffled(X):
            mixed = X[PLACE].to_numpy()[np.random.default_rng(SEED).permutation(len(X))]
            return by_destination(X.assign(**{PLACE: mixed}))
        found["same penalty: destinations shuffled in the combinations"] = run(shuffled)
        place, rare = f.X_valid[PLACE].to_numpy(), ~f.X_valid["diag_1"].isin(common).to_numpy()
        groups = {**{f"destination {d}": place == d for d in ("1", "6", "3", "22", "2")}, "rarer first diagnosis": rare, "common first diagnosis": ~rare}
        found["within groups: rows, ROC-AUC <30 of the compared model and of this one"] = {
            k: [int(g.sum()), roc_auc_score(y[g] == "<30", before[g, 2]), roc_auc_score(y[g] == "<30", s[g, 2])] for k, g in groups.items() if len(np.unique(y[g])) == 3}
        out[f"fold {f.number}"] = found
    return out
