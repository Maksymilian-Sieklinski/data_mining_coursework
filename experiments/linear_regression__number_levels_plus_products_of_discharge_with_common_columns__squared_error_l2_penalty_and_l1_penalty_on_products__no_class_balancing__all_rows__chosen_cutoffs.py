"""Only products that contain the discharge destination: does the destination decide what the other columns mean?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs import outputs, solve_path
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, brief, choose, targets
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products, apply, equations, ranking

NAME = "linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: products of the discharge destination with the other common columns alone (no other products) raise ROC-AUC of <30
over the additive model on every fold.
Why: about 30 products gave nearly all of the gain for <30, and many of those chosen in every fold contain the destination. Patients
sent to rehabilitation, a nursing facility or a hospice are watched or moved in ways that change what earlier visits, stay and
diagnoses say about an early return. For the difference between NO and >30, which is about long-term illness, it should matter less.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if these products give less than half of the gain in
ROC-AUC of <30 that all products give, if products of another column with everything else give as much for <30, or if the
destination gives as large a share of the gain for NO as for <30."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5]
MEMORY_GB = 6
DISCHARGE = "discharge_disposition_id"
OTHERS = ["number_inpatient", "age", "diag_1", "medical_specialty", "payer_code", "admission_type_id", "admission_source_id", "insulin", "time_in_hospital"]


def with_column(hub):
    return lambda c, d: hub in (c, d)


def fit(X_train, y_train):
    T, held_out, only = targets(y_train), {}, with_column(DISCHARGE)
    for train, held in inner_splits(X_train, y_train, 3):
        columns = Products().fit(X_train.iloc[train], only)
        parts = equations(columns.transform(X_train.iloc[train]), T[train])
        H = columns.transform(X_train.iloc[held])
        for k, w in solve_path(parts, columns.n_main).items():
            held_out.setdefault(k, np.zeros((len(X_train), 3)))[held] = apply(w, H)
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, "squared error": ((s - T) ** 2).sum(axis=1).mean(),
                    **{f"ROC-AUC {c}": roc_auc_score(y_train == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = Products().fit(X_train, only)
    path = solve_path(equations(columns.transform(X_train), T), columns.n_main)
    return {"columns": columns, "path": path, "weights": path[best], "penalty": best, "factors": tried[best]["factors"], "tried": tried}


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def explain(folds):
    additive, everything = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        c, n = m["columns"], m["columns"].n_main
        get = lambda t: t.reindex(f.X_valid.index)[[f"score {k}" for k in CLASSES]].to_numpy()
        fitted = outputs(m, f.X_train)
        used = m["weights"][0][n:]
        found = {"chosen penalty": m["penalty"], "chosen factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()},
                 "products in total": len(c.products), "products used for NO, >30, <30": (used != 0).sum(axis=0),
                 "training": {**brief(f.y_train, fitted, m["factors"]), **ranking(f.y_train.to_numpy(), fitted)},
                 "ranking": ranking(y, s), "ranking additive": ranking(y, get(additive)), "ranking all products": ranking(y, get(everything))}
        # Every other column in the same role. The no-product start of each path is the fair zero; all points of the path are shown.
        found["one column times all others: products, best gain in ROC-AUC NO, >30, <30, <30 against >30, and gain at penalty 135"] = hubs = {}
        for hub in [DISCHARGE, *OTHERS]:
            if hub == DISCHARGE:
                cols, path = c, m["path"]
            else:
                cols = Products().fit(f.X_train, with_column(hub))
                path = solve_path(equations(cols.transform(f.X_train), targets(f.y_train)), cols.n_main)
            V = cols.transform(f.X_valid)
            r = [list(ranking(y, apply(w, V)).values()) for w in path.values()]
            four = np.array(r)[:, [0, 1, 2, 4]]
            gains = four - four[0]
            hubs[hub] = [len(cols.products), gains.max(axis=0), gains[8]]
        # What does the destination change? Observed share of <30 among training patients.
        X, early = f.X_train, (f.y_train == "<30").to_numpy()
        place = X[DISCHARGE].map({"1": "home", "6": "home with care", "3": "nursing facility", "22": "rehabilitation"}).fillna("other").to_numpy()
        parts = {"inpatient visits 0": X["number_inpatient"] == 0, "inpatient visits 3+": X["number_inpatient"] >= 3,
                 "stay 1-2 days": X["time_in_hospital"] <= 2, "stay 7+ days": X["time_in_hospital"] >= 7,
                 "6 or fewer diagnoses": X["number_diagnoses"] <= 6, "9 or more diagnoses": X["number_diagnoses"] >= 9}
        found["observed share of <30 by destination"] = {
            p: {k: [float(early[(place == p) & g.to_numpy()].mean()), int(((place == p) & g.to_numpy()).sum())] for k, g in parts.items()}
            for p in ("home", "home with care", "nursing facility", "rehabilitation")}
        out[f"fold {f.number}"] = found
    return out
