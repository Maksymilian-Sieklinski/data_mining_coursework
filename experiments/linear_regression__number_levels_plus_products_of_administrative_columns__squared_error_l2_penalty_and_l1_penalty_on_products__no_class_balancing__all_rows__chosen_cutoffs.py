"""Only products among the four administrative columns: what do they know about whether a patient returns?"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs import chosen_products, outputs, solve_path
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, brief, choose, targets
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products, apply, equations, ranking

NAME = "linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: products among admission type, admission source, payer and medical specialty alone raise ROC-AUC of NO over the
additive model on every fold.
Why: products of the discharge destination gave nearly all of the gain for <30 but only a third of that for NO, while products of
payer and of admission type gave the largest gains for >30. These columns are not medical. Together, above all through which of them
were left empty, they show where and how a visit was recorded, and hospitals differ in how often a return is recorded.
Wrong if: ROC-AUC of NO is equal or lower on any fold. The reason is wrong if one column for every combination of empty and
filled fields (at most 16 combinations) gives less than half of the gain of the products."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 5]
MEMORY_GB = 6
# Codes that mean not available, NULL, not mapped or unknown, from Dataset/IDS_mapping.csv.
EMPTY = {"admission_type_id": ["5", "6", "8"], "admission_source_id": ["9", "15", "17", "20", "21"], "payer_code": ["?"], "medical_specialty": ["?"]}
ADMINISTRATIVE = list(EMPTY)


def only(c, d):
    return c in ADMINISTRATIVE and d in ADMINISTRATIVE


def fit(X_train, y_train):
    T, held_out = targets(y_train), {}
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


def pattern(X):
    """For example 'type filled, source empty, payer filled, specialty empty' as FEFE."""
    return pd.Series(["".join(v) for v in zip(*(np.where(X[c].isin(codes), "E", "F") for c, codes in EMPTY.items()))], index=X.index)


def explain(folds):
    additive, everything = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        c, n = m["columns"], m["columns"].n_main
        get = lambda t: t.reindex(f.X_valid.index)[[f"score {k}" for k in CLASSES]].to_numpy()
        base = ranking(y, get(additive))
        fitted = outputs(m, f.X_train)
        found = {"chosen penalty": m["penalty"], "chosen factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()},
                 "products in total": len(c.products), "products used for NO, >30, <30": (m["weights"][0][n:] != 0).sum(axis=0),
                 "training": {**brief(f.y_train, fitted, m["factors"]), **ranking(f.y_train.to_numpy(), fitted)},
                 "gain over additive": {k: v - base[k] for k, v in ranking(y, s).items()},
                 "gain of all products over additive": {k: v - base[k] for k, v in ranking(y, get(everything)).items()}}
        # The additive columns plus one 0/1 column per combination of empty and filled fields.
        A, B, T = pattern(f.X_train), pattern(f.X_valid), targets(f.y_train)
        kinds = [k for k, rows in A.value_counts().items() if rows >= 50]
        Z = c.transform(f.X_train)[:, :n]
        V = c.transform(f.X_valid)[:, :n]
        add = lambda P: np.column_stack([(P == k).to_numpy(np.float32) for k in kinds])
        from_same_penalty = {}
        for name, L, R in (("additive", Z, V), ("plus combinations of empty fields", np.hstack([Z, add(A)]), np.hstack([V, add(B)]))):
            gram, right, mean, share = equations(L, T)
            w = np.linalg.solve(gram.astype(float) + 300 * np.eye(len(gram)), right.astype(float))
            from_same_penalty[name] = ranking(y, apply((w, share - mean @ w), R))
        found["additive at penalty 300, then gain from combinations of empty fields"] = [from_same_penalty["additive"], {
            k: v - from_same_penalty["additive"][k] for k, v in from_same_penalty["plus combinations of empty fields"].items()}]
        found["gain of these products over additive at penalty 300"] = {k: v - from_same_penalty["additive"][k] for k, v in ranking(y, s).items()}
        # Order of the letters: admission type, admission source, payer, specialty (E = empty, F = filled).
        found["combinations: rows, observed NO, >30, <30, mean earlier inpatient visits"] = {
            k: [int((A == k).sum()), *T[(A == k).to_numpy()].mean(axis=0), float(f.X_train.loc[A == k, "number_inpatient"].mean())] for k in kinds}
        w = chosen_products(m, 0)
        found["strongest products for NO"] = [{k: w[k] for k in sorted(w, key=lambda k: -abs(w[k]))[:12]}]
        out[f"fold {f.number}"] = found
    return out
