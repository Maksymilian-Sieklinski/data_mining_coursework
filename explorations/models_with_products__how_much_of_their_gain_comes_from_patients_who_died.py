"""Patients who died in hospital cannot return. An additive model cannot switch off their other risks; products can."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.predictions import load
from common.scores import urgency_score

NAME = "models_with_products__how_much_of_their_gain_comes_from_patients_who_died"
QUESTION = """Models with products of columns or of components rank every class better than an additive model. How much of this gain only comes from
patients who died in hospital (discharge code 11, 19, 20 or 21), who cannot return whatever their other columns say? If it is most of the gain,
products mainly repair an obvious case, and say little about patients who can return."""
USES = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
DIED, HOSPICE = ["11", "19", "20", "21"], ["13", "14"]
SCORES = [f"score {c}" for c in CLASSES]


def measure(t):
    """Average over the 5 folds, and each fold."""
    rows = [[urgency_score(g["real"].to_numpy(), g["predicted"].to_numpy())] + [roc_auc_score(g["real"] == c, g[s]) for c, s in zip(CLASSES, SCORES)]
            for _, g in t.groupby("fold")]
    return np.array(rows)


def explore(X, y):
    where = X["discharge_disposition_id"]
    died, hospice = where.isin(DIED), where.isin(HOSPICE)
    out = {"outcomes": {n: {"visits": int(g.sum()), **{c: float((y[g] == c).mean()) for c in CLASSES}}
                        for n, g in (("died", died), ("hospice", hospice), ("all others", ~died & ~hospice))}}
    tables = {n: load(n) for n in USES}
    for n, t in tables.items():
        assert (t["real"] == y.reindex(t.index)).all()
        d = died.reindex(t.index)
        inpatient = X["number_inpatient"].reindex(t.index)
        out.setdefault("patients who died: mean score of <30 with 0 and with 2 or more earlier inpatient visits, share predicted <30, share predicted NO", {})[n] = [
            t.loc[d & (inpatient == 0), "score <30"].mean(), t.loc[d & (inpatient >= 2), "score <30"].mean(),
            (t.loc[d, "predicted"] == "<30").mean(), (t.loc[d, "predicted"] == "NO").mean()]

    def with_rule(t):
        """Anyone who died is ranked last for both kinds of return, first for NO, and predicted NO."""
        t, d = t.copy(), died.reindex(t.index)
        t.loc[d, SCORES] = [1e6, -1e6, -1e6]
        t.loc[d, "predicted"] = "NO"
        return t

    base = tables[USES[0]]
    names = ["urgency", *[f"ROC-AUC {c}" for c in CLASSES]]
    pack = lambda r: {n: {"average": r[:, i].mean(), "folds": r[:, i]} for i, n in enumerate(names)}
    views = {"all patients": lambda t: t, "without patients who died": lambda t: t[~died.reindex(t.index)],
             "without patients who died or went to a hospice": lambda t: t[~(died | hospice).reindex(t.index)],
             "both models with the rule: died means NO": with_rule}
    for v, change in views.items():
        reference = measure(change(base))
        out[v] = {"additive ridge regression": pack(reference),
                  **{f"gain of {n}": pack(measure(change(tables[n])) - reference) for n in USES[1:]}}
    out["gain of the rule alone, by model"] = {n: pack(measure(with_rule(t)) - measure(t)) for n, t in tables.items()}
    return out
