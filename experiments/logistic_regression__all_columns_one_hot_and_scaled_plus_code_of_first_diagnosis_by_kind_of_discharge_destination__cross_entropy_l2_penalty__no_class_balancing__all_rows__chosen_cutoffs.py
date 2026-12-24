"""Every combination of the exact code of the first diagnosis and the kind of discharge destination gets a weight of its own."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import by_destination
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    WithExtra, fit_with, in_order, make_columns, new_classifier, predict, ranking, refit, selection)
from explorations.diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike import KINDS

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_code_of_first_diagnosis_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than with combinations of illness chapter and destination on every fold.
Why: (1) what matters is the exact reason for the stay and not the family of the illness: rehabilitation care (V57), aftercare (V58) and other V
codes share a chapter but deviate very differently, and codes of a chapter are not alike in general. (2) The information sits in a few
combinations that describe a next step of care, for example rehabilitation care broken off by a transfer to a hospital (65% early
returns) or a joint disease sent home with care (2%).
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if chapters by the same kinds of destination rank <30 as well.
Reason 2 is wrong if the 10 combinations that deviate most in the training rows give less than half of the gain over the model without
combinations."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PLACE = "discharge_disposition_id"


def kinds(X):
    return X.assign(**{PLACE: X[PLACE].map(KINDS).fillna("died, hospice, unknown or other")})


def code_by_kind(X, column="diag_1"):
    """For example 'V57 at another short-term hospital'. Combinations under 50 training rows share one column."""
    return (X[column] + " at " + kinds(X)[PLACE]).to_frame(f"{column} by kind")


def fit(X_train, y_train):
    return fit_with(X_train, y_train, lambda X: WithExtra(code_by_kind))


def deviating(X, y, p):
    """Combinations sorted by how far the observed share of <30 is from the model without combinations, on training rows only."""
    T = code_by_kind(X).set_axis(["cell"], axis=1).assign(early=(y == "<30").astype(float), p=p[:, 2])
    G = T.groupby("cell").agg(rows=("early", "size"), observed=("early", "mean"), expected=("p", "mean"))
    G = G[G["rows"] >= min(50, len(X) // 100)]
    G["errors away"] = (G["observed"] - G["expected"]) / np.sqrt(G["expected"] * (1 - G["expected"]) / G["rows"])
    return G.reindex(G["errors away"].abs().sort_values(ascending=False).index)


def explain(folds):
    out = {}
    chapters, plain_saved = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    for f in folds:
        y, C, X, t = f.y_valid.to_numpy(), f.model["C"], f.X_train, f.y_train
        saved = lambda table: table.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        found = {**selection(f), "ranking, chapters by destination": ranking(y, saved(chapters)), "ranking, no combinations": ranking(y, saved(plain_saved))}
        run = lambda extra: refit(X, t, f.X_valid, WithExtra(extra), C)
        columns = make_columns(X)
        Z = columns.fit_transform(X)
        model = new_classifier().set_params(C=C).fit(Z, t)
        plain = in_order(model, columns.transform(f.X_valid))
        found["same C: without combinations"] = ranking(y, plain)
        # Reason 1: exact code or chapter, with the same kinds of destination.
        found["same C: chapters by destination"] = ranking(y, run(by_destination))
        found["same C: chapters by the same kinds of destination"] = ranking(y, run(lambda X: by_destination(kinds(X))))
        # Reason 2: a few combinations, chosen on the training rows.
        order = deviating(X, t, in_order(model, Z))
        found["combinations with 50 rows or more"] = len(order)
        only = lambda cells: lambda X: code_by_kind(X).where(lambda T: T.isin(cells), "none")
        found["same C: only the most deviating combinations"] = {str(k): ranking(y, run(only(list(order.index[:k])))) for k in (1, 3, 5, 10, 20, 50)}
        found["same C: all but the 10 most deviating"] = ranking(y, run(only(list(order.index[10:]))))
        found["the 10 most deviating"] = [order.head(10).round(4).to_dict("index")]
        broken = "V57 at another short-term hospital"
        found["same C: only V57 at another hospital"] = ranking(y, run(only([broken])))
        found["same C: all but V57 at another hospital"] = ranking(y, run(lambda X: code_by_kind(X).where(lambda T: T != broken, "none")))
        is_broken = (code_by_kind(f.X_valid).iloc[:, 0] == broken).to_numpy()
        found["V57 at another hospital: validation rows, real <30, average probability of <30 without and with combinations"] = [
            int(is_broken.sum()), int((y[is_broken] == "<30").sum()), *[float(q[is_broken, 2].mean()) if is_broken.any() else 0.0 for q in (plain, f.class_scores)]]
        place = kinds(f.X_valid)[PLACE].to_numpy()
        found["within each kind of destination: rows, ROC-AUC <30 without, with chapters, with codes"] = {
            d: [int((place == d).sum()), *[roc_auc_score(y[place == d] == "<30", q[place == d, 2]) for q in (plain, saved(chapters), f.class_scores)]]
            for d in sorted(set(place)) if len(np.unique(y[place == d])) == 3}
        # Added after the first run. Codes did not beat chapters, and the model gives V57 at another hospital only half of its real share.
        # Third reason: a penalty that suits many weak columns is too strict for combinations with few rows. If so, a weaker penalty on
        # the combinations alone (columns multiplied by more than 1) should help codes, and above all where the deviations are large.
        found["same C: combinations multiplied by"] = {}
        for name, extra in (("chapters", by_destination), ("codes", code_by_kind), ("both", lambda X: pd.concat([by_destination(X), code_by_kind(X)], axis=1)),
                            ("5 most deviating codes", only(list(order.index[:5]))), ("20 most deviating codes", only(list(order.index[:20])))):
            for size in (0.5, 2, 4) if name in ("chapters", "codes", "both") else (2, 4, 8):
                q = refit(X, t, f.X_valid, Larger(extra, size), C)
                far = place == "another short-term hospital"
                found["same C: combinations multiplied by"][f"{name}, {size}"] = {
                    **ranking(y, q), "ROC-AUC <30 within another hospital": roc_auc_score(y[far] == "<30", q[far, 2]) if len(np.unique(y[far])) == 3 else 0.5,
                    "average probability of <30 for V57 at another hospital": float(q[is_broken, 2].mean()) if is_broken.any() else 0.0}
        out[f"fold {f.number}"] = found
    return out


class Larger(WithExtra):
    """The added columns times `size`: the penalty on their weights is divided by its square."""
    def __init__(self, extra, size):
        super().__init__(extra)
        self.size = size

    def fit_transform(self, X):
        Z = super().fit_transform(X)
        n = len(self.main.get_feature_names_out())
        self.scale = sp.diags(np.r_[np.ones(n), np.full(Z.shape[1] - n, float(self.size))])
        return Z @ self.scale

    def transform(self, X):
        return super().transform(X) @ self.scale
