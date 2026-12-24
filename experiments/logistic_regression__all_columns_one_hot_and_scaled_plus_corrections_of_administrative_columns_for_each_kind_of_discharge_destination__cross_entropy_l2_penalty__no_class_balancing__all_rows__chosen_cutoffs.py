"""Corrections for each kind of destination, but only of the weights of administrative columns: is the reversal about records or about illness?"""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, make_columns)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FREEDOM, KINDS, PENALTIES, kind_of, new_classifier, ranking, within_kinds)

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression without corrections on every fold, although only the
weights of payer, medical specialty, admission type and admission source are corrected (and the discharge code itself).
Why: (1) the largest and most stable corrections of the model that corrects everything belong to administrative columns: a payer that was not
recorded points to a later return after going home and to an early one after a nursing facility. What changes between destinations is then
mostly what the administration says, and less what illness and history say. (2) These columns stand for the hospital, through what it leaves empty, so the
markers of an empty or unknown field carry most of this.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if correcting only illness, treatment and history gains as much or more.
Reason 2 is wrong if correcting only the markers of empty fields keeps less than half of the gain of the administrative columns."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 3

ADMINISTRATIVE = ["payer_code", "medical_specialty", "admission_type_id", "admission_source_id"]
PATIENT = ["race", "gender", "age"]
HISTORY = ["number_inpatient", "number_emergency", "number_outpatient"]
DIAGNOSES = ["diag_1", "diag_2", "diag_3", "number_diagnoses"]
EMPTY = ["payer_code_?", "medical_specialty_?", "weight_?", "race_?", *(f"admission_type_id_{c}" for c in "568"), *(f"admission_source_id_{c}" for c in ("9", "17", "20"))]


def positions(columns, wanted=None, but=None, exactly=None):
    """Encoded columns that come from the wanted original columns. The discharge code is always included: it is the level of a destination."""
    names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
    original = [max((c for c in columns.feature_names_in_ if n == c or n.startswith(c + "_")), key=len) for n in names]
    keep = [o == "discharge_disposition_id" or (n in exactly if exactly is not None else o in wanted if wanted is not None else o not in but)
            for n, o in zip(names, original)]
    return np.flatnonzero(keep)


def with_corrections(Z, kinds, freedom, which):
    Z = sp.csr_matrix(Z)
    if freedom == 0:
        return Z
    part = Z[:, which]
    return sp.hstack([Z, *(sp.diags((kinds == k).astype(float) * np.sqrt(freedom)) @ part for k in KINDS)], format="csr")


def fit(X_train, y_train):
    kinds, held_out = kind_of(X_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        which = positions(columns, ADMINISTRATIVE)
        for r in FREEDOM:
            A, B = with_corrections(Z, kinds[train], r, which), with_corrections(H, kinds[held], r, which)
            classifier = new_classifier(PENALTIES[0]).set_params(warm_start=True)
            for C in PENALTIES:
                classifier.set_params(C=C).fit(A, y_train.iloc[train])
                held_out.setdefault((C, r), np.zeros((len(X_train), 3)))[held] = in_order(classifier, B)
    tried = {}
    for k, p in held_out.items():
        factors, score = choose_factors(y_train, p)
        tried[k] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y_train, p), "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = make_columns(X_train)
    Z = columns.fit_transform(X_train)
    which = positions(columns, ADMINISTRATIVE)
    return {"columns": columns, "which": which, "classifier": new_classifier(best[0]).fit(with_corrections(Z, kinds, best[1], which), y_train),
            "chosen": best, "factors": tried[best]["factors"], "tried": tried}


def probabilities(model, X):
    return in_order(model["classifier"], with_corrections(model["columns"].transform(X), kind_of(X), model["chosen"][1], model["which"]))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def explain(folds):
    saved, out = {n: load(n) for n in COMPARE_TO}, {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        kinds, there, columns = kind_of(f.X_train), kind_of(f.X_valid), m["columns"]
        Z, V = columns.transform(f.X_train), columns.transform(f.X_valid)
        others = [c for c in f.X_train if c not in [*ADMINISTRATIVE, *PATIENT, "discharge_disposition_id"]]
        found = {"chosen C and freedom": m["chosen"], "factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()},
                 "ranking": ranking(y, f.class_scores), "within each destination": within_kinds(y, f.class_scores, there)}
        for n, s in saved.items():
            found[f"ranking, {'without corrections' if n == COMPARE_TO[0] else 'everything corrected'}"] = ranking(y, s.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy())

        # The same C and freedom for every set of corrected columns, so that only the set differs. A set with few columns may want more
        # freedom, so each set is also tried with three times as much.
        sets = {"discharge code only": dict(wanted=[]), "administrative": dict(wanted=ADMINISTRATIVE), "illness, treatment and history": dict(wanted=others),
                "empty or unknown fields only": dict(exactly=EMPTY), "administrative without empty or unknown fields": None,
                "diagnoses and their number": dict(wanted=DIAGNOSES), "number of diagnoses": dict(wanted=["number_diagnoses"]), "earlier visits": dict(wanted=HISTORY),
                "treatment, tests and stay": dict(wanted=[c for c in others if c not in DIAGNOSES + HISTORY]),
                "age, gender and race": dict(wanted=PATIENT), **{c: dict(wanted=[c]) for c in ADMINISTRATIVE}, "everything": dict(but=[])}
        empty = set(positions(columns, exactly=EMPTY)) - set(positions(columns, wanted=[]))
        for name, how in sets.items():
            which = positions(columns, **how) if how else np.array([i for i in positions(columns, ADMINISTRATIVE) if i not in empty])
            row = {"corrected columns": len(which)}
            for r in (0.1, 0.3):
                q = in_order(new_classifier(0.03).fit(with_corrections(Z, kinds, r, which), f.y_train), with_corrections(V, there, r, which))
                row[f"freedom {r}"] = {**ranking(y, q), "within each destination": {k: v["ROC-AUC <30"] for k, v in within_kinds(y, q, there).items()}}
            found.setdefault("C = 0.03, corrected columns", {})[name] = row
        plain = in_order(new_classifier(0.03).fit(Z, f.y_train), V)
        found["C = 0.03, corrected columns"]["none"] = {**ranking(y, plain), "within each destination": {k: v["ROC-AUC <30"] for k, v in within_kinds(y, plain, there).items()}}

        # What does an empty payer field say? Observed shares, training rows.
        t = f.y_train.to_numpy()
        found["training rows: share <30, share <30 among returning, rows"] = {
            f"{k}, payer {word}": [float((t[g] == "<30").mean()), float((t[g & (t != "NO")] == "<30").mean()), int(g.sum())]
            for k in KINDS for word, g in (("recorded", (kinds == k) & (f.X_train["payer_code"] != "?").to_numpy()), ("empty", (kinds == k) & (f.X_train["payer_code"] == "?").to_numpy()))}
        q = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), **ranking(t, q)}
        out[f"fold {f.number}"] = found
    return out
