"""Whether and when as two questions, each choosing which of its weights are corrected for each kind of discharge destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, make_columns)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    KINDS, flagged, kind_of, ranking, within_kinds)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    ADMINISTRATIVE, positions, with_corrections)
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    binary_loss, chance, combine)

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the single model that corrects every weight with one common freedom.
Why: the destination changes different things in the two questions. In when a patient returns it changes what the administrative columns say; in
whether, it changes what illness, history and age say. A single model has to correct everything for both questions and so fits noise; two
models can each correct only what changes, with the freedom that suits them.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if both questions choose the same corrected columns in most
folds, or if exchanging the two sets between the questions costs less than 0.001 ROC-AUC of <30 on average."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 3

PENALTIES = {"whether": [0.03, 0.1], "when": [0.01, 0.03]}    # around the winners of the same two models without corrections
FREEDOM = [0.1, 0.3, 1.0, 3.0]
SETS = {"administrative": dict(wanted=ADMINISTRATIVE), "all others": dict(but=ADMINISTRATIVE), "everything": dict(but=[])}
OPTIONS = [("none", 0.0), *((s, r) for s in SETS for r in FREEDOM)]


def add(columns, Z, kinds, option):
    name, r = option
    return Z if name == "none" else with_corrections(Z, kinds, r, positions(columns, **SETS[name]))


def train_one(columns, Z, kinds, target, option, C):
    return LogisticRegression(C=C, max_iter=3000).fit(add(columns, Z, kinds, option), target)


def fit(X_train, y_train):
    """Each question chooses its corrected columns, their freedom and C by its own inner log loss. The class factors come last."""
    y, kinds = y_train.to_numpy(), kind_of(X_train)
    target = {"whether": y != "NO", "when": y == "<30"}
    held_out = {q: {} for q in target}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        back = target["whether"][train]
        for option in OPTIONS:
            A, B = add(columns, Z, kinds[train], option), add(columns, H, kinds[held], option)
            for q, rows in (("whether", np.ones(len(train), bool)), ("when", back)):
                classifier = LogisticRegression(max_iter=3000, warm_start=True)
                for C in PENALTIES[q]:
                    classifier.set_params(C=C).fit(A[rows], target[q][train][rows])
                    held_out[q].setdefault((*option, C), np.zeros(len(y)))[held] = chance(classifier, B)
    asked = {"whether": np.ones(len(y), bool), "when": y != "NO"}
    loss = {q: {o: binary_loss(target[q][asked[q]], p[asked[q]]) for o, p in held_out[q].items()} for q in target}
    best = {q: min(loss[q], key=loss[q].get) for q in target}
    factors, score = choose_factors(y, combine(held_out["whether"][best["whether"]], held_out["when"][best["when"]]))
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    models = {q: train_one(columns, Z[asked[q]], kinds[asked[q]], target[q][asked[q]], best[q][:2], best[q][2]) for q in target}
    return {"columns": columns, "models": models, "best": best, "factors": factors, "inner urgency": score, "loss": loss}


def probabilities(model, X):
    Z, kinds = sp.csr_matrix(model["columns"].transform(X)), kind_of(X)
    return combine(*(chance(model["models"][q], add(model["columns"], Z, kinds, model["best"][q][:2])) for q in ("whether", "when")))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def explain(folds):
    single, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, p, y, t = f.model, f.class_scores, f.y_valid.to_numpy(), f.y_train.to_numpy()
        kinds, there, columns = kind_of(f.X_train), kind_of(f.X_valid), m["columns"]
        Z, V = sp.csr_matrix(columns.transform(f.X_train)), sp.csr_matrix(columns.transform(f.X_valid))
        rows = {"whether": np.ones(len(t), bool), "when": t != "NO"}
        target = {"whether": t != "NO", "when": t == "<30"}
        found = {"chosen": {q: list(map(str, b)) for q, b in m["best"].items()}, "factors": m["factors"],
                 "tried": {q: {str(o): v for o, v in l.items()} for q, l in m["loss"].items()}}

        # Every set of corrected columns in every question, each at the freedom and C with the lowest inner loss for that set.
        best_of = {q: {s: min((o for o in m["loss"][q] if o[0] == s), key=m["loss"][q].get) for s in ("none", *SETS)} for q in rows}
        found["best freedom and C of each set"] = {q: {s: list(o[1:]) for s, o in b.items()} for q, b in best_of.items()}
        answers = {q: {s: chance(train_one(columns, Z[rows[q]], kinds[rows[q]], target[q][rows[q]], o[:2], o[2]), add(columns, V, there, o[:2]))
                       for s, o in b.items()} for q, b in best_of.items()}
        found["ranking by corrected columns: whether / when"] = {
            f"{a} / {b}": ranking(y, combine(answers["whether"][a], answers["when"][b])) for a in answers["whether"] for b in answers["when"]}
        a, b = m["best"]["whether"][0], m["best"]["when"][0]
        found["ROC-AUC <30: chosen, exchanged, uncorrected"] = [ranking(y, combine(answers["whether"][i], answers["when"][j]))["ROC-AUC <30"] for i, j in ((a, b), (b, a), ("none", "none"))]

        # Within destinations: with corrections of both questions, of one of them, and of none.
        for label, i, j in (("both", a, b), ("whether only", a, "none"), ("when only", "none", b), ("none", "none", "none")):
            found[f"within each destination, corrections: {label}"] = within_kinds(y, combine(answers["whether"][i], answers["when"][j]), there)

        # Who is found and who is still missed? All models raise as many alarms as this one.
        before = single.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        plain = combine(answers["whether"]["none"], answers["when"]["none"])
        n, early, first_time = int((f.predicted == "<30").sum()), y == "<30", (f.X_valid["number_inpatient"] == 0).to_numpy()
        home = there == "home"
        alarms = [flagged(q, n) for q in (plain, before, p)]
        found["equally many alarms, recall: no corrections, single model, this model, real <30"] = {
            name: [*(float(a[g & early].mean()) for a in alarms), int((g & early).sum())] for name, g in (
                ("home, no earlier inpatient visit", home & first_time), ("home, earlier inpatient visit", home & ~first_time),
                ("elsewhere, no earlier inpatient visit", ~home & first_time), ("elsewhere, earlier inpatient visit", ~home & ~first_time), ("everybody", home | ~home))}
        found["share really <30 among the alarms: no corrections, single model, this model"] = [float(early[a].mean()) for a in alarms]
        found["home, no earlier inpatient visit: ROC-AUC <30: no corrections, single model, this model"] = [
            roc_auc_score(early[home & first_time], q[home & first_time, 2]) for q in (plain, before, p)]
        q = probabilities(m, f.X_train)
        found["ranking"], found["training"] = ranking(y, p), {**brief(f.y_train, choose(q, m["factors"])), **ranking(t, q)}
        out[f"fold {f.number}"] = found
    return out
