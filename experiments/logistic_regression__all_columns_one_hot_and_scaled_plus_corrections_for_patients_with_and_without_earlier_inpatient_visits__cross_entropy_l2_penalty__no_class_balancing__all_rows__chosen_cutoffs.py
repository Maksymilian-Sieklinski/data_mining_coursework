"""One logistic regression for everybody, plus penalised corrections of every weight for patients with and without earlier inpatient visits."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, make_columns, missed_by_history, pairs)

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_patients_with_and_without_earlier_inpatient_visits__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression without corrections on every fold.
Why: (1) the weights really differ between patients with and without earlier inpatient visits: inside each group a model trained on it alone ranked <30
better than one trained on equally many random patients. (2) Two separate models gained nothing overall because each lost the other group's
rows, which cost about as much as the own weights gave. Common weights with penalised corrections keep all rows and still let weights differ.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if corrections for groups shuffled between patients give half of
the gain or more (at C = 0.03, average of freedom 0.1 and 0.3). Reason 2 is wrong if the separate models rank <30 as well or better on any fold.
Where we expect no gain: patients sent home without earlier visits, <30 against >30, because the columns hold hardly any information there."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 3

PENALTIES = [0.01, 0.03, 0.1]                 # C of the common weights
FREEDOM = [0.0, 0.03, 0.1, 0.3, 1.0]          # C of the corrections, as a share of C of the common weights; 0 = no corrections


def has_visits(X):
    return (X["number_inpatient"] > 0).to_numpy().astype(int)


def with_corrections(Z, group, freedom, only=None):
    """The common columns, and one copy per group that is zero for the other group. Multiplying a copy by the root of `freedom`
    divides the penalty on its weights by it: a weight is then the common one plus a correction. `only`: columns that get corrections."""
    Z = sp.csr_matrix(Z)
    if freedom == 0:
        return Z
    part = Z if only is None else Z[:, only]
    return sp.hstack([Z, *(sp.diags((group == g).astype(float) * np.sqrt(freedom)) @ part for g in (0, 1))], format="csr")


def new_classifier(C):
    return LogisticRegression(C=C, max_iter=3000)


def fit(X_train, y_train):
    group, held_out = has_visits(X_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        for r in FREEDOM:
            A, B = with_corrections(Z, group[train], r), with_corrections(H, group[held], r)
            classifier = new_classifier(PENALTIES[0]).set_params(warm_start=True)
            for C in PENALTIES:    # from strong to weak penalty, each starting at the previous solution
                classifier.set_params(C=C).fit(A, y_train.iloc[train])
                held_out.setdefault((C, r), np.zeros((len(X_train), 3)))[held] = in_order(classifier, B)
    tried = {}
    for k, p in held_out.items():
        factors, score = choose_factors(y_train, p)
        tried[k] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y_train, p), "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = make_columns(X_train)
    Z = columns.fit_transform(X_train)
    return {"columns": columns, "classifier": new_classifier(best[0]).fit(with_corrections(Z, group, best[1]), y_train),
            "chosen": best, "factors": tried[best]["factors"], "tried": tried}


def probabilities(model, X):
    return in_order(model["classifier"], with_corrections(model["columns"].transform(X), has_visits(X), model["chosen"][1]))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def ranks(y, p):
    return {"ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]), **pairs(y, p)}


def by_cell(y, p, group, home):
    """Ranking of <30 inside each group, and inside each group split by whether the patient went home."""
    cells = {"none": group == 0, "some": group == 1, "none, home": (group == 0) & home, "none, elsewhere": (group == 0) & ~home,
             "some, home": (group == 1) & home, "some, elsewhere": (group == 1) & ~home}
    return {k: [roc_auc_score(y[r] == "<30", p[r, 2]), pairs(y[r], p[r])["<30 against >30"]] for k, r in cells.items()}


def explain(folds):
    plain, apart, out = load(COMPARE_TO[0]), load(COMPARE_TO[1]), {}
    for f in folds:
        m, p, y = f.model, f.class_scores.astype(float), f.y_valid.to_numpy()
        group, there, home = has_visits(f.X_train), has_visits(f.X_valid), (f.X_valid["discharge_disposition_id"] == "1").to_numpy()
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        found = {"chosen C and freedom": m["chosen"], "factors": m["factors"],
                 "inner urgency and ROC-AUC <30": {str(k): [t["urgency"], t["ROC-AUC <30"]] for k, t in m["tried"].items()}}

        def run(r, a=group, b=there, only=None):
            return in_order(new_classifier(0.03).fit(with_corrections(Z, a, r, only), f.y_train), with_corrections(V, b, r, only))

        path = {r: run(r) for r in FREEDOM}
        found["C = 0.03: ranking by freedom of the corrections"] = {str(r): ranks(y, q) for r, q in path.items()}
        # Reason 1: groups shuffled between patients, for the corrections only.
        random = np.random.default_rng(SEED)
        a, b = random.permutation(group), random.permutation(there)
        found["C = 0.03: shuffled groups, by freedom"] = {str(r): ranks(y, run(r, a, b)) for r in (0.1, 0.3)}
        # Which columns need corrections? Only these get them, at freedom 0.3.
        names = m["columns"].get_feature_names_out()
        parts = {"discharge destination": ["discharge_disposition_id"], "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"], "age": ["age"]}
        source = np.array([n.split("__", 1)[1] for n in names])
        found["C = 0.03, freedom 0.3: corrections for some columns only"] = {
            k: ranks(y, run(0.3, only=np.flatnonzero([any(n == c or n.startswith(c + "_") for c in cs) for n in source]))) for k, cs in parts.items()}

        scores = {"corrections": p, "common weights": plain.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy(float),
                  "separate models": apart.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy(float)}
        found["ranking"] = {k: ranks(y, q) for k, q in scores.items()}
        found["ROC-AUC <30, and <30 against >30, by group"] = {k: by_cell(y, q, there, home) for k, q in scores.items()}
        # Who is found? All models call equally many patients <30.
        n, early = int((f.predicted == "<30").sum()), y == "<30"
        found["equally many alarms: recall and share called, none and some"] = {}
        for k, q in scores.items():
            called = np.zeros(len(y), bool)
            called[np.argsort(-q[:, 2])[:n]] = True
            found["equally many alarms: recall and share called, none and some"][k] = [
                float(v) for g in (0, 1) for v in (called[early & (there == g)].mean(), called[there == g].mean())]
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)
        if m["chosen"][1] > 0:
            c, k = m["classifier"], len(names)
            w = c.coef_[list(c.classes_).index("<30")]
            difference = (w[k:2 * k] - w[2 * k:]) * np.sqrt(m["chosen"][1])
            order = np.argsort(-np.abs(difference))[:15]
            found["largest corrections of <30: weight without earlier visits minus with"] = {names[j]: float(difference[j]) for j in order}
        q = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), **ranks(f.y_train.to_numpy(), q)}
        out[f"fold {f.number}"] = found
    return out
