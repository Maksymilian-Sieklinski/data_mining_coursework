"""One logistic regression for everybody, plus penalised corrections of every weight for each kind of discharge destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, make_columns, missed_by_history, pairs)

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression without corrections on every fold.
Why: (1) what goes with an early return differs between destinations. At home it is a history of illness; after a nursing facility,
rehabilitation or another hospital, earlier visits say little and many diagnoses point the other way. One weight per column cannot
describe this. (2) The small destinations have too few rows for a model of their own, so they must borrow the common weights and
only correct them.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if corrections for destinations shuffled between patients
give half of the gain or more, or if patients not sent home are not ranked better within their own destination. Reason 2 is wrong if a separate
model for each destination ranks <30 within the destinations other than home as well as the common model with corrections."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 3

KINDS = {"home": ["1"], "home with care": ["6", "8"], "nursing facility": ["3", "4", "24"], "rehabilitation": ["22"],
         "other hospital": ["2", "5", "9", "10", "15", "23", "27", "28", "29", "30"], "died, hospice, unknown or other": []}
PENALTIES = [0.01, 0.03, 0.1]                 # C of the common weights
FREEDOM = [0.0, 0.03, 0.1, 0.3, 1.0]          # C of the corrections, as a share of C of the common weights; 0 = no corrections


def kind_of(X):
    out = np.full(len(X), "died, hospice, unknown or other", dtype=object)
    for k, codes in KINDS.items():
        out[X["discharge_disposition_id"].isin(codes).to_numpy()] = k
    return out


def with_corrections(Z, kinds, freedom):
    """The common columns, and one copy per kind that is zero for all other patients. Multiplying a copy by the root of
    `freedom` divides the penalty on its weights by it: a weight is then the common one plus a correction."""
    Z = sp.csr_matrix(Z)
    if freedom == 0:
        return Z
    copies = [sp.diags((kinds == k).astype(float) * np.sqrt(freedom)) @ Z for k in KINDS]
    return sp.hstack([Z, *copies], format="csr")


def new_classifier(C):
    return LogisticRegression(C=C, max_iter=3000)


def fit(X_train, y_train):
    kinds, held_out = kind_of(X_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        for r in FREEDOM:
            A, B = with_corrections(Z, kinds[train], r), with_corrections(H, kinds[held], r)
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
    return {"columns": columns, "classifier": new_classifier(best[0]).fit(with_corrections(Z, kinds, best[1]), y_train),
            "chosen": best, "factors": tried[best]["factors"], "tried": tried}


def probabilities(model, X):
    return in_order(model["classifier"], with_corrections(model["columns"].transform(X), kind_of(X), model["chosen"][1]))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def ranking(y, p):
    return {"ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]), **pairs(y, p)}


def within_kinds(y, p, kinds):
    """How well are patients ranked against others with the same destination?"""
    out = {}
    for k in KINDS:
        use = kinds == k
        if min((y[use] == c).sum() for c in CLASSES) >= 5:
            out[k] = {"ROC-AUC <30": roc_auc_score(y[use] == "<30", p[use, 2]), "<30 against >30": pairs(y[use], p[use])["<30 against >30"],
                      "real <30": int((y[use] == "<30").sum())}
    return out


def flagged(p, n):
    """The n patients with the largest probability of <30, so that models are compared at equally many alarms."""
    out = np.zeros(len(p), bool)
    out[np.argsort(-p[:, 2])[:n]] = True
    return out


def explain(folds):
    plain_saved, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        kinds, there = kind_of(f.X_train), kind_of(f.X_valid)
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        found = {"chosen C and freedom": m["chosen"], "factors": m["factors"], "tried": {str(k): t for k, t in m["tried"].items()}}
        run = lambda C, r, a=kinds, b=there: in_order(new_classifier(C).fit(with_corrections(Z, a, r), f.y_train), with_corrections(V, b, r))

        # How much freedom is right? All settings on the validation fold, at C = 0.03.
        path = {r: run(0.03, r) for r in FREEDOM}
        found["C = 0.03: ranking by freedom of the corrections"] = {str(r): ranking(y, q) for r, q in path.items()}
        found["C = 0.03: within each destination, by freedom"] = {str(r): within_kinds(y, q, there) for r, q in path.items()}

        # Reason 1: destinations shuffled between patients, for the corrections only. The true codes stay in the common columns.
        random = np.random.default_rng(SEED)
        found["C = 0.03, corrections for shuffled destinations, by freedom"] = {
            str(r): ranking(y, run(0.03, r, random.permutation(kinds), random.permutation(there))) for r in (0.1, 0.3)}

        # Reason 2: a separate model for each destination, each at its own best C on inner splits.
        apart, picked = np.zeros((len(y), 3)), {}
        t = f.y_train.to_numpy()
        for k in KINDS:
            a, b = kinds == k, there == k
            if not b.any() or len(np.unique(t[a])) < 3:
                apart[b] = path[0.0][b]
                continue
            loss = {C: 0.0 for C in (0.001, 0.003, 0.01, 0.03, 0.1)}
            for train, held in inner_splits(f.X_train[a], f.y_train[a], 3):
                for C in loss:
                    c = new_classifier(C).fit(Z[a][train], t[a][train])
                    q = c.predict_proba(Z[a][held])
                    real = np.array([list(c.classes_).index(v) if v in c.classes_ else 0 for v in t[a][held]])
                    loss[C] -= np.log(q[np.arange(len(q)), real] + 1e-15).sum()
            picked[k] = min(loss, key=loss.get)
            apart[b] = in_order(new_classifier(picked[k]).fit(Z[a], t[a]), V[b])
        found["separate models"] = {"chosen C": picked, "ranking": ranking(y, apart), "within each destination": within_kinds(y, apart, there)}

        # Who is found that was missed? Both models raise equally many alarms.
        before = plain_saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        found["ranking"], found["ranking without corrections"] = ranking(y, p), ranking(y, before)
        found["within each destination"], found["within each destination, without corrections"] = within_kinds(y, p, there), within_kinds(y, before, there)
        n, early = int((f.predicted == "<30").sum()), y == "<30"
        new, old = flagged(p, n), flagged(before, n)
        history = f.X_valid["number_inpatient"].to_numpy() == 0
        found["equally many alarms: recall without corrections, with, share of alarms without, with"] = {
            name: [old[g & early].mean(), new[g & early].mean(), old[g].mean(), new[g].mean()]
            for name, g in [*((k, there == k) for k in KINDS if (early & (there == k)).any()), ("no earlier inpatient visit", history), ("everybody", np.ones(len(y), bool))]}
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)

        # The largest corrections of the weights for <30 against >30.
        c, names = m["classifier"], m["columns"].get_feature_names_out()
        if m["chosen"][1] > 0:
            w = c.coef_[list(c.classes_).index("<30")] - c.coef_[list(c.classes_).index(">30")]
            found["largest corrections of <30 against >30"] = {}
            for i, k in enumerate(KINDS):
                part = w[len(names) * (i + 1):len(names) * (i + 2)] * np.sqrt(m["chosen"][1])
                order = np.argsort(-np.abs(part))[:8]
                found["largest corrections of <30 against >30"][k] = {names[j]: [part[j], w[j]] for j in order}
        q = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), **ranking(f.y_train.to_numpy(), q)}
        out[f"fold {f.number}"] = found
    return out
