"""A quarter of all <30 patients went home and had no earlier inpatient visit, and hardly any model finds them. Can they be found?"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import inner_splits, outer_folds
from common.predictions import load
from common.scores import urgency_score
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import diagnosis_group

NAME = "early_returns_of_patients_sent_home_without_earlier_inpatient_visit__by_own_models_and_cost_of_more_alarms"
QUESTION = """Patients sent home (code 1) without an earlier inpatient visit are a quarter of all <30 patients, and the models of this direction find
about 1% of them. (1) Is the signal hidden by the other patients, so that a model trained only on this group ranks them better, or one with products of columns?
(2) Would more patients help? (3) How high is the risk of the most suspicious of them, and what would calling them <30 do to the urgency score, compared
with the same number of extra alarms among transferred patients without an earlier inpatient visit?"""
USES = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 4
STRENGTHS = [0.001, 0.003, 0.01, 0.03, 0.1]


def coarse(X):
    """Few levels per column, for products: groups of diagnoses, ranges of numbers, and the more common administrative values."""
    out = {"age": X["age"], "payer": X["payer_code"], "specialty": X["medical_specialty"], "type": X["admission_type_id"], "source": X["admission_source_id"],
           "race": X["race"], "gender": X["gender"], "insulin": X["insulin"], "a1c": X["A1Cresult"], "medicine": X["diabetesMed"], "change": X["change"]}
    out.update({c: X[c].map(diagnosis_group) for c in ("diag_1", "diag_2", "diag_3")})
    for c, edges in (("time_in_hospital", [2, 4, 7]), ("num_medications", [8, 15, 22]), ("num_lab_procedures", [30, 45, 60]), ("num_procedures", [0, 2]),
                     ("number_diagnoses", [5, 8]), ("number_emergency", [0]), ("number_outpatient", [0])):
        out[c] = pd.Series(np.digitize(X[c], edges, right=True).astype(str), index=X.index)
    return pd.get_dummies(pd.DataFrame(out)).astype(float)


def explore(X, y):
    t = y.to_numpy()
    soon, back = t == "<30", t != "NO"
    first = (X["number_inpatient"] == 0).to_numpy()
    home, moved = (X["discharge_disposition_id"].isin(c).to_numpy() for c in (["1"], ["2", "3", "4", "5", "22", "23", "24", "28"]))
    group, other = home & first, moved & first
    B = sp.csr_matrix(coarse(X).to_numpy())
    owner = [c.rsplit("_", 1)[0] for c in coarse(X).columns]
    saved, plain = load(USES[0]), load(USES[1])
    rows_out = {}
    for number, (train, held) in enumerate(outer_folds(X, y), 1):
        a, b = train[group[train]], held[group[held]]
        folds = inner_splits(X.iloc[a], y.iloc[a], 3)
        columns = make_columns(X)
        Z = sp.csr_matrix(columns.fit_transform(X.iloc[a]))
        V = sp.csr_matrix(columns.transform(X.iloc[b]))
        together = np.asarray((B[a].T @ B[a]).todense())
        limit = min(300, len(a) // 20)
        pairs = [(i, j) for i in range(B.shape[1]) for j in range(i + 1, B.shape[1]) if owner[i] != owner[j] and limit <= together[i, j] <= len(a) - limit]
        P = B[:, [i for i, _ in pairs]].multiply(B[:, [j for _, j in pairs]]).tocsr()
        found = {"training rows and <30": [len(a), int(soon[a].sum())], "validation rows and <30": [len(b), int(soon[b].sum())], "products": len(pairs)}

        def own(M, W, target, r=None):
            """Penalty by inner log loss; ROC-AUC on the validation rows of this group."""
            loss = {}
            for C in STRENGTHS:
                loss[C] = 0
                for i, j in folds:
                    q = LogisticRegression(C=C, max_iter=2000).fit(M[i], target[a][i]).predict_proba(M[j])[:, 1]
                    loss[C] -= np.log(np.where(target[a][j], q, 1 - q) + 1e-15).sum()
            C = min(loss, key=loss.get)
            m = LogisticRegression(C=C, max_iter=2000).fit(M, target[a])
            q = m.predict_proba(W)[:, 1]
            return C, q, float(roc_auc_score(target[a], m.predict_proba(M)[:, 1]))

        scores, notes = {}, {}
        scores["two-question model with corrections and products"] = saved.reindex(X.index[b])["score <30"].to_numpy()
        scores["plain logistic regression, all patients"] = plain.reindex(X.index[b])["score <30"].to_numpy()
        for name, M, W, target in (("own model, <30", Z, V, soon), ("own model, returning", Z, V, back),
                                   ("own model with products, <30", sp.hstack([Z, 0.3 * P[a]]).tocsr(), sp.hstack([V, 0.3 * P[b]]).tocsr(), soon)):
            C, scores[name], training = own(M, W, target)
            notes[name] = [C, training]
        found["own models: C, ROC-AUC in training"] = notes
        r = back[b]
        found["ROC-AUC: <30 against rest, <30 against >30"] = {n: [float(roc_auc_score(soon[b], s)), float(roc_auc_score(soon[b][r], s[r]))] for n, s in scores.items()}
        # Fewer patients of this group, at the penalty chosen on all of them.
        C, part = notes["own model, <30"][0], inner_splits(X.iloc[a], y.iloc[a], 8)
        found["own model, <30, ROC-AUC with 1/4 and 1/2 of its patients"] = [float(roc_auc_score(soon[b], LogisticRegression(C=C, max_iter=2000).fit(
            Z[i], soon[a][i]).predict_proba(V)[:, 1])) for k in (2, 4) for i in [np.concatenate([part[g][1] for g in range(k)])]]

        # How high does the risk get, and what would more alarms do?
        old = saved.reindex(X.index[held])
        s, real = old["score <30"].to_numpy(), t[held]
        guess = old["predicted"].to_numpy()
        found["urgency score as saved"] = float(urgency_score(real, guess))
        found["share <30 by tenth of risk"] = {}
        found["change of urgency when the next n patients by risk are also called <30, their share <30"] = {}
        for name, g in (("home, first time", group[held]), ("transferred, first time", other[held])):
            order = np.flatnonzero(g)[np.argsort(-s[g])]
            found["share <30 by tenth of risk"][name] = [float((real[q] == "<30").mean()) for q in np.array_split(order, 10)]
            rest = order[guess[order] != "<30"]
            for n in (100, 200, 400, 800):
                extra = guess.copy()
                extra[rest[:n]] = "<30"
                found["change of urgency when the next n patients by risk are also called <30, their share <30"][f"{name}, {n}"] = [
                    float(urgency_score(real, extra)) - found["urgency score as saved"], float((real[rest[:n]] == "<30").mean()), len(rest)]
        found["recall as saved: home first time, transferred first time"] = [float((guess[g & (real == "<30")] == "<30").mean()) for g in (group[held], other[held])]
        rows_out[f"fold {number}"] = found
    rows_out["share of all <30 patients, share of all patients"] = [float((group & soon).sum() / soon.sum()), float(group.mean())]
    return rows_out
