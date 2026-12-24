"""Does the lack of late returns belong to an empty field, or to a time and place that also shows in drugs, tests and codes?"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    in_order, make_columns, new_classifier)
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import diagnosis_group
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, pattern_of, place_of

NAME = "patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them"
MOTIVATED_BY = """`patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ`: when the payer is filled and the admission source is empty (four patterns,
1,656 rows), only 0.54 to 0.68 of the expected >30 appear, but as many <30 as expected, both at home and after a transfer, and earlier visits are not fewer. That is
what a short follow-up would leave. If it is a period near the end of the data, it must also show in patients whose fields are filled but who were treated in the same period."""
MODE = "FOCUS"
QUESTION = """Drugs, tests and diagnosis codes follow habits that change with time and place. A model learns from them alone who has the group's pattern. Among patients OUTSIDE the group,
do those who look most like it also have too few >30, with <30 unchanged? If yes, the pattern stands for a time or place with short follow-up. If only the group itself
lacks >30, the empty field marks something narrower. The same is asked in the other direction for recorded weight, where >30 is too common."""
MEMORY_GB = 4
HABITS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
          "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin", "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
          "metformin-rosiglitazone", "metformin-pioglitazone", "change", "diabetesMed", "max_glu_serum", "A1Cresult", "num_lab_procedures", "num_medications", "number_diagnoses",
          "diag_1", "diag_2", "diag_3"]
CUTS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1]
# Our note, general knowledge and not from the project files: these ICD-9 codes were introduced in 2005 and 2006.
LATE_CODES = ["V85", "327", "338"]


def explore(X, y):
    t = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    G, place = pattern_of(X), place_of(X)
    has = lambda letter, k: np.array([g[k] == letter for g in G])
    groups = {"payer filled, source empty": has("P", 0) & has("-", 3), "weight recorded": has("W", 4), "payer empty, type empty": has("-", 0) & has("-", 2)}
    # The patient without the habits: diagnoses only as broad groups, no drugs or tests.
    patient = X.drop(columns=[*EMPTY, *[c for c in HABITS if c in X]]).copy()
    patient["illness"] = X["diag_1"].map(diagnosis_group).astype(object)
    habits, P, scores, rankings = X[HABITS], np.zeros((len(X), 3)), {g: np.zeros(len(X)) for g in groups}, {g: [] for g in groups}
    folds = outer_folds(X, y)
    weights = {}
    for train, new in folds:
        for table, targets in ((patient, None), (habits, groups)):
            A, B = table.iloc[train], table.iloc[new]
            columns = make_columns(A)
            Z, V = columns.fit_transform(A), columns.transform(B)
            if targets is None:
                P[new] = in_order(new_classifier().set_params(C=0.03).fit(Z, y.iloc[train]), V)
                continue
            for g, member in targets.items():
                m = LogisticRegression(C=0.03, max_iter=3000).fit(Z, member[train])
                scores[g][new] = m.decision_function(V)
                rankings[g].append(roc_auc_score(member[new], scores[g][new]))
                names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
                order = np.argsort(m.coef_[0])
                weights[g] = {names[i]: float(m.coef_[0][i]) for i in [*order[::-1][:12], *order[:8]]}

    def row(rows):
        O, E = np.array([(t[rows] == c).sum() for c in range(3)]), P[rows].sum(axis=0)
        return {"rows": int(rows.sum()), "observed over expected NO, >30, <30": O / E, "errors": np.sqrt((P[rows] * (1 - P[rows])).sum(axis=0)) / E}

    out = {"can habits of care recognise the group (ROC-AUC, 5 folds)": rankings, "strongest habits (last fold)": weights}
    fold_of = np.zeros(len(X), int)
    for i, (_, new) in enumerate(folds):
        fold_of[new] = i
    for g, member in groups.items():
        s, outside = scores[g], ~member
        edges = np.quantile(s[outside], CUTS)
        found = {"the group itself": row(member)}
        for a, b, lo, hi in zip(CUTS, CUTS[1:], edges, edges[1:]):
            use = outside & (s >= lo) & ((s <= hi) if b == 1 else (s < hi))
            found[f"outside the group, resemblance from {a} to {b}"] = row(use)
        top, low = outside & (s >= edges[-3]), outside & (s < edges[1])
        for where in ("home", "transferred"):
            found[f"outside, top tenth, {where}"] = row(top & (place == where))
        found["outside, top tenth minus lowest fifth, >30 ratio and <30 ratio, by fold"] = [
            (np.array(row(top & (fold_of == i))["observed over expected NO, >30, <30"]) - np.array(row(low & (fold_of == i))["observed over expected NO, >30, <30"]))[1:] for i in range(5)]
        inside = member & (s >= np.median(s[member]))
        found["inside the group, more typical half"], found["inside the group, less typical half"] = row(inside), row(member & ~inside)
        out[g] = found
    late = X[["diag_1", "diag_2", "diag_3"]].isin(LATE_CODES).any(axis=1).to_numpy()
    many = (X["number_diagnoses"] > 9).to_numpy()
    glitazone = {c: (X[c] != "No").to_numpy() for c in ("rosiglitazone", "pioglitazone")}
    a1c = (X["A1Cresult"] != "None").to_numpy()
    out["late codes V85, 327, 338: everybody with one"], out["more than 9 diagnoses: everybody"] = row(late), row(many)
    out["late codes, outside payer filled and source empty"] = row(late & ~groups["payer filled, source empty"])
    out["clues per pattern: rows, per 1000 with late code, per 1000 with more than 9 diagnoses, mean number of diagnoses, share rosiglitazone, pioglitazone, A1C tested, any glucose test"] = {
        g: [int((G == g).sum()), *(1000 * v[G == g].mean() for v in (late, many)), X.loc[G == g, "number_diagnoses"].mean(), *(v[G == g].mean() for v in (*glitazone.values(), a1c)),
            (X.loc[G == g, "max_glu_serum"] != "None").mean()] for g, n in pd.Series(G).value_counts().items() if n >= 200}
    return out
