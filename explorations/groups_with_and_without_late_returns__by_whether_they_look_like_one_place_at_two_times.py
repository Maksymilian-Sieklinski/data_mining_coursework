"""Is the group without late returns a place of which we also see earlier, complete years?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    in_order, make_columns, new_classifier)
from explorations.patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them import HABITS, LATE_CODES
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import diagnosis_group
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY, pattern_of

NAME = "groups_with_and_without_late_returns__by_whether_they_look_like_one_place_at_two_times"
MOTIVATED_BY = """`patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them`: a glucose serum test was done for 51% to 93% of the patients with payer filled
and source empty, who lack late returns, for about half of those with payer and source both empty, who do not lack them, and for about 1% or less when payer, type and source are filled. A place that first left the payer empty,
then recorded it, and then stopped being followed would look like this."""
MODE = "FOCUS"
QUESTION = """(1) Do habits of care tell the two groups with an empty source apart worse than they tell either from the rest? (2) Does the glucose test, which is not an administrative field, mark the same
place elsewhere: do patients with a test, a filled payer and a FILLED source also lack >30, and those with a test and an empty payer not? (3) Do codes that came into use late, a sign of time and
not of place, go with fewer >30 but not fewer <30 in the rest of the data? Expected: yes to all three. No to (2) would tie the effect to the empty source itself."""
MEMORY_GB = 3


def explore(X, y):
    t = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    G = pattern_of(X)
    payer, source, weight = (np.array([g[k] != "-" for g in G]) for k in (0, 3, 4))
    groups = {"payer filled, source empty": payer & ~source, "payer empty, source empty": ~payer & ~source, "payer filled, source filled": payer & source, "payer empty, source filled": ~payer & source}
    habits = [c for c in HABITS if c in X]
    patient = X.drop(columns=[*EMPTY, *habits]).copy()
    patient["illness"] = X["diag_1"].map(diagnosis_group).astype(object)
    P = np.zeros((len(X), 3))
    for train, new in outer_folds(X, y):
        columns = make_columns(patient)
        P[new] = in_order(new_classifier().set_params(C=0.03).fit(columns.fit_transform(patient.iloc[train]), y.iloc[train]), columns.transform(patient.iloc[new]))

    def row(rows):
        if rows.sum() < 30:
            return {"rows": int(rows.sum())}
        O, E = np.array([(t[rows] == c).sum() for c in range(3)]), P[rows].sum(axis=0)
        return {"rows": int(rows.sum()), "observed over expected NO, >30, <30": O / E, "errors": np.sqrt((P[rows] * (1 - P[rows])).sum(axis=0)) / E}

    # 1: how well can habits tell two groups apart? Equal numbers of rows, so that pairs are comparable.
    apart, rng = {}, np.random.default_rng(0)
    size = min(1600, *(int(v.sum()) for v in groups.values()))
    for without in (False, True):
        table = X[[c for c in habits if not (without and c == "max_glu_serum")]]
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(groups[g]), size, replace=False) for g in (a, b)]))
                A, target, s = table.iloc[rows], groups[a][rows], np.zeros(len(rows))
                for train, new in inner_splits(A, y.iloc[rows], 5):
                    columns = make_columns(A)
                    m = LogisticRegression(C=0.1, max_iter=3000).fit(columns.fit_transform(A.iloc[train]), target[train])
                    s[new] = m.decision_function(columns.transform(A.iloc[new]))
                apart.setdefault("without the glucose test" if without else "all habits", {})[f"{a} | {b}"] = roc_auc_score(target, s)
    out = {"habits tell two groups apart (ROC-AUC)": apart}

    # 2: the glucose test as a marker that is not an administrative field.
    tested = (X["max_glu_serum"] != "None").to_numpy()
    out["glucose test by group"] = {f"{g}, {'tested' if k else 'not tested'}": row(v & (tested == k)) for g, v in groups.items() for k in (True, False)}
    out["share tested"] = {g: tested[v].mean() for g, v in groups.items()}
    earlier = X["number_inpatient"].to_numpy()
    out["mean earlier inpatient visits, tested"] = {g: [float(earlier[v & tested].mean()), float(earlier[v & tested].std() / np.sqrt((v & tested).sum()))] for g, v in groups.items()}
    # 3: a sign of time that is not a field of the record.
    late = X[["diag_1", "diag_2", "diag_3"]].isin(LATE_CODES).any(axis=1).to_numpy()
    out["late codes by group"] = {g: row(v & late) for g, v in groups.items()}
    for c in LATE_CODES:
        out[f"code {c}"] = row(X[["diag_1", "diag_2", "diag_3"]].eq(c).any(axis=1).to_numpy())
    # Similar codes that were in use all the time: if these lack >30 too, the reason is the illness and not the time.
    for name, codes in (("obesity 278", ["278"]), ("sleep and general symptoms 780", ["780"]), ("other V codes", [f"V{k}" for k in range(1, 85)])):
        out[f"comparison, {name}, without a late code"] = row(X[["diag_1", "diag_2", "diag_3"]].isin(codes).any(axis=1).to_numpy() & ~late)
    return out
