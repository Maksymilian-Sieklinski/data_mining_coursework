"""Forgets when patients return: only the probability of returning is learned, and two cut-offs on it make three classes."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, in_order, make_columns, missed_by_history, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import new_classifier as softmax_classifier

NAME = "logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score"
HYPOTHESIS = """Prediction: the urgency score is lower than that of the three-class model on every fold, but by less than 0.03,
although this model never sees which patients returned within 30 days.
Why: the three-class model mostly sees whether patients return and hardly when. <30 patients then look like more
extreme >30 patients, on one scale of risk, and calling the highest risks <30 is almost as good as learning <30.
Wrong if: the score is not lower on any one fold, or is lower by 0.03 or more. The reason is wrong if the probability of returning
keeps less than half of the three-class model's ability to rank <30 above >30 (pair ROC-AUC minus 0.5)."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4
NAMES = np.array(CLASSES)


def new_classifier():
    return LogisticRegression(C=1.0, max_iter=3000, warm_start=True)


def split(risk, limits):
    return NAMES[(risk >= limits[0]).astype(int) + (risk >= limits[1])]


def choose_limits(y, risk):
    """The two cut-offs with the best urgency score, out of every pair of 200 levels of risk."""
    levels = np.quantile(risk, np.linspace(0, 1, 201))[1:-1]
    above = np.array([[((risk >= t) & (y == c)).sum() for t in levels] for c in CLASSES])    # class, level
    are = np.array([(y == c).sum() for c in CLASSES])
    n = above.sum(axis=0)
    low, high = np.triu_indices(len(levels), k=1)
    f1_no = 2 * (are[0] - above[0, low]) / (are[0] + len(y) - n[low])
    f1_late = 2 * (above[1, low] - above[1, high]) / (are[1] + n[low] - n[high])
    f2_early = 5 * above[2, high] / (4 * are[2] + n[high])
    score = (f1_no + f1_late + f2_early) / 3
    best = score.argmax()
    return (levels[low[best]], levels[high[best]]), score[best]


def fit(X_train, y_train):
    y = y_train.to_numpy()
    back, risk = y != "NO", {C: np.zeros(len(y)) for C in PENALTIES}
    for train, held in inner_splits(X_train, y_train, 3):
        columns, classifier = make_columns(X_train), new_classifier()
        Z, H = columns.fit_transform(X_train.iloc[train]), columns.transform(X_train.iloc[held])
        for C in PENALTIES:
            risk[C][held] = classifier.set_params(C=C).fit(Z, back[train]).predict_proba(H)[:, 1]
    tried = {C: choose_limits(y, r) for C, r in risk.items()}
    C = max(tried, key=lambda c: tried[c][1])
    columns = make_columns(X_train)
    return {"columns": columns, "classifier": new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), back), "C": C,
            "limits": tried[C][0], "tried": {str(c): {"limits": t[0], "urgency": t[1]} for c, t in tried.items()},
            "early share": (y == "<30").sum() / back.sum()}


def risk_of(model, X):
    return model["classifier"].predict_proba(model["columns"].transform(X))[:, 1]


def predict(model, X):
    r, e = risk_of(model, X), model["early share"]
    return split(r, model["limits"]), np.column_stack([1 - r, r * (1 - e), r * e])


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        r = risk_of(m, f.X_valid)
        found = {"chosen C": m["C"], "chosen limits": m["limits"], "tried": m["tried"]}
        both = y != "NO"
        early = y == "<30"
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        full = in_order(softmax_classifier().set_params(C=0.03).fit(Z, f.y_train), V)
        one, three = roc_auc_score(early[both], r[both]), pairs(y, full)["<30 against >30"]
        found["pair ROC-AUC <30 against >30, probability of returning"] = one
        found["pair ROC-AUC <30 against >30, three-class model"] = three
        found["share of that ability kept"] = (one - 0.5) / (three - 0.5)
        found["ROC-AUC <30, three-class model"] = roc_auc_score(early, full[:, 2])

        # Added after the first run: why is so little urgency lost although the timing is lost?
        known = y != ">30"
        found["pair ROC-AUC <30 against NO, probability of returning"] = roc_auc_score(early[known], r[known])
        found["pair ROC-AUC <30 against NO, three-class model"] = pairs(y, full)["<30 against NO"]
        same_number = np.zeros(len(y), dtype=bool)
        same_number[np.argsort(-full[:, 2])[:(f.predicted == "<30").sum()]] = True
        place = f.X_valid["discharge_disposition_id"].to_numpy()
        places = {"home (1, 6)": ["1", "6"], "other care facility (2, 3, 4, 5, 22, 23, 28)": ["2", "3", "4", "5", "22", "23", "28"]}
        found["recall <30, both calling equally many patients <30"] = {"all": [(f.predicted[early] == "<30").mean(), same_number[early].mean()], **{
            k: [(f.predicted[early & np.isin(place, v)] == "<30").mean(), same_number[early & np.isin(place, v)].mean()] for k, v in places.items()}}

        # Observed share of early returns among those who return, by tenth of risk: does timing follow risk?
        tenths = np.array_split(np.argsort(r), 10)
        found["share returning, by tenth of risk"] = [both[t].mean() for t in tenths]
        found["share <30 among returning, by tenth of risk"] = [early[t].sum() / both[t].sum() for t in tenths]

        # Which columns know about timing beyond risk? Learn the timing from one group of columns, given the risk.
        back = (f.y_train != "NO").to_numpy()
        soon = (f.y_train == "<30").to_numpy()
        own = np.log(risk_of(m, f.X_train) / (1 - risk_of(m, f.X_train)))
        theirs = np.log(r / (1 - r))
        source = np.array([n.split("__", 1)[1] for n in m["columns"].get_feature_names_out()], dtype=str)
        groups = {"nothing else": [], "discharge disposition": ["discharge_disposition_id"], "earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"],
                  "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"], "administrative": ["admission_type_id", "admission_source_id", "payer_code", "medical_specialty"],
                  "stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"], "demographics": ["race", "gender", "age", "weight"]}
        found["pair ROC-AUC with risk plus one group"] = {}
        for name, members in groups.items():
            use = np.flatnonzero([any(s == g or s.startswith(g + "_") for g in members) for s in source])
            A = np.column_stack([own, Z[:, use].toarray()])[back]
            timing = LogisticRegression(C=0.03, max_iter=3000).fit(A, soon[back])
            t = timing.predict_proba(np.column_stack([theirs, V[:, use].toarray()]))[:, 1]
            found["pair ROC-AUC with risk plus one group"][name] = roc_auc_score(early[both], t[both])
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)
        q = risk_of(m, f.X_train)
        found["training"] = {**brief(f.y_train, split(q, m["limits"])), "ROC-AUC <30": roc_auc_score(f.y_train == "<30", q)}
        out[f"fold {f.number}"] = found
    return out
