"""Predict the discharge destination from the other columns. Do patients whose destination was unlikely return differently?"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import cross_entropy, in_order, make_columns, pairs

NAME = "surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model"
MOTIVATED_BY = """Corrections of every weight for each kind of destination raise ROC-AUC of <30 by 0.007, so the destination changes what other columns mean.
Before building a readmission model on the surprise, it is cheaper to see whether the destination can be predicted at all, from which columns, and
whether anything is left for the surprise to explain once a finished model has used the same columns and the destination itself."""
MODE = "BROAD"
QUESTION = """(1) How well can the kind of destination be predicted from the other columns, and is that the patient (medical columns) or the hospital
(administrative columns)? (2) Within one destination, do patients for whom it was unlikely return more, or earlier, than the plain logistic regression
expects? (3) Which description of the fit adds most to that model's scores: the surprise with one weight, the surprise with a weight for each destination,
the probabilities of all destinations, or both combined? How does this compare with the full corrections, and with a surprise shuffled among patients with the same destination?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 4

DESTINATIONS = {"home": ["1"], "home with care": ["6", "8"], "nursing facility": ["3", "4", "24"], "rehabilitation": ["22"],
                "other hospital": ["2", "5", "9", "10", "15", "23", "27", "28", "29", "30"], "hospice": ["13", "14"], "died": ["11", "19", "20", "21"],
                "left against advice": ["7"], "unknown or outpatient": []}
KINDS = list(DESTINATIONS)
ADMINISTRATIVE = ["payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight"]
STRENGTHS = [0.01, 0.03, 0.1, 0.3]


def destination_of(X):
    """Position in KINDS of the destination of every patient."""
    out = np.full(len(X), len(KINDS) - 1)
    for i, codes in enumerate(DESTINATIONS.values()):
        out[X["discharge_disposition_id"].isin(codes).to_numpy()] = i
    return out


def log_chances(X_from, X_to, C, keep):
    """Logarithm of the probability of every destination for the rows of X_to, from a model of the rows of X_from."""
    columns = make_columns(X_from[keep])
    m = LogisticRegression(C=C, max_iter=3000).fit(columns.fit_transform(X_from[keep]), destination_of(X_from))
    out = np.full((len(X_to), len(KINDS)), np.log(1e-6))
    out[:, m.classes_] = np.log(np.maximum(m.predict_proba(columns.transform(X_to[keep])), 1e-6))
    return out


def surprise(L, d):
    return -L[np.arange(len(L)), d]


def explore(X, y):
    t, d, folds, out = y.to_numpy(), destination_of(X), outer_folds(X, y), {}
    everything = [c for c in X if c != "discharge_disposition_id"]
    sets = {"all": everything, "medical": [c for c in everything if c not in ADMINISTRATIVE], "administrative": ADMINISTRATIVE}
    fold = np.zeros(len(X), int)
    for i, (_, b) in enumerate(folds):
        fold[b] = i

    # 1. Held-out chances of every destination; the penalty is the one with the best held-out log loss for all columns.
    def held_out(keep, C):
        L = np.zeros((len(X), len(KINDS)))
        for a, b in folds:
            L[b] = log_chances(X.iloc[a], X.iloc[b], C, keep)
        return L
    tried = {C: held_out(everything, C) for C in STRENGTHS}
    out["log loss of the destination by C"] = {str(C): surprise(L, d).mean() for C, L in tried.items()}
    C = min(tried, key=lambda c: surprise(tried[c], d).mean())
    chances = {"all": tried[C], "medical": held_out(sets["medical"], C), "administrative": held_out(sets["administrative"], C)}
    share = np.bincount(d, minlength=len(KINDS)) / len(d)
    out["log loss of the destination using only its share"] = -(share * np.log(share)).sum()
    out["predicting the destination"] = {s: {"log loss": surprise(L, d).mean(), "accuracy": (L.argmax(1) == d).mean(),
        "ROC-AUC of each destination": {k: roc_auc_score(d == i, L[:, i]) for i, k in enumerate(KINDS)}} for s, L in chances.items()}
    out["average surprise, by destination"] = {k: surprise(chances["all"], d)[d == i].mean() for i, k in enumerate(KINDS)}
    s_all = surprise(chances["all"], d)
    out["correlation of surprise from all columns, within a destination, with surprise from"] = {
        k: {s: np.corrcoef(s_all[d == i], surprise(chances[s], d)[d == i])[0, 1] for s in ("medical", "administrative")} for i, k in enumerate(KINDS)}

    # 2. Outcomes from fitting to surprising patients, against what the plain model expects.
    plain, corrected = (load(n).reindex(X.index)[[f"score {c}" for c in CLASSES]].to_numpy().astype(float) for n in USES)
    first = (X["number_inpatient"] == 0).to_numpy()
    groups = {k: d == i for i, k in enumerate(KINDS)}
    groups["home, no earlier inpatient visit"], groups["home, earlier inpatient visit"] = groups["home"] & first, groups["home"] & ~first
    out["real and expected shares of >30 and <30, by fifth of surprise (from fitting to surprising)"] = {}
    for s, L in chances.items():
        table = out["real and expected shares of >30 and <30, by fifth of surprise (from fitting to surprising)"][s] = {}
        for k, g in groups.items():
            fifth = pd.qcut(pd.Series(surprise(L, d)[g]).rank(method="first"), 5, labels=False).to_numpy()
            table[k] = [{"rows": int((fifth == q).sum()), "surprise": surprise(L, d)[g][fifth == q].mean(),
                         "real >30, <30": [(t[g][fifth == q] == c).mean() for c in (">30", "<30")],
                         "expected >30, <30": [plain[g][fifth == q][:, j].mean() for j in (1, 2)]} for q in range(5)]

    # 3. New columns next to the log-odds of the finished model, trained on four folds and scored on the fifth.
    D = np.eye(len(KINDS))[d]
    odds = lambda p: np.log(p[:, 1:] + 1e-6) - np.log(p[:, :1] + 1e-6)
    random = np.random.default_rng(SEED)

    def shuffled(v):
        v = v.copy()
        for f in range(5):
            for i in range(len(KINDS)):
                rows = np.flatnonzero((d == i) & (fold == f))
                v[rows] = v[random.permutation(rows)]
        return v
    by_destination = lambda V: np.hstack([V * D[:, [i]] for i in range(len(KINDS))])
    L, s = chances["all"], s_all[:, None]
    added = {"nothing": np.zeros((len(X), 0)), "surprise": s, "surprise, one weight for each destination": by_destination(s),
             "shuffled surprise, one weight for each destination": by_destination(shuffled(s)), "chances": L, "chances and surprise": np.hstack([L, s]),
             "chances and surprise for each destination": np.hstack([L, by_destination(s)]),
             "chances with weights for each destination": by_destination(L),
             "shuffled chances with weights for each destination": by_destination(shuffled(L)),
             "chances from medical columns, weights for each destination": by_destination(chances["medical"]),
             "chances from administrative columns, weights for each destination": by_destination(chances["administrative"]),
             "log-odds of the model with corrections": odds(corrected)}
    results, keep = {}, {}
    for name, V in added.items():
        for reference, p in (("plain", plain), ("corrected", corrected)):
            if reference == "corrected" and name not in ("nothing", "surprise, one weight for each destination", "chances with weights for each destination"):
                continue
            W, q = np.hstack([odds(p), D, V]), np.zeros((len(X), 3))
            for a, b in folds:
                m, sd = W[a].mean(0), W[a].std(0) + 1e-9
                q[b] = in_order(LogisticRegression(C=0.1, max_iter=3000).fit((W[a] - m) / sd, t[a]), (W[b] - m) / sd)
            keep[reference, name] = q
            results[f"{reference} model + {name}"] = {
                "ROC-AUC <30, each fold": [roc_auc_score(t[b] == "<30", q[b, 2]) for _, b in folds],
                "ROC-AUC NO, each fold": [roc_auc_score(t[b] == "NO", q[b, 0]) for _, b in folds],
                "<30 against >30, each fold": [pairs(t[b], q[b])["<30 against >30"] for _, b in folds],
                "log loss, each fold": [cross_entropy(t[b], q[b]) for _, b in folds],
                "ROC-AUC <30 within": {k: np.mean([roc_auc_score(t[b][g[b]] == "<30", q[b][g[b], 2]) for _, b in folds])
                                       for k, g in groups.items() if min((t[b][g[b]] == "<30").sum() for _, b in folds) >= 5}}
    out["what new columns add to a finished model"] = results

    # The weight of the surprise within each destination, next to the finished model, in units of one step of the logarithm.
    out["weight of surprise for >30 and <30 against NO, by destination and fold"] = {}
    for i, k in enumerate(KINDS):
        g, found = d == i, []
        for a, _ in folds:
            r = a[g[a]]
            if len(np.unique(t[r])) == 3:
                m = LogisticRegression(C=1.0, max_iter=3000).fit(np.hstack([odds(plain)[r], s[r]]), t[r])
                w = {c: m.coef_[j, -1] for j, c in enumerate(m.classes_)}
                found.append([w[">30"] - w["NO"], w["<30"] - w["NO"]])
        out["weight of surprise for >30 and <30 against NO, by destination and fold"][k] = found
    return out
