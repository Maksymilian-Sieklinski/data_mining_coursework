"""Why are <30 patients ranked worse the older they are: another mix of patients, weaker signals, or a model that serves the old badly?"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns

NAME = "ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models"
MOTIVATED_BY = """errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race: ROC-AUC of <30 falls step by step from 0.79 below 30 years to 0.62 above 90, while the share of <30 hardly changes with age and the chances are right
in every age group. So a low base rate cannot be the reason. The main alternative, explaining the gaps in recall first, was put second because the fall in ranking is the largest and most regular difference found."""
MODE = "FOCUS"
QUESTION = """Four reasons, each with a check fixed before the run. The slope is the change of ROC-AUC of <30 per ten years, a straight line through the 8 age groups, calculated on each fold.
(1) The model knows it: chances of old patients lie closer together. Wrong if the ROC-AUC that the chances themselves expect has less than 70% of the real slope.
(2) Another mix: the old differ in earlier inpatient visits, destination and way of recording. Wrong if giving every age group the same mix of these leaves more than half of the slope.
(3) Weaker signals: the same facts separate <30 from others less among the old, above all earlier visits. Wrong if the separation by earlier visits is not smaller at 70 to 100 than below 50 on all 5 folds.
(4) A model that serves the old badly, because it is trained on everybody. Wrong if a logistic regression trained only on patients of 70 and older gains less than 0.005 ROC-AUC on them over the same model trained on all.
Expected: 1 and 3 hold, 2 explains a part, 4 fails."""
MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 5
T = 2.776    # 95% interval from 5 folds: t distribution with 4 degrees of freedom
PENALTIES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]    # the first run ended at 0.1, its winner was at the edge, so 0.3 and 1 were added
FAMILIES = {"earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"], "discharge destination": ["discharge_disposition_id"],
            "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"], "way of recording": ["payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight"],
            "age, sex and race": ["age", "gender", "race"]}


def interval(values):
    v = np.asarray(values, float)
    half = T * v.std(ddof=1) / np.sqrt(len(v))
    return {"average": v.mean(), "low": v.mean() - half, "high": v.mean() + half, "folds": v.tolist()}


def weighted_auc(score, positive, negative):
    """Chance that a row drawn by the weights `positive` scores higher than one drawn by `negative`. Ties count half."""
    level, where = np.unique(score, return_inverse=True)
    p, n = np.bincount(where, positive, len(level)), np.bincount(where, negative, len(level))
    return float((p * (np.cumsum(n) - n / 2)).sum() / (p.sum() * n.sum()))


def ages(X):
    return X["age"].str.extract(r"\[(\d+)-")[0].astype(int).to_numpy()


def cells(X):
    """Earlier inpatient visits, kind of destination and way of recording, as one number per row for each of three finer and finer divisions."""
    visits = np.digitize(X["number_inpatient"].astype(int), [1, 2, 4])
    d = X["discharge_disposition_id"].astype(str)
    place = np.select([d == "1", d.isin(["6", "8"]), d.isin(["11", "13", "14", "19", "20", "21"]), d.isin(["18", "25", "26"])], [0, 1, 2, 3], 4)
    way = 2 * (X["payer_code"] == "?").to_numpy().astype(int) + (X["medical_specialty"] == "?").to_numpy()
    return {"earlier inpatient visits": visits, "and destination": visits * 5 + place, "and way of recording": (visits * 5 + place) * 4 + way}, place


def slope(values):
    return float(np.polyfit(np.arange(len(values)), values, 1)[0])


def model(X, y, wanted):
    """Logistic regression for <30 against all others. The penalty is chosen by the log loss on inner splits, only on the rows it is made for."""
    loss = np.zeros(len(PENALTIES))
    for a, b in inner_splits(X, y, 3):
        columns = make_columns(X)
        Z, H = columns.fit_transform(X.iloc[a]), columns.transform(X.iloc[b])
        early, judged = (y.iloc[b] == "<30").to_numpy(), wanted[b]
        m = LogisticRegression(max_iter=3000, warm_start=True)
        for i, C in enumerate(PENALTIES):
            p = m.set_params(C=C).fit(Z, y.iloc[a] == "<30").predict_proba(H)[:, 1]
            loss[i] -= np.log(np.where(early, p, 1 - p))[judged].sum()
    C = PENALTIES[int(loss.argmin())]
    columns = make_columns(X)
    m = LogisticRegression(max_iter=3000, C=C).fit(columns.fit_transform(X), y == "<30")
    return columns, m, C


def explore(X, y):
    t = load(MODEL).loc[X.index]
    early, chance, fold = (y == "<30").to_numpy(), t["score <30"].to_numpy(float), t["fold"].to_numpy()
    low, folds = ages(X), np.unique(fold)
    band = np.digitize(low, [30, 40, 50, 60, 70, 80, 90])
    names, (mixes, place) = ["0-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"], cells(X)
    wide = {"0-50": low < 50, "50-70": (low >= 50) & (low < 70), "70-100": low >= 70}
    out = {}

    # Reasons 1 and 2: the slope as it is, as the chances expect it, without the dead and dying, and with one mix for all ages.
    versions = {"as it is": (early * 1.0, ~early * 1.0), "expected by the chances": (chance, 1 - chance),
                "without patients who died or went to hospice": (early * (place != 2) * 1.0, ~early * (place != 2) * 1.0)}
    covered = {}
    for name, cell in mixes.items():
        size = np.zeros((8, cell.max() + 1))
        np.add.at(size, (band, cell), 1)
        both = size.min(axis=0) >= 5    # cells that every age group has; the others are left out for all ages
        w = np.where(both[cell], size.sum(0)[cell] / size[band, cell] / size.sum(0)[both].sum() * size.sum(1)[band], 0.0)
        versions["same mix of " + name] = (early * w, ~early * w)
        versions["rows of shared cells, own mix, " + name] = (early * both[cell] * 1.0, ~early * both[cell] * 1.0)
        covered[name] = {"share of rows in shared cells": float(both[cell].mean()), "largest weight": float(w.max())}
    out["cells"] = covered
    for name, (p, n) in versions.items():
        by = np.array([[weighted_auc(chance[r], p[r], n[r]) for b in range(8) for r in [(fold == f) & (band == b)]] for f in folds])
        out[name] = {"ROC-AUC by age": dict(zip(names, by.mean(0).tolist())), "slope per ten years": interval([slope(v) for v in by])}

    # Reason 3: share of <30 by earlier inpatient visits, and what every family of columns says, for three wide age groups.
    visits = mixes["earlier inpatient visits"]
    out["share of <30 and rows by earlier inpatient visits"] = {n: {v: [float(early[r].mean()), int(r.sum())] for i, v in enumerate(["0", "1", "2-3", "4+"]) for r in [w & (visits == i)]} for n, w in wide.items()}
    out["the same among patients sent home"] = {n: {v: [float(early[r].mean()), int(r.sum())] for i, v in enumerate(["0", "1", "2-3", "4+"]) for r in [w & (visits == i) & (place == 0)]} for n, w in wide.items()}
    parts = {n: {f: [] for f in [*FAMILIES, "drugs, tests and stay", "all"]} for n in wide}
    spread = {n: {f: [] for f in parts[n]} for n in wide}
    single = {n: {c: [] for c in ("number_inpatient", "discharge destination")} for n in wide}
    gains, chosen, scores = {n: [] for n in wide}, {n: [] for n in ("all", *wide)}, {n: [] for n in wide}
    for f in folds:
        a, b = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        Xa, ya, Xb = X.iloc[a], y.iloc[a], X.iloc[b]
        columns, m, C = model(Xa, ya, np.ones(len(a), bool))
        chosen["all"].append(C)
        Z = columns.transform(Xb)
        titles = [c.split("__", 1)[1] for c in columns.get_feature_names_out()]
        numbers = columns.transformers_[0][2]
        texts = columns.transformers_[1][2]
        source = [t_ if t_ in numbers else max((c for c in texts if t_.startswith(c + "_")), key=len) for t_ in titles]
        family = np.array([next((k for k, cs in FAMILIES.items() if s in cs), "drugs, tests and stay") for s in source])
        said = {k: np.asarray(Z[:, family == k] @ m.coef_[0][family == k]).ravel() for k in spread["0-50"] if k != "all"}
        said["all"] = np.asarray(Z @ m.coef_[0]).ravel()
        rate = {v: g.mean() for v, g in (ya == "<30").groupby(Xa["discharge_disposition_id"].astype(str))}
        by_place = np.array([rate.get(v, early[a].mean()) for v in Xb["discharge_disposition_id"].astype(str)])
        for n, w in wide.items():
            r, e = w[b], early[b]
            for k, s in said.items():
                parts[n][k].append(s[r & e].mean() - s[r & ~e].mean())
                spread[n][k].append(s[r].std())
            for k, s in (("number_inpatient", Xb["number_inpatient"].to_numpy(float)), ("discharge destination", by_place)):
                single[n][k].append(weighted_auc(s[r], e[r] * 1.0, ~e[r] * 1.0))
            # Reason 4: a model of their own.
            own_rows = w[a]
            own_columns, own, C = model(Xa[own_rows], ya[own_rows], np.ones(own_rows.sum(), bool))
            chosen[n].append(C)
            s = own.decision_function(own_columns.transform(Xb[r]))
            common = weighted_auc(said["all"][r], e[r] * 1.0, ~e[r] * 1.0)
            alone = weighted_auc(s, e[r] * 1.0, ~e[r] * 1.0)
            mean = weighted_auc((said["all"][r] + s) / 2, e[r] * 1.0, ~e[r] * 1.0)
            scores[n].append([common, alone, mean, weighted_auc(chance[b][r], e[r] * 1.0, ~e[r] * 1.0)])
    out["separation of <30 from others in log-odds by family"] = {n: {k: interval(v) for k, v in p.items()} for n, p in parts.items()}
    out["spread of log-odds by family"] = {n: {k: float(np.mean(v)) for k, v in p.items()} for n, p in spread.items()}
    out["separation at 70 to 100 minus below 50"] = {k: interval(np.subtract(parts["70-100"][k], parts["0-50"][k])) for k in parts["0-50"]}
    out["ROC-AUC of one column"] = {n: {k: interval(v) for k, v in p.items()} for n, p in single.items()}
    out["own models"] = {n: {"ROC-AUC: common, own, average of the two, candidate": np.mean(v, 0).tolist(), "own minus common": interval([s[1] - s[0] for s in v]),
                             "average of the two minus common": interval([s[2] - s[0] for s in v])} for n, v in scores.items()}
    out["chosen C"] = chosen
    return out
