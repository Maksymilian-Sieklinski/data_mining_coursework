"""Where is information lost or distorted before a model sees it, and would the best model miss it?"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.folds import outer_folds
from common.predictions import load

NAME = "what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models"
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """The user fears that the data are prepared too little, and almost all models share one preprocessing, so they could share its faults. No single fault is known yet, so a list of repairs would be a
guess. Looking first at which values both a simple and the best model predict wrongly shows where something is lost. Testing one repair at once was the alternative, but it would say nothing about the others."""
MODE = "BROAD"
QUESTION = """Which columns and values are predicted wrongly by the plain logistic regression and still by the best joined model; how many rows contradict themselves or are copies; and which repaired
descriptions of a visit add to the two models?
Expected: numbers cut by a straight line and values under 50 rows show errors in the plain model, most of them repaired in the best model; summaries of drugs and care add little to either."""
MEMORY_GB = 6
VISITS = ["number_outpatient", "number_emergency", "number_inpatient"]
DIAGNOSES = ["diag_1", "diag_2", "diag_3"]


def drug_columns(X):
    return [c for c in X if set(X[c].unique()) <= {"No", "Steady", "Up", "Down"} and c not in ("diabetesMed", "change")]


def contradictions(X):
    drugs = X[drug_columns(X)]
    moved, taken = drugs.isin(["Up", "Down"]).any(axis=1), (drugs != "No").sum(axis=1)
    filled = (X[DIAGNOSES] != "?").sum(axis=1)
    age = X["age"].str.extract(r"(\d+)")[0].astype(int)
    return pd.DataFrame({
        "change is 'No' but a dose went up or down": (X["change"] == "No") & moved,
        "change is 'Ch' but no dose went up or down": (X["change"] == "Ch") & ~moved,
        "change is 'Ch', no dose moved, under two drugs": (X["change"] == "Ch") & ~moved & (taken < 2),
        "no diabetes medicine but a drug is given": (X["diabetesMed"] == "No") & (taken > 0),
        "diabetes medicine but no drug is given": (X["diabetesMed"] == "Yes") & (taken == 0),
        "more diabetes drugs than medicines": taken > X["num_medications"],
        "more diagnoses filled in than counted": filled > X["number_diagnoses"],
        "at least three counted but fewer filled in": (X["number_diagnoses"] >= 3) & (filled < 3),
        "same code twice among the three diagnoses": ((X.diag_1 == X.diag_2) | ((X.diag_1 == X.diag_3) | (X.diag_2 == X.diag_3)) & (X.diag_3 != "?")),
        "child specialty, 20 years or older": X["medical_specialty"].str.startswith("Pediatrics") & (age >= 20),
        "newborn admission, 10 years or older": (X["admission_type_id"] == "4") & (age >= 10),
        "gender unknown": X["gender"] == "Unknown/Invalid",
        "one laboratory test only": X["num_lab_procedures"] == 1,
        "still a patient (discharge 30 or 9 or 12)": X["discharge_disposition_id"].isin(["30", "9", "12"]),
        "died": X["discharge_disposition_id"].isin(["11", "19", "20", "21"]),
        "hospice": X["discharge_disposition_id"].isin(["13", "14"])})


def repairs(X):
    drugs = X[drug_columns(X)]
    pills = drugs.drop(columns="insulin")
    taken, up, down = (drugs != "No").sum(axis=1), (drugs == "Up").sum(axis=1), (drugs == "Down").sum(axis=1)
    insulin, other = X["insulin"] != "No", (pills != "No").any(axis=1)
    age = X["age"].str.extract(r"(\d+)")[0].astype(float) + 5
    days, meds, tests, done = X["time_in_hospital"], X["num_medications"], X["num_lab_procedures"], X["num_procedures"]
    total, high, changed = X[VISITS].sum(axis=1), X["A1Cresult"] == ">8", X["change"] == "Ch"
    frame = lambda **k: pd.DataFrame(k).astype(float)
    return {
        "counts as logarithms": np.log1p(X[[*VISITS, "num_medications", "num_lab_procedures", "time_in_hospital"]].astype(float)),
        "special values (one test, 9 diagnoses, more than 9)": frame(a=tests == 1, b=X.number_diagnoses == 9, c=X.number_diagnoses > 9),
        "earlier visits together": frame(total=np.log1p(total), any=total > 0, kinds=(X[VISITS] > 0).sum(axis=1), out=X.number_outpatient > 0,
                                         emergency=X.number_emergency > 0, inside=X.number_inpatient > 0, share=X.number_inpatient / total.clip(lower=1)),
        "care per day and per diagnosis": frame(a=np.log(meds / days), b=np.log(tests / days), c=done / days, d=np.log(meds / X.number_diagnoses), e=np.log(tests / meds)),
        "drugs together": frame(taken=taken, up=up, down=down, moved=(up + down) > 0, only_insulin=insulin & ~other, both=insulin & other,
                                only_pills=other & ~insulin, none=taken == 0, two_pills=(pills != "No").sum(axis=1) >= 2),
        "blood tests with treatment": frame(a=(X.A1Cresult != "None") & changed, b=(X.A1Cresult != "None") & ~changed, c=high & changed, d=high & ~changed,
                                            e=(X.max_glu_serum != "None") & changed, f=high & insulin, g=high & ~insulin, h=high & (taken == 0),
                                            i=(X.A1Cresult == "None") & (X.max_glu_serum == "None")),
        "age as a number": frame(age=age, square=(age - 65) ** 2),
        "contradictions": contradictions(X).astype(float)}


def values_as_columns(X, columns, least):
    e = OneHotEncoder(min_frequency=least, handle_unknown="infrequent_if_exist")
    return lambda train: (e.fit(X[columns].iloc[train].astype(str)), e.transform(X[columns].astype(str)).tocsr())[1]


def explore(X, y):
    label = y.to_numpy()
    back, soon, part = label != "NO", label == "<30", np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    folds = range(part.max() + 1)
    odds = {}
    for n, u in zip(("plain", "best"), USES):
        p = np.maximum(load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float), 1e-6)
        odds[n] = np.column_stack([np.log((p[:, 1] + p[:, 2]) / p[:, 0]), np.log(p[:, 2] / p[:, 1])])
    asked = {"whether": (np.ones(len(X), bool), back), "when": (back, soon)}

    def predict(base, extra, q, penalties=(0.001, 0.01, 0.1)):
        """Held-out chance from the base model's log-odds plus extra columns. The penalty is chosen on the other folds."""
        use, target = asked[q]
        p = np.zeros(len(X))
        for k in folds:
            Z = StandardScaler().fit(odds[base][part != k]).transform(odds[base]) * 10    # hardly penalised
            if extra is not None:
                E = extra(np.flatnonzero(part != k)) if callable(extra) else StandardScaler().fit(extra[part != k]).transform(extra)
                Z = hstack([csr_matrix(Z), csr_matrix(E)]).tocsr() if callable(extra) else np.hstack([Z, E])
            train, best = (part != k) & use, penalties[0]
            if extra is not None:
                losses = {C: 0.0 for C in penalties}
                inner = [j for j in folds if j != k][:2]
                for C in penalties:
                    for j in inner:
                        t, h = train & (part != j), train & (part == j)
                        m = LogisticRegression(C=C, max_iter=2000).fit(Z[t], target[t])
                        losses[C] += log_loss(target[h], m.predict_proba(Z[h])[:, 1])
                best = min(losses, key=losses.get)
            p[part == k] = LogisticRegression(C=best, max_iter=2000).fit(Z[train], target[train]).predict_proba(Z[part == k])[:, 1]
        return p

    start = {b: {q: predict(b, None, q) for q in asked} for b in odds}

    # 1. Structure of the table
    flags, out = contradictions(X), {"rows": len(X)}
    out["copies"] = {"rows whose 47 columns equal another row": int(X.duplicated(keep=False).sum())}
    same = pd.DataFrame({"content": pd.util.hash_pandas_object(X, index=False).to_numpy(), "y": label})
    twins = same[same.content.duplicated(keep=False)].groupby("content").y.agg(["size", "nunique"])
    out["copies"]["groups, and groups with different classes"] = [len(twins), int((twins["nunique"] > 1).sum())]

    def errors(rows):
        """Observed minus expected returns / early returns, in standard errors and per 100 rows, for both models."""
        found = {"rows": int(rows.sum())}
        for b in start:
            for q, (use, target) in asked.items():
                r = rows & use
                if r.sum():
                    p, t = start[b][q][r], target[r]
                    found[f"{b}, {q}: per 100, standard errors"] = [round(100 * float((t - p).mean()), 2), round(float((t - p).sum() / np.sqrt((p * (1 - p)).sum())), 2)]
        return found

    out["contradictions and special rows"] = {c: errors(flags[c].to_numpy()) for c in flags}
    out["extreme values, over 4 standard deviations"] = {}
    for c in X.select_dtypes("number"):
        z = (X[c] - X[c].mean()) / X[c].std()
        out["extreme values, over 4 standard deviations"][c] = {"largest": float(z.max()), "skewness": float(X[c].skew()), **errors((z > 4).to_numpy())}

    # 2. Errors that are systematic within a value: sum of squared standard errors over the values, minus their number.
    def excess(values, b, q, choose=None):
        use, target = asked[q]
        keep = use if choose is None else use & choose
        p = start[b][q][keep]
        g = pd.DataFrame({"v": values[keep], "d": target[keep] - p, "s": p * (1 - p)}).groupby("v").sum()
        return [float((g.d ** 2 / g.s).sum() - len(g)), len(g), float(((g.d ** 2 / g.s).sum() - len(g)) / np.sqrt(2 * len(g)))]

    out["errors by value: excess, values, standard errors"], out["errors by value under 50 rows"] = {}, {}
    for c in X:
        v = X[c].astype(str).to_numpy()
        n = pd.Series(v).map(pd.Series(v).value_counts()).to_numpy()
        if n.min() < len(X):
            out["errors by value: excess, values, standard errors"][c] = {f"{b}, {q}": excess(v, b, q) for b in odds for q in asked}
        if n.min() < 50:
            out["errors by value under 50 rows"][c] = {"rows": int((n < 50).sum()), **{f"{b}, {q}": excess(v, b, q, n < 50) for b in odds for q in asked}}
    # How large is the excess when nothing is wrong? Classes drawn from the predictions, first diagnosis and number of medicines.
    random = np.random.default_rng(0)
    p = start["plain"]["whether"]
    check = []
    for _ in range(10):
        d, v = (random.random(len(p)) < p) - p, X["diag_1"].to_numpy()
        g = pd.DataFrame({"v": v, "d": d, "s": p * (1 - p)}).groupby("v").sum()
        check.append(float((g.d ** 2 / g.s).sum() - len(g)))
    out["excess of diag_1 if the predictions were true: mean, deviation"] = [float(np.mean(check)), float(np.std(check))]

    # 3. What repaired descriptions add
    candidates = repairs(X)
    everything = pd.concat([v.add_prefix(k) for k, v in candidates.items()], axis=1)
    small = [c for c in X if c not in DIAGNOSES and X[c].dtype == object and X[c].value_counts().min() < 50 and X[c].nunique() > 1]
    numbers = list(X.select_dtypes("number"))
    shuffled = np.arange(len(X))
    for k in folds:
        shuffled[part == k] = random.permutation(shuffled[part == k])
    candidates = {k: v.to_numpy(float) for k, v in candidates.items()}
    candidates.update({"one column for each value of the numbers": values_as_columns(X, numbers, 50),
                       "values from 10 rows up, without diagnoses": values_as_columns(X, small, 10),
                       "values from 10 rows up, diagnoses": values_as_columns(X, DIAGNOSES, 10),
                       "all summaries together": everything.to_numpy(float),
                       "all summaries of a random patient (control)": everything.to_numpy(float)[shuffled]})
    out["added: log loss gained x 100,000 and ROC-AUC x 10,000 by fold"] = {}
    for name, extra in candidates.items():
        found = {}
        for b in odds:
            new = {q: predict(b, extra, q) for q in asked}
            for q, (use, target) in asked.items():
                rows = [use & (part == k) for k in folds]
                g = [log_loss(target[r], start[b][q][r]) - log_loss(target[r], new[q][r]) for r in rows]
                a = [roc_auc_score(target[r], new[q][r]) - roc_auc_score(target[r], start[b][q][r]) for r in rows]
                found[f"{b}, {q}"] = {"log loss": [round(1e5 * float(np.mean(g)), 1), (1e5 * np.array(g)).round(1).tolist()],
                                      "ROC-AUC": [round(1e4 * float(np.mean(a)), 1), (1e4 * np.array(a)).round(1).tolist()]}
            early = {"old": start[b]["whether"] * start[b]["when"], "new": new["whether"] * new["when"]}
            a = [roc_auc_score(soon[part == k], early["new"][part == k]) - roc_auc_score(soon[part == k], early["old"][part == k]) for k in folds]
            found[f"{b}, ROC-AUC of <30"] = [round(1e4 * float(np.mean(a)), 1), (1e4 * np.array(a)).round(1).tolist()]
        out["added: log loss gained x 100,000 and ROC-AUC x 10,000 by fold"][name] = found
    return out
