"""Within each kind of discharge destination, what goes with returning, what goes with returning early, and does it look planned?"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common.folds import outer_folds

NAME = "effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination"
QUESTION = """The effect of a long stay and of many diagnoses on <30 changes sign between destinations. (1) Does the change sit in whether
patients return or in when? (2) Is it real within a destination once the other columns are held fixed, or only a different mix
of patients? (3) Do early returns after rehabilitation look like planned care: do they follow diagnoses that need rehabilitation
(stroke, fracture, joint replacement) rather than signs of illness, do they depend on how the visit was recorded (a stand-in for the
hospital), and are there enough rehabilitation stays in the file, by patients with an earlier inpatient visit, to be those returns?"""
MEMORY_GB = 4

KINDS = {"home": ["1"], "home with care": ["6", "8"], "nursing facility": ["3", "4", "24"], "rehabilitation": ["22"],
         "other hospital": ["2", "5", "9", "10", "15", "23", "27", "28", "29", "30"]}


def diagnosis_group(code):
    """Usual chapters of ICD-9, with stroke, heart failure, fracture and rehabilitation care apart."""
    if code == "?":
        return "missing"
    if code[0] == "V":
        return "rehabilitation care (V57)" if code.startswith("V57") else "other V"
    if code[0] == "E":
        return "other"
    n = float(code)
    for name, low, high in (("diabetes", 250, 251), ("heart failure", 428, 429), ("stroke", 430, 439), ("fracture or injury", 800, 1000),
                            ("bones and joints", 710, 740), ("circulation", 390, 460), ("lungs", 460, 520), ("digestion", 520, 580),
                            ("kidney and urinary", 580, 630), ("cancer", 140, 240), ("infection", 1, 140), ("mental", 290, 320),
                            ("symptoms", 780, 800), ("skin", 680, 710)):
        if low <= n < high:
            return name
    return "other"


def describe(X):
    """Few, readable columns. Numbers are standardised over all rows, so slopes are comparable between destinations."""
    N = pd.DataFrame({
        "earlier inpatient visits (log)": np.log1p(X["number_inpatient"]), "earlier emergency visits (log)": np.log1p(X["number_emergency"]),
        "earlier outpatient visits (log)": np.log1p(X["number_outpatient"]), "days in hospital": X["time_in_hospital"],
        "number of diagnoses": X["number_diagnoses"], "medications": X["num_medications"], "procedures": X["num_procedures"],
        "lab tests": X["num_lab_procedures"], "age": X["age"].str.extract(r"(\d+)")[0].astype(float)}).astype(float)
    N = (N - N.mean()) / N.std()
    B = pd.DataFrame({
        "admitted as emergency": X["admission_type_id"] == "1", "planned admission (elective)": X["admission_type_id"] == "3",
        "came from another facility": X["admission_source_id"].isin(["4", "5", "6", "10", "22", "25"]),
        "insulin changed": X["insulin"].isin(["Up", "Down"]), "payer not recorded": X["payer_code"] == "?",
        "specialty not recorded": X["medical_specialty"] == "?"}).astype(float)
    return pd.concat([N, B], axis=1)


def slope(A, t, alone):
    """Weights and standard errors of an (almost) unpenalised logistic regression; `alone` fits each column separately."""
    A = np.asarray(A, float)
    if t.sum() < 5 or (~t).sum() < 5:    # only happens in a quick check
        return np.zeros(A.shape[1]), np.ones(A.shape[1])
    if alone:
        both = [slope(A[:, [j]], t, False) for j in range(A.shape[1])]
        return np.concatenate([b[0] for b in both]), np.concatenate([b[1] for b in both])
    m = LogisticRegression(C=100, max_iter=5000).fit(A, t)
    p = m.predict_proba(A)[:, 1]
    D = np.column_stack([np.ones(len(A)), A])
    cov = np.linalg.inv((D * (p * (1 - p))[:, None]).T @ D + np.diag([0] + [0.01] * A.shape[1]))
    return m.coef_[0], np.sqrt(np.diag(cov))[1:]


def share(mask, hit):
    return [float(hit[mask].mean()) if mask.any() else None, int(mask.sum())]


def explore(X, y):
    y = y.to_numpy()
    back, soon = y != "NO", y == "<30"
    D, G = describe(X), X["diag_1"].map(diagnosis_group).to_numpy()
    place = np.full(len(X), "other or unknown", dtype=object)
    for k, codes in KINDS.items():
        place[X["discharge_disposition_id"].isin(codes).to_numpy()] = k
    part = np.zeros(len(X), dtype=int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    out = {"kinds: share returning, share <30 among returning, share <30, rows": {
        k: [*share(place == k, back)[:1], *share((place == k) & back, soon)[:1], *share(place == k, soon)] for k in [*KINDS, "other or unknown"]}}

    groups = pd.get_dummies(pd.Series(G)).astype(float)
    groups = groups.loc[:, groups.sum() >= min(1500, len(X) // 60)].drop(columns=["other"])
    full = np.column_stack([D, groups])
    questions = {"whether": (np.ones(len(y), bool), back), "when": (back, soon), "<30 against rest": (np.ones(len(y), bool), soon)}
    for q, (rows, target) in questions.items():
        table = {}
        for k in KINDS:
            use = rows & (place == k)
            a, ea = slope(D[use], target[use], True)
            b, eb = slope(full[use], target[use], False)
            signs = np.array([slope(D[use & (part == g)], target[use & (part == g)], True)[0] for g in range(5)])
            for j, c in enumerate(D):
                table.setdefault(c, {})[k] = {"alone": a[j], "error": ea[j], "folds of 5 above 0": int((signs[:, j] > 0).sum()),
                                              "others fixed": b[j], "error fixed": eb[j]}
        for c, row in table.items():    # do the five slopes differ more than their errors allow? 4 degrees of freedom, 95% limit 9.5
            for name, err in (("alone", "error"), ("others fixed", "error fixed")):
                v, e = np.array([row[k][name] for k in KINDS]), np.array([row[k][err] for k in KINDS])
                mean = (v / e ** 2).sum() / (1 / e ** 2).sum()
                row[f"disagreement between destinations, {name}"] = float((((v - mean) / e) ** 2).sum())
        out[f"slopes, {q}"] = table

    out["by first diagnosis: share returning, share <30 among returning, returning rows"] = {
        g: {k: [share((place == k) & (G == g), back)[0], *share((place == k) & (G == g) & back, soon)] for k in KINDS} for g in np.unique(G) if (G == g).sum() >= 200}

    recorded = np.where(X["payer_code"] == "?", "payer missing", "payer known") + np.where(X["medical_specialty"] == "?", ", specialty missing", ", specialty known").astype(object)
    out["by what was recorded: share returning, share <30 among returning, returning rows"] = {
        g: {k: [share((place == k) & (recorded == g), back)[0], *share((place == k) & (recorded == g) & back, soon)] for k in KINDS} for g in np.unique(recorded)}
    stay = X["time_in_hospital"].to_numpy()
    out["by days in hospital: share returning, share <30 among returning, returning rows"] = {
        n: {k: [share((place == k) & s, back)[0], *share((place == k) & s & back, soon)] for k in KINDS}
        for n, s in (("1-2", stay <= 2), ("3-4", (stay >= 3) & (stay <= 4)), ("5-7", (stay >= 5) & (stay <= 7)), ("8-14", stay >= 8))}

    # Rehabilitation stays as visits of their own. No visit is linked to another: only counts are compared.
    rehab = (G == "rehabilitation care (V57)") | (X["medical_specialty"] == "PhysicalMedicineandRehabilitation").to_numpy()
    earlier = (X["number_inpatient"] >= 1).to_numpy()
    out["visits that are themselves rehabilitation stays"] = {
        "rows": int(rehab.sum()), "with first diagnosis V57": int((G == "rehabilitation care (V57)").sum()),
        "share with an earlier inpatient visit, these and all others": [float(earlier[rehab].mean()), float(earlier[~rehab].mean())],
        "admission type": X["admission_type_id"][rehab].value_counts().head(5).to_dict(),
        "admission source": X["admission_source_id"][rehab].value_counts().head(5).to_dict(),
        "second diagnosis": pd.Series(X["diag_2"][rehab].map(diagnosis_group)).value_counts().head(8).to_dict(),
        "what was recorded": pd.Series(recorded[rehab]).value_counts().to_dict(),
        "discharged to": pd.Series(place[rehab]).value_counts().to_dict(),
        "median days, these and all others": [float(np.median(stay[rehab])), float(np.median(stay[~rehab]))],
        "early returns after discharge to rehabilitation, for comparison": int((soon & (place == "rehabilitation")).sum()),
        "what was recorded, visits discharged to rehabilitation": pd.Series(recorded[place == "rehabilitation"]).value_counts().to_dict()}
    return out
