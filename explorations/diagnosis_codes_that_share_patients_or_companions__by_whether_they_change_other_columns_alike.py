"""Codes are placed near each other by their average patient or by the illnesses recorded with them. Do near codes change the meaning of other columns in the same way?"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from common.data import patients_of
from common.folds import SEED
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import DIAGNOSES, one_hot
from explorations.diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike import residual

NAME = "diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike"
MOTIVATED_BY = """`diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike` grouped first diagnoses by their average patient: relatives say nothing about <30 and a little about returning, for the
codes ALONE. It did not look at codes in combination with other columns, where most of the information about when lies (`diag_1` with the destination holds 9.2 thousandths against 3.6 alone), used one profile only and one position only.
Whether relatives agree in combination decides if any grouping can help a model, so it comes before training one."""
MODE = "BROAD"
QUESTION = """For a code together with a value of another column (destination, earlier visits, ...): does the deviation of its relatives, in other patients, tell its own deviation? Is this more so for codes with similar patients, or for
codes with similar companion illnesses, than for neighbours in ICD-9 and for codes dealt to random groups of the same sizes? Is it more so for rare codes, which need to borrow?
Fixed before running: a grouping knows something if its value is above all 40 random deals."""
MEMORY_GB = 8
SPLITS, DEALS = 40, 40


def icd_place(code):
    return {"V": 1000, "E": 2000}.get(code[0], 0) + float(code[1:] if code[0] in "VE" else code)


def profiles(X, listed, base, seen):
    """Two descriptions of every code, without labels. `listed`: rows x 3 code numbers (-1: none or rare)."""
    n_codes = listed.max() + 1
    S = (base - base.mean(0)) / np.maximum(base.std(0), 1e-2)
    patient, H = np.zeros((n_codes, S.shape[1])), np.zeros((len(X), n_codes), np.float32)
    for j in range(3):
        ok = listed[:, j] >= 0
        H[np.flatnonzero(ok), listed[ok, j]] = 1
    patient = H.T @ S / np.maximum(seen, 1)[:, None]
    patient *= (seen / (seen + 20))[:, None]                          # few rows: closer to the average patient
    together = (H.T @ H).astype(float)
    np.fill_diagonal(together, 0)
    expected = np.outer(together.sum(1), together.sum(0)) / together.sum()
    companions = (together - expected) / np.sqrt(np.maximum(expected, 0.5)) / np.sqrt(seen)[:, None]
    out = {}
    for name, P in (("average patient", patient), ("companion illnesses", companions)):
        Z = PCA(min(15, n_codes - 1), random_state=SEED).fit_transform(P)
        out[name] = Z / np.sqrt((Z ** 2).sum(1).mean())
    out["both"] = np.column_stack(list(out.values()))
    return out


def explore(X, y):
    random, y = np.random.default_rng(SEED), y.to_numpy()
    small = len(X) < 20_000
    counts = pd.Series(X[DIAGNOSES].to_numpy().ravel()).value_counts().drop("?")
    names = counts.index[counts >= 20].to_numpy()
    number = {c: i for i, c in enumerate(names)}
    listed = np.column_stack([X[c].map(number).fillna(-1).to_numpy(int) for c in DIAGNOSES])
    seen = np.bincount(listed[listed >= 0], minlength=len(names)).astype(float)
    others = np.column_stack([one_hot(X[c], 50) for c in X if c not in DIAGNOSES]).astype(np.float32)
    codes = np.column_stack([one_hot(X[c], 50) for c in DIAGNOSES]).astype(np.float32)
    P = profiles(X, listed, others, seen)
    places = np.array([icd_place(c) for c in names])
    order = np.argsort(places)
    groupings = {}
    for k in ((5, 10) if small else (20, 60, 150)):
        ranges = np.empty(len(names), int)
        ranges[order] = np.minimum((np.cumsum(seen[order]) - seen[order] / 2) / seen.sum() * k, k - 1).astype(int)
        groupings[f"ICD-9 order, {k}"] = ranges
        for p, Z in P.items():
            groupings[f"{p}, {k}"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z, sample_weight=np.sqrt(seen))
    deals = {g: [random.permutation(v) for _ in range(DEALS)] for g, v in groupings.items()}

    partners = {"none (codes alone)": np.zeros(len(X), int)}
    for c in ("discharge_disposition_id", "admission_type_id", "admission_source_id", "age", "medical_specialty", "payer_code", "insulin", "change", "A1Cresult", "race"):
        partners[c] = pd.factorize(X[c])[0]
    for c in ("number_inpatient", "number_emergency", "number_outpatient"):
        partners[c] = X[c].clip(upper=3).to_numpy(int)
    for c in ("time_in_hospital", "num_medications", "num_procedures", "num_lab_procedures", "number_diagnoses"):
        partners[c] = pd.qcut(X[c], 5, labels=False, duplicates="drop").to_numpy(int)
    patients = pd.factorize(patients_of(X))[0]
    sizes = {"under 200 rows": seen < 200, "200 to 1,000 rows": (seen >= 200) & (seen < 1000), "over 1,000 rows": seen >= 1000}
    returning, out = y != "NO", {"codes": len(names), "rows": len(X)}
    for q, rows, hit in (("when: <30 against >30", returning, y == "<30"), ("whether: returns against NO", np.ones(len(y), bool), returning)):
        t = hit[rows].astype(float)
        spread = ((t - t.mean()) ** 2).sum()
        left = {"alone": residual(others[rows], t), "with codes": residual(np.column_stack([others, codes])[rows], t)}
        L, who, found = listed[rows], patients[rows], {}
        rowed, at = np.repeat(np.arange(len(L)), 3)[L.ravel() >= 0], L.ravel()[L.ravel() >= 0]
        for partner, value in partners.items():
            m = value.max() + 1
            r, cell = left["alone" if partner.startswith("none") else "with codes"][rowed], at * m + value[rows][rowed]
            own, relatives, dealt = [], {g: [] for g in groupings}, {g: [] for g in groupings}
            by_size = {g: {s: [] for s in sizes} for g in groupings}
            for s in range(SPLITS):
                part = random.integers(0, 2, patients.max() + 1)[who][rowed]
                N, R = (np.bincount(part * len(names) * m + cell, w, minlength=2 * len(names) * m).reshape(2, len(names), m) for w in (None, r))
                n, u = N.sum(0), R[0] / np.maximum(N[0], 1)
                own.append(1000 / spread * (n * u * R[1] / np.maximum(N[1], 1)).sum())

                def by_relatives(g):
                    k = g.max() + 1
                    a, b = np.zeros((k, m)), np.zeros((k, m))
                    np.add.at(a, g, R[1])
                    np.add.at(b, g, N[1])
                    return 1000 / spread * (n * u * (a[g] - R[1]) / np.maximum(b[g] - N[1], 1)).sum(1)
                for g, v in groupings.items():
                    e = by_relatives(v)
                    relatives[g].append(e.sum())
                    for z, w in sizes.items():
                        by_size[g][z].append(e[w].sum())
                    dealt[g].append(by_relatives(deals[g][s % DEALS]).sum())
            # Deals are single splits, so their spread holds the noise of a split as well: a cautious comparison for an average over splits.
            found[partner] = {"held by the cell itself": float(np.mean(own)), "held by relatives, then random deals: average, spread, largest": {
                g: [round(float(v), 3) for v in (np.mean(relatives[g]), np.mean(dealt[g]), np.std(dealt[g]), np.max(dealt[g]))] for g in groupings},
                "by size of the code": {g: {z: round(float(np.mean(v)), 3) for z, v in d.items()} for g, d in by_size.items()} if partner in ("none (codes alone)", "discharge_disposition_id") else None}
        out[q] = found
    middle = [g for g in groupings if g.endswith(", 10" if small else ", 60")]
    out["contents: rows, then the most frequent codes"] = {g: [f"{int(seen[v == i].sum())}: " + " ".join(names[v == i][:9]) for i in np.argsort(-np.bincount(v, seen))] for g, v in groupings.items() if g in middle}
    out["share of pairs of codes in one group that are also in one ICD-9 range (rows as weights)"] = {
        g: float(sum((seen[(v == i) & (groupings[middle[0]] == j)].sum()) ** 2 for i in range(v.max() + 1) for j in range(v.max() + 1)) / sum(seen[v == i].sum() ** 2 for i in range(v.max() + 1))) for g, v in groupings.items() if g in middle}
    return out
