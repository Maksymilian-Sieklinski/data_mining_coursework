"""Which diagnosis codes say something the other columns do not, how few are they, and which codes behave alike?"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from common.data import patients_of
from common.folds import SEED
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import CHAPTERS, DIAGNOSES, SECTIONS, group, one_hot

NAME = "diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike"
QUESTION = """Codes add a little to the other columns, but ICD-9 sections did not help the logistic regression, because codes of a section have
unrelated weights. (1) Is the information of the codes held by a few of them or spread over hundreds? (2) Which are they, and what kind of
stay do they describe? (3) Are codes alike when their patients are alike (planned or not, procedures, age, specialty, stay), rather than when
they stand close in ICD-9? (4) Does a first diagnosis say more once we know where the patient is discharged to, and at which destinations?"""
MEMORY_GB = 6
REPEATS = 30
KINDS = {"1": "home", "6": "home with care", "8": "home with care", "3": "nursing facility", "4": "nursing facility", "24": "nursing facility",
         "22": "rehabilitation", "2": "another short-term hospital", "5": "other inpatient care", "9": "other inpatient care",
         "10": "other inpatient care", "15": "other inpatient care", "23": "other inpatient care", "27": "other inpatient care",
         "28": "other inpatient care", "29": "other inpatient care", "30": "other inpatient care"}


def residual(B, t):
    """What is left of the outcome after a linear regression on all other columns."""
    D = np.column_stack([np.ones(len(B), np.float32), B]).astype(np.float64)
    w = np.linalg.solve(D.T @ D + 1e-3 * np.eye(D.shape[1]), D.T @ t)
    return t - D @ w


def cross(groups, r, part, a, b):
    """Rows, and mean residual in two separate parts of the patients, for every group of rows."""
    G = pd.DataFrame({"g": groups, "r": r, "p": part})
    T = G.groupby(["g", "p"], observed=True)["r"].agg(["mean", "size"]).unstack("p")
    n = T["size"].fillna(0).sum(axis=1)
    return n, T["mean"].get(a, pd.Series(0.0, T.index)).fillna(0), T["mean"].get(b, pd.Series(0.0, T.index)).fillna(0)


def held(groups, r, part, a=0, b=1):
    """Sum over groups of rows x (mean in one part) x (mean in the other): chance has no common sign in two separate parts, so noise
    cancels on average, however rare a group is."""
    n, u, v = cross(groups, r, part, a, b)
    return float((n * u * v).sum())


def explore(X, y):
    random = np.random.default_rng(SEED)
    y = y.to_numpy()
    least = 20 if len(X) < 20_000 else 50
    base = np.column_stack([one_hot(X[c], least) for c in X if c not in DIAGNOSES]).astype(np.float32)
    patients = pd.factorize(patients_of(X))[0]
    kind = X["discharge_disposition_id"].map(KINDS).fillna("died, hospice, unknown or other").to_numpy()

    # Groups of codes made without labels: k-means on the average patient of each code (first diagnosis only), after PCA.
    first, S = X["diag_1"].to_numpy(), (base - base.mean(0)) / np.maximum(base.std(0), 1e-3)
    counts = pd.Series(first).value_counts()
    common = counts.index[counts >= least]
    profile = np.stack([S[first == c].mean(axis=0) for c in common])
    profile = PCA(min(15, len(common) - 1), random_state=SEED).fit_transform(profile)
    n_groups = min(len({group(c, SECTIONS) for c in common}), len(common) // 2)
    alike = dict(zip(common, KMeans(n_groups, n_init=20, random_state=SEED).fit_predict(profile, sample_weight=np.sqrt(counts[common])).astype(str)))
    names = {"ICD-9 sections": {c: group(c, SECTIONS) for c in common}, "ICD-9 chapters": {c: group(c, CHAPTERS) for c in common}, "alike in their average patient": alike}
    names["the most frequent medical specialty"] = {c: X["medical_specialty"][(first == c) & (X["medical_specialty"] != "?").to_numpy()].mode().iloc[0] for c in common}

    out = {"rows": len(X), "first diagnoses with enough rows": len(common), "groups made by k-means": n_groups}
    returning = y != "NO"
    for q, rows, hit in (("<30 against the rest", np.ones(len(y), bool), y == "<30"), ("<30 against >30", returning, y == "<30"), ("returns against NO", np.ones(len(y), bool), returning)):
        t = hit[rows].astype(float)
        r, spread = residual(base[rows], t), ((t - t.mean()) ** 2).sum()
        A, who, k = X[rows], patients[rows], kind[rows]
        found = {}

        def repeated(f, repeats=REPEATS):
            values = [f(random.integers(0, 3, patients.max() + 1)[who]) for _ in range(repeats)]
            return [float(np.mean(values)), float(np.std(values))]
        thousand = 1000 / spread
        # (1) all codes, and only those that looked strongest in a third part of the patients.
        for c in DIAGNOSES:
            g = A[c].to_numpy()
            found[f"{c}: share of variation held, in thousandths: average and spread over splits"] = repeated(lambda p: thousand * held(g, r, p))

            def strongest(p, m):
                T = pd.DataFrame({"g": g, "r": r})[p == 2].groupby("g")["r"].agg(["mean", "size"])
                top = (T["mean"].abs() * np.sqrt(T["size"])).nlargest(m).index
                keep = np.isin(g, top)
                return thousand * held(g[keep], r[keep], p[keep])
            found[f"{c}: held by the 5, 10, 20, 50 and 100 codes that were strongest in other patients"] = [repeated(lambda p, m=m: strongest(p, m), 15)[0] for m in (5, 10, 20, 50, 100)]
        # (2) the strongest codes over all rows, with what kind of stay they describe.
        for c in DIAGNOSES[:2]:
            T = pd.DataFrame({"g": A[c].to_numpy(), "r": r, "t": t, "elective": (A["admission_type_id"] == "3").to_numpy(float),
                              "procedures": A["num_procedures"].to_numpy(float), "days": A["time_in_hospital"].to_numpy(float),
                              "earlier inpatient": (A["number_inpatient"] > 0).to_numpy(float)}).groupby("g").agg(
                rows=("t", "size"), observed=("t", "mean"), beyond=("r", "mean"), elective=("elective", "mean"), procedures=("procedures", "mean"),
                days=("days", "mean"), earlier=("earlier inpatient", "mean"))
            T["errors away"] = T["beyond"] * np.sqrt(T["rows"]) / r.std()
            T = T[T["rows"] >= least]
            found[f"{c}: codes tested, and how many are more than 3 and 4 errors away"] = [len(T), int((T["errors away"].abs() > 3).sum()), int((T["errors away"].abs() > 4).sum())]
            found[f"{c}: strongest codes"] = T.loc[T["errors away"].abs().nlargest(20).index].round(4).to_dict("index")
        # (3) is a code like its relatives? Rows x mean of the code in one part x mean of its relatives in the other part.
        g = A["diag_1"].to_numpy()
        use = np.isin(g, common)

        def relatives(p, table, among=None):
            n, u, v = cross(g[use], r[use], p[use], 0, 1)
            place = n.index.map(table)
            weight, total = n.groupby(place).transform("sum") - n, (n * v).groupby(place).transform("sum") - n * v
            ok = weight > 0
            return float(thousand * (n[ok] * u[ok] * total[ok] / weight[ok]).sum())
        for name, table in names.items():
            found[f"{name}: groups; held by groups; held by relatives without the code itself"] = [
                len(set(table.values())), repeated(lambda p: thousand * held(pd.Series(g[use]).map(table).to_numpy(), r[use], p[use])), repeated(lambda p: relatives(p, table))]
        dealt = []
        for _ in range(20):
            values = list(names["ICD-9 sections"].values())
            table = dict(zip(common, random.permutation(values)))
            dealt.append([repeated(lambda p: thousand * held(pd.Series(g[use]).map(table).to_numpy(), r[use], p[use]), 3)[0], repeated(lambda p: relatives(p, table), 3)[0]])
        found["codes dealt at random to the sections: held by groups; by relatives: average and spread over 20 deals"] = [np.mean(dealt, 0).tolist(), np.std(dealt, 0).tolist()]
        # (4) the same first diagnosis, separately for each destination.
        found["diag_1 by kind of destination: held"] = repeated(lambda p: thousand * held(g + " at " + k.astype(str), r, p))
        found["diag_1 within each kind of destination: rows, held as a share of the variation there (thousandths)"] = {
            d: [int((k == d).sum()), repeated(lambda p, m=(k == d): 1000 * held(g[m], r[m] - r[m].mean(), p[m]) / max(((t[m] - t[m].mean()) ** 2).sum(), 1e-9))] for d in np.unique(k)}
        # The same code at two destinations: is its deviation the same?
        for d in ("home with care", "nursing facility", "rehabilitation", "another short-term hospital"):
            a, b = k == "home", k == d
            T = pd.concat([pd.Series(r[m] - r[m].mean()).groupby(g[m]).agg(["mean", "size"]) for m in (a, b)], axis=1, keys=["a", "b"]).dropna()
            w = T["b"]["size"]
            found[f"agreement of codes at home with codes at {d}, weighted by rows there"] = float(np.cov(T["a"]["mean"], T["b"]["mean"], aweights=w)[0, 1] / np.sqrt(np.cov(T["a"]["mean"], aweights=w) * np.cov(T["b"]["mean"], aweights=w))) if len(T) > 5 else None
        cells = pd.DataFrame({"cell": g + " at " + k.astype(str), "r": r, "t": t}).groupby("cell").agg(rows=("t", "size"), observed=("t", "mean"), beyond=("r", "mean"))
        cells = cells[cells["rows"] >= least]
        cells["errors away"] = cells["beyond"] * np.sqrt(cells["rows"]) / r.std()
        found["cells tested, more than 4 errors away"] = [len(cells), int((cells["errors away"].abs() > 4).sum())]
        found["strongest cells"] = cells.loc[cells["errors away"].abs().nlargest(25).index].round(4).to_dict("index")
        out[q] = found
    out["codes that k-means put together (codes with 300 rows or more)"] = [
        " ".join(c for c in common if alike[c] == g and counts[c] >= 300) for g in sorted(set(alike.values())) if sum(alike[c] == g and counts[c] >= 300 for c in common) > 1]
    return out
