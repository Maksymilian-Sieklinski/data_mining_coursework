"""Groups of illnesses. Copied from methods/diagnoses.py on the branch methods-cleanup, so that the tests here do not need that branch."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from common.folds import SEED

DIAGNOSES = ["diag_1", "diag_2", "diag_3"]

# First category number of every ICD-9 section and chapter. General knowledge of the ICD-9 table of contents, no file was used.
SECTIONS = [1, 10, 20, 30, 42, 45, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 179, 190, 200, 210, 230, 235, 240, 250, 251,
            260, 270, 280, 290, 295, 300, 317, 320, 330, 338, 340, 350, 360, 380, 390, 393, 401, 410, 415, 420, 430, 440, 451, 460, 470,
            480, 490, 500, 510, 520, 530, 540, 550, 555, 560, 570, 580, 590, 600, 610, 614, 617, 630, 680, 690, 700, 710, 720, 725, 730, 740,
            760, 780, 790, 797, 800, 830, 840, 850, 860, 870, 900, 905, 910, 920, 925, 930, 940, 950, 958, 960, 980, 990, 996]
CHAPTERS = [1, 140, 240, 250, 251, 280, 290, 320, 390, 460, 520, 580, 630, 680, 710, 740, 780, 800]
GROUPS = 20
LEAST = 20
KINDS = {"1": "home", "6": "home with care", "8": "home with care", "3": "nursing facility", "4": "nursing facility", "24": "nursing facility",
         "22": "rehabilitation", "2": "another short-term hospital", "5": "other inpatient care", "9": "other inpatient care",
         "10": "other inpatient care", "15": "other inpatient care", "23": "other inpatient care", "27": "other inpatient care",
         "28": "other inpatient care", "29": "other inpatient care", "30": "other inpatient care"}


def group(code, starts):
    """The section or chapter of a code. V codes (reasons for contact) and E codes (external causes) stay apart."""
    if code == "?":
        return "missing"
    if code[0] in "VE":
        return code if starts is SECTIONS and code[0] == "V" else code[0]
    return str(starts[np.searchsorted(starts, float(code), side="right") - 1])


def one_hot(column, least, prefix=""):
    d = pd.get_dummies(column.astype(str)).astype(np.float32)
    return d.loc[:, d.sum() >= least].add_prefix(prefix)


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


class Groups:
    """Every code with at least 20 rows (in any position) gets a group; the same for all three positions. Rarer codes share one more group."""

    def __init__(self, X, kind="both", k=GROUPS, deal=None):
        counts = pd.Series(X[DIAGNOSES].to_numpy().ravel()).value_counts().drop("?", errors="ignore")
        self.names = counts.index[counts >= LEAST].to_numpy()
        number = {c: i for i, c in enumerate(self.names)}
        listed = np.column_stack([X[c].map(number).fillna(-1).to_numpy(int) for c in DIAGNOSES])
        self.seen = np.bincount(listed[listed >= 0], minlength=len(self.names)).astype(float)
        if kind == "ICD-9 order":
            order, g = np.argsort([icd_place(c) for c in self.names]), np.empty(len(self.names), int)
            g[order] = np.minimum((np.cumsum(self.seen[order]) - self.seen[order] / 2) / self.seen.sum() * k, k - 1).astype(int)
        else:
            others = np.column_stack([one_hot(X[c], 50) for c in X if c not in DIAGNOSES]).astype(np.float32)
            self.profiles = profiles(X, listed, others, self.seen)
            g = KMeans(k, n_init=10, random_state=SEED).fit_predict(self.profiles[kind], sample_weight=np.sqrt(self.seen))
        self.group = g if deal is None else np.random.default_rng(deal).permutation(g)
        self.table = {**{c: str(v) for c, v in zip(self.names, self.group)}, "?": "?"}

    def __call__(self, X):
        return X.assign(**{c + " group": X[c].map(self.table).fillna("rare").astype(object) for c in DIAGNOSES})


PLACES = sorted(set(KINDS.values())) + ["the rest"]


def kind_of(X):
    return X["discharge_disposition_id"].map(KINDS).fillna("the rest").map({k: i for i, k in enumerate(PLACES)}).to_numpy(int)


class Illness:
    """Each patient: the scales of the first diagnosis, then the sum of those of the second and third. By default one copy per kind of destination."""

    def __init__(self, X, how="components", by_place=True, positions=(0, 1), deal=None):
        self.by_place, self.positions = by_place, positions
        g = Groups(X)
        if how == "components":
            P = g.profiles["both"]
        elif how == "groups":
            P = np.eye(g.group.max() + 1)[g.group]
        else:
            named = np.unique([group(c, CHAPTERS) for c in g.names], return_inverse=True)[1]
            P = np.eye(named.max() + 1)[named]
        if deal is not None:
            P = np.random.default_rng(deal).permutation(P)
        self.names, self.seen, self.width = g.names, g.seen, P.shape[1]
        self.number = {c: i for i, c in enumerate(g.names)}
        self.P = np.vstack([P, np.zeros(self.width)]).astype(np.float32)    # last row: missing or rarer than 20 rows

    def __call__(self, X):
        L = [X[c].map(self.number).fillna(len(self.names)).to_numpy(int) for c in DIAGNOSES]
        V = np.column_stack([(self.P[L[0]], self.P[L[1]] + self.P[L[2]])[i] for i in self.positions])
        place = kind_of(X) if self.by_place else np.zeros(len(X), int)
        n, w = V.shape
        blocks = (len(PLACES) if self.by_place else 1) * w
        return sparse.csr_matrix((V.ravel(), (np.repeat(np.arange(n), w), (place[:, None] * w + np.arange(w)).ravel())), shape=(n, blocks))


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
