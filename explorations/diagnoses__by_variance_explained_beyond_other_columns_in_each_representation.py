"""How much could the diagnoses add to the other columns if there were unlimited rows, and in which form?"""
import numpy as np
import pandas as pd
from scipy.linalg import eigh

from common.data import patients_of
from common.folds import SEED

NAME = "diagnoses__by_variance_explained_beyond_other_columns_in_each_representation"
QUESTION = """The first model gains nothing for <30 from one-hot diagnosis codes. Is the information absent, already told by the other
columns, or lost because codes are rare and separate? For each form of the diagnoses (broad chapters, sections, codes, codes
wherever they stand, pairs of illnesses, illness together with another column) we estimate the extra share of the variation that it would explain
with unlimited rows, on top of all other columns at any shape. If fine codes hold much more than sections, information is
there but spread over rare codes. If sections hold as much, separate codes only waste rows. If pairs or products add more, the
additive form hides it. If nothing is above the noise, there is nothing to find."""
MEMORY_GB = 10

DIAGNOSES = ["diag_1", "diag_2", "diag_3"]
# First category number of every ICD-9 section and chapter. General knowledge of the ICD-9 table of contents, no file was used.
SECTIONS = [1, 10, 20, 30, 42, 45, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 179, 190, 200, 210, 230, 235, 240, 250, 251,
            260, 270, 280, 290, 295, 300, 317, 320, 330, 338, 340, 350, 360, 380, 390, 393, 401, 410, 415, 420, 430, 440, 451, 460, 470,
            480, 490, 500, 510, 520, 530, 540, 550, 555, 560, 570, 580, 590, 600, 610, 614, 617, 630, 680, 690, 700, 710, 720, 725, 730, 740,
            760, 780, 790, 797, 800, 830, 840, 850, 860, 870, 900, 905, 910, 920, 925, 930, 940, 950, 958, 960, 980, 990, 996]
CHAPTERS = [1, 140, 240, 250, 251, 280, 290, 320, 390, 460, 520, 580, 630, 680, 710, 740, 780, 800]


def group(code, starts):
    """The section or chapter of a code. V codes (reasons for contact) and E codes (external causes) stay apart."""
    if code == "?":
        return "missing"
    if code[0] in "VE":
        return code if starts is SECTIONS and code[0] == "V" else code[0]
    return str(starts[np.searchsorted(starts, float(code), side="right") - 1])


def grouped(X, starts):
    """The three diagnosis columns with every code replaced by its group."""
    table = {c: group(c, starts) for c in pd.unique(X[DIAGNOSES].to_numpy().ravel())}
    return X[DIAGNOSES].apply(lambda s: s.map(table))


def one_hot(column, least, prefix=""):
    d = pd.get_dummies(column.astype(str)).astype(np.float32)
    return d.loc[:, d.sum() >= least].add_prefix(prefix)


def anywhere(D, least):
    """1 if the value stands in any of the three positions."""
    total = sum(pd.get_dummies(D[c]).reindex(columns=pd.unique(D.to_numpy().ravel()), fill_value=False).astype(np.float32) for c in DIAGNOSES)
    total = total.clip(upper=1)
    return total.loc[:, total.sum() >= least]


def products(A, B, least, same=False):
    """Products of 0/1 columns that are 1 in at least `least` rows."""
    a, b = A.to_numpy(np.float32), B.to_numpy(np.float32)
    together = a.T @ b
    pairs = [(i, j) for i, j in np.argwhere(together >= least) if not same or i < j]
    return np.column_stack([a[:, i] * b[:, j] for i, j in pairs]) if pairs else np.zeros((len(a), 0), np.float32)


def share_explained(Z, T):
    """For each column of T: the share of its variance explained in these rows, and the same without the part that is fitted noise,
    once with one noise level (adjusted R squared) and once with each row's own noise, from leaving that row out."""
    Z = np.asarray(Z, np.float32)
    Z = Z - Z.mean(axis=0)
    values, vectors = eigh((Z.T @ Z).astype(np.float64))
    good = values > values[-1] * 1e-7
    U = Z @ (vectors[:, good] / np.sqrt(values[good])).astype(np.float32)
    n, m = U.shape
    T = (T - T.mean(axis=0)).astype(np.float32)
    fitted = U @ (U.T @ T)
    total = (T.astype(float) ** 2).sum(axis=0)
    raw = (fitted.astype(float) ** 2).sum(axis=0) / total
    h = (U.astype(float) ** 2).sum(axis=1)
    noise = T.astype(float) * (T - fitted) / np.maximum(1 - h - 1 / n, 0.02)[:, None]
    return {"weights": m, "raw": raw, "adjusted": 1 - (1 - raw) * (n - 1) / (n - 1 - m), "own noise": raw - (h @ noise) / total}, fitted


def forms(X, small):
    """Every form of the diagnoses to add to the other columns."""
    few, common = (5, 20) if small else (10, 50)
    chapters, sections = grouped(X, CHAPTERS), grouped(X, SECTIONS)
    each = lambda D, least: np.column_stack([one_hot(D[c], least) for c in DIAGNOSES])
    codes = each(X, common)
    yield "chapters by position", "", each(chapters, common)
    yield "sections by position", "", each(sections, common)
    yield "codes by position, 50 rows or more (as in the first model)", "", codes
    yield "codes by position, 10 rows or more", "", each(X, few)
    yield "codes in any position, 10 rows or more", "", anywhere(X[DIAGNOSES], few)
    for c in DIAGNOSES:
        yield f"codes of {c} only, 50 rows or more", "", one_hot(X[c], common)
    A, C = anywhere(sections, common), anywhere(chapters, common)
    yield "pairs of sections present together", "codes", np.column_stack([codes, products(A, A, common, same=True)])
    first = one_hot(chapters["diag_1"], common)
    earlier = X["number_inpatient"].clip(upper=3)
    for name, other in (("discharge_disposition_id", X["discharge_disposition_id"]), ("number_inpatient", earlier), ("age", X["age"]),
                        ("medical_specialty", X["medical_specialty"]), ("time_in_hospital", X["time_in_hospital"]),
                        ("num_procedures", X["num_procedures"]), ("admission_source_id", X["admission_source_id"])):
        B = one_hot(other, common)
        yield f"chapter of diag_1 times {name}", "codes", np.column_stack([codes, products(first, B, common)])
        yield f"chapter in any position times {name}", "codes", np.column_stack([codes, products(C, B, common)])


def explore(X, y):
    random = np.random.default_rng(SEED)
    small = len(X) < 20_000
    order = random.permutation(len(X))
    first = pd.Series(patients_of(X.iloc[order])).drop_duplicates().index.to_numpy()    # rows must be independent
    out = {}
    questions = {"<30 against the rest": (["<30"], ["NO", ">30"]), "<30 against >30": (["<30"], [">30"]), "returns against NO": (["<30", ">30"], ["NO"])}
    for rows_name, rows in (("one random visit per patient", np.sort(order[first])), ("all visits", np.arange(len(X)))):
        for q, (a, b) in questions.items():
            keep = rows[np.isin(y.iloc[rows], a + b)]
            A, t = X.iloc[keep], np.isin(y.iloc[keep], a).astype(np.float32)
            base = np.column_stack([one_hot(A[c], 20 if small else 50) for c in A if c not in DIAGNOSES])
            alone, fitted = share_explained(base, t[:, None])
            found = {"rows": len(A), "share": float(t.mean()), "other columns only": {k: np.ravel(v)[0] for k, v in alone.items()}}
            # Noise floor: outcomes that depend on the other columns only, so every form should add 0.
            left = t - t.mean() - fitted[:, 0]
            null = np.column_stack([fitted[:, 0] + random.permutation(left) for _ in range(40)])
            null_base = share_explained(base, null)[0]
            T, before = np.column_stack([t, null]), {}
            for name, over, D in forms(A, small):
                s = share_explained(np.column_stack([base, D]), T)[0]
                gain = {}
                for k in ("adjusted", "own noise"):
                    extra = s[k] - np.concatenate([alone[k], null_base[k]])
                    gain[k] = extra[0]
                    gain[f"{k}, no signal: mean and spread"] = [extra[1:].mean(), extra[1:].std()]
                row = {"extra weights": s["weights"] - alone["weights"], "raw gain": s["raw"][0] - alone["raw"][0], **gain}
                if "(as in the first model)" in name:
                    before = gain
                if over:
                    row["beyond the codes"] = {k: gain[k] - before[k] for k in ("adjusted", "own noise")}
                just = share_explained(D, T[:, :1])[0] if not over else None
                if just:
                    row["without the other columns"] = just["own noise"][0]
                found[name] = row
            out[f"{rows_name}: {q}"] = found
    return out
