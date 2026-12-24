"""Are early returns after a transfer the next step of planned care? Compare who leaves for it with who arrives for it."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.folds import SEED, outer_folds
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import diagnosis_group

NAME = "early_returns_after_transfer__compared_with_profiles_of_rehabilitation_and_psychiatric_stays"
QUESTION = """Half of the returning patients discharged to rehabilitation return within 30 days. If the return is the rehabilitation stay
itself, recorded as a new visit, then patients who resemble those ARRIVING for rehabilitation (same underlying diagnoses,
same way of recording visits, so probably the same hospitals) should return early after a discharge to rehabilitation, and the same
resemblance should say little after a discharge home. If early returns are complications instead, the resemblance should not matter and
signs of illness (earlier visits, many diagnoses) should. The same is asked for psychiatric stays and discharges to a psychiatric hospital.
No visit is linked to another visit: a profile is learned from all arriving patients of the training folds and applied to other patients."""
MEMORY_GB = 4
PLACES = {"home (1)": ["1"], "home with care (6)": ["6"], "nursing facility (3)": ["3"], "rehabilitation (22)": ["22"], "another hospital (2)": ["2"],
          "other inpatient care (5)": ["5"], "psychiatric hospital (28)": ["28"]}


def recording(X):
    """How the visit was written down: a stand-in for the hospital, which the file does not name."""
    return pd.DataFrame({"payer": X["payer_code"], "specialty missing": (X["medical_specialty"] == "?").astype(str),
                         "type unknown": X["admission_type_id"].where(X["admission_type_id"].isin(["5", "6", "8"]), "known"),
                         "source unknown": X["admission_source_id"].where(X["admission_source_id"].isin(["9", "17", "20"]), "known"), "race": X["race"]})


def illness(first, second):
    return np.column_stack([(first == g) | (second == g) for g in GROUPS]).astype(float)


GROUPS = ["diabetes", "heart failure", "stroke", "fracture or injury", "bones and joints", "circulation", "lungs", "digestion", "kidney and urinary",
          "cancer", "infection", "mental", "symptoms", "skin", "other V", "other"]


def explore(X, y):
    y = y.to_numpy()
    d1, d2, d3 = (X[c].map(diagnosis_group).to_numpy() for c in ("diag_1", "diag_2", "diag_3"))
    specialty = X["medical_specialty"].to_numpy()
    arrives = {"rehabilitation stay": (d1 == "rehabilitation care (V57)") | (specialty == "PhysicalMedicineandRehabilitation"),
               "psychiatric stay": (d1 == "mental") | np.char.startswith(specialty.astype(str), "Psychiatry")}
    R = recording(X)
    leaving, sick = illness(d1, d2), pd.DataFrame({"visits": np.log1p(X["number_inpatient"] + X["number_emergency"]), "diagnoses": X["number_diagnoses"]}).to_numpy(float)
    code = X["discharge_disposition_id"]
    out = {}
    for what, arrived in arrives.items():
        # Underlying illness: second and third diagnosis of a rehabilitation stay (the first says "rehabilitation"), the first two of
        # everybody else. A psychiatric stay is defined by its diagnosis, so there only the way of recording is a fair question.
        under = np.where(arrived[:, None], illness(d2, d3), leaving)
        scores = {n: np.zeros(len(y)) for n in ("recording", "illness", "both", "recording, shuffled arrivals", "rate by payer and specialty missing")}
        # Added after the first run, which showed that payer and specialty act together, which the additive "recording" score cannot express.
        cell = np.unique((X["payer_code"] + (X["medical_specialty"] == "?").astype(str)).to_numpy(str), return_inverse=True)[1]
        random = np.random.default_rng(SEED)
        for train, held in outer_folds(X, y):
            encoder = OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist").fit(R.iloc[train])
            W, V = encoder.transform(R.iloc[train]), encoder.transform(R.iloc[held])
            a = arrived[train]
            size, hits = (np.bincount(cell[train], weights=w, minlength=cell.max() + 1) for w in (np.ones(len(train)), a))
            scores["rate by payer and specialty missing"][held] = ((hits + 200 * a.mean()) / (size + 200))[cell[held]]
            for n, A, B, t in (("recording", W, V, a), ("illness", under[train], leaving[held], a),
                               ("both", sp.hstack([W, under[train]]).tocsr(), sp.hstack([V, leaving[held]]).tocsr(), a),
                               ("recording, shuffled arrivals", W, V, random.permutation(a))):
                scores[n][held] = LogisticRegression(C=0.1, max_iter=3000).fit(A, t).decision_function(B)
        found = {"arriving visits": int(arrived.sum()), "share with an earlier inpatient visit": float((X["number_inpatient"][arrived] > 0).mean()),
                 "returning patients, ROC-AUC of <30 against >30 by resemblance [score, standard error]": {}}
        for place, codes in PLACES.items():
            use = code.isin(codes).to_numpy() & (y != "NO") & ~arrived
            t = y[use] == "<30"
            a, b = t.sum(), (~t).sum()
            row = {n: roc_auc_score(t, s[use]) for n, s in scores.items()}
            row["earlier visits"], row["number of diagnoses"] = roc_auc_score(t, sick[use, 0]), roc_auc_score(t, sick[use, 1])
            row["standard error if there were no signal"] = float(np.sqrt((a + b + 1) / (12 * a * b)))
            row["<30 and >30 patients"] = [int(a), int(b)]
            key = "both" if what == "rehabilitation stay" else "recording"
            order = np.array_split(np.argsort(scores[key][use]), 4)
            row[f"share <30 among returning, by quarter of resemblance ({key})"] = [float(t[q].mean()) for q in order]
            everyone = code.isin(codes).to_numpy() & ~arrived
            q4 = np.array_split(np.argsort(scores[key][everyone]), 4)
            row["all patients by the same quarters: share <30, share >30"] = [[float((y[everyone][q] == c).mean()) for q in q4] for c in ("<30", ">30")]
            found["returning patients, ROC-AUC of <30 against >30 by resemblance [score, standard error]"][place] = row
        out[what] = found
    # Payers one by one: is the early share after rehabilitation high where rehabilitation stays are common?
    cells, rehab, home = {}, code.eq("22").to_numpy(), code.eq("1").to_numpy()
    cell = (X["payer_code"] + np.where(specialty == "?", ", specialty missing", ", specialty known")).to_numpy()
    back = y != "NO"
    for c in np.unique(cell):
        use = (cell == c) & ~arrives["rehabilitation stay"]
        if (use & rehab & back).sum() >= 20:
            cells[c] = {"rehabilitation stays per 1000 visits": 1000 * float(arrives["rehabilitation stay"][cell == c].mean()),
                        "share <30 among returning after rehabilitation": float((y[use & rehab & back] == "<30").mean()),
                        "share <30 among returning after home": float((y[use & home & back] == "<30").mean()), "returning after rehabilitation": int((use & rehab & back).sum())}
    out["by payer and whether the specialty was recorded"] = cells
    return out
