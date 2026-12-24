"""Do the few first diagnoses that deviate most in early returns describe a planned next step of care?"""
import numpy as np
import pandas as pd

from common.data import patients_of
from explorations.diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike import KINDS

NAME = "diagnoses_with_unusual_early_returns__by_illness_behind_them_and_way_of_recording"
QUESTION = """Five combinations of first diagnosis and destination carry most of what combinations add to the ranking of <30: rehabilitation care
(V57) sent to another hospital, aftercare (V58) sent home, joint disease (715) sent home with care, heart attack (410) sent to another hospital
and stroke (434) sent to rehabilitation. Are they planned next steps of care? If so: (1) V58 should return early mostly when cancer is
among the other diagnoses (repeated courses of treatment), and not otherwise, while cancer without V58 should not; (2) the unusual
rates should appear in every way of recording (payer, specialty) and not in one only, otherwise they may belong to one hospital;
(3) they should be about when patients return and not only about whether. (4) They should come from many patients, not from a few who return often."""
MEMORY_GB = 3


def explore(X, y):
    y = y.to_numpy()
    soon, back = y == "<30", y != "NO"
    kind = X["discharge_disposition_id"].map(KINDS).fillna("died, hospice, unknown or other").to_numpy()
    first, patients = X["diag_1"].to_numpy(), patients_of(X)

    def number(c):
        return pd.to_numeric(X[c], errors="coerce").to_numpy()
    cancer_later = np.any([(number(c) >= 140) & (number(c) < 240) for c in ("diag_2", "diag_3")], axis=0)
    cancer_first = (number("diag_1") >= 140) & (number("diag_1") < 240)

    def rates(m):
        n, r = int(m.sum()), int((m & back).sum())
        p = soon[m].mean() if n else 0.0
        return {"rows": n, "patients": len(np.unique(patients[m])), "<30": float(p), "standard error": float(np.sqrt(p * (1 - p) / max(n, 1))),
                "returning": float(back[m].mean()) if n else None, "<30 among returning": float(soon[m & back].mean()) if r else None}
    one = np.zeros(len(X), bool)    # one visit per patient, the first in the file; used only to see whether single patients make the rate
    one[np.unique(patients, return_index=True)[1]] = True
    cells = {"V57 at another hospital": (first == "V57") & (kind == "another short-term hospital"), "V58 at home": (first == "V58") & (kind == "home"),
             "715 at home with care": (first == "715") & (kind == "home with care"), "410 at another hospital": (first == "410") & (kind == "another short-term hospital"),
             "434 at rehabilitation": (first == "434") & (kind == "rehabilitation")}
    out = {"cancer and V58": {"V58, cancer in diag_2 or diag_3": rates((first == "V58") & cancer_later), "V58, no cancer there": rates((first == "V58") & ~cancer_later),
                              "cancer in diag_2 or diag_3, first diagnosis not V58 and not cancer": rates(cancer_later & (first != "V58") & ~cancer_first),
                              "cancer as first diagnosis": rates(cancer_first), "all others": rates(~cancer_later & (first != "V58") & ~cancer_first)},
           "V58: most common second diagnoses": X["diag_2"][first == "V58"].value_counts().head(10).to_dict()}
    recorded = np.where(X["payer_code"] == "?", "payer missing, ", "payer known, ") + np.where(X["medical_specialty"] == "?", "specialty missing", "specialty known").astype(object)
    for name, m in cells.items():
        same = kind == kind[m][0] if m.any() else m
        out[name] = {"all": rates(m), "one visit per patient": rates(m & one), "other first diagnoses, same destination": rates(same & ~m),
                     "same first diagnosis, other destinations": rates((first == name[:3]) & ~m),
                     "planned admission (3)": float((X["admission_type_id"][m] == "3").mean()), "days in hospital, median": float(np.median(X["time_in_hospital"][m])) if m.any() else None,
                     "an earlier inpatient visit": float((X["number_inpatient"][m] > 0).mean()), "procedures, average": float(X["num_procedures"][m].mean()),
                     "by way of recording: these, others at the same destination": {r: [rates(m & (recorded == r)), rates(same & ~m & (recorded == r))] for r in np.unique(recorded)},
                     "largest payer, specialty, admission source": {c: (X[c][m].value_counts(normalize=True).head(3).to_dict()) for c in ("payer_code", "medical_specialty", "admission_source_id", "admission_type_id", "diag_2")}}
    # All codes that mean a kind of care (V) against illnesses.
    out["first diagnosis is a V code, by code"] = {c: rates(first == c) for c, n in X["diag_1"].value_counts().items() if c.startswith("V") and n >= 50}
    out["early returns in all five combinations, share of all <30"] = float(soon[np.any(list(cells.values()), axis=0)].sum() / soon.sum())
    return out
