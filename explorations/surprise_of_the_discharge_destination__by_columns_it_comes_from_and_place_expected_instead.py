"""After a nursing facility, surprising patients return early. Is it the patient that is surprising, or the way of recording?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import cross_entropy, in_order, pairs
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import KINDS, destination_of, log_chances, surprise

NAME = "surprise_of_the_discharge_destination__by_columns_it_comes_from_and_place_expected_instead"
MOTIVATED_BY = """logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
after a nursing facility a surprise calculated from only five administrative columns ranked patients better than one from all medical columns. That speaks against
a decision about the patient as the reason, so the meaning of the surprise has to be settled before it is refined."""
MODE = "FOCUS"
QUESTION = """(1) Which columns must the surprise be calculated from to say something beyond the plain logistic regression, within each destination? (2) Does it matter
which place was expected instead: home, care at home, another facility, or death and hospice? (3) Is the effect of the surprise still there among patients whose
way of recording is the same, for example within patients with a payer and within patients without one?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 4

GROUPS = {"payer": ["payer_code"], "specialty": ["medical_specialty"], "admission type": ["admission_type_id"], "admission source": ["admission_source_id"], "weight": ["weight"],
          "person": ["age", "gender", "race"], "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"],
          "stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"], "earlier visits": ["number_outpatient", "number_emergency", "number_inpatient"]}
EXPECTED = {"home": [0], "home with care": [1], "nursing facility": [2], "rehabilitation or other hospital": [3, 4], "died or hospice": [5, 6]}
LOOK_AT = ["home", "home with care", "nursing facility", "rehabilitation", "other hospital"]


def explore(X, y):
    t, d, folds, out = y.to_numpy(), destination_of(X), outer_folds(X, y), {}
    plain = load(USES[0]).reindex(X.index)[[f"score {c}" for c in CLASSES]].to_numpy().astype(float)
    odds = np.log(plain[:, 1:] + 1e-6) - np.log(plain[:, :1] + 1e-6)
    everything = [c for c in X if c != "discharge_disposition_id"]
    drugs = [c for c in everything if not any(c in g for g in GROUPS.values())]
    sets = {"all": everything, **GROUPS, "medicines and tests": drugs, "all except payer": [c for c in everything if c != "payer_code"],
            "all except payer, specialty, admission type and source, weight": [c for c in everything if c not in ("payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight")]}
    chances = {}
    for s, keep in sets.items():
        L = chances[s] = np.zeros((len(X), len(KINDS)))
        for a, b in folds:
            L[b] = log_chances(X.iloc[a], X.iloc[b], 0.3, keep)

    def beyond(rows, V):
        """Inside `rows`: what V adds to the log-odds of the plain model. Trained on four folds, scored on the fifth."""
        gains, w = [], []
        for a, b in folds:
            a, b = a[rows[a]], b[rows[b]]
            if min((t[b] == c).sum() for c in CLASSES) < 5:
                return None
            q = []
            for W in (odds, np.hstack([odds, V])):
                m, sd = W[a].mean(0), W[a].std(0) + 1e-9
                c = LogisticRegression(C=1.0, max_iter=3000).fit((W[a] - m) / sd, t[a])
                q.append(in_order(c, (W[b] - m) / sd))
            coef = {k: c.coef_[j, 2:] for j, k in enumerate(c.classes_)}
            w.append([(coef["<30"] - coef["NO"]).tolist(), (coef[">30"] - coef["NO"]).tolist()])
            gains.append([roc_auc_score(t[b] == "<30", q[1][:, 2]) - roc_auc_score(t[b] == "<30", q[0][:, 2]),
                          pairs(t[b], q[1])["<30 against >30"] - pairs(t[b], q[0])["<30 against >30"], cross_entropy(t[b], q[1]) - cross_entropy(t[b], q[0])])
        return {"gain in ROC-AUC <30, in <30 against >30, in log loss: each fold": gains, "weight per standard deviation for <30 and for >30 against NO": w}

    # 1. Where does the surprise come from?
    out["surprise calculated from"] = {s: {k: beyond(d == KINDS.index(k), surprise(L, d)[:, None]) for k in LOOK_AT} for s, L in chances.items()}
    # 2. Which place was expected instead? One new column at a time.
    logsum = lambda L, js: np.log(np.exp(L[:, js]).sum(1))[:, None]
    out["chance of a place"] = {s: {e: {k: beyond(d == KINDS.index(k), logsum(chances[s], js)) for k in LOOK_AT} for e, js in EXPECTED.items()}
                                for s in ("all", "all except payer, specialty, admission type and source, weight")}
    # 3. Within patients recorded in the same way.
    same = {"payer missing": X["payer_code"] == "?", "payer Medicare": X["payer_code"] == "MC", "payer known": X["payer_code"] != "?",
            "specialty missing": X["medical_specialty"] == "?", "specialty known": X["medical_specialty"] != "?",
            "admission type known": ~X["admission_type_id"].isin(["5", "6", "8"]), "came from the emergency room": X["admission_source_id"] == "7"}
    out["surprise within patients recorded in the same way"] = {n: {k: {"rows and <30": [int(g.sum()), int((g & (t == "<30")).sum())],
        **{s: beyond(g, surprise(chances[s], d)[:, None]) for s in ("all", "all except payer, specialty, admission type and source, weight")}}
        for k in ("home", "nursing facility") for g in [r.to_numpy() & (d == KINDS.index(k))]} for n, r in same.items()}
    # Shares of <30, by recording of the payer and by how likely a nursing facility was.
    out["nursing facility: rows, surprise, real and expected share of <30, by payer"] = {}
    n = d == KINDS.index("nursing facility")
    s = surprise(chances["all"], d)
    for p in X["payer_code"][n].value_counts().index[:8]:
        g = n & (X["payer_code"] == p).to_numpy()
        out["nursing facility: rows, surprise, real and expected share of <30, by payer"][p] = [int(g.sum()), s[g].mean(), (t[g] == "<30").mean(), plain[g, 2].mean()]
    return out
