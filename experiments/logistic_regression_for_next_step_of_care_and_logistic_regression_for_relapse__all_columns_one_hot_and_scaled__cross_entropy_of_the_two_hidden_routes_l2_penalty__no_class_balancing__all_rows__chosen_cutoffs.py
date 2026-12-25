"""Two hidden routes back: a next step of care that is always early, and a relapse that comes sooner the higher its risk."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import (
    compare_slopes, fit_story, readable, routes, story_probabilities)

NAME = "logistic_regression_for_next_step_of_care_and_logistic_regression_for_relapse__all_columns_one_hot_and_scaled__cross_entropy_of_the_two_hidden_routes_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes: without a penalty the constant share q still falls to 0, but
when a relapse comes sooner the higher its risk, the clock c is well determined (0.148 to 0.153 in 5 folds, same from 5 starts) and the number of
diagnoses then reverses between destinations without products, as the idea promised. The effect of earlier inpatient visits is not reproduced.
This is the best form of the idea, so it gets the real test before the main alternative, that destinations weaken effects."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 rises by less than 0.002 over the model with two separate questions on every fold, which is under a third of the 0.006
that corrections per destination gain.
Why: mixing two routes can reverse an effect only where the planned route is large and the column points opposite ways on the two routes. That holds
for the number of diagnoses. (1) Earlier inpatient visits differ in another way: their effect on whether and on when both fade after a transfer,
which mixing cannot produce. (2) This fading is a larger part of what corrections per destination repair than the number of diagnoses.
Wrong if: the rise is 0.002 or more on any fold. Reason 1 is wrong if the slopes of earlier inpatient visits per destination are reproduced better than by
two separate questions, or if those of the number of diagnoses are not. Reason 2 is wrong if giving two separate questions corrections per
destination for the number of diagnoses alone lowers the log loss as much as corrections for the three counts of earlier visits alone."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

ROUTE_C = [0.03, 0.1, 0.3]           # C of the planned route
RELAPSE_C = [0.03, 0.1, 0.3]         # C of the relapse route; first 0.1, then its neighbours at the winner
CLOCKS = [0.0, 0.05, 0.1, 0.15]      # share of the follow-up that passes in 30 days; 0 = no relapse is early


def train_routes(Z, y, Ca, Cr, c, start=None):
    model = fit_story(Z, y, "none" if c == 0 else "clock", Ca, Cr, start=start, fixed=c or None)
    if not model["converged"]:
        raise RuntimeError(f"no convergence: {Ca} {Cr} {c}")
    return model


def fit(X_train, y_train):
    y, parts, held_out, starts = y_train.to_numpy(), [], {}, {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        parts.append((sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held])), train, held))

    def attempt(Ca, Cr, c):
        p = np.zeros((len(y), 3))
        for k, (Z, H, train, held) in enumerate(parts):
            model = train_routes(Z, y[train], Ca, Cr, c, starts.get((k, c)))
            starts[k, c] = model["v"]
            p[held] = story_probabilities(model, H)
        factors, score = choose_factors(y, p)
        held_out[Ca, Cr, c] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2])}

    for Ca in ROUTE_C:
        for c in CLOCKS:
            attempt(Ca, 0.1, c)
    best = max(held_out, key=lambda k: held_out[k]["urgency"])
    for Cr in RELAPSE_C:
        if Cr != 0.1:
            attempt(best[0], Cr, best[2])
    best = max(held_out, key=lambda k: held_out[k]["urgency"])
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    return {"columns": columns, "routes": train_routes(Z, y, *best), "chosen": best, "factors": held_out[best]["factors"], "tried": held_out}


def predict(model, X):
    p = story_probabilities(model["routes"], sp.csr_matrix(model["columns"].transform(X)))
    return choose(p, model["factors"]), p


def ranking(y, p):
    return {"log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), **pairs(y, p)}


def corrected_questions(X, y, V, use, r=0.1, C=0.03):
    """Two separate questions, with corrections per destination only for the readable `use` columns."""
    columns = make_columns(X)
    names = columns.fit(X).get_feature_names_out()
    chosen = np.array([any(n.split("__", 1)[1].startswith(u) for u in use) for n in names]) if use else np.zeros(len(names), bool)

    def table(T):
        Z, kinds = sp.csr_matrix(columns.transform(T)), kind_of(T)
        return sp.hstack([Z] + [sp.diags((kinds == k).astype(float)) @ Z[:, np.flatnonzero(chosen)] * np.sqrt(r) for k in KINDS] if use else [Z], format="csr")
    Z, H, back = table(X), table(V), (y != "NO").to_numpy()
    one = LogisticRegression(C=C, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
    two = LogisticRegression(C=C, max_iter=3000).fit(Z[back], (y[back] == "<30")).predict_proba(H)[:, 1]
    return np.column_stack([1 - one, one * (1 - two), one * two])


def explain(folds):
    import pandas as pd
    out, base, full = {}, load(COMPARE_TO[0]), load(COMPARE_TO[1])
    scores = [f"score {c}" for c in CLASSES]
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled = {"two routes": np.concatenate([f.class_scores for f in folds]), "two separate questions": base.loc[X.index, scores].to_numpy(float),
              "corrections per destination": full.loc[X.index, scores].to_numpy(float), "two routes, no early relapse": []}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        found = {"chosen C of the planned route, C of relapse, clock": list(m["chosen"]), "factors": m["factors"], "tried": {str(k): v for k, v in m["tried"].items()},
                 "ranking": {"two routes": ranking(y, f.class_scores), "two separate questions": ranking(y, base.loc[f.X_valid.index, scores].to_numpy(float)),
                             "corrections per destination": ranking(y, full.loc[f.X_valid.index, scores].to_numpy(float))}}
        # Does letting relapses be early matter? The same penalties without it.
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        none = story_probabilities(train_routes(Z, f.y_train.to_numpy(), m["chosen"][0], m["chosen"][1], 0.0), H)
        pooled["two routes, no early relapse"].append(none)
        found["ranking"]["two routes, no early relapse"] = ranking(y, none)
        # Is the clock determined? Free, from several starts.
        found["free clock and training loss from three starts"] = [[a["q or c"], a["loss"], a["converged"]] for a in (
            fit_story(Z, f.y_train.to_numpy(), "clock", m["chosen"][0], m["chosen"][1], seed=s) for s in range(3))]
        # Reason 2: which columns do corrections per destination repair?
        found["two questions with corrections per destination for some columns"] = {
            n: ranking(y, corrected_questions(f.X_train, f.y_train, f.X_valid, use)) for n, use in {
                "none": [], "three counts of earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"], "earlier inpatient visits": ["number_inpatient"],
                "number of diagnoses": ["number_diagnoses"], "age": ["age_"], "payer and specialty": ["payer_code", "medical_specialty"],
                "admission type and source": ["admission_type_id", "admission_source_id"], "three diagnosis codes": ["diag_1", "diag_2", "diag_3"]}.items()}
        a, r = routes(m["routes"], H)
        k = kind_of(f.X_valid)
        found["average a and r by destination"] = {n: [float(a[k == n].mean()), float(r[k == n].mean())] for n in KINDS}
        wa, wr = m["routes"]["v"][:m["routes"]["m"]], m["routes"]["v"][m["routes"]["m"]:2 * m["routes"]["m"]]
        names = m["columns"].get_feature_names_out()
        found["weights on the planned route and on relapse"] = {n: [wa[i], wr[i]] for i, n in enumerate(names) if n.startswith("standardscaler") or "discharge" in n}
        t = story_probabilities(m["routes"], Z)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **ranking(f.y_train.to_numpy(), t)}
        out[f"fold {f.number}"] = found
    pooled["two routes, no early relapse"] = np.concatenate(pooled["two routes, no early relapse"])
    A, names = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], table = compare_slopes(A, names, kind_of(X), real, pooled)
    out["slopes"] = {q: {c: table[q][c] for c in ("earlier inpatient visits (log)", "number of diagnoses")} for q in table}
    return out
