"""A return needs two conditions (within reach, ill again); on top of it, a hidden route of returns that are always early."""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import experiments.logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as two_conditions
import experiments.logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as constant
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import brief, choose, choose_factors, cross_entropy, make_columns, pairs
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import ADMINISTRATIVE, positions, with_corrections
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable
from verifications.two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions import chances, fit_general, reversals

NAME = "logistic_regressions_for_always_early_route_and_two_conditions_of_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """patients_on_the_route_of_early_returns__by_risk_of_relapse_by_diagnosis_and_by_way_of_recording: on patients never seen, the route describes the shares of <30 by its chance and by risk of relapse
(squared error 15 in 9 cells, against 191 without a route and 25 for corrections by destination), and medical and recording columns raise it independently. route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join
showed that the best model gains nothing. So the use of the route is a compact model that can be explained: this joins it with the best compact model of whether, which matters more now than changing the best model."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same model without the route (the product of two chances). (A verifier saw this on the same folds with other penalties fixed; the reasons are the open part.)
Why: (1) the two hidden parts repair different questions: two conditions repair whether, the route repairs when. So together they keep at least 80% of the sum of what each adds alone to two separate questions.
(2) The route says with one more weight per column what corrections by destination for when say with one per column and destination.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if less than 80% of the sum is kept on average. Reason 2 is wrong if corrections by destination for the administrative columns, added to the question when beside the
route, still gain at least half of the ROC-AUC of <30 that they gain without the route."""
COMPARE_TO = ["logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 6
RETURN_C, EARLY_C, ROUTE_C = [0.03, 0.1], [0.01, 0.03, 0.1], [0.03, 0.1, 0.3]
FREEDOM = 3.0      # of the corrections in reason 2; chosen by the compared model with corrections in 4 of 5 folds


def begin(Z, pick, names, code, product, C, Ce):
    """Start: the fitted product, and the route at the excess of early returns per destination."""
    s, k, m = constant.starts(Z, pick, names, code, C, Ce)["excess of early returns per destination"], pick.shape[1], Z.shape[1]
    v = product["v"]
    first, second = np.append(v[:m], v[-2]), np.append(v[m:2 * m], v[-1])
    return np.concatenate([s[:k + 1], first, s[k + 1 + m + 1:], second])


def fitted(Z, pick, code, C, Cr, Ce, start, early=None):
    return fit_general(sp.csr_matrix(Z @ pick), Z, Z if early is None else early, code, C, Cr, Ce, reach=True, start=start)


def held_probabilities(m, H, pick, early=None):
    return chances(m, sp.csr_matrix(H @ pick), H, H if early is None else early, reach=True)


def split_basics(X, code, train, held):
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    t = code[train]
    products = {C: two_conditions.fit_product(Z, t > 0, C) for C in RETURN_C}
    return {"Z": Z, "H": H, "t": t, "columns": columns, "products": products, "whether": {C: two_conditions.product(p, H) for C, p in products.items()},
            "when": {C: LogisticRegression(C=C, max_iter=3000).fit(Z[t > 0], t[t > 0] == 2).predict_proba(H)[:, 1] for C in EARLY_C}}


def split_routes(s, Cr, Ce):
    pick, out = constant.everything_freed(s["columns"]), {}
    start = begin(s["Z"], pick, s["columns"].get_feature_names_out(), s["t"], s["products"][Cr], Cr, Ce)
    for C in ROUTE_C[::-1]:
        m = fitted(s["Z"], pick, s["t"], C, Cr, Ce, start)
        out[C], start = held_probabilities(m, s["H"], pick)[0], m["v"]
    return out


def fit(X_train, y_train):
    y = y_train.to_numpy()
    code = np.array([CLASSES.index(v) for v in y])
    splits = inner_splits(X_train, y_train, 3)
    basics = Parallel(n_jobs=2, backend="multiprocessing")(delayed(split_basics)(X_train, code, a, b) for a, b in splits)
    held = np.concatenate([b for _, b in splits])
    y_held, code_held = y[held], code[held]
    back = code_held > 0
    gather = lambda q, C: np.concatenate([s[q][C] for s in basics])
    loss1 = {C: constant.binary_loss(back, gather("whether", C)) for C in RETURN_C}
    loss2 = {C: constant.binary_loss(code_held[back] == 2, gather("when", C)[back]) for C in EARLY_C}
    Cr, Ce = min(loss1, key=loss1.get), min(loss2, key=loss2.get)
    paths = Parallel(n_jobs=2, backend="multiprocessing")(delayed(split_routes)(s, Cr, Ce) for s in basics)
    r, e = gather("whether", Cr), gather("when", Ce)
    tables = {None: np.column_stack([1 - r, r * (1 - e), r * e]), **{C: np.concatenate([p[C] for p in paths]) for C in ROUTE_C}}
    tried = {str(C): {"log loss": cross_entropy(y_held, p), "ROC-AUC <30": roc_auc_score(y_held == "<30", p[:, 2])} for C, p in tables.items()}
    C = min(ROUTE_C, key=lambda c: tried[str(c)]["log loss"])
    factors, inner = choose_factors(y_held, tables[C])
    columns = make_columns(X_train)
    Z, pick = sp.csr_matrix(columns.fit_transform(X_train)), constant.everything_freed(columns)
    product = two_conditions.fit_product(Z, code > 0, Cr)
    m = fitted(Z, pick, code, C, Cr, Ce, begin(Z, pick, columns.get_feature_names_out(), code, product, Cr, Ce))
    return {"columns": columns, "pick": pick, "route": m, "product": product, "chosen": {"C of the route": C, "C of returning": Cr, "C of early return": Ce}, "factors": factors, "inner urgency": inner,
            "tried": tried, "factors without route": choose_factors(y_held, tables[None])[0], "loss of returning": loss1, "loss of early return": loss2}


def predict(model, X):
    p = held_probabilities(model["route"], sp.csr_matrix(model["columns"].transform(X)), model["pick"])[0]
    return choose(p, model["factors"]), p


def explain(folds):
    import pandas as pd
    out, pooled = {}, {}
    whole = lambda r, s: np.column_stack([1 - r, r * (1 - s), r * s])
    saved = {"saved: product with corrections for when": load(COMPARE_TO[1]), "saved: route with one condition": load(COMPARE_TO[2])}
    for f in folds:
        m, y, here, there = f.model, f.y_valid.to_numpy(), kind_of(f.X_train), kind_of(f.X_valid)
        code = np.array([CLASSES.index(v) for v in f.y_train])
        back = code > 0
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        Ca, Cr, Ce = m["chosen"].values()
        found = {q: m[q] for q in ("chosen", "tried", "factors", "inner urgency", "loss of returning", "loss of early return")}
        found["converged"] = m["route"]["converged"]
        r1 = LogisticRegression(C=Cr, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
        r2, e0 = two_conditions.product(m["product"], H), LogisticRegression(C=Ce, max_iter=3000).fit(Z[back], code[back] == 2).predict_proba(H)[:, 1]
        # Reason 1: each hidden part alone and both, at the same penalties.
        answers = {"two separate questions": whole(r1, e0), "two conditions, no route": whole(r2, e0), "two conditions and route": f.class_scores}
        one = constant.best_start(Z, m["pick"], m["columns"].get_feature_names_out(), code, Ca, Cr, Ce)[0]
        answers["one condition and route"] = chances(one, sp.csr_matrix(H @ m["pick"]), H, H)[0]
        # Reason 2: corrections of the administrative columns for when, without and beside the route.
        places = positions(m["columns"], wanted=ADMINISTRATIVE)
        W, V = sp.csr_matrix(with_corrections(Z, here, FREEDOM, places)), sp.csr_matrix(with_corrections(H, there, FREEDOM, places))
        c = LogisticRegression(C=Ce, max_iter=5000).fit(W[back], code[back] == 2)
        answers["two conditions, corrections for when, no route"] = whole(r2, c.predict_proba(V)[:, 1])
        v, n = m["route"]["v"], Z.shape[1]
        at = m["pick"].shape[1] + 1 + n + 1
        start = np.concatenate([v[:at + n], np.zeros(W.shape[1] - n), v[at + n:]])
        both = fitted(Z, m["pick"], code, Ca, Cr, Ce, start, early=W)
        answers["two conditions, route and corrections for when"], a = held_probabilities(both, H, m["pick"], early=V)
        found["beside corrections: converged, average a by destination"] = [both["converged"], {q: float(a[there == q].mean()) for q in np.unique(there)}]
        answers.update({n: s.loc[f.X_valid.index, [f"score {q}" for q in CLASSES]].to_numpy(float) for n, s in saved.items()})
        found["average a by destination"] = {q: float(expit((H @ m["pick"]) @ v[:n] + v[n])[there == q].mean()) for q in np.unique(there)}
        found["ranking"] = {q: constant.ranking(y, p) for q, p in answers.items()}
        t = {q: x["ROC-AUC <30"] for q, x in found["ranking"].items()}
        base = t["two separate questions"]
        found["gain in ROC-AUC <30: two conditions, route, both"] = [t[q] - base for q in ("two conditions, no route", "one condition and route", "two conditions and route")]
        found["gain in ROC-AUC <30 from corrections for when: without route, beside route"] = [t["two conditions, corrections for when, no route"] - t["two conditions, no route"], t["two conditions, route and corrections for when"] - t["two conditions and route"]]
        found["urgency without route, with route"] = [brief(y, choose(answers["two conditions, no route"], m["factors without route"]))["urgency"], brief(y, f.predicted)["urgency"]]
        out[f"fold {f.number}"] = found
        for q, p in answers.items():
            pooled.setdefault(q, []).append(p)
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled, kinds = {n: np.concatenate(p) for n, p in pooled.items()}, kind_of(X)
    out["inside each destination: ROC-AUC <30, <30 against >30"] = {q: {n: [roc_auc_score(label[kinds == q] == "<30", v[kinds == q, 2]), pairs(label[kinds == q], v[kinds == q])["<30 against >30"]] for n, v in pooled.items()} for q in np.unique(kinds)}
    A, columns = readable(X)
    out["slopes reproduced"], table = compare_slopes(A, columns, kinds, np.column_stack([label == c for c in CLASSES]).astype(float), pooled)
    out["effects that truly reverse"] = reversals(table, pooled)
    return out
