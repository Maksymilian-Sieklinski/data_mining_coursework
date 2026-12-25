"""Two questions, whether and when, whose weights are shared but become weaker or stronger as a whole for each discharge destination."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes: mixing two routes reproduces the reversed effect of the number of
diagnoses but not that of earlier inpatient visits. In the slopes by destination most columns do not reverse, they fade together: for whether,
from home to nursing facility, earlier inpatient visits 0.51 to 0.28, emergency visits 0.21 to 0.05, number of diagnoses 0.13 to 0.02. One number per
destination could say this. Other hidden routes were the alternative, but nothing in the slopes points to them."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same two questions without strengths.
Why: (1) after a transfer all effects fade by about the same factor, because where the patient goes takes over from what the patient was like, so a
single strength per destination and question describes the change. (2) This, and not effects that truly reverse, is most of what hundreds of
corrections per destination learn.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if the strength for nursing facility or rehabilitation is not below 1 (home = 1) in every
fold for whether, or if strengths for shuffled destinations gain half as much or more. Reason 2 is wrong if the strengths give less than half of
the log loss that corrections chosen for each question gain over no corrections, on average over the folds."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PENALTIES = {"whether": [0.01, 0.03, 0.1, 0.3], "when": [0.003, 0.01, 0.03, 0.1]}
OTHERS = [k for k in KINDS if k != "home"]
EARLIER = ("number_inpatient", "number_emergency", "number_outpatient")
ADMINISTRATIVE = ("payer_code", "medical_specialty", "admission_type_id", "admission_source_id")


def positions_of(kinds):
    return np.array([(["home"] + OTHERS).index(k) for k in kinds])


def fit_strengths(Z, target, place, C, group=None, start=None, free=True):
    """log-odds = b[destination] + sum over groups of s[destination, group] * (weights x columns of the group), s = 1 at home.
    A very weak penalty pulls the strengths to 1 and the destination levels to 0, so that small groups give a finite answer.
    The L2 penalty counts the effects patients really get, strength x weight, averaged over patients. A penalty on the weights alone could be
    avoided by small weights and large strengths: in a first run even shuffled destinations then got strengths of 2 to 3."""
    Z = sp.csr_matrix(Z)
    n, m, k = *Z.shape, len(OTHERS) + 1
    group = np.zeros(m, int) if group is None else group
    G = group.max() + 1
    parts = [Z[:, np.flatnonzero(group == g)] for g in range(G)]
    turned = [P.T.tocsr() for P in parts]
    where = [np.flatnonzero(group == g) for g in range(G)]
    inside = [np.flatnonzero(place == j) for j in range(k)]
    t, shares = target.astype(float), np.bincount(place, minlength=k) / n
    if start is None:
        start = np.concatenate([np.zeros(m), np.zeros(k), np.ones((k - 1) * G)])

    def loss(v):
        w, b, s = v[:m], v[m:m + k], np.vstack([np.ones(G), v[m + k:].reshape(k - 1, G)])
        scores = np.column_stack([P @ w[i] for P, i in zip(parts, where)])
        S = s[place]
        e = (scores * S).sum(axis=1) + b[place]
        d = expit(e) - t
        gw = np.zeros(m)
        for g in range(G):
            gw[where[g]] = turned[g] @ (d * S[:, g])
        gb = np.bincount(place, d, minlength=k)
        gs = np.vstack([(d[i][:, None] * scores[i]).sum(axis=0) for i in inside])[1:] if free else np.zeros((k - 1, G))
        size, typical = np.array([w[i] @ w[i] for i in where]), shares @ s ** 2
        value = -(t * log_expit(e) + (1 - t) * log_expit(-e)).sum() + (size @ typical) / (2 * C) + 1e-2 * (b @ b) / 2 + ((s - 1) ** 2).sum() / 2
        return value / n, np.concatenate([gw + w * typical[group] / C, gb + 1e-2 * b, (gs + (s[1:] - 1 + shares[1:, None] * s[1:] * size / C) * free).ravel()]) / n
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    if not done.success and np.abs(done.jac).max() > 1e-4:
        raise RuntimeError(f"no convergence: {done.message}, {np.abs(done.jac).max()}, steps {done.nit}")
    return {"v": done.x, "m": m, "k": k, "group": group, "strengths": np.vstack([np.ones(G), done.x[m + k:].reshape(k - 1, G)])}


def chance(model, Z, place):
    w, b, s = model["v"][:model["m"]], model["v"][model["m"]:model["m"] + model["k"]], model["strengths"]
    e = b[place].copy()
    for g in range(s.shape[1]):
        i = np.flatnonzero(model["group"] == g)
        e += s[place, g] * (Z[:, i] @ w[i])
    return expit(e)


def combine(returns, early):
    return np.column_stack([1 - returns, returns * (1 - early), returns * early])


def fit(X_train, y_train):
    y, place = y_train.to_numpy(), positions_of(kind_of(X_train))
    back, soon = y != "NO", y == "<30"
    held_out = {"whether": {C: np.zeros(len(y)) for C in PENALTIES["whether"]}, "when": {C: np.zeros(len(y)) for C in PENALTIES["when"]}}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        for q, rows, target in (("whether", np.ones(len(train), bool), back), ("when", back[train], soon)):
            start = None
            for C in PENALTIES[q]:
                model = fit_strengths(Z[rows], target[train][rows], place[train][rows], C, start=start)
                start = model["v"]
                held_out[q][C][held] = chance(model, H, place[held])
    tried = {(a, b): choose_factors(y, combine(p, r)) for a, p in held_out["whether"].items() for b, r in held_out["when"].items()}
    best = max(tried, key=lambda k: tried[k][1])
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    return {"columns": columns, "chosen": best, "factors": tried[best][0], "tried": {str(k): v[1] for k, v in tried.items()},
            "whether": fit_strengths(Z, back, place, best[0]), "when": fit_strengths(Z[back], soon[back], place[back], best[1])}


def probabilities(model, X, place=None):
    Z, place = sp.csr_matrix(model["columns"].transform(X)), positions_of(kind_of(X)) if place is None else place
    return combine(chance(model["whether"], Z, place), chance(model["when"], Z, place))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def ranking(y, p):
    back, early = y != "NO", p[:, 2] / (p[:, 1] + p[:, 2] + 1e-15)
    r = 1 - p[:, 0]
    return {"log loss": cross_entropy(y, p), "log loss of whether": float(-np.log(np.where(back, r, 1 - r) + 1e-15).mean()),
            "log loss of when": float(-np.log(np.where(y == "<30", early, 1 - early)[back] + 1e-15).mean()), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), **pairs(y, p)}


def groups_of(columns):
    names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
    return np.array([0 if n.startswith(EARLIER) else 1 if n.startswith(ADMINISTRATIVE) else 2 if n.startswith(("diag_", "number_diagnoses")) else 3 for n in names])


def explain(folds):
    import pandas as pd
    out, scores = {}, [f"score {c}" for c in CLASSES]
    saved = {"no corrections": load(COMPARE_TO[0]), "corrections chosen for each question": load(COMPARE_TO[1])}
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled = {"one strength": np.concatenate([f.class_scores for f in folds]), **{n: s.loc[X.index, scores].to_numpy(float) for n, s in saved.items()}}
    more = {"without strengths, same penalties": [], "strengths for shuffled destinations": [], "strengths for four groups of columns": []}
    names = ["home", *OTHERS]
    for f in folds:
        m, y, random = f.model, f.y_valid.to_numpy(), np.random.default_rng(SEED)
        y0 = f.y_train.to_numpy()
        back, soon = y0 != "NO", y0 == "<30"
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        a, b = positions_of(kind_of(f.X_train)), positions_of(kind_of(f.X_valid))
        found = {"chosen C for whether and when": list(m["chosen"]), "factors": m["factors"], "tried": m["tried"],
                 "strengths": {q: dict(zip(names, m[q]["strengths"][:, 0].tolist())) for q in ("whether", "when")}}

        def both(a, b, **more_options):
            models = [fit_strengths(Z, back, a, m["chosen"][0], **more_options), fit_strengths(Z[back], soon[back], a[back], m["chosen"][1], **more_options)]
            return combine(chance(models[0], H, b), chance(models[1], H, b)), models
        extra = {}
        extra["without strengths, same penalties"], _ = both(a, b, free=False)
        extra["strengths for shuffled destinations"], shuffled = both(random.permutation(a), random.permutation(b))
        extra["strengths for four groups of columns"], grouped = both(a, b, group=groups_of(m["columns"]))
        found["strengths by group: earlier visits, administrative, diagnoses, all others"] = {q: dict(zip(names, g["strengths"].tolist())) for q, g in zip(("whether", "when"), grouped)}
        found["strengths of shuffled destinations"] = [g["strengths"][:, 0].tolist() for g in shuffled]
        for n, p in extra.items():
            more[n].append(p)
        found["ranking"] = {n: ranking(y, p) for n, p in {"one strength": f.class_scores, **{n: s.loc[f.X_valid.index, scores].to_numpy(float) for n, s in saved.items()}, **extra}.items()}
        t = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **ranking(y0, t)}
        out[f"fold {f.number}"] = found
    pooled.update({n: np.concatenate(p) for n, p in more.items()})
    kinds = kind_of(X)
    out["by destination: ROC-AUC <30, log loss"] = {k: {n: [roc_auc_score(label[kinds == k] == "<30", p[kinds == k, 2]), cross_entropy(label[kinds == k], p[kinds == k])] for n, p in pooled.items()} for k in np.unique(kinds)}
    A, readable_names = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], _ = compare_slopes(A, readable_names, kinds, real, pooled)
    return out
