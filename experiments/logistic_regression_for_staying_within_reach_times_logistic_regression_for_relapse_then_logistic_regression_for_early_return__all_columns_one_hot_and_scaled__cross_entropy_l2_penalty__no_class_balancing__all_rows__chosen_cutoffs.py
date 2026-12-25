"""Whether a patient returns is a product of two hidden chances (still within reach, and ill again); when is a separate question."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable

NAME = "logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died: writing the chance of returning as a product of two
logistic regressions beat hundreds of corrections per destination on whether patients return (log loss 0.6295 against 0.6321) and reproduced 77 to 92% of the fading
effects of age, number of diagnoses and earlier inpatient visits. That was only half of the task. This turns it into a model of the three classes, which
matters more now than a better model of when patients return."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the model with two separate questions, which differs only in this product.
Why: a patient is only recorded as returning if he is ill again AND can still come back to these hospitals. (1) Signs of grave illness and old age raise the first
and lower the second. One logistic regression must add them up to one weight; a product keeps them apart, and the weight a patient really gets then
depends on how much of the second is left. (2) It is this AND that matters, not just having twice as many weights.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if age and number of diagnoses do not have opposite signs in the two parts on every fold.
Reason 2 is wrong if two parts joined by OR (a patient returns if either happens), with the same number of weights, gain half as much log loss or more."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end",
        "logistic_regression__number_levels_plus_products_of_common_columns__cross_entropy_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 4
WHETHER_C, WHEN_C = [0.003, 0.01, 0.03, 0.1], [0.003, 0.01, 0.03, 0.1]


def fit_product(Z, target, C, start=None, seed=0):
    """P(target) = sigmoid(e1) x sigmoid(e2), by maximum likelihood with an L2 penalty on both sets of weights. Small random weights break the tie."""
    Z = sp.csr_matrix(Z)
    Zt, (n, m) = Z.T.tocsr(), Z.shape
    if start is None:
        start = np.concatenate([0.05 * np.random.default_rng(SEED + seed).normal(size=2 * m), [2.0, 0.0]])

    def loss(v):
        e1, e2 = Z @ v[:m] + v[-2], Z @ v[m:2 * m] + v[-1]
        a, b = expit(e1), expit(e2)
        p = a * b
        rest = np.maximum(1 - p, 1e-12)
        value = -np.where(target, log_expit(e1) + log_expit(e2), np.log(rest)).sum() + (v[:-2] @ v[:-2]) / (2 * C)
        g1, g2 = np.where(target, 1 - a, -p * (1 - a) / rest), np.where(target, 1 - b, -p * (1 - b) / rest)
        return value / n, np.concatenate([-(Zt @ g1) + v[:m] / C, -(Zt @ g2) + v[m:2 * m] / C, [-g1.sum(), -g2.sum()]]) / n
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    if not done.success:
        raise RuntimeError(done.message)
    return {"v": done.x, "m": m, "loss": float(done.fun)}


def two_parts(model, Z):
    v, m = model["v"], model["m"]
    return expit(Z @ v[:m] + v[-2]), expit(Z @ v[m:2 * m] + v[-1])


def product(model, Z):
    a, b = two_parts(model, Z)
    return a * b


def combine(returns, early):
    return np.column_stack([1 - returns, returns * (1 - early), returns * early])


def early_model(C):
    return LogisticRegression(C=C, max_iter=5000, warm_start=True)


def fit(X_train, y_train):
    y = y_train.to_numpy()
    back, soon = y != "NO", y == "<30"
    whether, when = {C: np.zeros(len(y)) for C in WHETHER_C}, {C: np.zeros(len(y)) for C in WHEN_C}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        only, two = back[train], early_model(1)
        for C in WHETHER_C:
            whether[C][held] = product(fit_product(Z, back[train], C), H)
        for C in WHEN_C:
            when[C][held] = two.set_params(C=C).fit(Z[only], soon[train][only]).predict_proba(H)[:, 1]
    tried = {(a, b): choose_factors(y, combine(whether[a], when[b])) for a in WHETHER_C for b in WHEN_C}
    best = max(tried, key=lambda k: tried[k][1])
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    return {"columns": columns, "whether": fit_product(Z, back, best[0]), "when": early_model(best[1]).fit(Z[back], soon[back]), "chosen": best,
            "factors": tried[best][0], "tried": {str(k): v[1] for k, v in tried.items()}}


def probabilities(model, X):
    Z = sp.csr_matrix(model["columns"].transform(X))
    return combine(product(model["whether"], Z), model["when"].predict_proba(Z)[:, 1])


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def ranking(y, p):
    back, r, early = y != "NO", 1 - p[:, 0], p[:, 2] / (p[:, 1] + p[:, 2] + 1e-15)
    return {"log loss": cross_entropy(y, p), "log loss of whether": float(-np.log(np.where(back, r, 1 - r) + 1e-15).mean()),
            "log loss of when": float(-np.log(np.where(y == "<30", early, 1 - early)[back] + 1e-15).mean()),
            "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC >30": roc_auc_score(y == ">30", p[:, 1]), "ROC-AUC NO": roc_auc_score(~back, p[:, 0]), **pairs(y, p)}


def explain(folds):
    import pandas as pd
    out, scores = {}, [f"score {c}" for c in CLASSES]
    saved = {"two separate questions": load(COMPARE_TO[0]), "corrections per destination": load(COMPARE_TO[1]), "one network": load(USES[0]), "chosen products": load(USES[1])}
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled = {"product of two parts": np.concatenate([f.class_scores for f in folds]), **{n: s.loc[X.index, scores].to_numpy(float) for n, s in saved.items()}}
    more = {}
    for f in folds:
        m, y, y0 = f.model, f.y_valid.to_numpy(), f.y_train.to_numpy()
        back, soon = y0 != "NO", y0 == "<30"
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        names = [n.split("__", 1)[1] for n in m["columns"].get_feature_names_out()]
        early, (Ca, Cb) = m["when"].predict_proba(H)[:, 1], m["chosen"]
        found = {"chosen C for whether and when": [Ca, Cb], "factors": m["factors"], "tried": m["tried"]}

        # Reason 1: weights in both parts. The part that age lowers more is called staying within reach.
        v, k = m["whether"]["v"], m["whether"]["m"]
        ages = np.array([float(n.split("[")[1].split("-")[0]) if n.startswith("age_[") else 0.0 for n in names])
        order = (0, 1) if v[:k] @ ages < v[k:2 * k] @ ages else (1, 0)
        reach, ill = (v[:k], v[k:2 * k]) if order == (0, 1) else (v[k:2 * k], v[:k])
        shown = [i for i, n in enumerate(names) if n.startswith(("number_", "time_", "num_", "age_", "discharge_disposition_id", "admission_type_id"))]
        found["weights on staying within reach, on relapse"] = {names[i]: [reach[i], ill[i]] for i in shown}
        a, b = np.array(two_parts(m["whether"], H))[list(order)]
        places = kind_of(f.X_valid)
        found["average chance of staying within reach, of relapse, by destination"] = {n: [float(a[places == n].mean()), float(b[places == n].mean())] for n in np.unique(places)}
        found["loss from two other starts"] = [m["whether"]["loss"]] + [fit_product(Z, back, Ca, seed=s)["loss"] for s in (1, 2)]

        # Reason 2: the same number of weights joined by OR: NO needs both parts, so the product is fitted to NO.
        extra = {}
        extra["two parts joined by OR"] = combine(1 - product(fit_product(Z, ~back, Ca), H), early)
        extra["one part, same penalties"] = combine(LogisticRegression(C=0.1, max_iter=5000).fit(Z, back).predict_proba(H)[:, 1], early)
        # Which columns need two weights? The second part loses them.
        for n, start in {"destination": ("discharge_",), "age": ("age_",), "earlier visits": ("number_inpatient", "number_emergency", "number_outpatient"),
                         "way of recording": ("payer_", "medical_specialty", "admission_"), "diagnoses": ("diag_", "number_diagnoses")}.items():
            keep = np.array([not q.startswith(start) for q in names], float)
            # Weights of the removed columns stay at 0 in the reach part, because its copy of these columns is empty.
            extra[f"reach without {n}"] = combine(product(fit_reduced(Z, back, Ca, keep), H), early)
        # Ideas for later: the same product for when, and the part of the way as extra information for when.
        extra["product for when too"] = combine(product(m["whether"], H), product(fit_product(Z[back], soon[back], Cb), H))
        for n, p in extra.items():
            more.setdefault(n, []).append(p)
        found["ranking"] = {n: ranking(y, p) for n, p in {"product of two parts": f.class_scores, **{n: s.loc[f.X_valid.index, scores].to_numpy(float) for n, s in saved.items()}, **extra}.items()}
        t = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **ranking(y0, t)}
        out[f"fold {f.number}"] = found
    pooled.update({n: np.concatenate(p) for n, p in more.items()})
    kinds = kind_of(X)
    out["by destination: ROC-AUC <30, log loss, ROC-AUC of returning"] = {k: {n: [roc_auc_score(label[kinds == k] == "<30", p[kinds == k, 2]), cross_entropy(label[kinds == k], p[kinds == k]),
        roc_auc_score(label[kinds == k] != "NO", 1 - p[kinds == k, 0])] for n, p in pooled.items()} for k in np.unique(kinds)}
    A, readable_names = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], _ = compare_slopes(A, readable_names, kinds, real, {n: pooled[n] for n in ("product of two parts", "two separate questions", "corrections per destination", "two parts joined by OR", "one network", "chosen products")})
    return out


def fit_reduced(Z, target, C, keep):
    """The product, where the first part cannot use the columns with keep = 0. Such weights start at 0 and get no push."""
    Zt, (n, m) = Z.T.tocsr(), Z.shape
    start = np.concatenate([0.05 * np.random.default_rng(SEED).normal(size=2 * m), [2.0, 0.0]])
    start[:m] *= keep

    def loss(v):
        e1, e2 = Z @ (v[:m] * keep) + v[-2], Z @ v[m:2 * m] + v[-1]
        a, b = expit(e1), expit(e2)
        p, rest = a * b, np.maximum(1 - a * b, 1e-12)
        value = -np.where(target, log_expit(e1) + log_expit(e2), np.log(rest)).sum() + (v[:-2] @ v[:-2]) / (2 * C)
        g1, g2 = np.where(target, 1 - a, -p * (1 - a) / rest), np.where(target, 1 - b, -p * (1 - b) / rest)
        return value / n, np.concatenate([-(Zt @ g1) * keep + v[:m] / C, -(Zt @ g2) + v[m:2 * m] / C, [-g1.sum(), -g2.sum()]]) / n
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    return {"v": done.x, "m": m, "loss": float(done.fun)}
