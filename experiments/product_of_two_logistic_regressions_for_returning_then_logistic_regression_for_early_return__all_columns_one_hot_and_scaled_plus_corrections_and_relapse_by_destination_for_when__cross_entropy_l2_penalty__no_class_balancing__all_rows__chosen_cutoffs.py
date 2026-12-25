"""The hidden chance of relapse, learned from whether patients return, is handed to the model of when with one weight for each kind of destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

import experiments.product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as before
from common.folds import inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import brief, choose, choose_factors, make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import add

NAME = "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_and_relapse_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups: among patients who returned, the hidden chance of
relapse says something about when that the model of when without corrections did not know: a higher chance goes with an earlier return at home (slope 0.098, error 0.018) and with a later one after a nursing facility
(-0.085, error 0.030), rehabilitation (-0.340, error 0.077) and another hospital (-0.197, error 0.056). The chance of staying within reach says nothing. This is the first link from the product to when, and it
matters more now than correcting the product once more, which would only refine whether."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same model without the relapse numbers.
Why: (1) relapse is a clock: at home, where every return is a relapse, the more likely it is the sooner it comes; after a transfer early returns are often steps of care, so
the same illness points to a late return. One number for each destination can say this, where separate corrections of every sign of illness are too noisy to be learned from the returning patients.
(2) It is relapse, separated from staying within reach, that carries this, not any score for returning.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if the weight at home is not above the weights of nursing facility and rehabilitation on every fold, or if one weight shared by all
destinations gains half as much log loss of when or more. Reason 2 is wrong if the log-odds of returning from one logistic regression, used in the same way, gain as much log loss of when as relapse does."""
COMPARE_TO = ["product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 4
FREEDOM = [1.0, 10.0, 100.0]    # how much weaker the penalty on the new numbers is than on the other weights
earlier = before.earlier


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def first_models(X, back, C, Cp):
    """Trains the product and one logistic regression for whether; returns a function that gives relapse, reach and returning as log-odds."""
    columns = make_columns(X)
    Z = sp.csr_matrix(columns.fit_transform(X))
    ages = np.array([float(n.split("[")[1].split("-")[0]) / 100 if "__age_[" in n else 0.0 for n in columns.get_feature_names_out()])
    m, plain = earlier.fit_product(Z, back, C), LogisticRegression(C=Cp, max_iter=5000).fit(Z, back)
    v, k = m["v"], m["m"]
    swap = v[:k] @ ages > v[k:2 * k] @ ages        # the part that age lowers more is called staying within reach

    def numbers(X_new):
        H = sp.csr_matrix(columns.transform(X_new))
        a, b = earlier.two_parts(m, H)
        reach, relapse = (b, a) if swap else (a, b)
        return {"relapse": logit(relapse), "reach": logit(reach), "returning": plain.decision_function(H)}
    return numbers


def out_of_fold(X, y, C, Cp):
    """The numbers of every training patient come from models that never saw this patient."""
    out = {n: np.zeros(len(X)) for n in ("relapse", "reach", "returning")}
    for a, b in inner_splits(X, y, 3):
        for n, v in first_models(X.iloc[a], y.iloc[a].to_numpy() != "NO", C, Cp)(X.iloc[b]).items():
            out[n][b] = v
    return out


def scale_of(numbers, back):
    return {n: (float(v[back].mean()), float(v[back].std())) for n, v in numbers.items()}


def widen(A, numbers, scale, kinds, which, freedom, shared=False):
    """Adds each number in `which`, standardised, once for each kind of destination or once for all."""
    if not which:
        return A
    places = [np.ones(len(kinds))] if shared else [(kinds == k).astype(float) for k in KINDS]
    new = [((numbers[n] - scale[n][0]) / scale[n][1] * p)[:, None] for n in which for p in places]
    return sp.hstack([A, sp.csr_matrix(np.hstack(new) * np.sqrt(freedom))], format="csr")


def fit(X_train, y_train):
    """The compared model is trained first, with its own choices. Only then the relapse numbers are added to its model of when."""
    y, kinds = y_train.to_numpy(), kind_of(X_train)
    back, soon = y != "NO", y == "<30"
    base = before.fit(X_train, y_train)
    best = base["best"]
    C, Cp, option = best["whether"], best["plain whether"], best["when"]
    returns, early = np.zeros(len(y)), {r: np.zeros(len(y)) for r in FREEDOM}
    for a, b in inner_splits(X_train, y_train, 3):
        A, B, only = X_train.iloc[a], X_train.iloc[b], back[a]
        inside, outside = out_of_fold(A, y_train.iloc[a], C, Cp), first_models(A, only, C, Cp)(B)
        scale, columns = scale_of(inside, only), make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(A)), sp.csr_matrix(columns.transform(B))
        returns[b] = 1 / (1 + np.exp(-outside["relapse"])) / (1 + np.exp(-outside["reach"]))
        Zw, Hw = add(columns, Z, kinds[a], option[:2]), add(columns, H, kinds[b], option[:2])
        for r in FREEDOM:
            model = before.early_model(option[2]).fit(widen(Zw, inside, scale, kinds[a], ["relapse"], r)[only], soon[a][only])
            early[r][b] = model.predict_proba(widen(Hw, outside, scale, kinds[b], ["relapse"], r))[:, 1]
    loss = {r: before.loss_of(soon[back], p[back]) for r, p in early.items()}
    r = min(loss, key=loss.get)
    factors, score = choose_factors(y, earlier.combine(returns, early[r]))
    inside = out_of_fold(X_train, y_train, C, Cp)
    model = {"base": base, "inside": inside, "scale": scale_of(inside, back), "numbers": first_models(X_train, back, C, Cp), "freedom": r, "loss": loss, "factors": factors, "inner urgency": score}
    return {**model, "when": train_when(model, X_train, y_train, ["relapse"])}


def described(model, X, numbers, which, shared=False):
    base = model["base"]
    Z = add(base["columns"], sp.csr_matrix(base["columns"].transform(X)), kind_of(X), base["best"]["when"][:2])
    return widen(Z, numbers, model["scale"], kind_of(X), which, model["freedom"], shared)


def train_when(model, X, y, which, shared=False):
    back = y.to_numpy() != "NO"
    return before.early_model(model["base"]["best"]["when"][2]).fit(described(model, X, model["inside"], which, shared)[back], y.to_numpy()[back] == "<30")


def probabilities(model, X):
    Z = sp.csr_matrix(model["base"]["columns"].transform(X))
    return earlier.combine(earlier.product(model["base"]["whether"], Z), model["when"].predict_proba(described(model, X, model["numbers"](X), ["relapse"]))[:, 1])


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, y, y0 = f.model, f.y_valid.to_numpy(), f.y_train.to_numpy()
        numbers, returns, there = m["numbers"](f.X_valid), 1 - f.class_scores[:, 0], kind_of(f.X_valid)
        found = {"chosen": {**{q: str(o) for q, o in m["base"]["best"].items()}, "freedom": m["freedom"]}, "inner log loss of when by freedom": {str(k): v for k, v in m["loss"].items()},
                 "inner log loss of when without relapse": m["base"]["loss"]["when"][m["base"]["best"]["when"]], "factors": m["factors"], "inner urgency": m["inner urgency"]}
        answers = {"relapse by destination": f.class_scores}
        variants = {"nothing added": ([], False), "relapse, one weight for all": (["relapse"], True), "returning by destination": (["returning"], False), "reach by destination": (["reach"], False),
                    "relapse and reach by destination": (["relapse", "reach"], False)}
        for n, (which, shared) in variants.items():
            answers[n] = earlier.combine(returns, train_when(m, f.X_train, f.y_train, which, shared).predict_proba(described(m, f.X_valid, numbers, which, shared))[:, 1])
        found["ranking"] = {n: earlier.ranking(y, p) for n, p in answers.items()}
        size = np.sqrt(m["freedom"])
        found["weight of relapse by destination, per standard deviation"] = dict(zip(KINDS, (m["when"].coef_[0][-len(KINDS):] * size).tolist()))
        found["log loss of when by destination: with relapse, without; returning patients"] = {k: [*(earlier.ranking(y[there == k], answers[n][there == k])["log loss of when"] for n in ("relapse by destination", "nothing added")),
            int((y[there == k] != "NO").sum())] for k in KINDS if len(np.unique(y[there == k])) == 3}
        # Could the numbers of the final models differ from the out-of-fold ones the weights were learned on?
        found["average and spread of relapse: training numbers, validation numbers"] = [float(q) for q in (m["inside"]["relapse"].mean(), m["inside"]["relapse"].std(), numbers["relapse"].mean(), numbers["relapse"].std())]
        t = probabilities(m, f.X_train)
        found["training"] = {**brief(f.y_train, choose(t, m["factors"])), **earlier.ranking(y0, t)}
        out[f"fold {f.number}"] = found
    return out
