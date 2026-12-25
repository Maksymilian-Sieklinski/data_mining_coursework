"""A first model predicts the discharge destination. The readmission model gets its probabilities and how surprising the real destination was."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import SEED, inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, make_columns, pairs)
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import ADMINISTRATIVE, KINDS, destination_of, log_chances, surprise

NAME = "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model: the destination can be predicted, mostly from
medical columns, and next to a finished model the surprise still raised ROC-AUC of <30 by 0.0013 on average, positive on every fold. This is the direct
test of the question of this direction inside one readmission model, so it comes before richer descriptions of the fit."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the plain logistic regression on every fold, but by less than half of what the full
corrections for each kind of destination gain (0.0066 on average).
Why: (1) staff who send a patient to an unlikely place know something that no single column says, so the surprise itself carries information.
(2) The gain stays small because the surprise means different things: after a nursing facility surprising patients return early, after
rehabilitation the fitting patients do. One weight cannot express both.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or the average gain is 0.0033 or more. Reason 1 is wrong if a surprise shuffled among patients with the
same destination, or the probabilities without the surprise, give half of the gain or more. Reason 2 is wrong if one weight of the surprise for
each destination does not raise ROC-AUC of <30 further on at least 4 folds, or if the weights for nursing facility and rehabilitation do not have opposite signs."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PENALTIES = [0.01, 0.03, 0.1]                   # C of the readmission model
DESTINATION_PENALTIES = [0.03, 0.1, 0.3, 1.0]   # C of the destination model


def others(X):
    return [c for c in X if c != "discharge_disposition_id"]


def chances_without_own_patient(X, y, C, keep, n_splits=5):
    """Chances for training rows, each from a model that did not see the patient. y only balances the splits, as in every helper."""
    L = np.zeros((len(X), len(KINDS)))
    for a, b in inner_splits(X, y, n_splits):
        L[b] = log_chances(X.iloc[a], X.iloc[b], C, keep)
    return L


def by_destination(V, d):
    """A copy of every column of V for each destination, zero for all other patients."""
    return np.hstack([V * (d == i)[:, None] for i in range(len(KINDS))])


def chances_and_surprise(L, d):
    return np.column_stack([L, surprise(L, d)])


class Extra:
    """The ordinary columns, plus new numbers made from the chances, centred and scaled on the training rows."""
    def __init__(self, describe):
        self.describe = describe

    def fit(self, X, L):
        self.columns = make_columns(X).fit(X)
        self.mean, self.sd = L.mean(0), L.std(0)
        V = self.describe((L - self.mean) / self.sd, L, destination_of(X))
        self.centre, self.scale = V.mean(0), V.std(0) + 1e-9
        return self

    def transform(self, X, L):
        V = self.describe((L - self.mean) / self.sd, L, destination_of(X))
        return sp.hstack([sp.csr_matrix(self.columns.transform(X)), sp.csr_matrix((V - self.centre) / self.scale)], format="csr")


def main_description(S, L, d):    # S: standardised chances, L: chances (logarithms), d: destination
    return chances_and_surprise(L, d)


def fit_with(X, y, describe):
    keep = others(X)
    held = {C: chances_without_own_patient(X, y, C, keep) for C in DESTINATION_PENALTIES}
    d = destination_of(X)
    losses = {C: float(surprise(L, d).mean()) for C, L in held.items()}
    CD = min(losses, key=losses.get)
    out = {C: np.zeros((len(X), 3)) for C in PENALTIES}
    for a, b in inner_splits(X, y, 3):
        A, B = X.iloc[a], X.iloc[b]
        LA, LB = chances_without_own_patient(A, y.iloc[a], CD, keep, 3), log_chances(A, B, CD, keep)
        e = Extra(describe).fit(A, LA)
        Z, V, m = e.transform(A, LA), e.transform(B, LB), LogisticRegression(max_iter=3000, warm_start=True)
        for C in PENALTIES:
            out[C][b] = in_order(m.set_params(C=C).fit(Z, y.iloc[a]), V)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    L = held[CD]
    e = Extra(describe).fit(X, L)
    return {"X": X, "keep": keep, "CD": CD, "L": L, "extra": e, "C": C, "factors": tried[C]["factors"], "tried": tried, "destination losses": losses,
            "classifier": LogisticRegression(C=C, max_iter=3000).fit(e.transform(X, L), y)}


def fit(X_train, y_train):
    return fit_with(X_train, y_train, main_description)


def new_chances(model, X):
    return log_chances(model["X"], X, model["CD"], model["keep"])


def predict(model, X):
    p = in_order(model["classifier"], model["extra"].transform(X, new_chances(model, X)))
    return choose(p, model["factors"]), p


def groups_of(X):
    d, first = destination_of(X), (X["number_inpatient"] == 0).to_numpy()
    return {**{k: d == i for i, k in enumerate(KINDS)}, "home, no earlier inpatient visit": (d == 0) & first, "home, earlier inpatient visit": (d == 0) & ~first}


def ranking(X, y, p):
    y, out = np.asarray(y), {}
    out.update({"ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]), "log loss": cross_entropy(y, p), **pairs(y, p)})
    out["within"] = {k: [roc_auc_score(y[g] == "<30", p[g, 2]), pairs(y[g], p[g])["<30 against >30"]]
                     for k, g in groups_of(X).items() if min((y[g] == c).sum() for c in ("<30", ">30", "NO")) >= 5}
    return out


def shuffle_within(L, d, random):
    """Each patient gets the chances of another patient with the same destination."""
    L = L.copy()
    for i in range(len(KINDS)):
        rows = np.flatnonzero(d == i)
        L[rows] = L[random.permutation(rows)]
    return L


def compare_descriptions(f, variants):
    """The same readmission model, at the chosen penalty, with other new columns. Each variant is (describe, L for training, L for validation)."""
    out, models = {}, {}
    for name, (describe, L, V) in variants.items():
        e = Extra(describe).fit(f.X_train, L)
        m = LogisticRegression(C=f.model["C"], max_iter=3000).fit(e.transform(f.X_train, L), f.y_train)
        out[name], models[name] = ranking(f.X_valid, f.y_valid, in_order(m, e.transform(f.X_valid, V))), (e, m)
    return out, models


def basics(f, V):
    m = f.model
    q = in_order(m["classifier"], m["extra"].transform(f.X_train, m["L"]))
    d, there = destination_of(f.X_train), destination_of(f.X_valid)
    return {"chosen C, C of the destination model": [m["C"], m["CD"]], "factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()},
            "destination losses": {str(c): v for c, v in m["destination losses"].items()},
            "average surprise in training and validation": [surprise(m["L"], d).mean(), surprise(V, there).mean()],
            "ranking": ranking(f.X_valid, f.y_valid, f.class_scores),
            "training": {**brief(f.y_train, choose(q, m["factors"])), **ranking(f.X_train, f.y_train, q)}}


def weights(e_m, start, count):
    """Weights of <30 and of >30 against NO for `count` new columns, per unit of the new column."""
    e, m = e_m
    w = {c: m.coef_[j, -len(e.scale):] / e.scale for j, c in enumerate(m.classes_)}
    return {"<30 against NO": (w["<30"] - w["NO"])[start:start + count], ">30 against NO": (w[">30"] - w["NO"])[start:start + count]}


def explain(folds):
    out = {}
    for f in folds:
        random, m = np.random.default_rng(SEED), f.model
        d, there = destination_of(f.X_train), destination_of(f.X_valid)
        L, V = m["L"], new_chances(m, f.X_valid)
        SL, SV = shuffle_within(L, d, random), shuffle_within(V, there, random)
        only = lambda S, L, d: surprise(L, d)[:, None]
        each = lambda S, L, d: by_destination(surprise(L, d)[:, None], d)
        medical, administrative = ([c for c in m["keep"] if (c in ADMINISTRATIVE) == w] for w in (False, True))
        parts = {n: (chances_without_own_patient(f.X_train, f.y_train, m["CD"], k), log_chances(f.X_train, f.X_valid, m["CD"], k))
                 for n, k in (("medical", medical), ("administrative", administrative))}
        # The true chances stay, only the surprise is shuffled: L holds the true chances and then the shuffled ones.
        k = len(KINDS)
        found, models = compare_descriptions(f, {
            "no new columns": (lambda S, L, d: np.zeros((len(L), 0)), L, V),
            "chances and surprise": (main_description, L, V),
            "chances only": (lambda S, L, d: L, L, V),
            "surprise only": (only, L, V),
            "shuffled surprise only": (only, SL, SV),
            "chances and shuffled surprise": (lambda S, L, d: np.column_stack([L[:, :k], surprise(L[:, k:], d)]), np.hstack([L, SL]), np.hstack([V, SV])),
            "surprise only, one weight for each destination": (each, L, V),
            "surprise from medical columns, one weight for each destination": (each, *parts["medical"]),
            "surprise from administrative columns, one weight for each destination": (each, *parts["administrative"])})
        out[f"fold {f.number}"] = {**basics(f, V), "other descriptions": found,
            "weight of the surprise in this experiment": weights((m["extra"], m["classifier"]), k, 1),
            "weights of the surprise for each destination, in the order of KINDS": weights(models["surprise only, one weight for each destination"], 0, k)}
    return out
