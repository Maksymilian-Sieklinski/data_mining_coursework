"""Two first models: where are such patients sent, and how high is their risk? The final model weighs these numbers differently in each real destination."""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import patients_of
from common.folds import SEED, inner_splits
from experiments import logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as first
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, in_order, make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of, with_corrections
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import KINDS, destination_of, log_chances, surprise

NAME = "logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
the chances reached 0.0055 of the 0.0066 of the full corrections. In its explanation the log-odds of the plain model with a weight for each destination gained
0.0029, and both together more than either. This asks whether they are two separate parts of what a destination changes, which matters more than refining the surprise."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same model with the chances alone.
Why: (1) a destination changes the meaning of the columns in two separate ways: it makes the usual signs of risk count more or less as a whole, and it changes
what it means to look like a patient of another destination. (2) These two are nearly all a destination changes; the thousands of separate corrections
mostly add noise, so 99 numbers do as well, and with fewer patients they do better.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if either part, added to the other, gives less than 0.001 on average, or if the
risk helps as much when it belongs to another patient with the same destination. Reason 2 is wrong if the full corrections, added to the 99 numbers, raise ROC-AUC of
<30 by 0.002 or more, or if with a quarter of the training patients the lead of the 99 numbers over the corrections is not larger than with all."""
COMPARE_TO = ["logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 5

PENALTIES = [0.01, 0.03, 0.1]
CD, CR, K = 0.3, 0.03, len(KINDS)    # penalties of the two first models: the winners of the inner splits in earlier experiments


def risk(A, y, B):
    columns = make_columns(A)
    p = in_order(LogisticRegression(C=CR, max_iter=3000).fit(columns.fit_transform(A), y), columns.transform(B))
    return np.log(p[:, 1:] + 1e-6) - np.log(p[:, :1] + 1e-6)


def new_numbers(A, y, B):
    """Nine chances and two log-odds for the rows of B, from models of the rows of A."""
    return np.hstack([log_chances(A, B, CD, first.others(A)), risk(A, y, B)])


def without_own_patient(X, y, n_splits):
    out = np.zeros((len(X), K + 2))
    for a, b in inner_splits(X, y, n_splits):
        out[b] = new_numbers(X.iloc[a], y.iloc[a], X.iloc[b])
    return out


def main_description(S, L, d):
    return first.by_destination(S, d)


def fit(X_train, y_train):
    X, y, out = X_train, y_train, {C: np.zeros((len(X_train), 3)) for C in PENALTIES}
    for a, b in inner_splits(X, y, 3):
        A, B = X.iloc[a], X.iloc[b]
        LA, LB = without_own_patient(A, y.iloc[a], 3), new_numbers(A, y.iloc[a], B)
        e = first.Extra(main_description).fit(A, LA)
        Z, V, m = e.transform(A, LA), e.transform(B, LB), LogisticRegression(max_iter=3000, warm_start=True)
        for C in PENALTIES:
            out[C][b] = in_order(m.set_params(C=C).fit(Z, y.iloc[a]), V)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    L = without_own_patient(X, y, 5)
    e = first.Extra(main_description).fit(X, L)
    return {"X": X, "y": y, "L": L, "extra": e, "C": C, "CD": CD, "factors": tried[C]["factors"], "tried": tried, "destination losses": {},
            "classifier": LogisticRegression(C=C, max_iter=3000).fit(e.transform(X, L), y)}


def predict(model, X):
    p = in_order(model["classifier"], model["extra"].transform(X, new_numbers(model["X"], model["y"], X)))
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, random = f.model, np.random.default_rng(SEED)
        d, there, L = destination_of(f.X_train), destination_of(f.X_valid), m["L"]
        V = new_numbers(f.X_train, f.y_train, f.X_valid)
        kinds, kinds_there = kind_of(f.X_train), kind_of(f.X_valid)
        SL, SV = first.shuffle_within(L, d, random), first.shuffle_within(V, there, random)
        chances, whose = (lambda S, L, d: first.by_destination(S[:, :K], d)), (lambda S, L, d: first.by_destination(S[:, K:], d))
        none = lambda S, L, d: np.zeros((len(L), 0))
        found, models = first.compare_descriptions(f, {
            "no new columns": (none, L, V), "chances": (chances, L, V), "risk": (whose, L, V), "chances and risk": (main_description, L, V),
            "chances and shuffled risk": (main_description, np.hstack([L[:, :K], SL[:, K:]]), np.hstack([V[:, :K], SV[:, K:]])),
            "chances, risk and surprise": (lambda S, L, d: np.hstack([first.by_destination(S, d), first.by_destination(surprise(L, d)[:, None], d)]), L, V)})

        def corrected(X, y, L, V, kinds, describe, freedom, C=0.03):
            """The full corrections for each kind of destination, with or without the new numbers next to them."""
            e = first.Extra(describe).fit(X, L)
            Z, W = e.transform(X, L), e.transform(f.X_valid, V)
            n = len(e.columns.get_feature_names_out())
            Z, W = (sp.hstack([with_corrections(M[:, :n], k, freedom), M[:, n:]], format="csr") for M, k in ((Z, kinds), (W, kinds_there)))
            return first.ranking(f.X_valid, f.y_valid, in_order(LogisticRegression(C=C, max_iter=3000).fit(Z, y), W))
        found["corrections"] = corrected(f.X_train, f.y_train, L, V, kinds, none, 0.1)
        found["corrections, chances and risk"] = corrected(f.X_train, f.y_train, L, V, kinds, main_description, 0.1)
        found["corrections and surprise"] = corrected(f.X_train, f.y_train, L, V, kinds, lambda S, L, d: first.by_destination(surprise(L, d)[:, None], d), 0.1)

        # A quarter of the training patients: the first models are trained on them alone too.
        who = np.unique(patients_of(f.X_train))
        some = np.isin(patients_of(f.X_train), random.choice(who, len(who) // 4, replace=False))
        X, y = f.X_train[some], f.y_train[some]
        L4, V4 = without_own_patient(X, y, 5), new_numbers(X, y, f.X_valid)
        few = {n: corrected(X, y, L4, V4, kinds[some], describe, r) for n, describe, r in (
            ("plain", none, 0), ("chances and risk", main_description, 0), ("corrections, freedom 0.1", none, 0.1), ("corrections, freedom 0.03", none, 0.03))}
        # Added after the first run: few patients did not favour the 99 numbers. Were the first models too poor? Here only the final model has few patients.
        few["chances and risk from first models of all patients"] = corrected(X, y, L[some], V, kinds[some], main_description, 0)
        # Added after the first run: how much does the usual risk count in each destination? 1 is as much as the plain model says.
        a, b, t = L[:, K], L[:, K + 1], f.y_train.to_numpy()
        slopes = {}
        for i, k in enumerate(KINDS):
            g = d == i
            r = g & (t != "NO")
            if min((t[g] == c).sum() for c in ("NO", ">30", "<30")) >= 20:
                slopes[k] = [float(LogisticRegression(C=1e6, max_iter=3000).fit(v[q][:, None], u[q]).coef_[0, 0])
                             for v, u, q in ((np.logaddexp(a, b), t != "NO", g), (b - a, t == "<30", r))]
        w = first.weights((m["extra"], m["classifier"]), 0, K * (K + 2))
        names = [*(f"chance of {k}" for k in KINDS), "log-odds of >30", "log-odds of <30"]
        out[f"fold {f.number}"] = {**first.basics(f, V), "other descriptions": found, "slope of the usual risk for returning, and for <30 against >30 among those who return": slopes, "a quarter of the training patients": {"rows": int(some.sum()), **few},
            "weights: real destination, then new number": {c: {a: dict(zip(names, v[i * (K + 2):(i + 1) * (K + 2)])) for i, a in enumerate(KINDS)} for c, v in w.items()}}
    return out
