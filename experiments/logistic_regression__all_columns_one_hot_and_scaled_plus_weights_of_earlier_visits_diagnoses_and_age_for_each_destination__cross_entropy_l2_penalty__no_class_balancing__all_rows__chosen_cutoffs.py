"""The plain logistic regression, but four columns about the history of illness get their own weight in each discharge destination: 36 new numbers."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import patients_of
from common.folds import SEED, inner_splits
from experiments import logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as first
from experiments import logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as corrections
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import brief, choose, choose_factors, cross_entropy, in_order, make_columns
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import KINDS, destination_of, log_chances

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
one theme, made mostly of inpatient visits, emergency visits, number of diagnoses and age, held about 80% of the gain of all corrections. slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike:
patients sent home who look like those of a nursing facility already have part of its flat slope, but not all of it. This asks whether naming the theme is enough for prediction, and whether
prediction needs the real destination or only the kind of patient. Adding more themes to a stronger model would raise the score without answering this."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the plain logistic regression on every fold, and on average by at least half of what the full corrections gain (0.0033 of 0.0066).
Why: (1) what a destination changes is mostly how much the history of illness counts: these four columns are enough to say it. (2) It is the real place that does this and not only
the kind of patient sent there. (3) 36 numbers need no first model and are quickly learned, so with few patients they do better than the thousands of corrections.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or the average gain is below 0.0033. Reason 1 is wrong if four other numeric columns (days in hospital, laboratory tests, procedures, medicines) with
weights for each destination give three quarters of the gain or more, or if the gain falls by half or more once the four columns may follow any curve. Reason 2 is wrong if weights by the expected
destination (the chances) give three quarters of the gain or more, or if the real destination adds less than 0.001 to them. Reason 3 is wrong if, with a quarter of the training patients, their
lead over the corrections is not positive on average and larger than with all."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 5

PENALTIES = [0.01, 0.03, 0.1]
HISTORY = ["number_inpatient", "number_emergency", "number_diagnoses", "age"]
OTHERS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"]
K = len(KINDS)


def numbers(X, columns=HISTORY):
    return np.column_stack([X["age"].str.extract(r"(\d+)")[0].astype(float) / 10 if c == "age" else X[c].to_numpy(float) for c in columns])


def main_description(S, L, d):    # S: the four columns, scaled on the training rows
    return first.by_destination(S, d)


def fit(X_train, y_train):
    X, y, out = X_train, y_train, {C: np.zeros((len(X_train), 3)) for C in PENALTIES}
    for a, b in inner_splits(X, y, 3):
        A, B = X.iloc[a], X.iloc[b]
        e = first.Extra(main_description).fit(A, numbers(A))
        Z, V, m = e.transform(A, numbers(A)), e.transform(B, numbers(B)), LogisticRegression(max_iter=3000, warm_start=True)
        for C in PENALTIES:
            out[C][b] = in_order(m.set_params(C=C).fit(Z, y.iloc[a]), V)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    e = first.Extra(main_description).fit(X, numbers(X))
    return {"extra": e, "C": C, "factors": tried[C]["factors"], "tried": tried, "classifier": LogisticRegression(C=C, max_iter=3000).fit(e.transform(X, numbers(X)), y)}


def predict(model, X):
    p = in_order(model["classifier"], model["extra"].transform(X, numbers(X)))
    return choose(p, model["factors"]), p


def soft(S, P):
    """Every column of S times the chance of every destination: the same patients, weighted by where they were expected."""
    return np.hstack([S * P[:, [i]] for i in range(P.shape[1])])


def curves(X, cuts):
    """0/1 columns that let each of the four columns follow any curve, the same for all destinations."""
    return np.hstack([(v[:, None] >= c).astype(float) for v, c in zip(numbers(X).T, cuts)])


def explain(folds):
    out = {}
    for f in folds:
        m, random = f.model, np.random.default_rng(SEED)
        X, W, d = f.X_train, f.X_valid, destination_of(f.X_train)
        keep = first.others(X)
        LT, LV = first.chances_without_own_patient(X, f.y_train, 0.3, keep), log_chances(X, W, 0.3, keep)
        cuts = [np.unique(np.quantile(v, np.linspace(0, 1, 21)))[1:] for v in numbers(X).T]
        cuts[0], cuts[1] = np.arange(1, 7), np.arange(1, 5)    # visits: few values, mostly zero
        parts = lambda M, L: np.hstack([numbers(M), numbers(M, OTHERS), curves(M, cuts), np.exp(L), destination_of(M)[:, None]])
        A, B = parts(X, LT), parts(W, LV)
        n = 8 + sum(len(c) for c in cuts)
        H, O, U, P = slice(0, 4), slice(4, 8), slice(8, n), slice(n, n + K)
        mixed_A, mixed_B = A.copy(), B.copy()
        mixed_A[:, -1], mixed_B[:, -1] = random.permutation(A[:, -1]), random.permutation(B[:, -1])
        hard = lambda S, L, d: first.by_destination(S[:, H], L[:, -1])
        variants = {"no new columns": (lambda S, L, d: np.zeros((len(L), 0)), A, B), "history": (hard, A, B), "history, shuffled destinations": (hard, mixed_A, mixed_B),
                    "four other columns": (lambda S, L, d: first.by_destination(S[:, O], d), A, B), "all eight columns": (lambda S, L, d: first.by_destination(S[:, :8], d), A, B),
                    "history, expected destination": (lambda S, L, d: soft(S[:, H], L[:, P]), A, B),
                    "history, expected and real destination": (lambda S, L, d: np.hstack([soft(S[:, H], L[:, P]), hard(S, L, d)]), A, B),
                    "curves": (lambda S, L, d: L[:, U], A, B), "curves and history": (lambda S, L, d: np.hstack([L[:, U], hard(S, L, d)]), A, B)}
        for j, c in enumerate(HISTORY):
            rest = [i for i in range(4) if i != j]
            variants[f"history without {c}"] = (lambda S, L, d, rest=rest: first.by_destination(S[:, rest], d), A, B)
        found, models = first.compare_descriptions(f, variants)

        # Reason 3: all and a quarter of the training patients, at C = 0.03 for every model.
        who = np.unique(patients_of(X))
        some = np.isin(patients_of(X), random.choice(who, len(who) // 4, replace=False))
        few = {"rows": int(some.sum())}
        for name, r in (("all", np.ones(len(X), bool)), ("a quarter", some)):
            M, y = X[r], f.y_train[r]
            scored = lambda Z, V: first.ranking(W, f.y_valid, in_order(LogisticRegression(C=0.03, max_iter=3000).fit(Z, y), V))
            columns = make_columns(M)
            Z, V = columns.fit_transform(M), columns.transform(W)
            e = first.Extra(main_description).fit(M, numbers(M))
            few[name] = {"plain": scored(Z, V), "history": scored(e.transform(M, numbers(M)), e.transform(W, numbers(W))),
                         **{f"corrections, freedom {q}": scored(corrections.with_corrections(Z, corrections.kind_of(M), q), corrections.with_corrections(V, corrections.kind_of(W), q)) for q in (0.03, 0.1)}}

        # The weights a patient really gets: the common one plus that of the destination, for one standard deviation of the column.
        e, w = m["extra"], first.weights((m["extra"], m["classifier"]), 0, 4 * K)
        names = list(e.columns.get_feature_names_out())
        c = {k: m["classifier"].coef_[j] for j, k in enumerate(m["classifier"].classes_)}
        common = {q: np.array([(c[q[:3]] - c["NO"])[names.index(f"standardscaler__{h}")] if h != "age" else 0.0 for h in HISTORY]) for q in w}    # age is categories in the common part
        q = in_order(m["classifier"], e.transform(X, numbers(X)))
        out[f"fold {f.number}"] = {"chosen C": m["C"], "factors": m["factors"], "tried": {str(k): v for k, v in m["tried"].items()}, "ranking": first.ranking(W, f.y_valid, f.class_scores),
            "training": {**brief(f.y_train, choose(q, m["factors"])), **first.ranking(X, f.y_train, q)}, "other descriptions": found, "few patients": few,
            "total weights of inpatient visits, emergency visits, diagnoses, and extra weight of age": {k: {a: v[i * 4:i * 4 + 4] + common[k] for i, a in enumerate(KINDS)} for k, v in w.items()}}
    return out
