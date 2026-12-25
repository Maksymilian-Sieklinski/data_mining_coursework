"""The readmission model gets the chances of all destinations, with their own weights for each real destination."""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression

from common.folds import SEED, inner_splits
from experiments import logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as first
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import in_order, make_columns
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import ADMINISTRATIVE, KINDS, destination_of, log_chances, surprise

NAME = "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
one weight for the surprise in each destination gained twice as much as one shared weight, and shuffled surprise gained nothing. The surprise only says how
unlikely the real place was, not which place was expected instead. In surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model
all chances with own weights for each destination added twice as much as the surprise, so this comes before other ways to use the surprise."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the plain logistic regression on every fold, and on average by at least half of what the full
corrections gain (0.0033 of 0.0066), with 81 new numbers instead of about 4,000.
Why: (1) what matters is not only that a destination was unlikely but which one was expected instead, and that means something else in each destination.
(2) The effects of columns change between destinations mainly along the directions that separate the destinations: the patients for whom the common
weights are wrong are those who look like patients of another destination.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or the average gain is below 0.0033. Reason 1 is wrong if chances shuffled within the destination give
half of the gain or more, or if the surprise alone with a weight for each destination gives as much on average. Reason 2 is wrong if nine directions that
know nothing of the destination (the first principal components), or the two log-odds of the plain readmission model, give as much with their own weights for each destination."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 8]
MEMORY_GB = 6

first.DESTINATION_PENALTIES = [0.3]    # the winner of the inner splits in all 5 folds of the earlier experiment
predict = first.predict


def main_description(S, L, d):
    return first.by_destination(S, d)


def fit(X_train, y_train):
    return first.fit_with(X_train, y_train, main_description)


def log_odds_of_plain_model(f):
    """For training rows from models that did not see the patient, for validation rows from all training rows."""
    def one(A, y, B):
        columns = make_columns(A)
        p = in_order(LogisticRegression(C=0.03, max_iter=3000).fit(columns.fit_transform(A), y), columns.transform(B))
        return np.log(p[:, 1:] + 1e-6) - np.log(p[:, :1] + 1e-6)
    X, y = f.X_train, f.y_train
    out = np.zeros((len(X), 2))
    for a, b in inner_splits(X, y, 5):
        out[b] = one(X.iloc[a], y.iloc[a], X.iloc[b])
    return out, one(X, y, f.X_valid)


def explain(folds):
    out, k = {}, len(KINDS)
    for f in folds:
        random, m = np.random.default_rng(SEED), f.model
        d, there = destination_of(f.X_train), destination_of(f.X_valid)
        L, V = m["L"], first.new_chances(m, f.X_valid)
        medical, administrative = ([c for c in m["keep"] if (c in ADMINISTRATIVE) == w] for w in (False, True))
        parts = {n: (first.chances_without_own_patient(f.X_train, f.y_train, m["CD"], c), log_chances(f.X_train, f.X_valid, m["CD"], c))
                 for n, c in (("medical", medical), ("administrative", administrative))}
        columns = make_columns(f.X_train[m["keep"]])
        Z = columns.fit_transform(f.X_train[m["keep"]])
        pca = TruncatedSVD(k, random_state=SEED).fit(Z)
        P, Q = pca.transform(Z), pca.transform(columns.transform(f.X_valid[m["keep"]]))
        R, T = log_odds_of_plain_model(f)
        found, models = first.compare_descriptions(f, {
            "no new columns": (lambda S, L, d: np.zeros((len(L), 0)), L, V),
            "chances, weights for each destination": (main_description, L, V),
            "shuffled chances, weights for each destination": (main_description, first.shuffle_within(L, d, random), first.shuffle_within(V, there, random)),
            "surprise only, weights for each destination": (lambda S, L, d: first.by_destination(surprise(L, d)[:, None], d), L, V),
            "nine principal components, weights for each destination": (main_description, P, Q),
            "log-odds of the plain model, weights for each destination": (main_description, R, T),
            "log-odds of the plain model and chances, weights for each destination": (main_description, np.hstack([R, L]), np.hstack([T, V])),
            "chances from medical columns, weights for each destination": (main_description, *parts["medical"]),
            "chances from administrative columns, weights for each destination": (main_description, *parts["administrative"])})
        w = first.weights((m["extra"], m["classifier"]), 0, k * k)
        out[f"fold {f.number}"] = {**first.basics(f, V), "other descriptions": found,
            "weights of the chances (per standard deviation): real destination, then expected destination": {
                c: {a: dict(zip(KINDS, v[i * k:(i + 1) * k])) for i, a in enumerate(KINDS)} for c, v in w.items()}}
    return out
