"""What patients who died looked like is learned first. The readmission model gets each patient's likeness to them, with one weight for each destination."""
import numpy as np

from common.folds import SEED
from experiments import logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as first
from explorations.surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model import ADMINISTRATIVE, KINDS, destination_of, surprise

NAME = "logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """surprise_of_the_discharge_destination__by_columns_it_comes_from_and_place_expected_instead: next to the plain model, a higher chance of death or hospice went with
more early returns after going home, with or without care, and with fewer after a nursing facility, rehabilitation or another hospital, in every fold and also when only medical columns were used.
The surprise mixes this with the way of recording, so one medical meaning is tested alone before more numbers are added."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the plain logistic regression on every fold, and on average by at least the 0.0025 that the
surprise with one weight for each destination gave, although only 9 numbers are new and no administrative column is used for them.
Why: (1) being gravely ill means the opposite in different places: at home it ends in an early return, in a facility the patient is cared for or dies there and is
recorded as NO. The plain model must give every sign of grave illness one weight. (2) Patients who died or went to hospice show the model which
columns together mean grave illness; this is more than age, number of diagnoses, days in hospital and earlier inpatient visits.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or the average gain is below 0.0025. Reason 1 is wrong if the weights for <30 against NO are not
higher for home and home with care than for nursing facility, rehabilitation and other hospital on every fold, or if one shared weight gives half of the gain or more. Reason 2 is wrong if those four columns with
weights for each destination give as much, and the chance of dying adds nothing to them on at least 4 folds."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

first.DESTINATION_PENALTIES = [0.1, 0.3]
first.others = lambda X: [c for c in X if c != "discharge_disposition_id" and c not in ADMINISTRATIVE]    # medical columns only
predict = first.predict
DYING = [KINDS.index("hospice"), KINDS.index("died")]
SIMPLE = ["age", "number_diagnoses", "time_in_hospital", "number_inpatient"]


def dying(L, places=DYING):
    return np.log(np.exp(L[:, places]).sum(1))[:, None]


def main_description(S, L, d):
    return first.by_destination(dying(L) + 3.5, d)    # 3.5 is close to minus the average; the column of the destination itself takes the rest


def fit(X_train, y_train):
    return first.fit_with(X_train, y_train, main_description)


def simple(X):
    age = X["age"].str.extract(r"(\d+)")[0].astype(float).to_numpy()
    return np.column_stack([age / 10, *(X[c].to_numpy(float) for c in SIMPLE[1:])])


def explain(folds):
    out = {}
    each = first.by_destination
    for f in folds:
        random, m = np.random.default_rng(SEED), f.model
        d, there = destination_of(f.X_train), destination_of(f.X_valid)
        L, V = m["L"], first.new_chances(m, f.X_valid)
        A, B, k = np.hstack([L, simple(f.X_train)]), np.hstack([V, simple(f.X_valid)]), len(KINDS)
        only = lambda place: (lambda S, L, d: each(L[:, [KINDS.index(place)]] + 2, d))
        found, models = first.compare_descriptions(f, {
            "no new columns": (lambda S, L, d: np.zeros((len(L), 0)), L, V),
            "chance of dying, weights for each destination": (main_description, L, V),
            "chance of dying, one shared weight": (lambda S, L, d: dying(L), L, V),
            "shuffled chance of dying, weights for each destination": (main_description, first.shuffle_within(L, d, random), first.shuffle_within(V, there, random)),
            "surprise from medical columns, weights for each destination": (lambda S, L, d: each(surprise(L, d)[:, None], d), L, V),
            "chance of home, weights for each destination": (only("home"), L, V),
            "chance of a nursing facility, weights for each destination": (only("nursing facility"), L, V),
            "four simple columns, weights for each destination": (lambda S, L, d: each(S[:, k:], d), A, B),
            "four simple columns and chance of dying, weights for each destination": (lambda S, L, d: np.hstack([main_description(S, L[:, :k], d), each(S[:, k:], d)]), A, B)})
        both = "four simple columns and chance of dying, weights for each destination"
        out[f"fold {f.number}"] = {**first.basics(f, V), "other descriptions": found,
            "weights of the chance of dying, in the order of KINDS": first.weights((m["extra"], m["classifier"]), 0, k),
            "weights of the chance of dying next to four simple columns": first.weights(models[both], 0, k),
            "average chance of dying by destination": {n: float(np.exp(dying(V))[there == i].mean()) for i, n in enumerate(KINDS)}}
    return out
