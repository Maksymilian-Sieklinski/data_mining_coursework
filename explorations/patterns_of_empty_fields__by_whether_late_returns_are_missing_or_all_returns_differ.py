"""Does a pattern of empty fields remove late returns only, or change returning as a whole?"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    in_order, make_columns, new_classifier)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of

NAME = "patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ"
MOTIVATED_BY = """`linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`
found NO at 0.70 and >30 at 0.19 for one pattern of empty fields and 0.47 and 0.44 for another, while <30 hardly moved, but it did not hold the
patients fixed. What the pattern does must be known before asking how much is lost on a new pattern, because it decides what a remedy could be."""
MODE = "BROAD"
QUESTION = """With the patient held fixed by a model without administrative columns, which single number per pattern describes the outcomes best on new patients?
If late returns are missing, it multiplies the probability of >30, gives the rest to NO and leaves <30 alone. If patients or their habits differ, it shifts the odds
of returning, so <30 and >30 move together. Expected: the first wins on every fold for patients sent home, and after a transfer a shift of timing is also needed."""
MEMORY_GB = 4
EMPTY = {"payer_code": ["?"], "medical_specialty": ["?"], "admission_type_id": ["5", "6", "8"], "admission_source_id": ["9", "15", "17", "20", "21"], "weight": ["?"]}
LETTERS = "PSTOW"    # payer, specialty, type, origin (admission source), weight; a dash means that the field is empty
C = 0.03             # the best inner log loss of the plain logistic regression on all 5 folds
FEWEST = 200


def pattern_of(X):
    return np.array(["".join(v) for v in zip(*(np.where(X[c].isin(codes), "-", l) for l, (c, codes) in zip(LETTERS, EMPTY.items())))])


def place_of(X):
    kinds = kind_of(X)
    return np.where(np.isin(kinds, ["home", "home with care"]), "home", np.where(kinds == "died, hospice, unknown or other", "other", "transferred"))


def shift(p, a):
    return 1 / (1 + np.exp(-(np.log(p + 1e-9) - np.log(1 - p + 1e-9) + a)))


def late_missing(p, a):
    late = np.minimum(p[:, 1] * np.exp(a), 0.98 * (1 - p[:, 2]))
    return np.column_stack([1 - p[:, 2] - late, late, p[:, 2]])


def late_odds(p, a):
    late = (1 - p[:, 2]) * shift(p[:, 1] / (1 - p[:, 2]), a)
    return np.column_stack([1 - p[:, 2] - late, late, p[:, 2]])


def returning(p, a):
    back = shift(1 - p[:, 0], a)
    return np.column_stack([1 - back, p[:, 1:] * (back / (1 - p[:, 0]))[:, None]])


def timing(p, a):
    back = 1 - p[:, 0]
    early = back * shift(p[:, 2] / back, a)
    return np.column_stack([p[:, 0], back - early, early])


def early_only(p, a):
    early = shift(p[:, 2], a)
    return np.column_stack([p[:, :2] * ((1 - early) / (1 - p[:, 2]))[:, None], early])


FORMS = {"late returns missing: >30 multiplied, rest to NO": late_missing, "odds of >30 against NO, <30 fixed": late_odds,
         "odds of returning, timing fixed": returning, "timing, returning fixed": timing, "odds of <30 only": early_only}


def losses(p, t):
    return -np.log(np.maximum(p[np.arange(len(t)), t], 1e-9))


def best(form, p, t):
    return minimize_scalar(lambda a: losses(form(p, a), t).mean(), bounds=(-3, 3), method="bounded").x


def patient_model(X, y, train, new):
    """Probabilities for the training rows from inner folds, and for the new rows, without any administrative column."""
    A, B, t = X.iloc[train].drop(columns=list(EMPTY)), X.iloc[new].drop(columns=list(EMPTY)), y.iloc[train]
    P = np.zeros((len(A), 3))
    for a, b in inner_splits(A, t, 3):
        columns = make_columns(A)
        m = new_classifier().set_params(C=C).fit(columns.fit_transform(A.iloc[a]), t.iloc[a])
        P[b] = in_order(m, columns.transform(A.iloc[b]))
    columns = make_columns(A)
    m = new_classifier().set_params(C=C).fit(columns.fit_transform(A), t)
    return P, in_order(m, columns.transform(B))


def compare(P, t, G, Q, u, H):
    """Fits one number per group on the training rows and returns the loss of every new row under each form."""
    out = {"no pattern": losses(Q, u)}
    settings = {k: Q.copy() for k in [*FORMS, "two numbers: returning and timing"]}
    numbers = {}
    for g in np.unique(G):
        a, b = G == g, H == g
        if a.sum() < FEWEST or not b.any():
            continue
        numbers[g] = {k: best(f, P[a], t[a]) for k, f in FORMS.items()}
        for k, f in FORMS.items():
            settings[k][b] = f(Q[b], numbers[g][k])
        settings["two numbers: returning and timing"][b] = timing(returning(Q[b], numbers[g]["odds of returning, timing fixed"]), numbers[g]["timing, returning fixed"])
    return {**out, **{k: losses(q, u) for k, q in settings.items()}}, numbers


def explore(X, y):
    t = y.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    G, place, rng = pattern_of(X), place_of(X), np.random.default_rng(SEED)
    pooled, gains, numbers = np.zeros((len(X), 3)), {}, {}
    folds = outer_folds(X, y)
    for i, (train, new) in enumerate(folds):
        P, Q = patient_model(X, y, train, new)
        pooled[new] = Q
        both = np.char.add(np.char.add(G, " "), place)
        mixed = both.copy()
        for k in np.unique(place):
            mixed[place == k] = rng.permutation(both[place == k])
        for name, groups in (("one number per pattern", G), ("one number per pattern and place", both), ("shuffled patterns, per pattern and place", mixed)):
            loss, found = compare(P, t[train], groups[train], Q, t[new], groups[new])
            numbers[f"{name}, fold {i + 1}"] = found if name == "one number per pattern" else None
            for where in ("everybody", "home", "transferred", "other"):
                use = np.ones(len(new), bool) if where == "everybody" else place[new] == where
                for k, v in loss.items():
                    gains.setdefault(f"{name}, {where}", {}).setdefault(k, []).append(float((loss["no pattern"] - v)[use].mean() * 1000))
    out = {"letters": "P payer, S specialty, T type, O admission source, W weight; dash = empty",
           "gain in validation log loss over no pattern, times 1000, one value per fold": gains, "numbers per pattern (logarithms)": {k: v for k, v in numbers.items() if v}}

    # What each pattern looks like once the patient is held fixed: observed divided by expected.
    def ratios(rows):
        O, E = np.array([(t[rows] == c).sum() for c in range(3)]), pooled[rows].sum(axis=0)
        error = np.sqrt((pooled[rows] * (1 - pooled[rows])).sum(axis=0)) / E
        return {"rows": int(rows.sum()), "observed shares NO, >30, <30": O / rows.sum(), "observed over expected NO, >30, <30": O / E, "errors": error}

    names = [g for g, n in pd.Series(G).value_counts().items() if n >= FEWEST]
    out["patterns"] = {g: {"all": ratios(G == g), **{k: ratios((G == g) & (place == k)) for k in ("home", "transferred") if ((G == g) & (place == k)).sum() >= 100}} for g in names}
    # Shape: if a fixed share of late returns is missing, the ratio of >30 is the same for low and high risk patients.
    risk = pooled[:, 1]
    third = np.digitize(risk, np.quantile(risk, [1 / 3, 2 / 3]))
    out["by third of expected >30"] = {g: [ratios((G == g) & (third == k)) for k in range(3)] for g in names if (G == g).sum() >= 500}
    # The past is recorded before the visit: missing follow-up must not lower it, another hospital or patient would.
    out["history: mean earlier inpatient, outpatient, emergency visits, share with an earlier inpatient visit, mean age, days in hospital"] = {
        g: [*X.loc[G == g, ["number_inpatient", "number_outpatient", "number_emergency"]].mean(), (X.loc[G == g, "number_inpatient"] > 0).mean(),
            X.loc[G == g, "age"].str.extract(r"(\d+)")[0].astype(int).mean() + 5, X.loc[G == g, "time_in_hospital"].mean()] for g in names}
    return out
