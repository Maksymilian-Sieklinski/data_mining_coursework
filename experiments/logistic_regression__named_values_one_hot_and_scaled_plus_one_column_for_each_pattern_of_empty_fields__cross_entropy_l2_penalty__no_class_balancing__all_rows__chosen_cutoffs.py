"""Logistic regression that learns every effect inside ways of recording: a level for each pattern of empty fields, and no weight for a single empty field."""
import numpy as np
import scipy.sparse as sp

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PENALTIES, brief, choose, choose_factors, in_order, make_columns, new_classifier)
from experiments.logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    inside_patterns, named, never_seen, short, simple)
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import (
    EMPTY, best, late_missing, pattern_of, returning)
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: most of what the administrative
columns add lies inside patterns of empty fields (0.0098 of 0.0135 ROC-AUC of >30), and one number per pattern regains only 0.0057, so dropping the columns throws away named values to
be rid of the empty fields. Yet on a way of recording never seen, all columns lose more than they gave. Separating the two is more useful now than another way of dropping columns."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: on patients whose whole way of recording was left out of training, ROC-AUC of >30 is higher on every fold than that of logistic regression with all columns.
Why: with all columns, one weight for each empty field must describe the levels of many places, and these weights are added up wrongly for a new combination. Here each pattern has a level of its
own, so the other weights are learned by comparing patients recorded in the same way, and a new pattern simply gets the average level.
Wrong if: ROC-AUC of >30 on ways never seen is equal or lower on any fold. The reason is wrong if leaving out the pattern columns too (named values only) does as well on ways never seen, because
then learning inside patterns adds nothing. It must also not cost anything on known ways: urgency should show no clear difference there."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [3, 5]
MEMORY_GB = 4
FREEDOM = 10    # the penalty on a pattern's level is this much weaker, so that the level goes there and not into other weights


def hide_empty(X):
    return X.assign(**{c: np.where(X[c].isin(codes), "empty", X[c]) for c, codes in EMPTY.items()})


class Columns:
    """One-hot named values and scaled numbers without any column for an empty field, then one column per pattern with at least 50 training rows."""

    def fit(self, X):
        A = hide_empty(X)
        self.columns = make_columns(A).fit(A)
        self.seen = np.array([not n.endswith("_empty") for n in self.columns.get_feature_names_out()])
        kinds, rows = np.unique(pattern_of(X), return_counts=True)
        self.patterns = [k for k, n in zip(kinds, rows) if n >= 50]
        return self

    def transform(self, X):
        G = pattern_of(X)
        levels = np.column_stack([(G == k) * np.sqrt(FREEDOM) for k in self.patterns])
        return sp.hstack([sp.csr_matrix(self.columns.transform(hide_empty(X)))[:, self.seen], sp.csr_matrix(levels)], format="csr")


def fit(X_train, y_train):
    out = {C: np.zeros((len(X_train), 3)) for C in PENALTIES}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = Columns().fit(X_train.iloc[train])
        Z, H, classifier = columns.transform(X_train.iloc[train]), columns.transform(X_train.iloc[held]), new_classifier()
        for C in PENALTIES:
            out[C][held] = in_order(classifier.set_params(C=C).fit(Z, y_train.iloc[train]), H)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y_train, p)
        tried[C] = {"factors": factors, "urgency": score}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = Columns().fit(X_train)
    return {"columns": columns, "classifier": new_classifier().set_params(C=C).fit(columns.transform(X_train), y_train), "factors": tried[C]["factors"], "C": C, "tried": tried}


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def own(C, fitted, average=False):
    """`fitted` keeps the models of one fold, so that each is trained once. With `average`, a pattern without a level gets the average level of the
    training patients instead of zero."""
    def run(A, t, B):
        if len(A) not in fitted:
            columns = Columns().fit(A)
            G = pattern_of(A)
            shares = np.array([(G == k).mean() for k in columns.patterns])
            fitted[len(A)] = columns, new_classifier().set_params(C=C).fit(columns.transform(A), t), shares / shares.sum()
        columns, classifier, shares = fitted[len(A)]
        V = columns.transform(B)
        if average:
            new = ~np.isin(pattern_of(B), columns.patterns)
            V = V + sp.csr_matrix(np.hstack([np.zeros((len(B), V.shape[1] - len(shares))), new[:, None] * shares * np.sqrt(FREEDOM)]))
        return in_order(classifier, V)
    return run


def once(run):
    """Keeps predictions for the same training rows and the same new rows."""
    kept = {}

    def again(A, t, B):
        key = (len(A), len(B), B.index[0], B.index[-1])
        if key not in kept:
            kept[key] = run(A, t, B)
        return kept[key]
    return again


def repaired(run, f, form, patients, rng):
    """The model that never saw a way of recording, then one number learned from some training patients recorded that way."""
    def again(A, t, B):
        g = group_of(B)[0]
        rows = np.flatnonzero(group_of(f.X_train) == g)
        few = np.sort(rng.permutation(rows)[:patients])
        both = run(A, t, f.X_train.iloc[few])
        real = np.array([CLASSES.index(v) for v in f.y_train.iloc[few]])
        return form(run(A, t, B), best(form, both, real))
    return again


def explain(folds):
    saved, out = {k: load(n) for k, n in zip(("all columns", "no administrative columns"), COMPARE_TO)}, {}
    for f in folds:
        m, q, y = f.model, f.class_scores, f.y_valid.to_numpy()
        C, H = m["C"], pattern_of(f.X_valid)
        get = lambda k: saved[k].reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        found = {"chosen C": C, "chosen factors": m["factors"], "tried": {str(k): v for k, v in m["tried"].items()}, "patterns with a level": len(m["columns"].patterns)}
        kinds = {"all columns": get("all columns"), "no administrative columns": get("no administrative columns"), "this model": q, "named values only": named(C, list(EMPTY))(f.X_train, f.y_train, f.X_valid)}
        found["known ways of recording"] = {k: {**short(y, v, m["factors"]), **{f"inside patterns, {s}": a for s, a in inside_patterns(y, v, H).items()}} for k, v in kinds.items()}
        whole, fitted = once(simple(C, lambda X: X)), {}
        zero, average = own(C, fitted), own(C, fitted, average=True)
        models = {"all columns": whole, "this model": zero, "named values only": named(C, list(EMPTY))}
        # Added after the first run: a new pattern got the plain average of 21 levels, not that of the patients. Is that why its log loss and urgency were worse?
        models["this model, new pattern gets the average level of patients"] = average
        for n in (100, 300):
            models[f"this model, then share of missing late returns from {n} patients"] = repaired(zero, f, late_missing, n, np.random.default_rng(SEED))
        models["this model, then shift of returning from 300 patients"] = repaired(zero, f, returning, 300, np.random.default_rng(SEED))
        models["average level, then shift of returning from 300 patients"] = repaired(average, f, returning, 300, np.random.default_rng(SEED))
        models["all columns, then shift of returning from 300 patients"] = repaired(whole, f, returning, 300, np.random.default_rng(SEED))
        models["all columns, then share of missing late returns from 300 patients"] = repaired(whole, f, late_missing, 300, np.random.default_rng(SEED))
        found["never seen way of recording"] = never_seen(f, models, {k: m["factors"] for k in models})
        found["training"] = brief(f.y_train, predict(m, f.X_train)[0])
        w = m["classifier"].coef_[[list(m["classifier"].classes_).index(c) for c in CLASSES]][:, -len(m["columns"].patterns):] * np.sqrt(FREEDOM)
        found["levels of patterns: >30 against NO, <30 against NO"] = {k: [float(w[1, i] - w[0, i]), float(w[2, i] - w[0, i])] for i, k in enumerate(m["columns"].patterns)}
        out[f"fold {f.number}"] = found
    return out
