"""The averaged networks also see where each diagnosis code lies in the order of ICD-9, so neighbouring codes can share what they mean in combination with other columns."""
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

import experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
import experiments.multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as averaged
from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import BEST, codes, final, join, ranking, show
from explorations.what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it import train_version

NAME = "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it`: the little that boosting (not taught, comparison only) adds to the best model falls to 15% when it cannot use the order
of the diagnosis codes, to 48% without any diagnoses and to 34% when it may combine only two columns. All our models see codes as unrelated names. Networks can combine any number of columns, so they lack only the order.
Triples for naive Bayes would change the second gap without the first."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same networks without the levels on every fold.
Why: a single code has too few patients to learn how its meaning changes with other columns. Codes that are neighbours in ICD-9 are related illnesses, so levels of the order let them share this. For the codes alone sharing did not help
(logistic regression with sections and chapters), so the gain must come through combinations.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if levels of codes in a random order gain half as much or more, or if networks without a hidden layer gain as much from the levels."""
COMPARE_TO = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 9]
MEMORY_GB = 8
GPU = True

DIAGNOSES, RANGES = ["diag_1", "diag_2", "diag_3"], 20
plain = network.encoder


def place(codes_, deal=None):
    """Place of a code in ICD-9: its number, then the V and E codes. Missing stays missing. `deal` first replaces each code by another one."""
    def one(v):
        v = (deal or {}).get(v, v)
        if v == "?":
            return np.nan
        return {"V": 1000.0, "E": 2000.0}[v[0]] + float(v[1:]) if v[0] in "VE" else float(v)
    return codes_.map({v: one(v) for v in codes_.unique()}).astype(float)


def edges_of(places):
    """Limits of ranges that hold about the same number of training rows."""
    return np.unique(np.nanquantile(places, np.arange(1, RANGES) / RANGES))


def random_deal(X):
    names = sorted({v for c in DIAGNOSES for v in X[c].unique()} - {"?"})
    return dict(zip(names, np.random.default_rng(SEED).permutation(names)))


class WithLevels:
    """The usual columns, plus one 0/1 column per limit: is the code at or above it?"""

    def __init__(self, X, deal=None):
        self.usual, self.deal = plain(X), deal

    def fit(self, X):
        self.usual.fit(X)
        self.edges = {c: edges_of(place(X[c], self.deal)) for c in DIAGNOSES}
        return self

    def transform(self, X):
        levels = [(place(X[c], self.deal).to_numpy()[:, None] >= e).astype(np.float32) for c, e in self.edges.items()]
        return np.hstack([np.asarray(self.usual.transform(X), dtype=np.float32), *levels])


@contextmanager
def seeing_levels(deal=None):
    make = lambda X: WithLevels(X, deal)
    network.encoder = averaged.encoder = make
    try:
        yield
    finally:
        network.encoder = averaged.encoder = plain


def fit(X_train, y_train):
    with seeing_levels():
        return averaged.fit(X_train, y_train)


def predict(model, X):
    return averaged.predict(model, X)


def closes_the_gap(folds, new, old):
    """Does the best model gain from the new model where it gains nothing from the old one, and is less left for boosting to add? One table of scores for all rows each."""
    index = np.concatenate([f.X_valid.index for f in folds])
    X, y = pd.concat([f.X_valid for f in folds]), pd.concat([f.y_valid for f in folds])
    assert (X.index == index).all()
    boost = np.vstack([train_version(f.X_train, f.y_train, {})[1](f.X_valid) for f in folds])
    best = load(BEST).loc[index][[f"score {c}" for c in CLASSES]].to_numpy(float)
    ends = np.cumsum([0, *(len(f.y_valid) for f in folds)])
    parts, t = [np.arange(a, b) for a, b in zip(ends, ends[1:])], codes(y)
    tables = {"best": best, "old": old.loc[index].to_numpy(float), "new": np.vstack(new), "boosting": boost}
    rows = {}
    for names in (["best"], ["best", "old"], ["best", "new"], ["best", "boosting"], ["best", "new", "boosting"]):
        found = []
        for v in parts:
            a = np.setdiff1d(np.arange(len(t)), v)
            p, _ = join([tables[n] for n in names], t, a, v)
            factors, _ = choose_factors(y.iloc[a], p[a])
            found.append({**final(t[v], p[v], factors), **ranking(t[v], p[v])})
        rows[" + ".join(names)] = found
    out = {f"{k} minus best": show(r, rows["best"]) for k, r in rows.items() if k != "best"}
    out["best + new + boosting minus best + new"] = show(rows["best + new + boosting"], rows["best + new"])
    out["new minus old, alone"] = show([ranking(t[v], tables["new"][v]) for v in parts], [ranking(t[v], tables["old"][v]) for v in parts])
    return out


def explain(folds):
    out, old = {}, load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]]
    seeds = range(SEED, SEED + 8)
    for f in folds:
        m, t = f.model, codes(f.y_valid)
        found = {"chosen": m["chosen"], "factors": m["factors"], "inner urgency": m["inner urgency"], "inner cross-entropy and epochs": m["table"],
                 "training": ranking(codes(f.y_train), averaged.predict(m, f.X_train)[1].astype(float))}

        def run(make, hidden):
            """Same settings for all, 8 starts."""
            torch.cuda.empty_cache()
            columns = make(f.X_train).fit(f.X_train)
            nets = network.train(network.dense(columns, f.X_train), network.codes(f.y_train), hidden, averaged.starts(m["chosen"], seeds), m["chosen"]["epochs"])
            return ranking(t, network.probabilities(nets, network.dense(columns, f.X_valid)).mean(axis=0))

        deal = random_deal(f.X_train)
        kinds = {"codes only": plain, "levels in ICD-9 order": WithLevels, "levels in random order": lambda X: WithLevels(X, deal)}
        for layer, hidden in (("hidden layer", m["chosen"]["hidden"]), ("no hidden layer", ())):
            found[f"same settings, {layer}"] = {k: run(make, hidden) for k, make in kinds.items()}
        out[f"fold {f.number}"] = found
    out["with the best model and boosting"] = closes_the_gap(folds, [f.class_scores.astype(float) for f in folds], old)
    return out
