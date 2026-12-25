"""How much could be hidden from us? Combinations of three columns are planted into simulated outcomes, and boosting (not taught, comparison only) must find them in the same way as in the real data."""
import numpy as np

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_and_of_chosen_triples__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import bayes, coarse, coarse_ranges
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import BEST, join, odds, ranking
from explorations.what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it import saved_folds, train_version

NAME = "planted_combinations_of_three_columns__by_how_much_boosting_not_taught_recovers_of_what_the_best_model_misses"
MOTIVATED_BY = """`boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it`: boosting adds only 0.0011 of log loss to the best model. This supports "the data is the limit" only as far as boosting would have
found missing combinations if they existed. Another real model cannot tell this, because nobody knows what is really there; planted combinations of known size can."""
MODE = "FOCUS"
QUESTION = """Boosting is not taught and is used only as a measuring stick. If combinations of three columns that the best model does not know existed, what share of them would joined boosting recover, for a few strong and for many weak ones, small and
large? Fixed before running: if it recovers less than a quarter of plants worth 0.005 of log loss, the small gain on real data says little about hidden combinations; if it recovers more than half, structure of that size can be ruled out. In the
simulation without a plant the gain must be about zero, otherwise the method is wrong."""
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 5
PLANTS = {"nothing": (0, 0.0), "3 strong, small": (3, 0.005), "3 strong, large": (3, 0.02), "100 weak, small": (100, 0.005), "100 weak, large": (100, 0.02)}    # number of triples, log loss they are worth


def tilt(p, whether, when):
    a, b = 1 / (1 + np.exp(-odds(p, "whether") - whether)), 1 / (1 + np.exp(-odds(p, "when") - when))
    return np.column_stack([1 - a, a * (1 - b), a * b])


def explore(X, y):
    random = np.random.default_rng(SEED)
    table = load(BEST).loc[X.index]
    known, folds = tilt(table[[f"score {c}" for c in CLASSES]].to_numpy(float), 0, 0), saved_folds(table)
    with coarse_ranges():
        encoder = bayes.Categories(coarse(X), max(50, int(0.015 * len(X))))
    c = encoder(coarse(X))
    usable = [j for j in range(c.shape[1]) if np.bincount(c[:, j]).max() < 0.9 * len(c)]
    out = {}
    for name, (n, worth) in PLANTS.items():
        # One random value for every combination of values of three columns, separately for whether and when.
        effect = np.zeros((2, len(X)))
        for _ in range(n):
            q = random.choice(usable, 3, replace=False)
            s = [encoder.sizes[j] for j in q]
            effect += random.normal(size=(2, *s))[:, c[:, q[0]], c[:, q[1]], c[:, q[2]]]
        if n:
            effect = (effect - effect.mean(1, keepdims=True)) / effect.std(1, keepdims=True)
        size = 0.0
        value = lambda p: float((p * np.log(p / known)).sum(1).mean())    # log loss that knowing the plant would save
        if n:
            low, high = 0.0, 3.0
            for _ in range(40):
                size = (low + high) / 2
                low, high = (size, high) if value(tilt(known, *(size * effect))) < worth else (low, size)
        truth = tilt(known, *(size * effect))
        t = (random.random(len(X))[:, None] > truth.cumsum(1)[:, :2]).sum(1)
        label = y.copy()
        label[:] = np.array(CLASSES)[t]
        p = np.zeros((len(X), 3))
        for a, v in folds:
            p[v] = train_version(X.iloc[a], label.iloc[a], {})[1](X.iloc[v])
        rows = []
        for a, v in folds:
            r = {k: ranking(t[v], join(members, t, a, v)[0][v]) for k, members in {"best": [known], "best + boosting": [known, p], "truth": [truth]}.items()}
            rows.append({q: (r["best"][q] - r["best + boosting"][q], r["best"][q] - r["truth"][q]) for q in ("log loss", "log loss of whether", "log loss of when, among returning")})
        out[name] = {"planted log loss, exact": value(truth) if n else 0.0, "size of the plant on the log odds": size,
                     **{q: {"recovered by joining boosting": [float(np.mean([r[q][0] for r in rows])), [r[q][0] for r in rows]], "possible with the truth": [float(np.mean([r[q][1] for r in rows])), [r[q][1] for r in rows]],
                            "share recovered": float(np.sum([r[q][0] for r in rows]) / np.sum([r[q][1] for r in rows])) if n else 0.0} for q in rows[0]}}
    return out
