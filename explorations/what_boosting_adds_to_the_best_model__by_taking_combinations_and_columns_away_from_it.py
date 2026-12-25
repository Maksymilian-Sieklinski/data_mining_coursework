"""Boosting (not taught, comparison only) adds a little to the best model. Take one ability or one group of columns away from it at a time: which one carries what it adds?"""
import numpy as np

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.predictions import load
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import (
    BEST, DIAGNOSES, NUMBERS, Columns, booster, codes, final, groups_of, join, ranking, show)

NAME = "what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it"
MOTIVATED_BY = """`boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it`: boosting is worse than the best model on all folds, but joined with it lowers log loss on all 5 folds (0.0011), while no taught model adds
anything. The gain is below the limit fixed beforehand (1.2% more explained instead of 5%), but it is real enough to ask what it is. Boosting differs from the taught models in three ways: combinations of three and more
columns, thresholds, and diagnosis codes used as ordered numbers (every fold preferred to keep at most 7 codes as categories). Joining more models would not tell these apart."""
MODE = "FOCUS"
QUESTION = """Boosting is not taught and is used only to understand the best model. Which ability or which columns carry what it adds to the best model? Fixed before running, each a version of the same boosting
with something taken away, joined with the best model in the same way. If combinations of three or more columns are the blind spot, boosting limited to pairs adds less than half of what full boosting adds. If the order of the
diagnosis codes is the blind spot, boosting that sees codes only as categories adds less than half. If neither does, the gain is not one missing ability. A version loses something only if its join is worse than that of
full boosting on all 5 folds."""
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 5

# Close to what was chosen in the 5 folds of the tuned boosting; only the number of rounds is chosen again, for each version.
SETTINGS = {"max_leaf_nodes": 32, "min_samples_leaf": 100, "l2_regularization": 30.0, "max_features": 0.2, "codes kept": 7}
RATE, SEEDS = 0.05, 2
ADMINISTRATIVE = ["weight", "payer_code", "medical_specialty", "admission_type_id", "admission_source_id"]
EARLIER = ["number_inpatient", "number_outpatient", "number_emergency"]
STAY = [c for c in NUMBERS if c not in EARLIER]


def drugs(X):
    names = list(X)
    return names[names.index("metformin"):names.index("change")]


VERSIONS = {"full": {}, "each column alone": {"interaction_cst": "no_interactions"}, "combinations of at most two columns": {"interaction_cst": "pairwise"},
            "diagnosis codes only as categories": {"kept": 200, "no order": True}, "without diagnoses": {"drop": lambda X: DIAGNOSES},
            "without administrative columns": {"drop": lambda X: ADMINISTRATIVE}, "without drugs": {"drop": drugs}, "without numbers of the stay": {"drop": lambda X: STAY},
            "without earlier visits": {"drop": lambda X: EARLIER}}


def train_version(X, y, how, seeds=SEEDS, settings=SETTINGS, rate=RATE):
    settings = {**settings, "codes kept": how.get("kept", settings["codes kept"])}
    limit = {k: v for k, v in how.items() if k == "interaction_cst"}

    def prepare(rows):
        columns = Columns(settings["codes kept"]).fit(rows)
        gone = [*(how["drop"](X) if "drop" in how else []), *([c + " as number" for c in DIAGNOSES] if "no order" in how else [])]
        gone += [c + " as number" for c in gone if c in DIAGNOSES]
        return lambda W: columns.transform(W).drop(columns=gone)

    t = codes(y)
    a, b = inner_splits(X, y, 5)[0]
    see = prepare(X.iloc[a])
    trial = booster(settings, rate, 0, 4000, early_stopping=True, scoring="loss", n_iter_no_change=40, **limit).fit(see(X.iloc[a]), t[a], X_val=see(X.iloc[b]), y_val=t[b])
    rounds = int((-trial.validation_score_).argmin()) or 1
    see = prepare(X)
    Z = see(X)
    models = [booster(settings, rate, s, rounds, early_stopping=False, **limit).fit(Z, t) for s in range(seeds)]
    return rounds, lambda W: np.mean([m.predict_proba(see(W)) for m in models], axis=0)


def pieces(t, p):
    each, back = -np.log(np.maximum(p[np.arange(len(t)), t], 1e-9)), t > 0
    whether = -np.log(np.maximum(np.where(back, 1 - p[:, 0], p[:, 0]), 1e-9))
    return {"whether": whether, "when": each - whether}


def saved_folds(table):
    fold = table["fold"].to_numpy()
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]


def explore(X, y):
    from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
    t = codes(y)
    table = load(BEST).loc[X.index]
    best, folds = table[[f"score {c}" for c in CLASSES]].to_numpy(float), saved_folds(table)
    groups = {k: v for k, v in groups_of(X).items() if k in ("home, no earlier inpatient visit", "home, some", "elsewhere, none", "elsewhere, some", "rehabilitation (22)")}

    def joined(members):
        rows, probs = [], np.zeros((len(X), 3))
        for a, v in folds:
            p, _ = join(members, t, a, v)
            factors, _ = choose_factors(y.iloc[a], p[a])
            probs[v] = p[v]
            rows.append({**final(t[v], p[v], factors), **ranking(t[v], p[v])})
        return rows, probs

    alone, old = joined([best])
    old = pieces(t, old)
    out, reference = {"best model alone, same steps": show(alone)}, None
    for name, how in VERSIONS.items():
        p, rounds = np.zeros((len(X), 3)), []
        for a, v in folds:
            n, run = train_version(X.iloc[a], y.iloc[a], how)
            rounds.append(n)
            p[v] = run(X.iloc[v])
        rows, probs = joined([best, p])
        reference = reference or rows
        new = pieces(t, probs)
        out[name] = {"rounds": rounds, "alone": show([ranking(t[v], p[v]) for _, v in folds]), "joined minus best model": show(rows, alone), "joined minus joined with full boosting": show(rows, reference),
                     "log loss saved by joining, sum and by fold": {g: {q: [float((old[q] - new[q])[use].sum()), [float((old[q] - new[q])[v][use[v]].sum()) for _, v in folds]] for q in old} for g, use in groups.items()}}
    return out
