"""Naive Bayes with pairs also counts what three columns say only together."""
from contextlib import contextmanager
from itertools import combinations

import numpy as np

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import DIAGNOSES, closes_the_gap, place
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import BEST, codes, ranking

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_and_of_chosen_triples__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it`: boosting (not taught, comparison only) limited to two columns at a time is nearly as good alone, but adds only a third as much to the
best model. Giving the order of the diagnosis codes to networks and to naive Bayes left what boosting adds unchanged, so the order alone is not the gap. Counting triples is the direct way to give a taught model the other candidate."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same naive Bayes with pairs only on every fold.
Why: what three columns say only together is real information that pairs cannot express, and it is what boosting adds to the best model.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the chosen triples agree with the errors of the pairs model on validation patients no more often than chance (half of them), or if boosting still adds to the best
model joined with this one at least two thirds of what it adds to the best model alone."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 12

CAUTION, PAIRS, PAIR_PENALTY = 10, 300, 1e-3    # chosen by the compared model in most folds
TRIPLES, TRIPLE_PENALTIES, TRIPLE_CAUTION = [30, 100, 300], [1e-3, 1e-2], 30


@contextmanager
def coarse_ranges():
    usual = bayes.BIN_SHARE
    bayes.BIN_SHARE = 0.1
    try:
        yield
    finally:
        bayes.BIN_SHARE = usual


def coarse(X):
    """Triples need few values per column: diagnoses only as places in ICD-9, numbers in at most 10 ranges."""
    return X.assign(**{c: place(X[c]).fillna(-1.0) for c in DIAGNOSES})


def triple_table(c, k, sizes, triple, groups=None):
    """log of (seen + caution) / (expected from the three pairs + caution), centred over the classes; one table per group, counted outside it."""
    a, b, d = (sizes[j] for j in triple)
    g = 1 if groups is None else groups.max() + 1
    cell = ((c[:, triple[0]] * b + c[:, triple[1]]) * d + c[:, triple[2]]) * 3 + k
    n = np.bincount(cell if groups is None else groups * (3 * a * b * d) + cell, minlength=3 * g * a * b * d).reshape(g, a, b, d, 3).astype(float)
    if groups is not None:
        n = n.sum(0) - n
    one = [n.sum(axis=tuple(x for x in (1, 2, 3) if x != j), keepdims=True) for j in (1, 2, 3)]
    two = [n.sum(axis=j, keepdims=True) for j in (1, 2, 3)]
    expected = n.sum((1, 2, 3), keepdims=True) * two[0] * two[1] * two[2] / np.maximum(one[0] * one[1] * one[2], 1e-9)
    t = np.log((n + TRIPLE_CAUTION) / (expected + TRIPLE_CAUTION))
    return t - t.mean(4, keepdims=True)


def look(table, c, triple, groups=None):
    return table[0 if groups is None else groups, c[:, triple[0]], c[:, triple[1]], c[:, triple[2]]].astype(np.float32)


def agreement(e, residual):
    g = (e * residual).sum(1)
    return float(g.sum() / np.sqrt((g ** 2).sum() + 1e-12))


def prepare(X, y):
    """Pairs model, and the triples whose unseen evidence agrees best with its errors."""
    data = bayes.prepare(X, y, [CAUTION])
    E, m = bayes.with_pairs(data, CAUTION, pairs=PAIRS), data["E"].shape[1]
    w, bias, _ = bayes.fit_weights(E, data["k"], m, PAIR_PENALTY)
    residual = np.eye(3)[data["k"]] - bayes.scores_of(E, w, bias)
    with coarse_ranges():
        encoder = bayes.Categories(coarse(X), max(50, int(0.015 * len(X))))
    c = encoder(coarse(X))
    usable = [j for j, s in enumerate(encoder.sizes) if np.bincount(c[:, j]).max() < 0.97 * len(c)]
    z = {q: agreement(look(triple_table(c, data["k"], encoder.sizes, q, data["groups"]), c, q, data["groups"]), residual) for q in combinations(usable, 3)}
    order = sorted(z, key=lambda q: -z[q])[:max(TRIPLES)]
    return {"data": data, "E": E, "columns": m, "w": w, "bias": bias, "encoder": encoder, "c": c, "order": order, "z": z}


def with_triples(d, n, new=None):
    k, sizes, groups = d["data"]["k"], d["encoder"].sizes, d["data"]["groups"]
    if new is None:
        E, parts = d["E"], [look(triple_table(d["c"], k, sizes, q, groups), d["c"], q, groups) for q in d["order"][:n]]
    else:
        E, c = bayes.with_pairs(d["data"], CAUTION, d["data"]["encoder"](new), PAIRS), d["encoder"](coarse(new))
        parts = [look(triple_table(d["c"], k, sizes, q), c, q) for q in d["order"][:n]]
    return np.concatenate([E, np.stack(parts, axis=1)], axis=1) if n else E


def weigh(d, E, n, penalty):
    m, pairs = d["columns"], d["E"].shape[1] - d["columns"]
    return bayes.fit_weights(E, d["data"]["k"], m, np.r_[np.full(pairs, PAIR_PENALTY), np.full(n, penalty)], np.r_[d["w"], np.zeros(n), d["bias"][1:]])


def fit(X_train, y_train):
    held = {(n, p): np.zeros((len(X_train), 3)) for n in TRIPLES for p in TRIPLE_PENALTIES}
    held["no triples"] = np.zeros((len(X_train), 3))
    with neutral_smoothing():
        for a, b in inner_splits(X_train, y_train, 3):
            d = prepare(X_train.iloc[a], y_train.iloc[a])
            E, V = with_triples(d, max(TRIPLES)), with_triples(d, max(TRIPLES), X_train.iloc[b])
            base = d["E"].shape[1]
            held["no triples"][b] = bayes.scores_of(V[:, :base], d["w"], d["bias"])
            for n, p in list(held)[:-1]:
                w, bias, _ = weigh(d, E[:, :base + n], n, p)
                held[n, p][b] = bayes.scores_of(V[:, :base + n], w, bias)
        t = codes(y_train)
        loss = {s: float(-np.log(np.maximum(p[np.arange(len(t)), t], 1e-9)).mean()) for s, p in held.items()}
        n, penalty = min((s for s in loss if s != "no triples"), key=loss.get)
        factors, inner = bayes.choose_factors(y_train, held[n, penalty])
        d = prepare(X_train, y_train)
        w, bias, done = weigh(d, with_triples(d, n), n, penalty)
    return {"d": d, "n": n, "penalty": penalty, "weights": w, "bias": bias, "converged": done, "factors": factors, "inner urgency": inner, "loss": {str(s): v for s, v in loss.items()}}


def predict(m, X):
    with neutral_smoothing():
        p = bayes.scores_of(with_triples(m["d"], m["n"], X), m["weights"], m["bias"])
    return np.array(CLASSES)[(p * m["factors"]).argmax(1)], p


def explain(folds):
    out, old = {}, load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]]
    best = load(BEST)[[f"score {c}" for c in CLASSES]]
    for f in folds:
        m, t = f.model, codes(f.y_valid)
        d, names, hot = m["d"], m["d"]["encoder"].columns, np.eye(3)[t]
        with neutral_smoothing():
            V = with_triples(d, max(TRIPLES), f.X_valid)
        base = d["E"].shape[1]
        p0 = bayes.scores_of(V[:, :base], d["w"], d["bias"])
        found = {"chosen": {k: m[k] for k in ("n", "penalty", "converged")}, "factors": m["factors"], "inner log loss": m["loss"], "triples screened": len(d["z"]),
                 "same settings": {"no triples": ranking(t, p0.astype(float)), "with triples": ranking(t, f.class_scores.astype(float))},
                 "first triples": [[names[j] for j in q] + [round(d["z"][q], 1)] for q in d["order"][:10]]}
        # On patients nobody has trained on: does the evidence of the chosen triples agree with the errors of the pairs model, and with those of the best model?
        q = best.loc[f.X_valid.index].to_numpy(float)
        for who, p in (("pairs model", p0), ("best model", q)):
            for what, first, last in (("triples", base, base + 300), ("pairs", d["columns"], base)):
                z = np.array([agreement(V[:, j], hot - p) for j in range(first, last)])
                found[f"{what} against the errors of the {who}: share that agrees, mean z"] = [float((z > 0).mean()), float(z.mean())]
        out[f"fold {f.number}"] = found
    out["with the best model and boosting"] = closes_the_gap(folds, [f.class_scores.astype(float) for f in folds], old)
    return out
