"""Networks that receive what naive Bayes counted about pairs of columns as extra inputs: is a combination of models then still needed?"""
import numpy as np
import torch
from sklearn.metrics import log_loss

from common.data import CLASSES
from common.folds import SEED, inner_splits
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join, part_weights
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import measure, named
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind

NAME = "naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something: without its pairs naive Bayes adds nothing to
the other models, and without categories under 1,000 rows only about a third of the gain is left. If that is what was missing, one model that
receives it should do without the combination. This explains the combination, while joining yet another model would only add to it."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the 16 averaged networks without the evidence of pairs on every fold.
Why: the networks could learn any combination of columns, but a pair with an uncommon value has too few rows to be found by small steps of gradient
descent under a penalty. Naive Bayes counts it directly, and shrinks it by the number of rows seen.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if evidence of pairs without categories under 1,000 rows gives half
of the gain or more, or if joining naive Bayes with these networks still gains half or more of what it gains with networks without the evidence."""
COMPARE_TO = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 9]
MEMORY_GB = 10
GPU = True

HIDDEN, RATE, CAUTION = (256,), 0.2, 10       # as chosen most often by the networks and by naive Bayes with pairs
SIZES = [0.3, 1.0, 3.0]                       # the evidence is multiplied by this: small inputs are in effect penalised more
PENALTIES = [1e-3, 3e-3]
MAX_EPOCHS, STARTS, HELD_OUT_STARTS = 25, 16, 8


class Evidence:
    """For each of the 300 strongest pairs: extra evidence for >30 and for <30, each against NO. Training rows get theirs from
    tables counted without their own fifth of the patients."""
    def __init__(self, X, y, merge_below=50):
        usual, bayes.MERGE_BELOW = bayes.MERGE_BELOW, min(merge_below, len(X) // 60)
        try:
            self.data = bayes.prepare(X, y, [CAUTION])
        finally:
            bayes.MERGE_BELOW = usual
        self.columns = network.encoder(X).fit(X)

    def __call__(self, X, size, training=False):
        data = self.data
        E = bayes.with_pairs(data, CAUTION) if training else bayes.with_pairs(data, CAUTION, data["encoder"](X))
        E = E[:, data["E"].shape[1]:]
        extra = np.hstack([E[:, :, 1] - E[:, :, 0], E[:, :, 2] - E[:, :, 0]]) * size
        return torch.cat([network.dense(self.columns, X), torch.tensor(extra, dtype=torch.float32, device=network.DEVICE)], dim=1)


def train_networks(evidence, X, y, chosen, starts):
    size, penalty, epochs = chosen
    settings = [(RATE, penalty, SEED + s) for s in range(starts)]
    nets = network.train(evidence(X, size, True), network.codes(y), HIDDEN, settings, epochs)
    return lambda Z: network.probabilities(nets, evidence(Z, size)).mean(axis=0)


def fit(X_train, y_train):
    splits, curves, made = inner_splits(X_train, y_train, 3), {}, []
    for a, b in splits:
        torch.cuda.empty_cache()
        X, y = X_train.iloc[a], y_train.iloc[a]
        made.append(Evidence(X, y))
        for size in SIZES:
            A, B = made[-1](X, size, True), made[-1](X_train.iloc[b], size)
            settings = [(RATE, p, SEED + s) for p in PENALTIES for s in range(2)]
            curve = network.train(A, network.codes(y), HIDDEN, settings, MAX_EPOCHS, (B, network.codes(y_train.iloc[b])))[1]
            for i, p in enumerate(PENALTIES):
                curves[size, p] = curves.get((size, p), 0) + curve[:, 2 * i:2 * i + 2].mean(axis=1) / len(splits)
            del A, B
    size, penalty = min(curves, key=lambda k: curves[k].min())
    chosen = (size, penalty, int(curves[size, penalty].argmin()) + 1)
    held_out = np.zeros((len(X_train), 3))
    for evidence, (a, b) in zip(made, splits):
        held_out[b] = train_networks(evidence, X_train.iloc[a], y_train.iloc[a], chosen, HELD_OUT_STARTS)(X_train.iloc[b])
    del made
    factors, inner = choose_factors(y_train, held_out)
    return {"model": train_networks(Evidence(X_train, y_train), X_train, y_train, chosen, STARTS), "chosen": chosen, "held out": held_out,
            "factors": factors, "inner urgency": inner, "curves": {f"size {s}, penalty {p}": [c.min(), int(c.argmin()) + 1] for (s, p), c in curves.items()},
            "shares": np.array([(y_train == c).mean() for c in CLASSES])}


def predict(model, X):
    p = model["model"](X)
    return choose(p, model["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, X, y, V, real = f.model, f.X_train, f.y_train, f.X_valid, f.y_valid.to_numpy()
        kinds = ["networks", "naive Bayes with pairs", "two questions"]
        held_out, new = {k: np.zeros((len(X), 3)) for k in kinds}, {}
        for a, b in inner_splits(X, y, 3):
            torch.cuda.empty_cache()
            for k in kinds:
                held_out[k][b] = train_kind(k, X.iloc[a], y.iloc[a])(X.iloc[b])
        for k in kinds:
            new[k] = train_kind(k, X, y, *([STARTS] if k == "networks" else []))(V)
        held_out["networks with evidence"], new["networks with evidence"] = m["held out"], f.class_scores

        def score(p, factors):
            return {**named(measure(real, p, m["shares"], factors)), "cross-entropy": log_loss([CLASSES.index(c) for c in real], p / p.sum(axis=1, keepdims=True), labels=[0, 1, 2])}

        found = {"chosen size, penalty, epochs": m["chosen"], "inner cross-entropy and epochs": m["curves"], "factors": m["factors"], "inner urgency": m["inner urgency"],
                 "alone": {k: score(new[k], choose_factors(y, held_out[k])[0]) for k in new}}
        fitted = m["model"](X)
        found["training"] = named(measure(y.to_numpy(), fitted, m["shares"], m["factors"]))
        # Only pairs of common categories, same settings.
        some = train_networks(Evidence(X, y, 1000), X, y, m["chosen"], STARTS)(V)
        found["alone"]["networks with evidence, categories under 1,000 rows merged"] = score(some, m["factors"])
        # What does joining still add, with weights for each question learned on held-out predictions?
        found["joined"], found["shares of the weight"] = {}, {}
        for parts in (["networks", "naive Bayes with pairs"], ["networks with evidence", "naive Bayes with pairs"], ["networks", "two questions"],
                      ["networks with evidence", "two questions"], kinds, ["networks with evidence", *kinds[1:]]):
            top = fit_weights(X, y, [held_out[k] for k in parts])
            name = " + ".join(parts)
            found["joined"][name] = score(join(top["models"], [new[k] for k in parts]), top["factors"])
            found["shares of the weight"][name] = {q: dict(zip(parts, part_weights(c) / part_weights(c).sum())) for q, c in top["models"].items()}
        out[f"fold {f.number}"] = found
    return out
