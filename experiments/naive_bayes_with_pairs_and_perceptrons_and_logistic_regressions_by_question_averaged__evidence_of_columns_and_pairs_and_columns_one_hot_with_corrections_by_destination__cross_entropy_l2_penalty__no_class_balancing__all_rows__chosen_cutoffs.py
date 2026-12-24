"""The plain average of three kinds of models that make different lasting errors, with one set of cut-offs for the average."""
import itertools

import numpy as np
import torch

from common.data import CLASSES
from common.folds import inner_splits
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import ORDER, groups_of, quality, train_kind

NAME = "naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge: with equal numbers of patients, the kernel
with the products was worse than two kernels, so that gain was less noise. Only averages with naive Bayes beat averages of the same kind:
with the networks for NO and >30, with the two questions model for <30. These three are therefore joined, and not the kernel and the products."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: the urgency score is higher than that of each of the three parts alone on every fold.
Why: (a) the parts hold lasting differences, not only noise: naive Bayes counts, the networks learn their own combinations, and the two
questions model treats timing separately. (b) Still, more than half of the gain over one model is only less noise.
Wrong if: the urgency score is not higher than that of one part on any fold. (a) is wrong if, with equal numbers of models and patients, three
different kinds do not rank <30 better than three models of the best single kind on every fold. (b) is wrong if averaging three models of the best
kind gives less than half of the gain in ROC-AUC of <30 that averaging three different kinds gives over one model of the best kind."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 9]
MEMORY_GB = 12
GPU = True

PARTS = ["naive Bayes with pairs", "networks", "two questions"]
SPLITS = 3
NUMBERS = [*ORDER, "urgency", "recall <30", "precision <30", "F2 <30", "F1 >30", "F1 NO"]


def fit_parts(X, y, parts):
    """Every part trained on all rows and on each inner split; and what the inner models say about the patients they did not see."""
    held_out = {k: np.zeros((len(X), 3)) for k in parts}
    inner = {k: [] for k in parts}
    for a, b in inner_splits(X, y, SPLITS):
        for k in parts:
            torch.cuda.empty_cache()
            inner[k].append(train_kind(k, X.iloc[a], y.iloc[a]))
            held_out[k][b] = inner[k][-1](X.iloc[b])
    return {"full": {k: train_kind(k, X, y) for k in parts}, "inner": inner, "held out": held_out, "shares": np.array([(y == c).mean() for c in CLASSES])}


def fit(X_train, y_train):
    model = fit_parts(X_train, y_train, PARTS)
    model["factors"], model["inner urgency"] = choose_factors(y_train, np.mean(list(model["held out"].values()), axis=0))
    return model


def predict(model, X):
    p = np.mean([part(X) for part in model["full"].values()], axis=0)
    return choose(p, model["factors"]), p


def measure(y, p, shares, factors):
    s = all_scores(y, choose(p, factors), p)
    return np.array([*quality(y, p, shares), *(s[k] for k in NUMBERS[len(ORDER):])])


def named(row):
    return dict(zip(NUMBERS, np.asarray(row).tolist()))


def explain(folds):
    out = {}
    for f in folds:
        m, y, shares = f.model, f.y_valid.to_numpy(), f.model["shares"]
        full = {k: part(f.X_valid) for k, part in m["full"].items()}
        small = {k: [part(f.X_valid) for part in m["inner"][k]] for k in PARTS}
        own = {k: choose_factors(f.y_train, m["held out"][k])[0] for k in PARTS}

        def score(p, factors=m["factors"]):
            return measure(y, p, shares, factors)

        found = {"factors": m["factors"], "inner urgency": m["inner urgency"], "factors of the parts": own,
                 "average": named(score(f.class_scores)),
                 "parts with the same fixed settings and their own cut-offs": {k: named(score(full[k], own[k])) for k in PARTS},
                 "best urgency possible on this fold": {"average": choose_factors(y, f.class_scores)[1], **{k: choose_factors(y, full[k])[1] for k in PARTS}}}

        # (a) and (b): every model below was trained on two thirds of the training patients. An average always joins the three thirds.
        n = range(SPLITS)
        one = {k: np.mean([score(p, own[k]) for p in small[k]], axis=0) for k in PARTS}
        same = {k: score(np.mean(small[k], axis=0), own[k]) for k in PARTS}
        mixed = np.mean([score(np.mean([small[k][i] for k, i in zip(PARTS, order)], axis=0)) for order in itertools.permutations(n)], axis=0)
        found["models on two thirds"] = {
            "one model": {k: named(v) for k, v in one.items()}, "three of the same kind": {k: named(v) for k, v in same.items()},
            "one of each kind": named(mixed), "three of each kind": named(score(np.mean([p for v in small.values() for p in v], axis=0)))}
        # Two of the same kind add nothing if noise is gone; does it matter which kind is left out?
        found["without one part (trained on all rows)"] = {
            k: named(score(np.mean([full[j] for j in PARTS if j != k], axis=0))) for k in PARTS}

        # Where does the gain come from? Everybody is ranked once; within each group, ranking and <30 found among the 20% flagged of all.
        top = {k: np.argsort(np.argsort(-p[:, 2], kind="stable")) < len(y) // 5 for k, p in {"average": f.class_scores, **full}.items()}
        found["groups"] = {}
        for g, use in groups_of(f.X_valid).items():
            early = use & (y == "<30")
            if min(((y == c) & use).sum() for c in CLASSES) < 10:
                continue
            found["groups"][g] = {"<30 patients": int(early.sum()), **{
                k: {"ROC-AUC NO, >30, <30, <30 against >30": quality(y, p, shares, use)[:4], "<30 found": int((top[k] & early).sum()), "flagged": int((top[k] & use).sum())}
                for k, p in {"average": f.class_scores, **full}.items()}}
        # Does the average win where the parts disagree?
        gap = np.std([p[:, 2] for p in full.values()], axis=0) / f.class_scores[:, 2]
        order = np.argsort(np.argsort(gap)) * 3 // len(gap)
        found["thirds of patients by disagreement about <30: ROC-AUC NO, >30, <30, <30 against >30"] = {
            str(t): {k: quality(y, p, shares, order == t)[:4] for k, p in {"average": f.class_scores, **full}.items()} for t in range(3)}
        out[f"fold {f.number}"] = found
    return out
