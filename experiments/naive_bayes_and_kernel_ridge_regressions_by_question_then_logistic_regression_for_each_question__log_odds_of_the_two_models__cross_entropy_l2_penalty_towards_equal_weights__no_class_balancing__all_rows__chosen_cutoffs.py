"""Only two models joined: naive Bayes with pairs, and the kernels for whether and when. Each question has its own weights for the two."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import (
    fit_weights, join, log_odds, part_weights)
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import OneDistance, by_group, groups_of, line, raw, targets, train
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import answer, on_cpu, question, solved
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import join as probabilities_of
from experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import makers
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import train_kind

NAME = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
              "naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """kernels_built_from_findings__by_what_they_add_to_the_best_joined_model_and_to_its_parts: naive Bayes with pairs and the kernel by question with evidence, joined on saved predictions, came close to
the best model, which joins naive Bayes, 16 networks and two logistic regressions with corrections. Those weights were learned from models that had seen the scored patients. This is the honest version. Adding the
kernel to the three parts was the alternative, but it gained only 0.001 there and would make the model harder to explain."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of each of the two models alone. Against the best joined model of three kinds I expect no clear difference in urgency.
Why: (1) the two know different things and do not only cancel each other's noise: naive Bayes gives each pair of columns its own weight, the kernel compares whole patients. (2) Both questions need both models.
Wrong if: ROC-AUC of <30 is not higher than that of both models on every fold. Reason 1 is wrong if joining the kernel with the general kernel, another good model of its own kind, gains half as much or more over the kernel. Reason 2
is wrong if on any fold one of the two models gets less than a fifth of the weight in either question."""
LECTURES = [1, 2, 3, 4, 5, 6]
MEMORY_GB = 10
GPU = True

PARTS = ["naive Bayes with pairs", "kernels by question"]
SETTINGS = {"whether": (0.5, 3.0), "when": (2.0, 3.0)}    # won the inner choice in all 5 folds of the kernel by question with evidence
GENERAL = (1.0, 3.0)                                      # the same for the general kernel


def kernels(X, y):
    y, make = np.asarray(y), makers(X, np.asarray(y))
    parts = {q: on_cpu(solved(*question(X, y, q), [(w,)], [p], 1e-3, make[q])) for q, (w, p) in SETTINGS.items()}
    return lambda V: probabilities_of(answer(parts["whether"], V), answer(parts["when"], V))


def general(X, y):
    m = train(X, y, OneDistance, (GENERAL[0],), GENERAL[1])
    return lambda V: raw(m, V)


def bayes(X, y):
    return train_kind(PARTS[0], X, y)


KINDS_OF_MODEL = {PARTS[0]: bayes, PARTS[1]: kernels, "general kernel": general}


def fit(X_train, y_train):
    held, full = {k: np.zeros((len(X_train), 3)) for k in KINDS_OF_MODEL}, {}
    with neutral_smoothing():
        for a, b in inner_splits(X_train, y_train, 3):
            for k, make in KINDS_OF_MODEL.items():
                held[k][b] = make(X_train.iloc[a], y_train.iloc[a])(X_train.iloc[b])
                torch.cuda.empty_cache()
        for k, make in KINDS_OF_MODEL.items():
            full[k] = make(X_train, y_train)
            torch.cuda.empty_cache()
    return {"full": full, "held out": held, "top": fit_weights(X_train, y_train, [held[k] for k in PARTS]), "shares": targets(y_train).mean(0)}


def predict(model, X):
    with neutral_smoothing():
        p = join(model["top"]["models"], [model["full"][k](X) for k in PARTS])
    return choose(p, model["top"]["factors"]), p


def explain(folds):
    best, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, y, V, shares = f.model, f.y_valid.to_numpy(), f.X_valid, f.model["shares"]
        with neutral_smoothing():
            tables = {k: part(V) for k, part in m["full"].items()}
        returned = y != "NO"

        def judged(p):
            return {**line(y, p, shares), "whether": roc_auc_score(returned, log_odds(p, "whether")), "when": roc_auc_score(y[returned] == "<30", log_odds(p, "when")[returned])}

        def described(top, names):
            w = {q: part_weights(c) for q, c in top["models"].items()}
            return {"C": top["C"], "share of the weight": {q: dict(zip(names, (v / v.sum()).tolist())) for q, v in w.items()}}

        found = {**described(m["top"], PARTS), "factors": m["top"]["factors"], "joined": judged(f.class_scores), "alone": {k: judged(p) for k, p in tables.items()},
                 "best joined model of three kinds": judged(best.loc[V.index, [f"score {c}" for c in CLASSES]].to_numpy()),
                 "within groups": by_group(y, f.class_scores, groups_of(V)),
                 "within groups, best joined model of three kinds": by_group(y, best.loc[V.index, [f"score {c}" for c in CLASSES]].to_numpy(), groups_of(V))}

        # Reason 1: another partner of the kernel's own kind.
        for names in ([PARTS[1], "general kernel"], [*PARTS, "general kernel"]):
            top = fit_weights(f.X_train, f.y_train, [m["held out"][k] for k in names])
            found["joined instead: " + " + ".join(names)] = {**described(top, names), "scores": judged(join(top["models"], [tables[k] for k in names]))}

        # Reason 2: one question answered by one model only, the other by the join.
        a, b = join(m["top"]["models"], [tables[k] for k in PARTS]), {}
        for k in PARTS:
            p = np.maximum(tables[k], 0.001)
            alone_back, alone_early = p[:, 1:].sum(1) / p.sum(1), p[:, 2] / p[:, 1:].sum(1)
            back, early = a[:, 1:].sum(1), a[:, 2] / a[:, 1:].sum(1)
            found[f"<30 when whether is answered by {k} only, when by it only"] = [
                roc_auc_score(y == "<30", alone_back * early), roc_auc_score(y == "<30", back * alone_early)]
        x = {k: {q: log_odds(p, q) for q in ("whether", "when")} for k, p in tables.items()}
        found["correlation of log-odds, whether and when: with naive Bayes, with the general kernel"] = [
            [float(np.corrcoef(x[PARTS[1]][q], x[k][q])[0, 1]) for q in ("whether", "when")] for k in (PARTS[0], "general kernel")]
        out[f"fold {f.number}"] = found
    return out
