"""Networks with levels of diagnosis codes chose a stronger penalty and ended worse. Is that the levels, or the penalty?"""
import numpy as np
import torch

import experiments.multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
from common.folds import SEED, outer_folds
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import NETWORK
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, ranking, show
from experiments.multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import WithLevels, plain, random_deal

NAME = "levels_of_diagnosis_codes_in_networks__by_the_weaker_penalty_of_networks_that_see_codes_only"
MOTIVATED_BY = """`multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ranked <30 worse on 4 folds than the
networks without levels, but with its own settings both inputs tied. It had chosen a penalty of 0.003 in 4 folds, the other networks 0.001. So the loss may come from the settings and not from the levels, which must be known before the order is
judged useless for networks."""
MODE = "FOCUS"
QUESTION = """With the settings that suit networks seeing codes only (256 units, rate 0.2, penalty 0.001, 21 epochs), do levels in ICD-9 order help, and more than levels in random order? Fixed before running: the levels help if ROC-AUC of <30 is higher
on all 5 folds than with codes only. The stronger penalty explains the earlier loss if networks with codes only are better on all folds here than with penalty 0.003."""
MEMORY_GB = 8
GPU = True


def explore(X, y):
    rows, seeds = {}, range(SEED, SEED + 16)
    for a, v in outer_folds(X, y):
        A, b, V, t = X.iloc[a], y.iloc[a], X.iloc[v], codes(y)[v]
        deal = random_deal(A)
        for name, make in {"codes only": plain, "levels in ICD-9 order": WithLevels, "levels in random order": lambda Z: WithLevels(Z, deal)}.items():
            torch.cuda.empty_cache()
            columns = make(A).fit(A)
            Z, W = network.dense(columns, A), network.dense(columns, V)
            for penalty in (0.001, 0.003):
                nets = network.train(Z, network.codes(b), NETWORK["hidden"], network.starts({"rate": NETWORK["rate"], "penalty": penalty}, seeds), NETWORK["epochs"])
                rows.setdefault(f"{name}, penalty {penalty}", []).append(ranking(t, network.probabilities(nets, W).mean(axis=0)))
    out = {"scores": {k: show(r) for k, r in rows.items()}}
    out["minus codes only, same penalty"] = {k: show(r, rows["codes only, penalty " + k.split()[-1]]) for k, r in rows.items() if "levels" in k}
    out["codes only, penalty 0.003 minus 0.001"] = show(rows["codes only, penalty 0.003"], rows["codes only, penalty 0.001"])
    return out
