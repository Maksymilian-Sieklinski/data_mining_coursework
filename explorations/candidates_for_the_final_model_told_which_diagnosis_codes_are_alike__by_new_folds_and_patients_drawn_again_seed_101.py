"""Three candidates for the final model tie in urgency on the usual folds. Do patients dealt into other folds separate them?"""
import time

import numpy as np
import torch

import experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as two
import experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as three
from common.data import CLASSES, patients_of
from common.folds import SEED, assign_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, ranking
from verifications.no_simpler_model_does_as_well_as_naive_bayes_joined_with_kernels__by_new_folds import urgency_fast

NAME = "candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101"
MOTIVATED_BY = """naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
(B told) ranks <30 better than naive Bayes joined with kernels (B) on all folds, but its urgency is 0.00015 lower on average, so by its rule it does not take B's place. That amount is far smaller than the differences between folds (-0.0024 to
+0.0019), and the join of three told models (C) beats B in urgency on 4 of 5 folds only. About 106 models were compared on these 5 folds. More folds with unchanged models can decide this; ways of recording never seen for B told would not, because
B told is no candidate yet, and a join of four parts would be one more variant on the same folds."""
MODE = "BROAD"
QUESTION = """Patients are dealt into 5 new folds twice (seeds 101 and 102, as for B before), all models are trained with unchanged settings. Is C better than B in urgency, and does B told keep its better ranking of <30 without losing urgency?
Rules written before the run, for the 10 new folds of both seeds together (this script holds one seed, its partner the other):
(1) C is proposed as final model if its urgency is higher than that of B on at least 8 of 10 folds and the interval of the difference, with patients drawn again, lies above 0 for both seeds. Only a gain in the main score pays for three kinds of model.
(2) If not, B told is proposed if its ROC-AUC of <30 is higher than that of B on all 10 folds and its urgency, averaged over the 10 folds, is not lower.
(3) If neither, B stays, being the simplest and the only one already verified.
This is a second look at B told after a narrow failure, and the patients are the same as before, so it can reduce the luck of the folds, not the luck of designs chosen on these patients.
Expected: no difference in urgency anywhere, and better ranking of <30 for both told models on all 10 folds, because the knowledge changes only when patients return, which moves few patients across a cut-off.
Also asked: is a plain average of the parts as good as learned joining weights? Learned weights are needed only if they win at least 8 of 10 folds in urgency."""
MEMORY_GB = 10
GPU = True
DRAWS = 500

MODELS = {"B": lambda s: two.tables(s, "none", "none"), "B told": lambda s: two.tables(s, "similar", "similar"), "C": lambda s: [s["naive Bayes, similar"], s["networks"], s["two questions"]]}


def explore(X, y):
    return one_seed(X, y, 101)


def one_seed(X, y, seed):
    patients, t, real = patients_of(X), codes(y), y.to_numpy()
    fold = assign_folds(patients, y, 5, seed)
    make = {"whether": lambda X, y: two.kernel_for_whether(X, y.to_numpy()), **two.makers("none"), **two.makers("similar"),
            "networks": lambda X, y: three.Networks(X, y, "similar"), "two questions": lambda X, y: three.Questions(X, y, "similar")}
    names = [*MODELS, *(f"{m}, plain average" for m in MODELS)]
    said, rows, weights, seconds = {n: np.empty(len(y), int) for n in names}, [], [], []
    for k in range(5):
        start = time.monotonic()
        train, new = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        A, b = X.iloc[train], y.iloc[train]
        full, held = two.train_parts(A, b, make)
        there = two.Parts(full)(X.iloc[new])
        del full
        torch.cuda.empty_cache()
        row, w = {}, {}
        for m, tables in MODELS.items():
            top = two.fit_weights(A, b, tables(held))
            for n, p, factors in ((m, two.join(top["models"], tables(there)), top["factors"]),
                                  (f"{m}, plain average", np.mean(tables(there), axis=0), choose_factors(b, np.mean(tables(held), axis=0))[0])):
                said[n][new] = codes(choose(p, factors))
                row[n] = {**final(t[new], p, factors), **ranking(t[new], p)}
            w[m] = {q: two.part_weights(c).tolist() for q, c in top["models"].items()}
        rows.append(row)
        weights.append(w)
        seconds.append(time.monotonic() - start)

    pairs = [("C", "B"), ("B told", "B"), ("C", "B told"), *((f"{m}, plain average", m) for m in MODELS), ("B told, plain average", "B, plain average")]
    who, rng, draws = np.unique(patients, return_inverse=True)[1], np.random.default_rng(SEED), {p: [] for p in pairs}
    for _ in range(DRAWS):
        times = np.bincount(rng.integers(0, who.max() + 1, who.max() + 1), minlength=who.max() + 1)[who].astype(float)
        u = {n: urgency_fast(t, c, times) for n, c in said.items()}
        for a, b in pairs:
            draws[a, b].append(u[a] - u[b])
    scores = list(rows[0]["B"])
    return {"by fold": {n: {s: [float(r[n][s]) for r in rows] for s in scores} for n in names},
            "difference by fold": {f"{a} minus {b}": {s: [float(r[a][s] - r[b][s]) for r in rows] for s in scores} for a, b in pairs},
            "urgency, patients drawn again: average, 2.5%, 97.5%": {f"{a} minus {b}": [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()] for (a, b), v in draws.items()},
            "real <30 patients found by one of two models only": {f"{a}, {b}": [int(((said[a] == 2) & (said[b] != 2) & (t == 2)).sum()), int(((said[b] == 2) & (said[a] != 2) & (t == 2)).sum())] for a, b in pairs[:3]},
            "joining weights": weights, "seconds per fold": seconds}
