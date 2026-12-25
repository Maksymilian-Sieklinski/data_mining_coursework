"""On the usual folds B does not beat its own kernel part on fold 2. Does it on other folds, and is its joining regression needed?"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, assign_folds, inner_splits
from common.scores import urgency_score
from experiments import naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as model_b
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors

NAME = "no_simpler_model_does_as_well_as_naive_bayes_joined_with_kernels__by_new_folds"
CONCLUSION = """No simpler model does as well as B. SEEN BEFORE: on the usual folds B beats every simpler saved model on all 5 folds except its own kernel part (fold 2: -0.0006, average +0.0029).
Written before running: patients are dealt into 5 new folds, twice (seeds 101 and 102, as in an earlier exploration of B). Candidates: naive Bayes alone, the kernels alone, and the plain average of both without the joining
regression; each gets cut-offs from its own inner predictions.
The conclusion is wrong for a candidate if B has higher urgency on fewer than 8 of the 10 new folds and the interval of B minus candidate, with patients drawn again, contains 0 in both partitions.
If the conclusion holds, B wins at least 8 of 10 against each part and the interval excludes 0. I expect that for both parts, and expect the plain average to tie."""
MEMORY_GB = 10
GPU = True
PARTITIONS = [101, 102]
DRAWS = 500


def urgency_fast(real, guess, weight):
    n = np.bincount(real * 3 + guess, weights=weight, minlength=9).reshape(3, 3)
    hits, are, said = np.diag(n), n.sum(1), n.sum(0)
    f1 = 2 * hits / (are + said)
    return (f1[0] + f1[1] + 5 * hits[2] / (4 * are[2] + said[2])) / 3


def verify(X, y):
    patients, real, out = patients_of(X), y.to_numpy(), {}
    who, number = np.unique(patients, return_inverse=True)[1], np.array([CLASSES.index(v) for v in real])
    rng = np.random.default_rng(SEED)
    for seed in PARTITIONS:
        fold, classes, rows = assign_folds(patients, y, 5, seed), {}, []
        for k in range(5):
            train, new = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            A, t = X.iloc[train], y.iloc[train]
            held, full = {n: np.zeros((len(train), 3)) for n in model_b.PARTS}, {}
            with neutral_smoothing():
                for a, b in inner_splits(A, t, 3):
                    for n in model_b.PARTS:
                        held[n][b] = model_b.KINDS_OF_MODEL[n](A.iloc[a], t.iloc[a])(A.iloc[b])
                        torch.cuda.empty_cache()
                for n in model_b.PARTS:
                    full[n] = model_b.KINDS_OF_MODEL[n](A, t)(X.iloc[new]).astype(float)
                    torch.cuda.empty_cache()
            top = model_b.fit_weights(A, t, [held[n] for n in model_b.PARTS])
            p = {"B": model_b.join(top["models"], [full[n] for n in model_b.PARTS]), **full, "plain average": sum(full.values()) / 2}
            factors = {"B": top["factors"], **{n: choose_factors(t, held[n])[0] for n in held}, "plain average": choose_factors(t, sum(held.values()) / 2)[0]}
            row = {}
            for n in p:
                c = choose(p[n], factors[n])
                classes.setdefault(n, np.empty(len(y), object))[new] = c
                row[n] = {"urgency": urgency_score(real[new], c), "ROC-AUC <30": roc_auc_score(real[new] == "<30", p[n][:, 2]), "ROC-AUC NO": roc_auc_score(real[new] == "NO", p[n][:, 0])}
            rows.append(row)
        code = {n: np.array([CLASSES.index(v) for v in c]) for n, c in classes.items()}
        draws = {n: [] for n in code if n != "B"}
        for _ in range(DRAWS):
            w = np.bincount(rng.integers(0, who.max() + 1, who.max() + 1), minlength=who.max() + 1)[who].astype(float)
            b = urgency_fast(number, code["B"], w)
            for n in draws:
                draws[n].append(b - urgency_fast(number, code[n], w))
        out[f"seed {seed}"] = {"average": {n: {s: float(np.mean([r[n][s] for r in rows])) for s in rows[0][n]} for n in rows[0]},
                               "B minus candidate by fold": {n: {s: [r["B"][s] - r[n][s] for r in rows] for s in rows[0][n]} for n in draws},
                               "B minus candidate, patients drawn again: average, 2.5%, 97.5%": {n: [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()] for n, v in draws.items()}}
    return out
