"""Does a kernel whose similarity follows our findings know something that the best joined model does not?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors, fast_urgency

NAME = "kernels_built_from_findings__by_what_they_add_to_the_best_joined_model_and_to_its_parts"
SHORT = ["kernel by question with evidence", "kernel by question", "general kernel", "naive Bayes with pairs", "16 networks", "corrections and products", "join"]
USES = ["naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """The kernel for each question with evidence of pairs only for when ranks <30 better than the general kernel, the kernel by question and the kernel with evidence for all, on every fold. It is one
of the best single models, so it matters whether it knows something the best joined model lacks. More changes to the similarity were the alternative, but they can only matter for the project if this answer is yes."""
MODE = "FOCUS"
QUESTION = """Does the kernel raise ROC-AUC of <30, or urgency, of the best joined model on every fold, and more than the general kernel does in its place? Which part of the join could it replace?
Expected: it adds clearly to each part alone and little to the join, because its evidence comes from naive Bayes and its combinations are shared with the networks."""


def explore(X, y):
    label = y.to_numpy()
    code = np.select([label == "NO", label == ">30"], [0, 1], 2)
    back, soon, part = code > 0, code == 2, np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    # Squared-error models can give scores near 0 or below; 0.01 is the limit used inside the kernels by question.
    saved = {n: np.maximum(load(u).loc[X.index, ["score NO", "score >30", "score <30"]].to_numpy(float), 0.01) for n, u in zip(SHORT, USES)}
    odds = {n: {"whether": np.log((p[:, 1] + p[:, 2]) / p[:, 0]), "when": np.log(p[:, 2] / p[:, 1])} for n, p in saved.items()}
    folds, memory, weights = np.unique(part), {}, {}

    def answer(names, q):
        """Weights are learned on the held-out predictions of the other folds."""
        Z, p, w = np.column_stack([odds[n][q] for n in names]), np.zeros(len(X)), []
        target, asked = (back, np.ones(len(X), bool)) if q == "whether" else (soon, back)
        for k in folds:
            use = (part != k) & asked
            m = LogisticRegression(C=1000, max_iter=5000).fit(Z[use], target[use])
            p[part == k] = m.predict_proba(Z[part == k])[:, 1]
            w.append(m.coef_[0])
        return p, dict(zip(names, np.mean(w, axis=0).tolist()))

    def score(names):
        key = " + ".join(names)
        if key in memory:
            return memory[key]
        (r, wr), (e, we) = answer(names, "whether"), answer(names, "when")
        p, weights[key] = np.column_stack([1 - r, r * (1 - e), r * e]), {"whether": wr, "when": we}
        rows = {s: [] for s in ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30", "urgency")}
        for k in folds:
            h = part == k
            for i, c in enumerate(("NO", ">30", "<30")):
                rows[f"ROC-AUC {c}"].append(float(roc_auc_score(code[h] == i, p[h, i])))
            rows["<30 against >30"].append(float(roc_auc_score(soon[h & back], e[h & back])))
            rows["urgency"].append(float(fast_urgency(code[h], p[h], choose_factors(label[~h], p[~h])[0])))
        memory[key] = rows
        return rows

    def gain(before, after):
        a, b = score(before), score(after)
        return {s: [float(np.mean(np.subtract(b[s], a[s]))), np.subtract(b[s], a[s]).round(5).tolist()] for s in a}

    kernels, three = SHORT[:3], SHORT[3:6]
    out = {"gain from adding a kernel: average, folds": {}, "gain from putting a kernel in the place of one part of the join: average, folds": {}}
    for base in ([n] for n in [*three, "join"]):
        for k in kernels:
            out["gain from adding a kernel: average, folds"][f"{base[0]}, adding {k}"] = gain(base, [*base, k])
    for k in kernels:
        out["gain from adding a kernel: average, folds"][f"three parts, adding {k}"] = gain(three, [*three, k])
        for old in three:
            out["gain from putting a kernel in the place of one part of the join: average, folds"][f"{k} for {old}"] = gain(three, [k if n == old else n for n in three])
    for n in SHORT:
        score([n])
    out["averages"] = {k: {s: float(np.mean(v)) for s, v in r.items()} for k, r in memory.items()}
    out["weights"] = weights
    out["correlation of log-odds: whether, when"] = {f"{a} with {b}": [float(np.corrcoef(odds[a][q], odds[b][q])[0, 1]) for q in ("whether", "when")]
                                                    for a in kernels for b in [*three, "join"]}
    # What a perfect tie would look like: the join repeated with patients of the kernel shuffled inside each fold.
    random, shuffled = np.random.default_rng(0), np.arange(len(X))
    for k in folds:
        shuffled[part == k] = random.permutation(shuffled[part == k])
    odds["shuffled kernel"] = {q: v[shuffled] for q, v in odds[kernels[0]].items()}
    out["gain from adding a kernel: average, folds"]["join, adding a kernel with shuffled patients"] = gain(["join"], ["join", "shuffled kernel"])
    return out
