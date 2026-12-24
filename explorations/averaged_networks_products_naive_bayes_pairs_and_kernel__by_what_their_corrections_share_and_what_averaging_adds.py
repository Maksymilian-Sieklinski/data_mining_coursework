"""Do networks, products of columns, pairs in naive Bayes and a kernel find the same thing beyond a sum of columns?"""
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from common.scores import urgency_score
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors

NAME = "averaged_networks_products_naive_bayes_pairs_and_kernel__by_what_their_corrections_share_and_what_averaging_adds"
QUESTION = """Four different non-linear models reach the same urgency score. (1) Do they correct the logistic regression in the same way, patient by
patient? (2) Does averaging two of them rank better than the better of the two on every fold, so that each holds something the other lacks?
(3) Is what averaging adds more than averaging with a plain logistic regression adds, and where (which pair of classes, which destination)?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
SHORT = ["logistic regression", "networks", "products", "naive Bayes with pairs", "kernel", "logistic regression on categories"]
ORDER = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "returning against NO", "<30 against >30", "<30 against >30, home", "<30 against >30, elsewhere"]


def rank(y, p, home):
    back, early = y != "NO", p[:, 2] / (p[:, 1] + p[:, 2])
    out = [roc_auc_score(y == c, p[:, i]) for i, c in enumerate(CLASSES)] + [roc_auc_score(back, 1 - p[:, 0])]
    return out + [roc_auc_score(y[r] == "<30", early[r]) for r in (back, back & home, back & ~home)]


def explore(X, y):
    y = y.to_numpy()
    home = (X["discharge_disposition_id"] == "1").to_numpy()
    tables = [load(n).loc[X.index] for n in USES]
    fold = tables[0]["fold"].to_numpy()
    folds = [fold == k for k in np.unique(fold)]
    p = {}
    for name, t in zip(SHORT, tables):
        q = np.maximum(t[[f"score {c}" for c in CLASSES]].to_numpy(dtype=float), 0.01)    # regression scores can be negative
        p[name] = q / q.sum(axis=1, keepdims=True)

    def ranks(q):
        return np.array([rank(y[v], q[v], home[v]) for v in folds])

    def urgency(q):
        """Cut-offs chosen on the held-out predictions of the other four folds."""
        return [float(urgency_score(y[v], choose(q[v], choose_factors(y[~v], q[~v])[0]))) for v in folds]

    def summary(a):
        return {n: [a[:, i].mean(), a[:, i].tolist()] for i, n in enumerate(ORDER)}

    single = {n: ranks(q) for n, q in p.items()}
    rule = {n: urgency(q) for n, q in p.items()}
    out = {"models": {n: {**summary(r), "urgency": [np.mean(rule[n]), rule[n]]} for n, r in single.items()}}

    # (1) corrections: how far each model moves a patient's log-odds away from the logistic regression
    log = {n: {"returning": np.log((1 - q[:, 0]) / q[:, 0]), "early": np.log(q[:, 2] / q[:, 1])} for n, q in p.items()}
    others = SHORT[1:]
    random = np.random.default_rng(SEED)
    out["corrections of the logistic regression"] = {}
    for question in ("returning", "early"):
        base = log[SHORT[0]][question]
        # The part of each score that the logistic regression does not already explain, within each fold
        def left(s):
            r = np.empty(len(s))
            for v in folds:
                r[v] = s[v] - np.polyval(np.polyfit(base[v], s[v], 1), base[v])
            return r
        c = {n: left(log[n][question]) for n in others}
        rows = np.ones(len(y), bool) if question == "returning" else y != "NO"
        target = (y != "NO") if question == "returning" else (y == "<30")
        out["corrections of the logistic regression"][question] = {
            "size (standard deviation)": {n: c[n].std() for n in others},
            "correlation": {f"{a} with {b}": np.corrcoef(c[a], c[b])[0, 1] for a, b in combinations(others, 2)},
            "ROC-AUC of the correction alone": {n: float(np.mean([roc_auc_score(target[v & rows], c[n][v & rows]) for v in folds])) for n in others},
            "correlation with shuffled patients, networks with products": np.corrcoef(random.permutation(c["networks"]), c["products"])[0, 1]}

    # (2) and (3) averages of probabilities
    out["averages"] = {}
    groups = [*combinations(SHORT, 2), tuple(SHORT[1:4]), tuple(SHORT[1:5])]
    for g in groups:
        q = np.mean([p[n] for n in g], axis=0)
        r, u = ranks(q), urgency(q)
        out["averages"][" + ".join(g)] = {
            **summary(r), "urgency": [np.mean(u), u],
            "minus the best member, fold by fold": summary(r - np.max([single[n] for n in g], axis=0)),
            "urgency minus the member with the best average": [np.mean(u) - max(np.mean(rule[n]) for n in g),
                                                              (np.array(u) - np.array(rule[max(g, key=lambda n: np.mean(rule[n]))])).tolist()]}
    return out
