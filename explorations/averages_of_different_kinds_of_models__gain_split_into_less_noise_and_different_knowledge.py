"""Why is an average of two kinds of models better? Each kind is trained on two separate halves of the training patients. What two
models of the SAME kind disagree about is noise from the choice of patients. What different kinds disagree about beyond that is knowledge."""
import itertools

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs as lasso
from experiments import logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as questions
from experiments import pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as themes
from experiments import multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
from experiments import ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share as kernel
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products, apply, equations

NAME = "averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge"
MOTIVATED_BY = """The average of the kernel and the products model ranked every class better on all folds, but it was not known whether they know
different things or whether averaging only steadies them. Building a combined model first would have shown its score, not which parts belong in it or why."""
MODE = "BROAD"
QUESTION = """(1) Which averages of the saved models rank better than their best member, and does the gain reach the urgency score and the
share of <30 found when 20% of patients are flagged? (2) How much of what two kinds of models disagree about is noise from the
choice of training patients, and how much is a lasting difference between the kinds? (3) With the same number of training patients,
is an average of two different kinds better than an average of two models of the same kind?"""
USES = ["linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10
GPU = True

KINDS = ["products", "naive Bayes with pairs", "kernel", "networks", "two questions", "products of components", "additive ridge"]    # same order as USES
STRONG = KINDS[:6]
WIDTH, KERNEL_PENALTY = 0.5, 10.0             # the middle of the grids of the kernel experiment
L1_PENALTY = 135.07384305907954               # chosen in all 5 folds of the products model (a step of its grid)
NETWORK = {"hidden": (256,), "rate": 0.2, "penalty": 0.001, "epochs": 21}    # chosen in 2 of 5 folds, typical of the others
WHETHER, WHEN, FREEDOM = ("everything", 0.1), ("administrative", 3.0), 3.0    # chosen in most folds of the two questions model
C_WHETHER, C_WHEN = 0.1, 0.03
COMPONENTS, COMPONENT_PENALTY = 100, 3000.0    # chosen in 5 and in 3 of 5 folds of the model with products of components
STARTS = 8
ORDER = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30", "urgency, divided by class shares", "share of <30 found in the top 20%"]


def train_kind(kind, X, y, starts=STARTS):
    """Trains one kind of model with fixed settings. Returns a function: table -> one score per class (about a probability)."""
    if kind in ("products", "additive ridge"):
        columns = Products().fit(X)
        parts = equations(columns.transform(X), lasso.targets(y))
        if kind == "products":
            w = lasso.solve_path(parts, columns.n_main)[min(lasso.L1, key=lambda v: abs(v - L1_PENALTY))]
        else:
            n = columns.n_main
            gram, right, mean, share = parts
            main = np.linalg.solve(gram[:n, :n].astype(float) + lasso.MAIN_PENALTY * np.eye(n), right[:n].astype(float))
            w = np.vstack([main, np.zeros((len(gram) - n, 3))])
            w = (w, share - mean @ w)
        return lambda Z: apply(w, columns.transform(Z)).astype(float)
    if kind == "products of components":
        T = lasso.targets(y)
        space = themes.Space(0.5).fit(X, T)
        A = space.transform(X)
        w, base = themes.solve_size(themes.grams(A, T), space.width(A), COMPONENTS, COMPONENT_PENALTY)
        return lambda Z: (space.transform(Z) @ w + base).astype(float)
    if kind == "naive Bayes with pairs":
        data = bayes.prepare(X, y, [10])
        w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, 10), data["k"], data["E"].shape[1], 1e-3)
        return lambda Z: bayes.scores_of(bayes.with_pairs(data, 10, data["encoder"](Z)), w, bias).astype(float)
    if kind == "kernel":
        model = kernel.train(X, y, WIDTH, KERNEL_PENALTY)
        return lambda Z: kernel.raw(model, Z).astype(float)
    if kind == "two questions":
        before, answer, places = questions.before, y.to_numpy(), questions.kind_of(X)
        columns, back = questions.make_columns(X), answer != "NO"
        A = sp.csr_matrix(columns.fit_transform(X))
        whether = before.train_one(columns, A, places, back, WHETHER, C_WHETHER)
        pairs = questions.pairs_of(columns, A, back & questions.transferred(places))

        def of_when(A, places):
            return questions.with_products(before.add(columns, A, places, WHEN), columns, A, pairs, questions.transferred(places), FREEDOM)

        when = LogisticRegression(C=C_WHEN, max_iter=3000).fit(of_when(A, places)[back], answer[back] == "<30")

        def two_answers(Z):
            places = questions.kind_of(Z)
            Z = sp.csr_matrix(columns.transform(Z))
            return questions.combine(questions.chance(whether, before.add(columns, Z, places, WHETHER)), questions.chance(when, of_when(Z, places)))
        return two_answers
    columns = network.encoder(X).fit(X)
    nets = network.train(network.dense(columns, X), network.codes(y), NETWORK["hidden"],
                         network.starts(NETWORK, range(SEED, SEED + starts)), NETWORK["epochs"])
    return lambda Z: network.probabilities(nets, network.dense(columns, Z)).mean(axis=0)


def quality(y, s, shares, use=None):
    """The numbers of ORDER on one validation fold."""
    if use is not None:
        y, s = y[use], s[use]
    late = y != "NO"
    z = np.log(np.maximum(s, 0.01))
    top = np.argsort(-s[:, 2], kind="stable")[:len(y) // 5]
    return np.array([*[roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)],
                     roc_auc_score(y[late] == "<30", (z[:, 2] - z[:, 1])[late]),
                     urgency_score(y, np.array(CLASSES)[(s / shares).argmax(axis=1)]), (y[top] == "<30").sum() / (y == "<30").sum()])


def show(rows):
    """{score: [average, [folds]]}"""
    rows = np.array(rows)
    return {n: [rows[:, i].mean(), rows[:, i].tolist()] for i, n in enumerate(ORDER)}


def groups_of(X):
    visits, home = X["number_inpatient"].to_numpy(), X["discharge_disposition_id"].to_numpy()
    return {"everybody except patients who died (11, 19, 20, 21)": ~np.isin(home, ["11", "19", "20", "21"]),
            "no earlier inpatient visit": visits == 0, "1 to 3": (visits > 0) & (visits < 4), "4 or more": visits >= 4,
            "home (1)": home == "1", "home without earlier visit": (home == "1") & (visits == 0),
            "nursing facility or rehabilitation (3, 22)": np.isin(home, ["3", "22"]), "other destination": ~np.isin(home, ["1", "3", "22"])}


def explore(X, y):
    tables = {k: load(full).loc[X.index] for k, full in zip(KINDS, USES)}
    fold = tables["products"]["fold"].to_numpy()
    saved = {k: t[[f"score {c}" for c in CLASSES]].to_numpy(float) for k, t in tables.items()}
    real, T = y.to_numpy(), lasso.targets(y)
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]
    shares = [T[t].mean(axis=0) for t, _ in folds]
    out = {}

    # (1) averages of the saved models
    def on_saved(s, use=None):
        return np.array([quality(real[v], s[v], q, None if use is None else use[v]) for (_, v), q in zip(folds, shares)])

    single = {k: on_saved(s) for k, s in saved.items()}
    out["saved models, one kind"] = {k: show(r) for k, r in single.items()}
    out["saved models, averages"] = {}
    for size in range(2, len(STRONG) + 1):
        for group in itertools.combinations(KINDS if size == 2 else STRONG, size):
            r = on_saved(np.mean([saved[k] for k in group], axis=0))
            best = np.max([single[k] for k in group], axis=0)    # the best member on each fold and score: a hard comparison
            out["saved models, averages"][" + ".join(group)] = {"values": show(r), "minus the best member on each fold": show(r - best)}
    out["average of all strong kinds minus best member on each fold, by group"] = {}
    for g, use in groups_of(X).items():
        if min(((real == c) & use & (fold == k)).sum() for c in CLASSES for k in np.unique(fold)) < 10:    # only in a quick check
            continue
        r = {k: on_saved(saved[k], use) for k in STRONG}
        five = on_saved(np.mean([saved[k] for k in STRONG], axis=0), use)
        out["average of all strong kinds minus best member on each fold, by group"][g] = {
            "rows": int(use.sum()), "single kinds": {k: dict(zip(ORDER, v.mean(axis=0))) for k, v in r.items()},
            "all strong": show(five), "difference": show(five - np.max(list(r.values()), axis=0))}

    # (2) and (3): two separate halves of the training patients
    halves = {k: np.zeros((2, len(X), 3)) for k in KINDS}
    for t, v in folds:
        for h, rows in enumerate(inner_splits(X.iloc[t], y.iloc[t], 2)[0]):
            for k in KINDS:
                torch.cuda.empty_cache()
                halves[k][h][v] = train_kind(k, X.iloc[t[rows]], y.iloc[t[rows]])(X.iloc[v])

    # A product of the errors of two models trained on different patients holds no shared training noise: on average it is
    # (what cannot be known) + (lasting error of one) x (lasting error of the other).
    spread = T.var(axis=0)

    def lasting(a, b, v):
        A, B, t = halves[a][:, v], halves[b][:, v], T[v]
        return (((t - A[0]) * (t - B[1]) + (t - A[1]) * (t - B[0])) / 2).mean(axis=0) / spread

    def plain(a, b, v):
        A, B, t = halves[a][:, v], halves[b][:, v], T[v]
        return ((t - A) * (t - B)).mean(axis=(0, 1)) / spread

    L = np.array([[[lasting(a, b, v) for _, v in folds] for b in KINDS] for a in KINDS])    # kind x kind x fold x class
    P = np.array([[[plain(a, b, v) for _, v in folds] for b in KINDS] for a in KINDS])
    out["squared error as a share of the variance (NO, >30, <30)"] = {
        k: {"with training noise": P[i, i].mean(0), "without training noise": L[i, i].mean(0),
            "training noise": (P[i, i] - L[i, i]).mean(0), "training noise, <30 by fold": (P[i, i] - L[i, i])[:, 2]}
        for i, k in enumerate(KINDS)}
    out["pairs of kinds"] = {}
    for i, j in itertools.combinations(range(len(KINDS)), 2):
        gap = P[i, i] + P[j, j] - 2 * P[i, j]                       # squared disagreement, same patients
        knowledge = L[i, i] + L[j, j] - 2 * L[i, j]                 # the part that stays without training noise
        clean = (L[i, i] + L[j, j] + 2 * L[i, j]) / 4               # error of the average of both, without training noise
        better = np.minimum(L[i, i], L[j, j])
        full = np.array([((saved[KINDS[i]][v] - saved[KINDS[j]][v]) ** 2).mean(axis=0) / spread for _, v in folds])
        out["pairs of kinds"][f"{KINDS[i]} + {KINDS[j]}"] = {
            "order": "NO, >30, <30; a quarter of the squared disagreement is the gain of the average over the mean of both",
            "squared disagreement": gap.mean(0), "of it lasting difference": knowledge.mean(0), "share lasting": knowledge.mean(0) / gap.mean(0),
            "lasting difference by fold": knowledge,
            "squared disagreement of the saved models trained on all rows": full.mean(0),
            "without training noise: error of the better kind minus error of the average": (better - clean).mean(0),
            "the same by fold": better - clean}

    n = len(STRONG)
    out["best weights without training noise, learned on 4 folds and used on the fifth"] = {}
    for c, name in enumerate(CLASSES):
        rows = []
        for f in range(len(folds)):
            A = L[:n, :n, np.arange(len(folds)) != f, c].mean(axis=2)
            w = np.linalg.solve((A + A.T) / 2, np.ones(n))    # smallest error among weights that add up to 1
            w, A = w / w.sum(), L[:n, :n, f, c]
            rows.append([*w, w @ A @ w, A.mean(), np.diag(A).min()])
        out["best weights without training noise, learned on 4 folds and used on the fifth"][name] = {
            "order": f"weights of {STRONG}, error with them, error of the plain average, error of the best single kind", "folds": rows}

    # (3) the same number of patients behind every average
    def on_halves(pick):
        return np.array([np.mean([quality(real[v], np.mean([halves[k][h][v] for k, h in p], axis=0), q) for p in pick], axis=0)
                         for (_, v), q in zip(folds, shares)])

    one = {k: on_halves([[(k, 0)], [(k, 1)]]) for k in KINDS}
    same = {k: on_halves([[(k, 0), (k, 1)]]) for k in KINDS}
    out["trained on halves"] = {k: {"one model": show(one[k]), "average of both halves, same kind": show(same[k])} for k in KINDS}
    out["trained on halves, two kinds"] = {}
    for a, b in itertools.combinations(KINDS, 2):
        crossed = on_halves([[(a, 0), (b, 1)], [(a, 1), (b, 0)]])
        shared = on_halves([[(a, 0), (b, 0)], [(a, 1), (b, 1)]])
        out["trained on halves, two kinds"][f"{a} + {b}"] = {
            "different halves": show(crossed),
            "different halves minus the better of the two same-kind averages": show(crossed - np.maximum(same[a], same[b])),
            "same half minus the better single model": show(shared - np.maximum(one[a], one[b]))}
    five = on_halves([[(k, h) for k in STRONG for h in (0, 1)]])
    out["trained on halves, all strong kinds and both halves"] = {
        "values": show(five), "minus the best same-kind average": show(five - np.max([same[k] for k in STRONG], axis=0))}
    return out
