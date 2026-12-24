"""Naive Bayes gets half of the learned weight for both questions. Which part of it do the other models lack? It is replaced by variants."""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments import multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as network
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join, log_odds, part_weights
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import NETWORK, STARTS, train_kind

NAME = "naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something"
MOTIVATED_BY = """With weights learned for each question, naive Bayes with pairs gets about half of the weight in both questions on every fold, and it is the only
kind that beat averages of the same kind with almost every partner. It is not known what it holds that the others lack. Joining more models would
not answer this, and learned weights left almost nothing for the other three kinds."""
MODE = "FOCUS"
QUESTION = """What do the networks and the two questions model lack that naive Bayes with pairs supplies: (1) the evidence of pairs of columns, (2) evidence
of rare categories, (3) weights that are counted for each category instead of fitted together, (4) numbers cut into ranges, or (5) only one more
model, whichever it is?"""
LECTURES = [2, 3, 4, 5, 9]
MEMORY_GB = 10
GPU = True

PARTNERS = ["networks", "two questions"]
FULL, PLAIN, FREQUENT, FITTED, AGAIN = VARIANTS = [
    "naive Bayes with pairs", "naive Bayes without pairs", "naive Bayes with pairs, categories under 1,000 rows merged",
    "logistic regression on the categories of naive Bayes", "networks from other random starts"]
PENALTY = 0.001    # of the logistic regression, per row: chosen in all 5 folds of its own experiment
ORDER = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "whether", "when", "<30 found in the top 20%"]


def train_naive_bayes(X, y, merge_below=50, both=False):
    """Naive Bayes with one weight per column and pair; with both=True also the one without pairs, from the same tables."""
    usual, bayes.MERGE_BELOW = bayes.MERGE_BELOW, min(merge_below, len(X) // 60)
    try:
        data = bayes.prepare(X, y, [10])
    finally:
        bayes.MERGE_BELOW = usual
    w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, 10), data["k"], data["E"].shape[1], 1e-3)
    pairs = lambda Z: bayes.scores_of(bayes.with_pairs(data, 10, data["encoder"](Z)), w, bias).astype(float)
    plain = lambda Z: bayes.scores_of(bayes.column_evidence(data["codes"], data["k"], data["encoder"].sizes, data["encoder"](Z)),
                                      data["w"], data["bias"]).astype(float)
    return (pairs, plain) if both else pairs


def train_logistic(X, y):
    categories = bayes.Categories(X, bayes.MERGE_BELOW)
    hot = OneHotEncoder(handle_unknown="ignore").fit(categories(X))
    model = LogisticRegression(C=1 / (PENALTY * len(X)), max_iter=3000).fit(hot.transform(categories(X)), y)
    order = [list(model.classes_).index(c) for c in CLASSES]
    return lambda Z: model.predict_proba(hot.transform(categories(Z)))[:, order]


def train_networks(X, y):
    columns = network.encoder(X).fit(X)
    nets = network.train(network.dense(columns, X), network.codes(y), NETWORK["hidden"],
                         network.starts(NETWORK, range(SEED + 100, SEED + 100 + STARTS)), NETWORK["epochs"])
    return lambda Z: network.probabilities(nets, network.dense(columns, Z)).mean(axis=0)


def train_all(X, y):
    torch.cuda.empty_cache()
    models = {k: train_kind(k, X, y) for k in PARTNERS}
    models[FULL], models[PLAIN] = train_naive_bayes(X, y, both=True)
    models[FREQUENT] = train_naive_bayes(X, y, 1000)
    models[FITTED], models[AGAIN] = train_logistic(X, y), train_networks(X, y)
    return models


def numbers(y, p, use=None):
    if use is not None:
        y, p = y[use], p[use]
    late, top = y != "NO", np.argsort(-p[:, 2], kind="stable")[:len(y) // 5]
    return np.array([*[roc_auc_score(y == c, p[:, i]) for i, c in enumerate(CLASSES)], roc_auc_score(late, log_odds(p, "whether")),
                     roc_auc_score(y[late] == "<30", log_odds(p, "when")[late]), (y[top] == "<30").sum() / (y == "<30").sum()])


def explore(X, y):
    alone, joined, weights, alike = ({} for _ in range(4))
    common, rare = {}, {}
    for t, v in outer_folds(X, y):
        A, b, V, real = X.iloc[t], y.iloc[t], X.iloc[v], y.iloc[v].to_numpy()
        held_out = {k: np.zeros((len(t), 3)) for k in [*PARTNERS, *VARIANTS]}
        for inside, outside in inner_splits(A, b, 3):
            for k, model in train_all(A.iloc[inside], b.iloc[inside]).items():
                held_out[k][outside] = model(A.iloc[outside])
        new = {k: model(V) for k, model in train_all(A, b).items()}
        # How often the first diagnosis of a patient occurs in the training rows: a third with rare ones, a third with common ones.
        often = V["diag_1"].map(A["diag_1"].value_counts()).fillna(0).to_numpy()
        third = np.argsort(np.argsort(often, kind="stable"), kind="stable") * 3 // len(often)
        for name, extra in (("nothing added", []), *((k, [k]) for k in VARIANTS), ("naive Bayes with pairs and logistic regression", [FULL, FITTED])):
            parts = [*PARTNERS, *extra]
            top = fit_weights(A, b, [held_out[k] for k in parts])
            p = join(top["models"], [new[k] for k in parts])
            joined.setdefault(name, []).append(numbers(real, p))
            rare.setdefault(name, []).append(numbers(real, p, third == 0))
            common.setdefault(name, []).append(numbers(real, p, third == 2))
            shares = {q: part_weights(c) for q, c in top["models"].items()}
            weights.setdefault(name, []).append({q: dict(zip(parts, w / w.sum())) for q, w in shares.items()})
        for k, p in new.items():
            alone.setdefault(k, []).append(numbers(real, p))
            alike.setdefault(k, []).append([spearmanr(log_odds(p, q), log_odds(new[j], q))[0] for q in ("whether", "when") for j in PARTNERS])

    def show(rows):
        rows = np.array(rows)
        return {n: [rows[:, i].mean(), rows[:, i].tolist()] for i, n in enumerate(ORDER)}

    def gains(table):
        return {k: show(np.array(r) - np.array(table["nothing added"])) for k, r in table.items() if k != "nothing added"}

    return {"each model alone": {k: show(r) for k, r in alone.items()}, "networks and two questions joined": show(joined["nothing added"]),
            "gain from adding a third model": gains(joined),
            "gain from adding a third model, third of patients with the rarest first diagnosis": gains(rare),
            "gain from adding a third model, third of patients with the most common first diagnosis": gains(common),
            "shares of the weight by fold": weights,
            "rank correlation with the partners: whether (networks, two questions), when (networks, two questions)": {k: np.mean(r, axis=0) for k, r in alike.items()}}
