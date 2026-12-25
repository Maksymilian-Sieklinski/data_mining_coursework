"""B joins naive Bayes with pairs and two kernels, with settings fixed in the script. Does its score depend on them, and is it as high when they are chosen inside the training folds?"""
import time
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits, outer_folds
from common.predictions import load
from common.scores import urgency_score
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as nb
from experiments import naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as evidence
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import SETTINGS
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join
from experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import makers
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import weight_sizes
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import join as probabilities_of
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import question, scores, solved

NAME = "settings_of_naive_bayes_joined_with_kernels_are_not_fitted_to_the_folds__by_one_step_moves_and_choice_inside_training_on_fold_1"
CONCLUSION = """The urgency score 0.489 of B is not the product of settings fitted to these folds. Written before running, judged on all 5 folds together:
(1) CHOICE INSIDE TRAINING. Every setting of B is chosen again on 3 inner splits of the training folds only: naive Bayes by log loss among the fixed setting and all one-step moves,
each kernel by squared error among 3 widths x 3 penalties and other column weights or evidence. If B is fitted to the folds, this version scores lower on all 5 folds, or by 0.0015 or more on
average (half of what B gains over its better part). If the conclusion holds, it stays within 0.0015.
(2) ONE STEP. Each setting moves one step, everything else fixed, joining weights and cut-offs learned again. If B sits on a lucky peak, some step costs 0.0029 or more on average (all that
B gains over its better part), or the fixed setting beats nearly every move in validation urgency while the inner scores do not prefer it. If it holds, no step costs that much.
(3) CUT-OFFS. Inner urgency far above validation urgency (more than 0.005 on average) would mean that the choice of cut-offs saw its own answers.
Also here: does each part alone, or the plain average of both without a joining regression, score as well as B?"""
USES = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6
GPU = True
FOLDS = [1]
WHETHER, WHEN = ([0.25, 0.5, 1.0], [1.0, 3.0, 10.0]), ([1.0, 2.0, 4.0], [1.0, 3.0, 10.0])
FIXED = "fixed"


@contextmanager
def changed(place, **values):
    old = {k: getattr(place, k) for k in values}
    for k, v in values.items():
        setattr(place, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(place, k, v)


@contextmanager
def column_weight_penalty(v):
    old = weight_sizes.__defaults__
    weight_sizes.__defaults__ = (v,)
    try:
        yield
    finally:
        weight_sizes.__defaults__ = old


def bayes_tables(X, y, V):
    """{setting: scores of V}. The fixed setting is the one of train_kind."""
    out = {}

    def add(name, data, new, caution=10, pairs=300, penalty=1e-3):
        E = nb.with_pairs(data, caution, pairs=pairs)
        w, bias, _ = nb.fit_weights(E, data["k"], data["E"].shape[1], penalty)
        out[name] = nb.scores_of(nb.with_pairs(data, caution, new, pairs), w, bias).astype(float)

    with changed(nb, PAIRS=[600]):
        data = nb.prepare(X, y, [3, 10, 30])
        new = data["encoder"](V)
        add(FIXED, data, new)
        for c in (3, 30):
            add(f"rows of caution {c}", data, new, caution=c)
        for n in (100, 600):
            add(f"{n} pairs", data, new, pairs=n)
        for p in (3e-4, 3e-3):
            add(f"penalty of pairs {p}", data, new, penalty=p)
        for p in (1e-6, 1e-4):
            with changed(nb, COLUMN_PENALTY=p):
                add(f"penalty of columns {p}", data, new)
    for name, values in {"smoothing 0.3": {"ALPHA": 0.3}, "smoothing 3": {"ALPHA": 3.0}, "merge below 25": {"MERGE_BELOW": 25}, "merge below 100": {"MERGE_BELOW": 100},
                         "bins of 1%": {"BIN_SHARE": 0.01}, "bins of 4%": {"BIN_SHARE": 0.04}}.items():
        with changed(nb, **values):
            data = nb.prepare(X, y, [10])
            add(name, data, data["encoder"](V))
    return out


def kernel_answers(X, y, V):
    """{question: {setting: answer for V}}"""
    y, out = np.asarray(y), {"whether": {}, "when": {}}

    def add(q, widths, penalties, label=None):
        part = solved(*question(X, y, q), [(w,) for w in widths], penalties, 1e-3, makers(X, y)[q])
        for (w,), v in scores(part, V).items():
            for j, p in enumerate(penalties):
                out[q][label or (FIXED if (w, p) == SETTINGS[q] else f"width {w}, penalty {p}")] = v[:, j]
        del part
        torch.cuda.empty_cache()

    add("whether", *WHETHER)
    add("when", *WHEN)
    for v in (30.0, 300.0):
        with column_weight_penalty(v):
            for q, (w, p) in SETTINGS.items():
                add(q, [w], [p], f"penalty of column weights {v}")
    with changed(evidence, CAUTION=50):
        add("when", [SETTINGS["when"][0]], [SETTINGS["when"][1]], "evidence with 50 rows of caution")
    return out


def judged(y, c, p, inner):
    return {"urgency": urgency_score(y, c), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]),
            "log loss": log_loss([CLASSES.index(v) for v in y], p / p.sum(1, keepdims=True), labels=[0, 1, 2]), "inner urgency": inner}


def one_fold(X, y, train, valid, saved):
    A, t, V, real = X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid].to_numpy()
    start, b_held, k_held = time.monotonic(), {}, {"whether": {}, "when": {}}
    for a, b in inner_splits(A, t, 3):
        for n, v in bayes_tables(A.iloc[a], t.iloc[a], A.iloc[b]).items():
            b_held.setdefault(n, np.zeros((len(A), 3)))[b] = v
        for q, d in kernel_answers(A.iloc[a], t.iloc[a], A.iloc[b]).items():
            for n, v in d.items():
                k_held[q].setdefault(n, np.zeros(len(A)))[b] = v
    b_new, k_new = bayes_tables(A, t, V), kernel_answers(A, t, V)
    trained = time.monotonic() - start

    answer, number = t.to_numpy(), np.array([CLASSES.index(v) for v in t])
    back = answer != "NO"
    inner = {"naive Bayes": {n: log_loss(number, p, labels=[0, 1, 2]) for n, p in b_held.items()},
             "whether": {n: float(((back - p) ** 2).mean() / back.var()) for n, p in k_held["whether"].items()},
             "when": {n: float((((answer == "<30")[back] - p[back]) ** 2).mean() / (answer == "<30")[back].var()) for n, p in k_held["when"].items()}}
    chosen = {k: min(d, key=d.get) for k, d in inner.items()}

    def tables(n, a, b):
        return [b_held[n], probabilities_of(k_held["whether"][a], k_held["when"][b])], [b_new[n], probabilities_of(k_new["whether"][a], k_new["when"][b])]

    def joined(n=FIXED, a=FIXED, b=FIXED):
        held, new = tables(n, a, b)
        top = fit_weights(A, t, held)
        p = join(top["models"], new)
        c = choose(p, top["factors"])
        return judged(real, c, p, top["inner urgency"]), c

    def without_regression(held, new):
        factors, u = choose_factors(t, held)
        return judged(real, choose(new, factors), new, u)

    fixed, classes = joined()
    held, new = tables(FIXED, FIXED, FIXED)
    out = {"fixed settings": fixed, "saved run of B: urgency": urgency_score(real, saved["predicted"].to_numpy()), "same class as the saved run": float((classes == saved["predicted"].to_numpy()).mean()),
           "chosen inside training": joined(chosen["naive Bayes"], chosen["whether"], chosen["when"])[0], "choice": chosen, "inner loss of every setting": inner,
           "naive Bayes alone": without_regression(held[0], new[0]), "kernels alone": without_regression(held[1], new[1]),
           "plain average of both": without_regression((held[0] + held[1]) / 2, (new[0] + new[1]) / 2)}
    moves = {f"naive Bayes: {n}": joined(n=n)[0] for n in b_held if n != FIXED}
    moves |= {f"whether: {n}": joined(a=n)[0] for n in k_held["whether"] if n != FIXED and ("width 0.5," in n or "penalty 3.0" in n or "column" in n)}
    moves |= {f"when: {n}": joined(b=n)[0] for n in k_held["when"] if n != FIXED and ("width 2.0," in n or "penalty 3.0" in n or "column" in n or "evidence" in n)}
    out["one step"] = moves
    out["one step minus fixed"] = {n: {s: m[s] - fixed[s] for s in m} for n, m in moves.items()}
    out["minutes: training, all"] = [trained / 60, (time.monotonic() - start) / 60]
    return out


def verify(X, y, folds=None):
    saved, splits = load(USES[0]), outer_folds(X, y)
    with neutral_smoothing():
        return {f"fold {f}": one_fold(X, y, *splits[f - 1], saved.reindex(X.index[splits[f - 1][1]])) for f in folds or FOLDS}
