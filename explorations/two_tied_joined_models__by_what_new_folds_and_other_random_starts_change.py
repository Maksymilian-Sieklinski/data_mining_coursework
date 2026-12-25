"""Two joined models tie on the folds on which most of their settings were chosen. Do they still tie on other folds, and whose answers depend more on chance?"""
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, fbeta_score

import explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge as kinds
from common.data import CLASSES, patients_of
from common.folds import SEED, assign_folds, inner_splits
from common.predictions import load
from common.scores import all_scores
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose
from experiments.naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import bayes, kernels
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join

NAME = "two_tied_joined_models__by_what_new_folds_and_other_random_starts_change"
MOTIVATED_BY = """The two best joined models tie at urgency 0.489 on the same 5 folds on which earlier work compared about 90 models and fixed most of their settings. A score that rests on luck with these folds falls
when patients are dealt into other folds. This is asked beside the loss on new ways of recording, because it is the second thing a tie leaves open; comparing how simple the two are needs no run."""
MODE = "BROAD"
QUESTION = """Patients are dealt into 5 folds again, twice, with other seeds, and both models (A: three kinds of model, B: naive Bayes and kernels) are trained with unchanged settings on the same folds.
(1) Do they still tie? (2) How many patients get another class when only the training patients change, and when only the random starts of the networks change (B has no random starts)?
Rule written before the run: urgency higher on all 10 new folds favours that model. Otherwise the model that gives fewer patients another class, by at least 1 percentage point in all 3 pairs of partitions, is
less dependent on chance and is favoured on that point only. If neither happens, this test favours neither.
Expected: still a tie, both scores about as high as before, and B a little steadier, because the networks of A bring random starts. That reason is wrong if other starts change the class of fewer than 1 in 100 patients."""
THREE = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
TWO = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10
GPU = True
PARTITIONS = [101, 102]
OTHER_STARTS = 1000
DRAWS = 300
MAKE = {"naive Bayes": bayes, "networks": lambda X, y: kinds.train_kind("networks", X, y), "two questions": lambda X, y: kinds.train_kind("two questions", X, y), "kernels": kernels}
MODELS = {"A": ["naive Bayes", "networks", "two questions"], "B": ["naive Bayes", "kernels"]}
SCORES = ["urgency", "F1 NO", "F1 >30", "F2 <30", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30"]


def scored(y, c, p):
    s = all_scores(y, c, p)
    return {k: s[k] for k in SCORES}


def urgency(y, c):
    return (f1_score(y, c, labels=["NO"], average="macro") + f1_score(y, c, labels=[">30"], average="macro") + fbeta_score(y, c, beta=2, labels=["<30"], average="macro")) / 3


def explore(X, y):
    with neutral_smoothing():
        return run(X, y)


def run(X, y):
    real, patients, out = y.to_numpy(), patients_of(X), {}
    saved = {"A": load(THREE).loc[X.index], "B": load(TWO).loc[X.index]}
    classes = {"usual folds": {m: t["predicted"].to_numpy().astype(object) for m, t in saved.items()}}
    fold_scores, starts_changed, seconds, chosen = {}, [], [], {}
    fold_scores["usual folds"] = [{m: scored(real[t["fold"] == k], t["predicted"][t["fold"] == k].to_numpy(), t.loc[t["fold"] == k, [f"score {c}" for c in CLASSES]].to_numpy()) for m, t in saved.items()}
                                  for k in np.unique(saved["A"]["fold"])]
    for seed in PARTITIONS:
        fold = assign_folds(patients, y, 5, seed)
        name = f"folds dealt with seed {seed}"
        classes[name] = {m: np.empty(len(y), object) for m in MODELS}
        fold_scores[name], chosen[name] = [], []
        for k in range(5):
            start = time.monotonic()
            train, new = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            A, t = X.iloc[train], y.iloc[train]
            held, full = {n: np.zeros((len(train), 3)) for n in MAKE}, {}
            for a, b in inner_splits(A, t, 3):
                for n, make in MAKE.items():
                    held[n][b] = make(A.iloc[a], t.iloc[a])(A.iloc[b])
                    torch.cuda.empty_cache()
            for n, make in MAKE.items():
                full[n] = make(A, t)(X.iloc[new]).astype(float)
                torch.cuda.empty_cache()
            row, tops = {}, {}
            for m, parts in MODELS.items():
                tops[m] = fit_weights(A, t, [held[n] for n in parts])
                p = join(tops[m]["models"], [full[n] for n in parts])
                c = choose(p, tops[m]["factors"])
                classes[name][m][new] = c
                row[m] = scored(real[new], c, p)
            # Only the random starts of A's networks change; joining weights, cut-offs, patients and the other parts stay.
            kinds.SEED = SEED + OTHER_STARTS
            try:
                nets = MAKE["networks"](A, t)(X.iloc[new]).astype(float)
            finally:
                kinds.SEED = SEED
            p = join(tops["A"]["models"], [full["naive Bayes"], nets, full["two questions"]])
            c = choose(p, tops["A"]["factors"])
            row["A, networks with other random starts"] = scored(real[new], c, p)
            starts_changed.append(float((c != classes[name]["A"][new]).mean()))
            fold_scores[name].append(row)
            chosen[name].append({m: {"C": top["C"], "factors": np.asarray(top["factors"]).tolist()} for m, top in tops.items()})
            seconds.append(time.monotonic() - start)

    names, rng = list(classes), np.random.default_rng(SEED)
    out["scores by fold"] = {n: {m: {s: [f[m][s] for f in rows] for s in SCORES} for m in rows[0]} for n, rows in fold_scores.items()}
    out["average and spread over the folds"] = {n: {m: {s: [float(np.mean(v)), float(np.std(v, ddof=1))] for s, v in d.items()} for m, d in e.items()} for n, e in out["scores by fold"].items()}
    out["B minus A by fold"] = {n: {s: [f["B"][s] - f["A"][s] for f in rows] for s in SCORES} for n, rows in fold_scores.items()}
    out["share of patients given another class by A with other random starts, by fold"] = starts_changed
    out["share of visits given another class when patients are dealt into other folds"] = {
        f"{a} / {b}": {m: float((classes[a][m] != classes[b][m]).mean()) for m in MODELS} for i, a in enumerate(names) for b in names[i + 1:]}
    out["the same for real <30 patients: found in one partition only"] = {
        f"{a} / {b}": {m: float(((classes[a][m] == "<30") != (classes[b][m] == "<30"))[real == "<30"].mean()) for m in MODELS} for i, a in enumerate(names) for b in names[i + 1:]}
    out["share of visits to which A and B give different classes"] = {n: float((d["A"] != d["B"]).mean()) for n, d in classes.items()}
    # How large a difference between A and B can the choice of patients alone make? Patients are drawn again, with all their visits.
    who = np.unique(patients, return_inverse=True)[1]
    order = np.argsort(who, kind="stable")
    draws = {n: [] for n in names}
    for _ in range(DRAWS):
        times = np.bincount(rng.integers(0, who.max() + 1, who.max() + 1), minlength=who.max() + 1)
        rows = np.repeat(order, times[who[order]])
        for n in names:
            draws[n].append(urgency(real[rows], classes[n]["B"][rows]) - urgency(real[rows], classes[n]["A"][rows]))
    out["B minus A in urgency over all visits, patients drawn again: average, 2.5% and 97.5%"] = {n: [float(np.mean(v)), *np.percentile(v, [2.5, 97.5]).tolist()] for n, v in draws.items()}
    out["penalties and factors"], out["seconds per fold"] = chosen, seconds
    return out
