"""Naive Bayes and kernels joined as in the candidate, but for whether a patient returns the balance may depend on how similar the patient is to the training patients of the kernel."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import FREE, STRENGTHS, fit_weights, inputs, join, log_odds
from explorations.naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is import trained

NAME = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_and_for_returning_times_similarity_to_training_patients__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
COMPARE_TO = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MOTIVATED_BY = """naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is: for whether a patient returns, the best share of the kernel grew with the patient's
similarity to the training patients on all 5 usual folds (0.44 to 0.65), and letting it do so lowered the log loss on all folds, by 0.00011. For when it did not, and on ways never seen neither. That look learned the
weights on validation patients of other folds. This is the honest version, with everything learned inside the training folds. Ways never seen were the alternative, but there the balance hardly followed familiarity."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: the log loss of whether a patient returns is lower on every fold than that of the candidate, by about 0.0001, and urgency shows no clear difference.
Why: (1) the kernels know less about patients who resemble few others, so the balance learned on inner held-out predictions moves towards naive Bayes for them. (2) The kernels fail there because a kernel ridge
with few similar patients answers close to the average. (3) The gain is tiny because the two models give nearly the same log-odds, so any balance near one half costs almost nothing.
Wrong if: the log loss is not lower on every fold. Reason 1 is wrong if the share of the kernel is not lower for unfamiliar patients on every fold, or if a familiarity shuffled between patients gains as much.
Reason 2 is wrong if, among the fifth of patients least similar to others, the log-odds of the kernel do not need to be stretched (slope above 1) more than those of naive Bayes on every fold.
Reason 3 is wrong if moving the balance from one half to three quarters costs more than twice what the squared difference of the log-odds predicts, or more than 0.002 in log loss."""
LECTURES = [1, 2, 3, 4, 5, 6]
MEMORY_GB = 10
GPU = True


def spread_of(f):
    return f.mean(), f.std() + 1e-9


def columns(Z2, f, at, balance=True):
    """Inputs of the candidate's join, then familiarity and its product with the average (both free), then its products with the distances from the average (penalised)."""
    g = np.clip((f - at[0]) / at[1], -4, 4)[:, None]
    return np.hstack([Z2, g * FREE, g * Z2[:, :1], *([g * Z2[:, 1:]] if balance else [])])


def fit_whether(X, y, Z2, f, balance=True):
    """As fit_weights does for one question: penalty by log loss on 5 splits of the held-out predictions."""
    t, at, tried = np.asarray(y) != "NO", spread_of(f), {}
    A, splits = columns(Z2, f, at, balance), inner_splits(X, y, 5)
    for C in STRENGTHS:
        p = np.zeros(len(t))
        for a, b in splits:
            p[b] = LogisticRegression(C=C, max_iter=5000).fit(A[a], t[a]).predict_proba(A[b])[:, 1]
        tried[C] = (log_loss(t, p), p)
    C = min(tried, key=lambda c: tried[c][0])
    return {"model": LogisticRegression(C=C, max_iter=5000).fit(A, t), "at": at, "C": C, "loss": {str(c): v[0] for c, v in tried.items()}, "unseen": tried[C][1], "balance": balance}


def back_of(top, Z2, f):
    return top["model"].predict_proba(columns(Z2, f, top["at"], top["balance"]))[:, 1]


def shares(top):
    """Share of the kernel in the log-odds one spread below the average familiarity, at the average and one spread above."""
    w, out = top["model"].coef_[0], []
    for v in (-1, 0, 1):
        mean = FREE * (w[0] + v * w[4])
        apart = w[1:3] + (v * w[5:7] if top["balance"] else 0)
        both = mean / 2 + apart - apart.mean()
        out.append(float(both[1] / both.sum()))
    return out


def with_back(p, back):
    early = p[:, 2] / p[:, 1:].sum(1)
    return np.column_stack([1 - back, back * (1 - early), back * early])


def fit(X_train, y_train):
    held = np.zeros((len(X_train), 9))
    with neutral_smoothing():
        for a, b in inner_splits(X_train, y_train, 3):
            held[b] = trained(X_train.iloc[a], y_train.iloc[a])(X_train.iloc[b])
            torch.cuda.empty_cache()
        run = trained(X_train, y_train)
    tables = [held[:, :3], held[:, 3:6]]
    top = fit_weights(X_train, y_train, tables)
    whether = fit_whether(X_train, y_train, inputs(tables, "whether"), held[:, 7])
    # Cut-offs from the joined probabilities: returning unseen by its join, timing from the candidate's join (two or three numbers learned on these rows).
    factors, inner = choose_factors(y_train, with_back(join(top["models"], tables), whether["unseen"]))
    return {"run": run, "held": held, "top": top, "whether": whether, "factors": factors, "inner urgency": inner}


def predict(model, X):
    with neutral_smoothing():
        D = model["run"](X)
    tables = [D[:, :3], D[:, 3:6]]
    p = with_back(join(model["top"]["models"], tables), back_of(model["whether"], inputs(tables, "whether"), D[:, 7]))
    return choose(p, model["factors"]), p


def explain(folds):
    saved, out = load(COMPARE_TO[0])[[f"score {c}" for c in CLASSES]], {}
    logistic = lambda z: 1 / (1 + np.exp(-z))
    for f in folds:
        m, y, X, rng = f.model, f.y_valid.to_numpy(), f.X_valid, np.random.default_rng(SEED)
        with neutral_smoothing():
            D = m["run"](X)
        H, t = m["held"], y != "NO"
        inner, tables = [H[:, :3], H[:, 3:6]], [D[:, :3], D[:, 3:6]]
        A, B, usual = inputs(inner, "whether"), inputs(tables, "whether"), join(m["top"]["models"], tables)
        visits = lambda V: np.log1p(V["number_inpatient"].to_numpy(float))
        old = saved.loc[X.index].to_numpy().astype(float)

        def judged(back):
            return {"log loss, whether": log_loss(t, back), "ROC-AUC, whether": roc_auc_score(t, back)}

        found = {"C": m["whether"]["C"], "inner log loss": m["whether"]["loss"], "inner log loss of the candidate's join": {str(c): v for c, v in m["top"]["loss"]["whether"].items()}, "factors": m["factors"], "inner urgency": m["inner urgency"],
                 "this model": {**judged(f.class_scores[:, 1:].sum(1)), "share of the kernel, unfamiliar, average, familiar": shares(m["whether"])},
                 "candidate, saved run": judged(old[:, 1:].sum(1)), "candidate's join of these same models": {**judged(usual[:, 1:].sum(1)), "urgency": urgency_score(y, choose(usual, m["top"]["factors"]))},
                 "familiarity of validation minus inner held-out patients, in spreads": float((D[:, 7].mean() - H[:, 7].mean()) / H[:, 7].std())}
        other = {"similarity, but one balance": (H[:, 7], D[:, 7], False), "similarity shuffled": (rng.permutation(H[:, 7]), rng.permutation(D[:, 7]), True),
                 "rows behind the pairs": (H[:, 6], D[:, 6], True), "earlier inpatient visits": (visits(f.X_train), visits(X), True)}
        for name, (a, b, balance) in other.items():
            top = fit_whether(f.X_train, f.y_train, A, a, balance)
            back = back_of(top, B, b)
            found[name] = {**judged(back), "C": top["C"], "share of the kernel, low, average, high": shares(top), "urgency": urgency_score(y, choose(with_back(usual, back), choose_factors(f.y_train, with_back(join(m["top"]["models"], inner), top["unseen"]))[0]))}

        # Reason 2: must the log-odds be stretched where few patients are similar?
        z = np.column_stack([log_odds(p, "whether") for p in tables])
        fifth = np.searchsorted(np.quantile(D[:, 7], [0.2, 0.4, 0.6, 0.8]), D[:, 7])
        slope = lambda v, u: float(LogisticRegression(C=1e6, max_iter=5000).fit(v[:, None], u).coef_[0, 0])
        found["fifths of similarity, least first: slope needed by naive Bayes, by the kernel; ROC-AUC of each"] = [
            [slope(z[fifth == v, j], t[fifth == v]) for j in (0, 1)] + [roc_auc_score(t[fifth == v], z[fifth == v, j]) for j in (0, 1)] for v in range(5)]
        many = X["number_inpatient"].to_numpy() > 3
        back = {"naive Bayes": z[:, 0], "kernel": z[:, 1], "candidate's join": usual[:, 1:].sum(1), "this model": f.class_scores[:, 1:].sum(1)}
        found["4 or more earlier inpatient visits"] = {"rows": int(many.sum()), "share among the fifth least similar": float((many & (fifth == 0)).sum() / many.sum()), "ROC-AUC, whether": {k: roc_auc_score(t[many], v[many]) for k, v in back.items()}}

        # Added after the first run, in which stretching explained little: why is the kernel weaker for patients with 4 or more earlier inpatient visits?
        # If their answers lost the effect of the number of visits, giving the number back repairs the kernel. If they are too local, a wider kernel repairs them. If they are shrunk too much, a smaller penalty does.
        from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import targets
        from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import GivenWeights, question, scores, solved
        lots, was = f.X_train["number_inpatient"].to_numpy() > 3, f.y_train.to_numpy() != "NO"
        with_visits = {}
        for j, name in enumerate(("naive Bayes", "kernel")):
            add = lambda v, V: np.column_stack([v, visits(V)])
            line_ = LogisticRegression(C=1e3, max_iter=5000).fit(add(log_odds(inner[j], "whether")[lots], f.X_train[lots]), was[lots])
            with_visits[name] = roc_auc_score(t[many], line_.decision_function(add(z[many, j], X[many])))
        found["4 or more earlier inpatient visits"]["ROC-AUC, whether, after the number of visits is given back"] = with_visits
        found["4 or more earlier inpatient visits"]["ROC-AUC, whether, of the number of visits alone"] = roc_auc_score(t[many], visits(X)[many])
        a = question(f.X_train, f.y_train, "whether")
        for width, penalties in ((0.5, [0.3, 3.0, 30.0]), (4.0, [0.3, 3.0, 30.0])):
            answers = scores(solved(*a, [(width,)], penalties, 1e-3, lambda: GivenWeights(f.X_train, targets(f.y_train))), X)[(width,)]
            torch.cuda.empty_cache()
            for i, penalty in enumerate(penalties):
                found[f"kernel for whether with width {width} and penalty {penalty}, ROC-AUC of all, of 4 or more visits"] = [roc_auc_score(t, answers[:, i]), roc_auc_score(t[many], answers[many, i])]

        # Reason 3: what does a wrong balance cost, and what does the squared difference of the log-odds predict?
        d, at_half = z[:, 1] - z[:, 0], logistic(z.mean(1))
        cost = {str(s): log_loss(t, logistic((1 - s) * z[:, 0] + s * z[:, 1])) - log_loss(t, at_half) for s in (0.0, 0.25, 0.4, 0.6, 0.75, 1.0)}
        found["cost of another share of the kernel than one half"] = cost
        found["cost predicted for a quarter more or less"] = float((at_half * (1 - at_half) * (0.25 * d) ** 2).mean() / 2)
        found["average cost of a quarter more and a quarter less"] = (cost["0.25"] + cost["0.75"]) / 2
        found["log-odds: correlation, spread of naive Bayes, spread of the difference"] = [float(np.corrcoef(z.T)[0, 1]), float(z[:, 0].std()), float(d.std())]
        out[f"fold {f.number}"] = found
    return out
