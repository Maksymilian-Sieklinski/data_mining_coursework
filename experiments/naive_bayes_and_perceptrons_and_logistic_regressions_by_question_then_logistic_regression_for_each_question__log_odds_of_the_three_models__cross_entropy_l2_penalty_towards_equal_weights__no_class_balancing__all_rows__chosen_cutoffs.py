"""Three kinds of models joined with weights of their own for each question: does the patient return, and if so, early?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    PARTS, fit_parts, measure, named)

NAME = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """In the plain average of the same three models, leaving out the two questions model ranked NO and >30 better but <30 worse. So a part
can help one question and harm the other, and equal weights must compromise. Learning weights per question tests this directly; adding more
kinds to the plain average is less useful now, because the averages of saved models hardly gained beyond three kinds."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of NO is higher than that of the plain average of the same three models on every fold.
Why: the parts are not equally good at both questions. The two questions model hardly uses combinations of columns to tell who returns, so
it deserves little weight there, but it knows most about timing after transfers, so it deserves weight in telling early from late returns.
Wrong if: ROC-AUC of NO is equal or lower on any fold. The reason is wrong if the two questions model does not get a smaller share of the weight for
returning than for early return on every fold, or if exchanging the weights of the two questions does not lower ROC-AUC of both NO and <30."""
COMPARE_TO = ["naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 9]
MEMORY_GB = 12
GPU = True

STRENGTHS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]    # C, the inverse of the penalty; the smallest leaves the weights practically equal
FREE = 1000.0                                       # makes the penalty on the common slope negligible
OTHERS = ["products", "kernel", "products of components"]


def log_odds(p, question):
    """Log odds of returning, or of an early return given a return, from the three scores of one model."""
    p = np.maximum(p, 0.001)
    a, b = (p[:, 1] + p[:, 2], p[:, 0]) if question == "whether" else (p[:, 2], p[:, 1])
    return np.log(a / b)


def inputs(tables, question):
    """The average log odds of the parts, and how far each part is from it. A penalty on the second kind pulls towards equal weights."""
    Z = np.column_stack([log_odds(p, question) for p in tables])
    mean = Z.mean(axis=1, keepdims=True)
    return np.hstack([mean * FREE, Z - mean])


def part_weights(classifier):
    w = classifier.coef_[0]
    return w[0] * FREE / (len(w) - 1) + w[1:] - w[1:].mean()


def join(models, tables):
    back, early = (models[q].predict_proba(inputs(tables, q))[:, 1] for q in ("whether", "when"))
    return np.column_stack([1 - back, back * (1 - early), back * early])


def fit_weights(X, y, tables):
    """Penalty by log loss on 5 splits of the held-out predictions; cut-offs from the joined probabilities of the same splits."""
    splits, y = inner_splits(X, y, 5), y.to_numpy()
    target, asked = {"whether": y != "NO", "when": y == "<30"}, {"whether": np.ones(len(y), bool), "when": y != "NO"}
    models, chosen, loss, unseen = {}, {}, {}, {}
    for q in target:
        Z, tried = inputs(tables, q), {}
        for C in STRENGTHS:
            p = np.zeros(len(y))
            for a, b in splits:
                p[b] = LogisticRegression(C=C, max_iter=5000).fit(Z[a][asked[q][a]], target[q][a][asked[q][a]]).predict_proba(Z[b])[:, 1]
            tried[C] = (log_loss(target[q][asked[q]], p[asked[q]]), p)
        loss[q] = {C: v[0] for C, v in tried.items()}
        chosen[q] = min(loss[q], key=loss[q].get)
        unseen[q] = tried[chosen[q]][1]
        models[q] = LogisticRegression(C=chosen[q], max_iter=5000).fit(Z[asked[q]], target[q][asked[q]])
    back, early = unseen["whether"], unseen["when"]
    factors, inner = choose_factors(y, np.column_stack([1 - back, back * (1 - early), back * early]))
    return {"models": models, "C": chosen, "loss": loss, "factors": factors, "inner urgency": inner}


def fit(X_train, y_train):
    model = fit_parts(X_train, y_train, PARTS)
    model["top"] = fit_weights(X_train, y_train, [model["held out"][k] for k in PARTS])
    return model


def predict(model, X):
    p = join(model["top"]["models"], [part(X) for part in model["full"].values()])
    return choose(p, model["top"]["factors"]), p


def explain(folds):
    out = {}
    for f in folds:
        m, y, top = f.model, f.y_valid.to_numpy(), f.model["top"]
        tables, inner = [part(f.X_valid) for part in m["full"].values()], [m["held out"][k] for k in PARTS]

        def score(p, factors):
            return named(measure(y, p, m["shares"], factors))

        def equal(inner, tables):
            factors, _ = choose_factors(f.y_train, np.mean(inner, axis=0))
            return score(np.mean(tables, axis=0), factors)

        def describe(top, names):
            w = {q: part_weights(c) for q, c in top["models"].items()}
            return {"C": top["C"], "factors": top["factors"], "inner log loss": {q: {str(C): v for C, v in t.items()} for q, t in top["loss"].items()},
                    "weights": {q: dict(zip(names, v)) for q, v in w.items()}, "share of the weight": {q: dict(zip(names, v / v.sum())) for q, v in w.items()}}

        found = {**describe(top, PARTS), "learned weights": score(f.class_scores, top["factors"]), "plain average": equal(inner, tables),
                 "best urgency possible on this fold": choose_factors(y, f.class_scores)[1]}
        # Weights of the two questions exchanged. The slope and level of each question stay as they were.
        w = {q: part_weights(c) for q, c in top["models"].items()}
        parts = {}
        for q, other in (("whether", "when"), ("when", "whether")):
            Z = np.column_stack([log_odds(p, q) for p in tables])
            z = Z @ (w[other] / w[other].sum() * w[q].sum()) + top["models"][q].intercept_[0]
            parts[q] = 1 / (1 + np.exp(-z))
        a, b = parts["whether"], parts["when"]
        found["exchanged weights"] = score(np.column_stack([1 - a, a * (1 - b), a * b]), top["factors"])
        # Each question alone: how well does each part, the plain average and the learned weights answer it?
        late = y != "NO"
        for q, rows, t in (("whether", np.ones(len(y), bool), late), ("when", late, y == "<30")):
            candidates = {**dict(zip(PARTS, tables)), "plain average": np.mean(tables, axis=0), "learned weights": f.class_scores}
            found[f"ROC-AUC of the question {q}"] = {k: roc_auc_score(t[rows], log_odds(p, q)[rows]) for k, p in candidates.items()}
        # Does room for weights appear with more, partly overlapping kinds?
        more = fit_parts(f.X_train, f.y_train, OTHERS)
        names = [*PARTS, *OTHERS]
        inner6, tables6 = [*inner, *(more["held out"][k] for k in OTHERS)], [*tables, *(part(f.X_valid) for part in more["full"].values())]
        top6 = fit_weights(f.X_train, f.y_train, inner6)
        p6 = join(top6["models"], tables6)
        found["six kinds"] = {**describe(top6, names), "learned weights": score(p6, top6["factors"]), "plain average": equal(inner6, tables6)}
        out[f"fold {f.number}"] = found
    return out
