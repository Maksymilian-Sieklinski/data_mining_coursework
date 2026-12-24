"""Fair try of plain linear regression: tuned ridge penalty and tuned cut-offs. Later ridge scripts reuse its parts."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from sklearn.compose import make_column_transformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors

NAME = "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: with the same way of choosing the penalty and the cut-offs, linear regression has a lower
urgency score than logistic regression on every fold, by less than 0.01.
Why: untuned, it ranked <30 equally well but >30 a little worse (ROC-AUC 0.653 against 0.660), and was mainly hurt by the
final choice of the largest output, which cut-offs repair. What is left is the worse ranking of >30, so the loss
should be in the F1 of >30 and not in the F2 of <30.
Wrong if: the urgency score is equal or higher on any fold, or lower by 0.01 or more on average. The reason is wrong if the F1 of
>30 is not lower than that of logistic regression, or if the F2 of <30 loses more than the F1 of >30."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [1, 2, 3, 5]
MEMORY_GB = 4

PENALTIES = [1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0]
NAMES = np.array(CLASSES)
FLOOR = 0.001    # outputs below this are raised to it, because cut-offs multiply and a line can go below 0


def make_columns(X):
    """The same preprocessing as the first model."""
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))


def targets(y):
    return np.column_stack([(np.asarray(y) == c).astype(float) for c in CLASSES])


def solve(Z, T, penalties):
    """{penalty: (weights, intercept)} from (X'X + penalty I)^-1 X'y on centred columns."""
    Z = sp.csr_matrix(Z)
    mean, share = np.asarray(Z.mean(axis=0)).ravel(), T.mean(axis=0)
    gram = (Z.T @ Z).toarray() - Z.shape[0] * np.outer(mean, mean)
    right = Z.T @ T - Z.shape[0] * np.outer(mean, share)
    diagonal, found = np.diag(gram).copy(), {}
    for penalty in penalties:
        gram[np.diag_indices_from(gram)] = diagonal + penalty
        w = cho_solve(cho_factor(gram, lower=True, check_finite=False), right, check_finite=False)
        found[penalty] = (w, share - mean @ w)
    return found


def apply(weights, Z):
    return np.asarray(Z @ weights[0]) + weights[1]


def choose(s, factors):
    return NAMES[(np.maximum(s, FLOOR) * factors).argmax(axis=1)]


def fit_ridge(X, y, new_columns, penalties, n_splits=3):
    """Chooses the penalty with the best inner urgency score, each judged with its own best cut-offs."""
    T = targets(y)
    held_out = {k: np.zeros((len(X), 3)) for k in penalties}
    for train, held in inner_splits(X, y, n_splits):
        columns = new_columns(X)
        Z, H = columns.fit_transform(X.iloc[train]), sp.csr_matrix(columns.transform(X.iloc[held]))
        for k, w in solve(Z, T[train], penalties).items():
            held_out[k][held] = apply(w, H)
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, "squared error": ((s - T) ** 2).sum(axis=1).mean(),
                    **{f"ROC-AUC {c}": roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = new_columns(X)
    w = solve(columns.fit_transform(X), T, [best])[best]
    return {"columns": columns, "weights": w, "penalty": best, "factors": tried[best]["factors"], "tried": tried}


def outputs(model, X):
    return apply(model["weights"], sp.csr_matrix(model["columns"].transform(X)))


def brief(y, s, factors):
    r = all_scores(y, choose(s, factors), s)
    return {k: r[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "recall <30", "precision <30",
                              "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}


def pairs(y, s):
    """Ranking by the ratio of the two outputs, as in the logistic regression experiments."""
    s, found = np.log(np.maximum(s, FLOOR)), {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        found[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], s[keep, a] - s[keep, b])
    return found


def fit(X_train, y_train):
    return fit_ridge(X_train, y_train, make_columns, PENALTIES)


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def selection(model):
    return {"chosen penalty": model["penalty"], "chosen factors": model["factors"],
            "tried": {str(k): t for k, t in model["tried"].items()}, "columns": len(model["weights"][0])}


def explain(folds):
    logistic = load(COMPARE_TO[0])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        theirs = logistic.reindex(f.X_valid.index)
        p, their_guess = theirs[[f"score {c}" for c in CLASSES]].to_numpy(), theirs["predicted"].to_numpy()
        a, b = all_scores(y, f.predicted, s), all_scores(y, their_guess, p)
        found = {**selection(m), "training": brief(f.y_train, outputs(m, f.X_train), m["factors"])}
        found["ridge minus logistic"] = {k: a[k] - b[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}
        found["same prediction as logistic"] = (f.predicted == their_guess).mean()
        found["pairs ridge"], found["pairs logistic"] = pairs(y, s), pairs(y, p)
        # How much comes from the cut-offs and how much from the penalty?
        found["largest output"] = brief(y, s, np.ones(3))
        weak = apply(solve(m["columns"].transform(f.X_train), targets(f.y_train), [1.0])[1.0], sp.csr_matrix(m["columns"].transform(f.X_valid)))
        found["penalty 1, its own cut-offs"] = brief(y, weak, m["tried"][1.0]["factors"])
        # Were the cut-offs chosen badly? The best ones for this fold itself, as an upper limit.
        found["best cut-offs on this fold itself"] = dict(zip(("factors", "urgency"), choose_factors(y, np.maximum(s, FLOOR))))
        # Added after the first run. >30 is ranked worse, but its F1 is not lower. Does the worse ranking sit where
        # both models choose <30 anyway, so that it cannot change the final class?
        v = f.X_valid[["number_inpatient", "number_emergency", "number_outpatient"]].sum(axis=1).to_numpy()
        found["by earlier visits"] = {}
        for name, g in (("0", v == 0), ("1-3", (v >= 1) & (v <= 3)), ("4 or more", v >= 4)):
            mixed = np.where(g, their_guess, f.predicted)
            found["by earlier visits"][name] = {
                "share of rows": g.mean(),
                "ROC-AUC >30, ridge minus logistic": roc_auc_score(y[g] == ">30", s[g, 1]) - roc_auc_score(y[g] == ">30", p[g, 1]),
                "ridge predicts NO, >30, <30": [(f.predicted[g] == c).mean() for c in CLASSES],
                "logistic predicts NO, >30, <30": [(their_guess[g] == c).mean() for c in CLASSES],
                "same prediction": (f.predicted[g] == their_guess[g]).mean(),
                # Third reason, added after the second run: NO is out of the question here, and the choice between
                # <30 and >30 uses the ratio of their outputs, which may be ranked equally well by both models.
                "pairs ridge": pairs(y[g], s[g]), "pairs logistic": pairs(y[g], p[g]),
                "mean outputs: observed, ridge, logistic": [targets(y[g]).mean(axis=0), s[g].mean(axis=0), p[g].mean(axis=0)],
                "urgency gained if logistic decides here": all_scores(y, mixed)["urgency"] - a["urgency"]}
        out[f"fold {f.number}"] = found
    return out
