"""Naive Bayes whose columns count for more or less than once: a logistic regression learns one weight per column.

score(class) = bias(class) + sum over columns of weight(column) * log p(value | class).  All weights 1 is naive Bayes."""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.scores import all_scores, urgency_score

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of plain categorical naive Bayes on every fold.
Why: an exploration showed that within the classes the evidence of diagnoses, number of diagnoses, medications and length of stay is
repeated by other columns, while that of discharge disposition is not. Naive Bayes therefore gives the repeated columns too much say
relative to discharge disposition. One weight per column can undo this without learning new weights for each category.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if a single weight shared by all columns improves
the ranking as much; if the weights do not fall as repetition rises (rank correlation 0 or above on any fold); or if discharge
disposition does not get a higher weight than each of the three diagnosis columns."""
COMPARE_TO = ["categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
              "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 5

ALPHAS = [0.01, 0.1, 1, 10, 100]
PENALTIES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]     # pulls weights towards 1, that is, towards naive Bayes
MERGE_BELOW, BIN_SHARE = 50, 0.02      # 50 won or tied in the inner splits of plain naive Bayes


class Categories:
    """Turns every column into category numbers. Category 0 holds rare and unseen values."""

    def __init__(self, X, merge_below):
        self.edges, self.maps = {}, {}
        for c in X:
            if X[c].dtype != object:
                values, counts = np.unique(X[c], return_counts=True)
                edges, inside = [], 0
                for v, n in zip(values, counts):
                    inside += n
                    if inside >= BIN_SHARE * len(X):
                        edges.append(v)
                        inside = 0
                self.edges[c] = np.array(edges[:-1] if inside == 0 else edges)
            else:
                counts = X[c].value_counts()
                self.maps[c] = {v: i + 1 for i, v in enumerate(sorted(counts.index[counts >= merge_below]))}
        self.columns = list(X)
        self.sizes = [len(self.edges[c]) + 1 if c in self.edges else len(self.maps[c]) + 1 for c in self.columns]

    def __call__(self, X):
        return np.column_stack([
            np.searchsorted(self.edges[c], X[c].to_numpy(), side="left") if c in self.edges
            else X[c].map(self.maps[c]).fillna(0).to_numpy(int) for c in self.columns])


def class_numbers(y):
    return np.array([CLASSES.index(v) for v in y])


def count(codes, k, sizes):
    return [np.bincount(codes[:, j] * 3 + k, minlength=3 * s).reshape(s, 3) for j, s in enumerate(sizes)]


def evidence(counts, alpha, codes):
    """Rows x columns x classes: log p(value | class) minus its mean over the classes (which changes no decision)."""
    out = np.empty((*codes.shape, 3))
    for j, n in enumerate(counts):
        t = np.log((n + alpha) / (n.sum(0) + alpha * len(n)))
        out[:, j] = (t - t.mean(1, keepdims=True))[codes[:, j]]
    return out


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_weights(E, k, penalty, shared=False):
    """Cross-entropy plus penalty/2 * sum (weight - 1)^2. Convex, solved with L-BFGS. The two free biases are not penalised."""
    n, m = E.shape[:2]
    hot = np.eye(3)[k]
    F = E.sum(1, keepdims=True) if shared else E
    size = F.shape[1]

    def loss(v):
        w, bias = v[:size], np.append(0, v[size:])
        z = np.einsum("njk,j->nk", F, w, optimize=True) + bias
        z -= z.max(1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
        d = (np.exp(log_p) - hot) / n
        gradient = np.append(np.einsum("njk,nk->j", F, d, optimize=True) + penalty * (w - 1), d.sum(0)[1:])
        return -(log_p * hot).sum() / n + penalty / 2 * ((w - 1) ** 2).sum(), gradient

    start = np.append(np.ones(size), np.log(np.bincount(k, minlength=3) / n)[1:] - np.log((k == 0).mean()))
    best = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-7})
    return (np.full(m, best.x[0]) if shared else best.x[:size]), np.append(0, best.x[size:]), best.nit, bool(best.success)


def unseen_evidence(X, y, encoder, alpha):
    """Evidence of each training row from tables that were counted without this row's patient."""
    codes, k = encoder(X), class_numbers(y)
    E = np.empty((*codes.shape, 3))
    for a, b in inner_splits(X, y):
        E[b] = evidence(count(codes[a], k[a], encoder.sizes), alpha, codes[b])
    return E


def fit(X_train, y_train):
    k, names, splits = class_numbers(y_train), np.array(CLASSES), inner_splits(X_train, y_train, 3)
    scores = np.zeros((len(ALPHAS), len(PENALTIES)))
    for a, b in splits:
        A, y_a = X_train.iloc[a], y_train.iloc[a]
        encoder = Categories(A, MERGE_BELOW)
        counts, codes = count(encoder(A), k[a], encoder.sizes), encoder(X_train.iloc[b])
        for i, alpha in enumerate(ALPHAS):
            E, new = unseen_evidence(A, y_a, encoder, alpha), evidence(counts, alpha, codes)
            for j, penalty in enumerate(PENALTIES):
                w, bias, *_ = fit_weights(E, k[a], penalty)
                z = np.einsum("njk,j->nk", new, w) + bias - np.log(np.bincount(k[a], minlength=3) / len(a))
                scores[i, j] += urgency_score(y_train.iloc[b], names[z.argmax(1)]) / len(splits)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    encoder = Categories(X_train, MERGE_BELOW)
    E = unseen_evidence(X_train, y_train, encoder, ALPHAS[i])
    w, bias, iterations, success = fit_weights(E, k, PENALTIES[j])
    return {"encoder": encoder, "counts": count(encoder(X_train), k, encoder.sizes), "alpha": ALPHAS[i], "penalty": PENALTIES[j],
            "weights": w, "bias": bias, "shares": np.bincount(k, minlength=3) / len(k), "iterations": iterations,
            "converged": success, "inner urgency (rows: alpha, columns: penalty)": scores}


def probabilities(E, w, bias):
    return softmax(np.einsum("njk,j->nk", E, w) + bias)


def predict(model, X):
    p = probabilities(evidence(model["counts"], model["alpha"], model["encoder"](X)), model["weights"], model["bias"])
    return np.array(CLASSES)[(p / model["shares"]).argmax(1)], p


def ranks(v):
    return np.argsort(np.argsort(v))


def explain(folds):
    out = {}
    for f in folds:
        m, y, k = f.model, f.y_valid.to_numpy(), class_numbers(f.y_train)
        names, shares = m["encoder"].columns, m["shares"]
        E = unseen_evidence(f.X_train, f.y_train, m["encoder"], m["alpha"])
        new = evidence(m["counts"], m["alpha"], m["encoder"](f.X_valid))

        def score(p):
            s = all_scores(y, np.array(CLASSES)[(p / shares).argmax(1)], p)
            odds = np.log(p[:, 2] + 1e-15) - np.log(p[:, 0] + p[:, 1] + 1e-15)
            return {**{q: s[q] for q in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")},
                    "slope": LogisticRegression(C=np.inf).fit(odds[:, None], y == "<30").coef_[0, 0]}

        found = {"chosen": {q: m[q] for q in ("alpha", "penalty", "iterations", "converged")},
                 "inner urgency (rows: alpha, columns: penalty)": m["inner urgency (rows: alpha, columns: penalty)"]}
        w = m["weights"]
        found["one weight per column"] = score(probabilities(new, w, m["bias"]))
        found["all weights 1 (naive Bayes, same settings)"] = score(probabilities(new, np.ones(len(w)), np.log(shares)))
        one, bias, *_ = fit_weights(E, k, 0.0, shared=True)
        found["one weight shared by all columns"] = {"weight": one[0], **score(probabilities(new, one, bias))}

        # Do weights fall as a column's evidence is repeated by others? Only columns that carry evidence can show it.
        gap = E[:, :, 2] - E[:, :, 0]
        within = sum(shares[c] * np.cov(gap[k == c].T) for c in range(3))
        own = np.diag(within)
        repeated = (within.sum(1) - own) / np.maximum(own, 1e-12)
        strong = np.flatnonzero(own >= 0.005)
        found["columns with evidence: weight, own variance, repetition by others"] = {
            names[j]: [w[j], own[j], repeated[j]] for j in strong[np.argsort(-w[strong])]}
        found["rank correlation of weight and repetition"] = np.corrcoef(ranks(w[strong]), ranks(repeated[strong]))[0, 1]

        # The usual shortcut: learning the weights on rows that the tables were counted on.
        seen = evidence(m["counts"], m["alpha"], m["encoder"](f.X_train))
        w_seen, bias_seen, *_ = fit_weights(seen, k, m["penalty"])
        found["weights learned on rows already counted"] = {
            **score(probabilities(new, w_seen, bias_seen)),
            "weights of the three diagnoses": [w_seen[names.index(c)] for c in ("diag_1", "diag_2", "diag_3")]}
        # Freedom per class: two evidence values per column and separate weights for each class.
        flat = lambda e: np.concatenate([e[:, :, 1] - e[:, :, 0], e[:, :, 2] - e[:, :, 0]], axis=1)
        free = LogisticRegression(C=1.0, max_iter=3000).fit(flat(E), k)
        found["separate weights for each class"] = score(free.predict_proba(flat(new)))
        out[f"fold {f.number}"] = found
    return out
