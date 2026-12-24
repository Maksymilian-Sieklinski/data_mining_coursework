"""Logistic regression on the 0/1 columns that categorical naive Bayes uses, with a tuned L2 penalty."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.scores import all_scores, urgency_score

NAME = "logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: the urgency score is higher than that of categorical naive Bayes on every fold.
Why: both models give one weight to each category of the same columns. Logistic regression finds the weights together, so repeated
evidence is shared out between related columns instead of counted several times; with a tuned penalty it no longer overfits as much as
with the default penalty, so nothing is left in which naive Bayes is safer.
Wrong if: the urgency score is equal or lower on any fold. The reason is wrong if the weights of the three diagnosis columns are not
shrunk more, relative to naive Bayes, than those of discharge disposition; or if the gap between training and
validation ROC-AUC of <30 is not smaller than with a penalty of the default size (0.045)."""
COMPARE_TO = ["categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 4

PENALTIES = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SHARES = [0]     # centre of the penalty: 0 is the ordinary L2 penalty
MERGE_BELOW, BIN_SHARE, ALPHA = 50, 0.02, 1.0      # 50 and 1 won or tied in the inner splits of plain naive Bayes


class Categories:
    """Turns every column into 0/1 columns. The first category of each column holds rare and unseen values."""

    def __init__(self, X):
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
                self.maps[c] = {v: i + 1 for i, v in enumerate(sorted(counts.index[counts >= MERGE_BELOW]))}
        self.columns = list(X)
        self.sizes = np.array([len(self.edges[c]) + 1 if c in self.edges else len(self.maps[c]) + 1 for c in self.columns])
        self.starts = np.append(0, np.cumsum(self.sizes))

    def __call__(self, X):
        codes = np.column_stack([
            np.searchsorted(self.edges[c], X[c].to_numpy(), side="left") if c in self.edges
            else X[c].map(self.maps[c]).fillna(0).to_numpy(int) for c in self.columns]) + self.starts[:-1]
        n, m = codes.shape
        return csr_matrix((np.ones(n * m), codes.ravel(), np.arange(0, n * m + 1, m)), shape=(n, self.starts[-1]))


def class_numbers(y):
    return np.array([CLASSES.index(v) for v in y])


def naive_bayes_weights(H, k, encoder):
    """One weight per category and class, as naive Bayes sets them, centred over the classes."""
    n = np.asarray(H.T @ np.eye(3)[k])
    J = np.repeat(encoder.sizes, encoder.sizes)[:, None]
    t = np.log((n + ALPHA) / (np.bincount(k, minlength=3) + ALPHA * J))
    return t - t.mean(1, keepdims=True)


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_weights(H, k, penalty, centre, start=None):
    """Cross-entropy plus penalty/2 * squared distance of the weights from `centre`. Convex. Biases are not penalised."""
    n, d = H.shape
    hot, Ht = np.eye(3)[k], H.T.tocsr()
    base = H @ centre

    def loss(v):
        v = v.reshape(d + 1, 3)
        z = base + H @ v[:d] + v[d]
        z -= z.max(1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
        r = (np.exp(log_p) - hot) / n
        gradient = np.vstack([Ht @ r + penalty * v[:d], r.sum(0)])
        return -(log_p * hot).sum() / n + penalty / 2 * (v[:d] ** 2).sum(), gradient.ravel()

    start = np.zeros((d + 1, 3)) if start is None else start
    best = minimize(loss, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 4000, "ftol": 1e-9, "gtol": 1e-6})
    v = best.x.reshape(d + 1, 3)
    return centre + v[:d], v[d], v, bool(best.success)


def fit(X_train, y_train):
    k, names, splits = class_numbers(y_train), np.array(CLASSES), inner_splits(X_train, y_train, 3)
    urgency, auc = np.zeros((2, len(SHARES), len(PENALTIES)))
    for a, b in splits:
        encoder = Categories(X_train.iloc[a])
        H, new, y_b = encoder(X_train.iloc[a]), encoder(X_train.iloc[b]), y_train.iloc[b]
        nb = naive_bayes_weights(H, k[a], encoder)
        shares = np.bincount(k[a], minlength=3) / len(a)
        for i, s in enumerate(SHARES):
            start = None
            for j in reversed(range(len(PENALTIES))):       # from strong to weak, starting from the last solution
                W, bias, start, _ = fit_weights(H, k[a], PENALTIES[j], s * nb, start)
                p = softmax(new @ W + bias)
                urgency[i, j] += urgency_score(y_b, names[(p / shares).argmax(1)]) / len(splits)
                auc[i, j] += roc_auc_score(k[b] == 2, p[:, 2]) / len(splits)
    i, j = np.unravel_index(urgency.argmax(), urgency.shape)
    return {**train(X_train, y_train, PENALTIES[j], SHARES[i]),
            "inner urgency (rows: share of naive Bayes weights, columns: penalty)": urgency,
            "inner ROC-AUC <30 (rows: share of naive Bayes weights, columns: penalty)": auc}


def train(X, y, penalty, share):
    encoder, k = Categories(X), class_numbers(y)
    H = encoder(X)
    W, bias, _, success = fit_weights(H, k, penalty, share * naive_bayes_weights(H, k, encoder))
    return {"encoder": encoder, "W": W, "bias": bias, "penalty": penalty, "share": share, "converged": success,
            "shares": np.bincount(k, minlength=3) / len(k)}


def probabilities(model, X):
    return softmax(model["encoder"](X) @ model["W"] + model["bias"])


def predict(model, X):
    p = probabilities(model, X)
    return np.array(CLASSES)[(p / model["shares"]).argmax(1)], p


def short(y, p, shares):
    s = all_scores(y, np.array(CLASSES)[(p / shares).argmax(1)], p)
    odds = np.log(p[:, 2] + 1e-15) - np.log(p[:, 0] + p[:, 1] + 1e-15)
    return {**{q: s[q] for q in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")},
            "slope": LogisticRegression(C=np.inf).fit(odds[:, None], np.asarray(y) == "<30").coef_[0, 0]}


def explain(folds):
    out = {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        found = {"chosen": {q: m[q] for q in ("penalty", "converged")}, **{q: m[q] for q in m if q.startswith("inner")}}
        found["validation"] = short(y, f.class_scores, m["shares"])
        found["training"] = short(f.y_train, probabilities(m, f.X_train), m["shares"])
        # Size of a column's weights relative to naive Bayes: regression through 0 of one on the other, <30 against NO.
        e, k = m["encoder"], class_numbers(f.y_train)
        H = e(f.X_train)
        nb = naive_bayes_weights(H, k, e)
        rows = np.asarray(H.sum(0)).ravel()
        a, b = nb[:, 2] - nb[:, 0], m["W"][:, 2] - m["W"][:, 0]
        ratio = {}
        for j, c in enumerate(e.columns):
            part = slice(e.starts[j], e.starts[j + 1])
            r = rows[part]
            x, z = a[part] - (a[part] * r).sum() / r.sum(), b[part] - (b[part] * r).sum() / r.sum()
            own = (r * x * x).sum() / r.sum()
            if own >= 0.005:
                ratio[c] = (r * x * z).sum() / r.sum() / own
        found["size of the weights relative to naive Bayes"] = dict(sorted(ratio.items(), key=lambda q: -q[1]))
        out[f"fold {f.number}"] = found
    return out
