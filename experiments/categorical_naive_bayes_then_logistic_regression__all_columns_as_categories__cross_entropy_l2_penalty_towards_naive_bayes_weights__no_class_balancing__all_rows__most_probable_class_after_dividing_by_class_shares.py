"""Logistic regression whose L2 penalty pulls the weights towards those of naive Bayes instead of towards zero."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.scores import all_scores, urgency_score

NAME = "categorical_naive_bayes_then_logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty_towards_naive_bayes_weights__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression with a penalty towards zero, on every fold.
Why: naive Bayes ranked <30 better than logistic regression when both had fewer than about 22,000 rows, because counting one
column at a time needs little data. With all rows this still holds for the many categories with few <30 patients. A penalty towards zero
forgets what the counts say about such a category; a penalty towards the naive Bayes weights keeps it.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the gain is not larger with 10% of the
patients than with all, or if pulling towards naive Bayes weights shuffled within each column gives the same gain."""
COMPARE_TO = ["logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
              "categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 4

# The compared logistic regression tried 1e-6 to 0.03 and chose 0.001 on every fold. The weaker penalties, which scored worse there
# and take longest, are left out to save time.
PENALTIES = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SCARCE = 100      # explain: a category is scarce if fewer training patients than this who return early have it
SHARES = [0.25, 0.5, 0.75, 1]     # the penalty pulls towards this share of the naive Bayes weights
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
        found = {"chosen": {q: m[q] for q in ("share", "penalty", "converged")}, **{q: m[q] for q in m if q.startswith("inner")}}
        found["validation"] = short(y, f.class_scores, m["shares"])
        found["training"] = short(f.y_train, probabilities(m, f.X_train), m["shares"])
        rng, patients = np.random.default_rng(SEED), patients_of(f.X_train)
        unique = rng.permutation(np.unique(patients))
        # Towards zero, towards naive Bayes, and towards shuffled naive Bayes weights: best penalty of each on validation
        # rows, so that no variant is held back by its penalty. Only for comparing the variants with each other.
        found["best validation ROC-AUC <30 of each centre"] = {}
        for part in (0.03, 0.1, 0.3, 1):
            keep = np.isin(patients, unique[:max(300, int(part * len(unique)))])
            encoder, k = Categories(f.X_train[keep]), class_numbers(f.y_train[keep])
            H, new = encoder(f.X_train[keep]), encoder(f.X_valid)
            nb = naive_bayes_weights(H, k, encoder)
            mixed = nb.copy()
            for a, b in zip(encoder.starts[:-1], encoder.starts[1:]):
                mixed[a:b] = nb[a + rng.permutation(b - a)]
            row = {"rows": int(keep.sum())}
            centres = {"zero": 0 * nb, "naive Bayes": m["share"] * nb, "shuffled naive Bayes": m["share"] * mixed}
            if part == 1:      # does the help come from the categories with few <30 patients, as the reason says?
                scarce = np.asarray(H[k == 2].sum(0)).ravel()[:, None] < SCARCE
                centres["naive Bayes for scarce categories, zero for others"] = m["share"] * nb * scarce
                centres["zero for scarce categories, naive Bayes for others"] = m["share"] * nb * ~scarce
                row["scarce categories, all categories"] = [int(scarce.sum()), len(scarce)]
            for name, centre in centres.items():
                start, best = None, []
                for penalty in [0.1, *reversed(PENALTIES)]:
                    W, bias, start, _ = fit_weights(H, k, penalty, centre, start)
                    best.append(roc_auc_score(y == "<30", softmax(new @ W + bias)[:, 2]))
                row[name] = max(best)
                row["best penalty: " + name] = [0.1, *reversed(PENALTIES)][int(np.argmax(best))]
            row["naive Bayes alone"] = roc_auc_score(y == "<30", softmax(new @ nb + np.log(np.bincount(k, minlength=3) / len(k)))[:, 2])
            found["best validation ROC-AUC <30 of each centre"][str(part)] = row
        out[f"fold {f.number}"] = found
    return out
