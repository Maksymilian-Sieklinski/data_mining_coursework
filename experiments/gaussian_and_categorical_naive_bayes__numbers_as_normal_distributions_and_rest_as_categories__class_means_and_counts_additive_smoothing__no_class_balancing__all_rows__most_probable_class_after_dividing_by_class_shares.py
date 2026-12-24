"""Mixed naive Bayes: normal distributions for the 8 numeric columns, category counts for the others."""
import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.scores import all_scores, urgency_score

NAME = "gaussian_and_categorical_naive_bayes__numbers_as_normal_distributions_and_rest_as_categories__class_means_and_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: the urgency score is lower than that of categorical naive Bayes on all columns, on every fold.
Why: the three earlier-visit counts are mostly zero with a long tail, so a normal distribution describes them badly. Their
variance differs between the classes, which turns a few large counts into enormous evidence and distorts the evidence at zero.
Wrong if: the urgency score is equal or higher on any fold. The reason is wrong if using bins for only the three
earlier-visit columns does not recover at least half of the loss, or recovers less than using bins for only the other five."""
COMPARE_TO = ["categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"]
LECTURES = [4, 5]
MEMORY_GB = 4

ALPHAS = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
MERGE_BELOW = [1, 10, 50, 200]
TRANSFORMS = {"raw": lambda v: v.astype(float), "log(1+x)": lambda v: np.log1p(v.astype(float))}
WIDENING = [0, 0.03, 0.1, 0.3, 1, 3]      # share of the column's overall variance added to each class variance
BIN_SHARE = 0.02
VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]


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


def log_tables(counts, alpha):
    return [np.log((n + alpha) / (n.sum(0) + alpha * len(n))) for n in counts]


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def moments(v, k):
    """Mean and variance of each class, and the variance of the whole column."""
    return np.array([v[k == c].mean() for c in range(3)]), np.array([v[k == c].var() for c in range(3)]), v.var()


def log_normal(v, moment, widening):
    mean, variance, whole = moment
    variance = variance + widening * whole + 1e-9
    return -0.5 * np.log(2 * np.pi * variance) - (v[:, None] - mean) ** 2 / (2 * variance)


def number_columns(X):
    return [c for c in X if X[c].dtype != object]


def fit(X_train, y_train):
    texts, numbers = [c for c in X_train if X_train[c].dtype == object], number_columns(X_train)
    k, names, splits = class_numbers(y_train), np.array(CLASSES), inner_splits(X_train, y_train)
    shape = (len(TRANSFORMS), len(WIDENING), len(MERGE_BELOW), len(ALPHAS))
    scores = np.zeros(shape)
    for a, b in splits:
        A, B, y_b = X_train.iloc[a], X_train.iloc[b], y_train.iloc[b]
        text_parts = {}
        for q, merge_below in enumerate(MERGE_BELOW):
            encoder = Categories(A[texts], merge_below)
            counts, codes = count(encoder(A[texts]), k[a], encoder.sizes), encoder(B[texts])
            for r, alpha in enumerate(ALPHAS):
                text_parts[q, r] = sum(t[codes[:, j]] for j, t in enumerate(log_tables(counts, alpha)))
        for s, change in enumerate(TRANSFORMS.values()):
            m = {c: moments(change(A[c].to_numpy()), k[a]) for c in numbers}
            for t, widening in enumerate(WIDENING):
                part = sum(log_normal(change(B[c].to_numpy()), m[c], widening) for c in numbers)
                for (q, r), text in text_parts.items():
                    scores[s, t, q, r] += urgency_score(y_b, names[(part + text).argmax(1)]) / len(splits)
    s, t, q, r = np.unravel_index(scores.argmax(), shape)
    encoder = Categories(X_train, MERGE_BELOW[q])          # also bins the numbers, used only in explain
    change = list(TRANSFORMS)[s]
    return {"encoder": encoder, "tables": log_tables(count(encoder(X_train), k, encoder.sizes), ALPHAS[r]),
            "moments": {n: {c: moments(f(X_train[c].to_numpy()), k) for c in numbers} for n, f in TRANSFORMS.items()},
            "shares": np.bincount(k, minlength=3) / len(k), "transform": change, "widening": WIDENING[t],
            "alpha": ALPHAS[r], "merge below": MERGE_BELOW[q],
            "inner best urgency (rows: transform, columns: widening)": scores.max((2, 3)),
            "inner best urgency (rows: merge below, columns: alpha)": scores.max((0, 1))}


def column_parts(model, X, transform=None, widening=None):
    """log p(x|y) of every column: normal for numbers, and separately the binned version of the same numbers."""
    transform = model["transform"] if transform is None else transform
    widening = model["widening"] if widening is None else widening
    codes = model["encoder"](X)
    binned = {c: model["tables"][j][codes[:, j]] for j, c in enumerate(X)}
    normal = {c: log_normal(TRANSFORMS[transform](X[c].to_numpy()), model["moments"][transform][c], widening)
              for c in number_columns(X)}
    return normal, binned


def predict(model, X):
    normal, binned = column_parts(model, X)
    z = sum(normal.get(c, binned[c]) for c in X)
    return np.array(CLASSES)[z.argmax(1)], softmax(z + np.log(model["shares"]))


def slope(y, p):
    odds = np.log(p[:, 2] + 1e-15) - np.log(p[:, 0] + p[:, 1] + 1e-15)
    return LogisticRegression(C=np.inf).fit(odds[:, None], np.asarray(y) == "<30").coef_[0, 0]


def explain(folds):
    out = {}
    for f in folds:
        m, X, y = f.model, f.X_valid, f.y_valid.to_numpy()
        prior = np.log(m["shares"])

        def score(z):
            p = softmax(z + prior)
            s = all_scores(y, np.array(CLASSES)[z.argmax(1)], p)
            return {**{q: s[q] for q in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")},
                    "slope": slope(y, p)}

        numbers = number_columns(X)
        others = [c for c in numbers if c not in VISITS]
        found = {"chosen": {q: m[q] for q in ("transform", "widening", "alpha", "merge below")},
                 **{q: m[q] for q in m if q.startswith("inner")}}
        k = class_numbers(f.y_train)
        for name, setting in (("chosen settings", {}), ("raw numbers, no widening", {"transform": "raw", "widening": 0}),
                              ("log numbers, no widening", {"transform": "log(1+x)", "widening": 0})):
            normal, binned = column_parts(m, X, **setting)

            def mixed(use_bins):
                return score(sum(binned[c] if c in use_bins or c not in normal else normal[c] for c in X))

            found[name] = {"all numbers normal": mixed([]), "earlier visits in bins": mixed(VISITS),
                           "other five in bins": mixed(others), "all in bins": mixed(numbers),
                           "one column in bins": {c: mixed([c])["urgency"] for c in numbers},
                           "one column alone, ROC-AUC <30: normal, bins": {
                               c: [roc_auc_score(y == "<30", softmax(normal[c] + prior)[:, 2]),
                                   roc_auc_score(y == "<30", softmax(binned[c] + prior)[:, 2])] for c in numbers},
                           "one column, largest and mean size of evidence <30 against NO: normal, bins": {
                               c: [g(np.abs(part[:, 2] - part[:, 0])) for part in (normal[c], binned[c])
                                   for g in (np.max, np.mean)] for c in numbers}}
        found["shape within classes: skewness and extra kurtosis, raw then log (normal: 0)"] = {
            c: [[g(change(f.X_train[c].to_numpy()[k == q])) for g in (skew, kurtosis)]
                for change in TRANSFORMS.values() for q in range(3)] for c in numbers}
        found["class means and variances, raw"] = {c: m["moments"]["raw"][c][:2] for c in numbers}
        out[f"fold {f.number}"] = found
    return out
