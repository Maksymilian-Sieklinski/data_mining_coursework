"""Categorical naive Bayes on all columns, against a logistic regression that sees exactly the same 0/1 columns."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.predictions import load
from common.scores import all_scores, urgency_score

NAME = "categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is lower than that of the first model (logistic regression) on every fold.
Why: categorical naive Bayes and logistic regression on one-hot columns are the same kind of function (a sum of one
weight per category); they differ in how the weights are found. Naive Bayes sets each column's weights as if it
were alone, so evidence repeated by related columns (diagnoses, medication columns, earlier visits) is counted several times.
Wrong if: ROC-AUC of <30 is equal or higher on any fold. The reason is wrong if logistic regression on the same categories
is not better either; if the gap stays when the columns are made independent within each class by shuffling; or
if the log-odds of naive Bayes are not too extreme (calibration slope of 0.9 or more)."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [3, 4, 5]
MEMORY_GB = 4

ALPHAS = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
MERGE_BELOW = [1, 10, 50, 200]     # categories with fewer training rows are merged into one per column
BIN_SHARE = 0.02
GROUPS = {
    "earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"],
    "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"],
    "discharge disposition": ["discharge_disposition_id"],
    "demographics": ["race", "gender", "age", "weight"],
    "administrative": ["admission_type_id", "admission_source_id", "payer_code", "medical_specialty"],
    "length and amount of care": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"],
    "medication": ["max_glu_serum", "A1Cresult", "metformin", "repaglinide", "nateglinide", "chlorpropamide",
                   "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
                   "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton",
                   "insulin", "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
                   "metformin-rosiglitazone", "metformin-pioglitazone", "change", "diabetesMed"],
}


class Categories:
    """Turns every column into category numbers. Category 0 holds rare and unseen values."""

    def __init__(self, X, merge_below):
        self.edges, self.maps = {}, {}
        for c in X:
            if X[c].dtype != object:
                values, counts = np.unique(X[c], return_counts=True)
                edges, inside = [], 0
                for v, n in zip(values, counts):      # neighbouring values join until a bin has 2% of the rows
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


def log_likelihood(tables, codes):
    return sum(t[codes[:, j]] for j, t in enumerate(tables))


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def train(X, y, alpha, merge_below):
    encoder = Categories(X, merge_below)
    k = class_numbers(y)
    return {"encoder": encoder, "tables": log_tables(count(encoder(X), k, encoder.sizes), alpha),
            "shares": np.bincount(k, minlength=3) / len(k), "alpha": alpha, "merge_below": merge_below}


def fit(X_train, y_train):
    scores = np.zeros((len(MERGE_BELOW), len(ALPHAS), 2))
    splits = inner_splits(X_train, y_train)
    k = class_numbers(y_train)
    names = np.array(CLASSES)
    for a, b in splits:
        for i, merge_below in enumerate(MERGE_BELOW):
            encoder = Categories(X_train.iloc[a], merge_below)
            counts, codes = count(encoder(X_train.iloc[a]), k[a], encoder.sizes), encoder(X_train.iloc[b])
            for j, alpha in enumerate(ALPHAS):
                z = log_likelihood(log_tables(counts, alpha), codes)
                p = softmax(z + np.log(np.bincount(k[a], minlength=3) / len(a)))
                scores[i, j] += [urgency_score(y_train.iloc[b], names[z.argmax(1)]) / len(splits),
                                 roc_auc_score(k[b] == 2, p[:, 2]) / len(splits)]
    i, j = np.unravel_index(scores[:, :, 0].argmax(), scores.shape[:2])
    model = train(X_train, y_train, ALPHAS[j], MERGE_BELOW[i])
    model["inner urgency (rows: merge below, columns: alpha)"] = scores[:, :, 0]
    model["inner ROC-AUC <30 (rows: merge below, columns: alpha)"] = scores[:, :, 1]
    return model


def probabilities(model, X):
    return softmax(log_likelihood(model["tables"], model["encoder"](X)) + np.log(model["shares"]))


def predict(model, X):
    p = probabilities(model, X)
    log_p = log_likelihood(model["tables"], model["encoder"](X))
    return np.array(CLASSES)[log_p.argmax(1)], p


def short(y, p, shares):
    """Every model gets the same final choice: divide by the class shares, then take the largest."""
    s = all_scores(y, np.array(CLASSES)[(p / shares).argmax(1)], p)
    return {k: s[k] for k in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}


def logistic(codes, y):
    encoder = OneHotEncoder(handle_unknown="ignore")
    model = LogisticRegression(C=1.0, max_iter=3000).fit(encoder.fit_transform(codes), class_numbers(y))
    return lambda new: model.predict_proba(encoder.transform(new))


def slope(y, p):
    """Calibration slope of the log-odds of <30: 1 is right, below 1 means too extreme."""
    odds = np.log(p[:, 2] + 1e-15) - np.log(p[:, 0] + p[:, 1] + 1e-15)
    return LogisticRegression(C=np.inf).fit(odds[:, None], np.asarray(y) == "<30").coef_[0, 0]


def shuffle_within_class(codes, k, rng):
    codes = codes.copy()
    for c in range(3):
        rows = np.flatnonzero(k == c)
        for j in range(codes.shape[1]):
            codes[rows, j] = codes[rng.permutation(rows), j]
    return codes


def explain(folds):
    out = {}
    first = load(COMPARE_TO[0])
    for f in folds:
        m, y, p = f.model, f.y_valid.to_numpy(), f.class_scores
        a, w, shares = m["alpha"], m["merge_below"], m["shares"]
        found = {"chosen": {"alpha": a, "merge below": w}, **{x: m[x] for x in m if x.startswith("inner")}}
        codes, new = m["encoder"](f.X_train), m["encoder"](f.X_valid)
        k = class_numbers(f.y_train)
        found["naive Bayes"] = short(y, p, shares)
        found["naive Bayes on training rows"] = short(f.y_train, probabilities(m, f.X_train), shares)

        # The first model with the same final choice (only for validation rows it has scored).
        if f.X_valid.index.isin(first.index).all():
            q = first.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy()
            found["first model, same final choice"] = short(y, q, shares)

        # Same categories, but weights learned together: the cost of assuming independence.
        lr = logistic(codes, f.y_train)
        q = lr(new)
        found["logistic regression on the same categories"] = short(y, q, shares)
        found["logistic regression on the same categories, training rows"] = short(f.y_train, lr(codes), shares)

        # Are the probabilities too extreme?
        found["calibration slope"] = {"naive Bayes": slope(y, p), "logistic regression": slope(y, q)}
        bins = np.array_split(np.argsort(p[:, 2]), 10)
        found["<30 by tenth: mean predicted"] = [p[b, 2].mean() for b in bins]
        found["<30 by tenth: observed share"] = [(y[b] == "<30").mean() for b in bins]

        # Same columns made independent within each class: does the gap disappear?
        rng = np.random.default_rng(SEED)
        codes_s, new_s = shuffle_within_class(codes, k, rng), shuffle_within_class(new, class_numbers(y), rng)
        tables = log_tables(count(codes_s, k, m["encoder"].sizes), a)
        p_s = softmax(log_likelihood(tables, new_s) + np.log(shares))
        q_s = logistic(codes_s, f.y_train)(new_s)
        found["shuffled within class"] = {
            "naive Bayes": short(y, p_s, shares), "logistic regression": short(y, q_s, shares),
            "slope naive Bayes": slope(y, p_s), "slope logistic regression": slope(y, q_s)}

        # Each group alone and left out, for both models.
        found["groups"] = {}
        for name, columns in GROUPS.items():
            inside = [j for j, c in enumerate(m["encoder"].columns) if c in columns]
            outside = [j for j in range(codes.shape[1]) if j not in inside]
            row = {}
            for label, keep in (("alone", inside), ("left out", outside)):
                pn = softmax(sum(m["tables"][j][new[:, j]] for j in keep) + np.log(shares))
                ql = logistic(codes[:, keep], f.y_train)(new[:, keep])
                row[label] = {"naive Bayes ROC-AUC <30": roc_auc_score(y == "<30", pn[:, 2]),
                              "logistic regression ROC-AUC <30": roc_auc_score(y == "<30", ql[:, 2]),
                              "naive Bayes urgency": short(y, pn, shares)["urgency"],
                              "logistic regression urgency": short(y, ql, shares)["urgency"],
                              "naive Bayes slope": slope(y, pn)}
            found["groups"][name] = row

        # Does naive Bayes need fewer patients (L4 p42)?
        patients = patients_of(f.X_train)
        unique = np.random.default_rng(SEED).permutation(np.unique(patients))
        found["fewer patients"] = {}
        for share in (0.01, 0.03, 0.1, 0.3):
            keep = np.isin(patients, unique[:int(share * len(unique))])
            if len(np.unique(k[keep])) < 3:
                continue
            small = train(f.X_train[keep], f.y_train[keep], a, w)
            e = small["encoder"]
            found["fewer patients"][str(share)] = {
                "rows": int(keep.sum()), "naive Bayes": short(y, probabilities(small, f.X_valid), shares),
                "logistic regression": short(y, logistic(e(f.X_train[keep]), f.y_train[keep])(e(f.X_valid)), shares)}
        out[f"fold {f.number}"] = found
    return out
