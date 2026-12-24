"""The linear reference for the kernel experiments: same rows, columns, loss and final class choice."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import all_scores, urgency_score

NAME = "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share"
HYPOTHESIS = """Prediction: the urgency score is higher than that of the first model on every fold, although only 20,000 rows are used.
Why: (a) dividing each score by the class share repairs the neglect of <30, which is worth far more urgency than
(b) the ranking lost by training on 20,000 instead of about 73,000 rows; and (c) squared error on 0/1 targets ranks
patients about as well as cross-entropy on the same rows (ROC-AUC of <30 within 0.01).
Wrong if: the urgency score is lower on any fold. Part (a) is wrong if the same ridge model with the largest raw score
also beats the first model, (b) if ROC-AUC of <30 drops by more than 0.03, (c) if logistic regression on the same rows differs by more than 0.01."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [1, 2, 3, 5, 6]
MEMORY_GB = 4

ROWS = 20_000
PENALTIES = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts))


def sample(X, y):
    keep = np.sort(np.random.default_rng(SEED).permutation(len(X))[:ROWS])
    return X.iloc[keep], y.iloc[keep]


def targets(y):
    return np.column_stack([(np.asarray(y) == c).astype(float) for c in CLASSES])


def choose(scores, shares):
    return np.array(CLASSES)[(scores / shares).argmax(axis=1)]


def fit(X_train, y_train):
    X, y = sample(X_train, y_train)
    inner = {p: [] for p in PENALTIES}
    for a, b in inner_splits(X, y):
        enc = encoder(X).fit(X.iloc[a])
        A, B, T = enc.transform(X.iloc[a]), enc.transform(X.iloc[b]), targets(y.iloc[a])
        for p in PENALTIES:
            s = Ridge(alpha=p).fit(A, T).predict(B)
            inner[p].append([urgency_score(y.iloc[b], choose(s, T.mean(axis=0))),
                             roc_auc_score(y.iloc[b] == "<30", s[:, 2])])
    inner = {p: np.mean(v, axis=0) for p, v in inner.items()}
    best = max(inner, key=lambda p: inner[p][0])
    enc = encoder(X).fit(X)
    T = targets(y)
    return {"enc": enc, "ridge": Ridge(alpha=best).fit(enc.transform(X), T), "shares": T.mean(axis=0),
            "penalty": best, "inner": inner, "rows": X.index}


def rows_used(model):
    return model["rows"]


def predict(model, X):
    s = model["ridge"].predict(model["enc"].transform(X))
    return choose(s, model["shares"]), s


def pairs(y, s, shares):
    y, r, out = np.asarray(y), s / shares, {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        out[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], r[keep, a] - r[keep, b])
    return out


def short(y, s, predicted):
    r = all_scores(y, predicted, s)
    return {k: r[k] for k in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}


def explain(folds):
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"penalty": m["penalty"], "inner urgency and ROC-AUC <30": m["inner"],
                 "columns after one-hot": m["ridge"].coef_.shape[1]}
        found["ridge, largest raw score"] = short(y, s, np.array(CLASSES)[s.argmax(axis=1)])
        X, t = f.X_train.loc[m["rows"]], f.y_train.loc[m["rows"]]
        train = predict(m, X)
        found["training"] = short(t, train[1], train[0])
        found["ROC-AUC by pair"] = pairs(y, s, m["shares"])
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(m["enc"].transform(X), t)
        p = lr.predict_proba(m["enc"].transform(f.X_valid))[:, [list(lr.classes_).index(c) for c in CLASSES]]
        found["logistic, same rows, divided by class shares"] = short(y, p, choose(p, m["shares"]))
        found["logistic, same rows, largest probability"] = short(y, p, np.array(CLASSES)[p.argmax(axis=1)])
        out[f"fold {f.number}"] = found
    return out
