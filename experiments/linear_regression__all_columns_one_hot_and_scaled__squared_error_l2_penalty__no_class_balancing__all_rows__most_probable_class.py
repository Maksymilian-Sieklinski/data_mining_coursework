"""Linear regression on three 0/1 targets: the first model with only the loss changed."""
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.predictions import load
from common.scores import all_scores

NAME = "linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is lower than that of the first model (logistic regression) on every fold.
Why: (a) a straight line must add risks, while the real risks of these columns combine more like multiplied
odds, so it goes below 0 for low-risk patients and is too low for the highest-risk ones; (b) squared error lets
the few patients with extreme visit counts pull the weights, because a straight line cannot level off.
Wrong if: ROC-AUC of <30 is equal or higher on any fold. Reason (a) is wrong if hardly any output (<1%) is below 0
and the top tenth is not under-predicted; reason (b) is wrong if limiting the visit counts does not shrink the gap."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [1, 2, 3]
MEMORY_GB = 4
FIRST = COMPARE_TO[0]
VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]


def encoder(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))


def targets(y):
    return np.column_stack([(np.asarray(y) == c).astype(float) for c in CLASSES])


class Ridge:
    """Closed form (X'X + penalty I)^-1 X'y on centred columns, so the intercept is not penalised."""
    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def fit(self, Z, T):
        Z = sp.csr_matrix(Z)
        mean, share = np.asarray(Z.mean(axis=0)).ravel(), T.mean(axis=0)
        gram = (Z.T @ Z).toarray() - len(T) * np.outer(mean, mean)
        gram[np.diag_indices_from(gram)] += self.penalty
        self.w = np.linalg.solve(gram, Z.T @ T - len(T) * np.outer(mean, share))
        self.b = share - mean @ self.w
        return self

    def scores(self, Z):
        return sp.csr_matrix(Z) @ self.w + self.b


def fit(X_train, y_train):
    columns = encoder(X_train)
    return columns, Ridge().fit(columns.fit_transform(X_train), targets(y_train))


def outputs(model, X):
    return model[1].scores(model[0].transform(X))


def predict(model, X):
    s = outputs(model, X)
    return np.array(CLASSES)[s.argmax(axis=1)], s


def short(y, s, change=0.0):
    r = all_scores(y, np.array(CLASSES)[(s + change).argmax(axis=1)], s)
    return {k: r[k] for k in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}


def pairs(y, s):
    found = {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        found[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], s[keep, a] - s[keep, b])
    return found


def limited(X):
    X = X.copy()
    X[VISITS] = np.log1p(X[VISITS])
    return X


def first_model_outputs(f):
    """The first model on the training rows of this fold."""
    m = make_pipeline(encoder(f.X_train), LogisticRegression(C=1.0, max_iter=3000)).fit(f.X_train, f.y_train)
    return m.predict_proba(f.X_train)[:, [list(m.classes_).index(c) for c in CLASSES]]


def explain(folds):
    saved = load(FIRST)
    out = {}
    for f in folds:
        s, y = f.class_scores, f.y_valid.to_numpy()
        # In a quick check these are the predictions of the full first model on the same rows.
        p = saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        found = {"training": short(f.y_train, outputs(f.model, f.X_train))}
        found["share of outputs below 0"] = (s < 0).mean(axis=0)
        found["share of outputs above 1"] = (s > 1).mean(axis=0)
        found["range"] = [s.min(axis=0), s.max(axis=0)]
        for name, q in (("linear", s), ("logistic", p)):
            bins = np.array_split(np.argsort(q[:, 2]), 10)
            found[f"{name}: mean output for <30 by tenth"] = [q[b, 2].mean() for b in bins]
            found[f"{name}: observed share of <30 by tenth"] = [(y[b] == "<30").mean() for b in bins]
        found["rank correlation with logistic, per class"] = [spearmanr(s[:, k], p[:, k])[0] for k in range(3)]
        found["pairs linear"] = pairs(y, s)
        found["pairs logistic"] = pairs(y, np.log(p))
        # Same outputs, but each class is judged against its own average.
        shares = targets(f.y_train).mean(axis=0)
        found["minus class shares: linear"] = short(y, s, -shares)
        found["minus class shares: logistic"] = short(y, p, -shares)

        # (b) Same two models after log(1 + count) for the visit counts, so that extremes pull less.
        A, B = limited(f.X_train), limited(f.X_valid)
        found["log counts: linear"] = short(y, outputs(fit(A, f.y_train), B))
        logistic = make_pipeline(encoder(A), LogisticRegression(C=1.0, max_iter=3000)).fit(A, f.y_train)
        order = [list(logistic.classes_).index(c) for c in CLASSES]
        found["log counts: logistic"] = short(y, logistic.predict_proba(B)[:, order])

        # (a) Do risks add or multiply? Observed share of <30 by earlier inpatient visits and discharge.
        inpatient = np.minimum(f.X_train["number_inpatient"], 3)
        home = np.where(f.X_train["discharge_disposition_id"] == "1", "home", np.where(
            f.X_train["discharge_disposition_id"].isin(["3", "22", "5"]), "care facility", "other"))
        table = (f.y_train == "<30").groupby([home, inpatient]).mean().unstack()
        found["observed share of <30: discharge by inpatient visits 0,1,2,3+"] = {
            k: list(v) for k, v in table.iterrows()}
        found["weights of visit counts for <30"] = f.model[1].w[
            [i for i, n in enumerate(f.model[0].get_feature_names_out()) if n.split("__")[1] in VISITS], 2]

        # Added after the first run. ROC-AUC of <30 did not fall, but >30 did: why only >30?
        # Middle class: does the share of >30 stop rising for the patients who return most often?
        visits = f.X_train[VISITS].sum(axis=1).to_numpy()
        limits = [0, 1, 2, 3, 4, 6, 9, 14, 1000]
        group = np.searchsorted(limits, visits)
        fitted, T = outputs(f.model, f.X_train), targets(f.y_train)
        fitted_p = first_model_outputs(f)
        for name, table_ in (("observed", T), ("linear", fitted), ("logistic", fitted_p)):
            found[f"by total earlier visits {limits}: {name} NO, >30, <30"] = [
                table_[group == g].mean(axis=0) for g in range(len(limits))]
        # Is the loss of ranking for >30 found among patients with many visits?
        v = f.X_valid[VISITS].sum(axis=1).to_numpy()
        found["ROC-AUC >30 by earlier visits: linear, logistic"] = {
            name: [roc_auc_score(y[k] == ">30", q[k, 1]) for q in (s, p)]
            for name, k in (("0", v == 0), ("1-3", (v >= 1) & (v <= 3)), ("4 or more", v >= 4))}
        # <30 against >30: the same way of combining the two scores for both models, and a regression on this pair only.
        keep, train = y != "NO", (f.y_train != "NO").to_numpy()
        early = y[keep] == "<30"
        columns = encoder(f.X_train[train])
        Z, V = columns.fit_transform(f.X_train[train]), columns.transform(f.X_valid[keep])
        pair = Ridge().fit(Z, targets(f.y_train[train]))
        pair_logistic = LogisticRegression(C=1.0, max_iter=3000).fit(Z, f.y_train[train] == "<30")
        found["<30 against >30"] = {
            "linear, difference": roc_auc_score(early, s[keep, 2] - s[keep, 1]),
            "logistic, difference": roc_auc_score(early, p[keep, 2] - p[keep, 1]),
            "linear, ratio (outputs at least 0.01)": roc_auc_score(early, np.log(np.maximum(s, 0.01))[keep] @ [0, -1, 1]),
            "logistic, ratio": roc_auc_score(early, np.log(p[keep, 2]) - np.log(p[keep, 1])),
            "linear trained on this pair only": roc_auc_score(early, pair.scores(V)[:, 2]),
            "logistic trained on this pair only": roc_auc_score(early, pair_logistic.decision_function(V))}
        found["spread of outputs for <30: linear, logistic"] = [s[:, 2].std(), p[:, 2].std()]
        found["99.9th percentile of outputs for <30: linear, logistic"] = [np.quantile(q[:, 2], 0.999) for q in (s, p)]
        out[f"fold {f.number}"] = found
    return out
