"""Fair try of logistic regression: tuned L2 penalty, and class cut-offs chosen for the urgency score."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.scores import all_scores

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: the urgency score is at least 0.06 higher than that of the first model on every fold.
Why: (1) the first model fails on <30 in its final class choice, so multiplying its probabilities by factors
chosen for the urgency score repairs most of what can be repaired, while tuning the penalty adds almost nothing
(under a tenth of the gain), because 73,000 rows already fix the useful weights. (2) What then remains is not a wrong
decision rule or wrong probabilities, but probabilities that are too similar between the classes.
Wrong if: the gain is below 0.06 on any fold. Reason 1 is wrong if the tuned penalty gives a tenth or more of the
gain. Reason 2 is wrong if labels drawn at random from the model's own probabilities give an urgency score that differs from
the real one by more than 0.01 (then the probabilities are wrong), or if the factors that are best on the validation fold itself
beat the chosen ones by more than 0.01 (then the rule was chosen badly)."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PENALTIES = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]    # C, the inverse of the strength
NAMES = np.array(CLASSES)


def make_columns(X):
    """The same preprocessing as the first model."""
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    return make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))


def in_order(classifier, Z):
    return classifier.predict_proba(Z)[:, [list(classifier.classes_).index(c) for c in CLASSES]]


def choose(p, factors):
    """The class with the largest probability times factor. The factors act like costs of missing a class."""
    return NAMES[(p * factors).argmax(axis=1)]


def fast_urgency(real, p, factors):
    guess = (p * factors).argmax(axis=1)
    counts = np.bincount(real * 3 + guess, minlength=9).reshape(3, 3)
    hits, are, said = np.diag(counts), counts.sum(axis=1), counts.sum(axis=0)
    f1 = 2 * hits / (are + said)
    return (f1[0] + f1[1] + 5 * hits[2] / (4 * are[2] + said[2])) / 3


def choose_factors(y, p):
    """Best factors for >30 and <30 (NO is fixed at 1): a coarse grid, then a finer one around the winner."""
    real = np.array([CLASSES.index(v) for v in y])
    best, factors = -1, None
    centre, width = np.array([0.5, 1.5]), np.array([1.5, 1.5])    # natural logarithms
    for points, shrink in ((21, 0.15), (13, 0.0)):
        for a in np.linspace(centre[0] - width[0], centre[0] + width[0], points):
            for b in np.linspace(centre[1] - width[1], centre[1] + width[1], points):
                tried = np.array([1, np.exp(a), np.exp(b)])
                score = fast_urgency(real, p, tried)
                if score > best:
                    best, factors = score, tried
        centre, width = np.log(factors[1:]), np.array([shrink, shrink])
    return factors, best


def inner_probabilities(X, y, new_columns, new_classifier, settings, n_splits=3):
    """For every setting, a probability for each training row from a model that did not see its patient."""
    out = {s: np.zeros((len(X), 3)) for s in settings}
    for train, held in inner_splits(X, y, n_splits):
        columns = new_columns(X)
        Z, H = columns.fit_transform(X.iloc[train]), columns.transform(X.iloc[held])
        classifier = new_classifier()
        for s in settings:    # from strong to weak penalty, each starting at the previous solution
            classifier.set_params(C=s)
            out[s][held] = in_order(classifier.fit(Z, y.iloc[train]), H)
    return out


def new_classifier():
    return LogisticRegression(C=1.0, max_iter=3000, warm_start=True)


def fit(X_train, y_train):
    out = inner_probabilities(X_train, y_train, make_columns, new_classifier, PENALTIES)
    tried = {}
    for C, p in out.items():
        factors, score = choose_factors(y_train, p)
        tried[C] = {"factors": factors, "urgency": score, "log loss": cross_entropy(y_train, p),
                    "ROC-AUC <30": roc_auc_score(y_train == "<30", p[:, 2])}
    C = max(tried, key=lambda c: tried[c]["urgency"])
    columns = make_columns(X_train)
    classifier = new_classifier().set_params(C=C).fit(columns.fit_transform(X_train), y_train)
    return {"columns": columns, "classifier": classifier, "factors": tried[C]["factors"], "C": C, "tried": tried}


def cross_entropy(y, p):
    real = np.array([CLASSES.index(v) for v in y])
    return float(-np.log(p[np.arange(len(p)), real] + 1e-15).mean())


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def pairs(y, p):
    found = {}
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        ratio = np.log(p[keep, a] + 1e-12) - np.log(p[keep, b] + 1e-12)
        found[f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], ratio)
    return found


def expected_if_probabilities_were_true(p, factors, repeats=20):
    """Draw each patient's class from the model's own probabilities, then score the same predictions."""
    random, guess, scores = np.random.default_rng(SEED), choose(p, factors), []
    for _ in range(repeats):
        drawn = NAMES[(random.random((len(p), 1)) > p.cumsum(axis=1)[:, :2]).sum(axis=1)]
        scores.append(all_scores(drawn, guess, p))
    return {k: float(np.mean([s[k] for s in scores])) for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "ROC-AUC <30")}


def brief(y, guess):
    s = all_scores(y, guess)
    return {k: s[k] for k in ("urgency", "F1 NO", "F1 >30", "F2 <30", "recall <30", "precision <30")}


def missed_by_history(X, y, guess):
    """Recall of <30, and false alarms, by the number of earlier inpatient visits."""
    earlier = np.minimum(X["number_inpatient"].to_numpy(), 3)
    return {str(k): {"rows": int((earlier == k).sum()), "real <30": int(((earlier == k) & (y == "<30")).sum()),
                     "recall <30": float((guess[(earlier == k) & (y == "<30")] == "<30").mean()),
                     "predicted <30": float((guess[earlier == k] == "<30").mean()),
                     "share really <30": float((y[earlier == k] == "<30").mean())} for k in range(4)}


def explain(folds):
    out = {}
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()}}
        found["log loss of the validation fold"] = cross_entropy(y, p)

        # Reason 1: the same cut-off search at the first model's penalty; the rest of the gain is the penalty.
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)
        plain = in_order(new_classifier().fit(Z, f.y_train), V)
        found["C=1, most probable class"] = brief(y, choose(plain, np.ones(3)))
        found["C=1, chosen factors"] = brief(y, choose(plain, m["tried"][1.0]["factors"]))
        found["chosen C, most probable class"] = brief(y, choose(p, np.ones(3)))
        shares = np.array([(f.y_train == c).mean() for c in CLASSES])
        found["chosen C, divided by class shares"] = brief(y, choose(p, 1 / shares))

        # Reason 2: are the rule and the probabilities right?
        found["if the probabilities were true"] = expected_if_probabilities_were_true(p, m["factors"])
        best, score = choose_factors(y, p)
        found["best factors on this fold itself"] = {"factors": best, "urgency": score}
        found["ROC-AUC by pair"] = pairs(y, p)
        q = in_order(m["classifier"], Z)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])),
                             "ROC-AUC <30": roc_auc_score(f.y_train == "<30", q[:, 2]), "log loss": cross_entropy(f.y_train, q)}

        # What does finding more <30 patients cost the other classes?
        found["factor of <30 multiplied by"] = {
            str(t): brief(y, choose(p, m["factors"] * [1, 1, t])) for t in (0.5, 0.75, 1.25, 1.5, 2)}
        found["by earlier inpatient visits"] = missed_by_history(f.X_valid, y, f.predicted)
        out[f"fold {f.number}"] = found
    return out
