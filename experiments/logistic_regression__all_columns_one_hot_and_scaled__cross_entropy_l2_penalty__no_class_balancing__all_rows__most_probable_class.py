"""First model of the project: multinomial logistic regression with the standard recipe."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES, patients_of
from common.folds import SEED
from common.scores import all_scores

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class"
HYPOTHESIS = """Prediction: recall of <30 is below 0.05 on every fold.
Why: the model can rank <30 patients better than chance (ROC-AUC above 0.55), and its probabilities are
about right, but <30 is so rare (11%) that its probability is almost never the largest of the three. The
failure is therefore in the final class choice and not in what the model learned.
Wrong if: recall of <30 is 0.05 or more on any fold. The reason is wrong if ROC-AUC of <30 is 0.55 or less, if the
probabilities of <30 are far from the observed shares, or if dividing the same probabilities by the class
shares does not raise the recall of <30 clearly."""
COMPARE_TO = []
LECTURES = [2, 3, 5]
MEMORY_GB = 4

GROUPS = {
    "earlier visits": ["number_inpatient", "number_emergency", "number_outpatient"],
    "diagnoses": ["diag_1", "diag_2", "diag_3", "number_diagnoses"],
    "discharge disposition": ["discharge_disposition_id"],
    "demographics": ["race", "gender", "age", "weight"],
    "administrative": ["admission_type_id", "admission_source_id", "payer_code", "medical_specialty"],
}


def build(X):
    numbers = [c for c in X if X[c].dtype != object]
    texts = [c for c in X if X[c].dtype == object]
    # '?' stays a category of its own. Categories with under 50 training rows are merged into one per column.
    columns = make_column_transformer(
        (StandardScaler(), numbers),
        (OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist"), texts))
    return make_pipeline(columns, LogisticRegression(C=1.0, max_iter=3000))


def fit(X_train, y_train):
    return build(X_train).fit(X_train, y_train)


def probabilities(model, X):
    order = [list(model.classes_).index(c) for c in CLASSES]
    return model.predict_proba(X)[:, order]


def predict(model, X):
    p = probabilities(model, X)
    return np.array(CLASSES)[p.argmax(axis=1)], p


def short(y, p, predicted=None):
    if predicted is None:
        predicted = np.array(CLASSES)[p.argmax(axis=1)]
    s = all_scores(y, predicted, p)
    return {k: s[k] for k in ("urgency", "recall <30", "precision <30", "ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30")}


def explain(folds):
    out = []
    for f in folds:
        p, y = f.class_scores, f.y_valid.to_numpy()
        early = p[:, 2]
        shares = np.array([(f.y_train == c).mean() for c in CLASSES])
        found = {"iterations": f.model[-1].n_iter_.tolist(), "columns after one-hot": f.model[-1].coef_.shape[1]}

        # Are the probabilities of <30 about right?
        bins = np.array_split(np.argsort(early), 10)
        found["<30 by tenth: mean predicted"] = [early[b].mean() for b in bins]
        found["<30 by tenth: observed share"] = [(y[b] == "<30").mean() for b in bins]
        found["largest probability of <30"] = early.max()
        found["mean probabilities of real <30 patients"] = p[y == "<30"].mean(axis=0)

        # Same trained model, only another final choice: divide by the class shares.
        found["divided by class shares"] = short(y, p, np.array(CLASSES)[(p / shares).argmax(axis=1)])

        # Which pairs of classes are hard to tell apart?
        found["ROC-AUC by pair"] = {}
        for a, b in ((2, 0), (2, 1), (1, 0)):
            keep = np.isin(y, [CLASSES[a], CLASSES[b]])
            ratio = np.log(p[keep, a] + 1e-12) - np.log(p[keep, b] + 1e-12)
            found["ROC-AUC by pair"][f"{CLASSES[a]} against {CLASSES[b]}"] = roc_auc_score(y[keep] == CLASSES[a], ratio)

        # Overfitting, and would more patients help?
        found["training scores"] = short(f.y_train, probabilities(f.model, f.X_train))
        patients = patients_of(f.X_train)
        unique = np.random.default_rng(SEED).permutation(np.unique(patients))
        found["fewer patients"] = {}
        for share in (0.1, 0.3):
            keep = np.isin(patients, unique[:int(share * len(unique))])
            model = fit(f.X_train[keep], f.y_train[keep])
            found["fewer patients"][str(share)] = {
                "training": short(f.y_train[keep], probabilities(model, f.X_train[keep])),
                "validation": short(y, probabilities(model, f.X_valid))}

        # What the ranking rests on: train again without one group of columns.
        found["without a group"] = {}
        for name, columns in GROUPS.items():
            model = fit(f.X_train.drop(columns=columns), f.y_train)
            found["without a group"][name] = short(y, probabilities(model, f.X_valid.drop(columns=columns)))

        weights = f.model[-1].coef_
        classes = list(f.model.classes_)
        names = f.model[0].get_feature_names_out()
        for a, b in (("<30", "NO"), ("<30", ">30")):
            w = weights[classes.index(a)] - weights[classes.index(b)]
            order = np.argsort(w)
            found[f"strongest weights {a} minus {b}"] = {
                names[i]: w[i] for i in [*order[-8:][::-1], *order[:8]]}
        out.append(found)
    return {f"fold {f.number}": o for f, o in zip(folds, out)}
