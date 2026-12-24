"""Is what remains a lack of patients, or of information that a linear model can use?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import patients_of
from common.folds import SEED, inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns

NAME = "ranking_of_whether_and_when_patients_return__by_number_of_training_patients"
QUESTION = """After repairing the final class choice and the penalty, every variant of logistic regression stops near the same score. Would more
patients help a linear model, and does the answer differ between whether a patient returns and when? If training and validation
ROC-AUC have nearly met, more patients cannot help and only other information or a non-linear model can."""
MEMORY_GB = 4
SETTINGS = [0.001, 0.003, 0.01, 0.03, 0.1]
SHARES = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]


def ranked(classifier, Z, t):
    return roc_auc_score(t, classifier.decision_function(Z))


def loss(classifier, Z, t):
    p = classifier.predict_proba(Z)[:, 1]
    return -np.where(t, np.log(p + 1e-15), np.log(1 - p + 1e-15)).mean()


def explore(X, y):
    questions = {"does the patient return": (["NO", ">30", "<30"], [">30", "<30"]),
                 "if returning, within 30 days": ([">30", "<30"], ["<30"]), "<30 against NO": (["NO", "<30"], ["<30"])}
    out = {q: {str(s): {"rows": [], "chosen C": [], "training ROC-AUC": [], "validation ROC-AUC": []} for s in SHARES} for q in questions}
    for train, held in outer_folds(X, y):
        patients = patients_of(X.iloc[train])
        order = np.random.default_rng(SEED).permutation(np.unique(patients))
        for share in SHARES:
            some = train[np.isin(patients, order[:int(share * len(order))])]
            for question, (used, yes) in questions.items():
                rows, scored = some[y.iloc[some].isin(used)], held[y.iloc[held].isin(used)]
                A, t = X.iloc[rows], y.iloc[rows].isin(yes).to_numpy()
                losses = np.zeros(len(SETTINGS))
                for a, b in inner_splits(A, y.iloc[rows], 3):
                    columns = make_columns(A)
                    Z, H = columns.fit_transform(A.iloc[a]), columns.transform(A.iloc[b])
                    classifier = LogisticRegression(max_iter=3000, warm_start=True)
                    losses += [loss(classifier.set_params(C=C).fit(Z, t[a]), H, t[b]) for C in SETTINGS]
                C = SETTINGS[int(losses.argmin())]
                columns = make_columns(A)
                Z = columns.fit_transform(A)
                classifier = LogisticRegression(C=C, max_iter=3000).fit(Z, t)
                cell = out[question][str(share)]
                cell["rows"].append(len(rows))
                cell["chosen C"].append(C)
                cell["training ROC-AUC"].append(ranked(classifier, Z, t))
                cell["validation ROC-AUC"].append(ranked(classifier, columns.transform(X.iloc[scored]), y.iloc[scored].isin(yes).to_numpy()))
    for cells in out.values():
        for cell in cells.values():
            cell["average training"], cell["average validation"] = np.mean(cell["training ROC-AUC"]), np.mean(cell["validation ROC-AUC"])
    return out
