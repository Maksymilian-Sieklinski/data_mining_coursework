"""If answers of scored patients reach any step of B, B must predict classes that were drawn at random for each patient."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits, outer_folds
from common.scores import urgency_score
from experiments import naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as model_b
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing

NAME = "naive_bayes_joined_with_kernels_has_no_leak__by_random_classes_given_to_whole_patients"
CONCLUSION = """B has no leak. Written before running:
(1) RANDOM CLASSES. Every patient gets one random class (usual shares) for all visits, so nothing can be learned for new patients, but any answer or any visit of a scored patient that reaches training
helps a lot. B's own fit and predict run unchanged. The held-out inputs of the joining regression and the validation scores must then have ROC-AUC 0.5. Chance alone gives about +-0.02 here. A leak
is shown by ROC-AUC above 0.53 in any class, or by inner urgency more than 0.01 above validation urgency.
(2) POSITIVE CONTROL. The same parts, but trained on two thirds of the VISITS instead of patients, scored on the other visits of patients seen in training. ROC-AUC must be clearly above 0.53, otherwise (1)
cannot see leaks and proves nothing.
(3) VALIDATION ROWS TOGETHER. With real classes, 300 validation patients scored alone and in another order must get the same scores as inside the whole fold (difference below 0.001). A larger difference means
that something is learned from the validation rows. The saved run must be reproduced too.
(4) REAL CLASSES: inner urgency of the join against validation urgency; more than 0.005 higher means that the cut-offs saw their own answers."""
MEMORY_GB = 10
GPU = True
FOLDS = [0, 1]


def aucs(y, p):
    y = np.asarray(y)
    return {c: float(roc_auc_score(y == c, p[:, i])) for i, c in enumerate(CLASSES)}


def summary(m, X, y, train, valid):
    held = {k: aucs(y.iloc[train], v) for k, v in m["held out"].items()}
    c, p = model_b.predict(m, X.iloc[valid])
    return {"held-out inputs of the joining regression, ROC-AUC": held, "validation, ROC-AUC": aucs(y.iloc[valid], p), "inner urgency": m["top"]["inner urgency"],
            "validation urgency": urgency_score(y.iloc[valid], c), "C": m["top"]["C"], "factors": m["top"]["factors"]}, p


def verify(X, y):
    out, rng = {}, np.random.default_rng(SEED)
    who = np.unique(patients_of(X), return_inverse=True)[1]
    shares = np.array([(y == c).mean() for c in CLASSES])
    for f in FOLDS:
        found = {}
        drawn = y.copy()
        drawn[:] = np.array(CLASSES)[rng.choice(3, who.max() + 1, p=shares)][who]
        train, valid = outer_folds(X, y)[f]
        m = model_b.fit(X.iloc[train], drawn.iloc[train])
        found["random classes"], _ = summary(m, X, drawn, train, valid)
        del m
        torch.cuda.empty_cache()

        mixed = rng.permutation(train)
        a, b = mixed[:2 * len(mixed) // 3], mixed[2 * len(mixed) // 3:]
        b = b[np.isin(who[b], who[a])]
        with neutral_smoothing():
            found["control, visits of the same patients on both sides, ROC-AUC"] = {
                k: aucs(drawn.iloc[b], model_b.KINDS_OF_MODEL[k](X.iloc[a], drawn.iloc[a])(X.iloc[b])) for k in model_b.PARTS}

        m = model_b.fit(X.iloc[train], y.iloc[train])
        found["real classes"], p = summary(m, X, y, train, valid)
        some = rng.permutation(len(valid))[:300]
        found["largest difference of a score when 300 patients are scored alone"] = float(np.abs(model_b.predict(m, X.iloc[valid[some]])[1] - p[some]).max())
        found["inner splits share a patient"] = bool(any(np.isin(who[train][s], who[train][r]).any() for r, s in inner_splits(X.iloc[train], y.iloc[train], 3)))
        out[f"fold {f + 1}"] = found
        del m
        torch.cuda.empty_cache()
    return out
