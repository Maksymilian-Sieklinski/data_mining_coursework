"""Is the signal in a few columns? An L1 penalty removes columns, where the L2 penalty only shrinks them."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, in_order, inner_probabilities, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import new_classifier as l2_classifier

NAME = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l1_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: the urgency score differs from that of the L2 penalty by less than 0.005 on every fold, while under a third
of the one-hot columns keep a weight.
Why: tuning the L2 penalty raised the ROC-AUC of <30 from 0.669 to 0.677, so many rare categories only added noise. If the
signal is in few columns, removing the others does the same job as shrinking them, but no better.
Wrong if: the difference is 0.005 or more on any fold, or a third or more of the columns are kept. The reason is wrong if an
almost unpenalised model on only the kept columns (C = 1) ranks <30 no better than the first model did on all columns, or if an
equally large random set of columns does as well as the kept ones."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4
PENALTIES = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]    # widened: the first run chose its largest value, 0.3


def new_classifier():
    return LogisticRegression(C=0.01, l1_ratio=1.0, solver="saga", tol=1e-3, max_iter=2000, warm_start=True, random_state=SEED)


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


def predict(model, X):
    p = in_order(model["classifier"], model["columns"].transform(X))
    return choose(p, model["factors"]), p


def explain(folds):
    out, kept_names, random = {}, [], np.random.default_rng(SEED)
    for f in folds:
        m, p, y = f.model, f.class_scores, f.y_valid.to_numpy()
        found = {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(c): t for c, t in m["tried"].items()},
                 "iterations": m["classifier"].n_iter_.tolist(), "log loss": cross_entropy(y, p), "ROC-AUC by pair": pairs(y, p)}
        w, names = m["classifier"].coef_, m["columns"].get_feature_names_out()
        kept = np.flatnonzero((w != 0).any(axis=0))
        kept_names.append(set(names[kept]))
        found["columns"], found["columns kept"] = w.shape[1], len(kept)
        source = np.array([n.split("__", 1)[1] for n in names])
        for group in ("diag_1", "diag_2", "diag_3", "medical_specialty", "discharge_disposition_id", "admission_source_id", "payer_code"):
            of_group = np.char.startswith(source.astype(str), group + "_")
            found[f"kept of {group}"] = [int((w[:, of_group] != 0).any(axis=0).sum()), int(of_group.sum())]
        Z, V = m["columns"].transform(f.X_train), m["columns"].transform(f.X_valid)

        def refit(chosen, C):
            q = in_order(l2_classifier().set_params(C=C).fit(Z[:, chosen], f.y_train), V[:, chosen])
            return {**brief(y, choose(q, m["factors"])), "ROC-AUC <30": roc_auc_score(y == "<30", q[:, 2]), "log loss": cross_entropy(y, q)}
        found["kept columns, L2 with C=1"] = refit(kept, 1.0)
        found["kept columns, L2 with C=0.03"] = refit(kept, 0.03)
        found["all columns, L2 with C=1"] = refit(np.arange(w.shape[1]), 1.0)
        found["equally many random columns, L2 with C=0.03"] = refit(random.choice(w.shape[1], len(kept), replace=False), 0.03)
        # A weight counts by how much it varies between patients, so a column that is almost always 1 is not called strong.
        mean, square = np.asarray(Z.mean(axis=0)).ravel(), np.asarray(Z.power(2).mean(axis=0)).ravel()
        strength = np.abs(w * np.sqrt(np.maximum(square - mean ** 2, 0)))
        order = np.argsort(-strength.max(axis=0))
        found["few strongest columns, L2 with C=0.03"] = {str(k): refit(order[:k], 0.03) for k in (5, 10, 20, 40, 80)}
        # How much is lost when the penalty is strong enough to remove most columns?
        found["stronger L1 penalties"] = {}
        for C in (0.01, 0.03, 0.1):
            sparse = new_classifier().set_params(C=C).fit(Z, f.y_train)
            s = in_order(sparse, V)
            found["stronger L1 penalties"][str(C)] = {
                "columns kept": int((sparse.coef_ != 0).any(axis=0).sum()), **brief(y, choose(s, m["tried"][C]["factors"])),
                "ROC-AUC <30": roc_auc_score(y == "<30", s[:, 2]), "log loss": cross_entropy(y, s)}
        found["strongest 20 columns"] = [str(names[i]) for i in order[:20]]
        q = in_order(m["classifier"], Z)
        found["training"] = {**brief(f.y_train, choose(q, m["factors"])), "ROC-AUC <30": roc_auc_score(f.y_train == "<30", q[:, 2])}
        out[f"fold {f.number}"] = found
    out[f"fold {folds[0].number}"]["columns kept in every fold"] = len(set.intersection(*kept_names))
    out[f"fold {folds[0].number}"]["columns kept in any fold"] = len(set.union(*kept_names))
    return out
