"""Can <30 be told from >30 at all among patients sent home without an earlier inpatient visit? Unlimited-rows estimate and real models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import patients_of
from common.folds import SEED, inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products
from explorations.patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs import adjusted, auc_from, parts_of

NAME = "patients_sent_home_without_earlier_inpatient_visits__by_variance_explained_and_models_trained_on_them_alone"
QUESTION = """Models rank <30 against >30 almost by chance (ROC-AUC 0.52) among patients sent home without an earlier inpatient visit. Do the columns lack
the information there, or do models trained on everybody miss it? Two answers that could disagree: adjusted R squared inside the group (what the
columns could explain with unlimited rows; a planted 1% must be found again, shuffled classes must give 0), and logistic regressions trained on
this group alone, scored on unseen patients. The same for patients sent home with earlier visits, and for those sent elsewhere."""
MEMORY_GB = 8
PENALTIES = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
PAIRS = [("<30", ">30"), ("<30", "NO"), (">30", "NO")]


def tuned(X, t, rows, held):
    """Binary logistic regression with its penalty chosen on inner splits of the given rows; probabilities for the held rows."""
    A, a = X.iloc[rows], t.iloc[rows]
    loss = dict.fromkeys(PENALTIES, 0.0)
    for i, j in inner_splits(A, a.map({True: "<30", False: "NO"}), 3):
        columns = make_columns(A)
        Z, H = columns.fit_transform(A.iloc[i]), columns.transform(A.iloc[j])
        model, b = LogisticRegression(max_iter=3000, warm_start=True), a.iloc[j].to_numpy()
        for C in PENALTIES:
            p = model.set_params(C=C).fit(Z, a.iloc[i]).predict_proba(H)[:, 1]
            loss[C] -= np.log(np.where(b, p, 1 - p)).sum()
    C, columns = min(loss, key=loss.get), make_columns(A)
    model = LogisticRegression(C=C, max_iter=3000).fit(columns.fit_transform(A), a)
    return model.predict_proba(columns.transform(X.iloc[held]))[:, 1], C


def explore(X, y):
    random, real = np.random.default_rng(SEED), y.to_numpy()
    none, home = (X["number_inpatient"] == 0).to_numpy(), (X["discharge_disposition_id"] == "1").to_numpy()
    groups = {"home, no earlier visit": home & none, "home, some": home & ~none, "elsewhere, no earlier visit": ~home & none, "elsewhere, some": ~home & ~none}
    order = random.permutation(len(X))
    one = np.zeros(len(X), bool)
    folds, out = outer_folds(X, y), {}
    for a, b in PAIRS:
        # The model trained on everybody is the same for all groups.
        t, common = pd.Series(real == a, index=X.index), []
        for train, held in folds:
            p, C = np.full(len(X), np.nan), None
            H = held[np.isin(real[held], [a, b])]
            p[H], C = tuned(X, t, train[np.isin(real[train], [a, b])], H)
            common.append((p, C))
        for g, inside in groups.items():
            keep = inside & np.isin(real, [a, b])
            found = {"rows": int(keep.sum()), "share of the first class": float((real[keep] == a).mean())}
            # One random visit per patient, chosen inside the group and pair, because the formula needs independent rows.
            mine = order[keep[order]]
            one[:] = False
            one[mine[pd.Series(patients_of(X.iloc[mine])).drop_duplicates().index.to_numpy()]] = True
            for label, rows in (("all visits", np.flatnonzero(keep)), ("one visit per patient", np.flatnonzero(one))):
                is_ = (real[rows] == a).astype(float)
                columns = Products().fit(X.iloc[rows])
                Z, m = columns.transform(X.iloc[rows]), columns.n_main
                # A made-up result that the columns explain for exactly 1%: a random mixture of the main columns, plus noise.
                planted = []
                for _ in range(10):
                    line = Z[:, :m] @ random.standard_normal(m).astype(np.float32)
                    planted.append(0.1 * (line - line.mean()) / line.std() + np.sqrt(0.99) * random.standard_normal(len(is_)))
                T = np.column_stack([is_, *(random.permutation(is_) for _ in range(20)), *planted])
                gram, right, total, n = parts_of(Z, T)
                found[label] = {"rows": len(rows)}
                for name, size in (("main columns", m), ("plus products", Z.shape[1])):
                    r, free = adjusted(gram, right, total, n, np.arange(size))
                    found[label][name] = {"adjusted R2": r[0], "belonging ROC-AUC": auc_from(r[0], is_.mean()), "free weights": free,
                                          "shuffled: mean, spread": [r[1:21].mean(), r[1:21].std()], "planted 0.01 found: mean, spread": [r[21:].mean(), r[21:].std()]}
                del Z, gram
            # Real models: trained on this group alone, or on everybody.
            own, everybody, chosen = [], [], []
            for (train, held), (q, D) in zip(folds, common):
                H = held[keep[held]]
                p, C = tuned(X, t, train[keep[train]], H)
                own.append(roc_auc_score(t.iloc[H], p)), everybody.append(roc_auc_score(t.iloc[H], q[H])), chosen.append([C, D])
            found["ROC-AUC on unseen patients, trained on this group alone"] = [float(np.mean(own)), own]
            found["ROC-AUC on unseen patients, trained on everybody"] = [float(np.mean(everybody)), everybody]
            found["chosen C: alone, everybody"] = chosen
            out[f"{a} against {b}: {g}"] = found
    return out
