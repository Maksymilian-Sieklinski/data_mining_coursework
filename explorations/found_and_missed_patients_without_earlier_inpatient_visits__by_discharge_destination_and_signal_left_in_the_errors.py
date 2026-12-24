"""Who are the <30 patients without earlier inpatient visits that models find, and do the columns still say anything about those they miss?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products
from explorations.patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs import adjusted, parts_of

NAME = "found_and_missed_patients_without_earlier_inpatient_visits__by_discharge_destination_and_signal_left_in_the_errors"
QUESTION = """Among patients without an earlier inpatient visit, is the ranking of <30 one general ability, or does it come from a few discharge
destinations while patients sent home stay unranked? What do found and missed <30 patients look like? And is anything left: do the columns, or their
products, still explain the errors (real <30 minus predicted probability on unseen patients) of the models inside this group?"""
USES = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 9


def explore(X, y):
    random, real = np.random.default_rng(SEED), y.to_numpy()
    tables = {"logistic regression": load(USES[0]).loc[X.index], "naive Bayes with pairs": load(USES[1]).loc[X.index]}
    fold, early = tables["logistic regression"]["fold"].to_numpy(), real == "<30"
    none, kinds = (X["number_inpatient"] == 0).to_numpy(), kind_of(X)
    first = none & (X["number_emergency"] == 0).to_numpy() & (X["number_outpatient"] == 0).to_numpy()
    out = {}
    for name, t in tables.items():
        s, called = t["score <30"].to_numpy(float), (t["predicted"] == "<30").to_numpy()

        def about(rows):
            auc = [roc_auc_score(early[r], s[r]) for r in (rows & (fold == f) for f in np.unique(fold)) if 5 <= early[r].sum() < r.sum()]
            back = rows & (real != "NO")
            return {"rows": int(rows.sum()), "real <30": int(early[rows].sum()), "share <30": early[rows].mean(), "share >30": (real[rows] == ">30").mean(),
                    "called <30": called[rows].mean(), "recall <30": called[rows & early].mean() if early[rows].any() else None,
                    "precision <30": early[rows & called].mean() if called[rows].any() else None,
                    "ROC-AUC <30 inside": float(np.mean(auc)) if auc else None, "folds": auc,
                    "ROC-AUC <30 against >30 inside": roc_auc_score(early[back], s[back]) if early[back].any() and not early[back].all() else None}
        found = {}
        for g, rows in (("no earlier inpatient visit", none), ("some", ~none)):
            found[g] = {"all": about(rows), **{k: about(rows & (kinds == k)) for k in KINDS}}
        found["no earlier visit of any kind"] = about(first)
        found["no earlier inpatient visit, but emergency or outpatient"] = about(none & ~first)
        # How much of the ranking is the destination itself? Every patient gets the mean score of the destination in the fold.
        flat = np.zeros(len(s))
        for f in np.unique(fold):
            for k in KINDS:
                r = none & (fold == f) & (kinds == k)
                flat[r] = s[r].mean() if r.any() else 0
        found["ROC-AUC <30 without earlier visits: score, mean score of the destination only"] = [
            float(np.mean([roc_auc_score(early[r], v[r]) for r in (none & (fold == f) for f in np.unique(fold))])) for v in (s, flat)]
        # Found, missed, and patients called something else who are really not <30.
        numbers = ["age", "time_in_hospital", "num_medications", "num_lab_procedures", "number_diagnoses", "num_procedures"]
        age = X["age"].str.extract(r"(\d+)")[0].astype(float) + 5
        N = X.assign(age=age)[numbers].astype(float)
        found["means: found <30, missed <30, not called and not <30, false alarms"] = {
            c: [float(N.loc[r, c].mean()) for r in (none & early & called, none & early & ~called, none & ~early & ~called, none & ~early & called)] for c in numbers}
        out[name] = found

    # Is anything left in the errors? Adjusted R squared of the errors inside the group; shuffled errors show the noise.
    columns = Products().fit(X[none])
    Z, m = columns.transform(X[none]), columns.n_main
    errors = [early[none] - t["score <30"].to_numpy(float)[none] for t in tables.values()]
    T = np.column_stack([early[none].astype(float), *errors, *(random.permutation(e) for e in errors for _ in range(10))])
    gram, right, total, n = parts_of(Z, T)
    left = {}
    for label, use in (("main columns", np.arange(m)), ("main columns and products", np.arange(Z.shape[1]))):
        r, _ = adjusted(gram, right, total, n, use)
        left[label] = {"class itself": r[0], "errors of logistic regression": r[1], "errors of naive Bayes with pairs": r[2],
                       "shuffled errors: mean and spread": [r[3:].mean(), r[3:].std()]}
    is_ = early[none].astype(float)
    left["squared error removed by the predictions, as a share of the variance"] = {
        k: float(1 - (e ** 2).mean() / is_.var()) for k, e in zip(tables, errors)}
    out["left in the errors without earlier visits"] = left
    return out
