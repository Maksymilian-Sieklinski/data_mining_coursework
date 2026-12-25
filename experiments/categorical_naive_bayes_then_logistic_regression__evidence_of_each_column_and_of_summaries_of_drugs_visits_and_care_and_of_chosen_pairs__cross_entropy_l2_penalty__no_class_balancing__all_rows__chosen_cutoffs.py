"""Summaries a doctor might form (drugs, earlier visits, care per day, tests with treatment) given to a model that looks for pairs."""
import numpy as np
from sklearn.metrics import roc_auc_score

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as before
from common.scores import all_scores

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_summaries_of_drugs_visits_and_care_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models: summaries of drugs, earlier visits and care add nothing to the finished best model. But they
were added on top of it, one weight each, so what a summary says together with another column could not show. Combinations are where most gains of this project came from. A model that searches pairs is
the direct test. Networks with these columns were the alternative, but there one cannot see which combination uses a summary."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than without the summaries, by 0.0005 to 0.003.
Why: this model counts pairs. A pair of a summary and another column, such as all earlier visits with the discharge destination, stands for a combination of three or more original columns, which the
model cannot count otherwise.
Wrong if: ROC-AUC of <30 is equal or lower on some fold. The reason is wrong if the model keeps half or more of the gain when pairs of a summary with a column it was not made from are removed."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 8
KEEP_MODELS = True

VISITS = ["number_outpatient", "number_emergency", "number_inpatient"]
TESTS = ["A1Cresult", "max_glu_serum"]


def drug_columns(X):
    """All medicine columns, by position, so that the same ones are used in every fold."""
    return list(X.columns[list(X.columns).index("metformin"):list(X.columns).index("change")])


def parts_of(X):
    """Which original columns each summary is made from."""
    drugs = drug_columns(X)
    return {"summary: number of diabetes drugs": drugs, "summary: insulin with other drugs": drugs, "summary: direction of doses": drugs,
            "summary: all earlier visits": VISITS, "summary: kinds of earlier visits": VISITS,
            "summary: medicines per day": ["num_medications", "time_in_hospital"], "summary: tests per day": ["num_lab_procedures", "time_in_hospital"],
            "summary: medicines per diagnosis": ["num_medications", "number_diagnoses"], "summary: blood sugar with treatment": [*TESTS, "change"]}


def with_summaries(X):
    """Every summary uses only the row itself, so nothing is learned here."""
    drugs = X[drug_columns(X)]
    insulin, other = X["insulin"] != "No", (drugs.drop(columns="insulin") != "No").any(axis=1)
    up, down = (drugs == "Up").any(axis=1), (drugs == "Down").any(axis=1)
    say = lambda flag, word: np.where(flag, word, "")
    return X.assign(**{
        "summary: number of diabetes drugs": (drugs != "No").sum(axis=1).astype(str),
        "summary: insulin with other drugs": np.char.add(say(insulin, "insulin "), say(other, "other")).astype(object),
        "summary: direction of doses": np.char.add(say(up, "up "), say(down, "down")).astype(object),
        "summary: all earlier visits": X[VISITS].sum(axis=1),
        "summary: kinds of earlier visits": np.char.add(np.char.add(say(X[VISITS[0]] > 0, "out "), say(X[VISITS[1]] > 0, "emergency ")), say(X[VISITS[2]] > 0, "in")).astype(object),
        "summary: medicines per day": X["num_medications"] / X["time_in_hospital"],
        "summary: tests per day": X["num_lab_procedures"] / X["time_in_hospital"],
        "summary: medicines per diagnosis": X["num_medications"] / X["number_diagnoses"],
        "summary: blood sugar with treatment": X["A1Cresult"] + " " + X["max_glu_serum"] + " " + X["change"]})


def fit(X_train, y_train):
    return before.fit(with_summaries(X_train), y_train)


def predict(model, X):
    return before.predict(model, with_summaries(X))


def explain(folds):
    from common.predictions import load
    bayes, saved, out = before.bayes, load(COMPARE_TO[0]), {}
    for f in folds:
        m, y = f.model, f.y_valid.to_numpy()
        data, caution, n = m["data"], m["caution"], m["pairs"]
        names, made = data["encoder"].columns, parts_of(f.X_train)
        columns, order = len(names), data["screen"][caution][1][:n]
        z = data["screen"][caution][0]
        with before.neutral_smoothing():
            E = bayes.with_pairs(data, caution, pairs=n)
            V = bayes.with_pairs(data, caution, data["encoder"](with_summaries(f.X_valid)), n)
        summary = np.array([c in made for c in names])

        def kind(q):
            a, b = names[q[0]], names[q[1]]
            if a not in made and b not in made:
                return "two original columns"
            if a in made and b in made:
                return "two summaries"
            s, o = (a, b) if a in made else (b, a)
            return "summary with one of its own columns" if o in made[s] else "summary with another column"

        kinds = np.array([kind(q) for q in order])

        def look(keep):
            j = np.flatnonzero(keep)
            w, bias, _ = bayes.fit_weights(E[:, j], data["k"], int(keep[:columns].sum()), m["penalty"])
            p = bayes.scores_of(V[:, j], w, bias)
            s, back = all_scores(y, np.array(bayes.CLASSES)[(p * m["factors"]).argmax(1)], p), y != "NO"
            return {"urgency": s["urgency"], **{c: s[f"ROC-AUC {c}"] for c in bayes.CLASSES}, "<30 against >30": roc_auc_score(y[back] == "<30", np.log(p[back, 2] / p[back, 1])),
                    "columns and pairs": [int(keep[:columns].sum()), int(keep[columns:].sum())]}

        everything = np.ones(columns + len(order), bool)
        no_single = np.r_[~summary, np.ones(len(order), bool)]
        old = saved.loc[f.X_valid.index]
        p = old[[f"score {c}" for c in bayes.CLASSES]].to_numpy(float)
        found = {"chosen": {"caution": caution, "pairs": n, "penalty": m["penalty"], "factors": m["factors"], "converged": bool(m["converged"]),
                            "inner urgency [caution][pairs][penalty]": m["inner urgency [caution][pairs][penalty]"]},
                 "pairs of each kind": {k: int((kinds == k).sum()) for k in np.unique(kinds)}}
        found["compared model"] = {c: roc_auc_score(y == c, p[:, i]) for i, c in enumerate(bayes.CLASSES)}
        found["this model"] = look(everything)
        found["without the summaries as single columns"] = look(no_single)
        found["without pairs of a summary with another column"] = look(np.r_[np.ones(columns, bool), kinds != "summary with another column"])
        found["without any pair with a summary"] = look(np.r_[np.ones(columns, bool), kinds == "two original columns"])
        found["without anything with a summary"] = look(np.r_[~summary, kinds == "two original columns"])
        found["only pairs with a summary beside the original columns"] = look(np.r_[~summary, kinds != "two original columns"])
        found["without one summary"] = {s: look(np.r_[np.array(names) != s, [s not in (names[a], names[b]) for a, b in order]]) for s in made}
        found["strongest pairs with a summary"] = [[names[a], names[b], round(float(z[a, b]), 2), i + 1] for i, (a, b) in enumerate(order) if kinds[i] != "two original columns"][:15]
        # Added after the first run (surprise: the strongest pairs contain a summary, yet add nothing). Are they repeats? How strongly does each agree with the
        # errors of a model without pairs, and with the errors left by the original columns and their pairs? Then: how much of it can the original evidence rebuild?
        first = np.flatnonzero(kinds == "summary with another column")[:20]
        original = np.r_[~summary, kinds == "two original columns"]
        hot = np.eye(3)[data["k"]]
        agree = lambda e, r: float((e * r).sum() / np.sqrt(((e * r).sum(1) ** 2).sum()))
        errors = {"original columns only": hot - bayes.scores_of(E[:, :columns][:, ~summary], *bayes.fit_weights(E[:, :columns][:, ~summary], data["k"], int((~summary).sum()), 0)[:2])}
        w, bias, _ = bayes.fit_weights(E[:, original], data["k"], int((~summary).sum()), m["penalty"])
        errors["original columns and their pairs"] = hot - bayes.scores_of(E[:, original], w, bias)
        flat = lambda M: np.column_stack([M[:, :, 2] - M[:, :, 0], M[:, :, 1] - M[:, :, 0]]).astype(float)
        A, B = flat(E[:, original]), flat(V[:, original])
        centre = A.mean(0)
        gram = (A - centre).T @ (A - centre) + 1e-3 * len(A) * np.diag(A.var(0) + 1e-9)
        rows = []
        for i in first:
            e, v = [M[:, columns + i, 2] - M[:, columns + i, 0] for M in (E.astype(float), V.astype(float))]
            guess = e.mean() + (B - centre) @ np.linalg.solve(gram, (A - centre).T @ (e - e.mean()))
            rows.append([*[agree(E[:, columns + i], r) for r in errors.values()], 1 - ((v - guess) ** 2).mean() / v.var()])
        found["20 strongest pairs of a summary with another column: average z against errors of original columns only, of original columns and pairs, share rebuilt"] = np.mean(rows, axis=0).tolist()
        found["the same, strongest three"] = np.array(rows)[:3].tolist()
        out[f"fold {f.number}"] = found
    return out
