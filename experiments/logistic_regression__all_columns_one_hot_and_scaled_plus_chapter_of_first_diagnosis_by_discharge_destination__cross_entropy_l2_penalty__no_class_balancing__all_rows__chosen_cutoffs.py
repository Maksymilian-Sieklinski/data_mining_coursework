"""Every combination of the illness chapter of the first diagnosis and the discharge destination gets a weight of its own."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    WithExtra, fit_with, make_columns, predict, ranking, refit, selection)
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import CHAPTERS, group

NAME = "logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same logistic regression without the combinations on every fold.
Why: (1) what an illness says about an early return depends on where the patient goes. Combinations of the illness chapter with the
destination would explain 0.0059 more of the variation of <30 beyond separate codes, more than the 0.0031 that all codes add to the other
columns. (2) This happens where patients are handed over to other care: there the same illness may mean a planned next step, while
at home it means getting worse. So the gain should come from destinations other than home.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if combinations with destinations shuffled between patients gain
half as much or more, or if another column combined with the destination in the same way gains as much. Reason 2 is wrong if combinations
for destinations other than home (code 1) alone give less than 80% of the gain."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 4

PLACE = "discharge_disposition_id"
OTHERS = ["number_inpatient", "number_emergency", "age", "medical_specialty", "time_in_hospital", "number_diagnoses", "admission_type_id",
          "admission_source_id", "insulin", "payer_code", "num_medications"]


def chapter(X, column="diag_1"):
    return X[column].map({c: group(c, CHAPTERS) for c in X[column].unique()})


def by_destination(X, column="diag_1"):
    """One text per patient, for example '390 at 22': a circulation illness discharged to rehabilitation. One-hot encoding makes each
    combination with 50 or more training rows a column; all others share one."""
    return (chapter(X, column) + " at " + X[PLACE]).to_frame(f"{column} by destination")


def other_by_destination(X, column):
    v = X[column]
    if v.dtype != object:
        v = v.clip(upper=5) if column in ("number_inpatient", "number_emergency") else (v // 5 if column == "num_medications" else v)
    return (v.astype(str) + " at " + X[PLACE]).to_frame(f"{column} by destination")


def fit(X_train, y_train):
    return fit_with(X_train, y_train, lambda X: WithExtra(by_destination))


def explain(folds):
    saved, out, cells = load(COMPARE_TO[0]), {}, []
    for f in folds:
        y, C, X = f.y_valid.to_numpy(), f.model["C"], f.X_train
        found = {**selection(f), "ranking of the compared model": ranking(y, saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy())}
        run = lambda extra: refit(X, f.y_train, f.X_valid, WithExtra(extra), C)
        plain = refit(X, f.y_train, f.X_valid, make_columns(X), C)
        found["same C: without combinations"] = ranking(y, plain)
        found["same C: chapter alone instead of combinations"] = ranking(y, run(lambda X: chapter(X).to_frame()))

        # Reason 1: destinations shuffled between patients, in the combinations only.
        def shuffled(X):
            mixed = X[PLACE].to_numpy()[np.random.default_rng(SEED).permutation(len(X))]
            return by_destination(X.assign(**{PLACE: mixed}))
        found["same C: destinations shuffled in the combinations"] = ranking(y, run(shuffled))
        found["same C: combined with the destination instead"] = {c: ranking(y, run(lambda X, c=c: other_by_destination(X, c))) for c in OTHERS}
        found["same C: combined with the destination instead"].update(
            {c: ranking(y, run(lambda X, c=c: by_destination(X, c))) for c in ("diag_2", "diag_3")})
        # Is it still new when all other columns are combined with the destination too?
        all_others = lambda X: pd.concat([other_by_destination(X, c) for c in OTHERS], axis=1)
        found["same C: all other columns combined with the destination"] = ranking(y, run(all_others))
        both = run(lambda X: pd.concat([all_others(X), by_destination(X)], axis=1))
        found["same C: all other columns and the chapter combined with the destination"] = ranking(y, both)

        # Reason 2: which destinations need their own weights?
        def only(codes, inside):
            return lambda X: by_destination(X).where(X[PLACE].isin(codes) == inside, "none")
        for name, codes, inside in (("all but home (1)", ["1"], False), ("home (1)", ["1"], True), ("rehabilitation (22)", ["22"], True),
                                    ("home with care (6)", ["6"], True), ("nursing facility (3)", ["3"], True), ("all but 1, 3, 6 and 22", ["1", "3", "6", "22"], False)):
            found[f"same C: combinations only for {name}"] = ranking(y, run(only(codes, inside)))
        place = f.X_valid[PLACE].to_numpy()
        found["within each destination: rows, ROC-AUC <30 without and with combinations"] = {
            d: [int((place == d).sum()), *[roc_auc_score(y[place == d] == "<30", q[place == d, 2]) for q in (plain, f.class_scores)]]
            for d in ("1", "6", "3", "22", "2", "5") if len(np.unique(y[place == d])) == 3}
        cells.append(pd.DataFrame({"cell": by_destination(f.X_valid).iloc[:, 0].to_numpy(), "early": y == "<30", "back": y != "NO",
                                   "plain": plain[:, 2], "with": f.class_scores[:, 2]}))
        out[f"fold {f.number}"] = found
    # Where is the model without combinations most wrong? Validation patients of all folds.
    table = pd.concat(cells).groupby("cell").agg(rows=("early", "size"), observed=("early", "mean"), returning=("back", "mean"),
                                                without=("plain", "mean"), combined=("with", "mean"))
    table = table[table["rows"] >= min(100, len(cells[0]) // 50)]
    table["errors away"] = (table["observed"] - table["without"]) / np.sqrt(table["without"] * (1 - table["without"]) / table["rows"])
    table = table.reindex(table["errors away"].abs().sort_values(ascending=False).index)
    out["cells tested"] = len(table)
    out["cells where the model without combinations is most wrong about <30"] = table.head(25).to_dict("index")
    return out
