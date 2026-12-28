"""The one use of the test file: trains the final model on the whole training file and scores it on the test file.

Rehearsal (never opens the test file):  python final/final_model_on_the_test_file.py --rehearsal
Real run, once:                         python final/final_model_on_the_test_file.py --use-the-test-file

The rehearsal trains on folds 2 to 5 and treats fold 1 as if it were the test file, read from its own csv with new row numbers.
It must give the saved scores of fold 1.

Everything below was written before the test file was opened.
FINAL MODEL: chosen on the training file only, verified, and not changed here.
EXPECTED: urgency near the cross-validated 0.489 (folds 0.481 to 0.501), so between 0.47 and 0.51, and ROC-AUC of <30 near 0.692, between 0.67 and 0.715.
It would be a surprise, and a sign that the choice was fitted to our folds, if urgency were below 0.47.
MAIN RESULT: urgency on all rows of the test file, with an interval from 2,000 random draws of whole patients.
SECOND RESULT: the same for patients who have no visit in the training file, because the rows were perhaps not split by patient. patient_nbr is used only
for this and for the draws, never by the model.
CHECKS OF WHAT WE LEARNED, fixed beforehand: (1) <30 patients without earlier inpatient visits who are sent home are almost never found, those with 4 or
more visits almost always; (2) ROC-AUC of <30 is higher below 50 years than from 70; (3) the average chance of each class is close to its share.
No other model is scored on the test file.

CORRECTED after the first run (28 December 2026): the kernel for when recognises training rows by their row number, to give them evidence counted without
themselves. The test file is numbered from 0 like the training file, so in the first run every test patient got the evidence of an unrelated training patient.
Now the scored rows get numbers that no training row has. The model, its settings and everything above are unchanged."""
import hashlib
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

from common.data import CLASSES, CODES, load_training, patients_of
from common.folds import SEED, outer_folds
from common.scores import all_scores, confusion
from common.worker import plain, predict, set_seeds

MODEL = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
IDS = ["encounter_id", "patient_nbr", "readmitted"]
DRAWS = 2000
FIRST_ROW = 1_000_000    # scored rows are numbered from here, so that none can be taken for a training row


def read(path):
    """The same way of reading as for the training file."""
    return pd.read_csv(path, keep_default_na=False, na_values=[], low_memory=False, dtype={c: str for c in CODES})


def interval(real, predicted, scores, patients):
    """95% interval from random draws of whole patients."""
    rng, (_, who) = np.random.default_rng(SEED), np.unique(patients, return_inverse=True)
    rows = np.split(np.argsort(who, kind="stable"), np.cumsum(np.bincount(who))[:-1])
    found = []
    for _ in range(DRAWS):
        r = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        s = all_scores(real[r], predicted[r], scores[r])
        found.append([s["urgency"], s["ROC-AUC <30"], s["recall <30"], s["precision <30"], s["macro-F1"], s["accuracy"]])
    low, high = np.percentile(found, [2.5, 97.5], axis=0)
    return {k: [a, b] for k, a, b in zip(("urgency", "ROC-AUC <30", "recall <30", "precision <30", "macro-F1", "accuracy"), low, high)}


def judged(real, predicted, scores, patients):
    return {"rows": len(real), "patients": len(np.unique(patients)), "scores": all_scores(real, predicted, scores), "confusion": confusion(real, predicted),
            "95% interval": interval(real, predicted, scores, patients), "class shares": {c: (real == c).mean() for c in CLASSES}, "average chance": dict(zip(CLASSES, scores.mean(0)))}


def main():
    real_run = sys.argv[1:] == ["--use-the-test-file"]
    if not real_run and sys.argv[1:] != ["--rehearsal"]:
        sys.exit(__doc__)
    out = ROOT / "final" / ("result_on_the_test_file.json" if real_run else "rehearsal_on_fold_1.json")
    if real_run and out.exists():
        sys.exit("The test file has already been used.")
    X, y = load_training()
    if real_run:
        path = ROOT / "Dataset/diabetic_data_test.csv"
        X_train, y_train = X, y
    else:
        train, held = outer_folds(X, y)[0]
        path = ROOT / "final/stand_in.csv"
        read(ROOT / "Dataset/diabetic_data_training.csv").iloc[held].to_csv(path, index=False)
        X_train, y_train = X.iloc[train], y.iloc[train]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if list(read(path).columns) != [c for c in read(ROOT / "Dataset/diabetic_data_training.csv").columns]:
        sys.exit("the columns differ from the training file")

    script = import_module("experiments." + MODEL)
    set_seeds()
    start = time.monotonic()
    model = script.fit(X_train.copy(), y_train.copy())
    print(f"trained on {len(X_train)} rows in {time.monotonic() - start:.0f} s", flush=True)

    table = read(path)
    table.index += FIRST_ROW
    if table.index.isin(X_train.index).any():
        sys.exit("a scored row has the number of a training row")
    V, real, patients = table.drop(columns=IDS), table["readmitted"].to_numpy(), table["patient_nbr"].to_numpy()
    if set(real) != set(CLASSES):
        sys.exit("unexpected classes")
    predicted, scores = predict(script, model, V)
    name = "test" if real_run else "rehearsal"
    pd.DataFrame({"row": V.index - FIRST_ROW, "real": real, "predicted": predicted, **{f"score {c}": scores[:, i] for i, c in enumerate(CLASSES)}}).to_csv(ROOT / f"final/predictions_{name}.csv", index=False)

    new = ~np.isin(patients, patients_of(X_train))
    result = {"model": MODEL, "scored file": path.name, "sha256": digest, "training rows": len(X_train), "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
              "chosen": {"C": model["top"]["C"], "factors": model["top"]["factors"]},
              "all rows": judged(real, predicted, scores, patients), "patients without a visit in the training rows": judged(real[new], predicted[new], scores[new], patients[new])}
    if (~new).any():
        old = ~new
        result["patients with a visit in the training rows"] = {"rows": old.sum(), "scores": all_scores(real[old], predicted[old], scores[old])}
    early, called = real == "<30", predicted == "<30"
    visits, home, age = V["number_inpatient"].astype(int).to_numpy(), (V["discharge_disposition_id"] == "1").to_numpy(), V["age"].str.extract(r"\[(\d+)-")[0].astype(int).to_numpy()
    groups = {"no earlier inpatient visit, sent home": (visits == 0) & home, "no earlier inpatient visit, elsewhere": (visits == 0) & ~home, "1 to 3 earlier inpatient visits": (visits > 0) & (visits < 4),
              "4 or more earlier inpatient visits": visits >= 4, "below 50 years": age < 50, "50 to 70 years": (age >= 50) & (age < 70), "from 70 years": age >= 70}
    result["groups"] = {g: {"rows": r.sum(), "real <30": (r & early).sum(), "found": (r & early & called).sum(), "false alarms": (r & ~early & called).sum(),
                            "ROC-AUC <30": all_scores(real[r], predicted[r], scores[r])["ROC-AUC <30"]} for g, r in groups.items()}
    result["always NO"] = {k: all_scores(real, np.full(len(real), "NO"))[k] for k in ("urgency", "macro-F1", "accuracy")}
    out.write_text(json.dumps(plain(result), indent=1))
    if not real_run:
        path.unlink()
    print(json.dumps(plain(result), indent=1))


if __name__ == "__main__":
    main()
