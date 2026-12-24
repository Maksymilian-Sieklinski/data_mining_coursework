"""Loads the training data. The test file is deliberately not supported."""
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

CLASSES = ["NO", ">30", "<30"]    # the order used for scores and confusion matrices everywhere
# Numbers in the file, but codes for categories, so they are kept as text.
CODES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


@lru_cache(maxsize=1)
def _table():
    project = Path(os.environ.get("READMISSION_PROJECT", Path(__file__).resolve().parent.parent))
    # keep_default_na=False keeps "None" (test not done) and "?" (missing) exactly as written.
    table = pd.read_csv(project / "Dataset/diabetic_data_training.csv", keep_default_na=False,
                        na_values=[], low_memory=False, dtype={c: str for c in CODES})
    if set(table["readmitted"]) != set(CLASSES):
        raise ValueError("unexpected classes in the training file")
    return table


def load_training():
    """Returns (X, y). X has no ID columns; its index is the row number in the file."""
    table = _table()
    return table.drop(columns=["encounter_id", "patient_nbr", "readmitted"]), table["readmitted"].copy()


def patients_of(X):
    """The patient of each row, found through the index. Only for keeping patients together."""
    return _table()["patient_nbr"].loc[X.index].to_numpy()
