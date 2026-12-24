"""Predictions saved for every validation row. Load them with a script, never print them all."""
from pathlib import Path

import numpy as np
import pandas as pd

from common.data import CLASSES


def save(path, rows, fold, real, predicted, class_scores):
    code = {name: i for i, name in enumerate(CLASSES)}
    np.savez_compressed(
        path, row=np.asarray(rows, dtype=np.int32), fold=np.asarray(fold, dtype=np.int8),
        real=np.array([code[v] for v in real], dtype=np.int8),
        predicted=np.array([code[v] for v in predicted], dtype=np.int8),
        class_scores=np.empty((0, 3)) if class_scores is None else class_scores.astype(np.float32))


def load(name):
    """A table indexed by row number: fold, real, predicted, and one score column per class if
    available. In a script, list the experiment in COMPARE_TO or USES first."""
    with np.load(Path("results/predictions") / f"{name}.npz") as saved:
        names = np.array(CLASSES)
        table = pd.DataFrame({"fold": saved["fold"], "real": names[saved["real"]],
                              "predicted": names[saved["predicted"]]}, index=saved["row"])
        if len(saved["class_scores"]):
            for i, name_ in enumerate(CLASSES):
                table[f"score {name_}"] = saved["class_scores"][:, i]
    return table.sort_index()
