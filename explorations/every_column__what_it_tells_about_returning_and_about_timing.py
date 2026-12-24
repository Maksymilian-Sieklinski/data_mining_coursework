"""Which columns tell whether a patient returns, and which tell when?"""
import csv
import os
from pathlib import Path

import numpy as np

from common.folds import outer_folds

NAME = "every_column__what_it_tells_about_returning_and_about_timing"
QUESTION = """The probability of returning ranks <30 above >30 only slightly (pair ROC-AUC 0.53, against 0.62 for the three-class model), so
timing is a second question with its own signals. Which columns, taken alone, answer 'does the patient return?' and which 'if so,
within 30 days?', and what do the values that point to an early return have in common?"""
MEMORY_GB = 3


def meanings():
    """{column: {code: meaning}} from the mapping file, which holds three tables below each other."""
    out, column = {}, None
    with open(Path(os.environ["READMISSION_PROJECT"]) / "Dataset/IDS_mapping.csv") as file:
        for row in csv.reader(file):
            if row and row[0].endswith("_id"):
                column = out.setdefault(row[0], {})
            elif len(row) > 1 and row[0].strip() and column is not None:
                column[row[0].strip()] = row[1].strip()
    return out


def gain(groups, target, folds, rows):
    """Held-out log loss gained over the overall share, in thousandths, when each group predicts its own (smoothed) share."""
    total = []
    for train, held in folds:
        train, held = train[rows[train]], held[rows[held]]
        base = target[train].mean()
        n = np.bincount(groups[train], minlength=groups.max() + 1)
        hits = np.bincount(groups[train], weights=target[train], minlength=groups.max() + 1)
        p = ((hits + 20 * base) / (n + 20))[groups[held]]
        t = target[held]
        loss = lambda q: -np.where(t, np.log(q), np.log(1 - q)).mean()
        total.append(1000 * (loss(np.full(len(t), base)) - loss(p)))
    return {"average": float(np.mean(total)), "lowest fold": float(np.min(total))}


def explore(X, y):
    folds, target, names = outer_folds(X, y), y.to_numpy(), meanings()
    back, soon, everyone = target != "NO", target == "<30", np.ones(len(y), dtype=bool)
    out, columns = {"share returning": back.mean(), "share <30 among returning": soon[back].mean()}, {}
    values = {}
    for c in X:
        v = X[c]
        if v.dtype != object:
            limits = np.unique(np.quantile(v, np.linspace(0, 1, 21), method="lower"))
            v = np.minimum(np.searchsorted(limits, v), len(limits) - 1)
            v = np.array([f"up to {limits[k]:g}" for k in v])
        _, groups = np.unique(np.asarray(v, dtype=str), return_inverse=True)
        values[c] = np.asarray(v, dtype=str)
        columns[c] = {"returning": gain(groups, back, folds, everyone), "timing": gain(groups, soon, folds, back)}
    out["thousandths of log loss gained by each column alone"] = columns

    out["values with the most unusual timing"] = {}
    found = []
    for c, v in values.items():
        for value in np.unique(v[back]):
            rows = v == value
            n = (rows & back).sum()
            if n >= 100:
                share, overall = soon[rows & back].mean(), soon[back].mean()
                found.append((float((share - overall) / np.sqrt(overall * (1 - overall) / n)), c, value, int(n), float(share), float(back[rows].mean())))
    found.sort()
    for z, c, value, n, share, returning in found[::-1][:25] + found[:15]:
        label = f"{c} = {value} {names.get(c, {}).get(value, '')}".strip()
        out["values with the most unusual timing"][label] = {
            "returning rows": n, "share <30 among returning": share, "share returning": returning, "standard errors from average": z}
    out["discharge disposition, all codes with 100 rows"] = {
        f"{code} {names['discharge_disposition_id'].get(code, '')}": {
            "rows": int((values["discharge_disposition_id"] == code).sum()),
            "share returning": float(back[values["discharge_disposition_id"] == code].mean()),
            "share <30 among returning": float(soon[(values["discharge_disposition_id"] == code) & back].mean()) if back[values["discharge_disposition_id"] == code].any() else None}
        for code in np.unique(values["discharge_disposition_id"]) if (values["discharge_disposition_id"] == code).sum() >= 100}
    return out
