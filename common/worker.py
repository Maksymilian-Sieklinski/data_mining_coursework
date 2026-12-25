"""Runs one script inside its frozen copy. Started by common.supervise, never by hand."""
import importlib.util
import json
import random
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from common import predictions
from common.data import CLASSES, load_training, patients_of
from common.folds import SEED, outer_folds
from common.models import Store
from common.scores import all_scores, confusion

QUICK_PATIENTS = 3000
QUICK_FOLDS = 2


@dataclass
class Fold:
    """What `explain` receives for each fold."""
    number: int
    model: object
    X_train: pd.DataFrame
    y_train: pd.Series
    X_valid: pd.DataFrame
    y_valid: pd.Series
    predicted: np.ndarray
    class_scores: np.ndarray | None    # columns in the order of CLASSES
    scores: dict


def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(SEED)


def load_script(path):
    spec = importlib.util.spec_from_file_location("script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["script"] = module
    spec.loader.exec_module(module)
    return module


def predict(script, model, X):
    """Calls the script's `predict` and checks what it returns."""
    answer = script.predict(model, X.copy())
    predicted, class_scores = answer if isinstance(answer, tuple) else (answer, None)
    predicted = np.asarray(predicted)
    if predicted.shape != (len(X),) or not set(np.unique(predicted)) <= set(CLASSES):
        raise ValueError(f"predict must return one of {CLASSES} for each of the {len(X)} rows")
    if class_scores is not None:
        class_scores = np.asarray(class_scores, dtype=float)
        if class_scores.shape != (len(X), 3) or not np.isfinite(class_scores).all():
            raise ValueError(f"class scores must be finite, with 3 columns in the order {CLASSES}")
    return predicted, class_scores


def run_experiment(script, X, y, splits, save, store=None):
    folds, training, seconds = [], [], []
    for number, (train, valid) in enumerate(splits, start=1):
        set_seeds()
        start = time.monotonic()
        X_train, y_train, X_valid, y_valid = X.iloc[train], y.iloc[train], X.iloc[valid], y.iloc[valid]
        model = store.get(number) if store else None
        if model is None:
            model = script.fit(X_train.copy(), y_train.copy())
            if store:
                store.put(number, model)
        predicted, class_scores = predict(script, model, X_valid)
        scores = all_scores(y_valid, predicted, class_scores)
        # The training score must only use rows the model was really trained on.
        used = X_train
        if hasattr(script, "rows_used"):
            used = X_train.loc[pd.Index(script.rows_used(model)).unique()]
        training.append(all_scores(y_train.loc[used.index], *predict(script, model, used)))
        folds.append(Fold(number, model, X_train, y_train, X_valid, y_valid, predicted, class_scores, scores))
        seconds.append(round(time.monotonic() - start, 1))
        print(f"fold {number} finished after {seconds[-1]} s", flush=True)

    have_scores = all(f.class_scores is not None for f in folds)
    predictions.save(
        "output/predictions.npz",
        np.concatenate([f.X_valid.index for f in folds]),
        np.concatenate([np.full(len(f.X_valid), f.number) for f in folds]),
        np.concatenate([f.y_valid for f in folds]), np.concatenate([f.predicted for f in folds]),
        np.concatenate([f.class_scores for f in folds]) if have_scores else None)
    result = {
        "scores": [f.scores for f in folds],
        "training_scores": training,
        "confusion": sum(confusion(f.y_valid, f.predicted) for f in folds),
        "validation_rows": [len(f.y_valid) for f in folds],
        "seconds_per_fold": seconds,
        "explanation_missing": True,
    }
    if store:
        result["kept_models"] = store.notes    # if loaded, the times above are not training times
    save(result)    # so that a crash in `explain` does not lose the training
    set_seeds()
    del result["explanation_missing"]
    result["explain"] = plain(script.explain(folds))
    return result


def plain(value):
    """Turns numpy and pandas values into something JSON can store."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return plain(value.to_dict())
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"cannot save a {type(value).__name__}; return numbers, text, lists or dicts")


def main():
    job = json.loads(Path("job.json").read_text())
    seen = Counter()

    def remember(message, category, *_, **__):
        seen[f"{category.__name__}: {str(message).strip().splitlines()[0][:200]}"] += 1

    warnings.showwarning = remember
    warnings.simplefilter("always")
    for ignored in (DeprecationWarning, PendingDeprecationWarning, FutureWarning):
        warnings.simplefilter("ignore", ignored)

    def save(result):
        result = {**result, "warnings": dict(seen.most_common(20)),
                  "versions": {m.__name__: m.__version__ for m in (np, pd, sklearn)}}
        Path("output/result.json").write_text(json.dumps(plain(result), indent=1))

    X, y = load_training()
    splits = outer_folds(X, y)
    if job["quick"]:
        patients = patients_of(X)
        chosen = np.random.default_rng(SEED).choice(np.unique(patients), QUICK_PATIENTS, replace=False)
        keep = np.isin(patients, chosen)
        splits = [(train[keep[train]], valid[keep[valid]]) for train, valid in splits[:QUICK_FOLDS]]

    set_seeds()
    script = load_script(job["script"])
    set_seeds()
    if job["kind"] == "experiment":
        keep_models = getattr(script, "KEEP_MODELS", False) and not job["quick"]
        store = Store(script.NAME, job["script"], job["environment"]) if keep_models else None
        result = run_experiment(script, X, y, splits, save, store)
    else:
        if job["quick"]:
            X, y = X[keep], y[keep]
        function = script.explore if job["kind"] == "exploration" else script.verify
        result = {"findings": function(X, y)}

    save(result)


if __name__ == "__main__":
    main()
