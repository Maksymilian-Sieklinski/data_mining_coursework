"""The scores defined in CLAUDE.md."""
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from common.data import CLASSES


def _divide(a, b):
    return float(a / b) if b else 0.0


def confusion(real, predicted):
    """Rows: what it really is. Columns: predicted as. Both in the order of CLASSES."""
    return confusion_matrix(real, predicted, labels=CLASSES)


def all_scores(real, predicted, class_scores=None):
    """Returns {score name: number}. ROC-AUC is None if it cannot be calculated."""
    real, predicted = np.asarray(real), np.asarray(predicted)
    counts = confusion(real, predicted)
    result = {}
    for i, name in enumerate(CLASSES):
        hits = counts[i, i]
        missed = counts[i].sum() - hits
        false_alarms = counts[:, i].sum() - hits
        result[f"precision {name}"] = _divide(hits, hits + false_alarms)
        result[f"recall {name}"] = _divide(hits, hits + missed)
        result[f"F1 {name}"] = _divide(2 * hits, 2 * hits + missed + false_alarms)
        result[f"F2 {name}"] = _divide(5 * hits, 5 * hits + 4 * missed + false_alarms)
        is_class = real == name
        usable = class_scores is not None and is_class.any() and not is_class.all()
        result[f"ROC-AUC {name}"] = (
            float(roc_auc_score(is_class, np.asarray(class_scores)[:, i])) if usable else None)
    result["macro-F1"] = float(np.mean([result[f"F1 {name}"] for name in CLASSES]))
    result["accuracy"] = _divide(np.trace(counts), counts.sum())
    result["urgency"] = (result["F2 <30"] + result["F1 >30"] + result["F1 NO"]) / 3
    return result


def urgency_score(real, predicted):
    """The main score alone, for model selection on inner splits."""
    return all_scores(real, predicted)["urgency"]
