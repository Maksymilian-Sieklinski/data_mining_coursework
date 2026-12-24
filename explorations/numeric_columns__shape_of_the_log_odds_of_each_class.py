"""Is the log-odds of each class a straight line in every numeric column, as logistic regression assumes?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import outer_folds

NAME = "numeric_columns__shape_of_the_log_odds_of_each_class"
QUESTION = """Logistic regression assumes that the log-odds are a straight line in every numeric column (L3 p32-33). For which
columns is this wrong, for which pair of classes, and does a logarithm or a split into ranges repair it?"""
MEMORY_GB = 3


def cross_entropy(y, p, classes):
    real = np.searchsorted(classes, y)
    return float(-np.log(p[np.arange(len(p)), real] + 1e-15).mean())


def edges(values):
    """Upper limits of at most 20 ranges of similar size; a common value gets its own range, also the smallest one."""
    limits = np.unique(np.quantile(values, np.linspace(0, 1, 21), method="lower"))
    return limits if (values == limits[0]).mean() >= 0.05 else limits[1:]


def explore(X, y):
    folds, target, out = outer_folds(X, y), y.to_numpy(), {}
    alone = np.zeros(len(CLASSES))
    for train, held in folds:
        shares = np.array([(target[train] == c).mean() for c in CLASSES])
        alone += [-(target[held] == c).mean() * np.log(s) / 5 for c, s in zip(CLASSES, shares)]
    out["log loss of the class shares alone"] = alone.sum()

    for column in [c for c in X if X[c].dtype != object]:
        v = X[column].to_numpy(dtype=float)
        limits = edges(v) if len(np.unique(v)) > 10 else np.unique(v)
        table, bins = {}, np.minimum(np.searchsorted(limits, v), len(limits) - 1)
        for b in range(len(limits)):
            n = np.array([((bins == b) & (target == c)).sum() for c in CLASSES]) + 0.5
            table[f"up to {limits[b]:g}"] = {
                "rows": int((bins == b).sum()), "share <30": n[2] / n.sum(), "share >30": n[1] / n.sum(),
                "log-odds <30 against NO": np.log(n[2] / n[0]), "log-odds <30 against >30": np.log(n[2] / n[1]),
                "log-odds >30 against NO": np.log(n[1] / n[0])}
        gain = {"straight line": [], "straight line in the logarithm": [], "ranges": []}
        for train, held in folds:
            own = edges(v[train]) if len(np.unique(v)) > 10 else np.unique(v[train])
            position = np.minimum(np.searchsorted(own, v), len(own) - 1)[:, None]
            forms = {"straight line": StandardScaler().fit(v[train, None]).transform(v[:, None]),
                     "straight line in the logarithm": StandardScaler().fit(np.log1p(v[train, None])).transform(np.log1p(v[:, None])),
                     "ranges": OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(position[train]).transform(position)}
            for form, Z in forms.items():
                model = LogisticRegression(C=1.0, max_iter=2000).fit(Z[train], target[train])
                gain[form].append(alone.sum() - cross_entropy(target[held], model.predict_proba(Z[held]), model.classes_))
        out[column] = {"held-out log loss gained over the class shares": {k: float(np.mean(g)) for k, g in gain.items()},
                       "by range": table}
    return out
