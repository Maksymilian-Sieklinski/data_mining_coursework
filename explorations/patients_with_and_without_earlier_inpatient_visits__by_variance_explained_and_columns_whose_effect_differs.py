"""How much do the columns say about <30 in each group, and do they say something different when there was no earlier inpatient visit?"""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import norm

from common.data import CLASSES
from common.folds import SEED
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products

NAME = "patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs"
QUESTION = """Is there less to know about <30 among patients without earlier inpatient visits than among the others, even with unlimited rows
(adjusted R squared inside each group, with shuffled classes as a check)? And how much could be gained by weights of their own: does R squared rise
when every column gets a second weight for this group, more than when the group is shuffled between patients? Which columns carry it?"""
MEMORY_GB = 9
SHUFFLES = 5


def adjusted(gram, right, total, n, use):
    """Adjusted R squared of the chosen columns, from the matrix of products of centred columns."""
    values, vectors = eigh(gram[np.ix_(use, use)])
    good = values > max(values[-1], 1.0) * 1e-6
    fit = ((vectors[:, good].T @ right[use]) ** 2 / values[good][:, None]).sum(axis=0) / total
    m = int(good.sum())
    return 1 - (1 - fit) * (n - 1) / (n - 1 - m), m


def parts_of(Z, T):
    Z, T = Z - Z.mean(axis=0, dtype=np.float64).astype(np.float32), T - T.mean(axis=0)
    return (Z.T @ Z).astype(float), (Z.T @ T.astype(np.float32)).astype(float), (T ** 2).sum(axis=0), len(Z)


def auc_from(r2, share):
    return float(norm.cdf(np.sqrt(max(r2, 0) / (1 - r2) / (share * (1 - share)) / 2)))


def explore(X, y):
    random, y = np.random.default_rng(SEED), y.to_numpy()
    none = (X["number_inpatient"] == 0).to_numpy()
    targets = {"<30 against all others": np.ones(len(y), bool), "<30 against >30": y != "NO", "<30 against NO": y != ">30"}
    columns = Products().fit(X)
    Z, n_main = columns.transform(X), columns.n_main
    names = [n.split("__", 1)[1] for n in columns.main.get_feature_names_out()]
    source = np.array([max((c for c in X if n == c or n.startswith(c + "_")), key=len) for n in names])
    blocks = sorted(set(source))
    out = {"columns": {"main": n_main, "with products": Z.shape[1]}}

    # 1. How much is there to know inside each group?
    inside = {}
    for t, use in targets.items():
        for g, rows in (("no earlier visit", use & none), ("some", use & ~none)):
            is_ = (y[rows] == "<30").astype(float)
            T = np.column_stack([is_, *(random.permutation(is_) for _ in range(20))])
            gram, right, total, n = parts_of(Z[rows], T)
            found = {"rows": n, "share <30": is_.mean()}
            for label, m in (("main columns", n_main), ("plus products", Z.shape[1])):
                r, free = adjusted(gram, right, total, n, np.arange(m))
                found[label] = {"adjusted R2": r[0], "belonging ROC-AUC": auc_from(r[0], is_.mean()), "free weights": free,
                                "shuffled classes: mean and spread": [r[1:].mean(), r[1:].std()]}
            # Each column alone, and what is lost without it.
            full = adjusted(gram, right, total, n, np.arange(n_main))[0][0]
            found["each column: alone, lost without it"] = {
                b: [adjusted(gram, right, total, n, np.flatnonzero(source == b))[0][0],
                    full - adjusted(gram, right, total, n, np.flatnonzero(source != b))[0][0]]
                for b in blocks if np.ptp(Z[rows][:, np.flatnonzero(source == b)], axis=0).max() > 0}
            inside[f"{t}, {g}"] = found
            del gram
    out["inside each group"] = inside

    # 2. A second weight for the group on every column: how much more is explained than by common weights and one constant for the group?
    M, differ = Z[:, :n_main], {}
    del Z
    for t, use in targets.items():
        is_ = (y[use] == "<30").astype(float)[:, None]
        rows, group = M[use], none[use]
        gains, per_column = [], {b: [] for b in blocks}
        for s in range(SHUFFLES + 1):
            g = group if s == 0 else random.permutation(group)
            # The group is centred so that the second weights are differences between the groups.
            both = np.hstack([rows, (group - group.mean())[:, None].astype(np.float32),
                              (g - g.mean())[:, None].astype(np.float32), rows * (g - g.mean())[:, None].astype(np.float32)])
            gram, right, total, n = parts_of(both, is_)
            base_columns = np.arange(n_main + 2)
            base = adjusted(gram, right, total, n, base_columns)[0][0]
            gains.append(adjusted(gram, right, total, n, np.arange(both.shape[1]))[0][0] - base)
            for b in blocks:
                extra = n_main + 2 + np.flatnonzero(source == b)
                per_column[b].append(adjusted(gram, right, total, n, np.r_[base_columns, extra])[0][0] - base)
            if s == 0:
                common = base
            del both, gram
        differ[t] = {"common weights": common, "gained by second weights": gains[0], "with shuffled groups": gains[1:],
                     "gained by second weights of one column: real, mean shuffled, spread shuffled": {
                         b: [v[0], float(np.mean(v[1:])), float(np.std(v[1:]))] for b, v in per_column.items()}}
    out["weights that differ between the groups"] = differ
    return out
