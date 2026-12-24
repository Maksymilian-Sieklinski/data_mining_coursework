"""Do the columns lack information about when a patient returns, or can a linear model not use it?"""
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Products

NAME = "pairs_of_classes__by_variance_explained_with_unlimited_rows"
QUESTION = """How much of the difference between two classes could each set of columns (as they are, any shape per column, products)
explain if there were unlimited rows? A set with m columns fits part of the noise in n rows. In linear regression the
size of this is known: about m/n of the unexplained variance. Removing it (adjusted R squared) estimates the best result of
the set itself, separate from the shortage of rows. If <30 against >30 stays low even with products, the columns lack information
of these kinds; if it rises a lot, a linear model cannot use what is there."""
MEMORY_GB = 10
PAIRS = [("<30", ">30"), ("<30", "NO"), (">30", "NO")]


def auc_from(r2, share):
    """ROC-AUC that belongs to a squared correlation, if scores are normal with equal spread in both classes."""
    if r2 <= 0:
        return 0.5
    return float(norm.cdf(np.sqrt(r2 / (1 - r2) / (share * (1 - share)) / 2)))


def rotation(Z):
    """Orthonormal directions spanned by the centred columns, as weights on the columns."""
    Z = Z - Z.mean(axis=0)
    values, vectors = eigh((Z.T @ Z).astype(np.float64))
    good = values > values[-1] * 1e-7
    return Z, (vectors[:, good] / np.sqrt(values[good])).astype(np.float32)


def explained(Z, R, T):
    """Adjusted R squared for every column of T, and the number of free weights."""
    T = (T - T.mean(axis=0)).astype(np.float32)
    raw = ((R.T @ (Z.T @ T)) ** 2).sum(axis=0) / (T ** 2).sum(axis=0)
    n, m = len(Z), R.shape[1]
    return raw, 1 - (1 - raw) * (n - 1) / (n - 1 - m), m


def explore(X, y):
    random = np.random.default_rng(SEED)
    # One random visit per patient, so that rows are independent. The formula needs that.
    order = random.permutation(len(X))
    first = pd.Series(patients_of(X.iloc[order])).drop_duplicates().index.to_numpy()
    out = {}
    for rows_name, rows in (("one random visit per patient", np.sort(order[first])), ("all visits", np.arange(len(X)))):
        out[rows_name] = {}
        for a, b in PAIRS:
            keep = rows[np.isin(y.iloc[rows], [a, b])]
            A, t = X.iloc[keep], (y.iloc[keep] == a).to_numpy(float)
            columns = Products().fit(A)
            Z = columns.transform(A)
            n_levels = len(columns.main.named_transformers_["onehotencoder-2"].get_feature_names_out())
            n_line = columns.n_main - n_levels
            found = {"rows": len(A), "share": t.mean()}
            half = random.permutation(len(A))
            for name, m in (("columns as they are", n_line), ("any shape per column", columns.n_main), ("plus products", Z.shape[1])):
                C, R = rotation(Z[:, :m])
                raw, adjusted, weights = explained(C, R, t[:, None])
                shuffled = np.column_stack([random.permutation(t) for _ in range(100)])
                null = explained(C, R, shuffled)[1]
                # Planted signal: the fitted values explain a known 3% of a new target. Is 0.03 found again?
                line = C @ (R @ (R.T @ (C.T @ (t - t.mean()).astype(np.float32))))
                line = line / line.std()
                planted = np.column_stack([np.sqrt(0.03) * line + np.sqrt(0.97) * random.standard_normal(len(t)) for _ in range(20)])
                back = explained(C, R, planted)[1]
                found[name] = {"free weights": weights, "raw R2": raw[0], "adjusted R2": adjusted[0],
                               "ROC-AUC that belongs to it": auc_from(adjusted[0], t.mean()),
                               "shuffled labels: mean and spread of adjusted R2": [null.mean(), null.std()],
                               "planted 0.03: mean and spread found": [back.mean(), back.std()]}
                # The correction for the number of rows is right if half of the rows give the same answer.
                parts = [explained(*rotation(Z[h, :m]), t[h][:, None]) for h in (half[:len(half) // 2], half[len(half) // 2:])]
                found[name]["raw and adjusted R2 on each half of the rows"] = [[p[0][0], p[1][0]] for p in parts]
                del C, R
            # Is the translation from R squared to ROC-AUC right? Real scores on unseen rows, ridge on one half.
            train, test = half[:len(half) // 2], half[len(half) // 2:]
            M = Z[:, :columns.n_main]
            mean = M[train].mean(axis=0)
            G = M[train] - mean
            w = np.linalg.solve((G.T @ G).astype(float) + 300 * np.eye(G.shape[1]), G.T @ (t[train] - t[train].mean()))
            s = (M[test] - mean) @ w
            r2 = np.corrcoef(s, t[test])[0, 1] ** 2
            found["check of the translation, ridge on unseen rows"] = {
                "R2": r2, "translated ROC-AUC": auc_from(r2, t.mean()), "real ROC-AUC": roc_auc_score(t[test], s)}
            out[rows_name][f"{a} against {b}"] = found
            del Z, M, G
    return out
