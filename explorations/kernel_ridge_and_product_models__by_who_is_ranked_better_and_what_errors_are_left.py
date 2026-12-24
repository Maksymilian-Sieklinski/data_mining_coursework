"""Compares saved out-of-fold scores: what does the kernel know that ridge does not, and products of two columns do not?"""
import numpy as np
import torch
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from common.scores import urgency_score

NAME = "kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left"
QUESTION = """(1) With pairs of classes ranked by the ratio of two scores instead of their difference, which pairs do the kernels separate better than
ridge? (2) For which patients: many or few earlier visits, which discharge destination? (3) Do the errors of the kernel still agree between
similar patients, as those of ridge do, or has it used up what similarity offers? (4) Does the kernel still add to the best model
with explicit products of two columns, or have both found the same thing?"""
USES = ["ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "kernel_ridge_regression_polynomial_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share",
        "ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 6
GPU = True

SHORT = ["ridge, 20,000 rows", "RBF, 20,000 rows", "polynomial, 20,000 rows", "RBF full weights, 20,000 rows",
         "RBF root weights, 20,000 rows", "ridge, all rows", "RBF root weights, all rows",
         "ridge with number levels, all rows", "products of two columns, all rows"]
RIDGE, KERNEL, LEVELS, PRODUCTS = SHORT[5:]
SMALLEST = 0.01    # scores are not probabilities and can be negative; a ratio needs positive numbers
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ORDER = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against NO", "<30 against >30", ">30 against NO"]


def rank(y, s):
    """The six ROC-AUC values of ORDER; pairs are ranked by the ratio of their two scores."""
    out = [roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)]
    z = np.log(np.clip(s, SMALLEST, None))
    for a, b in ((2, 0), (2, 1), (1, 0)):
        keep = np.isin(y, [CLASSES[a], CLASSES[b]])
        out.append(roc_auc_score(y[keep] == CLASSES[a], z[keep, a] - z[keep, b]))
    return np.array(out)


def per_fold(folds, y, s, use=None):
    use = np.ones(len(y), bool) if use is None else use
    return np.array([rank(y[v][use[v]], s[v][use[v]]) for _, v in folds])


def summary(values):
    return {n: [values[:, i].mean(), values[:, i].tolist()] for i, n in enumerate(ORDER)}


def explained(folds, label, f):
    return [1 - ((label[v] - f[v]) ** 2).mean() / label[v].var() for _, v in folds]


def explore(X, y):
    tables = {n: load(full).loc[X.index] for n, full in zip(SHORT, USES)}
    scores = {n: t[[f"score {c}" for c in CLASSES]].to_numpy(dtype=float) for n, t in tables.items()}
    fold = tables[RIDGE]["fold"].to_numpy()
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]
    y = y.to_numpy()
    returns, early = (y != "NO").astype(float), (y == "<30").astype(float)
    shares = [np.array([(y[t] == c).mean() for c in CLASSES]) for t, _ in folds]
    out = {}

    def everything(s):
        ratio = per_fold(folds, y, s)
        rule = [urgency_score(y[v], np.array(CLASSES)[(s[v] / q).argmax(axis=1)]) for (_, v), q in zip(folds, shares)]
        return {**summary(ratio), "urgency, largest score divided by class share": [np.mean(rule), rule],
                "variance explained: returning": np.mean(explained(folds, returns, 1 - s[:, 0])),
                "variance explained: <30": np.mean(explained(folds, early, s[:, 2]))}

    # (1) all models, with the same class choice and the ratio for pairs
    out["models"] = {n: {**everything(s), "share of scores below the smallest allowed": (s < SMALLEST).mean(axis=0)}
                     for n, s in scores.items()}
    ranks = {n: per_fold(folds, y, s) for n, s in scores.items()}
    out["differences"] = {f"{a} minus {b}": summary(ranks[a] - ranks[b]) for a, b in (
        ("RBF, 20,000 rows", "ridge, 20,000 rows"), ("RBF root weights, 20,000 rows", "RBF, 20,000 rows"),
        ("polynomial, 20,000 rows", "RBF, 20,000 rows"), (KERNEL, "RBF root weights, 20,000 rows"),
        (RIDGE, "ridge, 20,000 rows"), (KERNEL, RIDGE), (KERNEL, LEVELS), (KERNEL, PRODUCTS))}

    # (2) for whom
    visits, home = X["number_inpatient"].to_numpy(), X["discharge_disposition_id"].to_numpy()
    groups = {"no earlier inpatient visit": visits == 0, "1 to 3": (visits > 0) & (visits < 4), "4 or more": visits >= 4,
              "discharged home (1)": home == "1", "nursing facility or rehabilitation (3, 22)": np.isin(home, ["3", "22"]),
              "home with care (6)": home == "6"}
    out["by group"] = {}
    for g, use in groups.items():
        if min((y[use] == c).sum() for c in CLASSES) < 50:    # only in a quick check
            continue
        r = {n: per_fold(folds, y, scores[n], use) for n in (RIDGE, KERNEL, LEVELS, PRODUCTS)}
        out["by group"][g] = {"rows": int(use.sum()), "ridge": dict(zip(ORDER, r[RIDGE].mean(axis=0))),
                              **{f"{n} minus ridge": summary(r[n] - r[RIDGE]) for n in (KERNEL, LEVELS, PRODUCTS)}}

    # (4) averages of two models: does each hold something the other lacks?
    out["averages"] = {}
    for a, b in ((KERNEL, RIDGE), (KERNEL, LEVELS), (KERNEL, PRODUCTS), (LEVELS, PRODUCTS)):
        mixed = (scores[a] + scores[b]) / 2
        out["averages"][f"{a} with {b}"] = {
            **everything(mixed), f"minus {b}": summary(per_fold(folds, y, mixed) - ranks[b]),
            "correlation of the two scores of <30": np.corrcoef(scores[a][:, 2], scores[b][:, 2])[0, 1],
            "correlation of the two scores of NO": np.corrcoef(scores[a][:, 0], scores[b][:, 0])[0, 1]}

    # (3) do errors agree between similar visits of different patients? Pairs lie inside one validation fold, so no model
    # was trained on either visit. Columns are weighted by the square root of ridge weights learned on the other folds.
    left = {}
    for t, v in folds:
        numbers = [c for c in X if X[c].dtype != object]
        texts = [c for c in X if X[c].dtype == object]
        enc = make_column_transformer((StandardScaler(), numbers), (OneHotEncoder(
            min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False), texts)).fit(X.iloc[t])
        A, T = enc.transform(X.iloc[t]), np.column_stack([y[t] == c for c in CLASSES]).astype(float)
        w = np.sqrt(((Ridge(alpha=100.0).fit(A, T).coef_ / T.std(axis=0)[:, None]) ** 2).sum(axis=0)) ** 0.5
        Z = torch.as_tensor(enc.transform(X.iloc[v]) * w, dtype=torch.float32, device=DEVICE)
        for a, b in inner_splits(X.iloc[v], X.iloc[v].assign(y=y[v])["y"]):
            P, Q = Z[torch.as_tensor(b, device=DEVICE)], Z[torch.as_tensor(a, device=DEVICE)]
            near = []
            for p in P.split(3000):
                d = (p * p).sum(1)[:, None] + (Q * Q).sum(1)[None, :] - 2 * p @ Q.T
                near.append(torch.topk(d, 5, largest=False).indices.cpu().numpy())
            near = v[a[np.concatenate(near)]]
            own = v[b]
            for target, label, column in (("returning", returns, None), ("<30", early, 2)):
                for n in (RIDGE, KERNEL, LEVELS, PRODUCTS):
                    f = 1 - scores[n][:, 0] if column is None else scores[n][:, column]
                    e = label - f
                    left.setdefault((target, n), []).append(
                        ((e[own] - e[own].mean())[:, None] * (e[near] - e[near].mean()) / label.var()).mean(axis=1))
    out["errors agree between a visit and its 5 most similar visits, as a share of the variance (average, standard error)"] = {}
    for (target, n), parts in left.items():
        z = np.concatenate(parts)
        out["errors agree between a visit and its 5 most similar visits, as a share of the variance (average, standard error)"][
            f"{target}, {n}"] = [z.mean(), z.std() / np.sqrt(len(z))]
    return out
