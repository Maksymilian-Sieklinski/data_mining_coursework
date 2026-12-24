"""Degree 2 polynomial regression: the additive ridge regression plus the products of all common columns."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    FLOOR, brief, choose, pairs, targets)
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import VISITS, columns_with_levels

NAME = "ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: adding about 2,600 products of common columns raises ROC-AUC of <30 on every fold, compared with the
same ridge regression without products.
Why: effects do not simply add up. After a discharge home the share of <30 rises from 0.07 with no earlier inpatient
visit to 0.27 with three or more, but after a discharge to a care facility only from 0.15 to 0.24. An additive model must
give both groups the same rise. Products of discharge and visit counts can describe this, so they should carry the gain.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if products of discharge and visit counts alone give
less than half of the gain, or if products shuffled between patients help as much as the real ones."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5]
MEMORY_GB = 8

COMMON = 1000          # a category is multiplied with others only if at least this many training rows have it
PRODUCT_ROWS = 200     # a product of two categories is kept only if at least this many training rows have both


class Products:
    """Main columns (as in the compared experiment) and, separately, products of the common ones."""
    def fit(self, X, only=None):
        self.main = columns_with_levels(X).fit(X)
        self.numbers = [c for c in X if X[c].dtype != object]
        self.scaler = StandardScaler().fit(self._logged(X))
        self.source, self.items = [], []
        common = min(COMMON, len(X) // 20)
        for c in self.numbers:
            self.source.append(c), self.items.append((c, None))
        for c in [c for c in X if X[c].dtype == object]:
            counts = X[c].value_counts()
            # The most common category is the reference and gets no column.
            for value in counts.index[1:][counts.to_numpy()[1:] >= common]:
                self.source.append(c), self.items.append((c, value))
        B = self._common(X)
        yes_no = np.array([v is not None for _, v in self.items])
        both = B.T @ B
        self.products = [(i, j) for i in range(len(self.items)) for j in range(i, len(self.items))
                         if (self.source[i] != self.source[j] or (i == j and not yes_no[i]))
                         and (not (yes_no[i] and yes_no[j]) or both[i, j] >= min(PRODUCT_ROWS, len(X) // 100))
                         and (only is None or only(self.source[i], self.source[j]))]
        self.i, self.j = np.array(self.products).T
        self.scale = np.concatenate([self._multiply(B[:, :]).std(axis=0)])
        self.scale[self.scale == 0] = 1
        return self

    def _logged(self, X):
        N = X[self.numbers].astype(float)
        return N.assign(**{c: np.log1p(N[c]) for c in VISITS})

    def _common(self, X):
        N = self.scaler.transform(self._logged(X))
        place = {c: k for k, c in enumerate(self.numbers)}
        return np.column_stack([N[:, place[c]] if v is None else (X[c] == v).to_numpy(float)
                                for c, v in self.items]).astype(np.float32)

    def _multiply(self, B):
        return B[:, self.i] * B[:, self.j]

    def transform(self, X):
        """Products come last and are scaled to standard deviation 1."""
        main = self.main.transform(X)
        main = (main.toarray() if sp.issparse(main) else main).astype(np.float32)
        return np.hstack([main, self._multiply(self._common(X)) / self.scale.astype(np.float32)])

    @property
    def n_main(self):
        return len(self.main.get_feature_names_out())


MAIN_PENALTIES = [100.0, 300.0, 1000.0]
PRODUCT_PENALTIES = [3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 1e9]    # 1e9 switches the products off


def equations(Z, T):
    mean, share = Z.mean(axis=0, dtype=np.float64), T.mean(axis=0)
    centred = Z - mean.astype(np.float32)
    return centred.T @ centred, (centred.T @ (T - share).astype(np.float32)), mean, share


def solve(parts, n_main, main_penalty, product_penalty):
    gram, right, mean, share = parts
    A = gram.astype(np.float64)
    penalty = np.full(len(A), product_penalty)
    penalty[:n_main] = main_penalty
    A[np.diag_indices_from(A)] += penalty
    w = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), right.astype(np.float64), check_finite=False)
    return w, share - mean @ w


def apply(w, Z):
    return Z @ w[0].astype(np.float32) + w[1]


def fit_products(X, y, only=None, main_penalties=MAIN_PENALTIES, product_penalties=PRODUCT_PENALTIES):
    T, held_out = targets(y), {}
    for train, held in inner_splits(X, y, 3):
        columns = Products().fit(X.iloc[train], only)
        parts = equations(columns.transform(X.iloc[train]), T[train])
        H = columns.transform(X.iloc[held])
        for a in main_penalties:
            for b in product_penalties:
                held_out.setdefault((a, b), np.zeros((len(X), 3)))[held] = apply(solve(parts, columns.n_main, a, b), H)
        del parts, H
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, "squared error": ((s - T) ** 2).sum(axis=1).mean(),
                    **{f"ROC-AUC {c}": roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = Products().fit(X, only)
    w = solve(equations(columns.transform(X), T), columns.n_main, *best)
    return {"columns": columns, "weights": w, "penalties": best, "factors": tried[best]["factors"], "tried": tried}


def outputs(model, X):
    return apply(model["weights"], model["columns"].transform(X))


def fit(X_train, y_train):
    return fit_products(X_train, y_train)


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def ranking(y, s):
    return {**{f"ROC-AUC {c}": roc_auc_score(y == c, s[:, i]) for i, c in enumerate(CLASSES)}, **pairs(y, s)}


def explain(folds):
    additive = load(COMPARE_TO[0])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        columns, n = m["columns"], m["columns"].n_main
        before = additive.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        fitted = outputs(m, f.X_train)
        found = {"chosen penalties (main, products)": m["penalties"], "chosen factors": m["factors"],
                 "tried": {str(k): t for k, t in m["tried"].items()}, "main columns": n, "products": len(columns.products),
                 "training": {**brief(f.y_train, fitted, m["factors"]), **pairs(f.y_train.to_numpy(), fitted)},
                 "ranking": ranking(y, s), "ranking of the additive model": ranking(y, before)}
        # Learning curve: with a real but thinly spread signal, the gain over the additive model grows with patients.
        patients = patients_of(f.X_train)
        unique = np.random.default_rng(SEED).permutation(np.unique(patients))
        a, b = m["penalties"]
        b = min(b, 1e6)
        for share in (0.25, 0.5, 1.0):
            keep = np.isin(patients, unique[:int(share * len(unique))])
            cols = Products().fit(f.X_train[keep])
            Z, V = cols.transform(f.X_train[keep]), cols.transform(f.X_valid)
            parts = equations(Z, targets(f.y_train[keep]))
            # Every setting is shown, so that a badly chosen penalty cannot hide a gain.
            found[f"{share} of patients: gain in ROC-AUC NO, >30, <30, pair <30/>30 over no products"] = gains = {}
            none = ranking(y, apply(solve(parts, cols.n_main, a, 1e9), V))
            for q in (1e4, 3e4, 1e5, 3e5, 1e6):
                r = ranking(y, apply(solve(parts, cols.n_main, a, q), V))
                gains[str(q)] = [r[k] - none[k] for k in ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30")]
            if share == 1.0:
                # Are the products signal at all? Shuffle the products between patients (they keep their distribution).
                order = np.random.default_rng(SEED).permutation(len(Z))
                Z[:, cols.n_main:] = Z[order][:, cols.n_main:]
                r = ranking(y, apply(solve(equations(Z, targets(f.y_train)), cols.n_main, a, b), V))
                found["products shuffled between patients: change in the same four"] = [
                    r[k] - none[k] for k in ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30")]
            del Z, V, parts
        # Products of discharge and visit counts only, and all products except those.
        discharge = lambda c, d: (c == "discharge_disposition_id" and d in VISITS) or (d == "discharge_disposition_id" and c in VISITS)
        for name, only in (("only discharge x visit counts", discharge), ("all except discharge x visit counts", lambda c, d: not discharge(c, d))):
            cols = Products().fit(f.X_train, only)
            parts = equations(cols.transform(f.X_train), targets(f.y_train))
            V, found[f"{name}: ranking by product penalty"] = cols.transform(f.X_valid), {}
            for q in (3e3, 3e4, 3e5):
                found[f"{name}: ranking by product penalty"][str(q)] = ranking(y, apply(solve(parts, cols.n_main, a, q), V))
        # Does the additive model really get this table wrong, and do the products repair it?
        T, group = f.X_valid, np.minimum(f.X_valid["number_inpatient"].to_numpy(), 3)
        place = np.where(T["discharge_disposition_id"] == "1", "home", np.where(
            T["discharge_disposition_id"].isin(["3", "22", "5"]), "care facility", "other"))
        for name in ("home", "care facility"):
            found[f"<30 after discharge to {name}, by inpatient visits 0,1,2,3+: observed, additive, products"] = [
                [float(np.mean(v[(place == name) & (group == k)])) for k in range(4)] for v in (y == "<30", before[:, 2], s[:, 2])]
        # Which products carry most? Share of the variance of the outputs, by pair of original columns.
        w = m["weights"][0][n:]
        strength = {}
        for (i, j), row in zip(columns.products, w):
            key = " x ".join(sorted((columns.source[i], columns.source[j])))
            strength[key] = strength.get(key, 0) + float((row ** 2).sum())
        total = sum(strength.values()) or 1
        top = sorted(strength, key=strength.get, reverse=True)[:12]
        found["largest squared product weights, share"] = {k: strength[k] / total for k in top}
        out[f"fold {f.number}"] = found
    return out
