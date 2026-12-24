"""Products of a few learned risk scores instead of thousands of products of raw columns."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES, patients_of
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import FLOOR, brief, choose, targets
from experiments.ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import VISITS, columns_with_levels
from experiments.ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import apply, equations, ranking, solve

NAME = "ridge_regression_then_ridge_regression__number_levels_plus_products_of_group_risk_scores__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: 210 products of 20 learned risk scores (what each of 10 groups of columns adds to the outputs for NO and for <30)
raise ROC-AUC of <30 above that of 2,585 products of the raw columns, on every fold.
Why: the raw products hold real signal, but it is spread so thinly that their penalty must be very strong and their gain was still
growing with more patients. If two groups of columns interact mainly in proportion to the risk they carry (high risk on one side
makes the other matter less), products of risk scores hold most of that signal with twelve times fewer weights.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the gain over the additive model with a quarter of
the patients is not larger than that of the raw products (0.0009), or if scores built with weights shuffled inside each group
work as well."""
COMPARE_TO = ["ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs", "ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 5]
MEMORY_GB = 6

GROUPS = {
    "earlier visits": VISITS,
    "discharge": ["discharge_disposition_id"],
    "admission": ["admission_type_id", "admission_source_id"],
    "main diagnosis": ["diag_1"],
    "other diagnoses": ["diag_2", "diag_3"],
    "number of diagnoses": ["number_diagnoses"],
    "person": ["race", "gender", "age", "weight"],
    "stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications"],
    "payer and specialty": ["payer_code", "medical_specialty"],
}   # everything else (drugs, A1C, glucose) is "diabetes care"
GROUP_NAMES = [*GROUPS, "diabetes care"]
MAIN_PENALTIES = [100.0, 300.0, 1000.0]
PRODUCT_PENALTIES = [1e2, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6, 1e9]    # 1e9 switches the products off
FIRST_PENALTY = 300.0    # chosen most often for the compared additive model


def dense(M):
    return (M.toarray() if hasattr(M, "toarray") else M).astype(np.float32)


class RiskScores:
    """An additive ridge regression, cut into the part each group of columns adds to the outputs for NO and <30."""
    def fit(self, X, T):
        self.columns = columns_with_levels(X).fit(X)
        Z = dense(self.columns.transform(X))
        self.w, _ = solve(equations(Z, T), Z.shape[1], FIRST_PENALTY, FIRST_PENALTY)
        self.mean = Z.mean(axis=0)
        owner = []
        for name in self.columns.get_feature_names_out():
            rest = name.split("__", 1)[1]
            column = max((c for c in X if rest == c or rest.startswith(c + "_")), key=len)
            owner.append(next((i for i, g in enumerate(GROUPS.values()) if column in g), len(GROUPS)))
        self.owner = np.array(owner)
        return self

    def transform(self, X):
        Z = dense(self.columns.transform(X)) - self.mean
        return np.column_stack([Z[:, self.owner == g] @ self.w[self.owner == g][:, k]
                                for g in range(len(GROUP_NAMES)) for k in (0, 2)])


def products(S):
    i, j = np.triu_indices(S.shape[1])
    return S[:, i] * S[:, j]


class Columns:
    """Main columns, then the products of the risk scores. For training rows the scores come from models
    that did not see the patient; otherwise their products would contain the row's own label."""
    def fit_transform(self, X, y, expand=products):
        T, S = targets(y), None
        for train, held in inner_splits(X, y, 5):
            part = RiskScores().fit(X.iloc[train], T[train]).transform(X.iloc[held])
            S = np.zeros((len(X), part.shape[1])) if S is None else S
            S[held] = part
        self.risk, self.expand = RiskScores().fit(X, T), expand
        self.middle, self.spread = S.mean(axis=0), S.std(axis=0) + 1e-12
        if expand is one_square:    # a control in explain: totals must add the parts in their own units
            self.spread = np.ones_like(self.spread)
        P = expand((S - self.middle) / self.spread)
        self.scale = P.std(axis=0) + 1e-12
        main = dense(self.risk.columns.transform(X))
        self.n_main = main.shape[1]
        return np.hstack([main, (P / self.scale).astype(np.float32)])

    def transform(self, X):
        P = self.expand((self.risk.transform(X) - self.middle) / self.spread) / self.scale
        return np.hstack([dense(self.risk.columns.transform(X)), P.astype(np.float32)])


def fit(X_train, y_train):
    T, held_out = targets(y_train), {}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = Columns()
        parts = equations(columns.fit_transform(X_train.iloc[train], y_train.iloc[train]), T[train])
        H = columns.transform(X_train.iloc[held])
        for a in MAIN_PENALTIES:
            for b in PRODUCT_PENALTIES:
                held_out.setdefault((a, b), np.zeros((len(X_train), 3)))[held] = apply(solve(parts, columns.n_main, a, b), H)
    tried = {}
    for k, s in held_out.items():
        factors, score = choose_factors(y_train, np.maximum(s, FLOOR))
        tried[k] = {"factors": factors, "urgency": score, "squared error": ((s - T) ** 2).sum(axis=1).mean(),
                    **{f"ROC-AUC {c}": roc_auc_score(y_train == c, s[:, i]) for i, c in enumerate(CLASSES)}}
    best = max(tried, key=lambda k: tried[k]["urgency"])
    columns = Columns()
    Z = columns.fit_transform(X_train, y_train)
    w = solve(equations(Z, T), columns.n_main, *best)
    return {"columns": columns, "weights": w, "penalties": best, "factors": tried[best]["factors"], "tried": tried}


def outputs(model, X):
    return apply(model["weights"], model["columns"].transform(X))


def predict(model, X):
    s = outputs(model, X)
    return choose(s, model["factors"]), s


def refit(f, keep, columns, penalties, ks):
    """Validation outputs of the same model on some of the training rows, for several product penalties."""
    X, y = f.X_train[keep], f.y_train[keep]
    parts = equations(columns.fit_transform(X, y), targets(y))
    V = columns.transform(f.X_valid)
    return {k: apply(solve(parts, columns.n_main, penalties[0], k), V) for k in ks}


class ShuffledColumns(Columns):
    """Control: every group's weights are handed to the wrong categories of the same group."""
    def fit_transform(self, X, y, expand=products):
        original = RiskScores.fit
        def shuffled(risk, X_, T_):
            original(risk, X_, T_)
            random = np.random.default_rng(SEED)    # the same exchange every time, so the parts stay comparable
            for g in range(len(GROUP_NAMES)):
                place = np.flatnonzero(risk.owner == g)
                risk.w[place] = risk.w[random.permutation(place)]
            return risk
        RiskScores.fit = shuffled
        try:
            return super().fit_transform(X, y, expand)
        finally:
            RiskScores.fit = original


def one_square(S):
    """The squares and the product of the two total risk scores: 3 products (all interactions share one shape)."""
    a, b = S[:, 0::2].sum(axis=1), S[:, 1::2].sum(axis=1)
    return np.column_stack([a * a, b * b, a * b])


FOUR = ("ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "<30 against >30")


def explain(folds):
    additive, raw = load(COMPARE_TO[0]), load(COMPARE_TO[1])
    out = {}
    for f in folds:
        m, s, y = f.model, f.class_scores, f.y_valid.to_numpy()
        n, (a, b) = m["columns"].n_main, m["penalties"]
        get = lambda t: t.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        fitted = outputs(m, f.X_train)
        found = {"chosen penalties (main, products)": m["penalties"], "chosen factors": m["factors"],
                 "tried": {str(k): t for k, t in m["tried"].items()}, "products": len(m["weights"][0]) - n,
                 "training": {**brief(f.y_train, fitted, m["factors"]), **ranking(f.y_train.to_numpy(), fitted)},
                 "ranking": ranking(y, s), "ranking additive": ranking(y, get(additive)), "ranking raw products": ranking(y, get(raw))}
        patients = patients_of(f.X_train)
        unique = np.random.default_rng(SEED).permutation(np.unique(patients))
        ks = [1e3, 1e4, 1e5, 1e6, 1e9]
        def gains(scores):
            none = ranking(y, scores[1e9])
            return {str(k): [ranking(y, q)[c] - none[c] for c in FOUR] for k, q in scores.items() if k != 1e9}
        for share in (0.25, 0.5, 1.0):
            keep = np.isin(patients, unique[:int(share * len(unique))])
            found[f"{share} of patients: gain in {', '.join(FOUR)}"] = gains(refit(f, keep, Columns(), m["penalties"], ks))
        every = np.ones(len(f.X_train), bool)
        found["weights shuffled inside groups: gain"] = gains(refit(f, every, ShuffledColumns(), m["penalties"], ks))
        columns = Columns()
        Z = columns.fit_transform(f.X_train, f.y_train, one_square)
        parts, V = equations(Z, targets(f.y_train)), columns.transform(f.X_valid)
        found["only 3 products of the total scores: gain"] = gains({k: apply(solve(parts, n, a, k), V) for k in ks})
        # The products together with their directions: the strongest ones for <30, on standardised scores.
        names = [f"{g} ({c})" for g in GROUP_NAMES for c in ("NO", "<30")]
        i, j = np.triu_indices(len(names))
        w = m["weights"][0][n:, 2]
        found["strongest products for <30"] = {f"{names[i[k]]} x {names[j[k]]}": float(w[k]) for k in np.argsort(-np.abs(w))[:12]}
        out[f"fold {f.number}"] = found
    return out
