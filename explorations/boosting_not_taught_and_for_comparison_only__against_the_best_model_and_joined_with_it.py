"""A measuring stick, never a candidate: gradient boosted trees were not taught. Do they find something in the data that our best model misses?"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.predictions import load
from common.scores import all_scores

NAME = "boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it"
MOTIVATED_BY = """Single models of very different kinds stop at urgency 0.481 to 0.485 and their join at 0.489, but all of them are smooth or count pairs of columns.
`pairs_of_classes__by_variance_explained_with_unlimited_rows` looked at products of two columns only. The user allowed boosting once as a measuring stick, because trees reach combinations of
many columns and thresholds by themselves. More taught models would share the possible blind spot, so they cannot answer whether the data is the limit."""
MODE = "BROAD"
QUESTION = """Gradient boosted trees are NOT a taught method. They are run once, for comparison only, never as a candidate or a part of one. Do they do better than the best model on the same folds, and do they
know something that the best model does not?
Fixed before running. Better / worse: urgency above / below that of the best model on all 5 folds; otherwise equal. The same rule for the ranking: log loss (all, whether, when) and ROC-AUC of NO, >30, <30, returning,
and <30 against >30. Adds something: joining boosting to the best model lowers log loss on all 5 folds compared with the best model put through the same join alone, AND lowers it by more on average than each of the
taught models that is joined in the same way (a gain that any further model gives is only less noise or already known). Large enough to matter: the join explains at least 5% more of the log loss than the best model does alone."""
BEST = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
        "ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share",
        "ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
CONTROLS = dict(zip(["products", "kernel", "products of components", "separate networks per question", "product of two chances"], USES[1:]))
MEMORY_GB = 5

NUMBERS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DIAGNOSES = ["diag_1", "diag_2", "diag_3"]
# Tuned one setting at a time by log loss on 3 inner splits, twice round. A list is continued beyond its edge if the winner is there.
GRID = {"max_leaf_nodes": [4, 8, 16, 32, 64], "min_samples_leaf": [10, 30, 100, 300, 1000], "l2_regularization": [0.0, 3.0, 30.0, 300.0], "max_features": [0.05, 0.1, 0.2, 0.4, 0.8],
        "codes kept": [30, 80, 200]}
START = {"max_leaf_nodes": 16, "min_samples_leaf": 100, "l2_regularization": 30.0, "max_features": 0.2, "codes kept": 80}
BEYOND = {"max_leaf_nodes": lambda v, up: v * 2 if up else (v - 1 if v > 2 else None), "min_samples_leaf": lambda v, up: v * 3 if up else (v // 3 or None),
          "l2_regularization": lambda v, up: v * 10 if up else None, "max_features": lambda v, up: 1.0 if up and v < 1 else (v / 2 if not up and v > 0.02 else None), "codes kept": lambda v, up: None if up else v // 2 or None}
FAST, SLOW, SEEDS = 0.1, 0.025, 5


class Columns:
    """Numbers and age as numbers, everything else as real categories. A diagnosis is a category (common codes) and a number (its place in ICD-9)."""

    def __init__(self, kept):
        self.kept = int(kept)

    def fit(self, X):
        self.values = {c: X[c].value_counts().index[:self.kept if c in DIAGNOSES else 200] for c in X if c not in NUMBERS and c != "age"}
        return self

    def transform(self, X):
        out = {}
        for c in X:
            if c in NUMBERS:
                out[c] = X[c].astype(float)
            elif c == "age":
                out[c] = X[c].str.extract(r"(\d+)-")[0].astype(float)
            else:
                out[c] = pd.Series(pd.Categorical(X[c].where(X[c].isin(self.values[c])), categories=self.values[c]), index=X.index)
                if c in DIAGNOSES:
                    out[c + " as number"] = pd.to_numeric(X[c], errors="coerce")
        return pd.DataFrame(out, index=X.index)


def codes(y):
    return np.array([CLASSES.index(v) for v in y])


def booster(settings, rate, seed, rounds, **more):
    s = {k: v for k, v in settings.items() if k != "codes kept"}
    return HistGradientBoostingClassifier(learning_rate=rate, max_iter=rounds, random_state=seed, categorical_features="from_dtype", **s, **more)


def curve(settings, rate, splits, data, patience):
    """Validation log loss after each round, averaged over the inner splits."""
    curves = []
    for (a, b), (Z, H, t, h) in zip(splits, data(settings["codes kept"])):
        m = booster(settings, rate, SEED, 4000, early_stopping=True, scoring="loss", n_iter_no_change=patience).fit(Z, t, X_val=H, y_val=h)
        curves.append(-m.validation_score_)
    n = max(map(len, curves))
    return np.mean([np.r_[c, np.full(n - len(c), c[-1])] for c in curves], axis=0)


def tune(X, y):
    splits, cache, tried = inner_splits(X, y, 3), {}, {}

    def data(kept):
        if kept not in cache:
            cache[kept] = []
            for a, b in splits:
                columns = Columns(kept).fit(X.iloc[a])
                cache[kept].append((columns.transform(X.iloc[a]), columns.transform(X.iloc[b]), codes(y.iloc[a]), codes(y.iloc[b])))
        return cache[kept]

    def loss(s):
        key = tuple(s.items())
        if key not in tried:
            tried[key] = float(curve(s, FAST, splits, data, 15).min())
        return tried[key]

    now = dict(START)
    for _ in range(2):
        for name, grid in GRID.items():
            grid = sorted({*grid, now[name]})
            while True:
                values = {v: loss({**now, name: v}) for v in grid}
                winner = min(values, key=values.get)
                wider = BEYOND[name](winner, winner == grid[-1]) if winner in (grid[0], grid[-1]) else None
                if wider is None or wider in grid:
                    break
                grid = sorted([*grid, wider])
            now[name] = winner
    slow = curve(now, SLOW, splits, data, 60)
    held = np.zeros((len(X), 3))
    for (a, b), (Z, H, t, h) in zip(splits, data(now["codes kept"])):
        held[b] = np.mean([booster(now, SLOW, s, int(slow.argmin()) + 1, early_stopping=False).fit(Z, t).predict_proba(H) for s in range(SEEDS)], axis=0)
    return now, int(slow.argmin()) + 1, held, {"settings tried": len(tried), "start": tried[tuple(START.items())], "winner": loss(now), "winner, slow rate": float(slow.min()), "worst tried": max(tried.values())}


def train(X, y, settings, rounds, **more):
    columns = Columns(settings["codes kept"]).fit(X)
    Z, t = columns.transform(X), codes(y)
    models = [booster(settings, SLOW, s, rounds, early_stopping=False, **more).fit(Z, t) for s in range(SEEDS)]
    return lambda W: np.mean([m.predict_proba(columns.transform(W)) for m in models], axis=0)


def odds(p, q):
    p = np.maximum(p, 0.001)
    return np.log((p[:, 1] + p[:, 2]) / p[:, 0]) if q == "whether" else np.log(p[:, 2] / p[:, 1])


def join(tables, t, learn, use):
    """Log odds of each table weighted for each question, weights learned on the rows `learn`. With one table this only sets its level and slope."""
    chance, weights = {}, {}
    for q, target in (("whether", t > 0), ("when", t == 2)):
        rows = learn if q == "whether" else learn[t[learn] > 0]
        Z = np.column_stack([odds(p, q) for p in tables])
        m = LogisticRegression(C=1e4, max_iter=5000).fit(Z[rows], target[rows])
        chance[q], weights[q] = m.predict_proba(Z)[:, 1], m.coef_[0].tolist()
    a, b = chance["whether"], chance["when"]
    p = np.column_stack([1 - a, a * (1 - b), a * b])
    return p, weights


def ranking(t, p):
    back, n = t > 0, len(t)
    p = np.clip(p, 1e-6, None)
    p = p / p.sum(axis=1, keepdims=True)
    each = -np.log(p[np.arange(n), t])
    whether = -np.log(np.where(back, 1 - p[:, 0], p[:, 0]))
    return {"log loss": each.mean(), "log loss of whether": whether.mean(), "log loss of when, among returning": (each - whether)[back].mean(),
            "ROC-AUC NO": roc_auc_score(t == 0, p[:, 0]), "ROC-AUC >30": roc_auc_score(t == 1, p[:, 1]), "ROC-AUC <30": roc_auc_score(t == 2, p[:, 2]),
            "ROC-AUC <30 against >30": roc_auc_score(t[back] == 2, odds(p, "when")[back])}


def final(t, p, factors):
    """The scores that depend on the final class choice."""
    names = np.array(CLASSES)
    s = all_scores(names[t], names[(p * factors).argmax(axis=1)])
    return {k: s[k] for k in ("urgency", "accuracy", "macro-F1", "recall <30", "precision <30", "F2 <30", "F1 >30", "F1 NO")}


def show(rows, minus=None):
    """{score: [average, [folds]]}, or the difference from other rows."""
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows]) - (0 if minus is None else np.array([r[k] for r in minus]))
        out[k] = [float(v.mean()), v.tolist()]
    return out


def groups_of(X):
    visits, home = X["number_inpatient"].to_numpy(), X["discharge_disposition_id"].to_numpy()
    none, sent = visits == 0, home == "1"
    died = np.isin(home, ["11", "19", "20", "21"])
    return {"home, no earlier inpatient visit": sent & none, "home, some": sent & ~none, "elsewhere, none": ~sent & none & ~died, "elsewhere, some": ~sent & ~none & ~died,
            "home health service (6)": home == "6", "nursing facility (3)": home == "3", "rehabilitation (22)": home == "22", "other destination": ~np.isin(home, ["1", "3", "6", "22"]) & ~died,
            "4 or more earlier inpatient visits": visits >= 4, "weight recorded": X["weight"].to_numpy() != "?", "died or hospice (11, 13, 14, 19, 20, 21)": np.isin(home, ["11", "13", "14", "19", "20", "21"])}


def explore(X, y):
    from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
    t, names = codes(y), np.array(CLASSES)
    saved = {k: load(f).loc[X.index] for k, f in {"best": BEST, **CONTROLS}.items()}
    fold = saved["best"]["fold"].to_numpy()    # a quick check has other folds, so those of the saved predictions are used
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]
    out = {"same folds as every experiment": all(np.array_equal(v, w) for (_, v), (_, w) in zip(folds, outer_folds(X, y))), "boosting, chosen in each fold": {}}
    boost, own = np.zeros((len(X), 3)), []
    for i, (a, v) in enumerate(folds):
        settings, rounds, held, inner = tune(X.iloc[a], y.iloc[a])
        run = train(X.iloc[a], y.iloc[a], settings, rounds)
        boost[v], seen = run(X.iloc[v]), run(X.iloc[a])
        factors, inner["urgency"] = choose_factors(y.iloc[a], held)
        own.append({**final(t[v], boost[v], factors), **ranking(t[v], boost[v])})
        out["boosting, chosen in each fold"][f"fold {i + 1}"] = {"settings": settings, "rounds": rounds, "factors": factors.tolist(), "inner": inner,
                                                                 "training": {**ranking(t[a], seen), "urgency": final(t[a], seen, factors)["urgency"]}}
    scores = {k: s[[f"score {c}" for c in CLASSES]].to_numpy(float) for k, s in saved.items()}
    best = [{**all_scores(names[t[v]], saved["best"]["predicted"].to_numpy()[v]), **ranking(t[v], scores["best"][v])} for _, v in folds]
    best = [{k: r[k] for k in own[0]} for r in best]
    out["as trained"] = {"best model": show(best), "boosting": show(own), "boosting minus best model": show(own, best)}

    # Joined with the best model. Weights and cut-offs come from the held-out predictions of the 4 other folds; the best model alone goes through the same steps.
    combos = {"best alone": ["best"], "boosting alone": ["boosting"], "best + boosting": ["best", "boosting"], **{f"best + {c}": ["best", c] for c in CONTROLS},
              "best + all taught": ["best", *CONTROLS], "best + all taught + boosting": ["best", *CONTROLS, "boosting"]}
    scores["boosting"] = boost
    joined, probs, weights = {}, {}, {}
    for name, members in combos.items():
        probs[name], joined[name], weights[name] = np.zeros((len(X), 3)), [], []
        for a, v in folds:
            p, w = join([scores[m] for m in members], t, a, v)
            factors, _ = choose_factors(y.iloc[a], p[a])
            probs[name][v] = p[v]
            joined[name].append({**final(t[v], p[v], factors), **ranking(t[v], p[v])})
            weights[name].append(w)
    out["joined, same steps for all"] = {k: {"scores": show(r), "minus best alone": show(r, joined["best alone"]), "weights in each fold": weights[k]} for k, r in joined.items()}
    out["joined, same steps for all"]["best + all taught + boosting"]["minus best + all taught"] = show(joined["best + all taught + boosting"], joined["best + all taught"])

    # How much of the log loss of knowing only the class shares does each explain?
    base = [ranking(t[v], np.tile(np.bincount(t[a], minlength=3) / len(a), (len(v), 1)) + 1e-12 * np.arange(len(v))[:, None]) for a, v in folds]
    out["share of the log loss explained (all, whether, when)"] = {
        k: {n: [float(x.mean()), x.tolist()] for n in list(base[0])[:3] for x in [np.array([1 - r[n] / b[n] for r, b in zip(rows, base)])]} for k, rows in joined.items()}

    # Where would the gain lie? Log loss saved per patient, split into whether and when.
    def pieces(p):
        each, back = -np.log(p[np.arange(len(t)), t]), t > 0
        whether = -np.log(np.where(back, 1 - p[:, 0], p[:, 0]))
        return whether, each - whether

    old = pieces(probs["best alone"])
    out["groups"] = {}
    for g, use in groups_of(X).items():
        row = {"patients": int(use.sum()), "<30": int((use & (t == 2)).sum())}
        for name in ("boosting alone", "best + boosting", "best + kernel"):
            new = pieces(probs[name])
            for q, part in (("whether", 0), ("when", 1)):
                d = np.array([(old[part] - new[part])[v][use[v]].sum() for _, v in folds])
                row[f"{name}: log loss of {q} saved, sum and folds above 0"] = [float(d.sum()), int((d > 0).sum())]
        if min(((t[v][use[v]]) == c).sum() for _, v in folds for c in range(3)) >= 5:
            for name in ("best alone", "boosting alone", "best + boosting"):
                r = [ranking(t[v][use[v]], probs[name][v][use[v]]) for _, v in folds]
                row[f"{name}: ROC-AUC NO, <30, <30 against >30"] = [float(np.mean([x[k] for x in r])) for k in ("ROC-AUC NO", "ROC-AUC <30", "ROC-AUC <30 against >30")]
        out["groups"][g] = row
    return out
