"""The logistic regression without payer, specialty, admission type, admission source and weight: what is given up, and what is won on new ways of recording?"""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from common.scores import all_scores
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, in_order, make_columns, new_classifier, pairs)
import experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as before
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import (
    EMPTY, best, late_missing, losses, pattern_of, returning)
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them`: at one fixed penalty, logistic regression without administrative columns is
worse on known ways of recording (urgency 0.460 to 0.472 against 0.467 to 0.483) but better on ways it never saw (0.450 to 0.462 against 0.445 to 0.455). Before building a model that keeps
both advantages, I need to know what exactly the administrative columns add, with the penalty chosen fairly. More forms of models would only repeat the loss."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of >30 is lower on every fold than with all columns.
Why: administrative columns mostly say how common >30 is in each way of recording, which is a level for a whole group, and little about which patient inside a group returns.
Wrong if: ROC-AUC of >30 is equal or higher on any fold. The reason is wrong if one number per pattern of empty fields, added to this model, regains less than half of the loss,
or if the average ROC-AUC of >30 inside patterns falls by more than half as much as the overall one."""
COMPARE_TO = ["logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [3, 5]
MEMORY_GB = 4


def without(X):
    return X.drop(columns=list(EMPTY))


def fit(X_train, y_train):
    return before.fit(without(X_train), y_train)


def predict(model, X):
    return before.predict(model, without(X))


def add_numbers(form, P, t, G, Q, H, fewest=200):
    """One number per pattern, learned from out-of-fold probabilities of training rows."""
    out = Q.copy()
    for g in np.unique(H):
        if (G == g).sum() >= fewest:
            out[H == g] = form(Q[H == g], best(form, P[G == g], t[G == g]))
    return out


def inside_patterns(y, q, H):
    """Average over patterns, weighted by rows, of the ROC-AUC of >30 and <30 inside them."""
    out = []
    for c in (1, 2):
        rows, area = [], []
        for g in np.unique(H):
            real = y[H == g] == CLASSES[c]
            if (H == g).sum() >= 100 and 0 < real.sum() < len(real):
                rows.append(len(real))
                area.append(roc_auc_score(real, q[H == g, c]))
        out.append(float(np.average(area, weights=rows)))
    return dict(zip(("ROC-AUC >30", "ROC-AUC <30"), out))


def short(y, q, factors):
    t = np.array([CLASSES.index(v) for v in y])
    s = all_scores(y, choose(q, factors), q)
    return {"urgency": s["urgency"], "log loss": float(losses(q, t).mean()), **{f"ROC-AUC {c}": s[f"ROC-AUC {c}"] for c in CLASSES}, "recall <30": s["recall <30"]}


def never_seen(f, models, factors):
    """Every validation patient predicted by a model trained without all patients of their way of recording. `models` maps a name to a
    function (X_train, y_train, X_new) -> probabilities."""
    G, H = group_of(f.X_train), group_of(f.X_valid)
    use, y = H != "other", f.y_valid.to_numpy()
    out = {}
    for name, run in models.items():
        q = np.zeros((len(H), 3))
        for g in np.unique(H[use]):
            q[H == g] = run(f.X_train[G != g], f.y_train[G != g], f.X_valid[H == g])
        out[name] = short(y[use], q[use], factors[name])
    return out


def simple(C, prepare):
    def run(A, t, B):
        A, B = prepare(A), prepare(B)
        columns = make_columns(A)
        m = new_classifier().set_params(C=C).fit(columns.fit_transform(A), t)
        return in_order(m, columns.transform(B))
    return run


def only_empty(X):
    """The administrative columns say only whether they were filled."""
    return X.assign(**{c: np.where(X[c].isin(codes), "empty", "filled") for c, codes in EMPTY.items()})


def named(C, kept):
    """Only the named values of the kept administrative columns: an empty field becomes zero everywhere, so the model cannot see that it was empty."""
    def prepare(X):
        return without(X).assign(**{c: np.where(X[c].isin(EMPTY[c]), "empty", X[c]) for c in kept})

    def run(A, t, B):
        A, B = prepare(A), prepare(B)
        columns = make_columns(A)
        Z, V = columns.fit_transform(A), columns.transform(B)
        seen = np.array([not n.endswith("_empty") for n in columns.get_feature_names_out()])
        return in_order(new_classifier().set_params(C=C).fit(Z[:, seen], t), V[:, seen])
    return run


def explain(folds):
    saved, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, q, y = f.model, f.class_scores, f.y_valid.to_numpy()
        t = np.array([CLASSES.index(v) for v in f.y_train])
        G, H = pattern_of(f.X_train), pattern_of(f.X_valid)
        old = saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()
        P = np.zeros((len(t), 3))
        run = simple(m["C"], without)
        for a, b in inner_splits(f.X_train, f.y_train, 3):
            P[b] = run(f.X_train.iloc[a], f.y_train.iloc[a], f.X_train.iloc[b])
        kinds = {"all columns": old, "this model": q, "this model, one share of missing late returns per pattern": add_numbers(late_missing, P, t, G, q, H),
                 "this model, one shift of returning per pattern": add_numbers(returning, P, t, G, q, H),
                 "plus five columns: field empty or filled": simple(m["C"], only_empty)(f.X_train, f.y_train, f.X_valid),
                 "all columns at the penalty of this model": simple(m["C"], lambda X: X)(f.X_train, f.y_train, f.X_valid)}
        # Added after the first run: the planned reason failed, so what do the named values of each column add, seen without the empty fields?
        for name, kept in (("all five", list(EMPTY)), *((c, [c]) for c in EMPTY)):
            kinds[f"plus named values only, {name}"] = named(m["C"], kept)(f.X_train, f.y_train, f.X_valid)
        found = {"chosen C": m["C"], "chosen factors": m["factors"], "tried": {str(k): v for k, v in m["tried"].items()},
                 "models": {k: {**short(y, v, m["factors"]), **{f"inside patterns, {s}": a for s, a in inside_patterns(y, v, H).items()}} for k, v in kinds.items()}}
        base = before.fit(f.X_train, f.y_train)
        found["never seen way of recording"] = never_seen(f, {"all columns": simple(base["C"], lambda X: X), "this model": run,
                                                           "plus named values only, all five": named(m["C"], list(EMPTY))},
                                                       {"all columns": base["factors"], "this model": m["factors"], "plus named values only, all five": m["factors"]})
        found["known way of recording, same patients"] = {k: short(y[group_of(f.X_valid) != "other"], v[group_of(f.X_valid) != "other"], w) for k, v, w in (("all columns", old, base["factors"]), ("this model", q, m["factors"]))}
        found["training"] = {**brief(f.y_train, predict(m, f.X_train)[0])}
        found["ranking by pair"] = pairs(y, q)
        out[f"fold {f.number}"] = found
    return out
