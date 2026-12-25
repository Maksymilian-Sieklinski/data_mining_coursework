"""Two separate questions (return? early?) plus a hidden route of returns that are always early, whose chance depends on all columns of the patient."""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import experiments.logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as constant
from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors, cross_entropy, make_columns, pairs
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable
from verifications.two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions import chances, fit_general, reversals

NAME = "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
a route with one chance per destination raised ROC-AUC of <30 on every fold, but by 0.0020 only, and did not reproduce the reversed effects at all, while a route with all columns, fitted in its checks, gained 0.0070.
So the route seems to depend on the patient. This tests it with penalties chosen inside the training folds and asks which columns carry it, before the route is added to stronger models."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than with a route that holds only the destination. (A fit at one fixed penalty already showed this on the same folds; the reasons below are the open part.)
Why: (1) PLANNED CARE. Which patients have a next step of care ahead is told by what is wrong with them and what was done, so medical columns carry the route more than columns about how the visit was recorded or arranged.
(2) A ROUTE. What helps is a chance that is always early, and not merely a second set of weights for patients who are not sent home.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if taking the recording columns (payer, specialty, admission type and source, weight) out of the route costs as much ROC-AUC of <30 as taking out
all medical columns, or more. Reason 2 is wrong if two separate questions with one shared set of corrections for all patients not sent home reach at least 80% of the gain over no route."""
COMPARE_TO = ["logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 6
ROUTE_C = [0.01, 0.03, 0.1, 0.3, 1.0]      # 0.1 was at the edge in the verification; numbers and destination get 30 times as much
RECORDING = ("payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight")


def group_of_columns(names):
    """'destination', 'recording' or 'medical' for each column."""
    short = [n.split("__", 1)[1] for n in names]
    return np.array(["destination" if n.startswith("discharge_disposition_id") else "recording" if n.startswith(RECORDING) else "medical" for n in short])


def one_start(Z, pick, names, code, C, Cr, Ce):
    """All starts reached the same training loss in the earlier experiment once the penalty was weak, so inner splits use one."""
    start = constant.starts(Z, pick, names, code, Cr, Ce)["excess of early returns per destination"]
    return fit_general(sp.csr_matrix(Z @ pick), Z, Z, code, C, Cr, Ce, start=start)


def path(Z, H, pick, names, code, Cr, Ce):
    out, m = {}, one_start(Z, pick, names, code, ROUTE_C[-1], Cr, Ce)
    for C in ROUTE_C[::-1]:
        m, out[C], _ = constant.with_route(Z, H, pick, code, C, Cr, Ce, m["v"])
    return out


def fit(X_train, y_train):
    """As in the earlier experiment: the penalties of the two questions are chosen without a route, then that of the route, by inner log loss."""
    y = y_train.to_numpy()
    code = np.array([CLASSES.index(v) for v in y])
    back, splits = code > 0, inner_splits(X_train, y_train, 3)
    parts = [constant.one_split(X_train, code, a, b, constant.everything_freed, ROUTE_C) for a, b in splits]
    held = np.concatenate([b for _, b in splits])
    order = np.argsort(held)
    rows = held[order]
    gather = lambda blocks: np.concatenate(blocks)[order]
    first = {C: gather([p[0][C] for p in parts]) for C in constant.QUESTION_C}
    second = {C: gather([p[1][C] for p in parts]) for C in constant.QUESTION_C}
    loss1 = {C: constant.binary_loss(back[rows], p) for C, p in first.items()}
    loss2 = {C: constant.binary_loss((code == 2)[rows][back[rows]], p[back[rows]]) for C, p in second.items()}
    Cr, Ce = min(loss1, key=loss1.get), min(loss2, key=loss2.get)
    paths = Parallel(n_jobs=2, backend="multiprocessing")(delayed(path)(p[2], p[3], p[4], p[5], code[a], Cr, Ce) for p, (a, _) in zip(parts, splits))
    tables = {None: np.column_stack([1 - first[Cr], first[Cr] * (1 - second[Ce]), first[Cr] * second[Ce]]), **{C: gather([q[C] for q in paths]) for C in ROUTE_C}}
    tried = {str(C): {"log loss": cross_entropy(y[rows], p), "ROC-AUC <30": roc_auc_score(y[rows] == "<30", p[:, 2])} for C, p in tables.items()}
    C = min(ROUTE_C, key=lambda c: tried[str(c)]["log loss"])
    factors, inner = choose_factors(y[rows], tables[C])
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    pick, names = constant.everything_freed(columns), columns.get_feature_names_out()
    m, losses = constant.best_start(Z, pick, names, code, C, Cr, Ce)
    return {"columns": columns, "pick": pick, "route": m, "chosen": {"C of the route": C, "C of returning": Cr, "C of early return": Ce}, "factors": factors, "inner urgency": inner,
            "tried": tried, "training loss by start": losses}


def predict(model, X):
    p = constant.joined(*constant.parts_of(model, X))
    return choose(p, model["factors"]), p


def explain(folds):
    import pandas as pd
    out, pooled, chance, weights = {}, {}, [], {}
    whole = lambda r, s: np.column_stack([1 - r, r * (1 - s), r * s])
    saved = {"saved: route of destination only": load(COMPARE_TO[0]), "saved: corrections for each destination": load(COMPARE_TO[2])}
    for f in folds:
        m, y, there, here = f.model, f.y_valid.to_numpy(), kind_of(f.X_valid), kind_of(f.X_train)
        code = np.array([CLASSES.index(v) for v in f.y_train])
        back = code > 0
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        names, F, k = m["columns"].get_feature_names_out(), m["pick"], m["pick"].shape[1]
        Ca, Cr, Ce = m["chosen"].values()
        a, R, e = constant.parts_of(m, f.X_valid)
        found = {q: m[q] for q in ("chosen", "tried", "factors", "inner urgency", "training loss by start")}
        found["converged"] = m["route"]["converged"]
        r0 = LogisticRegression(C=Cr, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
        e0 = LogisticRegression(C=Ce, max_iter=3000).fit(Z[back], code[back] == 2).predict_proba(H)[:, 1]
        answers = {"no route": whole(r0, e0), "route of all columns": f.class_scores}
        # Does the chance say something about the patient, or only about the destination? Exchange it between patients of one destination.
        random, mixed = np.random.default_rng(SEED), a.copy()
        for q in np.unique(there):
            rows = np.flatnonzero(there == q)
            mixed[rows] = a[random.permutation(rows)]
        answers["chances of the route exchanged within destinations"] = constant.joined(mixed, R, e)
        # Reason 1: the route fitted again without a group of columns, starting at the full solution. The two questions keep all columns.
        group, short = group_of_columns(names), np.array([n.split("__", 1)[1] for n in names])
        diagnosis, number = np.char.startswith(short.astype(str), "diag_"), np.char.startswith(names.astype(str), "standardscaler")
        for title, gone in {"recording": group == "recording", "all medical": group == "medical", "diagnoses": diagnosis, "numbers": number, "other medical": (group == "medical") & ~diagnosis & ~number,
                            "payer": np.char.startswith(short.astype(str), "payer_code"), "admission type and source": np.char.startswith(short.astype(str), "admission_")}.items():
            some = F[:, np.flatnonzero(~gone)]
            v = m["route"]["v"]
            fitted = fit_general(sp.csr_matrix(Z @ some), Z, Z, code, Ca, Cr, Ce, start=np.concatenate([v[:k][~gone], v[k:]]))
            answers[f"route without {title}"] = chances(fitted, sp.csr_matrix(H @ some), H, H)[0]
        # Reason 2: no route, but corrections shared by all patients not sent home, in both questions. The best freedom is read from this fold, which favours the rival.
        away, there_away = sp.diags((here != "home").astype(float)), sp.diags((there != "home").astype(float))
        tried = {}
        for r in (0.3, 1.0, 3.0):
            W, V = sp.hstack([Z, np.sqrt(r) * (away @ Z)], format="csr"), sp.hstack([H, np.sqrt(r) * (there_away @ H)], format="csr")
            tried[r] = (LogisticRegression(C=Cr, max_iter=5000).fit(W, back).predict_proba(V)[:, 1], LogisticRegression(C=Ce, max_iter=5000).fit(W[back], code[back] == 2).predict_proba(V)[:, 1])
        options = {(i, j): whole(tried[i][0], tried[j][1]) for i in tried for j in tried}
        best = max(options, key=lambda q: roc_auc_score(y == "<30", options[q][:, 2]))
        answers["no route, corrections shared by all not sent home"], found["best freedom of these corrections"] = options[best], best
        answers.update({n: s.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for n, s in saved.items()})
        found["average a, R, e by destination"] = {q: [float(v[there == q].mean()) for v in (a, R, e)] for q in np.unique(there)}
        found["spread of a inside destinations: 10%, 50%, 90%, 99%"] = {q: np.quantile(a[there == q], [0.1, 0.5, 0.9, 0.99]).tolist() for q in np.unique(there)}
        found["share of <30 patients expected to come by the route"] = float(a.sum() / f.class_scores[:, 2].sum())
        found["ranking"] = {n: constant.ranking(y, p) for n, p in answers.items()}
        for n, w in zip(names, F @ m["route"]["v"][:k]):
            weights.setdefault(n.split("__", 1)[1], []).append(float(w))
        chance.append(np.column_stack([a, R, e]))
        out[f"fold {f.number}"] = found
        for n, p in answers.items():
            pooled.setdefault(n, []).append(p)
    steady = {n: [float(np.mean(w)), min(w), max(w)] for n, w in weights.items() if len(w) == len(folds) and not n.startswith("discharge_")}
    order = sorted(steady, key=lambda n: steady[n][0])
    out["weights of the route in log-odds, without destination: average, lowest, highest fold"] = {n: steady[n] for n in [*order[::-1][:20], *order[:15]]}
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled, kinds, chance = {n: np.concatenate(p) for n, p in pooled.items()}, kind_of(X), np.concatenate(chance)
    # Are patients with a high chance really seen early, and who are they?
    a, p = chance[:, 0], pooled["route of all columns"]
    out["patients by chance of the route: rows, average chance, real shares of NO, >30, <30, <30 expected with route, without route"] = {f"{lo} to {hi}": [int(u.sum()), float(a[u].mean()), *(float((label[u] == c).mean()) for c in CLASSES),
        float(p[u, 2].mean()), float(pooled["no route"][u, 2].mean())] for lo, hi in ((0, 0.01), (0.01, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01)) for u in [(a >= lo) & (a < hi)] if u.any()}
    high = np.argsort(-a)[:1000]
    out["the 1,000 patients with the highest chance: share having the value, share among all not sent home"] = {c: {str(v): [float(s), float((X[c].astype(str).to_numpy()[kinds != "home"] == str(v)).mean())]
        for v, s in X[c].astype(str).iloc[high].value_counts(normalize=True).head(5).items()} for c in ("diag_1", "discharge_disposition_id", "payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "number_inpatient")}
    out["inside each destination: ROC-AUC <30, <30 against >30"] = {q: {n: [roc_auc_score(label[kinds == q] == "<30", v[kinds == q, 2]), pairs(label[kinds == q], v[kinds == q])["<30 against >30"]] for n, v in pooled.items()} for q in np.unique(kinds)}
    A, columns = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], table = compare_slopes(A, columns, kinds, real, pooled)
    out["effects that truly reverse"] = reversals(table, pooled)
    return out
