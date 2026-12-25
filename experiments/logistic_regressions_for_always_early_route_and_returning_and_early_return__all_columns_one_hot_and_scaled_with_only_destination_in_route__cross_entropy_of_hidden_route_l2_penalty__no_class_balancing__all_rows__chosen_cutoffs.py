"""Two separate questions (return? early?) plus a hidden route of returns that are always early, whose chance depends on the discharge destination only."""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, cross_entropy, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable
from verifications.two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions import chances, fit_general, free_scale, reversals

NAME = "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """two_hidden_routes_give_no_gain__by_controls_for_the_freed_planned_route_and_nested_selection: a route of returns that are always early raised ROC-AUC of <30 by 0.0070,
but its chance was 0.002 at home and 0.23 after rehabilitation, and freeing the penalty of the destination alone gave all of the gain. So one number per destination may be enough, and then the route
would not say which patient has planned care. This comes before adding the route to stronger models, because it decides what would be added."""
MODE = "BROAD"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the model with two separate questions on every fold, although the route holds nothing but the destination.
Why: (1) DILUTION. Among the returning patients of a destination, planned returns are mixed with relapses. A column that raises relapse adds relapses, most of them late, so it lowers the
share of early returns although it does nothing to the route or to how early a relapse is. A constant chance can therefore reverse an effect on when. (2) It must be a route of its own that adds patients to both
questions. A floor under the chance that a return is early (a constant per destination, blind to the risk of relapse) cannot do this.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if the reproduced share of reversed effects on when does not lose at least half of its rise over a = 0 once the risk of relapse
in the early share is replaced by its average in the destination. Reason 2 is wrong if the floor gives at least half of the gain in ROC-AUC of <30."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5]
MEMORY_GB = 6
QUESTION_C = [0.01, 0.03, 0.1]      # for the two questions, chosen without a route
ROUTE_C = [0.1, 1.0, 10.0]          # for the weights of the destination in the route


def only_destination(columns):
    """Matrix that keeps the columns of the discharge destination."""
    names = columns.get_feature_names_out()
    return sp.identity(len(names), format="csr")[:, [i for i, n in enumerate(names) if "discharge_disposition_id" in n]]


def everything_freed(columns):
    """All columns; numbers and destination almost unpenalised, as in the verification."""
    return sp.diags(free_scale(columns)).tocsr()


def binary_loss(target, p):
    return float(-np.log(np.where(target, p, 1 - p) + 1e-15).mean())


def one_split(X, code, train, held, route, route_C):
    """Held-out probabilities without a route for each C of each question; the route is tried later, at the winners."""
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    back, soon, whether, when = code[train] > 0, code[train] == 2, {}, {}
    for C in QUESTION_C:
        whether[C] = LogisticRegression(C=C, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
        when[C] = LogisticRegression(C=C, max_iter=3000).fit(Z[back], soon[back]).predict_proba(H)[:, 1]
    return whether, when, Z, H, route(columns), columns.get_feature_names_out()


def with_route(Z, H, pick, code, C, Cr, Ce, start=None):
    m = fit_general(sp.csr_matrix(Z @ pick), Z, Z, code, C, Cr, Ce, start=start)
    p, a = chances(m, sp.csr_matrix(H @ pick), H, H)
    return m, p, a


def starts(Z, pick, names, code, Cr, Ce):
    """Where the search begins. Two earlier versions of this script left the route at 0 although other starts reached a lower training loss:
    one used only "small", the other all starts but only at the strongest penalty, from where the weaker ones never left 0. Now the search goes from weak to strong penalty."""
    back, early, k = code > 0, code == 2, pick.shape[1]
    one, two = LogisticRegression(C=Cr, max_iter=3000).fit(Z, back), LogisticRegression(C=Ce, max_iter=3000).fit(Z[back], early[back])
    is_place = np.array(["discharge_disposition_id" in n for n in names])
    places = np.flatnonzero(is_place)
    D = Z[:, places]
    n = np.maximum(np.asarray(D.sum(axis=0)).ravel(), 1)
    came, soon = D.T @ back.astype(float) / n, D.T @ early.astype(float) / n
    largest = n.argmax()                                                       # home
    extra = np.clip(soon - came * soon[largest] / max(came[largest], 1e-9), 0.003, 0.5)      # early returns beyond the early share seen at home
    wanted = np.zeros(len(names))
    wanted[places] = np.log(extra / (1 - extra)) + 6
    square = np.maximum(np.asarray(pick.multiply(pick).sum(axis=0)).ravel(), 1e-12)
    common = [one.coef_[0], one.intercept_]
    return {"small": np.concatenate([np.zeros(k), [-3.0], *common, two.coef_[0], two.intercept_]),
            "middle": np.concatenate([np.zeros(k), [-1.5], *common, two.coef_[0], two.intercept_]),
            "excess of early returns per destination": np.concatenate([(pick.T @ wanted) / square, [-6.0], *common, np.where(is_place, 0.0, two.coef_[0]), two.intercept_])}


def best_start(Z, pick, names, code, C, Cr, Ce):
    """The fit with the lowest training loss of all starts, and the loss of each."""
    A = sp.csr_matrix(Z @ pick)
    fits = {n: fit_general(A, Z, Z, code, C, Cr, Ce, start=s) for n, s in starts(Z, pick, names, code, Cr, Ce).items()}
    return min(fits.values(), key=lambda m: m["loss"]), {n: m["loss"] for n, m in fits.items()}


def path(Z, H, pick, names, code, Cr, Ce, route_C):
    """From weak to strong penalty of the route: all starts at the first, then each fit starting at the last solution."""
    out, start = {}, best_start(Z, pick, names, code, route_C[-1], Cr, Ce)[0]["v"]
    for C in route_C[::-1]:
        m, out[C], _ = with_route(Z, H, pick, code, C, Cr, Ce, start)
        start = m["v"]
    return out


def fit_routes(X_train, y_train, route, route_C):
    code, y = np.array([CLASSES.index(v) for v in y_train]), y_train.to_numpy()
    back, splits = code > 0, inner_splits(X_train, y_train, 3)
    parts = [one_split(X_train, code, a, b, route, route_C) for a, b in splits]
    held = np.concatenate([b for _, b in splits])
    order = np.argsort(held)
    gather = lambda blocks: np.concatenate(blocks)[order]
    first = {C: gather([p[0][C] for p in parts]) for C in QUESTION_C}
    second = {C: gather([p[1][C] for p in parts]) for C in QUESTION_C}
    rows = held[order]
    loss1 = {C: binary_loss(back[rows], p) for C, p in first.items()}
    loss2 = {C: binary_loss((code == 2)[rows][back[rows]], p[back[rows]]) for C, p in second.items()}
    Cr, Ce = min(loss1, key=loss1.get), min(loss2, key=loss2.get)
    tables = {None: np.column_stack([1 - first[Cr], first[Cr] * (1 - second[Ce]), first[Cr] * second[Ce]])}
    paths = Parallel(n_jobs=2, backend="multiprocessing")(delayed(path)(p[2], p[3], p[4], p[5], code[a], Cr, Ce, route_C) for p, (a, _) in zip(parts, splits))
    tables.update({C: gather([q[C] for q in paths]) for C in route_C})
    tried = {C: {"log loss": cross_entropy(y[rows], p), "ROC-AUC <30": roc_auc_score(y[rows] == "<30", p[:, 2])} for C, p in tables.items()}
    C = min(route_C, key=lambda c: tried[c]["log loss"])     # the model always has a route; "None" is only shown
    factors, inner = choose_factors(y[rows], tables[C])
    columns = make_columns(X_train)
    Z = sp.csr_matrix(columns.fit_transform(X_train))
    pick = route(columns)
    m, losses = best_start(Z, pick, columns.get_feature_names_out(), code, route_C[-1], Cr, Ce)
    start = m["v"]
    for c in route_C[route_C.index(C):][::-1]:
        m = fit_general(sp.csr_matrix(Z @ pick), Z, Z, code, c, Cr, Ce, start=start)
        start = m["v"]
    return {"columns": columns, "pick": pick, "route": m, "chosen": {"C of the route": C, "C of returning": Cr, "C of early return": Ce}, "factors": factors, "inner urgency": inner, "training loss by start, at the weakest penalty": losses,
            "tried": {str(k): v for k, v in tried.items()}, "loss of returning": loss1, "loss of early return": loss2, "factors without route": choose_factors(y[rows], tables[None])[0]}


def fit(X_train, y_train):
    return fit_routes(X_train, y_train, only_destination, ROUTE_C)


def parts_of(model, X):
    """a (always early), R (relapse) and e (a relapse is early) for each patient."""
    H = sp.csr_matrix(model["columns"].transform(X))
    s = model["route"]["scores"](model["route"]["v"], [sp.csr_matrix(H @ model["pick"]), H, H, None])
    return [expit(v) for v in s[:3]]


def joined(a, R, e):
    return np.column_stack([(1 - a) * (1 - R), (1 - a) * R * (1 - e), a + (1 - a) * R * e])


def predict(model, X):
    p = joined(*parts_of(model, X))
    return choose(p, model["factors"]), p


def fit_floor(D, Z, early, C, Ce, places):
    """P(early | return) = g + (1 - g) e: g depends on the destination, e on all columns. Fitted on returning patients only."""
    D, Z, n, k = sp.csr_matrix(D), sp.csr_matrix(Z), len(early), D.shape[1]
    Dt, Zt = D.T.tocsr(), Z.T.tocsr()
    first = LogisticRegression(C=Ce, max_iter=3000).fit(Z, early)

    def loss(v):
        eg, ee = D @ v[:k] + v[k], Z @ v[k + 1:-1] + v[-1]
        g, e = expit(eg), expit(ee)
        s = np.maximum(g + (1 - g) * e, 1e-300)
        value = -np.where(early, np.log(s), log_expit(-eg) + log_expit(-ee)).sum() + v[:k] @ v[:k] / (2 * C) + v[k + 1:-1] @ v[k + 1:-1] / (2 * Ce)
        dg, de = np.where(early, g * (1 - g) * (1 - e) / s, -g), np.where(early, (1 - g) * e * (1 - e) / s, -e)
        return value / n, np.concatenate([-(Dt @ dg) + v[:k] / C, [-dg.sum()], -(Zt @ de) + v[k + 1:-1] / Ce, [-de.sum()]]) / n
    # Starts: a small floor, a middle one, and one where the destination explains the early share in the floor and not in e.
    n_d = np.maximum(np.asarray(D.sum(axis=0)).ravel(), 1)
    share = D.T @ early.astype(float) / n_d
    extra = np.clip((share - share[n_d.argmax()]) / (1 - share[n_d.argmax()]), 0.003, 0.5)
    is_place = np.zeros(Z.shape[1], bool)
    is_place[places] = True
    begins = [np.concatenate([np.zeros(k), [b], first.coef_[0], first.intercept_]) for b in (-3.0, -1.5)]
    begins.append(np.concatenate([np.log(extra / (1 - extra)) + 6, [-6.0], np.where(is_place, 0.0, first.coef_[0]), first.intercept_]))
    done = min((minimize(loss, b, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6}) for b in begins), key=lambda t: t.fun)
    v = done.x

    def early_share(D, Z):
        g, e = expit(D @ v[:k] + v[k]), expit(Z @ v[k + 1:-1] + v[-1])
        return g + (1 - g) * e, g
    return early_share, bool(done.success)


def ranking(y, p):
    return {"log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]), **pairs(y, p)}


def explain(folds):
    import pandas as pd
    out, pooled = {}, {}
    for f in folds:
        m, y, there = f.model, f.y_valid.to_numpy(), kind_of(f.X_valid)
        code, back0 = np.array([CLASSES.index(v) for v in f.y_train]), (f.y_train != "NO").to_numpy()
        Z, H = sp.csr_matrix(m["columns"].transform(f.X_train)), sp.csr_matrix(m["columns"].transform(f.X_valid))
        D, B = sp.csr_matrix(Z @ m["pick"]), sp.csr_matrix(H @ m["pick"])
        Ca, Cr, Ce = m["chosen"].values()
        a, R, e = parts_of(m, f.X_valid)
        found = {k: m[k] for k in ("chosen", "tried", "factors", "inner urgency", "loss of returning", "loss of early return", "training loss by start, at the weakest penalty")}
        found["converged"] = m["route"]["converged"]
        # Same penalties, no route.
        r0 = LogisticRegression(C=Cr, max_iter=3000).fit(Z, back0).predict_proba(H)[:, 1]
        e0 = LogisticRegression(C=Ce, max_iter=3000).fit(Z[back0], code[back0] == 2).predict_proba(H)[:, 1]
        whole = lambda r, s: np.column_stack([1 - r, r * (1 - s), r * s])
        answers = {"no route": whole(r0, e0), "route of destination only": f.class_scores}
        # Reason 1: whether as in the model, but the early share uses the average risk of relapse in the destination.
        mean_R = pd.Series(R).groupby(there).transform("mean").to_numpy()
        returns, share = a + (1 - a) * R, (a + (1 - a) * mean_R * e) / (a + (1 - a) * mean_R)
        answers["route, early share blind to the risk of relapse"] = whole(returns, share)
        # The other half of the mechanism: the early share varies with the risk of relapse only.
        mean_e = pd.Series(e).groupby(there).transform("mean").to_numpy()
        answers["route, how early a relapse is averaged per destination"] = whole(returns, (a + (1 - a) * R * mean_e) / returns)
        # Which question gains from the route?
        answers["whether from the route model, when without route"] = whole(returns, e0)
        answers["whether without route, when from the route model"] = whole(r0, (a + (1 - a) * R * e) / returns)
        # Reason 2: a floor under the early share, blind to the risk of relapse by construction, at the best of its penalties on this fold (favours the rival).
        found["floor: log loss, converged, average floor by destination"] = {}
        for C in ROUTE_C:
            share_of, ok = fit_floor(D[back0], Z[back0], code[back0] == 2, C, Ce, np.flatnonzero(["discharge_disposition_id" in n for n in m["columns"].get_feature_names_out()]))
            s, g = share_of(B, H)
            q = whole(r0, s)
            found["floor: log loss, converged, average floor by destination"][str(C)] = [cross_entropy(y, q), ok, {k: float(g[there == k].mean()) for k in np.unique(there)}]
            if "floor under the early share" not in answers or cross_entropy(y, q) < cross_entropy(y, answers["floor under the early share"]):
                answers["floor under the early share"] = q
        # Is the solution a poor local optimum? Two other starts.
        found["training loss: model, two other starts"] = [m["route"]["loss"], *(fit_general(D, Z, Z, code, Ca, Cr, Ce, seed=s)["loss"] for s in (1, 2))]
        # Added after the first run. A route with all columns (the verified model, C 0.03) finds its own solution; its destination weights and questions are another start.
        F, G = everything_freed(m["columns"]), m["pick"]
        A, K = sp.csr_matrix(Z @ F), sp.csr_matrix(H @ F)
        rich = fit_general(A, Z, Z, code, 0.03, Cr, Ce)
        answers["route of all columns, C 0.03"], a_rich = chances(rich, K, H, H)
        k = F.shape[1]
        other = fit_general(D, Z, Z, code, Ca, Cr, Ce, start=np.concatenate([G.T @ (F @ rich["v"][:k]), rich["v"][k:]]))
        found["training loss: started at the solution of a route of all columns"] = other["loss"]
        found["average a of a route of all columns, by destination"] = {q: float(a_rich[there == q].mean()) for q in np.unique(there)}
        found["average a, R, e by destination"] = {k: [float(v[there == k].mean()) for v in (a, R, e)] for k in np.unique(there)}
        codes = f.X_valid["discharge_disposition_id"].astype(str).to_numpy()
        found["a by destination code: a, rows"] = {k: [float(a[codes == k].mean()), int((codes == k).sum())] for k in np.unique(codes)}
        found["share of <30 patients expected to come by the route"] = float(a.sum() / f.class_scores[:, 2].sum())
        found["ranking"] = {n: ranking(y, p) for n, p in answers.items()}
        guess = lambda p, t: brief(y, choose(p, t))["urgency"]
        found["urgency without route, with route"] = [guess(answers["no route"], m["factors without route"]), guess(f.class_scores, m["factors"])]
        out[f"fold {f.number}"] = found
        for n, p in answers.items():
            pooled.setdefault(n, []).append(p)
    X, label = pd.concat([f.X_valid for f in folds]), np.concatenate([f.y_valid.to_numpy() for f in folds])
    pooled, kinds = {n: np.concatenate(p) for n, p in pooled.items()}, kind_of(X)
    out["inside each destination: ROC-AUC <30, <30 against >30"] = {k: {n: [roc_auc_score(label[kinds == k] == "<30", p[kinds == k, 2]), pairs(label[kinds == k], p[kinds == k])["<30 against >30"]]
        for n, p in pooled.items()} for k in np.unique(kinds)}
    A, names = readable(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    out["slopes reproduced"], table = compare_slopes(A, names, kinds, real, pooled)
    out["effects that truly reverse"] = reversals(table, pooled)
    out["slopes of the number of diagnoses and earlier inpatient visits"] = {q: {c: table[q][c] for c in ("number of diagnoses", "earlier inpatient visits (log)")} for q in table}
    return out
