"""Four short stories of how returns become early, each written as a likelihood of the three classes and fitted without any products."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from explorations.effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination import describe, diagnosis_group
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    cross_entropy, in_order, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    KINDS, kind_of, with_corrections)

NAME = "ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination"
MOTIVATED_BY = """The effect of columns on when patients return differs between destinations (effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination),
and the early share is U-shaped in the risk of returning. The proposed two routes with a constant early share q of relapses imply
odds(early : late) = q/(1-q) + odds(a) / (r (1-q)). The slope for when is then (share of the excess) x (w_a - (1-r) w_r): it grows where the
planned route is large, but keeps its sign. That fits the number of diagnoses (0.00 home, -0.14 nursing facility, -0.20 rehabilitation) and
contradicts earlier inpatient visits (0.24, 0.07, 0.05). Before spending an experiment on this one story it is compared with its rivals."""
MODE = "BROAD"
QUESTION = """Which story of early returns fits unseen patients best, and which one reproduces the slopes inside each destination without any products?
(1) Two routes, a constant share q of relapses is early. (2) No relapse is early (q = 0). (3) A clock without a planned route: the relapse risk is a
rate, so a patient with a higher risk also returns sooner; one number c says how much of the follow-up passes in 30 days. (4) Planned route plus
clock. References: softmax, two separate questions, and corrections per destination. Expected: (1) reproduces the number of diagnoses but not
earlier inpatient visits, (4) reproduces both. Is q determined by the data at all: is it the same from 5 starts and in 5 folds, is the
likelihood worse at other values, and does it come back when labels are simulated with a known q or without any routes?"""
MEMORY_GB = 5
C_ALL = 0.03    # best or close to best inner log loss for both questions in the earlier two-question experiment


def log_probabilities(ea, er, t, story):
    """Log of P(NO), P(>30), P(<30), and the derivatives by the two linear scores and by t = logit of q or of c.
    story: "constant" (share q), "none" (q = 0), "clock" (rate), "clock only" (no planned route)."""
    a, r, la, lr = expit(ea), expit(er), log_expit(-ea), log_expit(-er)    # la, lr: log(1-a), log(1-r)
    if story == "clock only":
        a, la = np.zeros_like(ea), np.zeros_like(ea)
    no = la + lr
    if story in ("constant", "none"):
        q = expit(t) if story == "constant" else 0.0
        late = la + log_expit(er) + np.log1p(-q)
        soon = np.maximum(a + (1 - a) * r * q, 1e-300)
        d = {"late": (-a, 1 - r, np.full_like(a, -q)),
             "soon": (a * (1 - a) * (1 - r * q) / soon, (1 - a) * q * r * (1 - r) / soon, (1 - a) * r * q * (1 - q) / soon)}
    else:
        c, g = expit(t), -lr                        # g: total rate of relapse during the follow-up
        u = np.exp(-c * g)                          # no relapse within 30 days
        gap = np.maximum(np.exp(-g) * np.expm1((1 - c) * g), 1e-300)
        late = la + np.log(gap)
        soon = np.maximum(a - (1 - a) * np.expm1(-c * g), 1e-300)
        d = {"late": (-a, r * (np.exp(-g) - c * u) / gap, -g * u * c * (1 - c) / gap),
             "soon": (a * (1 - a) * u / soon, (1 - a) * u * c * r / soon, (1 - a) * u * g * c * (1 - c) / soon)}
    d["no"] = (-a, -r, np.zeros_like(a))
    return np.column_stack([no, late, np.log(soon)]), d


def fit_story(Z, y, story, Ca=C_ALL, Cr=C_ALL, start=None, fixed=None, seed=SEED, max_iter=1500):
    """Maximum likelihood with an L2 penalty by gradient descent with curvature (L-BFGS). Bias terms and q or c are not penalised."""
    Z = sp.csr_matrix(Z)
    Zt, n, m = Z.T.tocsr(), Z.shape[0], Z.shape[1]
    real = np.array([CLASSES.index(v) for v in y]) if not np.issubdtype(np.asarray(y).dtype, np.integer) else np.asarray(y)
    pick = [real == 0, real == 1, real == 2]
    if start is None:
        random = np.random.default_rng(seed)
        q0 = (0.2, 0.05, 0.1, 0.3, 0.45)[seed % 5]
        start = np.concatenate([0.02 * random.normal(size=2 * m) * (seed > 0), [-3.0 if seed % 2 == 0 else -1.5, -0.3, np.log(q0 / (1 - q0))]])
    start = np.array(start, float)
    if fixed is not None:
        start[-1] = np.log(fixed / (1 - fixed))

    def loss(v):
        wa, wr, ba, br, t = v[:m], v[m:2 * m], v[-3], v[-2], v[-1]
        logs, d = log_probabilities(Z @ wa + ba, Z @ wr + br, t, story)
        g = [np.select(pick, [d["no"][k], d["late"][k], d["soon"][k]]) for k in range(3)]
        value = -logs[np.arange(n), real].sum() + (wa @ wa) / (2 * Ca) + (wr @ wr) / (2 * Cr)
        move = fixed is None and story != "none"
        grad = np.concatenate([-(Zt @ g[0]) + wa / Ca, -(Zt @ g[1]) + wr / Cr, [-g[0].sum(), -g[1].sum(), -g[2].sum() if move else 0.0]])
        return value / n, grad / n
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxfun": 2 * max_iter, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    return {"v": done.x, "m": m, "story": story, "loss": float(done.fun), "steps": int(done.nit), "converged": bool(done.success), "q or c": 0.0 if story == "none" else float(expit(done.x[-1]))}


def routes(model, Z):
    v, m = model["v"], model["m"]
    return expit(Z @ v[:m] + v[-3]), expit(Z @ v[m:2 * m] + v[-2])


def story_probabilities(model, Z):
    v, m = model["v"], model["m"]
    return np.exp(log_probabilities(Z @ v[:m] + v[-3], Z @ v[m:2 * m] + v[-2], v[-1], model["story"])[0])


def slopes(A, p):
    """Almost unpenalised logistic regressions on expected or real outcomes `p` (rows x 3), for whether and for when."""
    out, D = {}, np.column_stack([np.ones(len(A)), A])
    for name, no, yes in (("whether", p[:, 0], p[:, 1] + p[:, 2]), ("when", p[:, 1], p[:, 2])):
        w, t = np.concatenate([no, yes]), np.repeat([0, 1], len(A))
        keep = w > 0
        model = LogisticRegression(C=100, max_iter=5000).fit(np.vstack([A, A])[keep], t[keep], sample_weight=w[keep])
        q = model.predict_proba(A)[:, 1]
        H = (D * ((no + yes) * q * (1 - q))[:, None]).T @ D + np.diag([0] + [0.01] * A.shape[1])
        out[name] = (model.coef_[0], np.sqrt(np.diag(np.linalg.inv(H)))[1:])
    return out


def readable(X):
    """The readable columns and first-diagnosis groups that the earlier exploration held fixed."""
    import pandas as pd
    D = describe(X)
    groups = pd.get_dummies(X["diag_1"].map(diagnosis_group).reset_index(drop=True)).astype(float)
    groups = groups.loc[:, groups.sum() >= min(1500, len(X) // 60)].drop(columns=["other"], errors="ignore")
    return np.column_stack([D, groups]), list(D)


def compare_slopes(A, names, kinds, real, models):
    """Per destination and column: slope in the data, slope each model implies, and the distance in standard errors."""
    k_names, table, z = list(KINDS), {}, {}
    data = {k: slopes(A[kinds == k], real[kinds == k]) for k in k_names}
    for q in ("whether", "when"):
        table[q] = {c: {"data": [data[k][q][0][j] for k in k_names], "error": [data[k][q][1][j] for k in k_names]} for j, c in enumerate(names)}
    for label, p in models.items():
        own = {k: slopes(A[kinds == k], p[kinds == k]) for k in k_names}
        for q in ("whether", "when"):
            d = np.array([data[k][q][0][:len(names)] for k in k_names])
            e = np.array([data[k][q][1][:len(names)] for k in k_names])
            o = np.array([own[k][q][0][:len(names)] for k in k_names])
            for j, c in enumerate(names):
                table[q][c][label] = o[:, j].tolist()
            # How much of the difference from home does the model reproduce? 1 = all of it, 0 = none.
            dd, oo, ww = d[1:] - d[0], o[1:] - o[0], 1 / (e[1:] ** 2 + e[0] ** 2)
            z.setdefault(q, {})[label] = {
                "sum of squared distances in standard errors, 15 columns x 6 kinds of destination = 90 slopes": float((((d - o) / e) ** 2).sum()),
                "by column": dict(zip(names, (((d - o) / e) ** 2).sum(axis=0).tolist())),
                "by destination": dict(zip(k_names, (((d - o) / e) ** 2).sum(axis=1).tolist())),
                "share of differences from home reproduced": float((ww * dd * oo).sum() / (ww * dd ** 2).sum()),
                "weighted correlation with differences from home": float((ww * dd * oo).sum() / np.sqrt((ww * dd ** 2).sum() * (ww * oo ** 2).sum()))}
    return z, table


def quality(y, p):
    return {"log loss": cross_entropy(y, p), "ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), **pairs(y, p)}


def explore(X, y):
    label = y.to_numpy()
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    code, kinds = real.argmax(axis=1), kind_of(X)
    held_out, out = {}, {"folds": {}}
    risk_parts = np.zeros((len(X), 4))
    for number, (train, held) in enumerate(outer_folds(X, y), 1):
        columns = make_columns(X)
        Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
        t, found = label[train], {}

        def keep(name, p):
            held_out.setdefault(name, np.zeros((len(X), 3)))[held] = p
            found[name] = quality(label[held], p)

        keep("softmax", in_order(LogisticRegression(C=C_ALL, max_iter=3000).fit(Z, t), H))
        back = t != "NO"
        one = LogisticRegression(C=C_ALL, max_iter=3000).fit(Z, back).predict_proba(H)[:, 1]
        two_model = LogisticRegression(C=C_ALL, max_iter=3000).fit(Z[back], t[back] == "<30")
        two = two_model.predict_proba(H)[:, 1]
        keep("two separate questions", np.column_stack([1 - one, one * (1 - two), one * two]))
        fixed = LogisticRegression(C=C_ALL, max_iter=3000).fit(with_corrections(Z, kinds[train], 0.1), t)
        keep("softmax with corrections per destination", in_order(fixed, with_corrections(H, kinds[held], 0.1)))
        fitted = {}
        for story, title in (("none", "planned route, no early relapse"), ("constant", "two routes, constant share"),
                             ("clock only", "clock without planned route"), ("clock", "planned route and clock")):
            model = fitted[story] = fit_story(Z, t, story)
            keep(title, story_probabilities(model, H))
            found[title].update({k: model[k] for k in ("q or c", "loss", "steps", "converged")})
        risk_parts[held, 0], risk_parts[held, 1] = routes(fitted["constant"], H)
        risk_parts[held, 2], risk_parts[held, 3] = routes(fitted["clock"], H)

        # Is q (or c) determined? Other starts, then other fixed values.
        for story in ("constant", "clock"):
            found[f"{story}: q or c and loss from other starts"] = [
                [again["q or c"], again["loss"], again["converged"]] for again in (fit_story(Z, t, story, seed=s) for s in ((1, 2, 3) if number < 3 else (1,)))]
            found[f"{story}: training loss and held-out log loss at fixed values"] = {}
            for q in (0.02, 0.05, 0.1, 0.15, 0.2, 0.25):
                at = fit_story(Z, t, story, start=fitted[story]["v"], fixed=q)
                found[f"{story}: training loss and held-out log loss at fixed values"][str(q)] = [at["loss"], cross_entropy(label[held], story_probabilities(at, H))]

        # Does the number come back when the truth is known? Labels drawn from a model, then fitted again.
        if number == 1:
            random = np.random.default_rng(SEED)
            p1, p2 = LogisticRegression(C=C_ALL, max_iter=3000).fit(Z, back).predict_proba(Z)[:, 1], two_model.predict_proba(Z)[:, 1]
            truths = {"two routes, constant share": story_probabilities(fitted["constant"], Z), "planned route and clock": story_probabilities(fitted["clock"], Z),
                      "two separate questions": np.column_stack([1 - p1, p1 * (1 - p2), p1 * p2])}
            found["labels simulated from a known model, then fitted"] = {}
            for title, p in truths.items():
                drawn = (random.random((len(p), 1)) > p.cumsum(axis=1)[:, :2]).sum(axis=1)
                again = {s: fit_story(Z, drawn, s) for s in ("constant", "clock")}
                found["labels simulated from a known model, then fitted"][title] = {s: {k: m[k] for k in ("q or c", "loss", "converged")} for s, m in again.items()}
        out["folds"][f"fold {number}"] = found

    titles = list(held_out)
    out["average over folds"] = {n: {k: float(np.mean([f[n][k] for f in out["folds"].values()])) for k in ("log loss", "ROC-AUC <30", "<30 against >30", "<30 against NO", ">30 against NO")} for n in titles}
    base = "two separate questions"
    out["log loss minus two separate questions, by fold"] = {n: [f[n]["log loss"] - f[base]["log loss"] for f in out["folds"].values()] for n in titles}
    out["log loss minus two separate questions, by destination"] = {}
    each = {n: -np.log(p[np.arange(len(p)), code] + 1e-15) for n, p in held_out.items()}
    for k in np.unique(kinds):
        out["log loss minus two separate questions, by destination"][k] = {n: float((each[n] - each[base])[kinds == k].mean()) for n in titles}

    A, names = readable(X)
    out["how well slopes are reproduced"], out["slopes by destination: home, home with care, nursing facility, rehabilitation, other hospital, died or hospice or unknown"] = compare_slopes(A, names, kinds, real, held_out)

    # The U-shape: real and expected early share among returning patients by tenth of the risk of returning.
    risk = 1 - held_out[base][:, 0]
    tenth = np.searchsorted(np.quantile(risk, np.arange(0.1, 1, 0.1)), risk)
    out["early share among returning, by tenth of the risk of returning"] = {
        "data": [float(real[tenth == d, 2].sum() / real[tenth == d, 1:].sum()) for d in range(10)],
        **{n: [float(p[tenth == d, 2].sum() / p[tenth == d, 1:].sum()) for d in range(10)] for n, p in held_out.items()}}
    out["average a and r (constant share), a and r (clock), by destination"] = {k: risk_parts[kinds == k].mean(axis=0).tolist() for k in np.unique(kinds)}
    return out
