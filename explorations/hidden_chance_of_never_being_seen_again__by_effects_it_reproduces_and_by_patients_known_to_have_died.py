"""Returning needs two things: still being able to return, and falling ill again. Does that second hidden route make effects fade after a transfer?"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import readable, slopes

NAME = "hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died"
MOTIVATED_BY = """logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
after a transfer the effects of illness on whether patients return fade (strength of earlier visits 0.55 after a nursing facility, of diagnoses
0.49), while those of the way of recording hardly do (0.85). A planned route cannot do this, but its mirror image can: a patient who dies or is cared for
elsewhere is recorded as NO. If illness raises both the risk of a relapse and the risk of never being seen again, the two cancel where the second is
large. This keeps mixing as the explanation and is more specific than saying that destinations weaken effects."""
MODE = "FOCUS"
QUESTION = """Is P(return) = (1 - d) r, with d the chance of never being seen again and r the risk of a relapse, both logistic regressions without products, closer
to the data than one logistic regression, and does it reproduce the fading effects of earlier inpatient visits, number of diagnoses and age after a
transfer? Is d what its name says: trained only on patients who did not die and did not go to hospice, does it single out those who
really died? The explanation fails if the held-out log loss is not lower in every fold, if less than half of the difference of these three
effects from home is reproduced, or if d ranks the patients who died no better than the plain model's chance of NO does."""
MEMORY_GB = 4
USES = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
DIED, HOSPICE = ["11", "19", "20", "21"], ["13", "14"]
WEAK = 100.0


def fit_two(Z, back, C, seed=0, weights=0.05):
    """P(return) = sigmoid(e1) x sigmoid(e2), by maximum likelihood with an L2 penalty on both sets of weights."""
    Z = sp.csr_matrix(Z)
    Zt, (n, m), random = Z.T.tocsr(), Z.shape, np.random.default_rng(SEED + seed)
    start = np.concatenate([weights * random.normal(size=2 * m), [2.0, 0.0] if seed % 2 == 0 else [0.8, 0.8]])

    def loss(v):
        e1, e2 = Z @ v[:m] + v[-2], Z @ v[m:2 * m] + v[-1]
        a, b = expit(e1), expit(e2)
        p = a * b
        rest = np.maximum(1 - p, 1e-12)
        value = -np.where(back, log_expit(e1) + log_expit(e2), np.log(rest)).sum() + (v[:-2] @ v[:-2]) / (2 * C)
        g1, g2 = np.where(back, 1 - a, -p * (1 - a) / rest), np.where(back, 1 - b, -p * (1 - b) / rest)
        return value / n, np.concatenate([-(Zt @ g1) + v[:m] / C, -(Zt @ g2) + v[m:2 * m] / C, [-g1.sum(), -g2.sum()]]) / n
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    return {"v": done.x, "m": m, "loss": float(done.fun), "converged": bool(done.success)}


def two_parts(model, Z, age):
    """(staying within reach, falling ill). They are interchangeable in the likelihood, so the one that age lowers more is called staying within reach."""
    v, m = model["v"], model["m"]
    a, b, wa, wb = expit(Z @ v[:m] + v[-2]), expit(Z @ v[m:2 * m] + v[-1]), v[:m], v[m:2 * m]
    return (a, b, wa, wb) if wa @ age < wb @ age else (b, a, wb, wa)


def binary(back, p):
    return float(-np.log(np.where(back, p, 1 - p) + 1e-15).mean())


def explore(X, y):
    label, kinds = y.to_numpy(), kind_of(X)
    back, code = label != "NO", X["discharge_disposition_id"]
    died, hospice = code.isin(DIED).to_numpy(), code.isin(HOSPICE).to_numpy()
    alive = ~(died | hospice)
    A, names = readable(X)
    places = np.column_stack([kinds == k for k in list(KINDS)[1:]]).astype(float)
    few = np.column_stack([A, places])
    age_few = np.zeros(few.shape[1])
    age_few[names.index("age")] = 1
    held_out, out = {}, {"folds": {}, "rows: died, hospice": [int(died.sum()), int(hospice.sum())], "share returning: died, hospice": [float(back[died].mean()), float(back[hospice].mean())]}
    saved = {n: load(u).loc[X.index] for n, u in zip(("one strength per destination", "corrections per destination"), USES)}
    for n, s in saved.items():
        held_out[n] = 1 - s["score NO"].to_numpy(float)
    parts = {}
    for number, (train, held) in enumerate(outer_folds(X, y), 1):
        found, use = {}, train[alive[train]]       # nobody who died or went to hospice is trained on

        def keep(name, p):
            held_out.setdefault(name, np.zeros(len(X)))[held] = p
        keep("few columns: one logistic regression", LogisticRegression(C=WEAK, max_iter=5000).fit(few[use], back[use]).predict_proba(few[held])[:, 1])
        tries = [fit_two(few[use], back[use], WEAK, seed=s) for s in range(5)]
        best = min(tries, key=lambda t: t["loss"])
        a, b, wa, wb = two_parts(best, few[held], age_few)
        keep("few columns: two hidden parts", a * b)
        found["few columns: training loss from 5 starts"] = [[t["loss"], t["converged"]] for t in tries]
        found["few columns: weights on staying within reach, on falling ill"] = {c: [float(wa[j]), float(wb[j])] for j, c in enumerate(names)}
        found["few columns: weights of destinations"] = {k: [float(wa[A.shape[1] + j]), float(wb[A.shape[1] + j])] for j, k in enumerate(list(KINDS)[1:])}

        columns = make_columns(X)
        Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[use])), sp.csr_matrix(columns.transform(X.iloc[held]))
        middle = columns.get_feature_names_out()
        ages = np.array([float(n.split("[")[1].split("-")[0]) / 100 if "__age_[" in n else 0.0 for n in middle])
        plain = {C: LogisticRegression(C=C, max_iter=5000).fit(Z, back[use]) for C in (0.03, 0.1)}
        for C in plain:
            keep(f"all columns: one logistic regression, C {C}", plain[C].predict_proba(H)[:, 1])
        for C in (0.03, 0.1, 0.3):
            tries = [fit_two(Z, back[use], C, seed=s) for s in ((0, 1) if C == 0.1 else (0,))]
            best = min(tries, key=lambda t: t["loss"])
            if C == 0.1:
                found["all columns: training loss from 2 starts"] = [[t["loss"], t["converged"]] for t in tries]
                chosen = best
            a, b, _, _ = two_parts(best, H, ages)
            keep(f"all columns: two hidden parts, C {C}", a * b)
            if C == 0.1:
                for n, p in (("reach", a), ("ill", b)):
                    parts.setdefault(n, np.zeros(len(X)))[held] = p

        # Is it death? Everybody is described as if sent home, so that the place itself gives nothing away.
        as_home = X.iloc[held].copy()
        as_home["discharge_disposition_id"] = "1"
        J, f = sp.csr_matrix(columns.transform(as_home)), few[held].copy()
        f[:, A.shape[1]:] = 0
        a, b, _, _ = two_parts(chosen, J, ages)
        x, z, _, _ = two_parts(min([fit_two(few[use], back[use], WEAK, seed=s) for s in range(2)], key=lambda t: t["loss"]), f, age_few)
        no = 1 - plain[0.1].predict_proba(J)[:, 1]
        real_death = LogisticRegression(C=0.03, max_iter=5000).fit(sp.csr_matrix(columns.transform(X.iloc[train].assign(discharge_disposition_id="1"))), died[train] | hospice[train]).predict_proba(J)[:, 1]
        found["ROC-AUC for patients who really died, or went to hospice"] = {
            n: [roc_auc_score(t[held], s) for t in (died, hospice)] for n, s in {
                "chance of never being seen again, all columns": 1 - a, "risk of falling ill, all columns": b, "chance of NO of one logistic regression": no,
                "chance of never being seen again, few columns": 1 - x, "risk of falling ill, few columns": z, "age alone": as_home["age"].str.extract(r"(\d+)")[0].astype(float).to_numpy(),
                "a model trained to predict death or hospice": real_death}.items()}
        out["folds"][f"fold {number}"] = found

    part = np.zeros(len(X), int)
    for k, (_, held) in enumerate(outer_folds(X, y)):
        part[held] = k
    out["log loss of whether, patients who neither died nor went to hospice: average, folds"] = {
        n: [float(np.mean(v)), v] for n, v in {n: [binary(back[alive & (part == k)], p[alive & (part == k)]) for k in range(5)] for n, p in held_out.items()}.items()}
    places_ = [k for k in KINDS if k != "died, hospice, unknown or other"]
    out["log loss of whether by destination"] = {k: {n: binary(back[kinds == k], p[kinds == k]) for n, p in held_out.items()} for k in places_}
    out["staying within reach, falling ill, by destination"] = {k: [float(parts[n][kinds == k].mean()) for n in ("reach", "ill")] for k in places_}

    # Slopes for whether inside each destination, as in the earlier explorations.
    def whether(p):
        three = np.column_stack([1 - p, p / 2, p / 2])
        return {k: slopes(A[kinds == k], three[kinds == k])["whether"] for k in places_}
    data = whether(back.astype(float))
    d, e = np.array([data[k][0] for k in places_]), np.array([data[k][1] for k in places_])
    out["slopes for whether: home, home with care, nursing facility, rehabilitation, other hospital"] = {c: {"data": d[:, j].tolist(), "error": e[:, j].tolist()} for j, c in enumerate(names)}
    out["slopes reproduced"] = {}
    J = len(names)
    for n, p in held_out.items():
        own = whether(np.clip(p, 1e-6, 1 - 1e-6))
        o = np.array([own[k][0] for k in places_])
        for j, c in enumerate(names):
            out["slopes for whether: home, home with care, nursing facility, rehabilitation, other hospital"][c][n] = o[:, j].tolist()
        dd, oo, ww = (d[1:] - d[0])[:, :J], (o[1:] - o[0])[:, :J], (1 / (e[1:] ** 2 + e[0] ** 2))[:, :J]
        three = [names.index(c) for c in ("earlier inpatient visits (log)", "number of diagnoses", "age")]
        share = lambda i: float((ww * dd * oo)[:, i].sum() / (ww * dd ** 2)[:, i].sum())
        out["slopes reproduced"][n] = {"sum of squared distances in standard errors, 75 slopes": float((((d - o) / e) ** 2)[:, :J].sum()), "share of differences from home, all": share(list(range(J))),
                                       "share of differences from home, the three effects": share(three), **{names[i]: share([i]) for i in three}}
    return out
