"""Does a planned route help when it is ADDED to the two separate questions (and to the product model) instead of replacing part of them?"""
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    choose_factors, cross_entropy, fast_urgency, make_columns, pairs)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    ADMINISTRATIVE, positions, with_corrections)
from explorations.ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination import compare_slopes, readable

NAME = "two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions"
CONCLUSION = """Describing returns as a mixture of a planned next step of care (always early) and a relapse (early by chance) gives no gain in prediction and does
not explain why effects of columns reverse between discharge destinations.
WEAKNESS TESTED: the rejected model did not contain its rival. It forced the early share of relapses to follow from the risk of relapse through
one clock number, so it could lose for that reason although a planned route exists. Here
P(NO) = (1-a)(1-R), P(>30) = (1-a) R (1-e), P(<30) = a + (1-a) R e, where a (planned), R (relapse) and e (early relapse) each have their own weights. With a = 0
this is exactly two separate questions. R is one logistic regression, or the product of two ("reach"), the best known model of whether.
EXPECTED IF THE CONCLUSION IS WRONG (written before running): with some C of the planned route, ROC-AUC of <30 is at least 0.002 higher than with a = 0 at the same
other penalties, on average and with a rise on all 5 folds, or urgency is higher on all 5 folds; and the share of the differences from home that is reproduced for
when rises by at least 0.15 (corrections reach about 0.5 to 0.6, a = 0 about 0.10).
EXPECTED IF IT IS RIGHT: changes in ROC-AUC below 0.002 with folds that disagree, and a rise of that share below 0.15.
SECOND TEST, placement: corrections of administrative columns by destination are given to the planned route only, or to the early relapse only (then a = 0).
If the changing effects come from a planned route, the first should be at least as good in log loss on all folds. If worse, that is evidence against it.
The best C is read from the validation folds here. That favours the idea, so a failure is strong and a success would need a nested check."""
USES = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 8


def general_logs(ea, er, ee, ed):
    """Log probabilities of the 3 classes and derivatives by the 4 linear scores. ed = None: no reach part."""
    a, r, e = expit(ea), expit(er), expit(ee)
    d = np.ones_like(r) if ed is None else expit(ed)
    lR = log_expit(er) + (0 if ed is None else log_expit(ed))
    R = r * d
    rest, S = np.maximum(1 - R, 1e-300), np.maximum(a + (1 - a) * R * e, 1e-300)
    la = log_expit(-ea)
    logs = np.column_stack([la + np.log(rest), la + lR + log_expit(-ee), np.log(S)])
    zero, k = np.zeros_like(a), (1 - a) * R * e / S
    return logs, [(-a, -a, a * (1 - a) * (1 - R * e) / S), (-R * (1 - r) / rest, 1 - r, k * (1 - r)),
                  (zero, -e, k * (1 - e)), (-R * (1 - d) / rest, 1 - d, k * (1 - d))]


def fit_general(Za, Z, Ze, code, Ca, Cr, Ce, reach=False, seed=0, start=None):
    """Maximum likelihood, one L2 penalty per part, free biases. Ca = None: no planned route."""
    parts = [(None if Ca is None else sp.csr_matrix(Za), Ca), (sp.csr_matrix(Z), Cr), (sp.csr_matrix(Ze), Ce), (sp.csr_matrix(Z) if reach else None, Cr)]
    n, sizes = len(code), [0 if M is None else M.shape[1] + 1 for M, _ in parts]
    at, T = np.concatenate([[0], np.cumsum(sizes)]), [None if M is None else M.T.tocsr() for M, _ in parts]
    pick = [code == 0, code == 1, code == 2]

    def scores(v, mats):
        return [None if M is None else M @ v[at[i]:at[i + 1] - 1] + v[at[i + 1] - 1] for i, M in enumerate(mats)]

    def loss(v):
        s = scores(v, [M for M, _ in parts])
        logs, d = general_logs(np.full(n, -800.0) if s[0] is None else s[0], s[1], s[2], s[3])
        value, grad = -logs[np.arange(n), code].sum(), np.zeros_like(v)
        for i, (M, C) in enumerate(parts):
            if M is not None:
                w, g = v[at[i]:at[i + 1] - 1], np.select(pick, d[i])
                value += w @ w / (2 * C)
                grad[at[i]:at[i + 1] - 1], grad[at[i + 1] - 1] = -(T[i] @ g) + w / C, -g.sum()
        return value / n, grad / n
    if start is None:
        random, back = np.random.default_rng(SEED + seed), code > 0
        start = np.zeros(at[-1])
        for i, (M, C) in enumerate(parts):
            if M is None:
                continue
            if i in (1, 2):
                rows = np.ones(n, bool) if i == 1 else back
                m = LogisticRegression(C=C, max_iter=3000).fit(M[rows], (back if i == 1 else code == 2)[rows])
                start[at[i]:at[i + 1]] = np.append(m.coef_[0], m.intercept_)
            else:
                start[at[i]:at[i + 1]] = np.append((0.05 if i == 3 or seed else 0.0) * random.normal(size=sizes[i] - 1), 2.0 if i == 3 else (-3.0 if seed == 0 else -1.5))
    done = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000, "maxcor": 20, "ftol": 1e-10, "gtol": 1e-6})
    return {"v": done.x, "loss": float(done.fun), "converged": bool(done.success), "scores": scores, "objective": loss}


def chances(m, Ha, H, He, reach=False, planned=True):
    s = m["scores"](m["v"], [sp.csr_matrix(Ha) if planned else None, sp.csr_matrix(H), sp.csr_matrix(He), sp.csr_matrix(H) if reach else None])
    return np.exp(general_logs(np.full(H.shape[0], -800.0) if s[0] is None else s[0], s[1], s[2], s[3])[0]), None if s[0] is None else expit(s[0])


def free_scale(columns):
    """Numbers and discharge destination almost unpenalised (penalty divided by 30), everything else as usual."""
    names = columns.get_feature_names_out()
    return np.array([np.sqrt(30) if n.startswith("standardscaler") or "discharge" in n else 1.0 for n in names])


def checked_gradient(objective, v):
    random = np.random.default_rng(SEED)
    worst = 0.0
    for _ in range(5):
        u = random.normal(size=len(v)); u /= np.linalg.norm(u)
        point = v + 0.02 * random.normal(size=len(v))
        numeric = (objective(point + 1e-5 * u)[0] - objective(point - 1e-5 * u)[0]) / 2e-5
        exact = objective(point)[1] @ u
        worst = max(worst, abs(numeric - exact) / (abs(numeric) + 1e-9))
    return worst


def reversals(table, titles):
    """Only column x destination cells whose slope in the data has the opposite sign from home and differs from it by over 2 standard errors."""
    out = {}
    for q in ("whether", "when"):
        cells = []
        for c, t in table[q].items():
            for j in range(1, 6):
                gap, var = t["data"][j] - t["data"][0], t["error"][j] ** 2 + t["error"][0] ** 2
                if t["data"][j] * t["data"][0] < 0 and gap ** 2 > 4 * var:
                    cells.append((c, j, gap, 1 / var))
        out[q] = {"cells (column, destination number, difference from home)": [[c, j, float(g)] for c, j, g, _ in cells]}
        for n in titles:
            own = [table[q][c][n][j] - table[q][c][n][0] for c, j, _, _ in cells]
            out[q][n] = float(sum(w * g * o for (_, _, g, w), o in zip(cells, own)) / max(sum(w * g * g for _, _, g, w in cells), 1e-12))
    return out


def judge(label, code, fold, held_out, base_of):
    """Scores per fold. Class factors for a fold come from the held-out predictions of the other four."""
    table = {}
    for n, p in held_out.items():
        rows = {"log loss": [], "ROC-AUC <30": [], "<30 against >30": [], "urgency": []}
        for k in np.unique(fold):
            h, o = fold == k, fold != k
            rows["log loss"].append(cross_entropy(label[h], p[h]))
            rows["ROC-AUC <30"].append(float(roc_auc_score(label[h] == "<30", p[h, 2])))
            rows["<30 against >30"].append(float(pairs(label[h], p[h])["<30 against >30"]))
            rows["urgency"].append(float(fast_urgency(code[h], p[h], choose_factors(label[o], p[o])[0])))
        table[n] = rows
    return {n: {s: {"average": float(np.mean(v)), "minus " + base_of(n): float(np.mean(np.subtract(v, table[base_of(n)][s]))),
                    "minus, by fold": np.subtract(v, table[base_of(n)][s]).round(5).tolist()} for s, v in t.items()} for n, t in table.items()}


SETTINGS = [  # title, Ca, reach, planned columns, columns of early relapse, comparison
    ("two questions, a = 0", None, False, "plain", "plain"), *((f"two questions, planned C {C}", C, False, "plain", "plain") for C in (0.01, 0.03, 0.1, 0.3)),
    ("two questions, planned C 0.03 with free numbers and destination", 0.03, False, "free", "plain"),
    ("product, a = 0", None, True, "plain", "plain"), *((f"product, planned C {C}", C, True, "plain", "plain") for C in (0.03, 0.1)),
    ("product, planned C 0.03 with free numbers and destination", 0.03, True, "free", "plain"),
    ("corrections in early relapse, a = 0", None, False, "plain", "corrected"), ("corrections in planned route only", 0.03, False, "corrected", "plain")]


def base_of(n):
    return "product, a = 0" if n.startswith("product") else "two questions, a = 0"


def one_fold(X, code, kinds, train, held, number):
    columns = make_columns(X)
    Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[held]))
    scale, places = sp.diags(free_scale(columns)), positions(columns, wanted=ADMINISTRATIVE)
    A = {"plain": Z, "free": sp.csr_matrix(Z @ scale), "corrected": sp.csr_matrix(with_corrections(Z, kinds[train], 3.0, places))}
    B = {"plain": H, "free": sp.csr_matrix(H @ scale), "corrected": sp.csr_matrix(with_corrections(H, kinds[held], 3.0, places))}
    p, notes = {}, {}
    for title, Ca, reach, za, ze in SETTINGS:
        m = fit_general(A[za], Z, A[ze], code[train], Ca, 0.1 if reach else 0.03, 0.03, reach)
        p[title], a = chances(m, B[za], H, B[ze], reach, Ca is not None)
        notes[title] = {"loss": m["loss"], "converged": m["converged"]}
        if a is not None:
            notes[title]["average a by destination"] = {k: float(a[kinds[held] == k].mean()) for k in np.unique(kinds)}
            notes[title]["share of expected early returns that are planned"] = float(a.sum() / p[title][:, 2].sum())
        if title in ("two questions, planned C 0.1", "product, planned C 0.1"):
            notes[title]["relative error of the gradient"] = checked_gradient(m["objective"], m["v"])
            if number <= 2:
                notes[title]["training loss from two other starts"] = [fit_general(A[za], Z, A[ze], code[train], Ca, 0.1 if reach else 0.03, 0.03, reach, seed=s)["loss"] for s in (1, 2)]
    return held, p, notes


def verify(X, y):
    label, kinds = y.to_numpy(), kind_of(X)
    real = np.column_stack([label == c for c in CLASSES]).astype(float)
    code, fold = real.argmax(axis=1), np.zeros(len(X), int)
    done = Parallel(n_jobs=2, backend="multiprocessing")(delayed(one_fold)(X, code, kinds, tr, te, k) for k, (tr, te) in enumerate(outer_folds(X, y), 1))
    held_out, out = {}, {"fits": {}}
    for k, (held, p, notes) in enumerate(done):
        fold[held], out["fits"][f"fold {k + 1}"] = k, notes
        for n, v in p.items():
            held_out.setdefault(n, np.zeros((len(X), 3)))[held] = v
    out["scores"] = judge(label, code, fold, held_out, base_of)
    show = {n: held_out[n] for n in held_out if n not in ("two questions, planned C 0.01", "product, planned C 0.03")}
    saved = load(USES[0])
    show["saved: corrections in both questions"] = saved.reindex(X.index)[[f"score {c}" for c in CLASSES]].to_numpy(float) if len(saved) >= len(X) else held_out["two questions, a = 0"]
    A, names = readable(X)
    out["slopes reproduced"], table = compare_slopes(A, names, kinds, real, show)
    out["cells that truly reverse"] = reversals(table, show)
    out["slopes"] = {q: {c: table[q][c] for c in ("earlier inpatient visits (log)", "number of diagnoses", "payer not recorded")} for q in table}
    return out
