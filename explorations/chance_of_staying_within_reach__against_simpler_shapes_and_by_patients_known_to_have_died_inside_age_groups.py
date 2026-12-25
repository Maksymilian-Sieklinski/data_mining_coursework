"""Is the hidden chance of staying within reach a property of patients, or only a name for a simpler bend in the chance of returning?"""
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

import experiments.logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as earlier
from common.folds import SEED, inner_splits, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import KINDS, kind_of, with_corrections

NAME = "chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups"
MOTIVATED_BY = """hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died: the hidden chance ranked patients who really died hardly better than
age alone (0.660 against 0.654), and in the experiment with the product the destination carried 38% of the gain. So the hidden part may be only a name for age, for a ceiling that depends on
the destination, or for a bend in the chance of returning. This decides what we may say about it, which matters more now than another model built on it."""
MODE = "FOCUS"
QUESTION = """Is 'staying within reach' more than a name for something simpler? It is only a name for a simpler shape if a ceiling for everybody, a ceiling for each destination, or a curve of
one score reaches 80% or more of the gain in held-out log loss of the product over one logistic regression. It is not a chance of dying or leaving if, inside groups of the same age,
it ranks patients who really died or went to hospice at ROC-AUC below 0.55, or no better than the chance of relapse does. It is not a stable property of a patient if two models trained on
different patients disagree about it (rank correlation below 0.7 among patients sent home). And if patients leave its reach during the follow-up, late returns are lost first, so a low chance must go
with an early return among those who do return; if they were gone from the start, it must not matter for when."""
MEMORY_GB = 4
DIED, HOSPICE = ["11", "19", "20", "21"], ["13", "14"]
CS = (0.03, 0.1)


def loss_of(target, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.log(np.where(target, p, 1 - p)).mean())


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def one_part(Z, t, C):
    return LogisticRegression(C=C, max_iter=5000).fit(Z, t)


def named_parts(model, H, ages):
    """(reach, relapse): the part that age lowers more is called reach, as before."""
    a, b = earlier.two_parts(model, H)
    v, m = model["v"], model["m"]
    return (a, b) if v[:m] @ ages < v[m:2 * m] @ ages else (b, a)


def inside_groups(groups, target, score):
    """ROC-AUC from pairs of patients of the same group only."""
    won = pairs = 0.0
    for g in np.unique(groups):
        use = groups == g
        k = target[use].sum() * (~target[use]).sum()
        if k:
            won, pairs = won + k * roc_auc_score(target[use], score[use]), pairs + k
    return float(won / pairs) if pairs else None


def slopes_with_errors(A, t):
    """Almost unpenalised logistic regression with standard errors; the columns of A are standardised first."""
    A = (A - A.mean(axis=0)) / (A.std(axis=0) + 1e-12)
    model = LogisticRegression(C=100, max_iter=5000).fit(A, t)
    q, D = model.predict_proba(A)[:, 1], np.column_stack([np.ones(len(A)), A])
    error = np.sqrt(np.diag(np.linalg.pinv((D * (q * (1 - q))[:, None]).T @ D)))[1:]
    return [[float(w), float(e)] for w, e in zip(model.coef_[0], error)]


def explore(X, y):
    label, kinds, code = y.to_numpy(), kind_of(X), X["discharge_disposition_id"]
    back, soon = label != "NO", label == "<30"
    died, hospice = code.isin(DIED).to_numpy(), code.isin(HOSPICE).to_numpy()
    alive, age = ~(died | hospice), X["age"].to_numpy()
    held_out, part, kept, out, world = {}, np.zeros(len(X), int), {}, {"folds": {}}, {}

    def keep(store, name, held, p):
        store.setdefault(name, np.zeros(len(X)))[held] = p

    for number, (train, held) in enumerate(outer_folds(X, y), 1):
        part[held] = number
        use, found = train[alive[train]], {}
        columns = make_columns(X)
        Z, H = sp.csr_matrix(columns.fit_transform(X.iloc[use])), sp.csr_matrix(columns.transform(X.iloc[held]))
        names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
        ages = np.array([float(n.split("[")[1].split("-")[0]) / 100 if n.startswith("age_[") else 0.0 for n in names])
        t, products = back[use], {}
        only = {"ceiling for everybody": (), "ceiling for each destination": ("discharge_",),
                "ceiling by destination and way of recording": ("discharge_", "payer_", "medical_specialty", "admission_")}
        for C in CS:
            plain = one_part(Z, t, C)
            keep(held_out, f"one part, C {C}", held, plain.predict_proba(H)[:, 1])
            s, h = plain.decision_function(Z), plain.decision_function(H)
            curve = LogisticRegression(C=1000, max_iter=5000).fit(np.column_stack([s, s ** 2, s ** 3]), t)
            keep(held_out, f"curve of one score, C {C}", held, curve.predict_proba(np.column_stack([h, h ** 2, h ** 3]))[:, 1])
            for n, start in only.items():
                m = earlier.fit_reduced(Z, t, C, np.array([n_.startswith(start) if start else False for n_ in names], float))
                keep(held_out, f"{n}, C {C}", held, earlier.product(m, H))
            products[C] = earlier.fit_product(Z, t, C)
            keep(held_out, f"product, C {C}", held, earlier.product(products[C], H))
            nets = [MLPClassifier((2,), activation="logistic", solver="lbfgs", alpha=1 / C, max_iter=3000, max_fun=20000, random_state=SEED + s).fit(Z, t) for s in range(3)]
            best = min(nets, key=lambda n: n.loss_)
            keep(held_out, f"network with 2 hidden units, C {C}", held, best.predict_proba(H)[:, 1])
            found[f"network with 2 hidden units, C {C}: training loss of 3 starts, weights of the units, level"] = [[float(n.loss_) for n in nets], best.coefs_[1].ravel().tolist(), float(best.intercepts_[1][0])]

        # Everybody described as sent home, so that the destination does not give away who died.
        J = sp.csr_matrix(columns.transform(X.iloc[held].assign(discharge_disposition_id="1")))
        for n, p in zip(("reach", "relapse"), named_parts(products[0.1], J, ages)):
            keep(kept, f"{n}, as if home", held, p)
        for n, p in zip(("reach", "relapse"), named_parts(products[0.1], H, ages)):
            keep(kept, n, held, p)
        keep(kept, "one part, as if home", held, one_part(Z, t, 0.1).predict_proba(J)[:, 1])
        keep(kept, "when", held, one_part(Z[t], soon[use][t], 0.03).predict_proba(H)[:, 1])

        # Two models trained on different patients.
        halves = [half for _, half in inner_splits(X.iloc[use], y.iloc[use], 2)]
        pair = [named_parts(earlier.fit_product(Z[h], t[h], 0.1), H, ages) for h in halves]
        single = [one_part(Z[h], t[h], 0.1).predict_proba(H)[:, 1] for h in halves]
        groups = {"home": kinds[held] == "home", "nursing facility": kinds[held] == "nursing facility"}
        found["rank correlation between halves: reach, relapse, their product, one part"] = {k: [float(spearmanr(a[g], b[g])[0]) for a, b in
            ((pair[0][0], pair[1][0]), (pair[0][1], pair[1][1]), (pair[0][0] * pair[0][1], pair[1][0] * pair[1][1]), single)] for k, g in groups.items()}

        # A world without hidden parts: labels drawn from one logistic regression with corrections by destination. Does the product win there too?
        W, V = with_corrections(Z, kinds[use], 0.1), with_corrections(H, kinds[held], 0.1)
        rich = one_part(W, t, 0.1)
        random = np.random.default_rng(SEED + number)
        t2, v2 = random.random(len(use)) < rich.predict_proba(W)[:, 1], random.random(len(held)) < rich.predict_proba(V)[:, 1]
        seen = alive[held]
        for w, (a, b) in {"real": (t, back[held]), "drawn without hidden parts": (t2, v2)}.items():
            p = {"one part": one_part(Z, a, 0.1).predict_proba(H)[:, 1], "corrections": one_part(W, a, 0.1).predict_proba(V)[:, 1], "product": earlier.product(earlier.fit_product(Z, a, 0.1), H)}
            world.setdefault(w, []).append({n: loss_of(b[seen], q[seen]) for n, q in p.items()})
        out["folds"][f"fold {number}"] = found

    fold = lambda p, extra=True: [loss_of(back[alive & (part == k) & extra], p[alive & (part == k) & extra]) for k in range(1, 6)]
    loss = {n: fold(p) for n, p in held_out.items()}
    out["log loss of whether, neither died nor hospice: average, folds"] = {n: [float(np.mean(v)), v] for n, v in loss.items()}
    base, full = (min(np.mean(loss[f"{n}, C {C}"]) for C in CS) for n in ("one part", "product"))
    out["share of the product's gain, each shape at its best C"] = {n: float((base - min(np.mean(loss[f"{n}, C {C}"]) for C in CS)) / (base - full))
        for n in ("curve of one score", *only, "network with 2 hidden units")}
    out["log loss of whether at home: average"] = {n: float(np.mean(fold(p, kinds == "home"))) for n, p in held_out.items()}
    out["worlds: log loss per fold"] = world
    out["worlds: average gain over one part of corrections, of the product"] = {w: [float(np.mean([r["one part"] - r[n] for r in v])) for n in ("corrections", "product")] for w, v in world.items()}

    number_of_diagnoses = np.minimum(X["number_diagnoses"].to_numpy(), 9)
    ranked = {"never seen again (1 - reach)": 1 - kept["reach, as if home"], "relapse": kept["relapse, as if home"], "chance of NO of one part": 1 - kept["one part, as if home"], "age alone": np.array([float(a[1:].split("-")[0]) for a in age])}
    out["ROC-AUC for real deaths, hospice: overall / same age / same age and number of diagnoses"] = {n: {w: [roc_auc_score(g[c], s[c]), inside_groups(age[c], g[c], s[c]),
        inside_groups(np.array([f"{a} {d}" for a, d in zip(age[c], number_of_diagnoses[c])]), g[c], s[c])] for w, g, c in (("died", died, ~hospice), ("hospice", hospice, ~died))} for n, s in ranked.items()}
    out["same age, per fold, died: never seen again, relapse"] = [[inside_groups(age[c], died[c], ranked[n][c]) for n in ("never seen again (1 - reach)", "relapse")] for c in (~hospice & (part == k) for k in range(1, 6))]
    out["same age, per fold, hospice: never seen again, relapse"] = [[inside_groups(age[c], hospice[c], ranked[n][c]) for n in ("never seen again (1 - reach)", "relapse")] for c in (~died & (part == k) for k in range(1, 6))]

    # Among those who returned: does a low chance of staying within reach go with an early return, beyond what the model of when already says?
    e = np.column_stack([logit(kept[n]) for n in ("reach", "relapse", "when")])
    out["early among returning, slopes per standard deviation and errors"] = {}
    for k in (*KINDS, "everybody"):
        g = back & alive & ((kinds == k) | (k == "everybody"))
        if g.sum() > 200 and len(np.unique(soon[g])) == 2:
            out["early among returning, slopes per standard deviation and errors"][k] = {"reach, relapse": slopes_with_errors(e[g][:, :2], soon[g]), "reach, relapse, model of when": slopes_with_errors(e[g], soon[g]), "rows": int(g.sum())}
    return out
