"""The two-question model with corrections, plus the whole way of recording a visit as a clue to timing after a transfer."""
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    brief, choose, choose_factors, make_columns)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    flagged, kind_of, ranking, within_kinds)
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    ADMINISTRATIVE, with_corrections)
from experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import (
    binary_loss, chance, combine)
import experiments.logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as before

NAME = "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher on every fold than that of the same two-question model without the products.
Why: after a transfer, an empty payer field shifts returns to within 30 days without changing how many patients return, in 15 of 16 groups of
diagnoses. It says little about the patient, so it probably stands for a group of hospitals. No single column names a hospital, but the combination of payer,
specialty, admission type, admission source and unrecorded weight comes closer. This should help only with when, and only after a transfer.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if the same products for patients sent home gain half as much or more for <30
against >30 among returning patients sent home as they do among those transferred, if they help the question whether transferred patients return as much as when,
or if simply giving the single administrative columns more freedom gives half of the gain or more."""
COMPARE_TO = ["logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 5, 7]
MEMORY_GB = 4

TRANSFER = ["nursing facility", "rehabilitation", "other hospital"]
FREEDOM = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]    # of the products, as a share of C; 0 = no products


def records(columns, Z):
    """The one-hot administrative columns, with the original column each belongs to. Weight counts only as recorded or not."""
    names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
    keep = [(i, c) for i, n in enumerate(names) for c in [*ADMINISTRATIVE, "weight"] if n.startswith(c + "_") and (c != "weight" or n == "weight_?")]
    return Z[:, [i for i, _ in keep]].tocsc(), [c for _, c in keep]


def pairs_of(columns, Z, rows):
    """Pairs of values from two different administrative columns that at least 50 of the given rows have."""
    R, owner = records(columns, Z)
    together = np.asarray((R[np.flatnonzero(rows)].T @ R[np.flatnonzero(rows)]).todense())
    return [(i, j) for i in range(len(owner)) for j in range(i + 1, len(owner)) if owner[i] != owner[j] and together[i, j] >= 50]


def block(columns, Z, pairs, at, freedom):
    """Products of the chosen pairs, zero for patients outside `at`."""
    R, _ = records(columns, Z)
    P = R[:, [i for i, _ in pairs]].multiply(R[:, [j for _, j in pairs]])
    return sp.diags(at.astype(float) * np.sqrt(freedom)) @ sp.csr_matrix(P)


def with_products(A, columns, Z, pairs, at, freedom):
    return A if freedom == 0 or not pairs else sp.hstack([A, block(columns, Z, pairs, at, freedom)], format="csr")


def transferred(kinds):
    return np.isin(kinds, TRANSFER)


def fit(X_train, y_train):
    base = before.fit(X_train, y_train)    # the compared model: its choices for both questions stay as they are
    y, kinds, best = y_train.to_numpy(), kind_of(X_train), base["best"]
    back, soon, at = y != "NO", y == "<30", transferred(kinds)
    first, second = np.zeros(len(y)), {(C, r): np.zeros(len(y)) for r in FREEDOM for C in before.PENALTIES["when"]}
    for train, held in inner_splits(X_train, y_train, 3):
        columns = make_columns(X_train)
        Z, H = sp.csr_matrix(columns.fit_transform(X_train.iloc[train])), sp.csr_matrix(columns.transform(X_train.iloc[held]))
        o = best["whether"]
        first[held] = chance(before.train_one(columns, Z, kinds[train], back[train], o[:2], o[2]), before.add(columns, H, kinds[held], o[:2]))
        some = pairs_of(columns, Z, back[train] & at[train])
        A, B = (before.add(columns, M, kinds[i], best["when"][:2]) for M, i in ((Z, train), (H, held)))
        for r in FREEDOM:
            Q, W = with_products(A, columns, Z, some, at[train], r), with_products(B, columns, H, some, at[held], r)
            for C in before.PENALTIES["when"]:
                second[C, r][held] = chance(LogisticRegression(C=C, max_iter=3000).fit(Q[back[train]], soon[train][back[train]]), W)
    loss = {k: binary_loss(soon[back], p[back]) for k, p in second.items()}
    C, r = min(loss, key=loss.get)
    factors, score = choose_factors(y, combine(first, second[C, r]))
    columns = base["columns"]
    Z = sp.csr_matrix(columns.transform(X_train))
    pairs = pairs_of(columns, Z, back & at)
    A = with_products(before.add(columns, Z, kinds, best["when"][:2]), columns, Z, pairs, at, r)
    return {"base": base, "columns": columns, "pairs": pairs, "C": C, "freedom": r, "factors": factors, "inner urgency": score, "loss": loss,
            "when": LogisticRegression(C=C, max_iter=3000).fit(A[back], soon[back])}


def probabilities(model, X):
    columns, kinds, best = model["columns"], kind_of(X), model["base"]["best"]
    Z = sp.csr_matrix(columns.transform(X))
    A = with_products(before.add(columns, Z, kinds, best["when"][:2]), columns, Z, model["pairs"], transferred(kinds), model["freedom"])
    return combine(chance(model["base"]["models"]["whether"], before.add(columns, Z, kinds, best["whether"][:2])), chance(model["when"], A))


def predict(model, X):
    p = probabilities(model, X)
    return choose(p, model["factors"]), p


def explain(folds):
    saved, out = load(COMPARE_TO[0]), {}
    for f in folds:
        m, p, y, t = f.model, f.class_scores, f.y_valid.to_numpy(), f.y_train.to_numpy()
        kinds, there, columns, best = kind_of(f.X_train), kind_of(f.X_valid), m["columns"], m["base"]["best"]
        Z, V = sp.csr_matrix(columns.transform(f.X_train)), sp.csr_matrix(columns.transform(f.X_valid))
        back, soon, moved, moved_there = t != "NO", t == "<30", transferred(kinds), transferred(there)
        found = {"chosen C and freedom of the products": [m["C"], m["freedom"]], "products": len(m["pairs"]), "factors": m["factors"],
                 "option of when": str(best["when"]), "option of whether": str(best["whether"]), "tried": {str(k): v for k, v in m["loss"].items()}}
        old = saved.reindex(f.X_valid.index)[[f"score {c}" for c in CLASSES]].to_numpy()

        def measures(q):
            u, h = (y != "NO") & moved_there, (y != "NO") & (there == "home")
            when = q[:, 2] / (q[:, 1] + q[:, 2] + 1e-15)
            return {"ROC-AUC <30": roc_auc_score(y == "<30", q[:, 2]), "<30 against >30, returning, transferred": roc_auc_score(y[u] == "<30", when[u]),
                    "<30 against >30, returning, home": roc_auc_score(y[h] == "<30", when[h]),
                    "returning or not, transferred": roc_auc_score(y[moved_there] != "NO", 1 - q[moved_there, 0]), "<30 against >30, all": ranking(y, q)["<30 against >30"]}

        whether = 1 - old[:, 0]
        A, B = before.add(columns, Z, kinds, best["when"][:2]), before.add(columns, V, there, best["when"][:2])
        C = m["C"]

        def timing(Q, W):
            return combine(whether, chance(LogisticRegression(C=C, max_iter=3000).fit(Q[back], soon[back]), W))

        checks = {"compared model": measures(old), "this model": measures(p), "no products, C of this model": measures(timing(A, B))}
        for r in FREEDOM[1:]:    # how the gain depends on the freedom, whatever was chosen
            checks[f"products after transfer, freedom {r}"] = measures(timing(with_products(A, columns, Z, m["pairs"], moved, r), with_products(B, columns, V, m["pairs"], moved_there, r)))
        # Only after a transfer? The same kind of products for patients sent home, chosen from their own rows.
        home, home_there = kinds == "home", there == "home"
        some = pairs_of(columns, Z, back & home)
        for r in (0.3, 1.0, 3.0):
            checks[f"products after home, freedom {r}"] = measures(timing(with_products(A, columns, Z, some, home, r), with_products(B, columns, V, some, home_there, r)))
        # Only when? The same products in the question whether.
        o = best["whether"]
        for r in (0.3, 1.0, 3.0):
            Q = with_products(before.add(columns, Z, kinds, o[:2]), columns, Z, m["pairs"], moved, r)
            W = with_products(before.add(columns, V, there, o[:2]), columns, V, m["pairs"], moved_there, r)
            q = chance(LogisticRegression(C=o[2], max_iter=3000).fit(Q, back), W)
            checks[f"products after transfer in the question whether, freedom {r}"] = measures(combine(q, old[:, 2] / (old[:, 1] + old[:, 2] + 1e-15)))
        # Not products but more freedom for the single columns: the edge of the range searched by the compared model.
        for r in (10.0, 30.0):
            checks[f"no products, corrections with freedom {r}"] = measures(timing(before.add(columns, Z, kinds, (best["when"][0], r)), before.add(columns, V, there, (best["when"][0], r))))
        # Groups of similar records found without labels by k-means, after a transfer only.
        R, S = (np.asarray(records(columns, M)[0].todense()) for M in (Z, V))
        for k in (10, 30):
            groups = KMeans(min(k, len(R) // 50), n_init=5, random_state=SEED).fit(R)
            a, b = (sp.diags(w.astype(float)) @ sp.csr_matrix(np.eye(k)[groups.predict(M)]) for M, w in ((R, moved), (S, moved_there)))
            checks[f"{k} k-means groups of records after transfer"] = measures(timing(sp.hstack([A, a], format="csr"), sp.hstack([B, b], format="csr")))
        found["checks"] = checks
        found["within each destination"] = {k: {**v, "compared model": within_kinds(y, old, there)[k]["ROC-AUC <30"]} for k, v in within_kinds(y, p, there).items()}

        n, early, first_time = int((f.predicted == "<30").sum()), y == "<30", (f.X_valid["number_inpatient"] == 0).to_numpy()
        a, b = flagged(old, n), flagged(p, n)
        found["equally many alarms, recall: compared model, this model, real <30"] = {name: [float(a[g & early].mean()), float(b[g & early].mean()), int((g & early).sum())] for name, g in (
            ("transferred, no earlier inpatient visit", moved_there & first_time), ("transferred, earlier inpatient visit", moved_there & ~first_time),
            ("not transferred", ~moved_there), ("everybody", moved_there | ~moved_there))}
        if m["freedom"] > 0 and m["pairs"]:
            names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
            names = [n for n in names for c in [*ADMINISTRATIVE, "weight"] if n.startswith(c + "_") and (c != "weight" or n == "weight_?")]
            w = m["when"].coef_[0][-len(m["pairs"]):] * np.sqrt(m["freedom"])
            found["largest weights of products"] = {" and ".join(names[i] for i in m["pairs"][j]): w[j] for j in np.argsort(-np.abs(w))[:10]}
        q = probabilities(m, f.X_train)
        found["ranking"], found["training"] = ranking(y, p), {**brief(f.y_train, choose(q, m["factors"])), **ranking(t, q)}
        out[f"fold {f.number}"] = found
    return out
