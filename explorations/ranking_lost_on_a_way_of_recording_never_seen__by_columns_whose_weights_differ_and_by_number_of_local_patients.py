"""After the level of a new way of recording is repaired, half of the loss stays. Which columns' weights cause it, and how many local patients would bring it back?"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.folds import SEED, outer_folds
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import make_columns
from explorations.patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ import EMPTY
from explorations.ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them import group_of

NAME = "ranking_lost_on_a_way_of_recording_never_seen__by_columns_whose_weights_differ_and_by_number_of_local_patients"
MOTIVATED_BY = """`three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`: two numbers per way repair half of the loss of the best model (0.465 to 0.477 of 0.489).
The rest is ranking inside a way: ROC-AUC of returning falls from 0.715 to 0.700, and leaving out random rows costs nothing. No remedy can be chosen before it is known whose effects differ between
ways: the administrative columns could simply be dropped, while different effects of illness or care could only be learned from local patients."""
MODE = "FOCUS"
QUESTION = """Logistic regression, one model for whether patients return and one for when: (1) how much ranking inside a way is lost when the way is left out, with and without the administrative columns?
(2) If the weights of one group of columns are taken from the model that knew the way, how much of the loss comes back? (3) How many training patients of the way bring it back? Expected: the
administrative columns bring back more than half, because their codes and names are habits of a place, and a model without them loses less than half as much."""
MEMORY_GB = 5
C = 0.03
LOCAL = [300, 1000, 3000]
GROUPS = {"administrative": list(EMPTY), "discharge destination": ["discharge_disposition_id"], "diagnoses": ["diag_1", "diag_2", "diag_3"],
          "earlier visits": ["number_inpatient", "number_outpatient", "number_emergency"], "age, sex, race": ["age", "gender", "race"],
          "size of the stay": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses"]}    # the rest: drugs and tests


def explore(X, y):
    G, real, rng = group_of(X), y.to_numpy(), np.random.default_rng(SEED)
    ways = [g for g in np.unique(G) if g != "other"]
    target = {"whether": real != "NO", "when": real == "<30"}
    out, change = {}, {}
    for train, new in outer_folds(X, y):
        # One list of columns for all models of a fold, so that weights can be exchanged.
        columns = make_columns(X).fit(X.iloc[train])
        Z, V = sp.csr_matrix(columns.transform(X.iloc[train])), sp.csr_matrix(columns.transform(X.iloc[new]))
        names = np.array([n.split("__", 1)[1] for n in columns.get_feature_names_out()])
        owner = np.full(len(names), "drugs and tests", dtype=object)
        for group, members in GROUPS.items():
            for c in members:
                owner[[n == c or (n.startswith(c + "_")) for n in names]] = group
        keep = owner != "administrative"
        here, there = G[train], G[new]

        def solve(rows, q, use):
            rows = rows[real[train[rows]] != "NO"] if q == "when" else rows
            m = LogisticRegression(C=C, max_iter=3000).fit(Z[rows][:, use], target[q][train[rows]])
            w = np.zeros(len(names))
            w[use] = m.coef_[0]
            return w

        everybody, jobs = np.arange(len(train)), {}
        with ThreadPoolExecutor(2) as pool:
            for q in target:
                jobs[q, "known", None] = pool.submit(solve, everybody, q, np.ones(len(names), bool))
                jobs[q, "known, no administrative columns", None] = pool.submit(solve, everybody, q, keep)
                for g in ways:
                    others, local = np.flatnonzero(here != g), rng.permutation(np.flatnonzero(here == g))
                    jobs[q, "never seen", g] = pool.submit(solve, others, q, np.ones(len(names), bool))
                    jobs[q, "never seen, no administrative columns", g] = pool.submit(solve, others, q, keep)
                    fewer = np.sort(rng.permutation(everybody)[len(local):])
                    jobs[q, "random rows left out", g] = pool.submit(solve, fewer, q, np.ones(len(names), bool))
                    for n in LOCAL:
                        if n < len(local):
                            jobs[q, f"never seen plus {n} local patients", g] = pool.submit(solve, np.sort(np.r_[others, local[:n]]), q, np.ones(len(names), bool))
            w = {k: j.result() for k, j in jobs.items()}

        for q in target:
            for g in ways:
                rows = np.flatnonzero((there == g) & ((real[new] != "NO") | (q == "whether")))
                r = target[q][new[rows]]
                if len(rows) < 20 or not 0 < r.sum() < len(r):
                    continue

                def area(weights):
                    return float(roc_auc_score(r, V[rows] @ weights))

                known, never = w[q, "known", None], w[q, "never seen", g]
                values = {"rows": len(rows), "known": area(known), "known, no administrative columns": area(w[q, "known, no administrative columns", None])}
                for (a, how, b) in w:
                    if a == q and b == g:
                        values[how] = area(w[a, how, b])
                for group in np.unique(owner):
                    at = owner == group
                    values[f"never seen, weights of {group} from the model that knew the way"] = area(np.where(at, known, never))
                    values[f"known, weights of {group} from the model that never saw the way"] = area(np.where(at, never, known))
                    spread = np.sqrt(np.asarray(Z[here == g].multiply(Z[here == g]).mean(axis=0)).ravel())
                    change.setdefault(q, {}).setdefault(group, []).append(float(np.sqrt((((known - never) * spread)[at] ** 2).sum())))
                for k, v in values.items():
                    out.setdefault(q, {}).setdefault(k, {}).setdefault(g, []).append(v)

    # Averages over ways, weighted by validation patients, for each fold; only ways that have the entry are used, with "known" and "never seen" on the same ways next to it.
    table = {}
    for q, d in out.items():
        for k, by_way in d.items():
            if k == "rows":
                continue
            by_way = {g: v for g, v in by_way.items() if len(v) == len(d["rows"][g]) == 5}    # ways that are large enough on every fold (none in a quick check)
            if not by_way:
                continue
            n = np.array([d["rows"][g] for g in by_way], float)

            def mean(entry):
                return (np.array([d[entry][g] for g in by_way]) * n).sum(axis=0) / n.sum(axis=0)

            same = {e: mean(e) for e in ("known", "never seen")}
            value = mean(k)
            table.setdefault(q, {})[k] = {"ROC-AUC inside ways, folds": value, "minus never seen, folds": value - same["never seen"], "known minus never seen on the same ways, folds": same["known"] - same["never seen"],
                                          "ways": len(by_way)}
    return {"average inside ways": table, "each way, average of folds": {q: {k: {g: float(np.mean(v)) for g, v in e.items()} for k, e in d.items()} for q, d in out.items()},
            "size of the change of the weights, on patients of the way": {q: {k: float(np.mean(v)) for k, v in d.items()} for q, d in change.items()}}
