"""Which pairs of columns carry what naive Bayes adds to the other models: pairs about the patient and the care, or pairs about how the visit was recorded?"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes

NAME = "pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model"
MOTIVATED_BY = """naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something showed that the pairs carry the whole
gain, but not which pairs. Splitting the pairs by the kind of their columns comes first, because looking at single pairs of values before
knowing where the gain lies would mean searching thousands of them."""
MODE = "BROAD"
QUESTION = """When naive Bayes joins the networks and the two questions model, does its gain come from pairs of medical columns, pairs of columns about
recording (payer, medical specialty, admission type and source, weight, which is mostly empty), or pairs of one of each? Each kind is used
alone, left out, and compared with the same number of pairs of the other kinds."""
USES = ["multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
        "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10

RECORDING = {"payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "weight"}
CAUTION, PENALTY, PAIRS = 10, 1e-3, 300      # chosen in most folds of the experiment with this model
LOOKED_AT = ["discharge_disposition_id", "number_inpatient", "diag_1", "payer_code", "medical_specialty", "admission_type_id", "admission_source_id", "age"]
ORDER = ["ROC-AUC NO", "ROC-AUC >30", "ROC-AUC <30", "whether", "when", "log loss"]


def log_odds(p):
    p = np.maximum(p, 0.001)
    return np.log((p[:, 1] + p[:, 2]) / p[:, 0]), np.log(p[:, 2] / p[:, 1])


def joined(y, tables, new):
    """One logistic regression per question on the log odds of the models, without penalty. Learned on held-out predictions."""
    out = []
    for q, (target, rows) in enumerate(((y != "NO", np.ones(len(y), bool)), (y == "<30", y != "NO"))):
        Z, V = (np.column_stack([log_odds(p)[q] for p in t]) for t in (tables, new))
        out.append(LogisticRegression(C=np.inf, max_iter=2000).fit(Z[rows], target[rows]).predict_proba(V)[:, 1])
    back, early = out
    return np.column_stack([1 - back, back * (1 - early), back * early])


def numbers(y, p):
    whether, when = log_odds(p)
    late = y != "NO"
    return np.array([*(roc_auc_score(y == c, p[:, i]) for i, c in enumerate(CLASSES)), roc_auc_score(late, whether),
                     roc_auc_score(y[late] == "<30", when[late]), -np.mean(np.log(p[np.arange(len(y)), bayes.class_numbers(y)]))])


def kind_of(columns, pair):
    return ("medical", "mixed", "recording")[sum(columns[c] in RECORDING for c in pair)]


def variants(columns, z):
    """Name -> list of pairs. All pairs are ranked by the training rows only."""
    ranked = sorted(z, key=lambda q: -z[q])
    chosen, rng = ranked[:PAIRS], np.random.default_rng(SEED)
    out = {"all 300": chosen}
    of = lambda kind, pairs: [q for q in pairs if kind_of(columns, q) == kind]
    has = lambda name, q: any(columns[c] == name for c in q)
    for kind in ("medical", "mixed", "recording"):
        out[f"alone: {kind}, of the 300"] = of(kind, chosen)
        for n in (10, 30, 100):
            if len(of(kind, ranked)) >= n:
                out[f"alone: {kind}, strongest {n}"] = of(kind, ranked)[:n]
        out[f"without {kind}"] = [q for q in chosen if kind_of(columns, q) != kind]
        # The same number of pairs of the other kinds, each time the one closest in strength.
        rest, matched = [q for q in chosen if kind_of(columns, q) != kind], set()
        for q in of(kind, chosen):
            if rest:
                close = min(rest, key=lambda r: abs(z[r] - z[q]))
                rest.remove(close)
                matched.add(close)
        out[f"without as many others as {kind}, similar in strength"] = [q for q in chosen if q not in matched]
    destination = "discharge_disposition_id"
    out["alone: medical without the destination, strongest 30"] = [q for q in of("medical", ranked) if not has(destination, q)][:30]
    out["alone: 30 at random"] = [ranked[i] for i in rng.choice(len(ranked), min(30, len(ranked)), replace=False)]
    for name in LOOKED_AT:
        out[f"without pairs of {name}"] = [q for q in chosen if not has(name, q)]
    return out


def explore(X, y):
    partners = [load(name).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float) for name in USES]
    results, sizes, tops, strength = {}, {}, [], []
    for t, v in outer_folds(X, y):
        A, b, V, real = X.iloc[t], y.iloc[t], X.iloc[v], y.iloc[v].to_numpy()
        data = bayes.prepare(A, b, [CAUTION])
        z, columns, k, groups, m = data["screen"][CAUTION][0], data["encoder"].columns, data["k"], data["groups"], data["E"].shape[1]
        sets = variants(columns, z)
        every = sorted({q for s in sets.values() for q in s})
        data["screen"][CAUTION] = (z, every)
        E, N = bayes.with_pairs(data, CAUTION), bayes.with_pairs(data, CAUTION, data["encoder"](V))
        place = {q: m + i for i, q in enumerate(every)}
        inner, outer = [p[t] for p in partners], [p[v] for p in partners]
        base = numbers(real, joined(b.to_numpy(), inner, outer))
        results.setdefault("partners alone, not a gain", []).append(base)
        for name, pairs in {"no pairs": [], **sets}.items():
            use = [*range(m), *(place[q] for q in pairs)]
            e = E[:, use]
            w, bias, _ = bayes.fit_weights(e, k, m, PENALTY)
            unseen, start = np.zeros((len(k), 3)), np.r_[w, bias[1:] - bias[0]]
            for g in range(groups.max() + 1):
                rest = groups != g
                wg, bg, _ = bayes.fit_weights(e[rest], k[rest], m, PENALTY, start)
                unseen[~rest] = bayes.scores_of(e[~rest], wg, bg)
            new = bayes.scores_of(N[:, use], w, bias).astype(float)
            results.setdefault(name, []).append(numbers(real, joined(b.to_numpy(), [*inner, unseen], [*outer, new])) - base)
            sizes.setdefault(name, []).append(len(pairs))
        tops.append([f"{columns[i]} & {columns[j]} ({kind_of(columns, (i, j))}) z {z[i, j]:.1f}" for i, j in sorted(z, key=lambda q: -z[q])[:25]])
        strength.append({kind: {"pairs": sum(kind_of(columns, q) == kind for q in z), "z above 3": sum(kind_of(columns, q) == kind and z[q] > 3 for q in z)}
                         for kind in ("medical", "mixed", "recording")})
    return {"gain over the partners: average, folds": {k: {"pairs": sizes.get(k), **{n: [np.mean([r[i] for r in rows]), [r[i] for r in rows]]
                                                       for i, n in enumerate(ORDER)}} for k, rows in results.items()},
            "strongest pairs by fold": tops, "how many pairs stand out": strength}
