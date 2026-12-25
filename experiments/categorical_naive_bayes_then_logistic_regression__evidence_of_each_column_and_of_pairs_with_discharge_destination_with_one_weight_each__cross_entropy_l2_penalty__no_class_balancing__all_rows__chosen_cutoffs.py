"""Naive Bayes with one weight per column, plus counted evidence of the pairs that contain the discharge destination, and no other pairs."""
import numpy as np
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from common.scores import urgency_score
from experiments import categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from experiments.logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import kind_of

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model: about 43 pairs with the destination
give +0.0022 of the +0.0029 that 300 pairs add to the other models for <30, yet pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients
could name only two or three pairs of values per fold. A model with only these pairs shows whether they are enough, and is small enough to compare ways of learning
them afterwards. Searching for more single values was the alternative, but the rest is too weak to be named."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than without pairs on every fold, and on average by at least half of what 300 chosen pairs gain.
Why: what a diagnosis or an earlier visit says about an early return depends on where the patient is sent, and on the exact place: another short term hospital, a psychiatric
unit and a long term hospital are different next steps of care, which the model with corrections by destination treats as one kind.
Wrong if: ROC-AUC of <30 is equal or lower on any fold, or the average gain is under half. The reason is wrong if pairs with the destination merged into the
kinds of that model keep three quarters of the gain or more, or if all pairs with one other column (earlier inpatient visits, first diagnosis, payer or age) gain as much."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5]
MEMORY_GB = 8

HUB = "discharge_disposition_id"
CAUTION, PENALTIES = [10, 50], [1e-4, 1e-3, 1e-2]    # as in the compared model


def pairs_with(data, name):
    """All pairs of this column with a column that varies."""
    c = data["encoder"].columns.index(name)
    return [(min(c, j), max(c, j)) for j in range(len(data["encoder"].sizes)) if j != c and len(np.unique(data["codes"][:, j])) > 1]


def prepare(X, y):
    data = bayes.prepare(X, y, [])
    data["screen"] = {c: (None, pairs_with(data, HUB)) for c in CAUTION}
    return data


def fit(X_train, y_train):
    names, y = np.array(CLASSES), y_train.to_numpy()
    options = [(c, r) for c in CAUTION for r in PENALTIES]
    urgency, unseen = dict.fromkeys(options, 0.0), {o: np.zeros((len(y), 3)) for o in options}
    splits = inner_splits(X_train, y_train, 3)
    for a, b in splits:
        data = prepare(X_train.iloc[a], y_train.iloc[a])
        k, m, new = data["k"], data["E"].shape[1], data["encoder"](X_train.iloc[b])
        shares = np.bincount(k, minlength=3) / len(k)
        for c in CAUTION:
            E, V = bayes.with_pairs(data, c), bayes.with_pairs(data, c, new)
            for r in PENALTIES:
                w, bias, _ = bayes.fit_weights(E, k, m, r)
                unseen[c, r][b] = p = bayes.scores_of(V, w, bias)
                urgency[c, r] += urgency_score(y[b], names[(p / shares).argmax(1)]) / len(splits)
    best = max(options, key=urgency.get)
    factors, inner = bayes.choose_factors(y_train, unseen[best])
    data = prepare(X_train, y_train)
    w, bias, success = bayes.fit_weights(bayes.with_pairs(data, best[0]), data["k"], data["E"].shape[1], best[1])
    return {"data": data, "weights": w, "bias": bias, "caution": best[0], "penalty": best[1], "converged": success, "factors": factors,
            "inner urgency": {str(o): u for o, u in urgency.items()}, "inner urgency with factors": inner}


def predict(model, X):
    p = bayes.scores_of(bayes.with_pairs(model["data"], model["caution"], model["data"]["encoder"](X)), model["weights"], model["bias"]).astype(float)
    return np.array(CLASSES)[(p * model["factors"]).argmax(1)], p


def ranking(y, p):
    late = y != "NO"
    return {"ROC-AUC <30": roc_auc_score(y == "<30", p[:, 2]), "ROC-AUC NO": roc_auc_score(y == "NO", p[:, 0]),
            "<30 against >30": roc_auc_score(y[late] == "<30", p[late, 2] / p[late, 1])}


def explain(folds):
    out, all_pairs = {}, load(COMPARE_TO[1])[[f"score {c}" for c in CLASSES]]
    for f in folds:
        m, y, data = f.model, f.y_valid.to_numpy(), f.model["data"]
        k, codes, sizes, groups, c = data["k"], data["codes"], data["encoder"].sizes, data["groups"], m["caution"]
        new, size = data["encoder"](f.X_valid), data["E"].shape[1]
        single = bayes.column_evidence(codes, k, sizes, new)

        def with_these(pairs, codes=codes, new=new, sizes=sizes):
            E = np.concatenate([data["E"], np.stack([bayes.unseen_pair(codes, k, sizes, groups, q, c) for q in pairs], axis=1)], axis=1)
            V = np.concatenate([single, np.stack([bayes.look_up(*bayes.pair_tables(codes, k, sizes, q, c), new, q, None, "all") for q in pairs], axis=1)], axis=1)
            w, bias, _ = bayes.fit_weights(E, k, size, m["penalty"])
            return ranking(y, bayes.scores_of(V, w, bias).astype(float))

        found = {"chosen": {a: m[a] for a in ("caution", "penalty", "converged", "factors", "inner urgency")},
                 "no pairs, same script": ranking(y, bayes.scores_of(single, data["w"], data["bias"]).astype(float)),
                 "300 chosen pairs": ranking(y, all_pairs.loc[f.X_valid.index].to_numpy(float)), "this model": ranking(y, f.class_scores.astype(float))}
        # The destination merged into the kinds of the model with corrections, only inside the pairs. The single column keeps its exact codes.
        kinds, there = kind_of(f.X_train), kind_of(f.X_valid)
        order = {name: i for i, name in enumerate(sorted(set(kinds)))}
        extra = lambda codes, kinds: np.column_stack([codes, [order.get(v, 0) for v in kinds]])
        hub, last = data["encoder"].columns.index(HUB), len(sizes)
        pairs = pairs_with(data, HUB)
        merged = [(i if j == hub else j, last) for i, j in pairs]
        found["destination merged into kinds"] = with_these(merged, extra(codes, kinds), extra(new, there), [*sizes, len(order)])
        diagnoses = {data["encoder"].columns.index(n) for n in ("diag_1", "diag_2", "diag_3", "number_diagnoses")}
        found["only the 4 pairs with diagnoses"] = with_these([q for q in pairs if diagnoses & set(q)])
        for name in ("number_inpatient", "diag_1", "payer_code", "age"):
            found[f"all pairs with {name} instead"] = with_these(pairs_with(data, name))
        columns = data["encoder"].columns
        weights = {columns[i if j == hub else j]: m["weights"][size + n] for n, (i, j) in enumerate(pairs)}
        found["largest weights of pairs"] = dict(sorted(weights.items(), key=lambda a: -abs(a[1]))[:15])
        out[f"fold {f.number}"] = found
    return out
