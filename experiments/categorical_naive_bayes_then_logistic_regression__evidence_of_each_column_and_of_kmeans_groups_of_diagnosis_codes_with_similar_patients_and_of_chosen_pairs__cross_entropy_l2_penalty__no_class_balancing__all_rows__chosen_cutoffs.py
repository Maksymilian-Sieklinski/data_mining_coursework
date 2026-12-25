"""Naive Bayes with pairs also counts groups of diagnosis codes, alone and in pairs. The groups are learned without labels: codes whose patients and companion illnesses are similar."""
from functools import partial

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as bayes
from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from experiments.categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import neutral_smoothing
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, join, ranking, show
from explorations.diagnoses__by_variance_explained_beyond_other_columns_in_each_representation import DIAGNOSES, one_hot
from explorations.diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike import icd_place, profiles

NAME = "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """`diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike`: codes with similar patients and companion illnesses agree, in other patients, on how the discharge destination changes when
patients return (6.3 thousandths of the variation with 20 groups; at most 2.5 in 40 random deals), and also alone. `diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike` had found nothing for <30,
but looked at first diagnoses alone. Naive Bayes learns one weight for each pair of columns, so it can trust the pair of group and destination and ignore the rest; the finished experiment with ranges in ICD-9 order gives
the same design with another source of groups. Shrinking codes towards their group is the alternative, but it only makes sense if groups help at all."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of the same naive Bayes without the groups on every fold, and higher than with ranges in ICD-9 order.
Why: a pair of a single code and a destination holds few patients, so its evidence is mostly pulled to zero. A group holds many, and its codes change the meaning of the destination in a similar way.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. The reason is wrong if codes dealt at random to groups of the same sizes gain half as much or more, or if the groups gain as much without their pairs with the destination."""
COMPARE_TO = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [2, 3, 4, 5, 7, 8]
MEMORY_GB = 9
GROUPS, LEAST, DEALS = 20, 20, 3


class Groups:
    """Every code with at least 20 rows (in any position) gets a group; the same for all three positions. Rarer codes share one more group."""

    def __init__(self, X, kind="both", k=GROUPS, deal=None):
        counts = pd.Series(X[DIAGNOSES].to_numpy().ravel()).value_counts().drop("?", errors="ignore")
        self.names = counts.index[counts >= LEAST].to_numpy()
        number = {c: i for i, c in enumerate(self.names)}
        listed = np.column_stack([X[c].map(number).fillna(-1).to_numpy(int) for c in DIAGNOSES])
        self.seen = np.bincount(listed[listed >= 0], minlength=len(self.names)).astype(float)
        if kind == "ICD-9 order":
            order, g = np.argsort([icd_place(c) for c in self.names]), np.empty(len(self.names), int)
            g[order] = np.minimum((np.cumsum(self.seen[order]) - self.seen[order] / 2) / self.seen.sum() * k, k - 1).astype(int)
        else:
            others = np.column_stack([one_hot(X[c], 50) for c in X if c not in DIAGNOSES]).astype(np.float32)
            self.profiles = profiles(X, listed, others, self.seen)
            g = KMeans(k, n_init=10, random_state=SEED).fit_predict(self.profiles[kind], sample_weight=np.sqrt(self.seen))
        self.group = g if deal is None else np.random.default_rng(deal).permutation(g)
        self.table = {**{c: str(v) for c, v in zip(self.names, self.group)}, "?": "?"}

    def __call__(self, X):
        return X.assign(**{c + " group": X[c].map(self.table).fillna("rare").astype(object) for c in DIAGNOSES})


def fit(X_train, y_train):
    groups = Groups(X_train)    # uses no classes
    with neutral_smoothing():
        return {"groups": groups, "bayes": bayes.fit(groups(X_train), y_train)}


def predict(model, X):
    with neutral_smoothing():
        return bayes.predict(model["bayes"], model["groups"](X))


def same_settings(f, m, make=None, without=lambda a, b: False):
    """Scores of the same naive Bayes with other groups or without some of the pairs."""
    A, V = (f.X_train, f.X_valid) if make is None else (make(f.X_train), make(f.X_valid))
    with neutral_smoothing():
        data = bayes.prepare(A, f.y_train, [m["caution"]])
        n = data["encoder"].columns
        z = data["screen"][m["caution"]][0]
        chosen = [q for q in sorted(z, key=lambda q: -z[q]) if not without(n[q[0]], n[q[1]])][:m["pairs"]]
        data["screen"][m["caution"]] = (z, chosen)
        w, bias, _ = bayes.fit_weights(bayes.with_pairs(data, m["caution"], pairs=m["pairs"]), data["k"], data["E"].shape[1], m["penalty"])
        return bayes.scores_of(bayes.with_pairs(data, m["caution"], data["encoder"](V), m["pairs"]), w, bias).astype(float)


def added_to_best(folds, tables):
    """What each table of scores (rows of all folds) adds to the best joined model, weights learned on the other folds."""
    index, y = np.concatenate([f.X_valid.index for f in folds]), pd.concat([f.y_valid for f in folds])
    best, t = load(USES[0]).loc[index][[f"score {c}" for c in CLASSES]].to_numpy(float), codes(y)
    ends = np.cumsum([0, *(len(f.y_valid) for f in folds)])

    def run(names):
        rows = []
        for a, b in zip(ends, ends[1:]):
            v = np.arange(a, b)
            p, _ = join([best, *(tables[n] for n in names)], t, np.setdiff1d(np.arange(len(t)), v), v)
            rows.append(ranking(t[v], p[v]))
        return rows
    alone = run([])
    return {f"best + {n} minus best": show(run([n]), alone) for n in tables}


def explain(folds):
    out, tables = {}, {"without groups": [], "with groups": []}
    for f in folds:
        m, t, groups = f.model["bayes"], codes(f.y_valid), f.model["groups"]
        names, order = m["data"]["encoder"].columns, m["data"]["screen"][m["caution"]][1][:m["pairs"]]
        with_group = [(names[a], names[b], round(float(w), 3)) for (a, b), w in zip(order, m["weights"][len(names):]) if "group" in names[a] + names[b]]
        made = partial(Groups, f.X_train)
        kinds = {"without groups": None, "groups by patients and companions": groups, "groups by patients": made("average patient"), "groups by companions": made("companion illnesses"),
                 "ICD-9 order": made("ICD-9 order"), "60 groups by patients and companions": made(k=60), "60 in ICD-9 order": made("ICD-9 order", 60),
                 **{f"dealt at random {d}": made(deal=d) for d in range(DEALS)}}
        scores = {k: same_settings(f, m, make) for k, make in kinds.items()}
        scores["groups without their pairs"] = same_settings(f, m, groups, lambda a, b: "group" in a + b)
        scores["groups without pairs with the destination"] = same_settings(f, m, groups, lambda a, b: "group" in a + b and "discharge" in a + b)
        out[f"fold {f.number}"] = {"chosen": {k: m[k] for k in ("caution", "pairs", "penalty", "converged")}, "factors": m["factors"],
                                   "inner urgency [caution][pairs][penalty]": m["inner urgency [caution][pairs][penalty]"],
                                   "weights of single columns": {n: float(w) for n, w in zip(names, m["weights"]) if "diag" in n},
                                   "pairs chosen with a group": len(with_group), "first pairs with a group, best first": with_group[:12],
                                   "contents: rows, most frequent codes": [f"{int(groups.seen[groups.group == i].sum())}: " + " ".join(groups.names[groups.group == i][:12]) for i in range(GROUPS)],
                                   "same settings": {k: ranking(t, p) for k, p in scores.items()}}
        tables["without groups"].append(scores["without groups"])
        tables["with groups"].append(scores["groups by patients and companions"])
    out["joined with the best model"] = added_to_best(folds, {k: np.vstack(v) for k, v in tables.items()})
    return out
