"""Extreme visit counts and rare destinations harm simple models. Do they harm the two kernels, and does naive Bayes joined with kernels gain from repaired kernels?"""
from contextlib import contextmanager

import numpy as np
import torch
from sklearn.linear_model import Ridge

import experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as evidence
import experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as two
from common.data import CLASSES
from common.folds import outer_folds
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose_factors
from experiments.naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import EvidenceFrom
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import WEIGHT_PENALTY, encoder, targets
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, join, ranking, show

NAME = "faults_of_the_shared_preprocessing_in_the_two_kernels__by_repairing_visit_counts_and_rare_destinations_one_at_a_time"
MOTIVATED_BY = """logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs and
logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs:
one common penalty holds back rare destinations, and visit counts need another shape for whether than for when. Both repairs did nothing in the join of three models, but its networks and naive Bayes bend lines. A kernel measures distance: an extreme
count makes a patient unlike everybody, and a destination with a small ridge weight cannot set patients apart. The candidate for the final model rests on two kernels, so this must be known before it is chosen. Training the whole candidate with
repaired kernels was the alternative, but only makes sense if a kernel gains."""
MODE = "FOCUS"
QUESTION = """Do logarithms of the three visit counts, or a ridge regression that hardly holds back destinations (their columns times 27 while the weights are learned), improve the kernel for whether, the kernel for when, or both joined with naive Bayes?
Rules written before the run. A kernel suffers from a fault if the log loss of its question falls on all 5 folds with the repair, at the best of the six settings of each version, and by more than with the control (the same scale of 27 given to
medical specialty, which has nothing to repair). A repair goes into the final model only if naive Bayes joined with the repaired kernel also has a lower log loss of that question on all 5 folds and no lower urgency on average. If none does, the
kernels of the candidate stay as they are, which speaks for the simpler model.
Expected: logarithms help the kernel for whether and harm the kernel for when, as in the additive model, because the share of early returns keeps rising with the counts. The destinations gain nothing: a kernel fits the average of near patients and can
correct a small weight, and the ridge penalty of 100 is small against the 1,000 or more rows of the common destinations. In the join nothing is left, because naive Bayes cuts counts into ranges."""
USES = ["categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 10
GPU = True

VISITS = ["number_inpatient", "number_emergency", "number_outpatient"]
WIDTHS = {"whether": [0.5, 1.0], "when": [1.0, 2.0]}
PENALTIES = [1.0, 3.0, 10.0]
USUAL = {"whether": ((0.5,), 1), "when": ((2.0,), 1)}      # width and place of the penalty in the candidate
SCALE = 27.0
VERSIONS = {"usual": (False, None), "logarithms of visits": (True, None), "destinations hardly held back": (False, "discharge_disposition_id"),
            "both repairs": (True, "discharge_disposition_id"), "control: specialty hardly held back": (False, "medical_specialty")}


@contextmanager
def lighter(X, column):
    """The ridge regression that sets the column weights sees the columns of one family 27 times larger, so its penalty on them is 729 times smaller."""
    old = evidence.weight_sizes, two.weight_sizes
    if column is not None:
        names = encoder(X).fit(X).get_feature_names_out()
        mine = np.array([f"__{column}_" in n for n in names])

        def sizes(A, T, penalty=WEIGHT_PENALTY):
            s = np.where(np.append(mine, np.zeros(A.shape[1] - len(mine), bool)), SCALE, 1.0)
            w = Ridge(alpha=penalty).fit(A * s, T).coef_.reshape(T.shape[1], -1) * s / T.std(axis=0)[:, None]
            return np.sqrt((w ** 2).sum(axis=0))
        evidence.weight_sizes = two.weight_sizes = sizes
    try:
        yield
    finally:
        evidence.weight_sizes, two.weight_sizes = old


def about(sim, X):
    """What the version did to the column weights and to the distances."""
    names = sim.encoder.get_feature_names_out()
    w = sim.weights[:len(names)]
    Z = sim.encoder.transform(X) * w
    share = Z.var(axis=0)
    of = lambda part: float(share[[part in n for n in names]].sum() / share.sum())
    kept = {n.split("discharge_disposition_id_")[1]: float(v) for n, v in zip(names, w) if "discharge_disposition_id" in n}
    return {"weights of destinations": kept, "share of squared distance: visit counts, destinations, specialty": [of("number_inpatient") + of("number_emergency") + of("number_outpatient"), of("discharge_disposition_id"), of("medical_specialty")]}


def explore(X, y):
    real, t, folds = y.to_numpy(), codes(y), outer_folds(X, y)
    back, soon, ends = t > 0, t == 2, []
    said = {v: {q: {(w, j): np.zeros(len(X)) for w in WIDTHS[q] for j in range(len(PENALTIES))} for q in WIDTHS} for v in VERSIONS}
    out = {}
    for number, (train, new) in enumerate(folds, start=1):
        for v, (logs, column) in VERSIONS.items():
            Z = X.assign(**{c: np.log1p(X[c].astype(float)) for c in VISITS}) if logs else X
            A, B, r = Z.iloc[train], Z.iloc[new], real[train]
            make = {"whether": lambda: two.GivenWeights(A, targets(r)), "when": lambda: EvidenceFrom(A, r)}
            with lighter(A, column):
                for q in WIDTHS:
                    part = two.solved(*two.question(A, r, q), [(w,) for w in WIDTHS[q]], PENALTIES, 1e-3, make[q])
                    for (w,), s in two.scores(part, B).items():
                        for j in range(len(PENALTIES)):
                            said[v][q][w, j][new] = s[:, j]
                    if number == 1:
                        out.setdefault("fold 1, weights and distances", {}).setdefault(v, {})[q] = about(part["sim"], A)
                    del part
                    torch.cuda.empty_cache()
        ends.append(new)

    def loss(target, p):
        p = np.clip(p, 0.01, 0.99)
        return -np.where(target, np.log(p), np.log(1 - p))

    asked = {"whether": (np.ones(len(X), bool), back), "when": (back, soon)}
    best = {}
    for v in VERSIONS:
        for q, (use, target) in asked.items():
            rows = {k: [float(loss(target, p)[new[use[new]]].mean()) for new in ends] for k, p in said[v][q].items()}
            best[v, q] = min(rows, key=lambda k: np.mean(rows[k]))
            usual = (USUAL[q][0][0], USUAL[q][1])
            out.setdefault("log loss of each question", {}).setdefault(q, {})[v] = {"best setting": str(best[v, q]), "at the best setting": rows[best[v, q]], "at the usual setting": rows[usual], "all settings, average": {str(k): float(np.mean(r)) for k, r in rows.items()}}
    for q, d in out["log loss of each question"].items():
        for v in list(VERSIONS)[1:]:
            for s in ("at the best setting", "at the usual setting"):
                d[v][f"minus usual, {s}"] = np.subtract(d[v][s], d["usual"][s]).tolist()

    # Each kernel exchanged alone, then joined with naive Bayes: weights and cut-offs learned on the other folds.
    bayes = load(USES[0]).loc[X.index, [f"score {c}" for c in CLASSES]].to_numpy(float)
    pairs = {f"whether: {a}; when: {b}": (a, b) for a, b in [("usual", "usual"), ("logarithms of visits", "usual"), ("usual", "logarithms of visits"), ("destinations hardly held back", "usual"), ("usual", "destinations hardly held back"),
             ("both repairs", "both repairs"), ("both repairs", "destinations hardly held back"), ("control: specialty hardly held back",) * 2]}
    tables, visits, place = {n: two.join(said[a]["whether"][best[a, "whether"]], said[b]["when"][best[b, "when"]]) for n, (a, b) in pairs.items()}, X["number_inpatient"].to_numpy(), X["discharge_disposition_id"].to_numpy()

    def rows_of(kernel, with_bayes):
        rows = []
        for new in ends:
            rest = np.setdiff1d(np.arange(len(X)), new)
            p, _ = join([bayes, kernel] if with_bayes else [kernel], t, rest, new)
            rows.append({**final(t[new], p[new], choose_factors(real[rest], p[rest])[0]), **ranking(t[new], p[new])})
        return rows
    for with_bayes, title in ((False, "kernels alone"), (True, "joined with naive Bayes")):
        first = rows_of(tables["whether: usual; when: usual"], with_bayes)
        out[title] = show(first)
        for n in list(tables)[1:]:
            out[f"{title}, {n}, minus usual"] = show(rows_of(tables[n], with_bayes), first)

    # Where the faults should show: extreme counts and rare destinations.
    groups = {**{f"{v} earlier inpatient visits": visits == v for v in range(4)}, "4 or 5": (visits == 4) | (visits == 5), "6 or more": visits >= 6, "died": np.isin(place, ["11", "19", "20", "21"]), "hospice": np.isin(place, ["13", "14"]),
              "rehabilitation": place == "22", "another hospital": place == "2", "destinations under 500 rows": X["discharge_disposition_id"].map(X["discharge_disposition_id"].value_counts()).to_numpy() < 500}
    for q, (use, target) in asked.items():
        out[f"{q}, per 100: rows, observed, then expected by each version; thousandths of log loss saved per patient"] = {
            g: {"rows": int((m & use).sum()), "observed": 100 * float(target[m & use].mean()), "expected": {v: 100 * float(said[v][q][best[v, q]][m & use].mean()) for v in VERSIONS},
                "saved": {v: 1000 * float((loss(target, said["usual"][q][best["usual", q]]) - loss(target, said[v][q][best[v, q]]))[m & use].mean()) for v in list(VERSIONS)[1:]}}
            for g, m in groups.items() if (m & use).any()}
    return out
