"""The strictest test of borrowing: hide all outcomes of a code at a destination. Do similar codes still tell when its patients return? And who gains in the best model?"""
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.data import CLASSES
from common.folds import SEED, outer_folds
from common.predictions import load
from experiments.pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Illness
from experiments.pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import Parent, questions
from explorations.averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge import C_WHEN, C_WHETHER, FREEDOM, WHEN, WHETHER
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes

NAME = "similar_diagnosis_codes_after_a_transfer__by_codes_whose_outcomes_there_were_hidden_and_by_who_gains_in_the_best_model"
MOTIVATED_BY = """`naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`:
the best model ranks <30 better on every fold when it knows which codes are alike, but patients sent to another hospital, 2% of all, save 10 to 25 thousandths of log loss each and all others below 2. Earlier work found one strong
combination there (rehabilitation care V57, 81 patients). So the gain could be one code learned better, not borrowing between codes. This decides whether the finding is general, so it comes before giving the similarity to further models."""
MODE = "FOCUS"
QUESTION = """(1) If all training patients with a certain first diagnosis at another hospital are removed, do the scales still improve when for exactly those codes there? The same for all destinations except home.
Fixed before running: codes borrow if the scales save log loss of when on hidden codes on average over the folds and on at least 4 of 5, and more than codes with swapped places do.
(2) Which codes gain in the best model after such a transfer, and does ROC-AUC of <30 of the best model still rise on every fold without V57, and without all patients sent to another hospital?"""
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
        "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 7
PARTS = 5
CHOSEN = {"whether": (*WHETHER, C_WHETHER), "when": (*WHEN, C_WHEN), "freedom": FREEDOM}


def explore(X, y):
    out, random = {}, np.random.default_rng(SEED)
    first, place = X["diag_1"].to_numpy(), X["discharge_disposition_id"].to_numpy()
    names = np.unique(first)
    part = dict(zip(names, random.integers(0, PARTS, len(names))))
    part = np.array([part[c] for c in first])
    scenes = {"another hospital": place == "2", "every destination except home": place != "1"}
    cells = {(s, h): [] for s in scenes for h in ("outcomes seen", "outcomes hidden")}
    for a, b in outer_folds(X, y):
        A, B, t, real = X.iloc[a], X.iloc[b], y.iloc[a].to_numpy(), y.iloc[b].to_numpy()
        inputs = Parent(A, y.iloc[a], CHOSEN)
        P, Q = inputs(A)["when"], inputs(B)["when"]
        kinds = {"without": None, "scales": Illness(A), **{f"swapped {d}": Illness(A, deal=d) for d in range(3)}}    # places use no outcomes, so hidden patients still count there
        Z = {k: (P, Q) if e is None else (sp.hstack([P, e(A)], format="csr"), sp.hstack([Q, e(B)], format="csr")) for k, e in kinds.items()}
        back, back_there = t != "NO", real != "NO"

        def odds(k, keep):
            u = back & keep
            return LogisticRegression(C=C_WHEN, max_iter=3000).fit(Z[k][0][u], t[u] == "<30").decision_function(Z[k][1])
        seen = {k: odds(k, np.ones(len(a), bool)) for k in kinds}
        for s, at in scenes.items():
            hidden = {k: np.zeros(len(b)) for k in kinds}
            for g in range(PARTS):
                use = part[b] == g
                for k in kinds:
                    hidden[k][use] = odds(k, ~(at[a] & (part[a] == g)))[use]
            rows = at[b] & back_there
            for h, z in (("outcomes seen", seen), ("outcomes hidden", hidden)):
                e = real[rows] == "<30"
                loss = {k: np.logaddexp(0, np.where(e, -v[rows], v[rows])).mean() for k, v in z.items()}
                auc = {k: roc_auc_score(e, v[rows]) for k, v in z.items()}
                mix = lambda d: float(np.mean([d[k] for k in d if k.startswith("swapped")]))
                cells[s, h].append({"rows": int(rows.sum()), "log loss without": loss["without"], "saved by the scales": loss["without"] - loss["scales"], "saved by swapped codes": loss["without"] - mix(loss),
                                    "ROC-AUC without": auc["without"], "ROC-AUC gained by the scales": auc["scales"] - auc["without"], "ROC-AUC gained by swapped codes": mix(auc) - auc["without"]})
    for (s, h), rows in cells.items():
        out[f"when, first diagnoses at {s}, {h} in training"] = {k: [float(np.mean([r[k] for r in rows])), [float(r[k]) for r in rows]] for k in rows[0]}

    # Who gains in the best model, from the saved predictions of both runs.
    old, new = (load(n).loc[X.index] for n in USES)
    column, t, fold = [f"score {c}" for c in CLASSES], codes(y), old["fold"].to_numpy()
    p, q = old[column].to_numpy(float), new[column].to_numpy(float)
    saved = np.log(q[np.arange(len(t)), t]) - np.log(p[np.arange(len(t)), t])
    moved = place == "2"
    table = {}
    for c in names:
        u = moved & (first == c)
        if u.sum() >= 15:
            table[c] = {"rows": int(u.sum()), "<30": round(float((t[u] == 2).mean()), 3), "said before": round(float(p[u, 2].mean()), 3), "says now": round(float(q[u, 2].mean()), 3), "log loss saved, sum": round(float(saved[u].sum()), 2)}
    out["log loss saved: all, at another hospital, V57 there"] = [float(saved.sum()), float(saved[moved].sum()), float(saved[moved & (first == "V57")].sum())]
    out["codes at another hospital, by log loss saved"] = dict(sorted(table.items(), key=lambda v: -abs(v[1]["log loss saved, sum"]))[:30])
    subsets = {"all patients": np.ones(len(t), bool), "without V57": first != "V57", "without another hospital": ~moved, "only another hospital": moved, "only another hospital, without V57": moved & (first != "V57")}
    out["gain in ROC-AUC of <30: average, folds"] = {}
    for k, u in subsets.items():
        g = [float(roc_auc_score(t[u & (fold == f)] == 2, q[u & (fold == f), 2]) - roc_auc_score(t[u & (fold == f)] == 2, p[u & (fold == f), 2])) for f in np.unique(fold)]
        out["gain in ROC-AUC of <30: average, folds"][k] = [float(np.mean(g)), g]
    return out
