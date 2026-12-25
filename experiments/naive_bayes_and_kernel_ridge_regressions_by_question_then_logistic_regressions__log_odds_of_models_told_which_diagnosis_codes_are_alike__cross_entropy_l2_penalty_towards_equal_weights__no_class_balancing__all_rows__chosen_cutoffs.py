"""Naive Bayes joined with two kernels, where naive Bayes counts learned groups of diagnosis codes and the kernel for when sees similar codes as near. The similarity is learned from the visits, without labels."""
import numpy as np
import torch

import experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs as told
import experiments.pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs as graded
from common.data import CLASSES
from common.folds import inner_splits
from common.predictions import load
from experiments.logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import choose, choose_factors
from experiments.naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs import fit_weights, join, part_weights
from experiments.ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import targets
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import GivenWeights, answer, on_cpu, question, solved
from experiments.ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs import join as probabilities_of
from explorations.boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it import codes, final, ranking

NAME = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
MOTIVATED_BY = """join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2 and its partner with folds 3, 4 and 5: the knowledge of which diagnosis codes are alike carries over to ways of
recording never seen (84% of its gain in ROC-AUC of <30 is kept, on all folds), so it is worth having in the simpler model too. That join of three told models leads naive Bayes joined with kernels in ranking <30, but not clearly in urgency.
If two told models rank as well, the simpler one needs no excuse. The alternative, repairing visit counts and destinations in the kernels, was tried first and gives nothing once naive Bayes is joined
(faults_of_the_shared_preprocessing_in_the_two_kernels__by_repairing_visit_counts_and_rare_destinations_one_at_a_time), so the kernels keep their usual inputs."""
MODE = "FOCUS"
HYPOTHESIS = """Prediction: ROC-AUC of <30 is higher than that of naive Bayes joined with kernels without this knowledge on every fold; urgency shows no clear difference.
Why: (1) neither part can relate one diagnosis code to another: naive Bayes counts each code apart, and for the kernel two different codes are always equally far. (2) Both parts need to be told, because naive Bayes trusts the pair of group and
destination while the kernel compares whole patients.
Wrong if: ROC-AUC of <30 is equal or lower on any fold. Reason 1 is wrong if codes that swap places at random gain half as much or more, or if the log loss of whether falls as much as that of when. Reason 2 is wrong if telling only one part gives
as much ROC-AUC of <30 as telling both, on average.
Which model each result favours, written before the run: this model takes the place of the one without the knowledge as the simpler candidate only if ROC-AUC of <30 rises on all 5 folds and urgency is not lower on average. It is preferred to the
join of three told models unless that one has a higher urgency or ROC-AUC of <30 on all 5 folds. If ROC-AUC of <30 does not rise on all folds, two models without the knowledge stay the simpler candidate."""
COMPARE_TO = ["naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
              "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
              "pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
              "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"]
LECTURES = [1, 2, 3, 4, 5, 6, 7, 8]
MEMORY_GB = 10
GPU = True
KEEP_MODELS = True

WHETHER, WHEN = (0.5, 3.0), (2.0, 3.0)      # width and penalty, fixed as in the compared model
SHARE = {"similar": 0.2, "swapped": 0.2, "none": 0.0}    # share of the distance that comes from the places of the codes; 0.2 was chosen in 4 of 5 folds of the graded kernel, and 0.05 to 0.4 did the same


class Kernel:
    def __init__(self, part):
        self.part = part

    def __call__(self, X):
        return answer(self.part, X)


def kernel_for_whether(X, y):
    torch.cuda.empty_cache()
    part = on_cpu(solved(*question(X, y, "whether"), [(WHETHER[0],)], [WHETHER[1]], 1e-3, lambda: GivenWeights(X, targets(y))))
    return Kernel(part)


def kernel_for_when(X, y, codes_are):
    torch.cuda.empty_cache()
    illness = graded.places_of(X, 0 if codes_are == "swapped" else None)
    part = on_cpu(solved(*question(X, y, "when"), [(WHEN[0],)], [WHEN[1]], 1e-3, lambda: graded.Graded(X, y, illness, SHARE[codes_are])))
    return Kernel(part)


def naive_bayes(X, y, codes_are):
    return told.Bayes(X, y, codes_are)


def train_parts(X, y, which):
    """Parts trained on all rows, and what each says about patients it did not see. which: {name: function(X, y)}"""
    held = {}
    for a, b in inner_splits(X, y, 3):
        for k, make in which.items():
            v = make(X.iloc[a], y.iloc[a])(X.iloc[b])
            held.setdefault(k, np.zeros((len(X), *v.shape[1:])))[b] = v
    return {k: make(X, y) for k, make in which.items()}, held


def makers(codes_are):
    return {f"naive Bayes, {codes_are}": lambda X, y: naive_bayes(X, y, codes_are), f"when, {codes_are}": lambda X, y: kernel_for_when(X, y.to_numpy(), codes_are)}


def tables(said, a, b):
    """What the join gets: naive Bayes and the two kernels."""
    return [said[f"naive Bayes, {a}"], probabilities_of(said["whether"], said[f"when, {b}"])]


def fit(X_train, y_train):
    full, held = train_parts(X_train, y_train, {"whether": lambda X, y: kernel_for_whether(X, y.to_numpy()), **makers("similar")})
    return {"full": Parts(full), "held out": held, "top": fit_weights(X_train, y_train, tables(held, "similar", "similar"))}


class Parts(dict):
    def __call__(self, X):
        return {k: part(X) for k, part in self.items()}


def predict(model, X):
    p = join(model["top"]["models"], tables(model["full"](X), "similar", "similar"))
    return choose(p, model["top"]["factors"]), p


def explain(folds):
    before, out = load(COMPARE_TO[0]), {}
    joins = {"neither knows (the compared model)": ("none", "none"), "both know": ("similar", "similar"), "only naive Bayes knows": ("similar", "none"), "only the kernel for when knows": ("none", "similar"), "codes swapped at random in both": ("swapped", "swapped")}
    for f in folds:
        m, t, y = f.model, codes(f.y_valid), f.y_train
        held, there = dict(m["held out"]), m["full"](f.X_valid)
        for codes_are in ("none", "swapped"):
            parts, unseen = train_parts(f.X_train, y, makers(codes_are))
            held.update(unseen)
            there.update(Parts(parts)(f.X_valid))
            del parts
        found, weights, scores = {}, {}, {}
        for name, (a, b) in joins.items():
            top = fit_weights(f.X_train, y, tables(held, a, b))
            p = scores[name] = join(top["models"], tables(there, a, b))
            found[name] = {**ranking(t, p), **final(t, p, top["factors"])}
            weights[name] = {q: part_weights(c).tolist() for q, c in top["models"].items()}
            # Added before the first run, after the verifier found that a plain average ties without the knowledge. Learned weights are worth keeping only if they are better on all 5 folds.
            mean = np.mean(tables(there, a, b), axis=0)
            found[f"plain average: {name}"] = {**ranking(t, mean), **final(t, mean, choose_factors(y, np.mean(tables(held, a, b), axis=0))[0])}
        loss = {k: -np.log(np.maximum(p[np.arange(len(t)), t], 1e-9)) for k, p in scores.items()}
        gain = 1000 * (loss["neither knows (the compared model)"] - loss["both know"])
        place, rows = f.X_valid["discharge_disposition_id"].to_numpy(), f.X_valid["diag_1"].map(f.X_train["diag_1"].value_counts()).fillna(0).to_numpy()
        who = {"first diagnosis under 200 rows": rows < 200, "200 to 1,000": (rows >= 200) & (rows < 1000), "over 1,000": rows >= 1000, "home": place == "1", "home with care": place == "6", "nursing facility": place == "3",
               "rehabilitation": place == "22", "another hospital": place == "2", "elsewhere": ~np.isin(place, ["1", "2", "3", "6", "22"])}
        saved = before.loc[f.X_valid.index, [f"score {c}" for c in CLASSES]].to_numpy(float)
        out[f"fold {f.number}"] = {"same settings": found, "weights of naive Bayes and kernels": weights, "C": m["top"]["C"], "factors": m["top"]["factors"], "inner urgency": m["top"]["inner urgency"],
                                   "largest difference from the saved predictions of the compared model (should be small)": float(np.abs(saved - scores["neither knows (the compared model)"]).max()),
                                   "thousandths of log loss saved per patient: rows, saved": {k: [int(u.sum()), float(gain[u].mean()) if u.any() else None] for k, u in who.items()}}
    return out
