"""Does the curve of urgency against knowledge, made with artificial evidence, predict what real models gained? Every saved model gets evidence until it ranks as well as the best one."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from explorations.urgency_score__by_added_knowledge_of_whether_and_when_patients_return import DEV, MEASURES, MODEL, auc, evidence, judged, logit, questions_of, tensor

NAME = "models_already_trained__by_whether_added_knowledge_predicts_their_urgency"
MOTIVATED_BY = """urgency_score__by_added_knowledge_of_whether_and_when_patients_return: artificial evidence, spread evenly over all patients, gives a smooth curve (about 0.0057 urgency for 0.01 ROC-AUC of whether, 0.0035 for 0.01 of when).
Real models gain knowledge about some patients and not others, so the curve may be wrong for them. The saved models can show this; using the curve for the told model first was the alternative, but it would rest on an unchecked curve."""
MODE = "FOCUS"
QUESTION = """(1) Each saved model trained on all rows gets evidence for whether and when until its two ROC-AUCs equal those of the best model. Does its urgency then equal the best model's real urgency?
(2) Between real models, how large is a gap in urgency before one is higher on all 5 folds, and does a gap seen on 4 folds return on the fifth?
Rule written before the run: the curve holds for real models if the line through real gaps against predicted gaps has a slope between 0.75 and 1.25 and the average error is below 0.002.
Expected: it holds, because urgency depends on the model only through how well the chances rank and are scaled near two cut-offs. It is wrong if real gains are worth much more or much less than evenly spread evidence of the same ROC-AUC.
Both chances of every model are first rescaled with one slope and one level learned on the other folds, because Bayes' rule needs chances that are right on average. Models whose scores are not chances are left out."""
# Every saved model trained on all rows whose scores are chances: between 0 and 1, adding up to 1.
USES = [
    "categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "categorical_naive_bayes_then_logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty_towards_naive_bayes_weights__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_and_of_chosen_triples__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_except_administrative_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_summaries_of_drugs_visits_and_care_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination_divided_by_root_of_rows_behind_them__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "gaussian_and_categorical_naive_bayes__numbers_as_normal_distributions_and_rest_as_categories__class_means_and_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares",
    "logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l1_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__costs_derived_from_urgency_score",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__cutoffs_chosen_separately_for_patients_with_and_without_earlier_inpatient_visits",
    "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_code_of_first_diagnosis_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_patients_with_and_without_earlier_inpatient_visits__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__all_columns_one_hot_numbers_as_logarithms_and_ranges__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression__number_levels_plus_products_of_common_columns__cross_entropy_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_next_step_of_care_and_logistic_regression_for_relapse__all_columns_one_hot_and_scaled__cross_entropy_of_the_two_hidden_routes_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_returning_then_logistic_regression_for_early_return__corrections_by_destination_administrative_products_and_evidence_of_pairs_with_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regressions_for_always_early_route_and_two_conditions_of_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "logistic_regressions_for_returning_then_for_early_return__corrections_by_destination_and_administrative_products_with_numbers_as_logarithms_for_returning__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end",
    "multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class",
    "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_and_relapse_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "ridge_regression_then_kernel_pca_rbf_kernel_then_logistic_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
    "ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs",
]
GPU = True
MEMORY_GB = 8
DRAWS = 10


def rescaled(name, X, real, fold, K):
    """Log-odds of whether and when, each with a slope and a level learned on the other folds."""
    p = tensor(load(name).loc[X.index][[f"score {c}" for c in CLASSES]].to_numpy()).clamp_min(1e-6)
    out, lines = [], []
    for z, truth, asked in zip(map(logit, questions_of(p / p.sum(1, keepdim=True))), (real > 0, real == 2), (torch.ones_like(real, dtype=torch.bool), real > 0)):
        new = torch.empty_like(z)
        for k in range(K):
            t = asked & (fold != k)
            m = LogisticRegression(C=1e6).fit(z[t].cpu().numpy()[:, None], truth[t].cpu().numpy())
            new[fold == k] = z[fold == k] * m.coef_[0, 0] + m.intercept_[0]
            lines.append(m.coef_[0, 0])
        out.append(new)
    return out, lines


def ranks(z, truth, asked, fold, K):
    return float(np.mean([auc(z[asked & (fold == k)], truth[asked & (fold == k)]) for k in range(K)]))


def strength_for(z, truth, asked, latent, fold, K, goal, noises):
    """Strength of evidence at which the average ROC-AUC reaches the goal; 0 if it is there already."""
    if ranks(z, truth, asked, fold, K) >= goal:
        return 0.0
    low, high = 0.0, 1.5
    for _ in range(14):
        d = (low + high) / 2
        now = np.mean([ranks(z + evidence(latent, d, n), truth, asked, fold, K) for n in noises])
        low, high = (d, high) if now < goal else (low, d)
    return d


def different(names, X):
    """Some experiments share one model and differ only in the final class choice, which is made again here. Each model is kept once."""
    kept, tables = [], []
    for n in sorted(names, key=lambda n: n != MODEL):
        p = load(n).loc[X.index][[f"score {c}" for c in CLASSES]].to_numpy()
        if all(np.abs(p - q).max() > 1e-3 for q in tables):
            kept.append(n)
            tables.append(p)
    return kept


def line(x, y):
    slope, level = np.polyfit(x, y, 1)
    return {"slope": float(slope), "level": float(level), "correlation": float(np.corrcoef(x, y)[0, 1])}


def explore(X, y):
    saved = load(MODEL).loc[X.index]
    real, folds = tensor([CLASSES.index(v) for v in y], torch.long), np.unique(saved["fold"])
    K, fold = len(folds), tensor(np.searchsorted(folds, saved["fold"]), torch.long)
    names, everyone = USES, torch.ones_like(real, dtype=torch.bool)
    if len(y) < 20000:
        names = [names[0], names[1], MODEL]
    names = different(names, X)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    noises = [torch.randn((2, len(y)), generator=gen, device=DEV, dtype=torch.float64) for _ in range(DRAWS)]
    coins = torch.rand(len(y), generator=gen, device=DEV, dtype=torch.float64)

    (gw, ge), _ = rescaled(MODEL, X, real, fold, K)
    best = judged(torch.sigmoid(gw), torch.sigmoid(ge), real, fold, K)[0]
    goal = ranks(gw, real > 0, everyone, fold, K), ranks(ge, real == 2, real > 0, fold, K)
    rows, per_fold = {}, {MODEL: best}
    for n in names:
        if n == MODEL:
            continue
        (w, e), slopes = rescaled(n, X, real, fold, K)
        here = judged(torch.sigmoid(w), torch.sigmoid(e), real, fold, K)[0]
        per_fold[n] = here
        soon = torch.where(real > 0, real == 2, coins < torch.sigmoid(e))
        dw = strength_for(w, real > 0, everyone, real > 0, fold, K, goal[0], [v[0] for v in noises[:4]])
        de = strength_for(e, real == 2, real > 0, soon, fold, K, goal[1], [v[1] for v in noises[:4]])
        after = np.array([judged(torch.sigmoid(w + evidence(real > 0, dw, a)), torch.sigmoid(e + evidence(soon, de, b)), real, fold, K)[0] for a, b in noises])
        rows[n] = {"measures": dict(zip(MEASURES, here.mean(0).tolist())), "strengths": [dw, de], "average slope of rescaling, whether and when": [float(np.mean(slopes[:K])), float(np.mean(slopes[K:]))],
                   "real gap to the best": float(best[:, 0].mean() - here[:, 0].mean()), "gap predicted by evidence": float(after[:, :, 0].mean() - here[:, 0].mean()),
                   "gap in ROC-AUC <30, real and predicted": [float(best[:, 3].mean() - here[:, 3].mean()), float(after[:, :, 3].mean() - here[:, 3].mean())]}
    out = {"best model, rescaled": dict(zip(MEASURES, best.mean(0).tolist())), "number of models": len(rows), "models": rows}
    a, b = np.array([r["real gap to the best"] for r in rows.values()]), np.array([r["gap predicted by evidence"] for r in rows.values()])
    out["real gap against predicted gap"] = {**line(b, a), "average error": float(np.abs(a - b).mean()), "average of real minus predicted": float((a - b).mean()), "average real gap": float(a.mean())}
    close = b < 0.012
    if close.sum() > 5:
        out["the same for predicted gaps below 0.012"] = {**line(b[close], a[close]), "models": int(close.sum()), "average error": float(np.abs(a - b)[close].mean()), "average of real minus predicted": float((a - b)[close].mean()), "average real gap": float(a[close].mean())}

    # A straight line through the real models, in units of ROC-AUC.
    M = np.array([v.mean(0) for v in per_fold.values()])
    if len(M) > 5:
        near = M[:, 0] > 0.47
        A = np.column_stack([M[near, 1], M[near, 2], np.ones(near.sum())])
        c, *_ = np.linalg.lstsq(A, M[near, 0], rcond=None)
        fitted = A @ c
        out["urgency of real models from their two ROC-AUCs"] = {"models with urgency above 0.47": int(near.sum()), "urgency per 0.01 of whether, of when": (c[:2] / 100).tolist(), "variance explained": float(1 - ((M[near, 0] - fitted) ** 2).sum() / ((M[near, 0] - M[near, 0].mean()) ** 2).sum()),
                                                                 "correlation of the two ROC-AUCs": float(np.corrcoef(M[near, 1], M[near, 2])[0, 1])}

    # All pairs of real models.
    T, pairs = np.array(list(per_fold.values())), {}
    i, j = np.triu_indices(len(T), 1)
    for m in (0, 3, 4):
        gap = T[i, :, m] - T[j, :, m]
        gap = gap * np.sign(gap.mean(1))[:, None]
        mean, table = gap.mean(1), {}
        left_out = (gap.sum(1, keepdims=True) - gap) / (K - 1)
        for low, high in zip([0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01], [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.02]):
            at, other = (mean >= low) & (mean < high), (np.abs(left_out) >= low) & (np.abs(left_out) < high)
            if at.any() and other.any():
                table[f"{low} to {high}"] = {"pairs": int(at.sum()), "higher on all folds": float((gap[at] > 0).all(1).mean()), "spread of one fold's gap": float(gap[at].std(1, ddof=1).mean()),
                                             "a gap of this size on the other folds has the same sign on the left-out fold": float((left_out * gap > 0)[other].mean())}
        pairs[MEASURES[m]] = table
    out["pairs of real models by size of the average gap"] = pairs
    return out
