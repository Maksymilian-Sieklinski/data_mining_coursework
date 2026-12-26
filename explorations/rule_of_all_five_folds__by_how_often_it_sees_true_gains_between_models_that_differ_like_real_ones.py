"""How often does our rule (higher on all 5 folds) see a truly better model, why did the model told which diagnosis codes are alike not gain urgency, and which question do real gains come from?"""
import numpy as np
import torch

from common.data import CLASSES
from common.folds import SEED
from common.predictions import load
from explorations.models_already_trained__by_whether_added_knowledge_predicts_their_urgency import different, ranks, rescaled
from explorations.urgency_score__by_added_knowledge_of_whether_and_when_patients_return import DEV, MEASURES, MODEL, STEP, count, draw, evidence, gains, judged, score, table, tensor

NAME = "rule_of_all_five_folds__by_how_often_it_sees_true_gains_between_models_that_differ_like_real_ones"
MOTIVATED_BY = """models_already_trained__by_whether_added_knowledge_predicts_their_urgency: the curve holds for real models (slope 1.03, average error 0.0018), but three things are open. Real pairs with small gaps differ more from fold to fold
(0.0025 to 0.003) than models that only gain evidence (0.0015 to 0.002), so the needed gain found in urgency_score__by_added_knowledge_of_whether_and_when_patients_return is too small for real comparisons. Real gaps are 0.0018 larger than
predicted, always in the same direction. And the straight line through real models gives when more weight than whether, the opposite of the curve, although their ROC-AUCs are correlated 0.80. More models would not settle these."""
MODE = "FOCUS"
QUESTION = """(1) Two models each get their own evidence, so that their log-odds differ as much as those of real tied models, and one truly knows more. How often is it higher on all 5 folds, and how often is one of two equal models?
(2) Why did the told model not gain urgency? Reasons that can fail: the expected gain is smaller than chance moves the difference; cut-offs chosen anew hide it (then it appears with common cut-offs);
the ranking improves far from the cut-off (then F2 of <30 improves for other shares of patients called <30, but not near the share used).
(3) If a weaker real model takes over only the best model's answer to whether, or only to when, which closes more of the gap? No evidence is needed for this.
(4) Where do the extra 0.0018 come from: from evidence being spread evenly (then evidence for one patient in five closes the difference), or from the joined models scoring above what their own chances promise (then weaker models do not)?
Expected: (1) a true gain of 0.001 passes in fewer than 1 in 5 repetitions, equal models in about 1 in 16, counting both directions, and 80% needs about 0.005. (2) The first reason. (3) Whether closes more. (4) No expectation."""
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
TOLD = "naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
THREE = "naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"
LOGISTIC = "logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs"
GPU = True
MEMORY_GB = 8
REPEATS = 200
MORE = [0.0, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3]        # strength of the true advantage, in both questions
FIXED = np.array([[17, 60]])                                              # logarithms 0.425 and 1.5, in steps: what the best model chose
NEAR = np.array([(a, b) for a in range(11, 24, 2) for b in range(54, 67, 2)])


def urgency_at(p, y, fold, steps, K):
    """Average over cut-offs, for each fold."""
    return score(count(p, y, fold, steps, K)).mean(0).cpu().numpy()


def f2_if_called(p, y, fold, K, share):
    """F2 of <30 in each fold when the given share of patients, those with the highest chance, are called <30."""
    out = []
    for k in range(K):
        v, t = p[fold == k, 2], y[fold == k] == 2
        top = torch.argsort(v, descending=True)[: int(share * len(v))]
        out.append(float(5 * t[top].sum() / (4 * t.sum() + len(top))))
    return np.array(out)


def by_fold(d):
    return {"average": float(np.mean(d)), "each fold": np.asarray(d).tolist()}


def explore(X, y):
    saved = load(MODEL).loc[X.index]
    real, folds = tensor([CLASSES.index(v) for v in y], torch.long), np.unique(saved["fold"])
    K, fold, everyone = len(folds), tensor(np.searchsorted(folds, saved["fold"]), torch.long), torch.ones_like(real, dtype=torch.bool)
    quick, sig = len(y) < 20000, torch.sigmoid
    times, some = (4, 2) if quick else (REPEATS, 40)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    normal = lambda: torch.randn(len(y), generator=gen, device=DEV, dtype=torch.float64)
    z = {n: rescaled(n, X, real, fold, K)[0] for n in different(USES[:2] + [MODEL, TOLD, THREE, LOGISTIC] if quick else USES, X)}
    own = {n: judged(sig(w), sig(e), real, fold, K)[0] for n, (w, e) in z.items()}
    w0, e0 = z[MODEL]
    out = {"models": len(z)}

    # 1. The rule, for pairs that differ like real ones.
    rule = {}
    for pair, other in (("the told model", TOLD), ("the join of three models", THREE)):
        # when is compared among patients who are asked it: weighted by the chance of returning
        dw, de = z[other][0] - w0, z[other][1] - e0
        weight = sig(w0) / sig(w0).sum()
        size = [float(dw.std()), float(((de - (de * weight).sum()) ** 2 * weight).sum().sqrt())]
        one, two = {x: [] for x in MORE}, {x: [] for x in MORE}
        same, changed = {x: ([], []) for x in MORE}, []
        for r in range(times):
            t, soon = draw(sig(w0), sig(e0), gen)
            noise = [normal() for _ in range(4)]
            for x in MORE:
                part = []
                for sign, (n1, n2) in ((-1, noise[:2]), (1, noise[2:])):
                    s1, s2 = (float(np.sqrt(max((s * s + sign * x * x) / 2, 0.0))) if x < s else (x if sign > 0 else 0.0) for s in size)
                    part.append((sig(w0 + evidence(t > 0, s1, n1)), sig(e0 + evidence(soon, s2, n2))))
                one[x].append(judged(*part[0], t, fold, K)[0])
                two[x].append(judged(*part[1], t, fold, K)[0])
                for v, q in zip(same[x], part):
                    v.append(urgency_at(table(*q), t, fold, FIXED, K))
                if x == 0:
                    a, b = ((table(*q) * tensor([1.0, np.exp(17 * STEP), np.exp(60 * STEP)])).argmax(1) for q in part)
                    changed.append(float((a != b).double().mean()))
        a, b = ((table(sig(v[0]), sig(v[1])) * tensor([1.0, np.exp(17 * STEP), np.exp(60 * STEP)])).argmax(1) for v in (z[MODEL], z[other]))
        rows = {}
        for x in MORE:
            g = np.array(same[x][1]) - np.array(same[x][0])
            rows[str(x)] = {**gains(one[x], two[x]), "urgency with the same fixed cut-offs": {"gain": float(g.mean()), "spread of one fold's gain": float(g.std(0, ddof=1).mean()), "spread of the average gain": float(g.mean(1).std(ddof=1)), "higher on all folds": float((g > 0).all(1).mean())}}
        real_gap = own[other] - own[MODEL]
        need = {}
        for m in ("urgency", "ROC-AUC <30", "minus log loss"):
            for share in (0.5, 0.8):
                pts = [(rows[str(x)][m]["higher on all folds"], rows[str(x)]["urgency"]["gain"], rows[str(x)]["ROC-AUC <30"]["gain"]) for x in MORE]
                found = next(((a_, b_) for a_, b_ in zip(pts, pts[1:]) if a_[0] < share <= b_[0]), None)
                need[f"{m}, {share}"] = None if found is None else [float(np.interp(share, [found[0][0], found[1][0]], [found[0][i], found[1][i]])) for i in (1, 2)]
        rule[pair] = {"spread of the difference in log-odds, whether and when": size, "patients given another class with the same cut-offs, real and simulated": [float((a != b).double().mean()), float(np.mean(changed))],
                      "spread of the real gap over the folds, urgency": float(real_gap[:, 0].std(ddof=1)), "true advantage": rows, "true gain in urgency and in ROC-AUC <30 needed to pass": need}
    out["1. how often the rule sees a true gain"] = rule

    # 2. The told model.
    p0, p1 = table(sig(w0), sig(e0)), table(*map(sig, z[TOLD]))
    told = {"gain in " + m: by_fold(own[TOLD][:, i] - own[MODEL][:, i]) for i, m in enumerate(MEASURES)}
    told["gain in urgency as published"] = by_fold([score(torch.bincount(real[fold == k] * 3 + tensor([CLASSES.index(v) for v in load(TOLD).loc[X.index]["predicted"]], torch.long)[fold == k], minlength=9).view(3, 3).double()).item()
                                                     - score(torch.bincount(real[fold == k] * 3 + tensor([CLASSES.index(v) for v in saved["predicted"]], torch.long)[fold == k], minlength=9).view(3, 3).double()).item() for k in range(K)])
    told["gain in urgency, same fixed cut-offs"] = by_fold(urgency_at(p1, real, fold, FIXED, K) - urgency_at(p0, real, fold, FIXED, K))
    told["gain in urgency, average over 49 pairs of cut-offs near those"] = by_fold(urgency_at(p1, real, fold, NEAR, K) - urgency_at(p0, real, fold, NEAR, K))
    told["gain in F2 <30 by share of patients called <30"] = {str(s): by_fold(f2_if_called(p1, real, fold, K, s) - f2_if_called(p0, real, fold, K, s)) for s in (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)}
    told["share of patients called <30, best model and told model"] = [float((load(n).loc[X.index]["predicted"] == "<30").mean()) for n in (MODEL, TOLD)]
    goal = ranks(z[TOLD][0], real > 0, everyone, fold, K), ranks(z[TOLD][1], real == 2, real > 0, fold, K)

    def matched(w, e, goal, part, n):
        """Urgency after evidence, given to a part of the patients, has raised both ROC-AUCs to the goal."""
        sets = [(normal(), normal(), torch.rand(len(y), generator=gen, device=DEV, dtype=torch.float64) < part, torch.rand(len(y), generator=gen, device=DEV, dtype=torch.float64) < part,
                 torch.where(real > 0, real == 2, torch.rand(len(y), generator=gen, device=DEV, dtype=torch.float64) < sig(e))) for _ in range(n)]
        add_w, add_e = lambda d, s: w + evidence(real > 0, d, s[0]) * s[2], lambda d, s: e + evidence(s[4], d, s[1]) * s[3]
        d = []
        for add, truth, asked, g, now in ((add_w, real > 0, everyone, goal[0], w), (add_e, real == 2, real > 0, goal[1], e)):
            low, high = 0.0, 6.0
            if ranks(now, truth, asked, fold, K) >= g:
                d.append(0.0)
                continue
            for _ in range(16):
                mid = (low + high) / 2
                low, high = (mid, high) if np.mean([ranks(add(mid, s), truth, asked, fold, K) for s in sets[:5]]) < g else (low, mid)
            d.append(mid)
        return d, np.array([judged(sig(add_w(d[0], s)), sig(add_e(d[1], s)), real, fold, K)[0][:, 0] for s in sets])

    d, after = matched(w0, e0, goal, 1.0, some)
    told["expected gain in urgency from evidence that gives the same ROC-AUCs"] = {"strengths": d, "average": float(after.mean() - own[MODEL][:, 0].mean()), "standard error": float(after.mean(1).std(ddof=1) / np.sqrt(len(after))), "spread of the average": float(after.mean(1).std(ddof=1))}
    out["2. the told model against the same model without the knowledge"] = told

    # 3. One question taken over from the best model.
    rows = {}
    for n, (w, e) in z.items():
        if n == MODEL:
            continue
        a, b = judged(sig(w0), sig(e), real, fold, K)[0], judged(sig(w), sig(e0), real, fold, K)[0]
        gap = own[MODEL] - own[n]
        rows[n] = {"gap in urgency": float(gap[:, 0].mean()), "closed by whether": float((a - own[n])[:, 0].mean()), "closed by when": float((b - own[n])[:, 0].mean()), "ROC-AUC of whether and of when behind by": [float(gap[:, 1].mean()), float(gap[:, 2].mean())]}
    far = [r for r in rows.values() if 0.005 < r["gap in urgency"] < 0.04]
    swap = {"each model": rows}
    if len(far) > 5:
        W, E = (np.array([r[k] for r in far]) for k in ("closed by whether", "closed by when"))
        behind = np.array([r["ROC-AUC of whether and of when behind by"] for r in far])
        swap["models 0.005 to 0.04 behind"] = {"models": len(far), "average gap": float(np.mean([r["gap in urgency"] for r in far])), "average closed by whether, by when": [float(W.mean()), float(E.mean())], "whether closes more": int((W > E).sum()),
                                              "average ROC-AUC behind, whether and when": behind.mean(0).tolist(), "urgency per 0.01 ROC-AUC, whether and when": [float(W.sum() / behind[:, 0].sum() / 100), float(E.sum() / behind[:, 1].sum() / 100)]}
    out["3. one question answered by the best model"] = swap

    # 4. The extra urgency of the best model.
    firsts = [MODEL, TOLD, THREE, LOGISTIC, *[n for n in z if n.startswith(("pca_then_kernel", "naive_bayes_then_kernel", "ridge_then_kernel", "multilayer_perceptrons_16", "categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed", "logistic_regression_for_returning_then"))]]
    own_chances = {}
    for n in firsts:
        w, e = z[n]
        s = []
        for _ in range(some):
            t, _ = draw(sig(w), sig(e), gen)
            s.append(judged(sig(w), sig(e), t, fold, K)[0].mean(0))
        s = np.array(s)
        own_chances[n] = {m: [float(own[n][:, i].mean()), float(s[:, i].mean()), float(own[n][:, i].mean() - s[:, i].mean()), float(s[:, i].std(ddof=1))] for i, m in enumerate(MEASURES)}
    form, best = {}, (ranks(w0, real > 0, everyone, fold, K), ranks(e0, real == 2, real > 0, fold, K))
    for n in firsts[3:]:
        gap = float(own[MODEL][:, 0].mean() - own[n][:, 0].mean())
        form[n] = {"real gap": gap, **{f"predicted, evidence for a share of {part}": float(matched(*z[n], best, part, max(some // 2, 2))[1].mean() - own[n][:, 0].mean()) for part in (1.0, 0.2)}}
    out["4. the extra urgency of the best model"] = {"real, promised by the model's own chances, difference, spread of the promise": own_chances, "form of the evidence": form}
    return out
