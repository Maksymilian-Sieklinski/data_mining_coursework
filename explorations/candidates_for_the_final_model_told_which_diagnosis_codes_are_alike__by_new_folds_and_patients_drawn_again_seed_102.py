"""The second part of candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101: the same test with patients dealt by another seed."""
from explorations.candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101 import one_seed

NAME = "candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_102"
MOTIVATED_BY = """naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
(B told) ranks <30 better than naive Bayes joined with kernels (B) on all folds, but its urgency is 0.00015 lower on average, so by its rule it does not take B's place. That amount is far smaller than the differences between folds (-0.0024 to
+0.0019), and the join of three told models (C) beats B in urgency on 4 of 5 folds only. About 106 models were compared on these 5 folds. More folds with unchanged models can decide this; ways of recording never seen for B told would not, because
B told is no candidate yet, and a join of four parts would be one more variant on the same folds."""
MODE = "BROAD"
QUESTION = """Patients are dealt into 5 new folds twice (seeds 101 and 102, as for B before), all models are trained with unchanged settings. Is C better than B in urgency, and does B told keep its better ranking of <30 without losing urgency?
Rules written before the run, for the 10 new folds of both seeds together (this script holds one seed, its partner the other):
(1) C is proposed as final model if its urgency is higher than that of B on at least 8 of 10 folds and the interval of the difference, with patients drawn again, lies above 0 for both seeds. Only a gain in the main score pays for three kinds of model.
(2) If not, B told is proposed if its ROC-AUC of <30 is higher than that of B on all 10 folds and its urgency, averaged over the 10 folds, is not lower.
(3) If neither, B stays, being the simplest and the only one already verified.
This is a second look at B told after a narrow failure, and the patients are the same as before, so it can reduce the luck of the folds, not the luck of designs chosen on these patients.
Expected: no difference in urgency anywhere, and better ranking of <30 for both told models on all 10 folds, because the knowledge changes only when patients return, which moves few patients across a cut-off.
Also asked: is a plain average of the parts as good as learned joining weights? Learned weights are needed only if they win at least 8 of 10 folds in urgency."""
MEMORY_GB = 10
GPU = True


def explore(X, y):
    return one_seed(X, y, 102)
