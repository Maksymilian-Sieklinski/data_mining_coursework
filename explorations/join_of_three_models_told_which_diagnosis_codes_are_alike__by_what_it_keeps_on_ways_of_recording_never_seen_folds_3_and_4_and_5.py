"""The second part of join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2: the same test on the other three folds."""
from explorations.join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2 import some_folds

NAME = "join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_3_and_4_and_5"
MOTIVATED_BY = """naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
(C) ranks <30 better than the same join without that knowledge (A) and than naive Bayes joined with kernels (B) on all folds, but urgency ties. A and B were tried on ways of recording never seen, C was not. The profiles of the codes use payer,
specialty and weight, the very columns that define a way, so C could lose its lead exactly there. This comes before giving the knowledge to B, because knowledge that is lost on new ways would not be worth adding."""
MODE = "BROAD"
QUESTION = """Does C keep its lead in ranking <30 over A and B when all patients with one way of recording are left out of training, and is any loss due to payer, specialty, weight, type and source of admission in the profiles of the codes?
Rules written before the run, for all 5 folds together (this script holds folds 3, 4 and 5, its partner folds 1 and 2):
(1) The knowledge carries over if ROC-AUC of <30 on ways never seen is higher than that of A on all 5 folds and the average gain is at least half of the gain on the same patients with known ways. It is lost if the gain is below a quarter.
(2) C is favoured as final model over B if on ways never seen its urgency is higher on all 5 folds, or ROC-AUC of <30 and log loss are both better on all 5 folds. If C is worse than B in urgency on all 5 folds, or the knowledge is lost, B is
favoured, because it is simpler. Otherwise new ways do not decide, and the ranking on known ways stands against simplicity.
Expected: it carries over. How serious an illness is, and which care it needs, is much the same wherever it is recorded, and without payer and weight the profiles lost nothing on known ways.
That reason is wrong if profiles without the five columns that define the ways gain clearly more on new ways (on all folds) than the usual profiles."""
USES = ["naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs"]
MEMORY_GB = 9
GPU = True


def explore(X, y):
    return some_folds(X, y, [3, 4, 5])
