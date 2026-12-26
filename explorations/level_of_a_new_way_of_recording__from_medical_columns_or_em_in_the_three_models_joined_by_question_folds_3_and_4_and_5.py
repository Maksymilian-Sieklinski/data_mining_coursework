"""Folds 3 to 5 of the test that is described and written in the script for folds 1 and 2."""
from explorations.level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2 import study

NAME = "level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_3_and_4_and_5"
MOTIVATED_BY = """`level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties`: for logistic regression, giving a new way the average prediction of a model without
administrative columns raises urgency on all folds (0.451 to 0.459), half of what two numbers learned from outcomes give, while EM only does harm. The best joined model loses 0.0238 on new ways, half of it level, and errs in the
same direction in the large ways. If the repair works there too, the best model becomes sturdier without any outcome. More variants of EM were the alternative, but its smoothing chose to switch it off."""
MODE = "FOCUS"
QUESTION = """Three models joined by question, on ways of recording left out of training: how much urgency comes back when the level of a way is set, from its training patients without outcomes, to the average prediction of a logistic
regression without administrative columns? Expected: urgency rises on every fold by at least 0.004, a third of the 0.0119 that two numbers learned from outcomes win back; the old shares do nearly as well; EM and the plain average
harm on every fold. Control: when the join knows the way, the same step lowers urgency, because there the administrative columns say something true about the level."""
MEMORY_GB = 7
GPU = True
FOLDS = (2, 3, 4)


def explore(X, y):
    return study(X, y, FOLDS)
