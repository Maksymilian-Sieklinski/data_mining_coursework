"""Folds 3 to 5 of the test that is described and written in the script for folds 1 and 2."""
from explorations.gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2 import study

NAME = "gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_3_and_4_and_5"
MOTIVATED_BY = """`level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2` and its folds 3 to 5: the level from medical columns raises urgency of the joined model by 0.0054 on
all folds, but its log loss does not move, F1 of >30 rises and F2 of <30 falls. A better level should lower the log loss. The gain may therefore be one shift from <30 to >30 that every new way
needs, which is only another choice of cut-offs. This must be settled before the repair is recommended; more ways to guess a level would be read wrongly without it."""
MODE = "FOCUS"
QUESTION = """How much of the gain in urgency remains when (a) every new way gets the same class factors, the average of the factors of the other ways, and (b) the untouched and the repaired model both get cut-offs chosen on the
other ways left out? Expected for the joined model: the common shift gives more than half of the gain on average, and with new cut-offs for both the repaired model is no longer better on all folds. Expected for logistic regression with all columns,
whose log loss did fall: the common shift gives less than half, and the repaired model stays better on all folds with new cut-offs. Also: how many patients without outcomes the repair needs (expected: 100 are enough for 80% of its gain)."""
MEMORY_GB = 7
GPU = True
FOLDS = (2, 3, 4)


def explore(X, y):
    return study(X, y, FOLDS)
