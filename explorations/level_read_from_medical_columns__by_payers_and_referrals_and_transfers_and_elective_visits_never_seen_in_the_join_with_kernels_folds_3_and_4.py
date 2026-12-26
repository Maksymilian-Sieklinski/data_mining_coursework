"""Another part of the test that is described and written in the script for folds 1 and 2."""
from explorations.level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2 import study

NAME = "level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_3_and_4"
MOTIVATED_BY = """`gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2` and its folds 3 to 5: the level from medical columns raises urgency on new ways on all folds, and a common shift
explains only 41% of it. But the repair was found and scored on the same nine ways, so it may fit only them. The main agent asked for groups it was not found on, in the candidate for the final model, the join of naive Bayes and kernels."""
MODE = "FOCUS"
QUESTION = """Does the unchanged repair (class factors that give a group the average prediction of a logistic regression without the five administrative columns, learned without outcomes) help on groups left out of training that it was not found on?
COUNTING groups, where the label is an office entry: (1) the nine payer codes with at least 900 patients, together; (2) admission by physician or clinic referral (sources 1 and 2), together.
CONTROLS, where patients really differ: (3) transferred in from a hospital, nursing or other facility (sources 4, 5, 6); (4) elective visits (type 3). Empty codes are not used, because empty fields defined the nine ways; the emergency room and
emergency type are not used, because over half of all rows would leave the training set.
Confirmed for a counting set if urgency rises on all 5 folds AND beats one common shift on average and on at least 4 folds. Both sets confirmed: the repair holds in general. One: partly. None: it does not carry over beyond empty fields.
In the controls it should not raise urgency on all 5 folds. If it does, the reason (administrative values push the level by accident, real differences of patients do not) is not supported.
Expected: both counting sets are confirmed, but with a smaller gain (about 0.002) than on the ways (0.005), because one unknown value among known administrative values misleads the level less. The five columns left out by the medical model stay the same,
since payer, source and type are already among them."""
MEMORY_GB = 10
GPU = True
FOLDS = (2, 3)


def explore(X, y):
    return study(X, y, FOLDS)
