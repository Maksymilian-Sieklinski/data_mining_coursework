"""The second part of naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_1_and_2: the same test on the other three folds."""
from explorations.naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_1_and_2 import some_folds

NAME = "naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_3_and_4_and_5"
MOTIVATED_BY = """candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101 and its partner with seed 102: by the rule written before them, naive Bayes joined with kernels, both told which codes are
alike (B told), is proposed as final model instead of the same model without the knowledge (B): it ranks <30 better on all 10 new folds and does not lose urgency. It was never tried on ways of recording it had not seen. The knowledge kept 84% of its
gain there in the join of three models, but there a linear model carried most of it, here a kernel does, and the kernels are the part that suffers most on new ways. This can still overturn the proposal; giving the plain average of the two parts an
experiment of its own is the alternative, but it would not change which parts go into the model."""
MODE = "FOCUS"
QUESTION = """Does naive Bayes joined with kernels keep the gain from knowing which codes are alike when all patients with one way of recording are left out of training?
Rules written before the run, for all 5 folds together (this script holds folds 3, 4 and 5, its partner the others). B and the join of three told models (C) are read from their own runs on the same patients.
(1) The proposal of B told is withdrawn in favour of B if on ways never seen its urgency is lower than that of B on all 5 folds, or if its gain in ROC-AUC of <30 over B is below a quarter of the gain on the same patients with known ways.
(2) It is withdrawn in favour of C if C has the higher urgency on ways never seen on all 5 folds.
(3) Otherwise the proposal stands. The plain average may replace the learned weights if it is not worse in urgency on ways never seen on all 5 folds.
Expected: at least half of the gain in ROC-AUC of <30 is kept and urgency ties, because the places of the codes are learned from illnesses and care, which a way of recording hardly changes."""
MEMORY_GB = 10
GPU = True


def explore(X, y):
    return some_folds(X, y, [3, 4, 5])
