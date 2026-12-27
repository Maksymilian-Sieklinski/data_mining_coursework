# The final model on the test file

**Used for the final model on 27 December 2026, when the user asked for it,** and once more afterwards for one contender (see the note at the end). It cannot be used again to choose or improve anything.

**Model:** `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`. Trained on all 91,589 training rows, with the settings verified before. No other model had been scored on the test file when this one was chosen and tested.
**Script:** `final/final_model_on_the_test_file.py`. Expectations and checks were written in it before the test file was opened. **Numbers:** `final/result_on_the_test_file.json`. **Predictions:** `final/predictions_test.csv`.
**Rehearsal:** the same script, with fold 1 in the place of the test file, gave urgency 0.5006, as saved for that fold (`final/rehearsal_on_fold_1.json`).

## Result on all 10,177 rows
The interval comes from 2,000 random draws of whole patients.

| Score | Test file | 95% interval | Cross-validation |
|---|---|---|---|
| Urgency score | 0.484 | 0.473 to 0.494 | 0.489 |
| ROC-AUC `<30` | 0.675 | 0.658 to 0.691 | 0.692 |
| Recall `<30` | 0.369 | 0.341 to 0.398 | 0.389 |
| Precision `<30` | 0.214 | 0.196 to 0.232 | 0.226 |
| Macro-F1 | 0.467 | 0.457 to 0.477 | 0.471 |
| Accuracy | 0.534 | 0.524 to 0.543 | 0.539 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.708 | 0.600 | 0.649 | - | 0.718 |
| >30 | 0.478 | 0.483 | 0.480 | - | 0.685 |
| <30 | 0.214 | 0.369 | 0.271 | 0.322 | 0.675 |

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 3,303 | 1,474 | 732 |
| >30 | 1,065 | 1,717 | 774 |
| <30 | 300 | 402 | 410 |

Always predicting NO gives urgency 0.234 and accuracy 0.541.

## Against what was expected
- **Urgency held:** expected 0.47 to 0.51. The cross-validated 0.489 lies inside the interval, so there is no clear sign that the choice of model was fitted to our folds. The test file shares patients with the training file (see below), so this check is weaker than it looks.
- **ROC-AUC of `<30` held, but near the low end:** expected 0.67 to 0.715. The cross-validated value lies just above the interval, so ranking of `<30` may be slightly worse than we thought.
- **Who is found: held.** See the first and fourth rows of the table below.
- **Age: held in direction.** `<30` is ranked better below 50 than from 70 years, but the gap is smaller than in cross-validation.
- **Chances are right:** the average chances of NO, `>30` and `<30` are 0.536, 0.353, 0.112; the real shares are 0.541, 0.349, 0.109.

| Group | Rows | Real `<30` | Found | False alarms | ROC-AUC `<30` |
|---|---|---|---|---|---|
| no earlier inpatient visit, sent home | 4,215 | 301 | 1 | 27 | 0.611 |
| no earlier inpatient visit, elsewhere | 2,488 | 270 | 110 | 459 | 0.646 |
| 1 to 3 earlier inpatient visits | 3,111 | 440 | 207 | 797 | 0.649 |
| 4 or more earlier inpatient visits | 363 | 101 | 92 | 223 | 0.589 |
| below 50 years | 1,560 | 172 | 60 | 184 | 0.692 |
| 50 to 70 years | 4,006 | 411 | 141 | 502 | 0.691 |
| from 70 years | 4,611 | 529 | 209 | 820 | 0.655 |

## Patients who are also in the training file
The test file was not split by patient: 4,476 of its rows belong to patients with a visit in the training file. This was only seen in this run.

| Rows | Number | Urgency | ROC-AUC `<30` | Share of NO | Share of `<30` |
|---|---|---|---|---|---|
| Patients not in the training file | 5,701 | 0.458 | 0.702 | 0.762 | 0.042 |
| Patients also in the training file | 4,476 | 0.391 | 0.569 | 0.260 | 0.195 |

- **These two rows are not a fair comparison of new and known patients.** A patient with several visits is more likely to be in both files, and having several visits means having returned. So the division selects by the outcome itself: among new patients 76% are NO, against 54% in the whole file. That changes every score that depends on class shares, such as urgency.
- The overlap could have raised the result on all rows, but that result is not above cross-validation, where no patient is shared. How much it helped, if at all, cannot be told from this.
- For patients never seen before, cross-validation remains the better estimate, because its folds keep patients apart without selecting by outcome.

## Note: the closest contender was scored afterwards
After the result above, the user asked to score `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` too. It did better than the final model, by more than the 0.001 seen in cross-validation:

| Score | Contender | Final model | Difference | 95% interval |
|---|---|---|---|---|
| Urgency score | 0.489 | 0.484 | +0.005 | -0.001 to +0.011 |
| ROC-AUC `<30` | 0.682 | 0.675 | +0.007 | +0.002 to +0.012 |

It ranks `<30` better, as on all 5 folds; its lead in urgency is not clear. **The final model stays the same,** because it is simpler: it does not combine three different methods. The test file was not used to choose between them. The run was made outside the project, so its script and predictions are not kept here.
