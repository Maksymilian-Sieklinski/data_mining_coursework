# The final model on the test file

**This is Max's solo model.** The combined model for the submission is in `teammates/draft/`.

**Used for the final model on 27 December 2026, when the user asked for it,** and once more afterwards for one contender (see the note at the end). It cannot be used again to choose or improve anything.

**Corrected on 28 December 2026.** The first run had a mistake: the kernel for when recognises training patients by their row number, and the test file is numbered from 0 like the training file. So every test patient got the evidence of an unrelated training patient. The script now gives the test rows numbers that no training row has, and was run again; the model and its settings did not change. All scores of the final model below are the corrected ones. The first run gave urgency 0.484 and ROC-AUC of `<30` 0.675. Cross-validation was not affected.

**Model:** `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`. Trained on all 91,589 training rows, with the settings verified before. No other model had been scored on the test file when this one was chosen and tested.
**Script:** `final/final_model_on_the_test_file.py`. Expectations and checks were written in it before the test file was opened. **Numbers:** `final/result_on_the_test_file.json`. **Predictions:** `final/predictions_test.csv`.
**Rehearsal:** the same script, with fold 1 in the place of the test file, gave urgency 0.5006, as saved for that fold (`final/rehearsal_on_fold_1.json`). It did not show the mistake, because the wrong evidence is only used if every scored row number also exists in the training rows. The corrected script gives the same fold 1 scores, to within 0.0002.
**Machine:** the corrected run was made on the PC. The notebook `teammates/final_model.ipynb` and the report come from the laptop, where the chosen factors differ slightly. Urgency and ROC-AUC of `<30` agree to three decimals, but some other numbers differ a little (417 `<30` patients found here, 421 there).

## Result on all 10,177 rows
The interval comes from 2,000 random draws of whole patients.

| Score | Test file | 95% interval | Cross-validation |
|---|---|---|---|
| Urgency score | 0.487 | 0.476 to 0.498 | 0.489 |
| ROC-AUC `<30` | 0.678 | 0.661 to 0.694 | 0.692 |
| Recall `<30` | 0.375 | 0.345 to 0.404 | 0.389 |
| Precision `<30` | 0.224 | 0.205 to 0.243 | 0.226 |
| Macro-F1 | 0.470 | 0.461 to 0.481 | 0.471 |
| Accuracy | 0.537 | 0.528 to 0.547 | 0.539 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.701 | 0.612 | 0.653 | - | 0.718 |
| >30 | 0.480 | 0.473 | 0.476 | - | 0.685 |
| <30 | 0.224 | 0.375 | 0.280 | 0.330 | 0.678 |

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 3,370 | 1,449 | 690 |
| >30 | 1,119 | 1,682 | 755 |
| <30 | 319 | 376 | 417 |

Always predicting NO gives urgency 0.234 and accuracy 0.541.

## Against what was expected
- **Urgency held:** expected 0.47 to 0.51. The cross-validated 0.489 lies inside the interval, so there is no clear sign that the choice of model was fitted to our folds. The test file shares patients with the training file (see below), so this check is weaker than it looks.
- **ROC-AUC of `<30` held, but near the low end:** expected 0.67 to 0.715. The cross-validated 0.692 lies inside the interval, close to its upper end.
- **Who is found: held.** See the first and fourth rows of the table below.
- **Age: held in direction.** `<30` is ranked better below 50 than from 70 years, but the gap is smaller than in cross-validation.
- **Chances are right:** the average chances of NO, `>30` and `<30` are 0.536, 0.351, 0.113; the real shares are 0.541, 0.349, 0.109.

| Group | Rows | Real `<30` | Found | False alarms | ROC-AUC `<30` |
|---|---|---|---|---|---|
| no earlier inpatient visit, sent home | 4,215 | 301 | 2 | 33 | 0.616 |
| no earlier inpatient visit, elsewhere | 2,488 | 270 | 111 | 415 | 0.658 |
| 1 to 3 earlier inpatient visits | 3,111 | 440 | 210 | 774 | 0.644 |
| 4 or more earlier inpatient visits | 363 | 101 | 94 | 223 | 0.591 |
| below 50 years | 1,560 | 172 | 65 | 208 | 0.702 |
| 50 to 70 years | 4,006 | 411 | 148 | 476 | 0.690 |
| from 70 years | 4,611 | 529 | 204 | 761 | 0.656 |

## Patients who are also in the training file
The test file was not split by patient: 4,476 of its rows belong to patients with a visit in the training file. This was only seen in the first run.

| Rows | Number | Urgency | ROC-AUC `<30` | Share of NO | Share of `<30` |
|---|---|---|---|---|---|
| Patients not in the training file | 5,701 | 0.461 | 0.710 | 0.762 | 0.042 |
| Patients also in the training file | 4,476 | 0.395 | 0.569 | 0.260 | 0.195 |

- **These two rows are not a fair comparison of new and known patients.** A patient with several visits is more likely to be in both files, and having several visits means having returned. So the division selects by the outcome itself: among new patients 76% are NO, against 54% in the whole file. That changes every score that depends on class shares, such as urgency.
- The overlap could have raised the result on all rows, but that result is not above cross-validation, where no patient is shared. How much it helped, if at all, cannot be told from this.
- For patients never seen before, cross-validation remains the better estimate, because its folds keep patients apart without selecting by outcome.

## Note: the closest contender was scored afterwards
After the result above, the user asked to score `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` too. It does not have the mistake described above. The comparison below uses the corrected predictions of the final model from the laptop, as in the report:

| Score | Contender | Final model | Difference | 95% interval |
|---|---|---|---|---|
| Urgency score | 0.489 | 0.487 | +0.002 | -0.004 to +0.007 |
| ROC-AUC `<30` | 0.682 | 0.678 | +0.005 | +0.001 to +0.008 |

It ranks `<30` better, as on all 5 folds; there is no clear difference in urgency. **The final model stays the same,** because it is simpler: it does not combine three different methods. The test file was not used to choose between them. The run was made outside the project, so its script and predictions are not kept here.
