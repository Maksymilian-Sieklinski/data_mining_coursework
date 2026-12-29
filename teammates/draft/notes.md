# Material for later sections

## Data
- History / leakage: other visits of a patient are not used. "Removing the obvious cases was not enough, so we use only the current visit." (Meyer: 408 visits after a `NO`, 70% of the gain disappears; Ali: 119 more contradictory visits after the first fix)

- Running on the PC (checks/columns.py): Ali's columns and filled missing values in our final model. Fill in the red "later" parts of section 2 from checks/columns.json
- Moved out of this section: rank by risk of returning loses most of the ability to tell `<30` from `>30` (Max); about 6% of the difference between `<30` and `>30` can be explained (Max, linear models); models do worse on ways of recording never seen (Max, a limitation)
- 44% of test visits belong to patients who are also in training: goes to validation and test sections. A random 10% of the training visits gives 42%

## Methodology
- Naive Bayes pairs: worked example. `<30` patients sent to rehabilitation: no earlier inpatient visit 346 counted, 250 expected; four or more 19 counted, 49 expected (Meyer)
- Kernels do use combinations (Max, kernel cut after two columns). AUC of `<30`: single columns 0.6761, up to pairs 0.6832, up to three 0.6843, full kernel 0.6844. So pairs give 0.0071 of the 0.0083 gain
- The two models learn different things: average beats both in every fold (log-loss 0.8527 against 0.8568 and 0.8555); two kernel models averaged do not gain (Meyer)

## Model training and validation
- Text for five-fold cross-validation: we split the patients into five parts, train on four, predict the fifth, and repeat until every patient has been predicted once.
- Every patient is either in the training folds or in the validation fold, never in both. How: folds are made from patient numbers, not from visits, so all visits of a patient move together. The patient number is used only for this and is never an input.
- Why: 14,722 patients have more than one visit.

- Decided: split by patient. Support: Meyer's final model scores 0.8527 split by patient and 0.8522 split by visit, although 40% of the scored visits then share a patient with training. So the choice hardly changes the score, and we use the stricter one

## To run for the merged report
(No new tests for now, as the user asked)
- Merge limit for rare values: 20 beat 50, 100 and 200 and is the lowest tried. Test 5 and 10
- Why do extra columns that repeat others make the model worse? Score naive Bayes and the kernels separately
- The final run uses a merge limit of 20 instead of Meyer's 50
- The final model must be run again with the ten disease columns (38 inputs). All scores in the draft so far come from Meyer's 28 inputs
- Chosen against random pairs; how much data the pairs need; one setting at a time; results by age, sex and race (Ali's checks on our model)
- New results table for the introduction

### Found while writing Methodology
Must run
- All models of Table "steps" with the 38 inputs and merge limit 20, and choose the factors again. 38 columns form 703 pairs instead of 378, so test the number of pairs again (200, 300, 400)
- Similar illnesses in our model, judged by log-loss. Max left them out because of the urgency score, but log-loss of `when` got better by 0.0008 in all folds
Should run
- 200 random pairs against the 200 chosen ones (Ali's control, on our naive Bayes)
- Final model with learned joining weights (decided: used, because 0.0003 better in all folds). Run it on our inputs
- 10,000 sampled patients instead of 5,000: 0.0003 better in all folds, so the same rule applies

Could run (now taken from Max's version of the model)
- Whether/when kernels against one kernel for three classes. Max: AUC of `<30` 0.6856 against 0.6846, without pair evidence
- Rank `<30` against `>30` by the chance of returning, with our final model. Fold 1 only: 0.525 against 0.644
- Kernel cut after single columns and after pairs

## Open for the team
- Final model (now: naive Bayes and whether/when kernels)
- Scores: log-loss, macro-F1 and AUC instead of the urgency score
