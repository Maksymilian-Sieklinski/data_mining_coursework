# Experiments

Tests of a hypothesis, oldest first. The entry format is defined in `CLAUDE.md`.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class.py
**Lectures:** 2 (penalties), 3 (logistic regression, loss matrices), 5 (validation)
**Compared with:** none
**Direction:** first model
**Researcher was in:** BROAD
**Motivated by:** nothing was known yet. A standard, untuned linear model that gives probabilities shows separately what is learned and what the final class choice does; a model without probabilities could not show this.

### Hypothesis
- What we expect: recall of `<30` is below 0.05 on every fold.
- Why we expect it: the model can rank `<30` patients better than chance (ROC-AUC above 0.55) and its probabilities are about right, but `<30` is so rare (11%) that its probability is almost never the largest of the three. The failure is in the final class choice, not in what the model learned.
- What result would prove it wrong: recall of 0.05 or more on any fold. The reason is wrong if ROC-AUC is 0.55 or less, if the probabilities are far from the observed shares, or if dividing the same probabilities by the class shares does not clearly raise recall.

### Setup
- Input features: all 47 columns. The 8 numeric columns are scaled to mean 0 and standard deviation 1. All others, including the three code columns, are one-hot encoded: about 706 columns in total. `?` is kept as its own category. In each column, categories with fewer than 50 training rows are merged into one, which unseen categories also use.
- Model: multinomial logistic regression (softmax).
- Training choices: L2 penalty at the library's default strength (`C` = 1), only to guarantee one solution when a category occurs in a single class. No balancing, because the effect of the imbalance is the question.
- Rows used: all

### Model selection
Nothing was chosen.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.396 | 0.397 | 0.396 | 0.397 | 0.396 | 0.396 |
| Urgency score, training | 0.406 | - | - | - | - | - |
| recall <30, validation | 0.040 | 0.039 | 0.044 | 0.037 | 0.038 | 0.040 |
| recall <30, training | 0.045 | - | - | - | - | - |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.617 | 0.839 | 0.711 | - | 0.699 |
| >30 | 0.508 | 0.372 | 0.430 | - | 0.660 |
| <30 | 0.384 | 0.040 | 0.072 | 0.048 | 0.669 |

Macro-F1: 0.404. Accuracy: 0.587.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 41,428 | 7,655 | 272 |
| >30 | 19,695 | 11,908 | 386 |
| <30 | 5,979 | 3,861 | 405 |

### Status
- **Prediction: Supported.** Recall of `<30` is between 0.037 and 0.044 on the 5 folds.
- **Reason: Confirmed.** The ranking is better than chance, the probabilities are about right, and changing only the class choice raises recall tenfold.

### Explanation
- Reason: the model ranks `<30` patients better than chance.
  Test: ROC-AUC on validation folds.
  Result: 0.669 (folds 0.654 to 0.678), above the limit of 0.55. Confirmed.
- Reason: its probabilities are about right, so the low values reflect how rare the class is.
  Test: sort validation patients by predicted probability of `<30` and compare each tenth with the observed share.
  Result: lowest tenth 0.027 predicted and 0.037 observed; highest tenth 0.295 and 0.263. Slightly too extreme at both ends, but close. Real `<30` patients get 0.45 for NO, 0.39 for `>30` and only 0.16 for `<30` on average. Confirmed.
- Reason: the failure is in the final class choice.
  Test: keep the trained model and divide its probabilities by the class shares before choosing.
  Result: recall of `<30` rises from 0.040 to 0.419, precision falls from 0.384 to 0.196, and the urgency score is 0.469 instead of 0.396. Confirmed. This is evidence for the reason, not a result to report as a model.
- **Overfitting as the main cause:** rejected. Training recall of `<30` is only 0.045, so the class is missed on training patients too. There is some overfitting in the ranking: ROC-AUC of `<30` is 0.703 in training and 0.669 in validation.
- Would more patients help? ROC-AUC of `<30` is 0.641 with 10% of the training patients, 0.655 with 30% and 0.669 with all. It was still rising.
- Which classes are hard to separate? ROC-AUC is 0.729 for `<30` against NO, 0.694 for `>30` against NO, but only 0.612 for `<30` against `>30`. The model mostly sees whether a patient returns, and much less when.
- What does the ranking of `<30` rest on? Training again without one group of columns gives ROC-AUC 0.636 without earlier visits, 0.643 without discharge disposition, 0.668 without administrative columns, 0.669 without demographics and 0.670 without diagnoses. The diagnosis columns therefore add nothing to the ranking of `<30` in this form, although they are most of the one-hot columns; for NO they do help a little (0.690 without, 0.699 with).
- The strongest weight of `<30` against NO in all folds is -5.5 for discharge code 11 (the patient died).

### Verified
Not needed

### Ideas this raises
- Choose the final class with cut-offs or costs instead of the largest probability.
- Find out why `<30` and `>30` are so hard to separate.
- Represent diagnoses in a way that generalises better than nearly 200 separate codes in each of the three columns.
