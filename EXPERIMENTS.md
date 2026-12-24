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

## linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class

**Script:** experiments/linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class.py
**Lectures:** 1 (linear regression), 2 (ridge), 3 (classification)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Linear and polynomial regression
**Researcher was in:** BROAD
**Motivated by:** the first model is the only reference. Changing only its loss shows what squared error does before anything is tuned; tuning at once would have mixed the two effects.

### Hypothesis
- What we expect: ROC-AUC of `<30` is lower than that of the first model on every fold.
- Why we expect it: (a) a straight line must add risks, while real risks combine more like multiplied odds, so it goes below 0 for low-risk patients and is too low for the highest-risk ones; (b) squared error lets the few patients with extreme visit counts pull the weights, because a line cannot level off.
- What result would prove it wrong: ROC-AUC of `<30` equal or higher on any fold. Reason (a) is wrong if under 1% of outputs are below 0 and the top tenth is not under-predicted; (b) is wrong if limiting the visit counts does not shrink the gap.

### Setup
- Input features: exactly those of the first model. The 8 numbers are scaled, all other columns one-hot encoded, `?` is its own category, and categories under 50 training rows are merged (about 706 columns).
- Model: one linear regression per class on a 0/1 target, solved with the normal equations.
- Training choices: ridge penalty 1, which is negligible for 73,000 rows; it is only there because full one-hot columns make `XᵀX` non-invertible. The intercept is not penalised. The largest output is the predicted class. No balancing, as in the compared model.
- Rows used: all

### Model selection
Nothing was chosen.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.379 | 0.377 | 0.376 | 0.381 | 0.380 | 0.380 |
| Urgency score, training | 0.388 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | -0.018 | -0.020 | -0.020 | -0.015 | -0.016 | -0.017 |
| ROC-AUC <30, validation | 0.670 | 0.678 | 0.679 | 0.655 | 0.664 | 0.673 |
| ROC-AUC <30, training | 0.701 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.000 | -0.000 | +0.000 | +0.000 | -0.001 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.608 | 0.855 | 0.710 | - | 0.695 |
| >30 | 0.505 | 0.345 | 0.410 | - | 0.653 |
| <30 | 0.386 | 0.013 | 0.025 | 0.016 | 0.670 |

Macro-F1: 0.382. Accuracy: 0.583.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 42,182 | 7,075 | 98 |
| >30 | 20,838 | 11,040 | 111 |
| <30 | 6,366 | 3,748 | 131 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is the same (0.670 against 0.669) and the folds disagree (-0.0008 to +0.0016).
- **Reason: Partly confirmed.** Extreme visit counts do hurt, but only the ranking of `>30`; high-risk patients are not under-predicted.

### Explanation
- Reason (a): a line goes below 0 and is too low at the top.
  Test: share of outputs below 0; mean output against observed share by tenth.
  Result: 2.7% of `<30` outputs are below 0, and the lowest tenth gets 0.008 where 0.040 is observed. The highest tenth is not too low (0.279 predicted, 0.266 observed). The bend is only at the low end and does not disturb the order: the rank correlation with logistic regression is 0.979. Rejected as a reason for worse ranking.
- Reason (b): extreme visit counts pull the line.
  Test: train both models again with log(1 + count) for the three visit counts.
  Result: `<30` has no gap to shrink (0.6702 and 0.6703). For `>30`, where linear regression is worse on every fold (-0.0059 to -0.0075), the gap falls from 0.007 (0.6528 against 0.6596) to 0.003 (0.6588 against 0.6619). Confirmed for `>30` only.
- Reason (added after the first run): `>30` is the class that levels off, and a line cannot.
  Test: mean observed share and output by total earlier visits; ROC-AUC of `>30` by number of visits.
  Result: the observed share of `>30` rises from 0.28 with no visits to 0.50 with 5-6 and 0.53 with 15 or more. The line continues to 0.73 and gives NO an output of -0.08; logistic regression stops at 0.58. The gap in ROC-AUC of `>30` is 0.002 without visits (0.635 against 0.637), 0.004 with 1-3, and 0.025 with 4 or more (0.584 against 0.609). Confirmed.
- **Squared error is worse at telling `<30` from `>30`:** rejected. The two models seem to differ (0.581 against 0.612) only if one is ranked by the difference of its outputs and the other by their ratio. By ratio both get 0.614 and 0.612; by difference 0.581 and 0.576. Training on this pair only gives 0.618 (linear) and 0.617 (logistic).
- Why is urgency lower (0.379 against 0.396)? Recall of `<30` falls from 0.040 to 0.013. This is the final choice: judged against the class averages instead, both reach nearly the same urgency (0.459 and 0.460).

### Verified
Not needed

### Ideas this raises
- Compare the two losses again with tuned penalties and the same cut-offs.
- Give the visit counts a shape that can level off.
- Always compare pairs of classes by the ratio of the two outputs.

## ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (ridge), 3 (cut-offs), 5 (validation)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Linear and polynomial regression
**Researcher was in:** BROAD
**Motivated by:** untuned linear regression ranked `<30` as well as logistic regression and lost urgency only through the final choice. A fair comparison needs both parts tuned; it is also the reference for every feature map that follows.

### Hypothesis
- What we expect: a lower urgency score than logistic regression on every fold, by less than 0.01.
- Why we expect it: what cut-offs cannot repair is the worse ranking of `>30`, so the loss should be in the F1 of `>30` and not in the F2 of `<30`.
- What result would prove it wrong: urgency equal or higher on any fold, or lower by 0.01 or more on average. The reason is wrong if the F1 of `>30` is not lower, or if the F2 of `<30` loses more.

### Setup
- Input features: as in both compared experiments.
- Model: ridge regression on three 0/1 targets.
- Training choices: penalty and cut-offs are chosen together, as for the logistic regression. Outputs are raised to at least 0.001 before the factors are applied.
- Rows used: all

### Model selection
- What was being chosen: the ridge penalty, and the factors for `>30` and `<30` (NO is fixed at 1).
- Values tried: penalty 1, 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000; factors on a coarse and then a fine grid.
- How the winner was picked: highest urgency score of the held-out predictions of 3 inner patient splits, each penalty with its own best factors.
- Winner in each of the 5 folds: penalty 300 in all five. Factors 1.49 for `>30`, and 3.96, 3.96, 4.06, 4.06, 4.06 for `<30`.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.473 | 0.480 | 0.476 | 0.469 | 0.470 | 0.471 |
| Urgency score, training | 0.487 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.003 | -0.002 | +0.002 | -0.003 | +0.001 |
| Urgency score minus `linear_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.094 | +0.103 | +0.100 | +0.088 | +0.090 | +0.091 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.683 | 0.612 | 0.646 | - | 0.699 |
| >30 | 0.464 | 0.433 | 0.448 | - | 0.657 |
| <30 | 0.219 | 0.373 | 0.275 | 0.326 | 0.676 |

Macro-F1: 0.456. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,221 | 12,602 | 6,532 |
| >30 | 11,009 | 13,839 | 7,141 |
| <30 | 3,034 | 3,394 | 3,817 |

### Status
- **Prediction: Inconclusive.** Urgency differs by only -0.001 on average (0.473 against 0.474) and the folds disagree (-0.0033 to +0.0024).
- **Reason: Rejected.** `>30` is ranked worse but keeps its F1; the class decision uses ratios of outputs, which are ranked almost equally well.

### Explanation
- Reason: the worse ranking of `>30` lowers its F1.
  Test: compare ranking and F1 with logistic regression on each fold.
  Result: ROC-AUC of `>30` is lower on all folds (-0.0057 on average), but its F1 is not (+0.0002, folds from -0.018 to +0.012). F2 of `<30` changes by -0.003. Rejected.
- **The error sits where both models choose `<30` anyway:** rejected (added after the first run). The ranking loss is indeed concentrated in the 10% of patients with 4 or more earlier visits (-0.028, against -0.001 without visits). But `>30` is still predicted for 38% of them, and the models agree less there (92%) than for patients without visits (94%).
- Reason (added after the second run): the choice depends on ratios between outputs, not on the ranking of one output.
  Test: ROC-AUC by pair of classes, using ratios, inside the group with 4 or more visits.
  Result: there `<30` against `>30` is ranked almost equally (0.629 against 0.631). The larger loss is `>30` against NO (0.665 against 0.675), which matters little because only 6% of these patients are predicted NO. Letting logistic regression decide for this group gains 0.0005 urgency. Confirmed.
- Is a real loss hidden by the choice of cut-offs? With the best cut-offs for each validation fold itself (an upper limit, not a result), ridge is lower than logistic regression on all folds, but by at most 0.0018. So squared error costs something, about 0.001.
- What made it better than untuned linear regression (0.473 against 0.379)? Mostly the cut-offs: with penalty 1 and its own cut-offs it already reaches 0.469; with the tuned penalty and the largest output only 0.367. The penalty mainly helps the ranking of `<30` (0.670 to 0.676).

### Verified
Not needed

### Ideas this raises
- Ridge can stand in for logistic regression when many feature sets must be compared, because it is solved in one step.
- Let number columns take any shape.

## ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (feature maps), 3, 5
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** linear regression overshoots `>30` for frequent visitors. This had to be repaired before products: otherwise products could gain by bending single columns and look like interactions.

### Hypothesis
- What we expect: ROC-AUC of `>30` is higher on every fold than without the levels.
- Why we expect it: the share of `>30` stops rising at about 0.5 for frequent visitors, and levels let the output flatten. The gain should come from the three visit counts and sit among patients with 4 or more earlier visits.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if levels for the visit counts alone give less than half of the gain, or if the gain with 4 or more visits is not larger than with none.

### Setup
- Input features: those of the compared ridge regression, plus one 0/1 column for each value of the 8 numeric columns. Values with under 50 training rows share a column. About 906 columns.
- Model: ridge regression on three 0/1 targets.
- Training choices: unchanged. The model is additive: any shape per column, no products.
- Rows used: all

### Model selection
- What was being chosen: penalty and factors.
- Values tried: as in the compared ridge regression.
- How the winner was picked: as in the compared ridge regression.
- Winner in each of the 5 folds: penalty 100, 300, 300, 100, 300. Factors for `>30` 1.53, 1.53, 1.57, 1.49, 1.53; for `<30` 4.37, 4.26, 4.26, 4.37, 4.26.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.485 | 0.482 | 0.468 | 0.472 | 0.475 |
| Urgency score, training | 0.493 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.005 | +0.006 | -0.001 | +0.002 | +0.004 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.004 | +0.001 | -0.002 | +0.005 |
| ROC-AUC >30, validation | 0.664 | 0.666 | 0.662 | 0.663 | 0.664 | 0.666 |
| ROC-AUC >30, training | 0.678 | - | - | - | - | - |
| ROC-AUC >30 minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.006 | +0.006 | +0.007 | +0.006 | +0.008 |
| ROC-AUC >30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | -0.000 | +0.001 | +0.000 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.692 | 0.599 | 0.642 | - | 0.703 |
| >30 | 0.471 | 0.443 | 0.456 | - | 0.664 |
| <30 | 0.211 | 0.386 | 0.273 | 0.331 | 0.674 |

Macro-F1: 0.457. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,568 | 12,461 | 7,326 |
| >30 | 10,347 | 14,161 | 7,481 |
| <30 | 2,846 | 3,440 | 3,959 |

### Status
- **Prediction: Supported.** ROC-AUC of `>30` rises on all folds, by 0.0056 to 0.0079 (0.658 to 0.664).
- **Reason: Confirmed.** Visit counts alone give nearly all of the gain, and it sits among patients with 4 or more earlier visits.

### Explanation
- Reason: the gain comes from the visit counts.
  Test: levels for the visit counts only, and for the other numbers only.
  Result: ROC-AUC of `>30` is 0.6637 with visit counts only, 0.6575 with the others only, 0.6642 with both and 0.6575 with none. Confirmed.
- Reason: it repairs frequent visitors.
  Test: ROC-AUC of `>30` by number of earlier visits.
  Result: +0.001 without visits, +0.001 with 1-3, +0.027 with 4 or more (0.582 to 0.609). For 10 or more visits the output for `>30` falls from 0.66 to 0.54 (observed 0.52), and for NO it rises from 0.03 to 0.16 (observed 0.18). Confirmed.
- Why does `<30` get slightly worse (0.676 to 0.674, lower on all folds)? With levels only for the visit counts it stays at 0.676; with levels only for the other numbers it falls to 0.674. Those levels add about 160 weights that bring nothing for this rare class.
- Urgency: +0.003 on average, but the folds disagree (-0.001 to +0.006), so no clear difference. The same holds against logistic regression (+0.002).

### Verified
Not needed

### Ideas this raises
- Add products now that single columns can take any shape.
- Levels are needed only for the visit counts.

## ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (polynomial features), 3, 5
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** an additive model with any shape per column still ranks `<30` no better, so what remains for a linear method is products. The table of discharge by inpatient visits showed effects that do not add up.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without products on every fold.
- Why we expect it: after a discharge home the share of `<30` rises from 0.07 with no inpatient visit to 0.27 with three or more, but after a discharge to a care facility only from 0.15 to 0.24. An additive model must give both groups the same rise. Products of discharge and visit counts should carry the gain.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if products of discharge and visit counts alone give less than half of the gain, or if products shuffled between patients help as much.

### Setup
- Input features: those of the compared ridge regression, plus about 2,585 products of 111 common columns. The common columns are the 8 numbers (visit counts as log(1 + count)) and every category with at least 1,000 training rows, except the most common one of its column. Products of two categories need at least 200 training rows; numbers are also squared. Products are scaled to standard deviation 1.
- Model: degree 2 polynomial ridge regression on three 0/1 targets.
- Training choices: products have their own penalty, because there are three times as many of them as main columns. Common columns only: all products of about 900 columns would be some 400,000.
- Rows used: all

### Model selection
- What was being chosen: main penalty, product penalty, factors.
- Values tried: main 100, 300, 1,000; products 3,000, 10,000, 30,000, 100,000, 300,000, 1,000,000 and 1e9 (products switched off).
- How the winner was picked: as in the compared ridge regression.
- Winner in each of the 5 folds: main 100, 300, 300, 300, 300; products 100,000, 300,000, 100,000, 100,000, 100,000. Main 100 is the lower edge, chosen in one fold; the additive model had tried lower values and they were worse.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.487 | 0.488 | 0.471 | 0.479 | 0.481 |
| Urgency score, training | 0.523 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.002 | +0.005 | +0.003 | +0.008 | +0.006 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.004 | +0.010 | +0.004 | +0.006 | +0.011 |
| ROC-AUC <30, validation | 0.679 | 0.687 | 0.689 | 0.663 | 0.674 | 0.683 |
| ROC-AUC <30, training | 0.736 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.004 | +0.005 | +0.006 | +0.006 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.003 | +0.002 | +0.001 | +0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.608 | 0.648 | - | 0.710 |
| >30 | 0.479 | 0.438 | 0.458 | - | 0.671 |
| <30 | 0.212 | 0.396 | 0.276 | 0.337 | 0.679 |

Macro-F1: 0.461. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,006 | 11,892 | 7,457 |
| >30 | 10,344 | 14,024 | 7,621 |
| <30 | 2,826 | 3,361 | 4,058 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0036 to 0.0060 (0.674 to 0.679).
- **Reason: Partly confirmed.** The products are real signal, but discharge with visit counts alone gives just under half of the gain.

### Explanation
- Reason: products describe something real.
  Test: hand the products to the wrong patients (shuffled rows).
  Result: ROC-AUC of `<30` then falls by 0.009 instead of rising by 0.005; the other classes fall too. Confirmed.
- Reason: discharge with visit counts carries the gain.
  Test: only these products, and all products except these, at three penalties.
  Result: alone they give at best +0.0022 of the +0.0048 (46%), and in folds 2 and 5 only 0.001. All products except these give +0.005 at the strongest penalty, so others can replace them. Rejected as the main source. They do repair the table partly: for care facilities with 3 or more inpatient visits, observed 0.244, additive 0.278, with products 0.260.
- **The signal is spread over very many tiny effects:** this looked likely here, because the strongest pair of columns holds only 2% of the squared weight, and at penalty 300,000 the gain grows with patients (+0.0007 with 25%, +0.0016 with 50%, +0.0049 with all). It was tested and rejected for `<30` in linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs. An L2 penalty spreads weight over correlated products, so its weights do not show how many effects there are.
- Overfitting: training urgency is 0.523 and validation 0.481; the additive model has 0.493 and 0.476. A product penalty of 10,000 already makes `<30` worse than no products.
- Urgency: +0.005 over the additive model and +0.007 over logistic regression, both on all 5 folds. The accuracy gain (0.004) is below the margin (0.0125), so by that guide alone it could be luck; but the ROC-AUC of all three classes rises on all 5 folds.

### Verified
Not needed

### Ideas this raises
- Use fewer weights: products of learned risk scores.
- Use an L1 penalty to see how many products matter.

## ridge_regression_then_ridge_regression__number_levels_plus_products_of_group_risk_scores__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression_then_ridge_regression__number_levels_plus_products_of_group_risk_scores__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 5
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** products held real signal but needed a very strong penalty, and their gain was still growing with patients. Fewer, better products attack that weakness directly. Novel under our rules: it multiplies learned risks instead of raw columns, because of that finding.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than with 2,585 raw products on every fold.
- Why we expect it: if groups of columns interact in proportion to the risk they carry, products of risk scores hold most of the signal with twelve times fewer weights.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the gain with a quarter of the patients is not larger than that of the raw products (0.0009), or if scores built with weights shuffled inside each group work as well.

### Setup
- Input features: the additive columns, plus 210 products of 20 risk scores.
- Model: (1) an additive ridge regression (penalty 300) is cut into what each of 10 groups of columns adds to the outputs for NO and for `<30`. The groups are earlier visits, discharge, admission, main diagnosis, other diagnoses, number of diagnoses, person, stay, payer and specialty, and diabetes care. (2) All products and squares of these 20 scores enter a second ridge regression next to the additive columns.
- Training choices: scores of training patients come from 5 inner models that did not see the patient; otherwise a product would contain the patient's own label.
- Rows used: all

### Model selection
- What was being chosen: main penalty, product penalty, factors.
- Values tried: main 100, 300, 1,000; products 100, 1,000, 3,000, 10,000, 30,000, 100,000, 1,000,000 and 1e9 (off).
- How the winner was picked: as in the compared experiments.
- Winner in each of the 5 folds: main 300 in all; products 30,000, 10,000, 30,000, 30,000, 30,000.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.491 | 0.480 | 0.470 | 0.477 | 0.473 |
| Urgency score, training | 0.497 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.006 | -0.002 | +0.002 | +0.005 | -0.002 |
| Urgency score minus `ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | +0.004 | -0.008 | -0.001 | -0.003 | -0.008 |
| ROC-AUC <30, validation | 0.678 | 0.689 | 0.687 | 0.660 | 0.673 | 0.678 |
| ROC-AUC <30, training | 0.705 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.006 | +0.002 | +0.001 | +0.006 | +0.001 |
| ROC-AUC <30 minus `ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.002 | -0.002 | -0.003 | -0.000 | -0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.617 | 0.651 | - | 0.706 |
| >30 | 0.475 | 0.458 | 0.466 | - | 0.668 |
| <30 | 0.221 | 0.356 | 0.272 | 0.317 | 0.678 |

Macro-F1: 0.463. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,473 | 12,588 | 6,294 |
| >30 | 10,781 | 14,647 | 6,561 |
| <30 | 2,960 | 3,638 | 3,647 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is lower than with raw products on 4 folds and higher on one (average -0.0015).
- **Reason: Partly confirmed.** Few weights do help when patients are few, but the scores miss signal that raw products find with all patients.

### Explanation
- Reason: fewer weights need fewer patients.
  Test: gain over no products with 25%, 50% and 100% of the patients.
  Result: +0.0028, +0.0028, +0.0023 at penalty 10,000. Raw products at their best penalty gain +0.0009, +0.0016, +0.0049. The scores win with a quarter and half of the patients and lose with all: less variance, more bias. Confirmed.
- Reason: the learned risks are what matters.
  Test: give the weights inside each group to the wrong categories.
  Result: the products then lower ROC-AUC of `<30` by 0.007 at penalty 10,000. Confirmed.
- Reason: interactions follow the risk of the groups.
  Test: gain over the additive model against that of the raw products.
  Result: +0.0033 against +0.0048 for `<30` (about 70%, positive on all folds), but only about half for NO (+0.0036 against +0.0071). One score per group cannot express, for example, that rehabilitation behaves differently from another destination of equal risk. Partly confirmed.
- **One general bend of the total risk explains the interactions:** rejected. Three products of the two total scores gain at most 0.0003 for `<30`, so a different output curve cannot replace products.
- Urgency: +0.002 over the additive model, folds disagree.

### Verified
Not needed

### Ideas this raises
- Useful where patients are few, for example in subgroups.

## linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (LASSO, elastic net), 5
**Compared with:** ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** I had concluded that the signal of the products is spread thinly, but only from ridge weights. L1 against L2 tests that directly, and LASSO is part of a fair try.

### Hypothesis
- What we expect: ROC-AUC of `<30` is lower than with an L2 penalty on the products on every fold.
- Why we expect it: the signal is spread over many small effects, and L1 sets small weights to exactly 0.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if 50 or fewer products per class give half of the gain of the L2 products, or if the products chosen in different folds are mostly the same.

### Setup
- Input features: exactly those of the compared model with products.
- Model: linear regression on three 0/1 targets, with an L2 penalty on the main columns and an L1 penalty on the products, solved together.
- Training choices: the main penalty is fixed at 300, which the compared model chose in 4 of 5 folds. A tiny ridge (1) on the products gives one stable solution.
- Rows used: all

### Model selection
- What was being chosen: the L1 penalty and the factors.
- Values tried: 14 values from 1,500 to 30, evenly spaced on a logarithmic scale.
- How the winner was picked: as in the compared experiments.
- Winner in each of the 5 folds: 135 in all five.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.483 | 0.492 | 0.487 | 0.474 | 0.477 | 0.484 |
| Urgency score, training | 0.512 | - | - | - | - | - |
| Urgency score minus `ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.005 | -0.001 | +0.004 | -0.002 | +0.003 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.007 | +0.005 | +0.006 | +0.005 | +0.009 |
| ROC-AUC <30, validation | 0.680 | 0.690 | 0.690 | 0.664 | 0.676 | 0.682 |
| ROC-AUC <30, training | 0.715 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.003 | +0.001 | +0.001 | +0.002 | -0.001 |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.006 | +0.005 | +0.006 | +0.008 | +0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.693 | 0.616 | 0.652 | - | 0.711 |
| >30 | 0.482 | 0.440 | 0.460 | - | 0.673 |
| <30 | 0.217 | 0.392 | 0.279 | 0.337 | 0.680 |

Macro-F1: 0.464. Accuracy: 0.529.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,415 | 11,779 | 7,161 |
| >30 | 10,583 | 14,059 | 7,347 |
| <30 | 2,912 | 3,320 | 4,013 |

### Status
- **Prediction: Inconclusive.** L1 is higher on 4 folds and lower on one (average +0.0013), the opposite of what we expected.
- **Reason: Rejected.** For `<30` the signal sits in a few dozen products: about 33 already give most of the gain.

### Explanation
- Reason: many tiny effects.
  Test: gain over the additive model along the L1 path, against the number of products used.
  Result: the L2 products gain 0.0048 for `<30`. L1 gains 0.0025 with 13 products, 0.0044 with 33, 0.0058 with 90, 0.0060 with 252 and -0.0064 with 1,647. About 0.0009 of each figure comes from the fixed main penalty, not from products; without it, 33 products still give 0.0035. Rejected.
- Are they the same products each time?
  Test: overlap between folds.
  Result: 53% of the `<30` products chosen in one fold are also chosen in another; about 10% would be expected by chance (252 of 2,585). 67 are chosen in all five folds, and 30 of those contain the discharge destination. With rehabilitation (code 22), emergency visits, number of diagnoses and urgent admission weigh less; insulin lowered and stroke (diag_1 434) weigh more. With a nursing facility (code 3), inpatient visits and number of diagnoses weigh less.
- NO and `>30` are different: they use about 707 and 676 products. Part of this is mechanical, because their labels vary more, so more products pass the same penalty.
- Overfitting is smaller than with L2: training ROC-AUC of `<30` is 0.715 against 0.736, validation 0.680 against 0.679.
- Urgency 0.483 is the highest in this direction: +0.007 over the additive model on all 5 folds; against the L2 products +0.002, no clear difference. Accuracy is 0.529. The gain over the additive model (0.009) is below the margin (0.013), so by that guide the size may be partly luck.
- For reference, `common.compare` against the logistic regression with chosen cut-offs gives +0.0087 urgency (folds +0.0093, +0.0088, +0.0077, +0.0036, +0.0141), and ROC-AUC +0.010 NO, +0.010 `>30`, +0.004 `<30`, all positive on all folds. Several things differ between those two models.

### Verified
Not needed

### Ideas this raises
- Test whether the discharge destination alone explains the gain for `<30`.
- Find what the many products for NO and `>30` describe.
- Give these few products to a logistic regression.

## linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** 30 of the 67 products chosen for `<30` in every fold contain the discharge destination. This tests a medical reading of the model, which another tuning step would not.

### Hypothesis
- What we expect: products of the discharge destination with the other common columns alone raise ROC-AUC of `<30` over the additive model on every fold.
- Why we expect it: the destination changes what earlier visits, stay and diagnoses say about an early return. For NO against `>30`, which is about long-term illness, it should matter less.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if these products give less than half of the gain that all products give for `<30`, if products of another column with everything else give as much, or if the destination gives as large a share of the gain for NO.

### Setup
- Input features: the additive columns, plus the 241 products that contain a discharge category.
- Model: as in the compared model with all products.
- Training choices: unchanged; only the set of products differs.
- Rows used: all

### Model selection
- What was being chosen: the L1 penalty and the factors.
- Values tried: the same 14 values.
- How the winner was picked: as in the compared experiments.
- Winner in each of the 5 folds: 74, 135, 41, 182, 74.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.489 | 0.483 | 0.473 | 0.473 | 0.477 |
| Urgency score, training | 0.498 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.001 | +0.005 | +0.002 | +0.002 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.003 | -0.003 | -0.001 | -0.003 | -0.008 |
| ROC-AUC <30, validation | 0.680 | 0.691 | 0.689 | 0.664 | 0.675 | 0.683 |
| ROC-AUC <30, training | 0.707 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.007 | +0.004 | +0.005 | +0.007 | +0.006 |
| ROC-AUC <30 minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | +0.001 | -0.001 | -0.001 | -0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.610 | 0.647 | - | 0.705 |
| >30 | 0.475 | 0.435 | 0.454 | - | 0.666 |
| <30 | 0.215 | 0.393 | 0.278 | 0.337 | 0.680 |

Macro-F1: 0.460. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,085 | 12,002 | 7,268 |
| >30 | 10,670 | 13,900 | 7,419 |
| <30 | 2,869 | 3,351 | 4,025 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0038 to 0.0073 (0.674 to 0.680).
- **Reason: Confirmed.** The destination gives nearly all of the `<30` gain, about a third of the NO gain, and no other tested column comes close.

### Explanation
- Reason: the destination carries the gain for `<30`.
  Test: gain over the additive model against that of all products.
  Result: +0.0059 against +0.0060. Confirmed.
- Reason: this is special to the destination.
  Test: nine other columns in the same role, each multiplied with all common columns; best point of each path.
  Result: for `<30` the destination gains 0.0054, number_inpatient 0.0023, payer 0.0020, diag_1 0.0018, admission type 0.0015, all others at most 0.0011. The destination is first on every fold; the closest is fold 2 (0.0038 against 0.0031). Confirmed. It is not a matter of having more products: age (397), diag_1 (426), specialty (301) and payer (311) have more than the destination (241).
- Reason: it matters less for NO.
  Test: the same comparison for NO.
  Result: +0.0026 of +0.0085 (31%), and +0.0019 of +0.0085 for `>30`. Confirmed.
- What changes with the destination? Observed share of `<30` in the training folds:

| Destination | 0 inpatient visits | 3+ inpatient visits | stay 1-2 days | stay 7+ days | 6 or fewer diagnoses | 9 or more diagnoses |
|---|---|---|---|---|---|---|
| Home | 0.066 | 0.270 | 0.082 | 0.118 | 0.075 | 0.109 |
| Nursing facility | 0.128 | 0.234 | 0.160 | 0.150 | 0.164 | 0.138 |
| Rehabilitation | 0.270 | 0.351 (75 rows) | 0.349 (119 rows) | 0.267 | 0.333 | 0.239 |

  At home, a longer stay and more diagnoses mean more early returns. After a nursing facility or rehabilitation they mean fewer. An additive model must give one direction to all of them.
- What this does not show: why. Planned transfers back to hospital would fit the rehabilitation figures, but nothing here tests that.
- Urgency: +0.003 over the additive model on all 5 folds, and -0.004 against all products on all 5 folds. The rest of the gain comes from NO and `>30`.

### Verified
Not needed

### Ideas this raises
- Train separate models for home, and for nursing facility or rehabilitation.
- Look for a sign of planned returns after rehabilitation.

## linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Linear and polynomial regression
**Researcher was in:** FOCUS
**Motivated by:** the destination left two thirds of the gain for NO unexplained, and payer and admission type gave the largest gains for `>30`. Signal in non-medical columns could be an effect of how data was recorded, which matters for every method.

### Hypothesis
- What we expect: products among admission type, admission source, payer and medical specialty alone raise ROC-AUC of NO over the additive model on every fold.
- Why we expect it: together, above all through which of them were left empty, these columns show where and how a visit was recorded, and hospitals differ in how often a return is recorded.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if one column for every combination of empty and filled fields gives less than half of the gain of the products.

### Setup
- Input features: the additive columns, plus about 88 products among the four columns.
- Model: as in the compared model with all products.
- Training choices: unchanged; only the set of products differs. "Empty" means `?`, or a code that `IDS_mapping.csv` calls not available, NULL, not mapped or unknown.
- Rows used: all

### Model selection
- What was being chosen: the L1 penalty and the factors.
- Values tried: the same 14 values.
- How the winner was picked: as in the compared experiments.
- Winner in each of the 5 folds: 100, 74, 100, 41, 100.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.488 | 0.481 | 0.470 | 0.474 | 0.478 |
| Urgency score, training | 0.495 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | -0.001 | +0.002 | +0.002 | +0.003 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.005 | -0.004 | -0.006 | -0.005 | -0.003 | -0.007 |
| ROC-AUC NO, validation | 0.705 | 0.709 | 0.708 | 0.700 | 0.704 | 0.705 |
| ROC-AUC NO, training | 0.716 | - | - | - | - | - |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.002 | +0.004 | +0.002 | +0.002 | +0.002 |
| ROC-AUC NO minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.006 | -0.006 | -0.006 | -0.007 | -0.005 | -0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.610 | 0.648 | - | 0.705 |
| >30 | 0.476 | 0.442 | 0.458 | - | 0.668 |
| <30 | 0.213 | 0.380 | 0.272 | 0.328 | 0.675 |

Macro-F1: 0.460. Accuracy: 0.526.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,131 | 12,142 | 7,082 |
| >30 | 10,527 | 14,134 | 7,328 |
| <30 | 2,946 | 3,408 | 3,891 |

### Status
- **Prediction: Supported.** ROC-AUC of NO rises on all folds, by 0.0020 to 0.0040 (0.7026 to 0.7051).
- **Reason: Partly confirmed.** Empty fields alone give just over half of the gain on average; that hospitals are behind it was not tested.

### Explanation
- Reason: which fields were left empty carries the signal.
  Test: replace the products by one 0/1 column per combination of empty and filled fields (15 occur in at least 50 rows), at the same main penalty of 300.
  Result: ROC-AUC of NO +0.0015 against +0.0027 for the products (56%), `>30` +0.0026 against +0.0033, `<30` -0.0001 against 0.0000. For NO the share is below half on folds 1 (0.0010 of 0.0027) and 5 (0.0011 of 0.0023). Partly confirmed: it passes on average, not on every fold.
- What it looks like: when all fields except specialty are filled, NO is 0.50 and `>30` is 0.38. When only the admission source (and possibly the specialty) is empty, NO is 0.70-0.72 and `>30` is 0.19. When admission type and specialty are empty but source and payer are filled, NO is 0.47 and `>30` is 0.44. Average earlier inpatient visits do not explain this (0.68, about 0.5 and 0.45).
- The rest is ordinary products, for example Medicare (MC) with internal medicine, with urgent admission, or with admission source 17.
- It has almost nothing to do with `<30`: +0.001 over the additive model, and 0.000 at an equal main penalty.
- How much of the total does it explain? +0.0025 of +0.0085 for NO, and +0.0034 of +0.0085 for `>30`. With the destination (+0.0026 for NO) that is about 60% if the two add up; the rest remains unexplained.
- What this does not show: hospital and year are not in the data, so "hospitals differ" is only a possible reading. A record from the end of the study, with less time to return after 30 days, would also give few `>30`.
- Urgency: +0.002 over the additive model, folds disagree.

### Verified
Not needed

### Ideas this raises
- Check whether other methods also rely on these empty-field patterns. This is a warning for use in another hospital.
- Add the combination of empty fields as one column to any model.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, loss matrices), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Logistic regression and the final class choice
**Researcher was in:** BROAD
**Motivated by:** the first model fails in its final class choice, but this was only shown inside `explain`. It came before class weights because the other researchers need a logistic regression with a sensible class choice to compare with.

### Hypothesis
- What we expect: the urgency score is at least 0.06 higher than that of the first model on every fold.
- Why we expect it: (1) the cut-offs repair most of what can be repaired, and tuning the penalty gives under a tenth of the gain. (2) What then remains is not a wrong rule or wrong probabilities, but probabilities that are too similar between the classes.
- What result would prove it wrong: a gain below 0.06 on any fold. Reason 1 is wrong if the penalty gives a tenth or more of the gain. Reason 2 is wrong if labels drawn from the model's own probabilities give an urgency score more than 0.01 away from the real one, or if the best factors on the validation fold itself beat the chosen ones by more than 0.01.

### Setup
- Input features: as in the first model. 8 numeric columns scaled, all others one-hot encoded. `?` is its own category, and categories with fewer than 50 training rows are merged.
- Model: multinomial logistic regression. Each probability is multiplied by a factor per class and the largest product wins. NO has factor 1.
- Training choices: L2 penalty with tuned strength. Factors act like costs of missing a class (L3 p18) and are chosen for the urgency score (L5 p50-51).
- Rows used: all

### Model selection
- What was being chosen: `C` (inverse penalty strength) and the factors of `>30` and `<30`.
- Values tried: `C` = 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3. Factors: a 21 x 21 logarithmic grid, then a finer 13 x 13 grid around the winner.
- How the winner was picked: highest urgency score on the pooled predictions of 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.01, 0.03, 0.03, none at the edge. Factors for `>30`: 1.53, 1.53, 1.57, 1.46, 1.53. Factors for `<30`: 4.71, 4.48, 4.71, 4.48, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.483 | 0.478 | 0.467 | 0.473 | 0.470 |
| Urgency score, training | 0.490 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.078 | +0.086 | +0.082 | +0.070 | +0.077 | +0.074 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.610 | 0.646 | - | 0.701 |
| >30 | 0.472 | 0.426 | 0.447 | - | 0.663 |
| <30 | 0.210 | 0.385 | 0.271 | 0.330 | 0.677 |

Macro-F1: 0.455. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,102 | 11,979 | 7,274 |
| >30 | 10,771 | 13,631 | 7,587 |
| <30 | 2,998 | 3,302 | 3,945 |

### Status
- **Prediction: Supported.** The urgency score rises by 0.070 to 0.086 on the 5 folds.
- **Reason: Partly confirmed.** The cut-offs give almost all the gain and are well chosen; the probabilities are slightly too cautious on two folds.

### Explanation
- Reason: the cut-offs, not the penalty, give the gain.
  Test: keep the first model's penalty (`C` = 1) and only choose the factors.
  Result: 0.4697, against 0.3965 without factors and 0.4743 with both. The penalty gives 0.0046 of 0.0778, about 6%. Confirmed. Tuning the penalty without factors even lowers the score to 0.387, because shrunken probabilities let `<30` win even less often.
- Reason: the rule is not badly chosen.
  Test: search the best factors on the validation fold itself.
  Result: 0.4757 against 0.4743; the largest difference on a fold is 0.0025. Confirmed.
- Reason: the probabilities are right, only too similar between classes.
  Test: draw each patient's class from the model's own probabilities and score the same predictions.
  Result: expected 0.4666, real 0.4743. The average is within 0.01, but folds 1 and 2 differ by 0.013 and 0.015. Partly confirmed. The errors are on the cautious side: the model expects a ROC-AUC of 0.667 for `<30` and reaches 0.677. Even if its probabilities were exactly true, no better score could be expected from this rule.
- **Overfitting as the main limit:** rejected. Training urgency is 0.490 against 0.474 in validation. Tuning the penalty raises validation ROC-AUC of `<30` from 0.669 to 0.677 and lowers it in training from 0.703 to 0.695, so some overfitting was removed.
- What does finding more `<30` patients cost? Doubling the `<30` factor raises recall from 0.385 to 0.872, but F1 of `>30` falls from 0.448 to 0.095 and urgency to 0.328. Halving it gives recall 0.088 and urgency 0.430.
- Who is still missed? Half of the real `<30` patients (about 1,027 of 2,049 per fold) have no earlier inpatient visit. Recall is 0.19 for them, 0.38 with one visit, 0.54 with two and 0.87 with three or more. In the last group the model calls 79% of patients `<30`, while 26% really are.
- Simply dividing by the class shares does as well (0.4744).

### Verified
Not needed

### Ideas this raises
- Look for signals among patients without earlier inpatient visits, who are half of all `<30` patients.
- Find out whether `<30` against `>30` needs other columns than returning does.
- Work out which loss matrix the urgency score itself implies.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, loss matrices), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Logistic regression and the final class choice
**Researcher was in:** BROAD
**Motivated by:** costs can enter during training (weights) or after it (cut-offs). We had to know whether these are two tools or one before combining them. Oversampling was the alternative, but it mostly copies what weights do.

### Hypothesis
- What we expect: the urgency score differs from the unweighted model with chosen cut-offs by less than 0.005 on every fold.
- Why we expect it: if the log-odds are about linear, weighting a class only multiplies its odds. This moves the intercepts, which the cut-offs move anyway, and not the ranking of patients.
- What result would prove it wrong: a difference of 0.005 or more on any fold. The reason is wrong if, after dividing out the weights, the rank correlation of `<30` with the unweighted model is below 0.98, or if weighting with the most probable class agrees with dividing by class shares on under 90% of patients.

### Setup
- Input features: as in the compared experiments.
- Model: the same softmax model and factors, but each training row counts in inverse proportion to its class size.
- Training choices: `class_weight="balanced"`, justified by the loss matrix (L3 p18). Everything else is unchanged.
- Rows used: all

### Model selection
- What was being chosen: `C` and the two factors.
- Values tried: as in the compared experiment with chosen cut-offs.
- How the winner was picked: highest inner urgency score, 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.01, 0.03, 0.01. Factors for `>30`: 1.00, 1.00, 1.03, 0.98, 1.05. Factors for `<30`: 0.95, 0.90, 0.98, 0.95, 1.00.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.473 | 0.480 | 0.478 | 0.465 | 0.471 | 0.472 |
| Urgency score, training | 0.490 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.003 | +0.000 | -0.001 | -0.003 | +0.001 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.077 | +0.083 | +0.082 | +0.068 | +0.074 | +0.075 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.603 | 0.642 | - | 0.700 |
| >30 | 0.470 | 0.430 | 0.449 | - | 0.644 |
| <30 | 0.207 | 0.384 | 0.269 | 0.328 | 0.675 |

Macro-F1: 0.453. Accuracy: 0.518.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,751 | 12,146 | 7,458 |
| >30 | 10,582 | 13,768 | 7,639 |
| <30 | 2,938 | 3,372 | 3,935 |

### Status
- **Prediction: Supported.** The difference is between -0.0033 and +0.0013 on the 5 folds.
- **Reason: Confirmed.** With the weights divided out, both models rank patients almost identically and choose the same class for 96%.

### Explanation
- Reason: weights only move the intercepts.
  Test: divide the weights out of the probabilities and compare with an unweighted model at the same `C`.
  Result: rank correlation 0.994 for `<30` and 0.982 for `<30` against `>30`. The mean absolute difference of the `<30` probability is 0.0055. Log loss is 0.8716 against 0.8715. Confirmed.
- Reason: weighting in training and dividing by class shares afterwards are the same decision.
  Test: compare the weighted model with the most probable class and the unweighted model divided by class shares.
  Result: the same class for 96.2% of patients; urgency 0.4743 and 0.4746. Confirmed. The chosen factors are also all close to 1: weighting had already done their work.
- **Weights help the model learn `<30` better:** rejected. ROC-AUC of `<30` against `>30` is 0.6209 with weights and 0.6207 without. Training ROC-AUC of `<30` is slightly higher with weights (0.699 against 0.694) and validation is not, so the extra fit is noise.

### Verified
Not needed

### Ideas this raises
- Other linear models that give probabilities probably need no class balancing if their cut-offs are chosen; a flexible model may differ.

## logistic_regression__all_columns_one_hot_numbers_as_logarithms_and_ranges__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_numbers_as_logarithms_and_ranges__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (feature maps, penalties), 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Logistic regression and the final class choice
**Researcher was in:** FOCUS
**Motivated by:** `numeric_columns__shape_of_the_log_odds_of_each_class` showed that the straight-line assumption fails for earlier visits and `num_medications`. It is an assumption of the method that we could repair directly.

### Hypothesis
- What we expect: the urgency score is higher on every fold, by less than 0.01.
- Why we expect it: a straight line gives wrong probabilities for patients with a few or very many earlier visits; a logarithm plus ranges can follow the curve.
- What result would prove it wrong: any fold is not higher. The reason is wrong if the old model's mean probability of `<30` is already within 0.02 of the observed share in every group of earlier inpatient visits, or if the new model does not come closer.

### Setup
- Input features: categories as before. Each of the 8 numeric columns enters twice: as a scaled logarithm (`log(1+x)`), and as one-hot ranges (at most 20 of similar size, limits from the training rows).
- Model: the same softmax model with factors.
- Training choices: unchanged.
- Rows used: all

### Model selection
- What was being chosen: `C` and the two factors.
- Values tried: as in the compared experiment.
- How the winner was picked: highest inner urgency score, 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.03, 0.03, 0.01, 0.03. Factors for `>30`: 1.53, 1.57, 1.53, 1.57, 1.53. Factors for `<30`: 4.48, 4.60, 4.60, 4.71, 4.60.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.486 | 0.480 | 0.471 | 0.469 | 0.473 |
| Urgency score, training | 0.492 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.003 | +0.002 | +0.004 | -0.005 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.607 | 0.645 | - | 0.704 |
| >30 | 0.473 | 0.434 | 0.452 | - | 0.666 |
| <30 | 0.209 | 0.384 | 0.271 | 0.329 | 0.676 |

Macro-F1: 0.456. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,948 | 12,102 | 7,305 |
| >30 | 10,564 | 13,874 | 7,551 |
| <30 | 2,948 | 3,367 | 3,930 |

### Status
- **Prediction: Inconclusive.** Four folds are higher by up to 0.004, but fold 4 is lower by 0.005.
- **Reason: Rejected.** The curve was wrong mainly for `>30`, not `<30`; better probabilities hardly changed the ranking of `<30`.

### Explanation
- Reason: the straight line gives wrong probabilities of `<30`.
  Test: compare mean predicted probability and observed share in six groups of earlier inpatient visits.
  Result: averaged over the folds, the old model is already within about 0.011 in every group (for example 0.125 predicted and 0.130 observed for one visit). The new model is closer for 0, 1 and 2 visits, but worse for 8 or more (0.416 against 0.488 observed). Rejected.
- Reason: the curvature matters for `>30`, so it improves probabilities but not the search for `<30`.
  Test: the same groups for `>30`, plus log loss and ROC-AUC by pair at the same `C`.
  Result: with one visit, `>30` was predicted 0.390 and observed 0.420, now 0.420. With 5 to 7 visits it was 0.544 against 0.486, now 0.488. Log loss improves on every fold (0.8708 to 0.8686) and so does `>30` against NO (0.6971 to 0.7002). `<30` against `>30` does not (0.6208 to 0.6203). Confirmed.
- Which part matters? Logarithms of the three earlier-visit columns alone give log loss 0.8692, most of the improvement, with urgency 0.4742.
- Patients with the same history are hard to rank: ROC-AUC of `<30` is 0.642 among patients with no earlier inpatient visit, 0.606 with one and 0.559 with two.

### Verified
Not needed

### Ideas this raises
- Use logarithms of the earlier-visit columns whenever good probabilities matter; they cost nothing.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Logistic regression and the final class choice
**Researcher was in:** FOCUS
**Motivated by:** `<30` against NO is much easier to rank (0.73) than `<30` against `>30` (0.62), but one model gives both the same penalty. This attacks the diagnosed weakness directly, unlike another change of cut-offs.

### Hypothesis
- What we expect: `<30` against `>30` is ranked better on every fold (pair ROC-AUC), and the urgency score falls by more than 0.002 on no fold.
- Why we expect it: the hard question "when?" can be given a stronger penalty than the easy question "whether?", and so fits less noise.
- What result would prove it wrong: the pair ROC-AUC is not higher on any one fold, or the urgency score falls by more than 0.002 on a fold. The reason is wrong if the second question does not choose a smaller `C` than the first, or if the first question's `C` ranks `<30` against `>30` equally well.

### Setup
- Input features: as in the compared experiment.
- Model: model 1 learns P(returns) on all rows. Model 2 learns P(within 30 days) on returning patients only. P(NO) = 1 - P1, P(`>30`) = P1(1 - P2), P(`<30`) = P1 x P2. Factors are then chosen as before.
- Training choices: each question has its own L2 penalty strength.
- Rows used: all for model 1; all rows of returning patients for model 2 (about 33,800 per fold)

### Model selection
- What was being chosen: `C` of question 1, `C` of question 2, and the two factors.
- Values tried: all 100 pairs of the ten `C` values of the compared experiment, with the same factor grid.
- How the winner was picked: highest inner urgency score of the combined probabilities, 3 inner splits.
- Winner in each of the 5 folds: question 1 `C` = 0.1, 0.03, 0.03, 0.1, 0.03. Question 2 `C` = 0.03, 0.03, 0.03, 0.01, 0.03. Factors for `>30`: 1.57, 1.49, 1.57, 1.53, 1.53. Factors for `<30`: 4.71, 4.26, 4.71, 4.48, 4.60.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.481 | 0.480 | 0.469 | 0.474 | 0.472 |
| Urgency score, training | 0.489 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.002 | +0.002 | +0.002 | +0.001 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.608 | 0.645 | - | 0.701 |
| >30 | 0.470 | 0.423 | 0.446 | - | 0.663 |
| <30 | 0.211 | 0.393 | 0.274 | 0.335 | 0.678 |

Macro-F1: 0.455. Accuracy: 0.519.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,005 | 12,003 | 7,347 |
| >30 | 10,687 | 13,544 | 7,758 |
| <30 | 2,955 | 3,259 | 4,031 |

The pair ROC-AUC is not a score of `common/`; it is in `explain`, "ROC-AUC by pair". `<30` against `>30`: 0.6337, 0.6275, 0.6117, 0.6173, 0.6219, average 0.6224. Minus the compared experiment: +0.0024, +0.0014, +0.0004, +0.0027, +0.0009.

### Status
- **Prediction: Inconclusive.** The pair ROC-AUC rises slightly on all folds, but urgency falls by 0.0021 on fold 1, just over the limit.
- **Reason: Rejected.** Both questions want similar penalties; the single softmax model can already answer two unrelated questions.

### Explanation
- Reason: the second question needs a stronger penalty.
  Test: compare the chosen values, and give question 2 the `C` of question 1.
  Result: a smaller `C` was chosen in only 2 of 5 folds. With the `C` of question 1 the pair ROC-AUC is 0.6215 instead of 0.6224, and it hardly moves between `C` = 0.01 and 0.1 (0.6217, 0.6226, 0.6208). Rejected.
- Reason: splitting adds nothing because a three-class softmax already has two free sets of weights.
  Test: with the same `C` for both questions, the split model should score like the single model.
  Result: urgency 0.4744 against 0.4743, `<30` against `>30` 0.6215 against 0.6209. Confirmed.
- **The two questions are the same question:** rejected. The correlation between their weights is -0.03 on average (folds -0.04 to -0.01). This counts every column equally, including rare categories. Discharge to a rehabilitation facility (code 22) raises both; discharge home (code 1) is the strongest sign against an early return but not among the strongest for returning in fold 1.
- Question 2 overfits more: training against validation is 0.648 and 0.622 for `<30` against `>30`, but 0.709 and 0.697 for `>30` against NO.

### Verified
Not needed

### Ideas this raises
- Give the timing question other inputs than the returning question, now that they are separate models.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l1_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l1_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (LASSO, ridge), 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Logistic regression and the final class choice
**Researcher was in:** FOCUS
**Motivated by:** a stronger L2 penalty raised the ROC-AUC of `<30` from 0.669 to 0.677, so some weights were noise. L1 shows whether the noise sits in columns that can simply be removed.

### Hypothesis
- What we expect: the urgency score differs from the L2 penalty by less than 0.005 on every fold, while under a third of the one-hot columns keep a weight.
- Why we expect it: many rare categories only add noise, and the signal is in few columns.
- What result would prove it wrong: a difference of 0.005 or more on any fold, or a third or more of the columns kept. The reason is wrong if an almost unpenalised model (`C` = 1) on the kept columns ranks `<30` no better than the first model on all columns, or if an equally large random set of columns does as well as the kept ones.

### Setup
- Input features: as in the compared experiment (about 706 columns after one-hot encoding).
- Model: the same softmax model with factors, trained with the `saga` solver.
- Training choices: L1 instead of L2 penalty. Tolerance 0.001, at most 2,000 rounds; the final models stopped after 195 to 233.
- Rows used: all
- Corrected and run again: the first run chose `C` = 0.3, its largest value, in all 5 folds, so 1 and 3 were added and 0.001 dropped. The check of the strongest columns favoured columns that are almost always 1 and was corrected. A check with stronger L1 penalties was added.

### Model selection
- What was being chosen: `C` and the two factors.
- Values tried: `C` = 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3; the same factor grid.
- How the winner was picked: highest inner urgency score, 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.3, 0.3, 0.3, 0.3, 1. Factors for `>30`: 1.57, 1.49, 1.49, 1.53, 1.53. Factors for `<30`: 4.83, 4.37, 4.60, 4.60, 4.71.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.483 | 0.478 | 0.465 | 0.471 | 0.472 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.000 | +0.000 | -0.002 | -0.002 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.600 | 0.641 | - | 0.701 |
| >30 | 0.469 | 0.424 | 0.445 | - | 0.663 |
| <30 | 0.207 | 0.397 | 0.272 | 0.335 | 0.677 |

Macro-F1: 0.453. Accuracy: 0.516.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,601 | 12,079 | 7,675 |
| >30 | 10,485 | 13,559 | 7,945 |
| <30 | 2,891 | 3,285 | 4,069 |

### Status
- **Prediction: Refuted.** The score is within 0.0022 on every fold, but 576 to 680 of about 706 columns were kept.
- **Reason: Rejected.** Removing columns did not remove the noise; shrinking the weights did, and many weak columns each add a little.

### Explanation
- Reason: the removed columns were the noise.
  Test: train with almost no penalty (`C` = 1) on the kept columns only.
  Result: ROC-AUC of `<30` is 0.6701, against 0.6693 on all columns. The same kept columns with a strong L2 penalty (`C` = 0.03) give 0.6770. Rejected: the improvement comes from shrinking, not from removing.
- Reason: the kept columns are better than chance.
  Test: compare with an equally large random set, both with `C` = 0.03.
  Result: urgency 0.4745 against 0.4630, lower for the random set on every fold. Confirmed, though in fold 5 the difference is only 0.001 because 680 columns were kept.
- Reason: a few columns hold most of the signal and a long tail adds a little each.
  Test: train on only the strongest columns, and with stronger L1 penalties.
  Result: the strongest 5, 10, 20, 40 and 80 columns give urgency 0.438, 0.445, 0.456, 0.464 and 0.470. L1 with 74, 139 and 318 columns gives 0.463, 0.469 and 0.474. Confirmed: under half of the columns are enough, but a fifth is not quite.
- Which columns are kept is unstable: 441 are kept in every fold and 714 in at least one, as expected for LASSO with related columns (L2 p55). Do not call a single category unimportant because of this model.
- The strongest columns in fold 1 are `number_inpatient`, discharge codes 11 and 1, `number_emergency` and discharge code 6.

### Verified
Not needed

### Ideas this raises
- A model on the 80 strongest columns loses only about 0.004, which would make kernels or products of columns much cheaper.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__costs_derived_from_urgency_score

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__costs_derived_from_urgency_score.py
**Lectures:** 3 (loss matrices), 5 (the metric may differ from the training loss)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Logistic regression and the final class choice
**Researcher was in:** FOCUS
**Motivated by:** the searched factors were stable (about 1.5 and 4.6), but nothing explained why these numbers. Deriving them also tests whether the search left anything unused.

### Hypothesis
- What we expect: the urgency score is within 0.003 of the searched factors on every fold, without a search.
- Why we expect it: each part of the score is F = (1+b) hits / (b real + predicted), with b = 1 or 4. One more patient predicted as a class, with probability p, changes F by about ((1+b)p - F) / (b real + predicted). The best rule is therefore a loss matrix: gain = a p - c, with a = (1+b) / (b real + predicted) and c = F a / (1+b). The searched factors leave out c, which costs almost nothing because c is similar for the three classes.
- What result would prove it wrong: a difference of 0.003 or more on any fold. The reason is wrong if the derived rule is more than 0.001 below the searched factors on the inner predictions, or if the largest c is over twice the smallest.

### Setup
- Input features: as in the compared experiment.
- Model: the same model. Only the final choice changes: the class with the largest a p - c.
- Training choices: a and c depend on the predictions they lead to, so the script repeats "predict, recompute a and c" for 100 rounds on the inner predictions, in half steps, and keeps the best round.
- Rows used: all

### Model selection
- What was being chosen: `C`, by the same procedure as in the compared experiment. a and c were calculated, not searched.
- Values tried: the same ten values of `C`.
- How the winner was picked: highest inner urgency score with searched factors.
- Winner in each of the 5 folds: `C` = 0.01, 0.01, 0.01, 0.03, 0.03. Fold 1 differs from the compared experiment (0.03) because two values are almost tied and this run used the other machine.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.481 | 0.477 | 0.467 | 0.471 | 0.471 |
| Urgency score, training | 0.488 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | -0.001 | +0.001 | -0.002 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.683 | 0.619 | 0.650 | - | 0.701 |
| >30 | 0.475 | 0.427 | 0.450 | - | 0.663 |
| <30 | 0.210 | 0.371 | 0.268 | 0.322 | 0.677 |

Macro-F1: 0.456. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,548 | 11,717 | 7,090 |
| >30 | 11,093 | 13,659 | 7,237 |
| <30 | 3,059 | 3,385 | 3,801 |

### Status
- **Prediction: Supported.** The difference is between -0.0024 and +0.0010 on the 5 folds.
- **Reason: Partly confirmed.** The derivation reproduces the search, but leaving out c is only harmless because the searched `<30` factor grows to compensate.

### Explanation
- Reason: the derived loss matrix is the best rule for this score.
  Test: compare both rules on the inner predictions, and on exactly the same model in each validation fold.
  Result: inner scores 0.4739 against 0.4743, never more than 0.0007 lower. On the same model 0.4736 against 0.4742 (folds -0.0026 to +0.0007). They choose the same class for 97.5% of patients. Confirmed: no simple rule based on these probabilities was missed by the search.
- Reason: c is similar for the three classes, so it can be left out.
  Test: compare the sizes of c, and use the derived a without c.
  Result: the largest c is 1.29 to 1.43 times the smallest, as expected. But a without c gives only 0.4675 and recall of `<30` 0.274 instead of 0.371. This part is rejected: the searched rule works without c only because its `<30` factor is 4.57 instead of 3.93.
- What costs does the urgency score imply? Finding a `<30` patient is worth 3.9 times as much as finding a NO patient, and a `>30` patient 1.6 times.
- **"One miss equals four false alarms, so use factors 1, 1, 4":** rejected. This gives 0.424, because F1 of `>30` falls to 0.207. The `>30` class needs its own factor.
- The rule can also be calculated without labels, from the inner probabilities alone, and does as well (0.4742).

### Verified
Not needed

### Ideas this raises
- Use the derived rule for any model with trustworthy probabilities; it needs no grid.

## logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score

**Script:** experiments/logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score.py
**Lectures:** 2 (penalties), 3 (logistic regression, cut-offs), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Logistic regression and the final class choice
**Researcher was in:** FOCUS
**Motivated by:** the first model seemed to see whether patients return and hardly when. If so, `<30` would just be the high end of one risk scale. Removing the timing completely tests this more sharply than adding to the model.

### Hypothesis
- What we expect: the urgency score is lower than that of the three-class model on every fold, but by less than 0.03, although this model never sees who returned within 30 days.
- Why we expect it: `<30` patients look like more extreme `>30` patients on one scale of risk.
- What result would prove it wrong: the score is not lower on any one fold, or is lower by 0.03 or more. The reason is wrong if the probability of returning keeps less than half of the three-class model's ability to rank `<30` above `>30` (pair ROC-AUC minus 0.5).

### Setup
- Input features: as in the compared experiments.
- Model: one binary logistic regression for "returns". Two cut-offs on its probability: below the first NO, between them `>30`, above the second `<30`.
- Training choices: L2 penalty. The timing labels are used only to choose `C` and the cut-offs. For ROC-AUC, the probability of returning ranks both `>30` and `<30`.
- Rows used: all
- Run again with one extra check (why so little is lost). It ran on the other machine, so the numbers changed slightly; the conclusions did not.

### Model selection
- What was being chosen: `C` and the two cut-offs.
- Values tried: ten values of `C` from 0.0001 to 3; every pair out of 199 levels of risk.
- How the winner was picked: highest inner urgency score, 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.3, 0.3, 0.03, 0.03, 0.03. Lower cut-off 0.440, 0.442, 0.444, 0.449, 0.447. Upper cut-off 0.623, 0.623, 0.618, 0.608, 0.617.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.449 | 0.451 | 0.456 | 0.439 | 0.451 | 0.446 |
| Urgency score, training | 0.454 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.026 | -0.032 | -0.022 | -0.028 | -0.022 | -0.024 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.052 | +0.054 | +0.060 | +0.042 | +0.055 | +0.050 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.684 | 0.625 | 0.653 | - | 0.701 |
| >30 | 0.418 | 0.401 | 0.409 | - | 0.656 |
| <30 | 0.204 | 0.314 | 0.247 | 0.283 | 0.645 |

Macro-F1: 0.436. Accuracy: 0.512.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,848 | 14,074 | 4,433 |
| >30 | 11,008 | 12,828 | 8,153 |
| <30 | 3,230 | 3,796 | 3,219 |

### Status
- **Prediction: Inconclusive.** The score is lower on all folds, by 0.026 on average, but fold 1 loses 0.032, over the limit.
- **Reason: Rejected.** Early return is not the high end of one risk scale; timing has its own signals, mainly the discharge destination.

### Explanation
- Reason: `<30` patients are more extreme `>30` patients.
  Test: rank `<30` against `>30` by the probability of returning.
  Result: pair ROC-AUC 0.534 against 0.621 for the three-class model. Only 28% of the ability is kept (folds 16% to 32%). Rejected.
  Among returning patients, the share returning early does not rise steadily with risk: 0.26 in the lowest tenth, 0.22 in the middle and 0.31 in the highest.
- Reason: timing is a second question, answered mainly by where the patient is discharged to.
  Test: add one group of columns at a time to the risk and rank `<30` against `>30` again.
  Result: 0.595 with discharge disposition, 0.574 with diagnoses, 0.564 with administrative columns, 0.556 with earlier visits, 0.546 with the stay and 0.545 with demographics. Confirmed.
- Reason: the missing timing hurts patients sent to other care facilities.
  Test: let both models call equally many patients `<30`, and compare recall by destination.
  Result: for other care facilities (codes 2, 3, 4, 5, 22, 23, 28) recall is 0.27 without timing and 0.54 with it. For patients sent home (codes 1, 6) it is 0.35 and 0.27. Confirmed.
- Why is only 0.026 lost? `<30` against NO hardly needs timing: 0.717 against 0.735. The loss is in F1 of `>30` (-0.038) and F2 of `<30` (-0.046); F1 of NO is about 0.008 higher.
- The one-score model finds almost nobody without earlier inpatient visits: recall 0.06, against 0.19 for the three-class model.

### Verified
Not needed

### Ideas this raises
- Describe the discharge destination by kind of care instead of single codes.
- Test whether an early return after a transfer is planned care, using the diagnosis and the admission type.
