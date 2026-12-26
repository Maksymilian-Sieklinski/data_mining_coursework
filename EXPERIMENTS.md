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

## categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 3 (loss), 4 (naive Bayes), 5 (validation)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Naive Bayes
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. First test of the direction. Its hypothesis builds on the first model, which gives one weight to each category too.

### Hypothesis
- What we expect: ROC-AUC of `<30` is lower than that of the first model on every fold.
- Why we expect it: both models add up one weight per category. Naive Bayes sets the weights of each column as if it were alone, so evidence repeated by related columns (diagnoses, medication, earlier visits) is counted several times.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if logistic regression on the same categories is not better either, if the gap stays when the columns are made independent within each class by shuffling, or if the calibration slope of naive Bayes is 0.9 or more.

### Setup
- Input features: all 47 columns as categories. Neighbouring values of a numeric column are joined until a bin holds at least 2% of the training rows. `?` is its own category. Rare categories are merged below a chosen number of rows.
- Model: categorical naive Bayes: the logarithm of the class share plus one term per column.
- Training choices: additive smoothing. The final class is the largest probability after dividing by the class shares, which is the same as giving all classes equal prior probability.
- Rows used: all

### Model selection
- What was being chosen: the smoothing constant and the size below which categories are merged.
- Values tried: smoothing 0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300; merging below 1, 10, 50, 200 rows.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds: smoothing 0.1, 1, 1, 0.01, 1; merging below 50, 50, 10, 50, 10. Smoothing up to 3 changes the inner score very little.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.461 | 0.467 | 0.463 | 0.452 | 0.463 | 0.461 |
| Urgency score, training | 0.479 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.065 | +0.070 | +0.067 | +0.055 | +0.066 | +0.065 |
| ROC-AUC <30, validation | 0.660 | 0.673 | 0.668 | 0.641 | 0.663 | 0.656 |
| ROC-AUC <30, training | 0.686 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | -0.009 | -0.006 | -0.010 | -0.014 | -0.002 | -0.015 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.569 | 0.622 | - | 0.689 |
| >30 | 0.466 | 0.380 | 0.419 | - | 0.655 |
| <30 | 0.183 | 0.439 | 0.258 | 0.343 | 0.660 |

Macro-F1: 0.433. Accuracy: 0.488.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 28,078 | 10,904 | 10,373 |
| >30 | 10,097 | 12,143 | 9,749 |
| <30 | 2,754 | 2,988 | 4,503 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is lower than that of the first model on all 5 folds (average -0.009).
- **Reason: Confirmed.** The loss comes from counting dependent columns as independent; it disappears when the dependence is removed.

### Explanation
- Reason: the weights are found one column at a time.
  Test: logistic regression (default penalty) on exactly the same categories.
  Result: ROC-AUC of `<30` 0.666 against 0.660, higher on all folds (+0.0064, +0.0094, +0.0067, +0.0003, +0.0082). Confirmed.
- Reason: the harm comes from dependence between columns.
  Test: shuffle every column among the patients of the same class, in training and validation, which makes the columns independent within classes.
  Result: naive Bayes 0.717, logistic regression 0.718. The gap is gone. Confirmed. (All scores rise, because repeated evidence is replaced by independent evidence.)
- Reason: repeated evidence makes the probabilities too extreme.
  Test: calibration slope of the log-odds of `<30`; 1 is right.
  Result: 0.36 to 0.49 (average 0.43), against 0.79 for logistic regression. In the tenth of patients with the highest risk naive Bayes predicts 43% and 24% are `<30`; in the lowest tenth it predicts 0.5% and 3.7% are. After shuffling the slope is 0.85. Confirmed. This is the assumption of naive Bayes in `NOTES.md` failing.
- Where: without the four diagnosis columns naive Bayes does not lose (0.6601 with and without them), while logistic regression rises to 0.669, and the slope of naive Bayes goes from 0.43 to 0.62. Without discharge disposition the slope stays at 0.41.
- Fewer patients: with 1%, 3% and 10% of the patients naive Bayes ranks `<30` better (0.565 against 0.547, 0.600 against 0.579, 0.638 against 0.625). With 30% (about 22,000 rows) they are about equal (0.650 against 0.647), and with all rows logistic regression wins. Wrong but simple weights have less variance. The logistic regression here had an untuned penalty, which makes it look worse on few rows. **Correction:** with a well-chosen penalty logistic regression ranks better at every size, see `categorical_naive_bayes_then_logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty_towards_naive_bayes_weights__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares`.
- The urgency score is 0.065 above the first model only because that model takes the most probable class. With the same final choice the first model reaches 0.469 against 0.461.

### Verified
Not needed

### Ideas this raises
- Find which pairs of columns repeat each other's evidence.
- Let each column count for less than once.

## gaussian_and_categorical_naive_bayes__numbers_as_normal_distributions_and_rest_as_categories__class_means_and_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/gaussian_and_categorical_naive_bayes__numbers_as_normal_distributions_and_rest_as_categories__class_means_and_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 4 (Gaussian and categorical naive Bayes), 5
**Compared with:** categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares
**Direction:** Naive Bayes
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The script asks whether the other taught form of naive Bayes, normal distributions for numbers, suits these columns.

### Hypothesis
- What we expect: the urgency score is lower than that of categorical naive Bayes on every fold.
- Why we expect it: the three earlier-visit counts are mostly zero with a long tail, which a normal distribution describes badly. Their variance differs between classes, so a few large counts become enormous evidence and the evidence at zero is distorted.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if bins for only the three earlier-visit columns do not recover at least half of the loss, or recover less than bins for only the other five.

### Setup
- Input features: all 47 columns. The 8 numeric columns enter as numbers, raw or as log(1+x); the others are categories as in the compared experiment.
- Model: naive Bayes with a normal distribution per class for each number and counts for each category.
- Training choices: a share of the column's overall variance may be added to each class variance (widening), which makes extreme values less decisive. Final class as in the compared experiment.
- Rows used: all

### Model selection
- What was being chosen: raw or logarithm, widening, smoothing, size below which categories are merged.
- Values tried: widening 0, 0.03, 0.1, 0.3, 1, 3; smoothing and merging as in the compared experiment.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds: logarithm and widening 1 in all; smoothing 1, 0.01, 0.01, 1, 3; merging below 10, 50, 50, 10, 10.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.458 | 0.461 | 0.461 | 0.453 | 0.460 | 0.457 |
| Urgency score, training | 0.478 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | -0.003 | -0.006 | -0.002 | +0.000 | -0.003 | -0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.666 | 0.626 | 0.645 | - | 0.686 |
| >30 | 0.472 | 0.357 | 0.406 | - | 0.651 |
| <30 | 0.190 | 0.391 | 0.256 | 0.323 | 0.660 |

Macro-F1: 0.436. Accuracy: 0.506.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,892 | 9,897 | 8,566 |
| >30 | 12,108 | 11,412 | 8,469 |
| <30 | 3,382 | 2,856 | 4,007 |

### Status
- **Prediction: Inconclusive.** The urgency score is lower on 4 folds and 0.0004 higher on fold 3 (average -0.003).
- **Reason: Confirmed.** The earlier-visit counts cause the loss; bins for them alone recover all of it, bins for the others none.

### Explanation
- Reason: a normal distribution does not fit the earlier-visit counts.
  Test: replace the normal distributions by bins, only for the three visit columns or only for the other five.
  Result, with the chosen settings: all normal 0.458, visits in bins 0.462 (higher on all folds), other five in bins 0.455 (lower on all folds), all in bins 0.460. Confirmed.
- The same without repairs: with raw numbers and no widening the urgency score falls to 0.413. Bins for the visits alone bring it to 0.459, bins for the other five leave it at 0.413. Model selection hid most of this failure by choosing the logarithm and the widening.
- Size of the evidence: with raw numbers one count of emergency visits can add up to 3,300 to the log-odds of `<30` against NO on average over the folds, against 1.9 with bins. With the chosen settings it is still 20.
- What is not lost: each number alone ranks `<30` almost equally well either way (`number_inpatient` 0.607 and 0.607), and the full models tie (ROC-AUC 0.660 and 0.660). The normal distribution gets the size of the evidence wrong, not its order, so the damage is in the final choice.

### Verified
Not needed

### Ideas this raises
- none recorded

## logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 2 (penalties), 3 (logistic regression), 4, 5
**Compared with:** categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares
**Direction:** Naive Bayes
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The hypothesis follows the plain naive Bayes experiment, where a logistic regression with the default penalty overfitted (ROC-AUC of `<30` 0.711 in training, 0.666 in validation).

### Hypothesis
- What we expect: the urgency score is higher than that of categorical naive Bayes on every fold.
- Why we expect it: logistic regression finds the weights together, so repeated evidence is shared between related columns instead of counted several times. With a tuned penalty it no longer overfits, so nothing is left in which naive Bayes is safer.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the weights of the three diagnosis columns are not shrunk more, relative to naive Bayes, than those of discharge disposition, or if the gap between training and validation ROC-AUC of `<30` is not smaller than with the default penalty (0.045).

### Setup
- Input features: all 47 columns as categories. Neighbouring values of a numeric column are joined until a bin holds at least 2% of the training rows. `?` is its own category. Categories under 50 rows are merged (fixed, because 50 won or tied for naive Bayes).
- Model: multinomial logistic regression with one weight per category and class.
- Training choices: L2 penalty towards zero. Final class as for naive Bayes.
- Rows used: all

### Model selection
- What was being chosen: the penalty.
- Values tried: 10 values from 1e-6 to 0.03.
- How the winner was picked: highest average urgency score on 3 inner splits.
- Winner in each of the 5 folds: 0.001 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.485 | 0.477 | 0.469 | 0.471 | 0.470 |
| Urgency score, training | 0.490 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.013 | +0.018 | +0.014 | +0.016 | +0.008 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.602 | 0.643 | - | 0.703 |
| >30 | 0.474 | 0.405 | 0.437 | - | 0.667 |
| <30 | 0.201 | 0.417 | 0.271 | 0.343 | 0.675 |

Macro-F1: 0.450. Accuracy: 0.512.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,710 | 11,273 | 8,372 |
| >30 | 10,410 | 12,952 | 8,627 |
| <30 | 2,877 | 3,100 | 4,268 |

### Status
- **Prediction: Supported.** The urgency score is higher than that of naive Bayes on all 5 folds (average +0.013).
- **Reason: Confirmed.** The repeated diagnosis columns were shrunk most, and the tuned penalty removed much of the overfitting.

### Explanation
- Reason: weights found together share out repeated evidence.
  Test: size of each column's weights relative to those of naive Bayes (`<30` against NO).
  Result: diagnoses 0.30, 0.28 and 0.29, discharge disposition 0.41, `number_inpatient` 0.76; diagnoses are below discharge on all folds. `change`, which repeats `insulin` and `diabetesMed`, even turns negative (-0.18). Confirmed. The penalty itself also shrinks rare categories more, and diagnoses have many, so not all of the difference has to come from repetition.
- Reason: less overfitting.
  Test: ROC-AUC of `<30` in training minus validation.
  Result: 0.020 on average (0.005 to 0.041), below 0.045 on all folds. Confirmed.
- The probabilities are no longer too extreme: slope 1.04 against 0.43 for naive Bayes.
- Urgency 0.474 equals the logistic regression with chosen cut-offs on scaled numbers (0.474): turning numbers into bins neither helps nor hurts here.

### Verified
Not needed

### Ideas this raises
- Pull the weights towards those of naive Bayes instead of towards zero (script written, not yet run).

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 2, 3, 4, 5
**Compared with:** categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Naive Bayes
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. It follows `dependence_between_columns__within_each_class_by_shared_information_and_shared_evidence`, which showed which columns repeat evidence.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of plain categorical naive Bayes on every fold.
- Why we expect it: within the classes the evidence of diagnoses, number of diagnoses, medications and length of stay is repeated by other columns, while that of discharge disposition is not. Naive Bayes gives the repeated columns too much say. One weight per column can undo this without new weights for each category.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if one weight shared by all columns improves the ranking as much, if the weights do not fall as repetition rises, or if discharge disposition does not get a higher weight than each diagnosis column.

### Setup
- Input features: all 47 columns as categories. Neighbouring values of a numeric column are joined until a bin holds at least 2% of the training rows. `?` is its own category. Categories under 50 rows are merged.
- Model: naive Bayes gives each column's evidence, log p(value | class). A logistic regression then learns one weight per column, the same for all classes, and one bias per class. All weights equal to 1 is naive Bayes.
- Training choices: the evidence of a training patient comes from counts that exclude this patient's inner split, so the weights are not learned on evidence containing the patient's own label. The L2 penalty pulls the weights towards 1.
- Rows used: all
- Time: 43 minutes on the laptop.

### Model selection
- What was being chosen: smoothing and penalty.
- Values tried: smoothing 0.01, 0.1, 1, 10, 100; penalty 1e-5 to 0.1 in steps of 10.
- How the winner was picked: highest average urgency score on 3 inner splits.
- Winner in each of the 5 folds: smoothing 1, 1, 1, 0.1, 1; penalty 1e-5, 1e-5, 1e-4, 1e-4, 1e-5. The first is the edge of the range, but there the weights are practically free, and inner scores differ by under 0.001.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.470 | 0.480 | 0.472 | 0.462 | 0.467 | 0.466 |
| Urgency score, training | 0.482 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.008 | +0.013 | +0.009 | +0.010 | +0.004 | +0.005 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.073 | +0.084 | +0.076 | +0.066 | +0.071 | +0.070 |
| ROC-AUC <30, validation | 0.676 | 0.689 | 0.684 | 0.660 | 0.673 | 0.674 |
| ROC-AUC <30, training | 0.691 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.016 | +0.016 | +0.016 | +0.019 | +0.010 | +0.018 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.007 | +0.010 | +0.006 | +0.006 | +0.009 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.685 | 0.599 | 0.639 | - | 0.699 |
| >30 | 0.472 | 0.378 | 0.420 | - | 0.662 |
| <30 | 0.196 | 0.435 | 0.270 | 0.350 | 0.676 |

Macro-F1: 0.443. Accuracy: 0.504.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,564 | 10,627 | 9,164 |
| >30 | 10,746 | 12,098 | 9,145 |
| <30 | 2,853 | 2,932 | 4,460 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher than that of naive Bayes on all 5 folds (average +0.016).
- **Reason: Confirmed.** Columns whose evidence is repeated by others get low weights, and one shared weight does not help.

### Explanation
- Reason: naive Bayes is too extreme everywhere (the rival explanation).
  Test: one weight shared by all columns.
  Result: it settles at 0.44 and repairs the calibration (slope 0.99) but not the ranking: ROC-AUC of `<30` rises by 0.0016 against 0.0154 with a weight per column. Rejected; the balance between columns is what matters.
- Reason: weights fall as repetition rises.
  Test: rank correlation between a column's weight and the share of its evidence repeated by others.
  Result: -0.78 to -0.84 on the 5 folds. Confirmed.
- Reason: discharge disposition stands alone, diagnoses repeat each other.
  Test: their weights.
  Result: discharge 0.82, `number_inpatient` 0.79, diagnoses 0.43, 0.34 and 0.27, `number_diagnoses` 0.12, `time_in_hospital` -0.03, `change` -0.25. Confirmed on all folds.
- Learning the weights on rows that the counts already contain gives the diagnoses more weight (0.56, 0.47, 0.42) and a slightly worse ranking (0.674 against 0.676): their counts partly remember the labels.
- Separate weights per class add nothing (0.676).
- With one weight for each of the 47 columns it ranks `<30` as well as the tuned logistic regression with one weight per category (0.676 against 0.675). For `<30`, almost everything naive Bayes loses is the balance between columns. For NO and `>30` it stays about 0.004 behind.

### Verified
Not needed

### Ideas this raises
- Add pairs of columns as evidence of their own (script written, not yet run).

## ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 1, 2 (ridge), 3, 5, 6 (kernels)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. It is the linear reference for the kernels: same rows, columns, loss and final class choice. 20,000 rows are used because the kernel matrix grows with the square of the rows.

### Hypothesis
- What we expect: the urgency score is higher than that of the first model on every fold, although only 20,000 rows are used.
- Why we expect it: (a) dividing by the class shares repairs the neglect of `<30`, which is worth far more than (b) the ranking lost with fewer rows, and (c) squared error ranks patients about as well as cross-entropy on the same rows (ROC-AUC of `<30` within 0.01).
- What result would prove it wrong: lower on any fold. (a) is wrong if the same ridge model with the largest raw score also beats the first model, (b) if ROC-AUC of `<30` drops by more than 0.03, (c) if logistic regression on the same rows differs by more than 0.01.

### Setup
- Input features: all 47 columns. The 8 numeric columns are scaled to mean 0 and standard deviation 1; all others are one-hot encoded. `?` is its own category. Categories under 50 training rows are merged into one, which unseen categories also use. This gives about 380 columns, against 706 with all rows.
- Model: ridge regression on three 0/1 targets.
- Training choices: each score is divided by the class share and the largest wins.
- Rows used: 20,000 random training rows

### Model selection
- What was being chosen: the penalty.
- Values tried: 0.1 to 10,000 in steps of 10.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds: 100 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.458 | 0.465 | 0.463 | 0.453 | 0.453 | 0.456 |
| Urgency score, training | 0.489 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.061 | +0.068 | +0.067 | +0.056 | +0.056 | +0.060 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.694 | 0.538 | 0.606 | - | 0.692 |
| >30 | 0.443 | 0.358 | 0.396 | - | 0.649 |
| <30 | 0.185 | 0.496 | 0.270 | 0.371 | 0.663 |

Macro-F1: 0.424. Accuracy: 0.471.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 26,551 | 11,720 | 11,084 |
| >30 | 9,265 | 11,466 | 11,258 |
| <30 | 2,463 | 2,700 | 5,082 |

### Status
- **Prediction: Supported.** The urgency score is higher than that of the first model on all 5 folds (average +0.061).
- **Reason: Partly confirmed.** Parts (a) and (b) passed; part (c) did not, because logistic regression differs by more than 0.01 on 3 folds.

### Explanation
- Reason (a): the final class choice.
  Test: the same scores without dividing by the class shares.
  Result: urgency 0.368, below the first model (0.396); recall of `<30` 0.003. Confirmed.
- Reason (b): few rows cost little ranking.
  Test: ROC-AUC of `<30` against the first model.
  Result: 0.663 against 0.669. Confirmed.
- Reason (c): squared error ranks like cross-entropy.
  Test: logistic regression on the same rows.
  Result: it is lower by 0.0068, 0.0102, 0.0079, 0.0112 and 0.0108 for `<30`. Not confirmed as stated. The logistic regression had its default penalty while ridge was tuned, so this does not show that squared error is better.

### Verified
Not needed

### Ideas this raises
- none recorded

## kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2, 5, 6 (kernel ridge regression)
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The question of the direction in its simplest form. The explanation was extended after a first run, where the kernel gained on NO and `>30` but not on `<30`.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of ridge regression on the same 20,000 rows on every fold.
- Why we expect it: ridge adds up one effect per column. If readmission depends on combinations of columns or curved effects, patients similar in all columns share an outcome that no sum can express, and the RBF kernel can use it.
- What result would prove it wrong: lower on every fold. The reason is wrong if the part of the kernel's scores that a linear function cannot reproduce does not rank `<30` better than chance, or if adding the kernel's scores to those of ridge does not raise the ridge ROC-AUC.

### Setup
- Input features: exactly those of the compared ridge regression.
- Model: ridge regression with an RBF kernel on three 0/1 targets.
- Training choices: the width is a multiple of the median squared distance between two training rows. Same rows and final class choice as ridge.
- Rows used: the same 20,000 random training rows

### Model selection
- What was being chosen: width and penalty.
- Values tried: widths 0.125, 0.5, 2, 8 and penalties 0.1, 1, 10, 100, extended when the winner was at an edge (width 32 on 2 folds).
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds (width, penalty): (0.5, 10), (8, 1), (2, 1), (8, 0.1), (2, 1). They lie along a ridge of nearly equal inner scores.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.465 | 0.476 | 0.468 | 0.460 | 0.457 | 0.465 |
| Urgency score, training | 0.532 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.007 | +0.011 | +0.005 | +0.006 | +0.005 | +0.009 |
| ROC-AUC <30, validation | 0.664 | 0.674 | 0.670 | 0.650 | 0.660 | 0.664 |
| ROC-AUC <30, training | 0.756 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.001 | -0.003 | +0.004 | +0.001 | -0.002 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.699 | 0.552 | 0.617 | - | 0.700 |
| >30 | 0.463 | 0.377 | 0.415 | - | 0.660 |
| <30 | 0.185 | 0.478 | 0.267 | 0.363 | 0.664 |

Macro-F1: 0.433. Accuracy: 0.483.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,261 | 11,143 | 10,951 |
| >30 | 9,276 | 12,055 | 10,658 |
| <30 | 2,489 | 2,855 | 4,901 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is higher on 3 folds and lower on 2 (average +0.001).
- **Reason: Confirmed.** Similarity holds information beyond a sum, but little of it is about `<30`; most concerns `>30` and NO.

### Explanation
- Reason: the kernel knows something a sum cannot express.
  Test: remove from its scores what a linear function of the same columns reproduces (learned on unused training patients), and rank with the rest.
  Result: 10% of the variation of the `<30` score is not linear and ranks `<30` at 0.531 (0.517 to 0.562); for NO and `>30` it is 13% and 17%, ranking at 0.593 and 0.583. Confirmed, but weak for `<30`.
- Test: average the scores of ridge and kernel.
  Result: ROC-AUC of `<30` rises over ridge by 0.0024, 0.0028, 0.0024, 0.0005 and 0.0043. Confirmed.
- **Only curved effects of single columns:** rejected. Ridge that also gets every number as categories reaches 0.655 for `>30`, between ridge (0.649) and the kernel (0.660), and is worse than ridge for `<30` (0.659 against 0.663). Its penalty was not tuned.
- Where it helps `<30`: where a similar patient exists. The gain is +0.0046 in the third of patients closest to a training patient, and -0.0002 and -0.0008 in the others, but the folds disagree. Even the nearest patient is far: the median distance is 0.32 of that between two random patients. This is the curse of dimensionality named in `NOTES.md`.
- Overfitting is larger than for ridge: training ROC-AUC of `<30` 0.756 against 0.709.
- The urgency score is higher than ridge on all 5 folds (+0.007), through `>30` and NO.
- The 32-bit solution agrees with a 64-bit one within 0.00002.

### Verified
Not needed

### Ideas this raises
- Let columns that matter count more in the distance.
- Test whether products of two columns are enough.

## kernel_ridge_regression_polynomial_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/kernel_ridge_regression_polynomial_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2, 5, 6
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The hypothesis asks what the RBF kernel had found: mostly combinations of two columns, or more?

### Hypothesis
- What we expect: the urgency score is higher than that of ridge regression on the same 20,000 rows on every fold.
- Why we expect it: if the gain of the RBF kernel comes mostly from combinations of two columns, a polynomial kernel of degree 2, which contains exactly the squares and products of pairs, must find it too.
- What result would prove it wrong: lower on every fold. The reason is wrong if degree 2 gains less than half of what the RBF kernel gains over ridge in ROC-AUC of `>30`, or if degree 3 is better than degree 2 on every fold.

### Setup
- Input features: exactly those of the compared experiments.
- Model: ridge regression with the kernel (1 + x.x' / scale)^degree on three 0/1 targets.
- Training choices: the scale is a multiple of the average squared length of a row. Same rows and final class choice as the compared experiments.
- Rows used: the same 20,000 random training rows

### Model selection
- What was being chosen: degree, scale and penalty.
- Values tried: degrees 1, 2, 3; scales 0.25, 1, 4 and penalties 0.1 to 1,000, extended when the winner was at an edge.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds:

| Fold | Degree | Scale | Penalty |
|---|---|---|---|
| 1 | 2 | 1 | 10 |
| 2 | 3 | 16 | 1 |
| 3 | 3 | 0.25 | 1,000 |
| 4 | 2 | 4 | 1 |
| 5 | 3 | 0.25 | 1,000 |

The best inner scores of degrees 2 and 3 are close. On fold 1 they are 0.4663 and 0.4636; on fold 2, 0.4609 and 0.4619.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.466 | 0.476 | 0.467 | 0.462 | 0.457 | 0.468 |
| Urgency score, training | 0.522 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.008 | +0.012 | +0.005 | +0.009 | +0.005 | +0.012 |
| Urgency score minus `kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.001 | +0.001 | -0.000 | +0.002 | +0.000 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.559 | 0.621 | - | 0.700 |
| >30 | 0.463 | 0.371 | 0.412 | - | 0.660 |
| <30 | 0.187 | 0.482 | 0.269 | 0.366 | 0.666 |

Macro-F1: 0.434. Accuracy: 0.485.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,582 | 10,963 | 10,810 |
| >30 | 9,444 | 11,861 | 10,684 |
| <30 | 2,509 | 2,795 | 4,941 |

### Status
- **Prediction: Supported.** The urgency score is higher than that of ridge on all 5 folds (average +0.008).
- **Reason: Confirmed.** Degree 2 gains as much as the RBF kernel for `>30`, and degree 3 is not reliably better.

### Explanation
- Reason: the RBF kernel's gain comes mostly from combinations of two columns.
  Test 1: ROC-AUC of `>30` for degree 2 alone, with its own model selection, against ridge.
  Result: +0.0112 (+0.0133, +0.0118, +0.0096, +0.0091, +0.0120). The RBF kernel gains +0.0113. Degree 2 reaches more than half of the RBF gain on every fold. Confirmed.
  Test 2: degree 3 against degree 2.
  Result: urgency -0.0001 (-0.0029, -0.0010, +0.0028, -0.0017, +0.0021). Confirmed: combinations of three columns add nothing reliable with 20,000 rows.
- Reason: it is the products, not the squares of single columns.
  Test: write out the fitted degree 2 model and remove all products of different columns.
  Result: ROC-AUC falls on every fold, by 0.0070 for NO, 0.0074 for `>30` and 0.0064 for `<30`. For `<30` it ends 0.0035 below ridge. Confirmed for ranking. Urgency falls by 0.0021, but rises on fold 3.
  Limit: the rest of the model was not trained again after the removal. The written-out model differs from the real one by at most 0.0006 in any score.
- **One or two strong pairs:** rejected. The most important pair for `>30`, `num_medications` x `num_procedures`, costs only 0.0004 ROC-AUC when removed. `discharge_disposition_id` x `number_inpatient` and `medical_specialty` x `payer_code` cost 0.0003 each. All three matter on all 5 folds, but the gain is spread over many small pairs.
- Degree 1 matches ridge, as it should (urgency 0.4576 against 0.4578).
- The first run's `explain` did not finish, and its error was not kept. The unchanged script was run again and finished; these are the numbers of that run.

### Verified
Not needed

### Ideas this raises
- Products chosen by an L1 penalty on all rows are cheaper than this kernel (already done with linear regression).

## ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2, 5, 6
**Compared with:** kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The hypothesis builds on the RBF kernel, for which every column counts equally. The idea joins two taught methods to repair a diagnosed weakness.

### Hypothesis
- What we expect: the urgency score is higher than that of the RBF kernel on unweighted columns on every fold.
- Why we expect it: an RBF kernel gives every column the same say in who is similar. Most one-hot columns say little about readmission, so the most similar patients are alike in things that do not matter. Multiplying each column by the size of its ridge weight makes patients similar when they agree on what matters.
- What result would prove it wrong: lower on every fold. The reason is wrong if the 20 most similar training patients of a real `<30` patient do not contain a larger share of `<30` than with unweighted columns, or if the same weights handed to the wrong columns work as well.

### Setup
- Input features: those of the compared kernel, each column multiplied by the size of its ridge weights over the three classes (penalty 100).
- Model: ridge regression gives the column weights; kernel ridge regression with an RBF kernel on the weighted columns predicts.
- Training choices: the column weights are learned on the training rows only, and again in every inner split.
- Rows used: the same 20,000 random training rows

### Model selection
- What was being chosen: width and penalty.
- Values tried: as for the RBF kernel, with smaller widths allowed.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds (width, penalty): (2, 10), (2, 1), (0.125, 10), (0.5, 10), (0.125, 10).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.467 | 0.479 | 0.465 | 0.462 | 0.466 | 0.464 |
| Urgency score, training | 0.577 | - | - | - | - | - |
| Urgency score minus `kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.002 | +0.004 | -0.003 | +0.002 | +0.008 | -0.001 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.009 | +0.014 | +0.002 | +0.009 | +0.013 | +0.008 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.562 | 0.622 | - | 0.698 |
| >30 | 0.459 | 0.391 | 0.422 | - | 0.659 |
| <30 | 0.192 | 0.458 | 0.270 | 0.358 | 0.669 |

Macro-F1: 0.438. Accuracy: 0.491.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,728 | 11,695 | 9,932 |
| >30 | 9,597 | 12,513 | 9,879 |
| <30 | 2,502 | 3,055 | 4,688 |

### Status
- **Prediction: Inconclusive.** The urgency score is higher on 3 folds and lower on 2 (average +0.002).
- **Reason: Confirmed.** Neighbours do become more alike in outcome, and shuffled weights do not help, but the gain in urgency is not reliable.

### Explanation
- Reason: weighted neighbours are more relevant.
  Test: share of `<30` among the 20 most similar training patients.
  Result: near a real `<30` patient 15.5% against 13.5% unweighted, higher on all folds (base share 11.2%). Near NO patients it stays at 9.2% against 9.3%. Confirmed.
- Reason: the weights must belong to the right columns.
  Test: the same weights shuffled between columns, with full model selection.
  Result: urgency 0.458 against 0.467, no better than ridge (0.458). Confirmed.
- Why this is not enough: `number_inpatient` (27%) and discharge disposition (23%) now make up half of the distance, against 5% for each of the numeric columns before, so the other columns are almost ignored. ROC-AUC of `<30` rises (0.669 against 0.664) but that of NO falls (0.698 against 0.700).
- The square root of the weights, tried here only as a check, gave 0.470, which led to the next experiment.

### Verified
Not needed

### Ideas this raises
- Use the square root of the weights.

## ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2, 5, 6
**Compared with:** kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. A check inside `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` had already pointed this way on the same rows, so the script names the check on new samples of rows as the one that counts.

### Hypothesis
- What we expect: the urgency score is higher than that of the RBF kernel on unweighted columns on every fold.
- Why we expect it: with full weights earlier inpatient visits and discharge disposition make up half of the distance; with none, irrelevant columns hide the relevant ones. The square root lies in between.
- What result would prove it wrong: lower on every fold. The reason is wrong if the gain over unweighted columns disappears on two other random samples of 20,000 rows, or if the score does not peak at a middle strength when the power of the weights goes from 0 to 1.

### Setup
- Input features: those of the compared kernels, each column multiplied by the square root of the size of its ridge weights.
- Model and training choices: as in the experiment with full weights.
- Rows used: the same 20,000 random training rows

### Model selection
- What was being chosen: width and penalty.
- Values tried: as in the experiment with full weights.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds (width, penalty): (0.5, 10), (2, 10), (0.125, 10), (0.5, 10), (0.5, 10).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.470 | 0.482 | 0.468 | 0.464 | 0.467 | 0.469 |
| Urgency score, training | 0.570 | - | - | - | - | - |
| Urgency score minus `kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.005 | +0.006 | +0.000 | +0.004 | +0.010 | +0.004 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.003 | +0.003 | +0.003 | +0.002 | +0.001 | +0.005 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.012 | +0.017 | +0.005 | +0.010 | +0.014 | +0.013 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.566 | 0.625 | - | 0.701 |
| >30 | 0.465 | 0.384 | 0.421 | - | 0.662 |
| <30 | 0.192 | 0.470 | 0.272 | 0.364 | 0.671 |

Macro-F1: 0.439. Accuracy: 0.492.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,921 | 11,234 | 10,200 |
| >30 | 9,575 | 12,296 | 10,118 |
| <30 | 2,511 | 2,916 | 4,818 |

### Status
- **Prediction: Supported.** The urgency score is higher than without weights on all 5 folds (average +0.005), on fold 2 by only 0.0002.
- **Reason: Confirmed.** The gain returns on two new samples, though not on every fold of one, and a middle strength is best.

### Explanation
- Reason: the gain is not an accident of these rows.
  Test: choose and train everything again on two other samples of 20,000 rows.
  Result: +0.0030 (one fold negative, -0.0013) and +0.0046 (all folds positive). Confirmed on average.
- Reason: a compromise is best.
  Test: powers 0, 0.25, 0.5, 0.75 and 1.
  Result: urgency 0.4650, 0.4694, 0.4699, 0.4685, 0.4672. The peak is in the middle, but between 0.25 and 0.75 the differences are tiny. Confirmed.
- What improves is `<30`: ROC-AUC 0.671 against 0.664 unweighted and 0.663 for ridge. For NO and `>30` it stays as for the unweighted kernel (0.701 and 0.662).
- Overfitting is strong: training ROC-AUC of `<30` 0.792.
- The method was picked after seeing a check on the same folds, so the gain here is slightly optimistic; the new samples use other training rows but the same validation patients.

### Verified
Not needed

### Ideas this raises
- Use all rows.

## ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share.py
**Lectures:** 1, 2, 3, 5, 6
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. It is the linear reference for the kernel on all rows.

### Hypothesis
- What we expect: the urgency score is higher than that of the same ridge regression on 20,000 rows on every fold.
- Why we expect it: with 382 columns, 20,000 rows leave the weights of rare categories noisy, and more rows reduce that noise.
- What result would prove it wrong: lower on any fold. The reason is wrong if the gap between training and validation ROC-AUC of `<30` does not shrink, or if ROC-AUC of `<30` is not higher.

### Setup
- Input features: all 47 columns. The 8 numeric columns are scaled to mean 0 and standard deviation 1; all others are one-hot encoded. `?` is its own category. Categories under 50 training rows are merged into one, which unseen categories also use. The rule is the same as with 20,000 rows, but it now keeps about 706 columns instead of 380.
- Model and training choices: as in the compared experiment.
- Rows used: all

### Model selection
- What was being chosen: the penalty.
- Values tried: 0.1 to 10,000 in steps of 10.
- How the winner was picked: highest average urgency score on 5 inner splits.
- Winner in each of the 5 folds: 100 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.468 | 0.471 | 0.472 | 0.464 | 0.467 | 0.465 |
| Urgency score, training | 0.483 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.010 | +0.006 | +0.010 | +0.011 | +0.014 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.703 | 0.543 | 0.612 | - | 0.699 |
| >30 | 0.452 | 0.380 | 0.413 | - | 0.657 |
| <30 | 0.192 | 0.499 | 0.277 | 0.378 | 0.675 |

Macro-F1: 0.434. Accuracy: 0.481.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 26,777 | 11,958 | 10,620 |
| >30 | 8,953 | 12,145 | 10,891 |
| <30 | 2,381 | 2,753 | 5,111 |

### Status
- **Prediction: Supported.** The urgency score is higher than with 20,000 rows on all 5 folds (average +0.010).
- **Reason: Confirmed.** The gap between training and validation halves, and the ranking of `<30` improves on all folds.

### Explanation
- Reason: less noise in the weights.
  Test: ROC-AUC of `<30`, training minus validation.
  Result: 0.013, 0.012, 0.042, 0.029, 0.021 with all rows against 0.028, 0.037, 0.060, 0.053, 0.054. Smaller on all folds. Validation rises by 0.007 to 0.019. Confirmed.
- Not separated: more rows also let more categories reach 50 rows, so part of the gain may come from extra columns.
- Dividing by class shares is a simpler final choice than searched cut-offs and costs about 0.005 here: 0.468 against 0.473 for `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.

### Verified
Not needed

### Ideas this raises
- none recorded

## ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share.py
**Lectures:** 1, 2, 5, 6
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share; ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. The weighted kernel had won on 20,000 rows, and the script asks whether its advantage survives when both models get all rows.

### Hypothesis
- What we expect: the urgency score is higher than that of ridge regression on all rows on every fold.
- Why we expect it: (a) the kernel's advantage came from combinations of columns that a sum cannot express, and these do not go away with more rows; (b) combinations are rarer than single values, so the kernel should gain at least as much from extra rows as ridge.
- What result would prove it wrong: lower on every fold. (a) is wrong if ridge with a separate weight for each value of the number columns ranks `>30` as well as the kernel. (b) is wrong if ROC-AUC of `>30` rises less for the kernel than for ridge between 20,000 rows and all.

### Setup
- Input features: as with 20,000 rows, each column multiplied by the square root of the size of its ridge weights.
- Model: as with 20,000 rows. The kernel matrix is too large to store, so the equations are solved step by step with conjugate gradients on the graphics card.
- Training choices: final class as in the compared experiments.
- Rows used: all

### Model selection
- What was being chosen: width and penalty.
- Values tried: widths 0.125, 0.5, 2 and penalties 1, 3, 10, 30, 100, extended when the winner was at an edge.
- How the winner was picked: highest urgency score on **one** inner split instead of five, because each solution takes minutes. The choice is therefore noisier.
- Winner in each of the 5 folds (width, penalty): (2, 3), (0.5, 30), (0.125, 10), (0.125, 30), (0.5, 10).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.489 | 0.483 | 0.473 | 0.479 | 0.482 |
| Urgency score, training | 0.560 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.013 | +0.018 | +0.011 | +0.009 | +0.012 | +0.017 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.011 | +0.007 | +0.016 | +0.009 | +0.012 | +0.013 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.707 | 0.571 | 0.631 | - | 0.710 |
| >30 | 0.473 | 0.413 | 0.441 | - | 0.673 |
| <30 | 0.202 | 0.470 | 0.283 | 0.371 | 0.684 |

Macro-F1: 0.452. Accuracy: 0.504.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 28,163 | 11,653 | 9,539 |
| >30 | 9,307 | 13,196 | 9,486 |
| <30 | 2,382 | 3,047 | 4,816 |

### Status
- **Prediction: Supported.** The urgency score is higher than that of ridge on all 5 folds (average +0.013).
- **Reason: Partly confirmed.** Curves of single columns do not explain the advantage; that the kernel gains more from extra rows holds on average only.

### Explanation
- Reason (a): combinations, not curves.
  Test: ridge with one column per number value, on all rows.
  Result: ROC-AUC of `>30` 0.664 against 0.673 for the kernel, lower on all folds (0.0039 to 0.0122). For `<30` it is 0.674 against 0.684. Confirmed.
- Reason (b): the kernel gains more from extra rows.
  Test: rise of ROC-AUC of `>30` from 20,000 rows to all.
  Result: +0.0112 against +0.0081 for ridge, but the kernel gains less on folds 1 and 4. Not confirmed on every fold.
- More rows bring the nearest training patient only a little closer: 0.24 instead of 0.27 of the typical distance.
- Compared with the best model so far, `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` (urgency 0.483), `common.compare` gives -0.0018 (folds -0.0036, -0.0035, -0.0016, +0.0018, -0.0023): no clear difference. ROC-AUC of `<30` is 0.0037 higher (on fold 3 by only 0.00003); those of NO and `>30` tie. The kernel finds more `<30` patients (recall 0.470 against 0.392) at lower precision (0.202 against 0.217). The final class choices differ, so only the ROC-AUC comparison is about the models themselves.
- Overfitting depends on the chosen width: training ROC-AUC of `<30` is 0.72 on folds 1 and 2 and 0.90 on fold 3.
- The solver agrees with the exact formula on 10,000 rows: largest difference 0.0005, against a spread of scores of 0.07 to 0.17.
- **A mistake in the code:** none found. Nothing is learned from validation folds. Trained on shuffled labels (one shuffle, fold 1) it ranks at 0.518, 0.497 and 0.505 (NO, `>30`, `<30`). A solver 25 times stricter changes urgency by at most 0.0004.
- Weakness: one inner split is too noisy to choose the width. On fold 3 width 0.125 won by 0.0001. Width 0.5 and penalty 10 on every fold would give 0.4823, but that was seen afterwards, so it is not a result.
- With the narrow width (folds 3 and 4) it ranks patients with 4 or more earlier inpatient visits much worse than ridge (ROC-AUC of `<30` inside the group -0.165 and -0.143), because they have no close neighbours; see `kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left`.

### Verified
Not needed

### Ideas this raises
- Do the kernel and the products of columns find the same thing? (script written, not yet run)
- Give the kernel the same chosen cut-offs as the best model.

## multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class

**Script:** experiments/multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class.py
**Lectures:** 2, 3, 5, 9 (neural networks)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class
**Direction:** Neural networks
**Researcher was in:** not recorded: the session was stopped before the researcher reported.
**Motivated by:** not recorded: the session was stopped before the researcher reported. First test of the direction, on exactly the inputs of the first model.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the logistic regression on the same inputs on every fold.
- Why we expect it: the hidden layer learns combinations of columns and curved effects that a linear model cannot represent; combinations matter more than curves.
- What result would prove it wrong: not higher on every fold. The reason is wrong if a network without hidden layer trained in the same way gains as much, or if the gain disappears once both networks also get the numbers as bins.

### Setup
- Input features: all 47 columns. The 8 numeric columns are scaled to mean 0 and standard deviation 1; all others are one-hot encoded. `?` is its own category. Categories under 50 training rows are merged into one, which unseen categories also use.
- Model: multilayer perceptron with ReLU units and softmax output.
- Training choices: stochastic gradient descent in batches of 128, learning rate falling by a factor e every 10 epochs, L2 penalty on the weights, early stopping on inner splits. **The final class is the most probable one,** so the urgency score cannot be compared with models that use cut-offs.
- Rows used: all
- Time: 70 minutes, of which much went into the 12 extra networks per fold in `explain`.

### Model selection
- What was being chosen: hidden layers, learning rate, penalty, number of epochs.
- Values tried: hidden 16, 64, 256 and 64 then 32 units; learning rate 0.03, 0.1; penalty 0.0001, 0.001, 0.003; the last two extended when the winner was at an edge.
- How the winner was picked: lowest cross-entropy on 2 inner splits.
- Winner in each of the 5 folds (units, rate, penalty, epochs): (256, 0.1, 0.00003, 17), (256, 0.3, 0.001, 10), (256, 0.1, 0.001, 22), (256, 0.1, 0.001, 17), (64, 0.1, 0.0001, 26). 256 units was the largest size tried and was not extended.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.397 | 0.399 | 0.366 | 0.405 | 0.409 | 0.404 |
| Urgency score, training | 0.413 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.000 | +0.002 | -0.030 | +0.008 | +0.013 | +0.008 |
| ROC-AUC <30, validation | 0.681 | 0.690 | 0.691 | 0.665 | 0.678 | 0.682 |
| ROC-AUC <30, training | 0.706 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.012 | +0.011 | +0.013 | +0.010 | +0.014 | +0.011 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.627 | 0.827 | 0.712 | - | 0.713 |
| >30 | 0.514 | 0.410 | 0.448 | - | 0.674 |
| <30 | 0.428 | 0.024 | 0.046 | 0.030 | 0.681 |

Macro-F1: 0.402. Accuracy: 0.592.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 40,829 | 8,412 | 114 |
| >30 | 18,660 | 13,114 | 215 |
| <30 | 5,796 | 4,202 | 247 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher than that of the first model on all 5 folds (average +0.012).
- **Reason: Confirmed.** The hidden layer keeps most of its gain when curves are given to both networks, so combinations of columns matter.

### Explanation
- Reason: the hidden layer, not the way of training.
  Test: the same network without hidden layer, tuned in the same way; averages of 3 random starts.
  Result: ROC-AUC of `<30` 0.681 with and 0.675 without hidden layer, higher on all folds (+0.0056 to +0.0078). The remaining +0.005 over the first model comes from better regularisation, since that model had an untuned penalty. For NO and `>30` the hidden layer gives +0.013 and +0.012. Confirmed.
- Reason: combinations, not curves.
  Test: both networks also get every number in bins.
  Result: the hidden layer still gives +0.0059 for `<30` (0.0029 to 0.0093), +0.010 for NO and +0.008 for `>30`, positive on all folds. Confirmed; curves explain a small part.
- Against the logistic regression with a tuned penalty the gain for `<30` is +0.0045 (0.0029 to 0.0055, all folds).
- `<30` against `>30` improves little: 0.624 against 0.619 without hidden layer, and not on every fold.
- Why the urgency score does not rise (0.397 against 0.396): with the most probable class, recall of `<30` is 0.024. Dividing the same probabilities by the class shares gives 0.472.
- Fold 2 loses 0.030 urgency because it predicts `>30` too rarely (recall 0.25, against 0.39 to 0.53 on the other folds). It is the fold with learning rate 0.3; whether that is the cause was not tested. Different random starts change ROC-AUC by about 0.001 but the urgency score by about 0.004, so the networks agree on ranking more than on the level of the probabilities.
- Overfitting is moderate: training ROC-AUC of `<30` 0.706.

### Verified
Not needed

### Ideas this raises
- Give the network a sensible final class choice.
- Average several random starts, which should steady the level of the probabilities.

## categorical_naive_bayes_then_logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty_towards_naive_bayes_weights__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty_towards_naive_bayes_weights__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 2 (penalties), 3 (logistic regression), 4 (naive Bayes), 5 (validation)
**Compared with:** logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares; categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares
**Direction:** Naive Bayes
**Researcher was in:** FOCUS
**Motivated by:** the plain naive Bayes experiment, where naive Bayes ranked `<30` better than logistic regression on few rows. The script was written by the previous researcher; why it was preferred to an alternative is not recorded.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same logistic regression with a penalty towards zero, on every fold.
- Why we expect it: naive Bayes ranked `<30` better than logistic regression below about 22,000 rows, because counting one column at a time needs little data. With all rows this still holds for the many categories with few `<30` patients. A penalty towards zero forgets what the counts say about them; a penalty towards the naive Bayes weights keeps it.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the gain is not larger with 10% of the patients than with all, or if pulling towards naive Bayes weights shuffled within each column gives the same gain.

### Setup
- Input features: all 47 columns as categories, exactly as in the compared logistic regression (numeric bins of at least 2% of the rows, `?` as its own category, categories under 50 rows merged).
- Model: multinomial logistic regression, one weight per category and class. The L2 penalty measures the distance to a share of the naive Bayes weights (smoothing 1) instead of to zero.
- Training choices: the biases are not penalised. Final class: largest probability after dividing by the class shares.
- Rows used: all
- Time: 33 minutes on the PC, slightly over the limit.

### Model selection
- What was being chosen: the penalty, and the share of the naive Bayes weights it pulls towards.
- Values tried: penalty 0.0003, 0.001, 0.003, 0.01, 0.03; share 0.25, 0.5, 0.75, 1. The compared model tried 10 penalties and chose 0.001 on every fold. The five weakest, which scored worse there, were left out here to save time.
- How the winner was picked: highest average urgency score on 3 inner splits.
- Winner in each of the 5 folds: penalty 0.003, 0.001, 0.003, 0.003, 0.003; share 0.25, 0.25, 0.25, 0.5, 0.25. The share is at its lower edge on 4 folds. The next value below is 0, which is the compared model, so the range was not widened.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.473 | 0.485 | 0.477 | 0.466 | 0.469 | 0.470 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | -0.001 | +0.000 | -0.000 | -0.002 | -0.002 | -0.001 |
| Urgency score minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.012 | +0.018 | +0.014 | +0.014 | +0.007 | +0.009 |
| ROC-AUC <30, validation | 0.676 | 0.689 | 0.685 | 0.659 | 0.672 | 0.676 |
| ROC-AUC <30, training | 0.698 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.001 | +0.001 | +0.001 | +0.001 | +0.002 | +0.000 |
| ROC-AUC <30 minus `categorical_naive_bayes__all_columns_as_categories__class_counts_additive_smoothing__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.016 | +0.016 | +0.017 | +0.019 | +0.010 | +0.019 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.692 | 0.596 | 0.641 | - | 0.704 |
| >30 | 0.473 | 0.405 | 0.437 | - | 0.667 |
| <30 | 0.198 | 0.420 | 0.269 | 0.343 | 0.676 |

Macro-F1: 0.449. Accuracy: 0.510.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,417 | 11,299 | 8,639 |
| >30 | 10,244 | 12,960 | 8,785 |
| <30 | 2,827 | 3,118 | 4,300 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher on all 5 folds, but by only 0.0009 on average and practically zero on fold 5.
- **Reason: Confirmed.** The gain is larger with 10% of patients, disappears with shuffled weights, and comes from categories with few `<30` patients.

### Explanation
Gain in ROC-AUC of `<30`: +0.00098, +0.00064, +0.00091, +0.00170, +0.00004. The urgency score does not gain: +0.0002, -0.0005, -0.0024, -0.0015, -0.0007 (average -0.0010).

The checks below compare centres of the penalty. Each centre gets the penalty that is best on the validation fold (6 values up to 0.1), so none is held back by its penalty. These numbers only serve to compare the centres with each other. "Gain" is against a penalty towards zero.

- Reason: counts help most where data is scarce.
  Test: the gain with 10% of the patients (about 7,300 rows) against the gain with all.
  Result: 10%: +0.0039, +0.0040, +0.0019, +0.0026, +0.0048 (average +0.0034). 30%: average +0.0008. All: +0.0010, +0.0006, +0.0011, +0.0024, +0.0005 (average +0.0011). The gain is larger with 10% than with all on every fold. Confirmed.
- Reason: it is what naive Bayes says about each category that helps, not merely another centre.
  Test: naive Bayes weights shuffled within each column.
  Result: worse than zero on all folds with all rows (average -0.0019) and with 10% (average -0.0083). Confirmed.
- Reason: the help comes from categories with few `<30` patients (check added before the run).
  Test: use the naive Bayes centre only for categories with fewer than 100 `<30` training patients (about 560 of 820), or only for the others.
  Result: scarce only: +0.0002, +0.0008, +0.0014, +0.0011, +0.0006 (average +0.0008 of the +0.0011). Others only: average -0.0002, negative on 4 of 5 folds. Confirmed.
- Surprise: with 3% of the patients (about 2,200 rows) the naive Bayes centre is worse on all folds (average -0.0090). The best penalty was the strongest one tried, 0.1, for both centres, and the share was the one chosen for all rows, so this size is not a fair comparison. "The less data, the more it helps" is only shown from 10% upwards.
- **Correction to the premise:** naive Bayes alone does not beat a logistic regression with a well-chosen penalty on few rows. ROC-AUC of `<30`, naive Bayes against logistic regression:

| Share of patients | Naive Bayes | Logistic regression | Folds where naive Bayes is higher |
|---|---|---|---|
| 3% | 0.600 | 0.615 | 0 |
| 10% | 0.640 | 0.644 | 1 (fold 4, by 0.0006) |
| 30% | 0.651 | 0.663 | 0 |
| all | 0.661 | 0.675 | 0 |

  The earlier advantage of naive Bayes came mostly from the untuned penalty of the logistic regression. Caveat: here the logistic regression got the best of 6 penalties on the validation fold, while naive Bayes had fixed smoothing, which favours logistic regression a little.
- Why the gain is so small: with 73,000 rows, the categories where counts know more than the joint fit are rare, so they change the ranking of few patients.

### Verified
Not needed

### Ideas this raises
- none worth a test: the effect is too small to change decisions.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares.py
**Lectures:** 2, 3, 4, 5
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares; logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares
**Direction:** Naive Bayes
**Researcher was in:** FOCUS
**Motivated by:** one weight per column repaired the counting of repeated evidence, but cannot use what two columns say only together. The script was written by the previous researcher; why it was preferred to an alternative is not recorded.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same model without the pairs, on every fold.
- Why we expect it: one weight per column only removes the harm of dependence. Where two columns depend on each other differently in the three classes, their combination is evidence in itself, which neither naive Bayes nor any sum of one weight per category can use. Counting the pairs adds exactly this missing part.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the pairs stand out no more often on the real classes than on classes drawn from the model without pairs, in which no pair matters by construction.

### Setup
- Input features: all 47 columns as categories (numeric bins of at least 2% of the rows, `?` as its own category, categories under 50 rows merged).
- Model: the evidence of a column is log p(value | class). The extra evidence of a pair is log of (rows seen + caution) / (rows expected if the two columns were independent within the class + caution). A logistic regression learns one weight per column and per pair, the same for all classes, and one bias per class.
- Choosing pairs: all pairs of columns that vary (903 or 946 per fold) are ranked by how strongly their evidence agrees with what the model without pairs got wrong (a z-value). The strongest are added.
- Training choices: the evidence of a training patient always comes from counts without that patient's inner split. Column weights are pulled weakly towards 1 (1e-5), pair weights towards 0. Column smoothing is fixed at 1. Both fixed values were the most frequent choices in the model without pairs. Solved with Newton's method. Final class: largest probability after dividing by the class shares.
- Rows used: all
- Time: 13 minutes on the PC.

### Model selection
- What was being chosen: number of pairs, caution, penalty on the pair weights.
- Values tried: 10, 30, 100, 300 pairs; caution 10, 50; penalty 0.0001, 0.001, 0.01.
- How the winner was picked: highest average urgency score on 3 inner splits.
- Winner in each of the 5 folds: pairs 100, 300, 300, 300, 300; caution 10, 10, 10, 10, 50; penalty 0.001 in all. 300 is the edge, but the inner scores have flattened: 0.4748, 0.4770, 0.4790, 0.4792 for 10, 30, 100, 300 pairs (average over folds, caution 10, penalty 0.001). The range was not widened.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.491 | 0.484 | 0.474 | 0.478 | 0.477 |
| Urgency score, training | 0.554 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.011 | +0.010 | +0.012 | +0.011 | +0.011 | +0.011 |
| Urgency score minus `logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.006 | +0.006 | +0.007 | +0.005 | +0.007 | +0.007 |
| ROC-AUC <30, validation | 0.687 | 0.698 | 0.693 | 0.677 | 0.686 | 0.684 |
| ROC-AUC <30, training | 0.759 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.011 | +0.009 | +0.009 | +0.017 | +0.013 | +0.010 |
| ROC-AUC <30 minus `logistic_regression__all_columns_as_categories__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.012 | +0.011 | +0.009 | +0.018 | +0.015 | +0.008 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.707 | 0.577 | 0.635 | - | 0.714 |
| >30 | 0.475 | 0.410 | 0.440 | - | 0.677 |
| <30 | 0.200 | 0.463 | 0.280 | 0.367 | 0.687 |

Macro-F1: 0.452. Accuracy: 0.506.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 28,488 | 11,453 | 9,414 |
| >30 | 9,386 | 13,113 | 9,490 |
| <30 | 2,437 | 3,067 | 4,741 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher than without pairs on all 5 folds (average +0.011).
- **Reason: Confirmed.** Far more pairs stand out than chance allows, and the gain comes from what only the combination says.

### Explanation
Gain in ROC-AUC of `<30` over one weight per column: +0.0094, +0.0087, +0.0167, +0.0128, +0.0096. The compared model tuned its smoothing and column penalty, while they are fixed here. Without pairs, this script's own model gives almost the same gain: +0.0094, +0.0087, +0.0166, +0.0123, +0.0096. So the gain comes from the pairs.

- Reason: pairs hold real evidence.
  Test: draw classes from the model without pairs, three times per fold, and screen the pairs again.
  Result: pairs with z above 3: 128, 121, 128, 118, 125 on the real classes, against 10 on average and at most 15 in any draw. Largest z about 15, against 5 to 7.5. Confirmed.
- Rival reason: pairs only repair repeated evidence better, which one weight per category could also do (check added before the run).
  Test: split the evidence table of each chosen pair into the closest sum of one value per category, and the rest. Refit with only one of the two.
  Result, gain in ROC-AUC of `<30`:

| Pairs reduced to | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| The sum only | +0.0020 | +0.0014 | +0.0031 | +0.0032 | +0.0001 | +0.0020 |
| The rest only | +0.0098 | +0.0092 | +0.0069 | +0.0141 | +0.0105 | +0.0080 |

  The combination itself gives most of the gain. The rival is rejected as the main reason.
- Which pairs: 15 pairs are among the 20 strongest on all 5 folds, and 8 of them contain the discharge destination. The strongest on every fold is discharge destination with `number_inpatient` (z 14.9 to 16.0). Others are discharge destination with `number_diagnoses`, `diag_1`, `payer_code` and `age`, and `age` with `number_inpatient`. The rest are mostly administrative: `payer_code` with `medical_specialty`, and admission type with admission source or `medical_specialty`.
- What it helps: every pair of classes. Without pairs to with pairs: `<30` against NO 0.733 to 0.748, `<30` against `>30` 0.623 to 0.631, `>30` against NO 0.696 to 0.712; each is higher on all folds. Telling `<30` from `>30` gains least and stays weak.
- Against logistic regression on the same categories: urgency +0.0064 (+0.0060, +0.0066, +0.0052, +0.0075, +0.0067) and ROC-AUC of `<30` +0.0121, higher on all folds. Accuracy is lower on all folds (average -0.0064).
- Do not read training urgency (0.554) as plain overfitting. The training rows are scored with tables that contain their own labels, whereas the weights were learned on tables without them. This was not separated further.

### Verified
Not needed

### Ideas this raises
- Replace the simple final class choice by chosen cut-offs (done in the next experiment).
- Check whether the administrative pairs describe how visits were recorded instead of the patient.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3 (loss matrices), 4, 5 (choosing by our own metric)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Naive Bayes
**Researcher was in:** FOCUS
**Motivated by:** `common.compare` showed that naive Bayes with pairs ranks every class better than the products model on all folds, yet its urgency score was not better (-0.0023, folds disagree). That model had chosen cut-offs and this one did not. It was more useful than adding one weight per category, because the split of the pair tables had shown that this part gives little.

### Hypothesis
- What we expect: the urgency score is higher than that of the linear regression with products of common columns on every fold.
- Why we expect it: naive Bayes with pairs ranks each class better on every fold. It divided by the class shares, a rule not aimed at the urgency score, while the linear regression had chosen cut-offs. With the same kind of final choice the better ranking should show.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the linear regression does not fall behind when its scores are also divided by the class shares, or if choosing cut-offs does not raise the urgency score of naive Bayes with pairs.

### Setup
- Input features, model, rows: identical to naive Bayes with pairs, with the same chosen settings and so the same probabilities. Only the final class choice differs.
- Training choices: each probability is multiplied by a factor per class (NO = 1), and the largest product wins.
- Rows used: all
- Time: 11 minutes on the PC.
- Against the linear regression whole approaches are compared, so the difference cannot be credited to one part.

### Model selection
- What was being chosen: number of pairs, caution and penalty as in the compared experiment; then the factors of `>30` and `<30`.
- Values tried: as in the compared experiment. Factors: a 21 x 21 logarithmic grid, then a finer 13 x 13 grid around the winner, as in the logistic regression with chosen cut-offs.
- How the winner was picked: settings by average inner urgency score with division by class shares, exactly as before. Factors by the urgency score of the pooled predictions on 3 inner splits.
- Winner in each of the 5 folds: pairs 100, 300, 300, 300, 300; caution 10, 10, 10, 10, 50; penalty 0.001 in all. Factors for `>30`: 1.45, 1.49, 1.49, 1.45, 1.49. Factors for `<30`: 4.26, 4.26, 4.16, 4.16, 4.16. Dividing by class shares equals about 1.54 and 4.82.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.495 | 0.490 | 0.478 | 0.480 | 0.479 |
| Urgency score, training | 0.557 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.004 | +0.004 | +0.007 | +0.004 | +0.002 | +0.001 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | +0.004 | +0.003 | +0.003 | -0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.697 | 0.618 | 0.655 | - | 0.714 |
| >30 | 0.482 | 0.447 | 0.463 | - | 0.677 |
| <30 | 0.218 | 0.386 | 0.278 | 0.334 | 0.687 |

Macro-F1: 0.466. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,488 | 11,909 | 6,958 |
| >30 | 10,439 | 14,286 | 7,264 |
| <30 | 2,834 | 3,451 | 3,960 |

### Status
- **Prediction: Inconclusive.** The urgency score is higher than that of the products model on 4 folds and lower on fold 5 (average +0.0012).
- **Reason: Partly confirmed.** Chosen cut-offs raise the score on all folds, but with equal rules the better ranking does not show on every fold.

### Explanation
Urgency minus the products model: +0.0022, +0.0036, +0.0034, +0.0028, -0.0059.

- Reason, part 1: dividing by class shares was a poor final choice.
  Test: the same probabilities with chosen cut-offs.
  Result: urgency +0.0038, +0.0068, +0.0042, +0.0015, +0.0014 (average +0.0035). Confirmed. The lower factors call fewer patients `<30`: recall of `<30` falls from 0.463 to 0.387 and its F2 from 0.367 to 0.334, while F1 of NO rises from 0.635 to 0.655 and F1 of `>30` from 0.440 to 0.464.
- Reason, part 2: with the same rule the better ranking shows.
  Test: divide the saved scores of the products model by the class shares too.
  Result: naive Bayes with pairs minus products: +0.0039, -0.0015, +0.0039, +0.0055, -0.0029 (average +0.0018). It falls behind on 3 of 5 folds. Not confirmed.
- **Badly chosen cut-offs:** rejected. Factors that are best on the validation fold itself give 0.4851 against 0.4842 chosen. With such ideal factors the products model reaches 0.4845, so the two models also tie at their ceilings.
- Why better ranking gives so little: the advantage is thin and spread along the whole ranking. Share of `<30` patients found among the highest scores, pairs against products:

| Highest scores for `<30` | Pairs | Products | Folds where pairs find more |
|---|---|---|---|
| 2% | 0.076 | 0.070 | 5 |
| 10% | 0.252 | 0.245 | 4 |
| 20% | 0.405 | 0.399 | 4 |
| 30% | 0.528 | 0.524 | 4 |
| 90% | 0.973 | 0.966 | 5 |

  Around the cut-off (the model calls about 20% of patients `<30`) the gain is about 0.6 points of recall, and the folds disagree. ROC-AUC adds up the whole ranking, whereas the urgency score sees one point of it.
- Warning: this has the higher urgency score but finds fewer `<30` patients than division by class shares (3,960 against 4,741 of 10,245). F2 of `<30` falls while the two F1 scores rise. The average rewards this trade; clinically it may not be the better one.
- The margin for 32 models is 0.013, much larger than these differences, so which of the top models wins may be luck.

### Verified
Not needed now. If this model becomes a candidate for the final model, it needs a verifier.

### Ideas this raises
- Compare the top models by who they get right, not by their averages.
- Report recall of `<30` next to the urgency score when choosing the final model.

## logistic_regression__number_levels_plus_products_of_common_columns__cross_entropy_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__number_levels_plus_products_of_common_columns__cross_entropy_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (LASSO, ridge, polynomial features), 3 (logistic regression, cut-offs), 5 (model selection)
**Compared with:** linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Logistic regression with the chosen products
**Researcher was in:** FOCUS
**Motivated by:** products gave the best model (urgency 0.483), but only with squared error. For additive models the loss hardly mattered; whether that still holds with products was unknown. Changing only the loss answers this directly. Handing over a finished list of products would have changed two things at once.

### Hypothesis
- What we expect: with cross-entropy instead of squared error, the urgency score changes by less than 0.005 on every fold.
- Why we expect it: the two parts are the same information. Both losses pick the same products, and the final class only needs the order of the patients, which the products fix and the loss hardly touches. What cross-entropy does better is the level of the probabilities, which the chosen cut-offs already repair.
- What result would prove it wrong: a difference of 0.005 or more on any fold. The reason is wrong if (a) under half of the `<30` products chosen with cross-entropy are also chosen with squared error at an equal number of products, (b) products gain less than three quarters, or more than four thirds, as much ROC-AUC with cross-entropy as with squared error, or (c) the log loss of the squared error model is not worse.

### Setup
- Input features: exactly those of the compared linear regression with products: all columns one-hot encoded (`?` is its own category, categories under 50 training rows merged), scaled numbers, one 0/1 column per value of the numbers, and about 2,555 to 2,596 products of common columns. The list of candidate products is built, and products are chosen, on the training rows of each fold only.
- Model: softmax regression for three classes, with an L2 penalty on the main columns and an L1 penalty on the products, trained together.
- Training choices: scikit-learn cannot give two groups of columns different penalties, so the script has its own solver. It replaces cross-entropy by a parabola around the current weights and solves the same LASSO as the compared experiment, repeatedly. In a small synthetic check without products, its largest weight difference from scikit-learn was 0.0002. In the real run the slope of an unused product exceeds its limit by at most 1.3%. The products keep the tiny ridge (1) of the compared model.
- What differs from the compared model: the loss. The main penalty had to be chosen again, because the same number means a different strength under another loss.
- Rows used: all
- Run three times: the second and third runs added checks to `explain`; the scores did not change.

### Model selection
- What was being chosen: main penalty, L1 penalty, and the factors for `>30` and `<30` (NO is fixed at 1).
- Values tried: main 100, 30 (what the additive logistic regression chose, `C` = 0.01 or 0.03); L1 1,500 (no products), 333, 247, 182, 135, 100, 74, 55, all taken from the grid of the compared model; the usual factor grid.
- How the winner was picked: highest inner urgency score, 3 inner splits.
- Winner in each of the 5 folds: main 30, 100, 100, 100, 100; L1 135, 182, 135, 135, 182. Factors for `>30`: 1.53, 1.49, 1.57, 1.42, 1.49. Factors for `<30`: 4.48, 4.37, 4.60, 4.48, 4.37. Main 100 is the upper edge of only two values and was not extended.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.486 | 0.487 | 0.475 | 0.479 | 0.481 |
| Urgency score, training | 0.512 | - | - | - | - | - |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.006 | +0.000 | +0.001 | +0.002 | -0.003 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.004 | +0.009 | +0.009 | +0.006 | +0.011 |
| ROC-AUC <30, validation | 0.682 | 0.691 | 0.691 | 0.667 | 0.678 | 0.683 |
| ROC-AUC <30, training | 0.716 | - | - | - | - | - |
| ROC-AUC <30 minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.001 | +0.003 | +0.002 | +0.001 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.005 | +0.007 | +0.005 | +0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.614 | 0.652 | - | 0.711 |
| >30 | 0.483 | 0.437 | 0.458 | - | 0.674 |
| <30 | 0.213 | 0.393 | 0.276 | 0.336 | 0.682 |

Macro-F1: 0.462. Accuracy: 0.527.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,292 | 11,687 | 7,376 |
| >30 | 10,427 | 13,977 | 7,585 |
| <30 | 2,901 | 3,313 | 4,031 |

### Status
- **Prediction: Inconclusive.** Urgency stays within 0.003 on four folds, but falls by 0.0058 on fold 1 (average -0.0011).
- **Reason: Partly confirmed.** Same products and better probabilities passed; "the loss hardly touches the order" failed for `<30`, whose ranking improves on every fold.

### Explanation
- Reason: both losses choose the same products.
  Test: overlap at an equal number of products, taking the squared error products in the order they enter its path.
  Result: 73% of the `<30` products are shared (66% to 76% per fold), 81% for NO and 70% for `>30`. Against the squared error model with the nearest number of products, every shared product has the same sign. Confirmed.
- Reason: products and loss do not interact.
  Test: gain in ROC-AUC over the same model without products, for both losses at L1 135.
  Result: NO +0.0084 against +0.0087 and `>30` +0.0080 against +0.0084, so no interaction. For `<30`, +0.0071 against +0.0051 (ratio 1.39, above our limit of four thirds). Confirmed for NO and `>30`, rejected for `<30`.
- Reason: cross-entropy gives better probabilities.
  Test: log loss on the validation fold, after raising squared error outputs to at least 0.001 and making them add up to 1.
  Result: 0.858 to 0.867 against 0.862 to 0.872, better on all folds (by 0.003 to 0.006). About 0.9% of the squared error outputs for `<30` are below 0. Confirmed.
- Why does `<30` gain more? Reason (added after the first run): in a softmax the three classes share one total, so products chosen for NO and `>30` also move the probability of `<30`. Squared error fits `<30` alone.
  Test: cross-entropy for `<30` against the rest, on the same columns and penalties, so nothing is shared.
  Result, average ROC-AUC of `<30`:

| Main penalty 30 | Without products | With products (L1 135) |
|---|---|---|
| Softmax of 3 classes | 0.6753 | 0.6822 |
| `<30` against the rest | 0.6750 | 0.6810 |
| Squared error (main penalty 300) | 0.6752 | 0.6804 |

  Without products all three are equal. With products, the shared softmax adds 0.0012 (all folds, +0.0004 to +0.0026) and the loss itself 0.0006 (all folds, +0.0001 to +0.0011). Mostly confirmed: sharing gives about two thirds of the 0.0018, the loss a third. Taking the products of NO and `>30` out of the fitted softmax, without retraining, also lowers `<30` from 0.682 to 0.675 on average, and on every fold.
- **Cross-entropy is worse for `<30` without products:** rejected. At main penalty 100, `<30` against the rest is 0.0020 below squared error, but at 30 only 0.0003. The gap was the penalty: `<30` varies little, so the same number weighs more on it.
- Why does the better ranking not raise the urgency score? Reason (added after the second run): it sits away from the cut-off.
  Test: share of `<30` patients found when a fixed share of patients is flagged. The model flags about 21%.
  Result, cross-entropy minus squared error: 10% flagged -0.003 (lower on all folds), 20% -0.001 (folds disagree), 50% +0.002 (folds disagree), 80% +0.006 and 90% +0.007 (higher on all folds). Confirmed: cross-entropy sorts the safest patients better, and none of them is near the cut-off.
- **The cut-offs were chosen badly:** rejected. With the best cut-offs for each validation fold itself, cross-entropy gives 0.4838 and squared error 0.4845.
- Is the fold 1 loss of 0.0058 real? Drawing patients again at random gives the difference a standard deviation of about 0.002 on each fold. Fold 1 is 2.6 of these below zero, and fold 4 (+0.0021) about one above. The other folds do not repeat the loss, and its cause was not found.
- The models give the same class to 93% of patients. Rank correlation of the outputs is 0.994 (NO), 0.986 (`>30`) and 0.968 (`<30`).
- Overfitting is about the same: training urgency 0.512 for both, validation 0.482 and 0.483.
- Against the additive logistic regression: urgency +0.0076 on all 5 folds (+0.0036 to +0.0112), ROC-AUC +0.010 NO, +0.011 `>30`, +0.005 `<30`. Two things differ there, number levels and products, so this is not the value of the products alone.
- Margin: accuracy differs from the best linear regression by 0.002, far below 0.0137, so neither can be called the winner.

### Verified
Not needed

### Ideas this raises
- If probabilities are shown to a doctor, or used to rule out risk, prefer cross-entropy; for the urgency score it does not matter.
- Judge new features for `<30` by the patients found when about a fifth are flagged, because ROC-AUC can rise without that.

## logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__cutoffs_chosen_separately_for_patients_with_and_without_earlier_inpatient_visits

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__cutoffs_chosen_separately_for_patients_with_and_without_earlier_inpatient_visits.py
**Lectures:** 2 (penalties), 3 (loss matrices), 5 (choosing by our own metric)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Patients without earlier inpatient visits
**Researcher was in:** BROAD
**Motivated by:** `earlier_inpatient_visits__by_base_rate_and_ranking_inside_each_group` showed that the low recall comes from the share and not from the ranking. Group-specific cut-offs are the obvious repair, so they were tested before group-specific weights.

### Hypothesis
- What we expect: urgency differs by less than 0.004 from the same model with common cut-offs on every fold.
- Why we expect it: (1) the score counts a found patient or a false alarm the same whoever it is, so one loss matrix is best for everybody if the probabilities are right in both groups. (2) A higher recall in this group must therefore be paid for.
- What result would prove it wrong: a difference of 0.004 or more on any fold. Reason 1 is wrong if the mean probability of `<30` is off by more than 0.01 in either group, or if ideal separate cut-offs beat ideal common ones by more than 0.004 on average. Reason 2 is wrong if reaching the recall of the other group costs less than 0.01 urgency.

### Setup
- Input features: as in the compared experiment (8 numbers scaled, the rest one-hot, `?` as its own category, categories under 50 rows merged).
- Model: the same multinomial logistic regression with the same `C`, so the same probabilities. Factors for `>30` and `<30` are chosen separately for none and some.
- Training choices: only the final class choice differs.
- Rows used: all
- Time: 4 minutes on the PC.

### Model selection
- What was being chosen: `C`, exactly as in the compared experiment; then four factors.
- Values tried: `C` 0.0001 to 3 (10 values). Factors: for each group the 21 x 21 grid and then the finer 13 x 13 grid of the compared experiment, with every combination of the two groups.
- How the winner was picked: urgency score on the pooled predictions of 3 inner splits.
- Winner in each of the 5 folds: `C` 0.03, 0.01, 0.01, 0.03, 0.03. None: `>30` 1.49, 1.49, 1.49, 1.42, 1.45; `<30` 4.16, 4.60, 4.60, 4.48, 4.37. Some: `>30` 1.82, 1.78, 1.78, 2.17, 1.69; `<30` 5.61, 4.95, 4.95, 6.05, 4.83. Common, for comparison: about 1.52 and 4.55.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.484 | 0.482 | 0.468 | 0.472 | 0.473 |
| Urgency score, training | 0.490 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.004 | +0.001 | -0.001 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.609 | 0.646 | - | 0.701 |
| >30 | 0.474 | 0.440 | 0.457 | - | 0.663 |
| <30 | 0.212 | 0.375 | 0.271 | 0.325 | 0.677 |

Macro-F1: 0.458. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,050 | 12,159 | 7,146 |
| >30 | 10,735 | 14,091 | 7,163 |
| <30 | 2,952 | 3,447 | 3,846 |

### Status
- **Prediction: Supported.** Urgency changes by -0.0013 to +0.0037, always less than 0.004.
- **Reason: Confirmed.** Probabilities are right in both groups, ideal separate cut-offs gain 0.002, and equal recall costs 0.032 urgency.

### Explanation
- Reason 1: the probabilities are right in both groups, so one loss matrix serves everybody.
  Test: predicted and observed share of `<30` per group; best cut-offs on the validation fold itself.
  Result: none 0.086 predicted, 0.084 observed; some 0.163 and 0.167. Ideal common cut-offs give 0.4757, ideal separate ones 0.4780. Shuffled groups give 0.4774, 0.4774 and 0.4770, so most of even this gain is the freedom of two more factors fitting noise. Confirmed.
- Reason 2: a higher recall in this group must be paid for.
  Test: call more patients without visits `<30`, highest scores first, and leave the others unchanged.
  Result: confirmed. The cost of equal recall is 0.018 to 0.056 per fold.

| Recall without visits | Precision without visits | Called `<30` without visits | Urgency | F2 of `<30`, everybody |
|---|---|---|---|---|
| 0.10 | 0.243 | 3.6% | 0.472 | 0.306 |
| 0.20 | 0.184 | 9.2% | 0.475 | 0.331 |
| 0.30 | 0.153 | 16.6% | 0.471 | 0.348 |
| 0.40 | 0.140 | 24.2% | 0.465 | 0.362 |
| 0.50 | 0.128 | 32.9% | 0.455 | 0.371 |
| 0.58 (that of the others) | 0.121 | 40.4% | 0.442 | 0.374 |

- The common rule already stands near the best point of this table. Recall 0.30 without visits costs only 0.003 urgency, so clinical judgement could choose it.
- What the separate cut-offs actually do: they hardly touch the group without visits (recall 0.194 against 0.195). They raise the `>30` factor for the others, whose `>30` is slightly underestimated (0.428 predicted, 0.446 observed). F1 of `>30` rises on 4 folds and F2 of `<30` falls on 3.

### Verified
Not needed

### Ideas this raises
- Report the table of recall against precision without visits as a choice for clinicians.

## logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Patients without earlier inpatient visits
**Researcher was in:** BROAD
**Motivated by:** `patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs` showed that columns have different effects in the two groups. Cut-offs had just been shown not to be the problem, so the weights were next.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of one model for everybody on every fold.
- Why we expect it: (1) columns mean something different without earlier visits, so own weights help. (2) The group has two thirds of the rows, so own weights gain more than the lost rows cost.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if, inside the group, its own model does not beat a model trained on equally many random patients. Reason 2 is wrong if, inside the group, its own model does not beat the model trained on everybody.

### Setup
- Input features: as in the compared experiment. Scaling and categories are learned on both groups together, so that only the weights differ.
- Model: two multinomial logistic regressions, one for none and one for some. Each patient gets the probabilities of the own group's model.
- Training choices: L2 penalty per group; common cut-offs for both groups.
- Rows used: all
- Time: 8 minutes on the PC.

### Model selection
- What was being chosen: `C` for each group, and two common factors.
- Values tried: `C` = 0.001, 0.003, 0.01, 0.03, 0.1, 0.3 for each group (36 combinations); factor grids as before.
- How the winner was picked: urgency score on the pooled predictions of 3 inner splits.
- Winner in each of the 5 folds: `C` without visits 0.03 in all; with visits 0.03, 0.03, 0.01, 0.03, 0.01; none at the edge. Factors for `>30`: 1.46, 1.53, 1.49, 1.46, 1.49. For `<30`: 4.06, 4.37, 4.26, 4.16, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.483 | 0.480 | 0.469 | 0.473 | 0.469 |
| Urgency score, training | 0.495 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.000 | +0.002 | +0.002 | -0.000 | -0.002 |
| ROC-AUC <30, validation | 0.676 | 0.685 | 0.688 | 0.660 | 0.672 | 0.675 |
| ROC-AUC <30, training | 0.702 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | +0.002 | -0.000 | -0.001 | -0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.685 | 0.617 | 0.649 | - | 0.702 |
| >30 | 0.473 | 0.432 | 0.452 | - | 0.664 |
| <30 | 0.213 | 0.372 | 0.271 | 0.324 | 0.676 |

Macro-F1: 0.457. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,431 | 11,976 | 6,948 |
| >30 | 11,010 | 13,820 | 7,159 |
| <30 | 3,013 | 3,417 | 3,815 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is higher on one fold and lower on four (-0.0029 to +0.0024, average -0.0007).
- **Reason: Partly confirmed.** Own weights help at equal numbers of rows, but the rows of the other group are worth about as much.

### Explanation
Test for both reasons: models trained on different patients and scored inside one group, all at `C` = 0.03. ROC-AUC of `<30`:

| Trained on | Scored on none | Scored on some |
|---|---|---|
| Own group | 0.6441 | 0.6358 |
| Equally many random patients (average of 3) | 0.6396 | 0.6321 |
| Everybody | 0.6427 | 0.6402 |
| Only the other group | 0.5982 | 0.5962 |

- Reason 1: columns mean something different in the two groups.
  Result: at equal numbers of rows, own patients teach more than random ones: +0.0045 without visits, on all 5 folds, and +0.0037 with visits. At `C` = 0.01 the gain without visits is +0.0020 and fold 1 is lower. Confirmed, but small.
- Reason 2: own weights gain more than the lost rows cost.
  Result: without visits, the own model is only +0.0014 above the model trained on everybody, and fold 1 is lower. Rejected.
- What happens instead: both groups share most of their pattern. A model trained only on the other group still reaches 0.598 and 0.596. With visits (one third of the rows), going from random patients of the same number to everybody is worth 0.0081, twice what own weights give (0.0037), so that group loses 0.0044.
- **More overfitting:** consistent, not a separate test. Training urgency is 0.495 (compared model 0.490), validation 0.475 (0.474).

### Verified
Not needed

### Ideas this raises
- Common weights with penalised corrections per group: all rows are used, and weights can still differ.

## logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_patients_with_and_without_earlier_inpatient_visits__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_patients_with_and_without_earlier_inpatient_visits__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (feature maps, penalties), 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Patients without earlier inpatient visits
**Researcher was in:** FOCUS
**Motivated by:** separate models showed that own weights and the rows of the other group are both worth something and cancel out. Corrections were a direct repair of that diagnosed weakness; the alternative, more flexible models, belongs to other directions.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same model without corrections on every fold.
- Why we expect it: (1) the weights really differ between the groups. (2) Separate models lose the other group's rows; common weights with penalised corrections keep them.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if corrections for shuffled groups give half of the gain or more. Reason 2 is wrong if the separate models rank `<30` as well or better on any fold. No gain is expected for `<30` against `>30` among patients sent home without visits.

### Setup
- Input features: those of the compared experiment, plus one copy of all columns per group that is zero for the other group.
- Model: one multinomial logistic regression. A patient's weight is the common weight plus the correction of the group.
- Training choices: L2 penalty; multiplying the copies by the root of `freedom` penalises corrections 1/`freedom` times as strongly as common weights. It uses the technique of the corrections per discharge destination, with other groups.
- Rows used: all
- Time: 22 minutes on the PC.

### Model selection
- What was being chosen: `C`, freedom of the corrections, and two factors.
- Values tried: `C` = 0.01, 0.03, 0.1; freedom = 0, 0.03, 0.1, 0.3, 1; factor grids as before.
- How the winner was picked: urgency score on the pooled predictions of 3 inner splits.
- Winner in each of the 5 folds: `C` 0.03 in all; freedom 0.1, 0.1, 0.03, 0.03, 0.1; none at the edge. Factors for `>30`: 1.49, 1.49, 1.53, 1.53, 1.53. For `<30`: 4.37, 4.37, 4.37, 4.48, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.483 | 0.482 | 0.469 | 0.473 | 0.473 |
| Urgency score, training | 0.495 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.004 | +0.002 | +0.000 | +0.003 |
| Urgency score minus `logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | +0.002 | +0.000 | +0.000 | +0.004 |
| ROC-AUC <30, validation | 0.679 | 0.687 | 0.690 | 0.663 | 0.675 | 0.678 |
| ROC-AUC <30, training | 0.701 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.004 | +0.003 | +0.002 | +0.001 |
| ROC-AUC <30 minus `logistic_regression_for_each_group_with_and_without_earlier_inpatient_visits__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.002 | +0.001 | +0.003 | +0.003 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.606 | 0.645 | - | 0.704 |
| >30 | 0.473 | 0.437 | 0.454 | - | 0.666 |
| <30 | 0.210 | 0.383 | 0.271 | 0.329 | 0.679 |

Macro-F1: 0.457. Accuracy: 0.522.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,925 | 12,145 | 7,285 |
| >30 | 10,563 | 13,988 | 7,438 |
| <30 | 2,886 | 3,439 | 3,920 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all 5 folds, by 0.0002 to 0.0037 (average 0.0018).
- **Reason: Confirmed.** Corrections for shuffled groups lower the ranking, and separate models are worse on every fold.

### Explanation
- Reason 1: the weights really differ.
  Test: corrections for groups shuffled between patients, at `C` = 0.03.
  Result: real groups gain +0.0015 (freedom 0.1) and +0.0010 (0.3); shuffled groups lose 0.0011 and 0.0022. Confirmed.
- Reason 2: common weights must be kept.
  Test: compare with the separate models, and vary the freedom.
  Result: separate models are lower on all folds (by 0.0013 to 0.0035). By freedom 0.03, 0.1, 0.3 and 1 the gain is +0.0015, +0.0015, +0.0010 and -0.0004: only small corrections pay. Confirmed.
- Which corrections matter? For discharge destination alone they give the whole gain for `<30` (+0.0015, positive on all folds). Age alone gives +0.0005 (3 folds), diagnoses alone 0.0000. For NO, age matters most (+0.0018 of +0.0021 at freedom 0.3).
- What they say: without earlier visits, the destination weighs more for `<30`. Difference of the weights (none minus some), same sign on all folds: home -0.08 to -0.16, nursing facility +0.07 to +0.13, rehabilitation +0.04 to +0.12. This is association, not cause.
- Who gains? Patients without visits: ROC-AUC of `<30` inside the group +0.0015 to +0.0057 on all folds (0.6425 to 0.6462). Patients with visits: 0.6397 to 0.6398, folds disagree. With equally many alarms, recall without visits rises from 0.149 to 0.161 on average (4 of 5 folds) and with visits falls from 0.645 to 0.628, so alarms partly move from one group to the other.
- Where nothing was expected: `<30` against `>30` for patients sent home without visits goes from 0.5555 to 0.5566, and the folds disagree.
- Urgency is higher on all 5 folds, but on folds 1 and 4 by only 0.0004 and 0.00003 (average +0.0019). By our definition this is "better"; in practice it is tiny. The margin for 46 models is 0.014.
- Cost: training urgency 0.495 against 0.490, so slightly more overfitting.

### Verified
Not needed. The gain is too small to support a choice of the final model by itself.

### Ideas this raises
- Correct only the discharge destination by history: one small set of products gives the whole gain for `<30`.

**Note for the logs:** in "Which corrections matter?", drop the words "Added after no surprise, as a description"; the check was planned from the start.

## logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_diagnosis_sections_and_chapters__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Diagnoses
**Researcher was in:** BROAD
**Motivated by:** `diagnoses__by_variance_explained_beyond_other_columns_in_each_representation`: about 70% of what one-hot codes fit for `<30` is noise, and sections hold about 70% of the codes' information with under half of the columns. Sharing weights is the direct cure. The main alternative, combinations with the destination, was submitted at the same time.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same logistic regression with codes only on every fold.
- Why we expect it: each code must learn its weight from its own few rows. Codes of one section behave partly alike, so section and chapter columns let the penalty shrink a rare code towards its section instead of towards 0.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if groups with the codes dealt out at random gain half as much or more, or if the gain is not larger with a quarter of the training patients than with all.

### Setup
- Input features: as in the compared model (8 numeric columns scaled, all others one-hot, `?` its own category, categories under 50 training rows merged). Added: the ICD-9 section and chapter of each of the three diagnoses, one-hot, under 50 rows merged. Chapters are the usual ones, with diabetes (250) apart. V codes keep their own code as section, E codes form one group, missing is its own group. About 995 columns.
- Model: multinomial logistic regression, then a factor per class.
- Training choices: one L2 penalty for all columns, so a code's effect is its own weight plus those of its section and chapter.
- Rows used: all

### Model selection
- What was being chosen: `C` and the factors of `>30` and `<30`.
- Values tried: `C` = 0.001, 0.003, 0.01, 0.03, 0.1, 0.3; factors as in the compared model.
- How the winner was picked: highest urgency score on the pooled predictions of 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.01, 0.03, 0.03. Factors for `>30`: 1.53, 1.49, 1.53, 1.49, 1.53. For `<30`: 4.60, 4.26, 4.48, 4.37, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.479 | 0.478 | 0.469 | 0.474 | 0.472 |
| Urgency score, training | 0.492 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.004 | -0.000 | +0.002 | +0.001 | +0.002 |
| ROC-AUC <30, validation | 0.676 | 0.687 | 0.686 | 0.659 | 0.672 | 0.678 |
| ROC-AUC <30, training | 0.698 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.000 | -0.000 | -0.001 | -0.001 | +0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.612 | 0.646 | - | 0.701 |
| >30 | 0.472 | 0.439 | 0.455 | - | 0.663 |
| <30 | 0.212 | 0.369 | 0.269 | 0.321 | 0.676 |

Macro-F1: 0.457. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,183 | 12,274 | 6,898 |
| >30 | 10,820 | 14,045 | 7,124 |
| <30 | 3,017 | 3,449 | 3,779 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is lower on 4 folds and higher on one (average -0.0005).
- **Reason: Rejected.** Codes of one section are not alike for `<30`; that was confirmed instead.

### Explanation
- Reason: codes can borrow from their relatives.
  Test: deal the codes at random to the groups (two deals), and train on a quarter of the patients.
  Result: random groups cost 0.0021 and 0.0020, real groups 0.0005, so real groups are better than random but still no gain. With a quarter of the patients they do not help either: -0.0010, -0.0026 and -0.0038 at `C` = 0.01, 0.03 and 0.1. Rejected.
- Reason (added after the first run): codes of a section are not alike beyond what the other columns say.
  Test: learn the code weights for `<30` on two separate halves of the patients. Correlate each code with itself and with the average of its relatives in the other half.
  Result: 0.42 with itself (0.40 to 0.47 on the folds), -0.10 with its relatives (-0.16 to -0.01). The weights are real, but neighbours in ICD-9 do not predict them. Confirmed.
- **The extra columns only loosen the penalty on the diagnoses:** partly confirmed. Shrinking codes and groups to half their size turns the loss into +0.0011 over the unscaled codes, but codes alone at 0.7 already give +0.0006, and the rest is not positive on every fold.
- Do diagnoses matter at all with a tuned penalty? Same `C` without any diagnosis: ROC-AUC of `<30` 0.6712 against 0.6768 with codes (+0.0039, +0.0067, +0.0028, +0.0083, +0.0062). For NO: 0.691 against 0.701. This corrects the first model, whose weaker penalty let the codes add as much noise as signal.
- How fine must they be? Instead of codes, chapters give +0.0014 over no diagnoses, sections +0.0031, codes +0.0056. The detail is where the information is.
- With a quarter of the patients, codes add +0.0036 at `C` = 0.01 and -0.0015 at `C` = 0.1: whether they help depends on the penalty.
- Patients with a rare code (under 200 rows) do not gain: 0.6814 without groups, 0.6810 with.

### Verified
Not needed

### Ideas this raises
- Penalise the diagnosis columns more than the others.
- Look at which codes hold the information, and with which other column.

## logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties, products of columns), 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Diagnoses
**Researcher was in:** BROAD
**Motivated by:** `diagnoses__by_variance_explained_beyond_other_columns_in_each_representation`: the illness with the destination could add 5.9 thousandths for `<30`, more than any other form. Pairs of illnesses promised only 1.5.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without the combinations on every fold.
- Why we expect it: (1) what an illness says about an early return depends on where the patient goes. (2) This happens where patients are handed over to other care, so the gain should come from destinations other than home.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if combinations with shuffled destinations gain half as much or more, or if another column combined with the destination gains as much. Reason 2 is wrong if combinations for destinations other than home give less than 80% of the gain.

### Setup
- Input features: as in the compared model, plus one 0/1 column for every combination of the ICD-9 chapter of `diag_1` and the discharge code with at least 50 training rows. All others share one column. About 814 columns.
- Model: multinomial logistic regression, then a factor per class.
- Training choices: one L2 penalty for all columns.
- Rows used: all

### Model selection
- What was being chosen: `C` and the factors.
- Values tried: `C` = 0.001, 0.003, 0.01, 0.03, 0.1, 0.3; factors as in the compared model.
- How the winner was picked: highest urgency score on 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.01, 0.03, 0.01. Factors for `>30`: 1.53, 1.57, 1.57, 1.57, 1.53. For `<30`: 4.60, 4.71, 4.60, 4.71, 4.48.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.485 | 0.480 | 0.467 | 0.474 | 0.472 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | +0.002 | +0.000 | +0.001 | +0.002 |
| ROC-AUC <30, validation | 0.680 | 0.691 | 0.688 | 0.663 | 0.676 | 0.680 |
| ROC-AUC <30, training | 0.699 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.002 | +0.003 | +0.003 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.599 | 0.641 | - | 0.702 |
| >30 | 0.468 | 0.439 | 0.453 | - | 0.664 |
| <30 | 0.212 | 0.388 | 0.274 | 0.332 | 0.680 |

Macro-F1: 0.456. Accuracy: 0.520.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,568 | 12,535 | 7,252 |
| >30 | 10,409 | 14,049 | 7,531 |
| <30 | 2,860 | 3,412 | 3,973 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0025 to 0.0037 (0.677 to 0.680).
- **Reason: Partly confirmed.** The gain comes from destinations other than home, but the illness is not special: admission type gains almost as much.

### Explanation
- Reason: the pairing of illness and destination matters.
  Test: shuffle destinations between patients, in the combinations only; and add the chapter alone.
  Result (same `C`): real combinations +0.0032, shuffled -0.0008, chapter alone -0.0004. Confirmed.
- Reason: this is special to the illness.
  Test: combine 13 other columns with the destination in the same way.
  Result: admission type +0.0029, payer +0.0027, admission source +0.0020, number_inpatient +0.0019, `diag_2` +0.0007. The illness is first on average, but admission type is ahead on fold 3, and payer on folds 1 and 5. Rejected. Admission type, source and illness may all describe the same thing: what kind of stay it was.
- Is it still new when 11 other columns are combined with the destination? Those give +0.0076 together, and the illness adds another 0.0013 (0.0009 to 0.0016, all folds). About 40% of its gain is its own.
- Reason: the gain comes from handing patients over.
  Test: combinations for some destinations only.
  Result: all but home +0.0034, home alone -0.0001. By destination: home with care +0.0011, nursing facility +0.0004, rehabilitation +0.0002, and everything outside codes 1, 3, 6 and 22 +0.0022. Confirmed.
- Where exactly? Among patients sent to another short-term hospital (about 379 per fold), ROC-AUC of `<30` rises from 0.635 to 0.729, on all folds. Elsewhere at most from 0.638 to 0.644.
- Where is the additive model most wrong (validation patients, observed against expected `<30`)? Bone and joint diseases sent home with care: 0.04 against 0.10. Circulation sent to another hospital: 0.09 against 0.14. Bones and joints at rehabilitation: 0.26 against 0.19. The combinations halve such errors but do not remove them.
- Urgency: +0.0014 on all 5 folds (+0.0002 to +0.0020), so "better" by our rule but tiny. Accuracy is 0.001 lower, far inside the margin (0.013), so the winner may be luck by that guide.

### Verified
Not needed

### Ideas this raises
- Use the exact code instead of the chapter.
- Treat patients sent to another hospital as a group of their own.
- Give the combinations to the best product model.

## logistic_regression__all_columns_one_hot_and_scaled_plus_code_of_first_diagnosis_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_code_of_first_diagnosis_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Diagnoses
**Researcher was in:** FOCUS
**Motivated by:** `diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike`: codes of a chapter are not alike, and the strongest combinations are single codes. This follows the promising approach; the alternative was to move on to pairs of illnesses, which promised less.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than with combinations of chapter and destination on every fold.
- Why we expect it: (1) the exact reason for the stay matters, not the family of the illness: V57, V58 and other V codes share a chapter but deviate differently. (2) The information sits in a few combinations that describe a next step of care.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if chapters by the same kinds of destination rank `<30` as well. Reason 2 is wrong if the 10 combinations that deviate most in the training rows give less than half of the gain over the model without combinations.

### Setup
- Input features: as in the additive model, plus one 0/1 column for every combination of the exact `diag_1` code and the kind of destination with at least 50 training rows. All others share one. Seven kinds: home (1), home with care (6, 8), nursing facility (3, 4, 24), rehabilitation (22), another short-term hospital (2), other inpatient care (5, 9, 10, 15, 23, 27-30), and the rest. About 945 columns.
- Model: multinomial logistic regression, then a factor per class.
- Training choices: one L2 penalty. Destinations were grouped so that more combinations reach 50 rows. Two things therefore differ from the chapter model (code and grouping); `explain` separates them.
- Rows used: all. The idea came from an exploration of the whole training file, but every weight and every choice of combinations uses training folds only.

### Model selection
- What was being chosen: `C` and the factors.
- Values tried: `C` = 0.001, 0.003, 0.01, 0.03, 0.1, 0.3; factors as before.
- How the winner was picked: highest urgency score on 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.03, 0.01, 0.01, 0.01. Factors for `>30`: 1.49, 1.53, 1.57, 1.57, 1.57. For `<30`: 4.71, 4.60, 4.48, 4.71, 4.60.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.481 | 0.479 | 0.467 | 0.471 | 0.473 |
| Urgency score, training | 0.492 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.004 | -0.001 | +0.000 | -0.003 | +0.001 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.002 | +0.001 | +0.001 | -0.002 | +0.003 |
| ROC-AUC <30, validation | 0.679 | 0.689 | 0.688 | 0.663 | 0.677 | 0.679 |
| ROC-AUC <30, training | 0.699 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | -0.000 | -0.001 | +0.000 | -0.002 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.002 | +0.004 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.601 | 0.642 | - | 0.702 |
| >30 | 0.468 | 0.432 | 0.448 | - | 0.664 |
| <30 | 0.210 | 0.391 | 0.273 | 0.333 | 0.679 |

Macro-F1: 0.454. Accuracy: 0.518.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,644 | 12,348 | 7,363 |
| >30 | 10,472 | 13,805 | 7,712 |
| <30 | 2,874 | 3,364 | 4,007 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is lower than with chapters on 4 folds and higher on one (average -0.0009).
- **Reason: Partly confirmed.** Few combinations matter, but exact codes are not better than chapters under this penalty.

### Explanation
- Reason: exact codes say more than chapters.
  Test: chapters with the same kinds of destination, same `C`.
  Result: gain over the additive model 0.0031 with chapters (both groupings of destinations), 0.0022 with codes. Rejected.
- Reason: a few combinations carry it.
  Test: only the combinations that deviate most from the additive model in the training rows.
  Result: 1 combination gives +0.0007, 3 give +0.0013, 5 give +0.0014, 10 give +0.0011, 50 give +0.0020, all (about 238) +0.0022. All but the top 10 give +0.0006, and are negative on two folds. Confirmed, but only just: 10 give half on average, and less than half on folds 3, 4 and 5.
- The most deviating one on every fold is V57 at another hospital: about 65 training rows, 0.65 observed against 0.19 expected.
- Reason (added after the first run): one penalty cannot suit both. It is too strict for a few strong, rare combinations and right for the many weak ones.
  Test: make the penalty on the combinations weaker by multiplying their columns.
  Result: with all combinations, V57 at another hospital gets a probability of 0.30 (really 0.65). Multiplying the 5 strongest by 4 gives it 0.58 and raises their gain from 0.0014 to 0.0026 (positive on all folds), about 80% of what all chapter combinations give. Doing the same to all codes does not help (+0.0021 at 2, +0.0004 at 4), because it also frees the noise. Confirmed. The multipliers were compared on the validation folds, so this is evidence, not a result.
- Within patients sent to another hospital: ROC-AUC of `<30` 0.638 without combinations, 0.688 with codes, 0.729 with chapters. Chapters have more rows per weight there.
- Urgency: 0.4745, no clear difference from either compared model.

### Verified
Not needed

### Ideas this raises
- Choose a separate penalty for the combinations on inner splits, or an L1 penalty, which suits a few strong effects.
- Add only about five markers for steps of care.

## linear_regression__number_levels_plus_products_of_common_columns_plus_chapter_of_first_diagnosis_by_discharge_destination__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/linear_regression__number_levels_plus_products_of_common_columns_plus_chapter_of_first_diagnosis_by_discharge_destination__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5
**Compared with:** linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Diagnoses
**Researcher was in:** FOCUS
**Motivated by:** the direction must decide whether better diagnosis input helps every method. The best linear model was the hardest and most useful place to test it: its products leave out all categories under 1,000 rows, including V57.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same model without the combinations on every fold.
- Why we expect it: the products leave out most first diagnoses; chapters bring these patients in. The gain should be small (under 0.003).
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if combinations for patients with a common first diagnosis (1,000 rows or more) gain as much as those for patients with a rarer one.

### Setup
- Input features: exactly those of the compared model, plus the combinations of chapter and discharge code (50 training rows or more, the others sharing one column).
- Model: linear regression on three 0/1 targets. L2 penalty (300) on main columns and combinations, L1 on the products.
- Training choices: unchanged from the compared model. The combinations are treated as main columns.
- Rows used: all

### Model selection
- What was being chosen: the L1 penalty and the factors.
- Values tried: the same 14 values from 1,500 to 30.
- How the winner was picked: highest urgency score on 3 inner splits.
- Winner in each of the 5 folds: 100, 135, 135, 74, 182 (the compared model: 135 in all). Factors for `>30`: 1.49, 1.45, 1.53, 1.42, 1.49. For `<30`: 4.26, 4.16, 4.26, 3.96, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.492 | 0.489 | 0.473 | 0.476 | 0.480 |
| Urgency score, training | 0.517 | - | - | - | - | - |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.000 | +0.002 | -0.001 | -0.001 | -0.004 |
| ROC-AUC <30, validation | 0.681 | 0.689 | 0.691 | 0.665 | 0.674 | 0.683 |
| ROC-AUC <30, training | 0.722 | - | - | - | - | - |
| ROC-AUC <30 minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.001 | +0.000 | -0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.611 | 0.650 | - | 0.711 |
| >30 | 0.481 | 0.447 | 0.463 | - | 0.673 |
| <30 | 0.215 | 0.386 | 0.276 | 0.333 | 0.681 |

Macro-F1: 0.463. Accuracy: 0.529.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,144 | 12,062 | 7,149 |
| >30 | 10,357 | 14,312 | 7,320 |
| <30 | 2,890 | 3,395 | 3,960 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rises on 3 folds and falls on 2 (average +0.0002).
- **Reason: Confirmed.** What the combinations add comes from patients with a rarer first diagnosis.

### Explanation
- Reason: the combinations bring in patients whom the products leave out (53% have a first diagnosis under 1,000 rows).
  Test: combinations for one group of patients only, at the same penalty.
  Result: rarer first diagnosis +0.0009 (positive on all folds), common first diagnosis +0.0001. Confirmed. Shuffled destinations give -0.0008.
- Why is the total gain gone? At the same L1 penalty the combinations do gain 0.0013, on all folds (+0.0004 to +0.0019). The two models chose different L1 penalties on folds 1, 4 and 5, and the new ones ranked `<30` worse on validation: without combinations they give 0.6792, against 0.6804 at 135. The gain is as small as the noise of choosing one penalty.
- Where: patients sent to another hospital, 0.680 to 0.732 (up on all folds). Elsewhere the change is 0.005 or less, mostly down.
- Overfitting: training ROC-AUC of `<30` is 0.722.
- Urgency: 0.482 against 0.483, no clear difference (-0.0041 to +0.0023).

### Verified
Not needed

### Ideas this raises
- Fix the L1 penalty at 135 when comparing inputs, so that the choice of the penalty does not hide small effects.

## ridge_regression_then_kernel_ridge_regression_rbf_kernel_on_ridge_errors__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_kernel_ridge_regression_rbf_kernel_on_ridge_errors__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share.py
**Lectures:** 1, 2 (ridge), 5 (model selection), 6 (kernel ridge regression)
**Compared with:** ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share; ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share
**Direction:** Kernel methods
**Researcher was in:** FOCUS
**Motivated by:** `kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left`: the kernel alone ranks patients with 4 or more earlier inpatient visits far worse than ridge on the two folds with a narrow width. The main alternative, chosen cut-offs for the kernel, would only repeat what we know about cut-offs. This tests a weakness of the method itself.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the same kernel without the ridge step on every fold.
- Why we expect it: far from all training patients every RBF kernel value goes to 0, so the kernel alone predicts little more than the class average, whatever the patient's history says. If the kernel learns the errors of ridge instead, an unusual patient falls back to the ridge prediction.
- What result would prove it wrong: lower on every fold. The reason is wrong if the scores of the kernel alone do not spread less, relative to those of ridge, in the fifth of patients farthest from their nearest training patient than in the closest fifth. It is also wrong if the gain is not larger among patients with 4 or more earlier inpatient visits than among the others.

### Setup
- Input features: all 47 columns, prepared as in the compared kernel. Numbers are scaled, the rest is one-hot encoded, `?` is its own category, and categories under 50 training rows are merged. For the kernel, each column is multiplied by the square root of the size of its ridge weights.
- Model: ridge regression (penalty 100) on three 0/1 targets. An RBF kernel ridge regression then learns the errors ridge leaves on the training rows, and both predictions are added. The same ridge model also gives the column weights.
- Training choices: solver, grid, single inner split and final class choice as in the compared kernel. Only the target of the kernel changes.
- Rows used: all

### Model selection
- What was being chosen: width and penalty of the kernel.
- Values tried: widths 0.125, 0.5, 2 and penalties 1, 3, 10, 30, 100, extended when the winner was at an edge (width 0.03125 on folds 2 and 3, penalty 300 on fold 3).
- How the winner was picked: highest urgency score on one inner split.
- Winner in each of the 5 folds (width, penalty): (0.5, 30), (0.125, 30), (0.125, 100), (0.5, 10), (0.5, 10).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.480 | 0.487 | 0.485 | 0.471 | 0.479 | 0.477 |
| Urgency score, training | 0.531 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | -0.001 | -0.002 | +0.001 | -0.002 | +0.001 | -0.005 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.012 | +0.016 | +0.012 | +0.007 | +0.013 | +0.013 |
| ROC-AUC <30, validation | 0.683 | 0.692 | 0.691 | 0.665 | 0.681 | 0.687 |
| ROC-AUC <30, training | 0.753 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | -0.001 | -0.001 | -0.002 | +0.001 | +0.000 | -0.002 |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.008 | +0.008 | +0.007 | +0.005 | +0.011 | +0.010 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.710 | 0.559 | 0.626 | - | 0.712 |
| >30 | 0.473 | 0.414 | 0.442 | - | 0.673 |
| <30 | 0.198 | 0.477 | 0.280 | 0.372 | 0.683 |

Macro-F1: 0.449. Accuracy: 0.499.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,594 | 11,742 | 10,019 |
| >30 | 8,943 | 13,256 | 9,790 |
| <30 | 2,332 | 3,028 | 4,885 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is higher on 2 folds and lower on 3 (average -0.001).
- **Reason: Partly confirmed.** The kernel does fall back to the average for unusual patients; the larger gain for frequent patients fails on fold 1.

### Explanation
("Kernel alone" is `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share`; "products model" is `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`.)

- Reason, part 1: far from training patients the kernel alone falls back to the class average.
  Test: size of its `<30` scores around the class share, relative to ridge.
  Result: 1.08 in the closest fifth and 0.77 in the farthest, lower on every fold. It is lowest on the narrow-width folds 3 (0.59) and 4 (0.47). With the ridge step it stays at 1.05 in the farthest fifth. Confirmed.
- Reason, part 2: patients with 4 or more earlier inpatient visits gain most.
  Test: change in ROC-AUC of `<30` in this group against all others.
  Result: +0.0642 (-0.0028, +0.0013, +0.1659, +0.1297, +0.0271) against -0.0026. Larger on 4 folds; on fold 1 it is -0.0028 against -0.0015.
- The same test with only the ridge step changed (kernel alone trained with this model's width and penalty).
  Result: +0.0910 (+0.0346, +0.1265, +0.2453, +0.0216, +0.0271) against -0.0007, larger on all 5 folds. This confirms the mechanism. The exception on fold 1 appears only when the settings also differ.
- Why the overall ranking does not improve: the group is small and was already near the top.
  Test: average `<30` score of the group, and the change for everyone else.
  Result: the group is 3,275 of 91,589 visits. Even on the bad folds the kernel alone gives it an average score of 0.23 and 0.21, against 0.10 for the others. The mistakes were mostly inside the group, and a ranking of everybody hardly sees them. All other patients are ranked slightly worse on every fold (-0.0015 to -0.0034). Confirmed.
- The ridge step protects against a width that is too narrow.
  Test: same settings with and without it.
  Result: ROC-AUC of `<30` changes by +0.0055 and +0.0112 on the two folds with width 0.125, and by -0.0024, -0.0033 and -0.0021 on the three with width 0.5. Consistent, but with only five folds. Why it costs a little at width 0.5 was not tested.
- Urgency: -0.0015 against the kernel alone (folds disagree) and +0.0120 against ridge (all folds).
- Against the products model with the same class choice: urgency +0.0008 (folds disagree), ROC-AUC of `<30` +0.0028 (all folds, smallest +0.0007). Against its own chosen cut-offs, `common.compare` gives urgency -0.0033 (folds disagree).
- The average with the products model ranks every class better than the products model on all folds (NO +0.0031, `>30` +0.0032, `<30` +0.0040). Its urgency is 0.4817 against 0.4789, but lower by 0.0001 on fold 5.
- Overfitting depends on the settings: training urgency is 0.510 to 0.558.

### Verified
Not needed

### Ideas this raises
- One experiment that averages the kernel and the products model, with chosen cut-offs.
- Choose the width on several inner splits, or by ranking instead of urgency.

## logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, cut-offs), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Discharge destination and timing
**Researcher was in:** BROAD
**Motivated by:** `effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination` showed that slopes differ between destinations with other columns fixed. The script and its hypothesis were inherited from the stopped researcher, whose reason for choosing it over the alternatives was not recorded.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without corrections on every fold.
- Why we expect it: (1) what goes with an early return differs between destinations, and one weight per column cannot describe this. (2) The small destinations have too few rows for their own model, so they must borrow the common weights and only correct them.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if corrections for shuffled destinations give half of the gain or more, or if patients not sent home are not ranked better within their destination. Reason 2 is wrong if a separate model per destination ranks `<30` as well within the destinations other than home.

### Setup
- Input features: as in the compared logistic regression (8 numbers scaled, the rest one-hot, `?` its own category, categories under 50 training rows merged). One extra copy of every column is added per kind of destination, zero for all other patients. The six kinds are home; home with care; nursing facility; rehabilitation; other hospital; died, hospice, unknown or other.
- Model: one multinomial logistic regression. A weight is the common weight plus the correction of the destination.
- Training choices: L2 penalty. "Freedom" is the `C` of the corrections as a share of the `C` of the common weights; 0 means no corrections. Class factors as in the compared model.
- Rows used: all
- Before the real run, only the inner search was changed to start each `C` from the previous solution, to save time. It took 26 minutes.

### Model selection
- What was being chosen: `C`, the freedom and the two class factors.
- Values tried: `C` = 0.01, 0.03, 0.1; freedom = 0, 0.03, 0.1, 0.3, 1.
- How the winner was picked: highest urgency score on 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.03, 0.03, 0.03; freedom = 0.1, 0.3, 0.1, 0.3, 0.1. Factors for `>30`: 1.49, 1.46, 1.46, 1.53, 1.42. Factors for `<30`: 4.37, 4.16, 4.26, 4.37, 4.16. The freedom is never at the edge; `C` is at its lower edge on fold 2.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.488 | 0.482 | 0.472 | 0.474 | 0.476 |
| Urgency score, training | 0.502 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.005 | +0.004 | +0.005 | +0.001 | +0.006 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | -0.002 | -0.001 | +0.001 | -0.001 |
| ROC-AUC <30, validation | 0.683 | 0.693 | 0.691 | 0.669 | 0.678 | 0.686 |
| ROC-AUC <30, training | 0.710 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.006 | +0.005 | +0.008 | +0.005 | +0.009 |
| ROC-AUC <30 minus `linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.002 | +0.005 | +0.003 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.623 | 0.652 | - | 0.705 |
| >30 | 0.476 | 0.429 | 0.451 | - | 0.666 |
| <30 | 0.218 | 0.381 | 0.277 | 0.331 | 0.683 |

Macro-F1: 0.460. Accuracy: 0.528.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,732 | 11,728 | 6,895 |
| >30 | 11,143 | 13,725 | 7,121 |
| <30 | 2,965 | 3,374 | 3,906 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.005 to 0.009 (0.677 to 0.683).
- **Reason: Partly confirmed.** Effects do differ between destinations; that small destinations must borrow the common weights was rejected.

### Explanation
- Reason: one weight per column cannot describe all destinations.
  Test 1: give the corrections to shuffled destinations, at `C` = 0.03.
  Result: ROC-AUC of `<30` falls to 0.6755 (freedom 0.1) and 0.6723 (0.3). It is 0.6771 without corrections, and 0.6833 and 0.6835 with the true destinations. Confirmed: the gain does not come from having more weights.
  Test 2: ROC-AUC of `<30` within each destination, without and with corrections.
  Result: rehabilitation 0.573 to 0.642, other hospital 0.646 to 0.690, nursing facility 0.586 to 0.604, home with care 0.636 to 0.645, home 0.669 to 0.672. The mixed group (died, hospice, unknown or other) stays at 0.73. Confirmed.
- **Small destinations must borrow the common weights:** rejected. Separate models rank as well or better: rehabilitation 0.659 against 0.642, other hospital 0.701 against 0.690, nursing facility 0.603 against 0.604, home with care 0.643 against 0.645. The two smallest also keep improving with more freedom (rehabilitation 0.637, 0.653 and 0.665 at freedom 0.1, 0.3 and 1). The common weights, set mainly by patients sent home, mislead them more than having few rows harms them. Over all patients, one model with corrections (0.683) still beats separate models (0.682) on 4 of 5 folds, so sharing helps elsewhere.
- Whether or when? Both improve: `<30` against `>30` 0.621 to 0.626, and `>30` against NO 0.697 to 0.700.
- Overfitting: training ROC-AUC of `<30` is 0.710 against 0.683 in validation. Validation falls again at freedom 1 (0.6814).
- Who is found? With equally many alarms (19.6% of patients), recall of `<30` patients without an earlier inpatient visit rises from 0.143 to 0.185; for everybody it rises only from 0.387 to 0.396. Recall rises for other hospitals (0.66 to 0.77) and falls for the mixed group (0.38 to 0.30). Alarms move more than they multiply.
- Largest stable corrections for `<30` against `>30`: an empty payer field is negative for home (-0.14) and positive for a nursing facility (+0.16), on all 5 folds. The number of diagnoses (-0.10) and earlier emergency visits (-0.13) are negative after rehabilitation.
- Urgency: +0.004 over the plain model on all folds. Against the products of the destination in linear regression, no clear difference (-0.001). The accuracy gain over the plain model (0.0075) is below the lucky-winner margin (0.0133).

### Verified
Not needed

### Ideas this raises
- Correct only the administrative columns, to see whether the reversals are about records or illness.
- Let whether and when have their own corrections.

## logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_of_administrative_columns_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Discharge destination and timing
**Researcher was in:** FOCUS
**Motivated by:** in the model that corrects everything, the largest and most stable corrections belonged to payer, specialty and admission columns. Knowing what reverses matters more than tuning the freedom per destination, which could only help small groups.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without corrections on every fold, although only payer, medical specialty, admission type, admission source and the discharge code are corrected.
- Why we expect it: (1) what changes between destinations is mostly what the administration says, less what illness and history say. (2) These columns stand for the hospital through what it leaves empty, so markers of empty or unknown fields carry most of this.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if correcting only illness, treatment and history gains as much or more. Reason 2 is wrong if the markers of empty fields keep less than half of the administrative gain.

### Setup
- Input features: as in the compared model, but only 85 of 710 encoded columns (fold 1) get copies.
- Model: as in the compared model.
- Training choices: the same grids; only the set of corrected columns differs.
- Rows used: all

### Model selection
- What was being chosen: `C`, the freedom and the class factors.
- Values tried: `C` = 0.01, 0.03, 0.1; freedom = 0, 0.03, 0.1, 0.3, 1.
- How the winner was picked: highest urgency score on 3 inner splits.
- Winner in each of the 5 folds: `C` = 0.03, 0.01, 0.03, 0.03, 0.03; freedom = 1, 1, 1, 1, 0.3. Factors for `>30`: 1.49, 1.46, 1.49, 1.49, 1.49. Factors for `<30`: 4.37, 4.48, 4.48, 4.26, 4.26.
- The freedom is at the upper edge on 4 folds. It was kept so that only the corrected columns differ from the compared model. The two-question experiment below tried 3, and the experiment after it tried 10 and 30, which were worse.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.491 | 0.480 | 0.471 | 0.474 | 0.476 |
| Urgency score, training | 0.497 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.008 | +0.002 | +0.005 | +0.000 | +0.005 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.004 | -0.002 | -0.001 | -0.001 | -0.000 |
| ROC-AUC <30, validation | 0.682 | 0.695 | 0.689 | 0.667 | 0.678 | 0.683 |
| ROC-AUC <30, training | 0.705 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.008 | +0.003 | +0.006 | +0.005 | +0.006 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.002 | -0.002 | -0.002 | -0.000 | -0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.684 | 0.622 | 0.651 | - | 0.702 |
| >30 | 0.474 | 0.435 | 0.453 | - | 0.664 |
| <30 | 0.223 | 0.377 | 0.280 | 0.331 | 0.682 |

Macro-F1: 0.461. Accuracy: 0.529.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,689 | 12,076 | 6,590 |
| >30 | 11,200 | 13,906 | 6,883 |
| <30 | 2,987 | 3,396 | 3,862 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.003 to 0.008 (0.677 to 0.682).
- **Reason: Partly confirmed.** Administrative corrections are not clearly worth more than medical ones; empty fields keep just over half of the administrative gain.

### Explanation
- Reason: mostly the administrative columns change their meaning.
  Test: correct one set of columns at a time, at `C` = 0.03. Gain in ROC-AUC, average of 5 folds:

| Corrected columns | `<30`, freedom 0.1 | `<30`, freedom 0.3 | `<30` against `>30`, freedom 0.3 | `>30` against NO, freedom 0.3 |
|---|---|---|---|---|
| Administrative | +0.0037 | +0.0048 | +0.0052 | +0.0006 |
| Illness, treatment and history | +0.0038 | +0.0038 | +0.0019 | +0.0015 |
| Age, gender and race | +0.0008 | +0.0010 | -0.0006 | +0.0013 |
| Everything | +0.0063 | +0.0064 | +0.0043 | +0.0028 |
| Discharge code only | +0.0001 | +0.0003 | +0.0001 | +0.0001 |

  Result: a tie at freedom 0.1, and more for administrative columns only at 0.3. Not confirmed for `<30` as a whole.
- What the table adds: the two sets answer different questions. Administrative corrections help almost only with *when*; medical ones help with both. This was not predicted, so the next experiment tests it.
- Reason: empty or unknown fields carry most of it.
  Test: correct only the 10 markers of empty fields and the discharge code.
  Result: +0.0021 of +0.0037, and +0.0027 of +0.0048: 56% to 57%. It passes its test, but the named values alone keep more (+0.0028 and +0.0040). The two overlap, so empty fields are not the only carrier.
- Where does it help? ROC-AUC of `<30` within a destination, gain at freedom 0.3:

| Destination | Administrative | Illness, treatment and history | Payer alone | Number of diagnoses alone |
|---|---|---|---|---|
| Nursing facility | +0.017 | +0.006 | +0.012 | +0.006 |
| Rehabilitation | +0.034 | +0.050 | +0.003 | +0.023 |
| Other hospital | +0.035 | +0.031 | +0.011 | +0.008 |
| Home | +0.001 | +0.002 | +0.001 | +0.001 |

  Nursing facilities differ mainly in what the records say, rehabilitation more in what illness and history say.
- What the empty payer field means (training rows, average over folds): `<30` among returning patients is 0.263 with a recorded payer and 0.366 with an empty one after a nursing facility, 0.322 and 0.417 after another hospital, but 0.210 and 0.203 after home. So it is not a true reversal: the field matters after a transfer and not after home.
- Against correcting everything, no clear difference in `<30` ROC-AUC (-0.001, folds disagree) or urgency (+0.000).

### Verified
Not needed

### Ideas this raises
- Let whether and when choose different corrected columns.
- Find out whether the empty payer field describes the patient or the place.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Discharge destination and timing
**Researcher was in:** FOCUS
**Motivated by:** administrative corrections helped almost only with when, medical ones with both. This tests the central idea of the direction: two questions, each with its own inputs.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the single model that corrects everything with one freedom.
- Why we expect it: in when, the destination changes what administrative columns say; in whether, what illness, history and age say. A single model corrects everything for both and so fits noise.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if both questions choose the same corrected columns in most folds, or if exchanging the sets costs less than 0.001 ROC-AUC of `<30` on average.

### Setup
- Input features: as before. Each question gets copies for each kind of destination of no columns, the administrative ones, all others, or everything.
- Model: model 1 learns P(returns) on all rows. Model 2 learns P(within 30 days) on returning patients. Their products give the three probabilities, then class factors are chosen.
- Training choices: each question chooses by its own inner log loss, because trying all pairs with the urgency score was too slow. The compared two-question model without corrections chose by urgency, so against it two things differ. The check "no corrections" below was chosen in the same way as this model.
- Rows used: all; model 2 uses the returning patients.

### Model selection
- What was being chosen: for each question the corrected columns, their freedom and `C`; then two class factors.
- Values tried: freedom 0.1, 0.3, 1, 3; `C` = 0.03, 0.1 for whether and 0.01, 0.03 for when.
- How the winner was picked: lowest inner log loss of each question, 3 splits; factors by inner urgency.
- Winner in each of the 5 folds: whether: everything on all folds, with freedom 0.1, 0.1, 0.1, 0.1, 0.3 and `C` = 0.1, 0.1, 0.1, 0.1, 0.03. When: administrative with freedom 3 on folds 1, 3, 4 and 5, everything with freedom 0.3 on fold 2, always `C` = 0.03. Factors for `>30`: 1.49, 1.46, 1.46, 1.53, 1.46. Factors for `<30`: 4.37, 3.96, 4.06, 4.26, 4.37.
- Freedom 3 is the edge; the next experiment shows that 10 and 30 are worse.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.492 | 0.479 | 0.472 | 0.476 | 0.477 |
| Urgency score, training | 0.501 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.004 | -0.003 | -0.000 | +0.002 | +0.001 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.011 | -0.001 | +0.003 | +0.002 | +0.005 |
| ROC-AUC <30, validation | 0.685 | 0.698 | 0.690 | 0.671 | 0.681 | 0.687 |
| ROC-AUC <30, training | 0.710 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.005 | -0.001 | +0.002 | +0.003 | +0.001 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.010 | +0.004 | +0.009 | +0.007 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.626 | 0.655 | - | 0.705 |
| >30 | 0.475 | 0.442 | 0.457 | - | 0.666 |
| <30 | 0.225 | 0.368 | 0.279 | 0.326 | 0.685 |

Macro-F1: 0.464. Accuracy: 0.533.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,904 | 12,167 | 6,284 |
| >30 | 11,162 | 14,134 | 6,693 |
| <30 | 2,996 | 3,478 | 3,771 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rises on 4 folds (+0.002 on average) but falls by 0.001 on fold 2.
- **Reason: Partly confirmed.** The questions choose different columns and exchanging costs 0.002; that the single model fits more noise is not supported.

### Explanation
- Reason: the destination changes different columns in each question.
  Test 1: compare the chosen sets.
  Result: different on 4 of 5 folds. When chose administrative columns, but whether chose everything, not only the medical columns as expected. Passed, in a weaker form.
  Test 2: exchange the sets.
  Result: ROC-AUC of `<30` 0.6833 instead of 0.6854, 0.0021 lower. The cost is zero on fold 2, where both chose the same set, and on fold 5. Passed.
- ROC-AUC by corrected columns, average of 5 folds:

| Corrected | `<30` against `>30`, by when | NO against the rest, by whether |
|---|---|---|
| None | 0.6226 | 0.7007 |
| Administrative | 0.6280 | 0.7024 |
| All others | 0.6238 | 0.7044 |
| Everything | 0.6264 | 0.7050 |

- **The single model fits more noise:** not supported. Training ROC-AUC of `<30` is 0.710 for both models.
- Both questions matter: correcting only whether (everything) raises `<30` from 0.6777 to 0.6820, only when (administrative) to 0.6823, and both to 0.6852.
- Compared with the two-question model without corrections, ROC-AUC of `<30` rises on all folds (+0.008 on average). Urgency rises by 0.004 on average, but not on fold 2.
- Who is still missed? With equally many alarms, recall by group:

| `<30` patients | Per fold | No corrections | Single model | This model |
|---|---|---|---|---|
| Home, no earlier inpatient visit | 499 | 0.014 | 0.011 | 0.013 |
| Home, earlier inpatient visit | 509 | 0.464 | 0.482 | 0.482 |
| Elsewhere, no earlier inpatient visit | 528 | 0.251 | 0.328 | 0.320 |
| Elsewhere, earlier inpatient visit | 513 | 0.744 | 0.681 | 0.689 |

  Corrections find patients sent elsewhere at their first inpatient visit. They find nobody new among those sent home for the first time.
- Urgency against the single model: no clear difference (+0.001, folds disagree).

### Verified
Not needed

### Ideas this raises
- Describe the way of recording as a whole when predicting timing after a transfer.
- Look separately at patients sent home without an earlier inpatient visit.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (products, penalties), 3, 5, 7 (k-means, in a check)
**Compared with:** logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Discharge destination and timing
**Researcher was in:** FOCUS
**Motivated by:** `empty_payer_field_and_early_return__after_transfer_compared_with_home`: combinations of administrative columns ranked timing after a transfer better than single columns on every fold. This tests whether that survives next to all other columns.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than without the products.
- Why we expect it: after a transfer, an empty payer field shifts returns to within 30 days without changing how many return. It probably stands for a group of hospitals, and a combination of administrative columns comes closer to naming one. This should help only with when, and only after a transfer.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the same products for patients sent home gain half as much or more there, if the products help whether as much as when, or if more freedom for the single columns gives half of the gain or more.

### Setup
- Input features: as in the compared model. The when model also gets products of two values from different columns among payer, specialty, admission type, admission source and "weight not recorded". They are zero unless the patient went to a nursing facility, rehabilitation or another hospital. Pairs with at least 50 returning transferred training patients are kept: 145 to 147.
- Model: the whether model and the corrections are exactly those of the compared model.
- Training choices: products have their own freedom, like the corrections.
- Rows used: all; when uses the returning patients.

### Model selection
- What was being chosen: `C` of when, the freedom of the products and the class factors.
- Values tried: `C` = 0.01, 0.03; freedom = 0 (no products), 0.1, 0.3, 1, 3, 10.
- How the winner was picked: inner log loss of when, 3 splits; factors by inner urgency.
- Winner in each of the 5 folds: `C` = 0.03 on all; freedom = 3, 1, 3, 3, 1. Factors for `>30`: 1.49, 1.49, 1.46, 1.53, 1.46. Factors for `<30`: 4.37, 4.37, 3.96, 4.26, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.494 | 0.482 | 0.471 | 0.478 | 0.481 |
| Urgency score, training | 0.503 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.003 | -0.001 | +0.001 | +0.003 |
| ROC-AUC <30, validation | 0.686 | 0.699 | 0.691 | 0.672 | 0.682 | 0.687 |
| ROC-AUC <30, training | 0.713 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.001 | +0.001 | +0.001 | +0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.622 | 0.653 | - | 0.705 |
| >30 | 0.476 | 0.450 | 0.462 | - | 0.666 |
| <30 | 0.228 | 0.371 | 0.282 | 0.329 | 0.686 |

Macro-F1: 0.466. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,715 | 12,354 | 6,286 |
| >30 | 11,071 | 14,381 | 6,537 |
| <30 | 2,933 | 3,515 | 3,797 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, but only by 0.0005 to 0.0013.
- **Reason: Confirmed.** The products help with when, only after a transfer, and freedom does not replace them; that they name hospitals remains an interpretation.

### Explanation
- Size where it should act: ROC-AUC of `<30` against `>30` among returning transferred patients rises from 0.6363 to 0.6493, on every fold. Over all patients little is left, because only about 30% of `<30` patients were transferred to these places.
- Reason: it is special to transfers.
  Test: the same kind of products for patients sent home, freedom 0.3, 1 and 3.
  Result: their own ranking changes by +0.0008, -0.0011 and -0.0035, against +0.013 after a transfer. ROC-AUC of `<30` overall falls. Confirmed.
- Reason: it is about when, not whether.
  Test: put the same products into the whether question.
  Result: ROC-AUC for returning, transferred patients, rises by at most 0.0039 (0.6445 to 0.6484), less than a third of the gain in when. ROC-AUC of `<30` does not rise. Confirmed.
- Reason: it is the combination, not more freedom for single columns.
  Test: corrections with freedom 10 and 30, no products.
  Result: 0.6353 and 0.6314 for the transferred, below 0.6363. Confirmed. This also shows that the edge found before was no problem.
- Groups of similar records found by k-means without labels, instead of products: 0.6389 with 10 groups and 0.6406 with 30. They hold 20% to 33% of the gain.
- Within destinations, `<30` improves after a nursing facility (0.608 to 0.616) and another hospital (0.696 to 0.701), but falls after rehabilitation on 4 of 5 folds (0.638 to 0.632). One set of products is shared by all three places.
- With equally many alarms, recall rises from 0.464 to 0.491 for transferred patients without an earlier inpatient visit, on every fold. It does not change for the other groups.
- Urgency: no clear difference (+0.002, fold 3 is lower).
- What this does not show: the file names neither the hospital nor the year. A period when payers were not recorded would look the same. In both cases the gain may not carry over to other hospitals.

Against older models (`common.compare`):

| Compared with | ROC-AUC `<30` | Urgency | Recall `<30` |
|---|---|---|---|
| Plain logistic regression with chosen cut-offs | +0.0095, all folds | +0.0070, all folds | -0.0145, folds disagree |
| `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.0060, all folds | -0.0018, folds disagree | -0.0212, folds disagree |
| `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.0022, folds disagree | +0.0001, folds disagree | -0.0995, lower on all folds |

The kernel finds many more `<30` patients (1,280 that this model misses, against 261 the other way) at the cost of lower precision (0.026 lower than this model). The two make different trade-offs with nearly equal urgency.

### Verified
Not needed. If this model becomes a candidate for the final choice, the claim that the way of recording is real information deserves a verifier.

### Ideas this raises
- Add these products and corrections to the model with products of common columns, which is better on NO and `>30`.
- Leave rehabilitation out of the shared products.

## pca_then_ridge_regression__components_of_all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/pca_then_ridge_regression__components_of_all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (ridge), 3, 5, 8 (PCA, probabilistic PCA)
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Clustering and dimensionality reduction
**Researcher was in:** BROAD
**Motivated by:** the exploration: 50 components held 83% of the variance but 65% of the linear signal for `<30`. The script was written by the previous researcher; why it was preferred to alternatives is not recorded.

### Hypothesis
- What we expect: ROC-AUC of `<30` is lower than with all columns on every fold.
- Why we expect it: PCA keeps directions by variance and ignores the label. Rare categories have little variance, and rare discharge destinations (died, rehabilitation) matter for `<30`, so they should be what is lost.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if giving the discharge columns back to a model with 50 components does not recover at least half of its loss, or if another original column recovers more.

### Setup
- Input features: the preprocessing of the compared model (numbers standardised, the rest one-hot, categories under 50 rows merged, `?` as its own category), centred, then the leading principal components.
- Model: ridge regression on three 0/1 targets, on the components.
- Training choices: components come from the covariance matrix of the training rows only.
- Rows used: all
- Run twice, only to add a check to `explain`.

### Model selection
- What was being chosen: number of components, penalty, factors.
- Values tried: 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600 components (662 to 671 exist); penalties 1, 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000.
- How the winner was picked: best urgency score on 3 inner splits, each setting with its own best factors.
- Winner in each of the 5 folds: 600, 500, 500, 600, 500 components; penalty 300 in all. Factors for `>30` 1.49, 1.49, 1.49, 1.49, 1.53; for `<30` 3.96, 3.96, 4.06, 4.06, 4.26. The winners are close to using all components, so selection refuses to compress.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.473 | 0.480 | 0.476 | 0.468 | 0.470 | 0.471 |
| Urgency score, training | 0.486 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.000 | +0.000 | -0.001 | -0.000 | -0.000 |
| ROC-AUC <30, validation | 0.676 | 0.685 | 0.685 | 0.661 | 0.672 | 0.676 |
| ROC-AUC <30, training | 0.693 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.000 | -0.000 | -0.000 | +0.000 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.684 | 0.608 | 0.643 | - | 0.699 |
| >30 | 0.462 | 0.433 | 0.447 | - | 0.657 |
| <30 | 0.218 | 0.377 | 0.276 | 0.329 | 0.676 |

Macro-F1: 0.455. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,989 | 12,720 | 6,646 |
| >30 | 10,870 | 13,856 | 7,263 |
| <30 | 2,995 | 3,389 | 3,861 |

### Status
- **Prediction: Inconclusive.** Selection kept 500 to 600 components, so almost nothing was lost: ROC-AUC of `<30` differs by at most 0.001 and rises slightly on fold 4.
- **Reason: Confirmed.** Real compression does lose signal, and the discharge columns, above all died and rehabilitation, recover most of it.

### Explanation
- Reason: compression loses signal for `<30`.
  Test: ROC-AUC by number of components at penalty 300.
  Result: 0.638 with 10, 0.651 with 50 (83% of the variance), 0.663 with 100, 0.672 with 200, 0.676 with 500 and 0.676 with all. The average never falls as components are added. Confirmed; the experiment avoids the loss by choosing almost all components.
- Reason: what is lost is the discharge destination.
  Test: give one original column back to the model with 50 components.
  Result: the loss is 0.0256. Discharge disposition recovers 0.0206 (81%), the first diagnosis 0.0059, and all others less. It also recovers most for NO (0.0163) and `>30` (0.0097). Confirmed.
- Reason: rare destinations are lost because they are rare. (Check added after the first run.)
  Test: give back single discharge codes, and measure how much of their variance 50 components keep.
  Result: died (code 11, 1.6% of visits) keeps 9% of its variance and recovers 0.0097. Rehabilitation (code 22, 2.0%) keeps 13% and recovers 0.0079. The common codes 1, 3 and 6 keep 98 to 99% and recover at most 0.0003. Across all 0/1 columns, the median variance kept is 0.4% for values under 1% of rows, 5% for 1-5%, 96% for 5-20% and 99% above. Confirmed. Being rare is not enough to matter: code 2 (2.1% of visits) keeps 15% and recovers nothing.
- Reason: ignoring the label is the cause.
  Test: choose the same number of components by their link with the label.
  Result: 50 chosen this way give 0.667 for `<30` instead of 0.651; 10 give 0.646 instead of 0.638. Confirmed.
- **Compression removes noise and helps when patients are few:** rejected. With a tenth of the patients at penalty 300, 50 components give 0.639, 100 give 0.648 and all give 0.653. A ridge penalty already shrinks low-variance directions most, so cutting them off adds nothing.
- The data is not close to a small flat space: the held-out likelihood of probabilistic PCA still rises from 400 to 500 components (676.1 to 678.1), the largest number tested.

### Verified
Not needed

### Ideas this raises
- Use components to make products affordable, instead of replacing columns.
- Let columns that matter for readmission count more in the PCA.

## kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 5, 7 (k-means)
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Clustering and dimensionality reduction
**Researcher was in:** BROAD
**Motivated by:** the exploration showed that clusters alone rank worse than two chosen columns, but not whether they add anything to a model that has the columns. Written by the previous researcher; the choice over alternatives is not recorded.

### Hypothesis
- What we expect: ROC-AUC of NO is higher on every fold than without the clusters.
- Why we expect it: the additive model already allows any shape per column, so a cluster can only add combinations. Products showed that combinations help NO (+0.0085) through hundreds of small effects, and a cluster combines many columns at once. For `<30` nearly all of the gain of products came from the discharge destination, which clusters are hardly about, so `<30` should gain less than half of what products gave (0.006).
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if clusters handed to the wrong visits help as much, if `<30` gains 0.003 or more, or if `<30` does not gain more once clusters are formed inside each discharge destination.

### Setup
- Input features: the columns of `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, plus one 0/1 column per cluster.
- Model: k-means, then ridge regression on three 0/1 targets.
- Training choices: clusters use numbers with variance 1 (earlier visits as logarithms) and 0/1 columns as they are, because this scaling gave the most informative clusters in the exploration. 2 random starts, at most 60 steps.
- Rows used: all
- The run took 35 minutes, above the limit of 30, although settings had been removed.

### Model selection
- What was being chosen: number of clusters, penalty, factors.
- Values tried: 5, 20, 50, 100, 200, 500 clusters; penalties 100, 300, 1,000, 3,000. Before the first run I removed 10 and 1,000 clusters and penalty 30 to save time.
- How the winner was picked: best urgency score on 3 inner splits.
- Winner in each of the 5 folds: 5, 500, 20, 500, 20 clusters; penalty 300 in all. Factors for `>30` 1.49, 1.49, 1.49, 1.53, 1.57; for `<30` 4.37, 4.16, 4.06, 4.37, 4.26. Both edges win, because the inner scores are flat (0.4739 to 0.4746 on average). 1,000 clusters were checked in `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` and gain no more.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.477 | 0.486 | 0.482 | 0.469 | 0.471 | 0.476 |
| Urgency score, training | 0.495 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.000 | -0.000 | +0.001 | -0.000 | +0.001 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.006 | -0.007 | -0.005 | -0.006 | -0.005 | -0.008 |
| ROC-AUC NO, validation | 0.703 | 0.706 | 0.705 | 0.698 | 0.702 | 0.703 |
| ROC-AUC NO, training | 0.714 | - | - | - | - | - |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.001 | +0.000 | +0.000 | +0.000 |
| ROC-AUC NO minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.008 | -0.009 | -0.009 | -0.008 | -0.008 | -0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.609 | 0.647 | - | 0.703 |
| >30 | 0.474 | 0.440 | 0.456 | - | 0.664 |
| <30 | 0.213 | 0.380 | 0.273 | 0.328 | 0.675 |

Macro-F1: 0.458. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,080 | 12,192 | 7,083 |
| >30 | 10,643 | 14,070 | 7,276 |
| <30 | 2,926 | 3,430 | 3,889 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of NO is higher on 4 folds and lower on fold 1, on average by only 0.0003.
- **Reason: Partly confirmed.** Clusters carry a little real information, but far less than products; the gain for `<30` inside destinations is not stable.

### Explanation
"Gain" means ROC-AUC minus the additive model `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` refitted with main penalty 300, averaged over 5 folds.
- Reason: clusters are combinations of columns that help NO.
  Test: gain at fixed numbers of clusters, and with clusters handed to the wrong visits.
  Result: NO gains 0.0000 with 20 clusters, 0.0009 with 100 and 0.0012 with 500, the last two on all folds. Wrong visits give -0.0004. The information is real, but products gain 0.0087. Partly confirmed.
- Reason: `<30` gains little, because clusters are not about the destination.
  Test: gain of `<30`, then clusters formed inside each of 5 kinds of destination.
  Result: `<30` changes by -0.0005. Inside destinations it gains 0.0009 to 0.0012 on average with 10, 20 or 50 clusters, but is negative on one or two folds each time. Partly confirmed.
- **An unlucky start of k-means:** rejected. Another start gives +0.0002 for NO.
- **Overfitting:** not the main problem. Training urgency is 0.495 against 0.493 for `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
- Why products of the same information help and clusters do not is tested in `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: clusters give levels, not changed effects.

### Verified
Not needed

### Ideas this raises
- Give each cluster its own weights instead of its own level.

## pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (polynomial features, ridge), 3, 5, 8 (PCA)
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Clustering and dimensionality reduction
**Researcher was in:** FOCUS
**Motivated by:** compression loses signal for a linear model, but products of columns hold signal that is spread widely for NO and `>30`, and all products of 900 columns are too many. Components may be worth their loss if they are used only for products. This was more useful now than more ways of replacing the columns, because `pca_then_ridge_regression__components_of_all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` showed that a ridge penalty already does what compression could do there. Novel under our rules: it uses compression to reach combinations and not to replace columns, because of those two findings.

### Hypothesis
- What we expect: adding all products and squares of the leading components raises ROC-AUC of NO on every fold.
- Why we expect it: a few components mix all columns, so their products cover combinations of everything with few weights. For NO, products helped through hundreds of small effects, which such mixtures can describe. For `<30` the gain came from the discharge destination, and 50 components keep only about a tenth of the variance of died and rehabilitation, so `<30` should gain less than half of what chosen products of columns gave (0.006).
- What result would prove it wrong: equal or lower for NO on any fold. The reason is wrong if products of as many random directions help NO as much, if `<30` gains 0.003 or more, or if adding products of the discharge codes with the components does not raise `<30` by 0.002.

### Setup
- Input features: the columns of `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, plus all products and squares of the first d components. The PCA uses the columns scaled as in `kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, so earlier visits are logarithms and do not produce extreme squares.
- Model: PCA, products, then ridge regression on three 0/1 targets.
- Training choices: products have their own penalty. The main penalty is fixed at 300, which `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` chose in 3 folds and the ridge model with products of columns in 4. Products are not rescaled, so products of large components are penalised least.
- Rows used: all
- Run twice. The first run allowed at most 60 components, and 60 won in every fold, so the grid was widened to 100 and the matrix work moved to the graphics card. The hypothesis was not changed. All results here are from the second run, except one number marked as from the first.

### Model selection
- What was being chosen: number of components, product penalty, factors.
- Values tried: 5, 20, 40, 60, 100 components (100 gives 5,050 products); penalties 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000 and off.
- How the winner was picked: best urgency score on 3 inner splits.
- Winner in each of the 5 folds: 100 components in all; penalty 3,000, 30,000, 3,000, 3,000, 10,000. Factors for `>30` 1.42, 1.49, 1.46, 1.46, 1.49; for `<30` 3.76, 4.26, 3.96, 3.86, 4.06. A first run stopped at 60, which won everywhere, so 100 was added. 100 is again the edge; more was not tried because the number of products grows with the square. The inner urgency score levels off: 0.4779 with 20, 0.4785 with 40, 0.4791 with 60, 0.4798 with 100.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.483 | 0.494 | 0.487 | 0.476 | 0.477 | 0.482 |
| Urgency score, training | 0.518 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.009 | +0.005 | +0.008 | +0.005 | +0.007 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.001 | +0.000 | +0.001 | +0.000 | -0.002 |
| ROC-AUC NO, validation | 0.712 | 0.717 | 0.712 | 0.708 | 0.711 | 0.712 |
| ROC-AUC NO, training | 0.733 | - | - | - | - | - |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.009 | +0.010 | +0.008 | +0.010 | +0.009 | +0.010 |
| ROC-AUC NO minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | -0.002 | +0.002 | +0.002 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.693 | 0.620 | 0.654 | - | 0.712 |
| >30 | 0.481 | 0.450 | 0.465 | - | 0.674 |
| <30 | 0.221 | 0.377 | 0.278 | 0.330 | 0.679 |

Macro-F1: 0.466. Accuracy: 0.533.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,582 | 12,062 | 6,711 |
| >30 | 10,633 | 14,404 | 6,952 |
| <30 | 2,915 | 3,464 | 3,866 |

### Status
- **Prediction: Supported.** ROC-AUC of NO rises on all 5 folds, by 0.0080 to 0.0103, as much as with chosen products of columns.
- **Reason: Partly confirmed.** Leading directions matter and mixtures carry the gain for NO, but `<30` gained more than expected.

### Explanation
"Gain" means ROC-AUC minus the additive model `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` refitted with main penalty 300, averaged over 5 folds.
- Reason: products of components are real signal.
  Test: hand them to the wrong patients.
  Result: NO then changes by -0.0039 and `<30` by -0.0092, instead of +0.0097 and +0.0039. Confirmed.
- Reason: directions of large variance matter, not just any mixtures.
  Test: as many random directions with the same variances.
  Result: with 60 directions at penalty 10,000, NO gains 0.0040 against 0.0092, and `<30` 0.0011 against 0.0038. Random mixtures give less than half. With 100 directions, the number chosen, they give about half for NO (0.0048 against 0.0098) and 0.0016 against 0.0043 for `<30`. Confirmed that the leading directions are better, but any broad mixture of columns already carries a good part of the gain for NO.
- Reason: `<30` gains little because rare destinations are missing.
  Test: gain of `<30`, then add products of 7 discharge codes with the components.
  Result: `<30` gains 0.0039 at the chosen settings, above the limit of 0.003, and the discharge products raise it to 0.0058, by 0.0019, just under the required 0.002. Rejected as stated. The limit was set for about 50 components; with 100, the PCA already keeps 60% of the variance of died and 70% of rehabilitation (10% and 15% with 60). In the replaced first run, with 60, the discharge products raised the gain of `<30` to 0.0067, by about 0.003.
- Discharge products alone (7 codes with 100 components) give `<30` 0.0062 but NO only 0.0037. This fits the earlier finding that `<30` needs the destination, while NO needs many combinations.
- A strong penalty is needed: at penalty 1,000, 100 components lower `<30` by 0.0037. Training urgency is 0.518 against 0.483 on validation.
- Urgency: +0.007 over `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` on all folds; against `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` +0.000, no clear difference. The accuracy gain over `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` (0.533 against 0.521) is below the margin (0.0136), so by that guide its size may be partly luck.

### Verified
Not needed

### Ideas this raises
- Make columns that matter for readmission larger before the PCA.

## ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 5, 6 (the idea of weighted distances came from the kernels), 8
**Compared with:** pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (the same model without the new part); ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Clustering and dimensionality reduction
**Researcher was in:** FOCUS
**Motivated by:** `pca_then_ridge_regression__components_of_all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` showed that PCA drops died and rehabilitation because they are rare, and the kernel direction found that weighting columns by their ridge weights helps. This attacks the diagnosed weakness directly. Novel under our rules: the compression is told which columns matter, because of these two findings.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than with products of plain components.
- Why we expect it: PCA keeps what is common, not what matters. Died and rehabilitation are about 2% of visits each, and caused most of the loss for `<30` under compression. Multiplying each column by the square root of its ridge weight makes such columns large, so they enter the leading components and their products become available.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the chosen components do not keep at least half of the variance of both codes, if the same weights given to the wrong columns gain as much, or if adding products of the discharge codes with the components still raises `<30` by 0.002 or more.

### Setup
- Input features: as in `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, but before the PCA each column is multiplied by the square root of the size of its ridge weight (over the three classes, penalty 300). All columns together keep their total variance, so penalties stay comparable.
- Model: ridge regression for the weights, PCA, products, ridge regression.
- Training choices: everything else is identical to `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. The weights are learned on the training rows only, and learned anew in every inner split.
- Rows used: all

### Model selection
- What was being chosen, values tried, how the winner was picked: as in `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
- Winner in each of the 5 folds: 100 components in all; penalty 3,000, 10,000, 3,000, 3,000, 10,000. Factors for `>30` 1.42, 1.53, 1.53, 1.46, 1.53; for `<30` 3.76, 4.26, 3.96, 4.06, 4.26. 100 is the edge; the inner urgency score is 0.4811 with 40, 0.4813 with 60 and 0.4821 with 100.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.485 | 0.495 | 0.490 | 0.475 | 0.484 | 0.481 |
| Urgency score, training | 0.518 | - | - | - | - | - |
| Urgency score minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.002 | -0.001 | +0.007 | -0.001 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.010 | +0.007 | +0.007 | +0.012 | +0.006 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.003 | +0.000 | +0.007 | -0.003 |
| ROC-AUC <30, validation | 0.683 | 0.693 | 0.691 | 0.667 | 0.676 | 0.685 |
| ROC-AUC <30, training | 0.731 | - | - | - | - | - |
| ROC-AUC <30 minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.005 | +0.002 | +0.004 | +0.003 | +0.003 |
| ROC-AUC <30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.009 | +0.006 | +0.009 | +0.009 | +0.008 |
| ROC-AUC <30 minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.001 | +0.003 | +0.001 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.607 | 0.649 | - | 0.714 |
| >30 | 0.479 | 0.465 | 0.471 | - | 0.676 |
| <30 | 0.223 | 0.382 | 0.281 | 0.334 | 0.683 |

Macro-F1: 0.467. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,977 | 12,614 | 6,764 |
| >30 | 10,211 | 14,868 | 6,910 |
| <30 | 2,746 | 3,587 | 3,912 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher than with plain components on all 5 folds, by 0.0016 to 0.0053.
- **Reason: Confirmed.** The rare destinations enter the components, the weights must belong to the right columns, and separate discharge products add nothing more.

### Explanation
"Gain" means ROC-AUC minus the additive model `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` refitted with main penalty 300, averaged over 5 folds.
- Reason: rare destinations enter the leading components.
  Test: share of their variance kept.
  Result: with 40 components, 99.7% for died and 98.9% for rehabilitation, against 2.9% and 3.1% in plain PCA. With the chosen 100, over 99.9% against 60% and 70%. Confirmed. Plain PCA with 100 also passes the limit of one half, so the comparison at 40 shows more: at penalty 10,000 `<30` gains 0.0061 there, against 0.0030.
- Reason: the right columns must be enlarged.
  Test: the same weights given to the wrong columns.
  Result: `<30` gains 0.0035 with 100 components at penalty 10,000, against 0.0073 at the chosen settings; NO 0.0081 against 0.0118. Confirmed.
- Reason: the discharge destination was what was missing.
  Test: add products of the discharge codes with the components.
  Result: `<30` rises by only 0.0003 (0.0073 to 0.0076); with plain components it rose by 0.0019. Confirmed.
- The columns made largest are died (3.6 times), rehabilitation, both hospice codes, first diagnosis V58 and home care.
- The other classes gain too: against plain components, ROC-AUC rises by 0.0021 for NO and 0.0023 for `>30`, both on all folds.
- The full weight instead of its square root (60 components, penalty 10,000) moves the gain towards `<30` (0.0075 against 0.0065) and away from NO (0.0082 against 0.0097).
- Is it only about patients who died, who cannot return? Partly, see `models_with_products__how_much_of_their_gain_comes_from_patients_who_died`: without them the advantage over plain components for `<30` falls from 0.0034 to 0.0026.
- `<30` against `>30` improves only from 0.625 to 0.629, so timing stays the hard part.
- Urgency: 0.485. Against `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` +0.008, on all folds. Against plain components (+0.002) and `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` (+0.002) the folds disagree, so no clear difference. ROC-AUC of `<30` and NO is higher than `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` on all folds, by 0.002 and 0.003.

### Verified
Not needed by the rules so far. If this becomes a candidate for the final model, it needs a verifier.

### Ideas this raises
- Give these products to a logistic regression.
- Add an L1 penalty on products of weighted components.
- Average this model with the neural networks.

## kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 5, 7 (k-means), 8 (PCA)
**Compared with:** kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Clustering and dimensionality reduction
**Researcher was in:** FOCUS
**Motivated by:** clusters added 0.0003 for NO, while products of components from the very same scaled columns added about 0.009. This contrast lets us test why clusters fail, which was more useful than another clustering method.

### Hypothesis
- What we expect: ROC-AUC of NO is higher on every fold than when each cluster only gets its own level.
- Why we expect it: a level says that a kind of visit has a higher or lower risk, which the single columns already say. Products say that the effect of one column depends on others, which needs separate weights for each cluster.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if levels of clusters can reproduce half or more of what products of components change in the additive score, if separate weights do not reproduce more of it than levels do, or if clusters handed to the wrong visits gain as much.

### Setup
- Input features: the columns of `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, plus for every cluster its own level and its own weights of the first 60 plain components.
- Model: k-means (scaled as in `kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`) and PCA, then ridge regression.
- Training choices: 60 components, the largest number in the first run of `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Main penalty 300; the cluster columns have their own penalty.
- Rows used: all

### Model selection
- What was being chosen: number of clusters, penalty of the cluster columns, factors.
- Values tried: 2, 5, 10, 20, 50 clusters; penalties 100, 300, 1,000, 3,000, 10,000, 30,000.
- How the winner was picked: best urgency score on 3 inner splits.
- Winner in each of the 5 folds: 20, 20, 10, 5, 20 clusters; penalty 1,000, 3,000, 3,000, 3,000, 3,000. Factors for `>30` 1.46, 1.53, 1.46, 1.53, 1.53; for `<30` 4.06, 4.16, 3.96, 4.48, 4.37. No winner is at an edge.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.486 | 0.483 | 0.468 | 0.473 | 0.478 |
| Urgency score, training | 0.500 | - | - | - | - | - |
| Urgency score minus `kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | +0.001 | -0.000 | +0.002 | +0.001 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.001 | +0.000 | +0.001 | +0.003 |
| Urgency score minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.006 | -0.008 | -0.005 | -0.007 | -0.004 | -0.004 |
| ROC-AUC NO, validation | 0.705 | 0.709 | 0.707 | 0.700 | 0.703 | 0.705 |
| ROC-AUC NO, training | 0.718 | - | - | - | - | - |
| ROC-AUC NO minus `kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.002 | +0.002 | +0.002 | +0.003 |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.003 | +0.002 | +0.002 | +0.003 |
| ROC-AUC NO minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.007 | -0.008 | -0.005 | -0.008 | -0.007 | -0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.610 | 0.648 | - | 0.705 |
| >30 | 0.476 | 0.438 | 0.456 | - | 0.667 |
| <30 | 0.213 | 0.382 | 0.273 | 0.329 | 0.675 |

Macro-F1: 0.459. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,128 | 12,044 | 7,183 |
| >30 | 10,619 | 14,018 | 7,352 |
| <30 | 2,908 | 3,424 | 3,913 |

### Status
- **Prediction: Supported.** ROC-AUC of NO is higher than with levels only on all 5 folds, on average by 0.002.
- **Reason: Confirmed.** Levels cannot reproduce what products change, separate weights largely can, and clusters of the wrong visits only harm.

### Explanation
"Gain" means ROC-AUC minus the additive model `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` refitted with main penalty 300, averaged over 5 folds.
- Reason: levels cannot express what products say.
  Test: how much of the change that products of the same 60 components make to the additive score for NO can other columns reproduce on validation rows?
  Result: levels of 20 clusters 5%, of 200 clusters 19%, of 1,000 clusters 24%. Separate weights reproduce 19% with 2 clusters, 37% with 5, 61% with 20 and 68% with 50. The other classes are similar. Confirmed.
- Reason: the clusters matter.
  Test: clusters handed to the wrong visits, and equally many groups cut along the first component.
  Result: NO changes by -0.0013 and +0.0001, against +0.0025. Confirmed.
- **Too few clusters in `kmeans_then_ridge_regression__number_levels_plus_cluster_membership__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:** rejected. Levels of 1,000 clusters gain 0.0011 for NO.
- Why is the gain still only about a quarter of that of products (0.0025 against 0.0092 for NO)? From 20 to 50 clusters, separate weights reproduce more of the products (61% to 68%) but gain less (0.0034 to 0.0026 at penalty 1,000). They could express most of it, but do not learn it from the labels. A likely reason is that each cluster learns its weights from its own visits only, while products use all rows. This was not tested directly.
- `<30` does not gain (0.0001; folds disagree).
- Urgency: +0.001 over both cluster levels and `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; -0.006 against products of components on all folds.

### Verified
Not needed

### Ideas this raises
- Groups for separate weights should be chosen for what they change, such as the discharge destination, and not by similarity.

## multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3 (loss matrices and cut-offs), 5, 9 (neural networks)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Neural networks
**Researcher was in:** BROAD
**Motivated by:** The first network ranked every class better than a linear model, but was scored with the most probable class and chose the largest size tried. Until that was repaired, the family could not be compared with any other, so this came before new network designs.

### Hypothesis
- What we expect: the urgency score is higher than that of the logistic regression with chosen cut-offs on every fold.
- Why we expect it: (a) the hidden layer ranks every class better, and a sensible final class choice turns this into urgency. (b) The gain is smaller and less steady than the ranking suggests, because the level of the probabilities differs between random starts, so cut-offs chosen on some networks do not quite fit the next one.
- What result would prove it wrong: not higher on every fold. (a) is wrong if the same network without hidden layer has half or more of the gain. (b) is wrong if giving every start its own best cut-offs does not make urgency at least a third less spread between starts.

### Setup
- Input features: as in the first network. All 47 columns; the 8 numeric ones scaled to mean 0 and standard deviation 1, the others one-hot. `?` is its own category. Categories under 50 training rows are merged, and unseen ones join them.
- Model: multilayer perceptron with ReLU units and softmax output.
- Training choices: plain stochastic gradient descent, batches of 128, He initialisation, learning rate falling by a factor e every 10 epochs, L2 penalty on the weights. Many networks are trained side by side on the graphics card, which allows a wider search in less time.
- Final class: probability times one factor per class, as in the compared logistic regression. The factors maximise urgency on held-out inner predictions of 4 random starts together, so that they suit a typical start.
- Rows used: all
- The run took 42 minutes, above the limit of 30.

### Model selection
- What was being chosen: hidden layers, learning rate, penalty, epochs (up to 25), and the factors.
- Values tried: hidden 64; 256; 64 then 32; 256 then 64. Rates 0.05, 0.1, 0.2. Penalties 0.0001, 0.0003, 0.001, 0.003. Rate, penalty and width were extended while the winner was at an edge, with widths up to 2048.
- How the winner was picked: lowest cross-entropy, averaged over 3 inner splits and 2 random starts.
- Winner in each of the 5 folds (units, rate, penalty, epochs): (256, 0.2, 0.001, 22), (256, 0.4, 0.001, 22), (256, 0.2, 0.001, 21), (2048, 0.2, 0.003, 25), (256, 0.2, 0.001, 20). More width gives almost nothing: on fold 4, 2048 units have inner cross-entropy 0.86087 and 256 have 0.86119. This settles the open question about size.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.482 | 0.486 | 0.473 | 0.477 | 0.475 |
| Urgency score, training | 0.510 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | -0.001 | +0.008 | +0.006 | +0.003 | +0.005 |
| Urgency score minus `multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class` | +0.082 | +0.084 | +0.120 | +0.067 | +0.067 | +0.071 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.010 | -0.001 | -0.002 | -0.000 | -0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.709 | 0.584 | 0.640 | - | 0.715 |
| >30 | 0.475 | 0.474 | 0.470 | - | 0.677 |
| <30 | 0.212 | 0.384 | 0.269 | 0.326 | 0.684 |

Macro-F1: 0.460. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 28,820 | 13,142 | 7,393 |
| >30 | 9,283 | 15,151 | 7,555 |
| <30 | 2,562 | 3,745 | 3,938 |

### Status
- **Prediction: Inconclusive.** Higher on 4 folds and 0.0006 lower on fold 1 (average +0.0042).
- **Reason: Confirmed.** The hidden layer gives the gain, and shifting probability levels between random starts make it unsteady; the second part holds on average.

### Explanation
- Reason (a): the hidden layer ranks better.
  Test: the same network without hidden layer, tuned and given cut-offs in the same way; averages of 8 random starts.
  Result: urgency 0.4797 with and 0.4694 without, higher on all folds (+0.0064 to +0.0138). The network without hidden layer has none of the gain: it is even below the logistic regression (0.4743). ROC-AUC rises by 0.015 (NO), 0.015 (`>30`) and 0.0075 (`<30`). Confirmed.
- Reason (b): the level shifts between starts.
  Test: spread between 8 starts with fixed cut-offs, and with each start's own best cut-offs (possible only after seeing the answers).
  Result: the spread of urgency falls from 0.0031 to 0.0015, half on average. By fold the fall is 0.49, 0.51, 0.46, 0.71 and 0.31, so fold 5 is just below the required third. ROC-AUC of `<30` differs by only 0.0009 between starts, but recall of `<30` by 0.044. The average probability given to NO differs by 0.023. Confirmed on average.
- The shift is as large **without** a hidden layer (0.021), where the loss has only one optimum. So different local optima (L9 p55) cannot be its main cause. This led to the next experiment.
- Against the best products model the network ranks all classes better on all folds (ROC-AUC +0.0044 NO, +0.0039 `>30`, +0.0037 `<30`), yet its urgency is 0.0045 lower on all folds. It loses in the final step, not in what it learned.
- **Overfitting:** moderate. ROC-AUC of `<30` is 0.715 in training and 0.684 in validation.

### Verified
Not needed

### Ideas this raises
- Average several random starts to remove the shift.
- Let the learning rate fall further.

## multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 9 (random restarts, learning-rate decay)
**Compared with:** multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Neural networks
**Researcher was in:** FOCUS
**Motivated by:** One network ranked better than the best model but lost urgency because its probability level is random. Repairing a diagnosed weakness was more useful than trying another design that would have the same weakness.

### Hypothesis
- What we expect: urgency is higher than that of the logistic regression with chosen cut-offs on every fold, and on average higher than that of one network.
- Why we expect it: (a) averaging removes the shared shift in level, which gives most of the gain; the ranking improves only a little. (b) The shift comes from the last noisy steps of stochastic gradient descent, not from different local optima.
- What result would prove it wrong: not higher than the logistic regression on every fold. (a) is wrong if single networks whose level is corrected with the training rows gain less than half of what averaging gains. (b) is wrong if a few more epochs with a rate falling to almost zero remove less than half of the difference in level.

### Setup
- Input features, training and model selection: the same code as for one network.
- Model: 16 networks that differ only in first weights and order of the rows; their probabilities are averaged. Averaging is not a named lecture method (the lecture keeps the best start, L9 p56). It is used here as a combination of a taught method with itself, and `multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end` reaches the same score with one network and taught learning-rate decay.
- The run took 38 minutes, above the limit of 30.
- Final class: factors chosen on the averaged held-out probabilities.
- Rows used: all

### Model selection
- What was being chosen, values tried, and how: as for one network.
- Winner in each of the 5 folds (units, rate, penalty, epochs): (256, 0.2, 0.001, 22), (256, 0.4, 0.001, 18), (256, 0.2, 0.001, 21), (512, 0.2, 0.001, 20), (1024 then 256, 0.2, 0.003, 23). Folds 4 and 5 differ from the run with one network although the code is the same. The checks below therefore compare networks within this run.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.483 | 0.491 | 0.493 | 0.475 | 0.476 | 0.480 |
| Urgency score, training | 0.519 | - | - | - | - | - |
| Urgency score minus `multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.009 | +0.007 | +0.002 | -0.001 | +0.005 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.009 | +0.008 | +0.015 | +0.008 | +0.003 | +0.010 |
| Urgency score minus `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.006 | +0.000 | -0.001 | -0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.697 | 0.626 | 0.659 | - | 0.718 |
| >30 | 0.485 | 0.441 | 0.461 | - | 0.679 |
| <30 | 0.215 | 0.380 | 0.275 | 0.329 | 0.685 |

Macro-F1: 0.465. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,894 | 11,588 | 6,873 |
| >30 | 10,564 | 14,098 | 7,327 |
| <30 | 2,899 | 3,454 | 3,892 |

### Status
- **Prediction: Supported.** Higher than the logistic regression on all 5 folds (average +0.0088), and 0.0046 above one network on average.
- **Reason: Confirmed.** Correcting the level gives 61% of the gain, and a falling learning rate removes 94% of the shift.

### Explanation
- Reason (a): averaging fixes the level.
  Test: correct each network so that its average probabilities on its own training rows equal the class shares, without averaging anything.
  Result: 16 single networks average 0.4785 and their average model 0.4831. The corrected single networks reach 0.4813, which is 61% of the gain (by fold 0.46, 0.55, 0.81, 0.59, 0.69). The rest comes from a slightly better ranking: ROC-AUC +0.0021 NO, +0.0023 `>30`, +0.0014 `<30`. Confirmed on average; fold 1 is just below half.
- Reason (b): the shift is noise of the last steps.
  Test: 4 more epochs in which the rate falls to 1%.
  Result: the difference in the average probability of NO between starts falls from 0.0238 to 0.0015. Single networks then reach 0.4829, almost the 0.4831 of the 16. Confirmed.
- Few networks suffice: averages of 2, 4, 8 and 16 give 0.4807, 0.4818, 0.4824 and 0.4831.
- Compared with the lecture's remedy (keep the best start on held-out rows; all trained on 80% of the training rows): an average start gives 0.4762, the best by held-out cross-entropy 0.4773, the best by held-out urgency 0.4789, and averaging 0.4814. Choosing one start does not remove its noise.
- Against the best products model: urgency +0.0001 (folds -0.0008, +0.0060, +0.0003, -0.0009, -0.0042), no clear difference. ROC-AUC is higher on all folds: +0.0064 NO, +0.0062 `>30`, +0.0041 `<30`.
- Accuracy is 0.0132 higher than that of the logistic regression, just below the margin (0.0137), so by that guide the size may be partly luck.

### Verified
Not needed

### Ideas this raises
- Train one network with a falling learning rate as a model of its own.
- Test whether separate networks for returning and for timing help.

## multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/multilayer_perceptrons_for_returning_then_multilayer_perceptrons_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 9
**Compared with:** multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Neural networks
**Researcher was in:** BROAD
**Motivated by:** The direction asks above all about `<30` against `>30`. The exploration early_against_late_return__by_every_kind_of_model_inside_groups_of_history_and_destination showed the first network behind products, naive Bayes with pairs and the kernel at exactly this for patients not sent home. The main alternative, more tuning of the shared network, could not show whether the shared layer is the cause.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the 16 averaged three-class networks on every fold.
- Why we expect it: the three-class loss is exactly the loss of "returns or not" plus, for returning patients, the loss of "within 30 days or not". The first question has more rows and a stronger signal, so it (a) shapes the shared hidden layer and (b) decides the shared penalty and epochs. A separate network can learn what matters for timing.
- What result would prove it wrong: not higher on every fold. The reason is wrong if the separate network does not rank `<30` against `>30` better on every fold. (a) is wrong if giving the timing loss 3 or 10 times the weight in the shared network does not improve that pair. (b) is wrong if the timing network does as well with the settings of the other one.

### Setup
- Input features: as in the compared networks.
- Model: 16 averaged networks for returning (all rows) and 16 for early return (only returning patients in training). P(`<30`) = P(returning) x P(early if returning); the other two classes follow in the same way.
- Training choices: as in the compared networks. To save time fewer settings were searched, so the comparison changes the search a little as well as the split into two questions.
- Final class: factors chosen on held-out inner probabilities.
- Rows used: all
- Correction: the first run failed in `explain`, because networks with 10 times the timing weight diverged. Their learning rate was lowered (divided by 2 for weight 3 and by 5 for weight 10), and the inner splits are now trained side by side, which is only faster. The rerun's urgency differs by 0.0005 from the first run (0.4822 against 0.4827).

### Model selection
- What was being chosen: layers, rate, penalty and epochs for each question, and the factors.
- Values tried: hidden 64; 256; 256 then 64. Rates 0.1, 0.2. Penalties 0.001, 0.003. All extended at the edges.
- How the winner was picked: lowest cross-entropy of each question over 3 inner splits and 2 starts.
- Winner in each fold, returning: (256, 0.2, 0.001, 22), (1024, 0.2, 0.003, 25), (256 then 64, 0.2, 0.003, 24), (1024 then 256, 0.2, 0.003, 23), (1024 then 256, 0.2, 0.003, 21).
- Winner in each fold, early return: 256 units and penalty 0.003 in all five; rate and epochs (0.8, 24), (0.4, 23), (0.8, 22), (0.4, 22), (0.4, 25).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.494 | 0.487 | 0.475 | 0.475 | 0.480 |
| Urgency score, training | 0.512 | - | - | - | - | - |
| Urgency score minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.002 | -0.006 | +0.000 | -0.001 | +0.000 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.013 | +0.007 | +0.006 | +0.001 | +0.008 |
| ROC-AUC <30, validation | 0.685 | 0.693 | 0.693 | 0.671 | 0.683 | 0.687 |
| ROC-AUC <30, training | 0.717 | - | - | - | - | - |
| ROC-AUC <30 minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | -0.002 | +0.000 | +0.001 | +0.005 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.006 | +0.007 | +0.008 | +0.008 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.693 | 0.635 | 0.662 | - | 0.717 |
| >30 | 0.484 | 0.444 | 0.463 | - | 0.679 |
| <30 | 0.221 | 0.364 | 0.274 | 0.321 | 0.685 |

Macro-F1: 0.466. Accuracy: 0.538.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 31,357 | 11,689 | 6,309 |
| >30 | 10,865 | 14,217 | 6,907 |
| <30 | 3,039 | 3,479 | 3,727 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is higher on 4 folds and lower on fold 2 (average +0.0009, about the variation between random starts).
- **Reason: Rejected.** Separate networks do not rank `<30` against `>30` better on every fold; the results fit a shortage of information about timing instead.

### Explanation
- Reason: the shared network neglects timing.
  Test: ROC-AUC of `<30` against `>30`, separate against shared.
  Result: 0.6284 against 0.6273; by fold +0.0008, -0.0014, -0.0025, +0.0008, +0.0079. Among patients not sent home, where the weakness was seen: 0.6286 against 0.6259, again not on every fold. Rejected.
- Part (a), the shared layer serves the stronger question.
  Test: three-class networks in which the timing loss counts 1, 3 or 10 times.
  Result: 0.6253, 0.6283 and 0.6213. Weight 3 helps on average but is lower on folds 1 and 4; weight 10 is worse than weight 1 on 4 folds, and also harms returning against NO (0.7163 to 0.7098). Rejected.
- Part (b), timing needs other settings.
  Test: the timing network with the settings of the network for returning.
  Result: 0.6273 against 0.6284, lower on 4 folds by 0.0004 to 0.0024 and higher on fold 3. Timing does choose a larger rate, but this is worth only about 0.001. Rejected as an explanation of any size.
- What fits instead: little information about timing.
  Evidence: shared (0.6273), timing weighted 3 times (0.6283), separate (0.6284) and products of columns (0.6279) all end within about 0.001. A penalty 10 times weaker (0.6234) or 3 times stronger (0.6194) is worse. Training reaches 0.671 against 0.628 in validation, so the networks can fit more, but it does not carry over to new patients. This agrees with pairs_of_classes__by_variance_explained_with_unlimited_rows. It supports the reason but does not prove it.
- Swapping the parts: with the returning part of the shared networks, the separate timing part changes ROC-AUC of `<30` from 0.6845 to 0.6854. The other swap gives 0.6843.
- Against the two-stage logistic regression, the hidden layers gain on all folds: urgency +0.0069, ROC-AUC +0.0157 NO, +0.0153 `>30`, +0.0077 `<30`.

### Verified
Not needed

### Ideas this raises
- Look for new information about timing in the columns, not for another way to train on the same ones.

## multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end

**Script:** experiments/multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs__other_learning_rate_falls_to_almost_zero_at_the_end.py
**Lectures:** 2, 3, 5, 9 (learning-rate decay)
**Compared with:** multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Neural networks
**Researcher was in:** FOCUS
**Motivated by:** The check inside multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs suggested that a few last epochs with a falling learning rate give one network nearly all that averaging 16 networks gives. A model trained in a check is only evidence, so this tests it as a model of its own. It was preferred to combining the network with other kinds of models, which other directions already study, because it asks what is wrong with the network itself.

### Hypothesis
- What we expect: urgency is higher than that of the same network without these last epochs on every fold.
- Why we expect it: with small batches, stochastic gradient descent keeps jumping around the optimum by an amount that grows with the learning rate, which was still about a tenth of its start when training stopped. (a) A falling rate lets the network settle, so the level agrees between starts. (b) The falling rate helps, not the longer training. (c) This is a property of the training, so a network without hidden layer gains as well.
- What result would prove it wrong: not higher on every fold. (a) is wrong if the spread of the average probabilities does not at least halve. (b) is wrong if 4 more epochs at an unchanged rate gain half as much or more, averaged over starts. (c) is wrong if a network without hidden layer gains less than half as much.

### Setup
- Input features, model, training and model selection: as in the compared single network.
- The one change: after the chosen number of epochs, 4 more in which the learning rate falls evenly on a logarithmic scale to 1% of its value. The cut-offs are chosen on networks trained in the same way.
- `other` was needed because the learning-rate schedule fits none of the six parts, and without it this experiment would have the same name as the compared one.
- Rows used: all

### Model selection
- As in the compared network, with the same winners in all 5 folds: (256, 0.2, 0.001, 22), (256, 0.4, 0.001, 22), (256, 0.2, 0.001, 21), (2048, 0.2, 0.003, 25), (256, 0.2, 0.001, 20). The number 4 and the 1% were fixed beforehand.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.492 | 0.492 | 0.476 | 0.475 | 0.483 |
| Urgency score, training | 0.518 | - | - | - | - | - |
| Urgency score minus `multilayer_perceptron__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.010 | +0.006 | +0.004 | -0.002 | +0.008 |
| Urgency score minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | -0.001 | +0.002 | -0.001 | +0.003 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.009 | +0.009 | +0.014 | +0.010 | +0.002 | +0.013 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.700 | 0.616 | 0.655 | - | 0.716 |
| >30 | 0.484 | 0.455 | 0.469 | - | 0.678 |
| <30 | 0.214 | 0.376 | 0.273 | 0.327 | 0.684 |

Macro-F1: 0.466. Accuracy: 0.533.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,420 | 11,984 | 6,951 |
| >30 | 10,234 | 14,564 | 7,191 |
| <30 | 2,831 | 3,558 | 3,856 |

### Status
- **Prediction: Inconclusive.** Higher on 4 folds and 0.0017 lower on fold 4 (average +0.0052).
- **Reason: Confirmed.** The falling rate settles the probability level, longer training alone does not, and a network without hidden layer gains as well.

### Explanation
- Reason (a): the network settles.
  Test: spread between 8 random starts.
  Result: the spread of the average probability of NO falls from 0.0232 to 0.0016, and that of urgency from 0.0031 to 0.0011. Confirmed.
- Reason (b): the falling rate, not longer training.
  Test: 4 more epochs at an unchanged rate.
  Result: +0.0003 urgency, against +0.0035 with the falling rate (averages of 8 starts). Confirmed on average. On fold 4 the two gain the same (0.0020 and 0.0019).
- Reason (c): not a property of the hidden layer.
  Test: the same on a network without hidden layer.
  Result: +0.0044 (all folds, 0.0023 to 0.0069), as much as with a hidden layer. Confirmed.
- Why fold 4 disagrees: each fold compares one start with one start. The old network of fold 4 scored 0.4765, while 8 starts of it average 0.4719. Averaged over 8 starts, the gain is positive on all five folds (+0.0019 to +0.0052). So the inconclusive prediction mostly shows the noise that this change removes.
- The gain is in the level, not in what was learned: ROC-AUC of `<30` rises by 0.0004 and `<30` against `>30` by 0.0007 (8 starts).
- Averaging then adds little: 8 settled networks averaged give 0.4841, against 0.4833 for one.
- With both networks settled, the hidden layer is worth +0.0095 urgency (0.4833 against 0.4738). Without it the network matches the logistic regression (0.4743), as theory says it should.
- Against the logistic regression with chosen cut-offs: +0.0094 on all 5 folds (0.0015 to 0.0140). Against the best products model: +0.0007 (folds +0.0001, +0.0051, +0.0019, -0.0021, -0.0015), no clear difference.
- **Overfitting:** moderate. ROC-AUC of `<30` is 0.717 in training and 0.684 in validation.

### Verified
Not needed

### Ideas this raises
- Use this schedule whenever a network is part of a combination; one network is then enough.

## naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py

**Lectures:** 2 (bias and variance, penalties), 3, 4, 5, 9. Averaging different models is not a named method in NOTES.md; `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` is the taught version.

**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Combining models that find different things

**Researcher was in:** BROAD

**Motivated by:** `averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge`. With equal numbers of patients, the kernel with the products was worse than two kernels, so that gain was less noise. Only averages with naive Bayes beat averages of the same kind: with the networks for NO and `>30`, with the two questions model for `<30`. These three are therefore joined, and not the kernel and the products.

### Hypothesis
- What we expect: the urgency score is higher than that of each of the three parts alone on every fold.
- Why we expect it: (a) the parts hold lasting differences: naive Bayes counts, the networks learn their own combinations, and the two questions model treats timing separately. (b) Still, more than half of the gain over one model is only less noise.
- What result would prove it wrong: not higher than one part on any fold. (a) is wrong if, with equal numbers of models and patients, three different kinds do not rank `<30` better than three models of the best single kind on every fold. (b) is wrong if averaging three models of the best kind gives less than half of the gain in ROC-AUC of `<30` that averaging three different kinds gives over one model of the best kind.

### Setup
- Short names in this entry: "naive Bayes with pairs" is `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "the 16 networks" is `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "the two questions model" is `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
- Input features: all 47 columns, as each part uses them. For naive Bayes: categories, numbers in ranges, 300 pairs. For the networks: one-hot and scaled. For the two questions model: one-hot and scaled, with corrections by destination and products of administrative columns after transfer. `?` is its own category; categories under 50 rows are merged.
- Model: the three probabilities per class are averaged with equal weights.
- Training choices: fixed settings, so that the parts can be refitted on inner splits: caution 10, 300 pairs, pair penalty 0.001; one hidden layer of 256, learning rate 0.2, penalty 0.001, 21 epochs, 8 starts; `C` 0.1 (whether) and 0.03 (when), freedom 0.1, 3 and 3. All are values chosen most often, or typical of those chosen, by inner splits in the parts' own experiments.
- Rows used: all
- Whole approaches are compared (BROAD). The comparison with exactly the same parts is in the Explanation.
- Warning: the three kinds were picked after seeing validation scores of these folds. `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` removes this doubt.

### Model selection
- What was being chosen: factors of `>30` and `<30`.
- Values tried: 21 x 21 logarithmic grid, then a finer 13 x 13 grid.
- How the winner was picked: urgency of the averaged held-out predictions of 3 inner splits.
- Winner in each of the 5 folds: `>30` 1.49, 1.45, 1.53, 1.49, 1.49; `<30` 4.48, 4.26, 4.37, 4.16, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.488 | 0.499 | 0.492 | 0.481 | 0.483 | 0.487 |
| Urgency score, training | 0.537 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.005 | +0.001 | +0.003 | +0.003 | +0.009 |
| Urgency score minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.008 | -0.001 | +0.006 | +0.007 | +0.007 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.005 | +0.009 | +0.009 | +0.005 | +0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.703 | 0.612 | 0.654 | - | 0.718 |
| >30 | 0.483 | 0.460 | 0.471 | - | 0.680 |
| <30 | 0.222 | 0.393 | 0.283 | 0.340 | 0.692 |

Macro-F1: 0.469. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,200 | 12,249 | 6,906 |
| >30 | 10,100 | 14,714 | 7,175 |
| <30 | 2,689 | 3,530 | 4,026 |

### Status
- **Prediction: Inconclusive.** Urgency beats naive Bayes and the two questions model on all folds, but the 16 networks on only 4.
- **Reason: Confirmed.** Different kinds rank `<30` better than equal numbers of one kind, and just over half of the gain is less noise.

### Explanation
Urgency 0.4883. Minus naive Bayes with pairs: +0.0041 (all folds). Minus the two questions model: +0.0071 (all folds). Minus the 16 networks: +0.0053 (+0.0079, -0.0014, +0.0059, +0.0070, +0.0069). ROC-AUC of `<30` is higher than all three on every fold (+0.0044, +0.0055, +0.0073).

- Reason (a), lasting differences.
  Test: every model trained on two thirds of the training patients. An average of one model of each kind against three models of the same kind; both see all three thirds.
  Result: ROC-AUC of `<30` 0.6904 against 0.6878 for the best kind, higher on every fold (+0.0014 to +0.0041). For NO and `>30`, the mix only equals three networks (-0.0002 and +0.0001, folds disagree). Confirmed for `<30`.
- Reason (b), most is less noise.
  Test: the same models. One naive Bayes 0.6844, three naive Bayes 0.6878, one of each kind 0.6904.
  Result: 0.0034 of 0.0061, so 56% of the gain. Confirmed, but only just. Both averages also see more patients than one model, so this 56% includes the benefit of more patients.
- Noise is then nearly used up: nine models (three of each kind) add only 0.0006 to ROC-AUC of `<30`.
- The gain lies where the parts disagree. In the third of patients with most disagreement about `<30`, the average beats naive Bayes by 0.008 to 0.012 ROC-AUC on every fold. In the third with least, folds disagree.
- **Only recognising patients who died:** rejected. Without them, ROC-AUC of `<30` is still higher than that of each part on every fold.
- **Badly chosen cut-offs:** rejected. Factors that are best on the validation fold itself give 0.4904 against 0.4883.
- Does it reach the decision? With 20% flagged it finds 41.3% of `<30`, against 40.6% (naive Bayes), 40.2% (networks) and 40.9% (two questions). Against naive Bayes fold 3 is lower, against the two questions model fold 4. The gain is real in the ranking and thin at the cut-off.
- By group, compared with naive Bayes, it finds 84 more `<30` patients after a nursing facility or rehabilitation and 53 fewer sent home. Patients sent home without an earlier visit stay out of reach (ROC-AUC of `<30` against `>30` 0.566).
- The parts pull in different directions: leaving out the two questions model raises ROC-AUC of NO on every fold (+0.0019) and lowers `<30` on every fold (-0.0010).
- Overfitting: training urgency 0.537.
- The margin is 0.0138. The error rate is only 0.0022 lower than that of naive Bayes with pairs, so by this guide the winner may be luck.

### Verified
Not needed now. If this model or `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` becomes the final choice, it needs a verifier.

### Ideas this raises
- Weights for each question (tested next).

## naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py

**Lectures:** 2, 3 (logistic regression on the models' outputs), 4, 5, 9

**Compared with:** naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Combining models that find different things

**Researcher was in:** FOCUS

**Motivated by:** In the plain average of the same three models, leaving out the two questions model ranked NO and `>30` better but `<30` worse. So a part can help one question and harm the other, and equal weights must compromise. Learning weights per question tests this directly. Adding more kinds to the plain average is less useful now, because the averages of saved models hardly gained beyond three kinds.

### Hypothesis
- What we expect: ROC-AUC of NO is higher than that of the plain average of the same three models on every fold.
- Why we expect it: the parts are not equally good at both questions. The two questions model hardly uses combinations of columns to tell who returns, so it deserves little weight there, but it knows most about timing after transfers, so it deserves weight in telling early from late returns.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the two questions model does not get a smaller share of the weight for returning than for early return on every fold, or if exchanging the weights of the two questions does not lower ROC-AUC of both NO and `<30`.

### Setup
- Short names in this entry: "the plain average" is `naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "naive Bayes with pairs" is `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "the 16 networks" is `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "the two questions model" is `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
- The run took 42 minutes, above the limit of 30.
- Input features: the log odds of returning, and of an early return given a return, from each of the three models. The parts are exactly those of the plain average.
- Model: two logistic regressions, one per question; the second uses returning patients only. Their answers are multiplied into three class probabilities.
- Training choices: the weights are learned only from predictions for training patients that the parts did not see (3 inner splits). The L2 penalty pulls the three weights towards each other, so a strong penalty gives equal weights.
- Rows used: all

### Model selection
- What was being chosen: the penalty of each question, then the factors.
- Values tried: `C` = 0.00001 to 1 in steps of 10; the factor grid as in the plain average.
- How the winner was picked: log loss on 5 splits of the held-out predictions; factors by urgency of the same predictions.
- Winner in each of the 5 folds: `C` 0.1 for whether in all; for when 0.1, 0.1, 0.1, 0.01, 0.1. Average factors 1.48 and 4.27; values per fold are in the results file.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.489 | 0.503 | 0.494 | 0.482 | 0.482 | 0.485 |
| Urgency score, training | 0.546 | - | - | - | - | - |
| Urgency score minus `naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.003 | +0.003 | +0.002 | -0.001 | -0.002 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.008 | +0.004 | +0.004 | +0.002 | +0.006 |
| ROC-AUC NO, validation | 0.720 | 0.723 | 0.725 | 0.714 | 0.716 | 0.719 |
| ROC-AUC NO, training | 0.760 | - | - | - | - | - |
| ROC-AUC NO minus `naive_bayes_with_pairs_and_perceptrons_and_logistic_regressions_by_question_averaged__evidence_of_columns_and_pairs_and_columns_one_hot_with_corrections_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.003 | +0.002 | +0.001 | +0.002 |
| ROC-AUC NO minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.006 | +0.006 | +0.004 | +0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.704 | 0.609 | 0.653 | - | 0.720 |
| >30 | 0.483 | 0.470 | 0.476 | - | 0.682 |
| <30 | 0.224 | 0.388 | 0.284 | 0.338 | 0.692 |

Macro-F1: 0.471. Accuracy: 0.536.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,075 | 12,531 | 6,749 |
| >30 | 9,946 | 15,033 | 7,010 |
| <30 | 2,682 | 3,589 | 3,974 |

### Status
- **Prediction: Supported.** ROC-AUC of NO rises on every fold, by 0.0013 to 0.0027.
- **Reason: Confirmed.** The two questions model gets no weight for whether but 39% for when, and exchanging the weights harms both classes.

### Explanation
ROC-AUC of NO +0.0020, `>30` +0.0022 (all folds). `<30` +0.0004, urgency +0.0009, both without a clear difference. Against naive Bayes with pairs: urgency +0.0050, ROC-AUC of `<30` +0.0047, both on every fold.

- Reason: the parts deserve different trust for the two questions.
  Test 1: the learned shares.
  Result, almost the same on every fold:

| Average share of the weight | naive Bayes | networks | two questions |
|---|---|---|---|
| Whether the patient returns | 0.48 | 0.54 | -0.02 |
| When (early against late) | 0.48 | 0.13 | 0.39 |

  Test 2: exchange the weights of the two questions.
  Result: ROC-AUC of NO -0.0036, `<30` -0.0025, urgency -0.0034, each on every fold. Confirmed.
- Why the gain is only in whether: for when, the plain average was already as good (0.6368 against 0.6369), because there only the networks get a small share, and leaving them out hardly mattered.
- **More kinds:** rejected. With products, kernel and components added, the same three models keep the weight: the added ones get -0.11 to +0.08 for whether and -0.04 to +0.09 for when. Against the plain average of three, six kinds with learned weights give `<30` +0.0006 and urgency +0.0015, folds disagree. These weights are learned inside the training folds, so they support the choice of the three parts without using validation scores.
- **This is the taught version** (logistic regression on outputs), so the conclusion holds for it as well.
- With 20% flagged it finds 41.4% of `<30`, against 40.6% for the same naive Bayes alone (higher on every fold, by 0.0005 to 0.0161). Recall at the chosen cut-offs does not rise clearly against naive Bayes with pairs (+0.0014, folds disagree).
- Against older models (saved scores, urgency): the 16 networks +0.0062, products +0.0062, kernel +0.0081, all on every fold. Products of weighted components +0.0043, but fold 4 is lower (-0.0017).
- Overfitting: training urgency 0.546.
- The margin for 54 models is 0.0138 and the error rate is only 0.0038 lower than that of naive Bayes with pairs, so by this guide the winner may be luck. The equal direction on 5 folds against many models speaks against pure luck but does not remove it.

### Verified
Not needed now. It has the highest average so far, so it needs a verifier if it is considered as the final model.

### Ideas this raises
- Find out what naive Bayes knows, since it gets half of both questions (done).

## naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py

**Lectures:** 2, 3, 4 (counts and smoothing), 5, 9

**Compared with:** multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Combining models that find different things

**Researcher was in:** FOCUS

**Motivated by:** `naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something`. Without its pairs, naive Bayes adds nothing to the other models, and without categories under 1,000 rows only about a third of the gain is left. If that is what was missing, one model that receives it should do without the combination. This explains the combination, while joining yet another model would only add to it.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the 16 averaged networks without the evidence of pairs on every fold.
- Why we expect it: the networks could learn any combination of columns, but a pair with an uncommon value has too few rows to be found by small steps of gradient descent under a penalty. Naive Bayes counts it directly, and shrinks it by the number of rows seen.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if evidence of pairs without categories under 1,000 rows gives half of the gain or more, or if joining naive Bayes with these networks still gains half or more of what it gains with networks without the evidence.

### Setup
- Short names in this entry: "the 16 networks" is `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "naive Bayes with pairs" is `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "the learned weights" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
- Input features: all columns one-hot and scaled, plus 600 inputs: for each of the 300 strongest pairs, the extra evidence for `>30` and for `<30` against NO. Evidence = log of how often two values occur together in a class, against what independence would give, with 10 rows added for caution. `?` is its own category; categories under 50 rows are merged.
- Model: networks with one hidden layer of 256, 16 random starts averaged.
- Training choices: training patients get their evidence from tables counted without their own fifth of the patients. Hidden units and learning rate (0.2) are fixed at typical earlier winners.
- Rows used: all
- The compared 16 networks chose their size and learning rate by selection. The check with exactly the same fixed networks is in the Explanation.

### Model selection
- What was being chosen: size of the evidence (a multiplier), penalty, epochs, then factors.
- Values tried: 0.3, 1, 3; penalty 0.001, 0.003; up to 25 epochs.
- How the winner was picked: cross-entropy on 3 inner splits, 2 starts; factors by inner urgency.
- Winner in each of the 5 folds (size, penalty, epochs): (1, 0.003, 22), (1, 0.003, 23), (1, 0.003, 21), (0.3, 0.001, 22), (1, 0.003, 23). The penalty won at its upper edge on 4 folds, so a stronger one might do better.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.486 | 0.497 | 0.489 | 0.478 | 0.479 | 0.485 |
| Urgency score, training | 0.550 | - | - | - | - | - |
| Urgency score minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.005 | -0.004 | +0.003 | +0.003 | +0.005 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | -0.002 | +0.000 | -0.000 | +0.007 |
| Urgency score minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.006 | -0.005 | -0.004 | -0.003 | +0.000 |
| ROC-AUC <30, validation | 0.688 | 0.695 | 0.696 | 0.678 | 0.685 | 0.688 |
| ROC-AUC <30, training | 0.747 | - | - | - | - | - |
| ROC-AUC <30 minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.003 | +0.001 | +0.008 | +0.004 | +0.005 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.003 | +0.003 | +0.002 | -0.001 | +0.004 |
| ROC-AUC <30 minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.009 | -0.002 | -0.000 | -0.004 | -0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.636 | 0.664 | - | 0.718 |
| >30 | 0.488 | 0.446 | 0.466 | - | 0.680 |
| <30 | 0.222 | 0.372 | 0.278 | 0.328 | 0.688 |

Macro-F1: 0.469. Accuracy: 0.540.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 31,373 | 11,572 | 6,410 |
| >30 | 10,786 | 14,277 | 6,926 |
| <30 | 2,974 | 3,459 | 3,812 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on every fold against the 16 networks (average +0.0040, smallest +0.0007).
- **Reason: Partly confirmed.** Uncommon values carry most of the gain, but naive Bayes still adds half of what it added without the evidence.

### Explanation
Urgency 0.4856: +0.0025 against the 16 networks and +0.0014 against naive Bayes with pairs (folds disagree in both), and -0.0036 against the learned weights (lower on 4 folds).

- Against networks with the same fixed settings: ROC-AUC of `<30` +0.0032, `<30` against `>30` +0.0046 (all folds). NO +0.0002, folds disagree. So the evidence helps timing.
- Reason, part 1: uncommon values.
  Test: the same evidence with categories under 1,000 rows merged.
  Result: +0.0007 instead of +0.0032, so 23% of the gain. Confirmed on average; on fold 1 merging costs nothing (+0.0028 against +0.0026). For `<30` against `>30` alone, merged evidence keeps 64% of the gain, so timing depends less on rare values.
- Reason, part 2: once the networks have the evidence, naive Bayes is no longer needed.
  Test: join naive Bayes with both kinds of networks, with learned weights.
  Result: ROC-AUC of `<30` +0.0028 against +0.0056 before, a share of 0.504, just above the limit of one half. For cross-entropy the share is 0.66. Not confirmed.
- So half of what naive Bayes adds is information the networks can take over as an input. The other half needs the separate model. A likely cause is that naive Bayes gives each pair one weight, while the networks have 600 x 256 weights for the same evidence and overfit: training urgency 0.550 against 0.486 in validation. This cause was not tested.
- One model does not replace the combination. Networks joined with naive Bayes have a lower cross-entropy than networks with evidence on every fold (0.8533 against 0.8558). Replacing the plain networks by these in the combination of three changes nothing clear (`<30` +0.0004, urgency -0.0006, folds disagree).

### Verified
Not needed

### Ideas this raises
- Give the evidence of pairs its own, stronger penalty in the networks.

## logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the way of recording means
**Researcher was in:** FOCUS
**Motivated by:** `ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them`: at one fixed penalty, dropping the administrative columns is worse on known ways and better on new ones. Before building a model with both advantages, we need to know what these columns add. More forms of models would only repeat the loss.

### Hypothesis
- What we expect: ROC-AUC of `>30` is lower on every fold than with all columns.
- Why we expect it: administrative columns mostly say how common `>30` is in each way of recording, a level for a whole group, and little about which patient inside a group returns.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if one number per pattern regains less than half of the loss, or if ROC-AUC of `>30` inside patterns falls by more than half as much as the overall one.

### Setup
- **Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
- Input features: all columns except payer, medical specialty, admission type, admission source and weight. Numbers scaled; categories one-hot, values with fewer than 50 rows merged. `?` in other columns is its own category.
- Model: multinomial logistic regression with L2 penalty.
- Training choices: identical to the compared model, so only the columns differ.
- Rows used: all

### Model selection
- What was being chosen: C (inverse penalty strength) and the class factors.
- Values tried: 10 values of C from 0.0001 to 3; a grid of factors.
- How the winner was picked: highest inner urgency, 3 inner splits.
- Winner in each of the 5 folds: C = 0.03, 0.01, 0.03, 0.03, 0.03. Factors for `>30`: 1.49, 1.53, 1.57, 1.61, 1.57. For `<30`: 4.26, 4.48, 4.60, 4.71, 4.48.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.464 | 0.471 | 0.467 | 0.460 | 0.464 | 0.460 |
| Urgency score, training | 0.481 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.010 | -0.012 | -0.011 | -0.007 | -0.010 | -0.010 |
| ROC-AUC >30, validation | 0.650 | 0.652 | 0.647 | 0.653 | 0.649 | 0.649 |
| ROC-AUC >30, training | 0.663 | - | - | - | - | - |
| ROC-AUC >30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.013 | -0.013 | -0.015 | -0.010 | -0.015 | -0.015 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.674 | 0.606 | 0.638 | - | 0.689 |
| >30 | 0.457 | 0.418 | 0.436 | - | 0.650 |
| <30 | 0.210 | 0.366 | 0.266 | 0.318 | 0.675 |

Macro-F1: 0.447. Accuracy: 0.514.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,931 | 12,475 | 6,949 |
| >30 | 11,411 | 13,367 | 7,211 |
| <30 | 3,048 | 3,447 | 3,750 |

### Status
- **Prediction: Supported.** ROC-AUC of `>30` falls on all folds, by 0.0100 to 0.0153.
- **Reason: Rejected.** Most of the loss lies inside patterns, so the columns also help to rank patients recorded in the same way.

### Explanation
- Reason: the columns give mostly a level per way of recording.
  Test 1: add one share of missing late returns per pattern to this model.
  Result: ROC-AUC of `>30` 0.6497 to 0.6554, or 42% of the loss of 0.0135. A shift of returning gives 0.6550. Below half: rejected.
  Test 2: average ROC-AUC of `>30` inside patterns.
  Result: 0.6584 to 0.6486, or 73% of the overall loss. Above half: rejected.
- Second reason, added after the first run: named values, such as the kind of admission source, separate patients.
  Test: add only the named values, with empty fields as zero everywhere.
  Result: all five together give 0.6623, 93% of the loss. One at a time: admission source 0.6550, specialty 0.6523, type 0.6518, weight 0.6515, payer 0.6512. Admission source also regains 0.0054 of the 0.0098 lost inside patterns. Partly confirmed, because "some value is named" also reveals that the field was filled. The inside-pattern numbers do not have this problem.
- `<30` hardly needs these columns: ROC-AUC changes by -0.0038 to +0.0004, folds disagree.
- On ways of recording never seen, this model has higher urgency than all columns on every fold (0.4562 against 0.4495). ROC-AUC of `>30` is 0.6346 against 0.6275, also on every fold. The price on known ways is 0.010 urgency, lower on every fold.
- The experiment was run twice. The second run only added the checks with named values; nothing else changed.

### Verified
Not needed

### Ideas this raises
- Separate the level of a pattern from the named values (next experiment).

## logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 3 (logistic regression, penalty), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the way of recording means. Novel part: effects are learned by comparing patients recorded in the same way, because we found that levels do not carry over.
**Researcher was in:** FOCUS
**Motivated by:** `logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: most of what the administrative columns add lies inside patterns (0.0098 of 0.0135), so dropping them loses named values just to be rid of the empty fields. Separating the two is more useful than another way of dropping columns.

### Hypothesis
- What we expect: on ways of recording never seen, ROC-AUC of `>30` is higher on every fold than with all columns.
- Why we expect it: with all columns, one weight per empty field must describe many places, and these weights add up wrongly for a new combination. Here each pattern has its own level, the other weights are learned inside patterns, and a new pattern gets the average level.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if named values without pattern columns do as well on new ways. Urgency on known ways should show no clear difference.

### Setup
- **Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
- Input features: scaled numbers and one-hot values as in the compared model, but an empty payer, specialty, type, source or weight is zero everywhere. Plus one 0/1 column for each of the 21 patterns with at least 50 training rows.
- Model: multinomial logistic regression with L2 penalty.
- Training choices: the penalty on a pattern's level is 10 times weaker, so that the level goes there and not into other weights. This value was fixed, not tuned. The rest is as in the compared model.
- Rows used: all

### Model selection
- What was being chosen: C and the class factors.
- Values tried: the same 10 values of C and grid of factors.
- How the winner was picked: highest inner urgency, 3 inner splits.
- Winner in each of the 5 folds: C = 0.03, 0.03, 0.03, 0.03, 0.01. Factors for `>30`: 1.53, 1.49, 1.45, 1.53, 1.57. For `<30`: 4.71, 4.48, 4.48, 4.60, 4.60.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.481 | 0.480 | 0.466 | 0.473 | 0.475 |
| Urgency score, training | 0.492 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.002 | +0.002 | -0.000 | -0.000 | +0.005 |
| Urgency score minus `logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.011 | +0.011 | +0.013 | +0.007 | +0.009 | +0.015 |
| ROC-AUC >30, validation | 0.666 | 0.668 | 0.666 | 0.666 | 0.667 | 0.666 |
| ROC-AUC >30, training | 0.680 | - | - | - | - | - |
| ROC-AUC >30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.004 | +0.003 | +0.003 | +0.003 |
| ROC-AUC >30 minus `logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.017 | +0.016 | +0.019 | +0.013 | +0.018 | +0.018 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.607 | 0.645 | - | 0.703 |
| >30 | 0.474 | 0.428 | 0.450 | - | 0.666 |
| <30 | 0.208 | 0.388 | 0.271 | 0.331 | 0.676 |

Macro-F1: 0.455. Accuracy: 0.520.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,949 | 11,916 | 7,490 |
| >30 | 10,601 | 13,699 | 7,689 |
| <30 | 2,975 | 3,291 | 3,979 |

### Status
- **Prediction: Supported.** On ways never seen, ROC-AUC of `>30` is higher on all folds, by 0.0055 to 0.0086.
- **Reason: Partly confirmed.** Learning inside patterns carries over better, but a new pattern did not get the average level, which spoiled probabilities and urgency.

### Explanation
- Reason: weights learned inside patterns carry over better.
  Test: named values without pattern columns.
  Result: 0.6297 on new ways, below 0.6342 on every fold. Confirmed.
- Reason: a new pattern simply gets the average level.
  Test: log loss and urgency on new ways.
  Result: worse than all columns on every fold (log loss 0.8977 against 0.8909, urgency 0.4377 against 0.4495). Rejected.
- Why, with a check added for a second run: a new pattern gets level 0, which is not the level of the average patient. The large patterns have levels below 0 for both kinds of return, so the model expected too many returns.
  Test: give new patterns the average level of the training patients.
  Result: log loss 0.8873, urgency 0.4550, ROC-AUC of `>30` 0.6363. All three are now better than all columns on every fold. Confirmed.
- On known ways: urgency shows no clear difference from all columns (+0.001, folds disagree). ROC-AUC of `>30` rises on every fold (+0.0029 to +0.0036) and of NO too (+0.0011 to +0.0027). `<30` does not gain (-0.0016 to +0.0001).
- One number learned from 300 patients of the new way helps further. ROC-AUC of `>30` rises to 0.6494 with a shift of returning, and to 0.6493 for all columns with a share of missing late returns. After such a repair, the two designs are about equal. With 100 patients the number is unreliable: urgency per fold 0.430 to 0.453.
- The levels fit the first exploration: for `>30` against NO about -0.8 to -1.2 when the payer is filled and the source empty, and +0.9 to +1.2 for `----W` and `-S--W`.
- What this does not show: the average level was only used inside `explain`. It is evidence for the reason, not a result.
- The experiment was run twice. The second run added two checks: the average level for new patterns, and one more repair for each of the average-level and all-columns models. The trained model did not change.

### Verified
Not needed

### Ideas this raises
- Use pattern levels, with the average level for new patterns, in naive Bayes with pairs or the products model.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_except_administrative_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_except_administrative_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 3 (logistic regression), 4 (naive Bayes), 5 (model selection)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the way of recording means
**Researcher was in:** FOCUS
**Motivated by:** `models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training`: naive Bayes with pairs kept the highest urgency on new ways, but gave too much probability to `<30` there. Logistic regression gained by giving up the administrative columns. If this holds here too, the best version depends on where the model is used.

### Hypothesis
- What we expect: ROC-AUC of `>30` is lower on every fold than with the administrative columns, on known ways.
- Why we expect it: the model learns the habits of each way of recording from these columns, and the same habits mislead it on a new way.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if urgency on new ways is not higher on every fold than 0.4657, 0.4649, 0.4534, 0.4578 and 0.4599, or if observed over expected `<30` there does not come closer to 1 than 0.87.

### Setup
- **Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
- Input features: all columns except the five administrative ones, as categories. Numbers are cut into ranges, and values with fewer than 50 rows are merged.
- Model: evidence of each column and of the strongest pairs from naive Bayes; logistic regression gives each one weight.
- Training choices: unchanged from the compared naive Bayes model.
- Rows used: all

### Model selection
- What was being chosen: caution of the pair counts, number of pairs, penalty on pairs, class factors.
- Values tried: caution 10, 50; pairs 10, 30, 100, 300; penalty 0.0001, 0.001, 0.01.
- How the winner was picked: as in the compared model: inner urgency (3 splits) after dividing by class shares, then the factors.
- Winner in each of the 5 folds: caution 10, 10, 10, 50, 50; pairs 300, 300, 300, 100, 100; penalty 0.001 on all. 300 pairs is the edge of the range, as in the compared model. Factors for `>30`: 1.53, 1.53, 1.57, 1.53, 1.61. For `<30`: 4.37, 4.26, 4.37, 4.37, 4.48.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.483 | 0.480 | 0.466 | 0.471 | 0.473 |
| Urgency score, training | 0.542 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.010 | -0.012 | -0.010 | -0.012 | -0.009 | -0.006 |
| Urgency score minus `logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.010 | +0.012 | +0.013 | +0.007 | +0.007 | +0.013 |
| ROC-AUC >30, validation | 0.661 | 0.664 | 0.661 | 0.661 | 0.660 | 0.661 |
| ROC-AUC >30, training | 0.718 | - | - | - | - | - |
| ROC-AUC >30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.016 | -0.017 | -0.017 | -0.012 | -0.017 | -0.015 |
| ROC-AUC >30 minus `logistic_regression__all_columns_except_administrative_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.012 | +0.012 | +0.014 | +0.009 | +0.011 | +0.013 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.594 | 0.638 | - | 0.701 |
| >30 | 0.463 | 0.444 | 0.453 | - | 0.661 |
| <30 | 0.215 | 0.386 | 0.276 | 0.333 | 0.684 |

Macro-F1: 0.456. Accuracy: 0.518.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,298 | 12,910 | 7,147 |
| >30 | 10,498 | 14,208 | 7,283 |
| <30 | 2,709 | 3,585 | 3,951 |

### Status
- **Prediction: Supported.** ROC-AUC of `>30` falls on all folds, by 0.0123 to 0.0173.
- **Reason: Partly confirmed.** On new ways `<30` becomes better ranked and calibrated, but urgency rises on only 4 of 5 folds.

### Explanation
- Reason: habits learned from these columns mislead the model on a new way.
  Test 1: urgency on new ways against the model with them (values from the exploration).
  Result: 0.4710, 0.4688, 0.4517, 0.4596, 0.4628, on average 0.4628 against 0.4603. Fold 3 is lower. By the rule set in advance, this part is rejected.
  Test 2: observed over expected `<30` on new ways.
  Result: 0.974 instead of 0.870. Confirmed.
- What else changes on new ways: ROC-AUC of `<30` is higher on every fold without the columns (0.6774 against 0.6722), but that of `>30` is lower on every fold (0.6453 against 0.6512). So these columns mislead about `<30` but still help with `>30`. This differs from logistic regression, where dropping them helped `>30`. Why naive Bayes keeps this help was not tested.
- The price on known ways is 0.0097 urgency, lower on every fold (-0.0057 to -0.0117). ROC-AUC of `<30` changes by -0.0057 to +0.0010.
- Without these columns, naive Bayes with pairs beats logistic regression without them on all folds: urgency +0.0066 to +0.0129, ROC-AUC of `<30` +0.0051 to +0.0141. So its advantage does not rest on the way of recording.
- The strongest remaining pairs are the discharge destination with earlier inpatient visits, number of diagnoses and first diagnosis, and age with earlier inpatient visits.

- **Corrected later:** the advantage on new ways came from smoothing. One added row per class makes a value that training lacks speak for the smallest class, `<30`. With rows added in proportion to class sizes, the model that keeps these columns reaches ROC-AUC of `<30` 0.6776 and urgency 0.4643 on new ways, against 0.6774 and 0.4628 without them (`categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; two runs with slightly different settings).

### Verified
Not needed

### Ideas this raises
- Keep the administrative columns only for the question whether, not for when, in a model meant for other hospitals.

## logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation)
**Compared with:**
- `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** BROAD
**Motivated by:** `surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model`: the destination can be predicted, mostly from medical columns, and the surprise raised ROC-AUC of `<30` by 0.0013, positive on every fold. This is the direct test of the question inside one model, so it came before richer descriptions of the fit.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the plain logistic regression on every fold, but by less than half of what the full corrections gain (0.0066 on average).
- Why we expect it: (1) staff who send a patient to an unlikely place know something that no single column says, so the surprise itself carries information. (2) The gain stays small because the surprise means different things: after a nursing facility surprising patients return early, after rehabilitation the fitting patients do.
- What result would prove it wrong: equal or lower on any fold, or an average gain of 0.0033 or more. Reason 1 is wrong if a surprise shuffled within the destination, or the chances without the surprise, give half of the gain or more. Reason 2 is wrong if one weight per destination does not help further on at least 4 folds, or if the weights for nursing facility and rehabilitation do not have opposite signs.

### Setup
- Input features: all columns as in the plain logistic regression (numbers scaled, texts one-hot, values with fewer than 50 rows joined, `?` kept as its own value), plus the logarithm of the chance of each of nine destinations, plus the surprise. All ten new columns are scaled.
- Model: a multinomial logistic regression predicts the destination from all other columns. Its output goes into a multinomial logistic regression for the three classes.
- Training choices: chances of training patients come from inner splits that did not contain them (5 splits; 3 inside model selection). Chances of validation patients come from a model of all training rows. Average surprise is alike in both (1.008 and 1.003), so the columns behave the same.
- Rows used: all
- The run took 44 minutes, above the limit of 30, because of the list of penalties for the destination model.

### Model selection
- What was being chosen: C of the destination model, C of the readmission model, and class factors.
- Values tried: 0.03, 0.1, 0.3, 1.0 for the destination model; 0.01, 0.03, 0.1 for the readmission model; a grid of factors.
- How the winner was picked: held-out log loss of the destination; urgency score on 3 inner splits.
- Winner in each of the 5 folds: destination model 0.3 in all folds; readmission model 0.03, 0.03, 0.01, 0.01, 0.03.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.477 | 0.485 | 0.480 | 0.468 | 0.476 | 0.473 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.001 | +0.003 | +0.003 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.003 | -0.002 | -0.004 | +0.002 | -0.002 |
| ROC-AUC <30, validation | 0.679 | 0.687 | 0.688 | 0.662 | 0.677 | 0.680 |
| ROC-AUC <30, training | 0.696 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | -0.000 | +0.002 | +0.002 | +0.004 | +0.002 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.005 | -0.007 | -0.003 | -0.007 | -0.001 | -0.006 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.616 | 0.649 | - | 0.702 |
| >30 | 0.475 | 0.425 | 0.448 | - | 0.665 |
| <30 | 0.213 | 0.387 | 0.274 | 0.332 | 0.679 |

Macro-F1: 0.457. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,390 | 11,758 | 7,207 |
| >30 | 10,907 | 13,594 | 7,488 |
| <30 | 3,003 | 3,275 | 3,967 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rose by 0.0019 on average, but fell by 0.0003 on fold 1.
- **Reason: Partly confirmed.** The surprise carries information and needs separate weights, but those for nursing facility and rehabilitation do not have opposite signs.

### Explanation
All checks refit the readmission model at the chosen C. Gains are in ROC-AUC of `<30` over the same model without new columns.
- Reason: (1) The surprise itself carries information.
  Test: shuffle the surprise among patients with the same destination; remove it and keep the chances.
  Result: chances and surprise 0.0018, chances alone 0.0008 (44%), surprise alone 0.0013 (all 5 folds), shuffled surprise 0.0000. Adding the real surprise to the chances helped on every fold, adding the shuffled one did not. Confirmed, although 44% is close to the limit of half.
- Reason: (2) One weight cannot express its different meanings.
  Test: one weight for each destination, and the signs of the weights.
  Result: 0.0025 against 0.0013, higher on all 5 folds: this part is confirmed. The weights for `<30` against NO were 0.22 to 0.25 for nursing facility and 0.02 to 0.14 for rehabilitation, both positive: the opposite signs are rejected. In rehabilitation patients are ranked worse (-0.009, better on 1 fold).
- Reason (unplanned): the surprise reflects recording as well as the patient.
  Test: calculate it from medical or from administrative columns only, one weight for each destination.
  Result: 0.0016 and 0.0026. Within nursing facility 0.0039 and 0.0126. Confirmed: the surprise is not only about the patient.
- Patients sent home without an earlier inpatient visit: ROC-AUC of `<30` 0.5949 to 0.5994, `<30` against `>30` 0.5552 to 0.5597. Still close to guessing on timing.

### Verified
Not needed

### Ideas this raises
- Give all chances their own weights for each real destination.
- Find which columns make a nursing facility surprising.

## logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation), 8 (principal components, in a check)
**Compared with:**
- `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** FOCUS
**Motivated by:** In `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, one weight per destination gained twice as much as a shared one. The surprise does not say which place was expected instead. In `surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model`, all chances with own weights added twice as much as the surprise.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the plain logistic regression on every fold, and on average by at least half of what the full corrections gain (0.0033 of 0.0066), with 81 new numbers instead of about 4,000.
- Why we expect it: (1) which destination was expected instead matters, and means something else in each real destination. (2) The effects of columns change mainly along the directions that separate the destinations.
- What result would prove it wrong: equal or lower on any fold, or an average gain below 0.0033. Reason 1 is wrong if shuffled chances give half of the gain or more, or if the surprise alone with a weight per destination gives as much. Reason 2 is wrong if nine principal components, or the two log-odds of the plain model, give as much with own weights per destination.

### Setup
- Input features: as in the experiment with chances and surprise, but without the surprise. Each scaled chance has a copy for each real destination that is zero for all other patients: 9 x 9 = 81 columns.
- Model and training choices: as in that experiment, including inner splits for the chances of training patients.
- Rows used: all
- The run took 35 minutes, above the limit of 30.

### Model selection
- What was being chosen: C of the readmission model, and class factors. C of the destination model was fixed at 0.3, the winner in all folds of the experiment with chances and surprise, to save time.
- Values tried: 0.01, 0.03, 0.1; a grid of factors.
- How the winner was picked: urgency score on 3 inner splits.
- Winner in each of the 5 folds: 0.03, 0.03, 0.03, 0.01, 0.01.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.488 | 0.479 | 0.472 | 0.476 | 0.480 |
| Urgency score, training | 0.494 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.001 | +0.006 | +0.003 | +0.009 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | -0.003 | +0.000 | +0.002 | +0.004 |
| Urgency score minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | -0.001 | +0.004 | -0.000 | +0.006 |
| ROC-AUC <30, validation | 0.682 | 0.692 | 0.687 | 0.669 | 0.679 | 0.684 |
| ROC-AUC <30, training | 0.701 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.001 | +0.008 | +0.006 | +0.007 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.001 | -0.004 | +0.000 | +0.002 | -0.002 |
| ROC-AUC <30 minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.005 | -0.001 | +0.007 | +0.003 | +0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.611 | 0.647 | - | 0.704 |
| >30 | 0.473 | 0.436 | 0.453 | - | 0.666 |
| <30 | 0.218 | 0.390 | 0.280 | 0.337 | 0.682 |

Macro-F1: 0.460. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,134 | 12,182 | 7,039 |
| >30 | 10,778 | 13,938 | 7,273 |
| <30 | 2,885 | 3,362 | 3,998 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, by 0.0055 on average, 83% of the gain of the full corrections.
- **Reason: Confirmed.** Shuffled chances, surprise alone, principal components and plain risk all gave less on average, though the last two gave over half.

### Explanation
All checks refit the readmission model at the chosen C, with weights for each destination. Gains are in ROC-AUC of `<30` over the same model without new columns.

| New numbers | Gain | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Nine chances (this experiment) | 0.0053 | 0.0050 | 0.0001 | 0.0075 | 0.0062 | 0.0077 |
| Shuffled chances | -0.0014 | -0.0035 | -0.0011 | -0.0007 | -0.0016 | -0.0005 |
| Surprise alone | 0.0024 | 0.0011 | 0.0014 | 0.0034 | 0.0025 | 0.0035 |
| Nine principal components | 0.0031 | 0.0010 | 0.0025 | 0.0055 | 0.0008 | 0.0058 |
| Two log-odds of the plain model | 0.0029 | 0.0027 | 0.0022 | 0.0028 | 0.0024 | 0.0045 |
| Chances and log-odds together | 0.0075 | 0.0078 | 0.0019 | 0.0099 | 0.0066 | 0.0114 |
| Chances from medical columns | 0.0034 | 0.0011 | 0.0012 | 0.0076 | 0.0043 | 0.0030 |
| Chances from administrative columns | 0.0029 | 0.0065 | -0.0004 | 0.0018 | 0.0017 | 0.0052 |

- Reason: (1) Which destination was expected matters, differently in each real destination.
  Test: shuffled chances and surprise alone.
  Result: -0.0014 and 0.0024 against 0.0053. Confirmed.
- Reason: (2) Effects change along the directions that separate destinations.
  Test: nine principal components and the two log-odds of the plain model.
  Result: 0.0031 and 0.0029, less than 0.0053. Confirmed on average, but both did better than the chances on fold 2. More than half of the gain is available to any broad summary of the patient that may change its effect with the destination.
- Where it helps: ROC-AUC of `<30` within rehabilitation +0.034 (4 folds), other hospital +0.020 (5), nursing facility +0.018 (5), home with care +0.007 (3), home +0.002 (4). For patients sent home without an earlier inpatient visit it goes from 0.5942 to 0.5999, and `<30` against `>30` from 0.5536 to 0.5606.
- What the weights say: after rehabilitation, a higher chance of rehabilitation goes with early return (+0.49 on average, positive on all folds). A higher chance of hospice goes with early return at home (+0.14) and with no return after a nursing facility (-0.21), on all folds.
- **Overfitting:** rejected as a serious problem. Training urgency is 0.4945 against 0.4790 in validation; for the plain model training urgency is 0.4897. Validation still improves on all folds.
- Not checked: whether the chances add anything beyond free corrections inside one model. Only the exploration speaks to this (-0.0003). The unfinished experiment described below tests it.

### Verified
Not needed

### Ideas this raises
- Give the chances and the risk of the plain model their own weights for each destination (script ready).
- Add these 81 numbers to a stronger model instead of thousands of corrections.

## logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regression_for_dying_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chance_of_dying_with_a_weight_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation)
**Compared with:**
- `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** FOCUS
**Motivated by:** `surprise_of_the_discharge_destination__by_columns_it_comes_from_and_place_expected_instead`: a higher chance of death or hospice went with more early returns after going home and with fewer after a facility, in every fold and also with medical columns only. The surprise mixes this with recording, so one medical meaning was tested alone.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the plain logistic regression on every fold, and on average by at least the 0.0025 that the surprise with one weight per destination gave.
- Why we expect it: (1) being gravely ill means the opposite in different places: at home it ends in an early return; in a facility the patient is cared for or dies there and is recorded as NO. (2) Patients who died or went to hospice show which columns together mean grave illness; this is more than age, number of diagnoses, days in hospital and earlier inpatient visits.
- What result would prove it wrong: equal or lower on any fold, or an average gain below 0.0025. Reason 1 is wrong if the weights are not higher for home and home with care than for nursing facility, rehabilitation and other hospital on every fold, or if one shared weight gives half of the gain or more. Reason 2 is wrong if those four columns with weights for each destination give as much and the chance of dying adds nothing to them on at least 4 folds.

### Setup
- Input features: all columns as in the plain logistic regression, plus the logarithm of the chance of death or hospice, copied once for each of nine destinations (9 columns).
- Model: a multinomial logistic regression predicts the destination from medical columns only (no payer, specialty, admission type, admission source or weight). The chances of died and hospice are added together and passed to the readmission model.
- Training choices: chances of training patients come from inner splits, as in the experiment with chances and surprise.
- Rows used: all

### Model selection
- What was being chosen: C of the destination model, C of the readmission model, and class factors.
- Values tried: 0.1, 0.3; 0.01, 0.03, 0.1; a grid of factors. The destination winner is at the edge of this short list; 1.0 lost to 0.3 in the experiment with chances and surprise, but there with all columns.
- How the winner was picked: held-out log loss; urgency score on 3 inner splits.
- Winner in each of the 5 folds: destination model 0.3 in all folds; readmission model 0.03, 0.03, 0.01, 0.03, 0.03.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.483 | 0.481 | 0.470 | 0.475 | 0.473 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.003 | +0.003 | +0.001 | +0.003 |
| Urgency score minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.001 | +0.000 | +0.001 | -0.001 | -0.000 |
| ROC-AUC <30, validation | 0.679 | 0.688 | 0.687 | 0.666 | 0.676 | 0.679 |
| ROC-AUC <30, training | 0.698 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.001 | +0.005 | +0.003 | +0.001 |
| ROC-AUC <30 minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.001 | -0.001 | +0.004 | -0.001 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.612 | 0.648 | - | 0.702 |
| >30 | 0.473 | 0.431 | 0.451 | - | 0.664 |
| <30 | 0.213 | 0.384 | 0.274 | 0.331 | 0.679 |

Macro-F1: 0.457. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,210 | 12,004 | 7,141 |
| >30 | 10,783 | 13,782 | 7,424 |
| <30 | 2,958 | 3,355 | 3,932 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rose on all 5 folds, but the average gain of 0.0023 missed the required 0.0025.
- **Reason: Partly confirmed.** The meaning reverses between home and facilities; that the chance says more than four simple columns has only weak support.

### Explanation
All checks refit the readmission model at the chosen C. Gains are in ROC-AUC of `<30` over the same model without new columns.
- Reason: (1) Grave illness means the opposite at home and in a facility.
  Test: signs of the weights; one shared weight; shuffled chance of dying.
  Result: weights for `<30` against NO, range over the folds: home +0.137 to +0.159, home with care +0.104 to +0.144, nursing facility -0.101 to -0.068, rehabilitation -0.248 to -0.224, other hospital -0.158 to -0.106. One shared weight gains 0.0003 and the shuffled chance -0.0001, against 0.0022. The reversal is confirmed. That facility patients die there is **not** tested: deaths after discharge are not in the data.
- Reason: (2) The chance of dying says more than four simple columns.
  Test: age, number of diagnoses, days in hospital and earlier inpatient visits with weights for each destination, without and with the chance of dying.
  Result: the four columns alone gain 0.0037, more than the chance of dying (0.0022). With it they gain 0.0044, higher on 4 of 5 folds (lower on fold 5, 0.0050 against 0.0061). By the rule set beforehand the reason is not rejected, but the support is weak. Next to the four columns, the weights keep their opposite signs on all folds.
- Other destinations as control: chance of home 0.0005 and chance of a nursing facility 0.0010, with weights for each destination. Dying is the more useful of these three.
- Patients sent home without an earlier inpatient visit: ROC-AUC of `<30` 0.5948 to 0.5971, `<30` against `>30` 0.5552 to 0.5559.

### Verified
Not needed

### Ideas this raises
- Four simple columns with a weight for each destination gained 0.0037 with 36 numbers: a small, readable model worth its own experiment.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, cut-offs), 4 (naive Bayes, smoothing), 5 (model selection)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the pairs of naive Bayes know
**Researcher was in:** FOCUS
**Motivated by:** `pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model`: about 43 pairs with the destination give +0.0022 of the +0.0029 that 300 pairs add to the partners for `<30`. `pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients` could name only two or three pairs of values per fold. A model with only these pairs shows whether they are enough, and is small enough to compare ways of learning them. Searching for more single values was the alternative, but the rest is too weak to be named.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without pairs on every fold, and on average by at least half of what 300 chosen pairs gain.
- Why we expect it: what a diagnosis or an earlier visit says about an early return depends on where the patient is sent, and on the exact place. Another short term hospital, a psychiatric unit and a long term hospital are different next steps of care, which the two questions model treats as one kind.
- What result would prove it wrong: equal or lower on any fold, or an average gain under half. The reason is wrong if pairs with the destination merged into the kinds of the two questions model keep three quarters of the gain or more, or if all pairs with one other column (earlier inpatient visits, first diagnosis, payer or age) gain as much.

### Setup
- Input features: all columns as categories (numbers cut into ranges of at least 2% of rows, `?` as its own category, categories under 50 rows merged), plus the extra evidence of the 42 or 43 pairs of the discharge destination with every other column that varies.
- Model: categorical naive Bayes supplies log p(value | class) and the extra evidence of each pair. A logistic regression learns one weight per column and per pair, the same for all classes, and one bias per class.
- Training choices: training patients get evidence counted without their own inner split. Column weights are pulled weakly towards 1, pair weights towards 0. The pairs are fixed by the destination, not chosen by strength.
- Rows used: all
- Against the model without pairs, the final class choice also differs, so only ROC-AUC compares cleanly there, not urgency.
- Time: 75 seconds on the laptop.

### Model selection
- What was being chosen: caution, penalty on pair weights, then factors for `>30` and `<30`.
- Values tried: caution 10, 50; penalty 0.0001, 0.001, 0.01; factors on a coarse and then a finer grid.
- How the winner was picked: average urgency on 3 inner splits, dividing by class shares; factors by urgency of the pooled inner predictions.
- Winner in each of the 5 folds: caution 10 in all; penalty 0.0001, 0.001, 0.0001, 0.001, 0.0001. 0.0001 is the edge of the grid, but average inner urgency is the same for both (0.4764), so it was not widened. Factors for `>30`: 1.49, 1.57, 1.53, 1.53, 1.49; for `<30`: 4.37, 4.48, 4.37, 4.48, 4.16. All fits converged.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.493 | 0.482 | 0.472 | 0.471 | 0.478 |
| Urgency score, training | 0.506 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.010 | +0.012 | +0.010 | +0.010 | +0.004 | +0.012 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.005 | -0.002 | -0.009 | -0.006 | -0.009 | -0.001 |
| ROC-AUC <30, validation | 0.687 | 0.701 | 0.693 | 0.675 | 0.683 | 0.686 |
| ROC-AUC <30, training | 0.716 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.011 | +0.012 | +0.009 | +0.015 | +0.010 | +0.012 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | +0.002 | +0.000 | -0.002 | -0.003 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.605 | 0.644 | - | 0.705 |
| >30 | 0.469 | 0.439 | 0.453 | - | 0.666 |
| <30 | 0.220 | 0.394 | 0.282 | 0.340 | 0.687 |

Macro-F1: 0.460. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,862 | 12,431 | 7,062 |
| >30 | 10,738 | 14,028 | 7,223 |
| <30 | 2,771 | 3,440 | 4,034 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on every fold (average +0.011), practically as much as with 300 pairs.
- **Reason: Partly confirmed.** The destination matters more than four other columns tested, but its exact code is not needed: broad kinds keep 84%.

### Explanation
ROC-AUC of `<30` over the same script without pairs: +0.0117, +0.0090, +0.0149, +0.0090, +0.0116 (average +0.0112). With 300 pairs it is +0.0113, so 43 pairs are enough for `<30`. They are not enough for NO (0.7045 against 0.7143), and urgency is lower than with 300 pairs on all folds (0.479 against 0.484).

- Reason, part 1: the destination changes what other columns mean.
  Test: use all pairs of another column instead.
  Result, average gain in ROC-AUC of `<30`: `diag_1` +0.0051, `number_inpatient` +0.0025, `payer_code` +0.0025, `age` +0.0008, against +0.0112. The destination is higher on every fold against each. Confirmed for these four columns; others were not tried.
- Reason, part 2: the exact place matters.
  Test: merge the destination into the six kinds of the two questions model, only inside the pairs.
  Result: +0.0094, or 84% of the gain, above the limit of three quarters. Rejected as the main reason. Exact codes still add +0.0019 on average, on every fold.
- So broad categories in the two questions model explain at most a small part of what it lacks.
- **Only diagnoses:** the four pairs with diagnosis columns give +0.0061, about half of the gain, on all folds.
- Largest average weights: destination with `number_inpatient` 0.64, `number_emergency` 0.54, `payer_code` 0.49, `number_diagnoses` 0.43, `race` 0.42, `age` 0.39, `diag_1` 0.31. A weight does not show importance: diagnosis tables have a small weight but add most to the partners.

### Verified
Not needed

### Ideas this raises
- Is counting necessary, or would fitted combinations of the same pairs do as well? (done next)
- Use the destination pairs for `<30` and other pairs for whether, in a model with two questions.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties, feature maps), 3 (logistic regression, cut-offs), 4 (naive Bayes), 5 (model selection)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares
**Direction:** What the pairs of naive Bayes know
**Researcher was in:** FOCUS
**Motivated by:** `pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients`: 41 to 61 values and pairs of values deviate by more than 4 standard errors where chance gives about 8, but only two or three per fold pass a safe limit. So most of what the other models miss is spread over combinations too weak to trust one by one. Counting the same pairs, or fitting them as other models do, isolates whether the way of learning is the obstacle. Adding more pairs would not.

### Hypothesis
- What we expect: ROC-AUC of `<30` is lower than that of the model with counted evidence of the same pairs on every fold.
- Why we expect it: logistic regression, like a network, shrinks every combination with one common penalty, so it must either silence the informative pairs of columns or fit the noise of the others. Naive Bayes learns one trust per pair of columns from hundreds of combinations together, on patients not counted.
- What result would prove it wrong: equal or higher on any fold. The reason is wrong if giving the combinations of each pair a strength in proportion to the trust naive Bayes has in that pair does not close half of the gap on average, or if the same strengths dealt to the pairs at random close as much.

### Setup
- Input features: the evidence of each column exactly as in the compared model, plus one column per combination of two values with the destination seen in training (9,317 to 9,512).
- Model: multinomial logistic regression. One weight per column of evidence, three weights (one per class) per combination.
- Training choices: L2 penalty per row on the weights of the combinations; column weights as in the compared model. Solved with L-BFGS, with weights rescaled by their approximate curvature, which changes the speed only. Combinations never seen in training are zero.
- Rows used: all
- Only the treatment of the pairs differs from the compared model. It changes two things that belong together: fitted instead of counted, and three weights per combination instead of one per pair.
- Time: 31 minutes on the laptop, with the added checks.

### Model selection
- What was being chosen: penalty on the combinations, then factors.
- Values tried: 0.01, 0.003, 0.001, 0.0003, 0.0001.
- How the winner was picked: average urgency on 3 inner splits, dividing by class shares; factors by urgency of the pooled inner predictions.
- Winner in each of the 5 folds: 0.003, 0.01, 0.01, 0.003, 0.01. 0.01 is the edge of the grid; average inner urgency is flat there (0.4777 against 0.4778), so it was not widened. Inner ROC-AUC of `<30` prefers 0.003 on all 5 folds. Factors for `>30`: 1.53, 1.53, 1.53, 1.45, 1.53; for `<30`: 4.48, 4.48, 4.60, 4.16, 4.26. All fits converged.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.480 | 0.495 | 0.482 | 0.471 | 0.474 | 0.475 |
| Urgency score, training | 0.502 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.002 | +0.001 | -0.001 | +0.002 | -0.002 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.010 | +0.015 | +0.011 | +0.009 | +0.006 | +0.009 |
| ROC-AUC <30, validation | 0.685 | 0.698 | 0.691 | 0.668 | 0.682 | 0.683 |
| ROC-AUC <30, training | 0.710 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.003 | -0.002 | -0.007 | -0.000 | -0.003 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_with_one_weight_per_column__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class_after_dividing_by_class_shares` | +0.009 | +0.009 | +0.007 | +0.008 | +0.009 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.613 | 0.649 | - | 0.708 |
| >30 | 0.476 | 0.434 | 0.454 | - | 0.670 |
| <30 | 0.216 | 0.390 | 0.278 | 0.335 | 0.685 |

Macro-F1: 0.460. Accuracy: 0.526.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,255 | 11,905 | 7,195 |
| >30 | 10,772 | 13,897 | 7,320 |
| <30 | 2,840 | 3,410 | 3,995 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is lower than with counted evidence on every fold (average -0.0028, smallest -0.0004).
- **Reason: Rejected.** Trust per pair closes only a third of the gap; confirmed instead: the penalty silences rare combinations, which counting keeps.

### Explanation
ROC-AUC of `<30` minus the compared model: -0.0026, -0.0016, -0.0067, -0.0004, -0.0025. There is no clear difference in urgency (0.480 against 0.479, folds disagree). Fitted combinations still gain +0.0085 over no pairs on average, on every fold, which is 75% of what counting gains. **So a logistic regression can learn most of this evidence once it is given the combinations.**

The checks below use counted evidence refitted inside this script with caution 10 and penalty 0.001. Against it the gap is 0.0025 (0.0021, 0.0016, 0.0061, 0.0004, 0.0023). The criteria for reasons 2 to 4 were written before their first run.

- **Reason 1, one common penalty cannot tell informative pairs of columns from noisy ones:** rejected as the main reason.
  Test: multiply the combinations of each pair by the weight naive Bayes gives that pair, or by the same strengths dealt at random.
  Result: learned trust +0.0009 (+0.0008, +0.0000, +0.0015, +0.0007, +0.0014), 32% of the gap to the compared model, short of the required half. Random strengths -0.0031, lower on all folds, so the trust does carry real information.
- **Reason 2, the penalty silences rare combinations, which counting keeps:** confirmed.
  Test: remove combinations with under 100 training rows (3.8% of the entries) from both models. Rejected unless the gap falls by at least half.
  Result: the gap falls from 0.0025 to 0.0007, by about 70% (+0.0005, +0.0007, +0.0030, -0.0016, +0.0010). Counting loses 0.0022 without them, this model only 0.0004. With only rare combinations, counting gains +0.0031 over no pairs and fitting +0.0010; counting is ahead on every fold.
- **Reason 3, fitting all combinations together is worse than estimating them separately:** passed its test, but the result shows it is mostly about how strongly they are shrunk.
  Test: fit each combination alone on its own rows, or all together, and then learn one weight per pair in both cases. Rejected unless separate beats together by half of the gap.
  Result: separate, with its pull chosen on training rows, beats together by +0.0058 (all folds) and equals counting (+0.0001, folds disagree). At the *same* penalty as this model the two are equal (-0.0002, folds disagree). The advantage comes from the much weaker pull chosen for separate fitting (0.00003 to 0.0001 against 0.003 to 0.01). Without a weight per pair, simply added, separately fitted combinations fail completely (0.554).
- **Reason 4, one weight shared by the three classes is a helpful restriction:** rejected.
  Test: counted evidence with three weights per pair. Rejected unless it loses at least half of the gap.
  Result: it loses 0.0004 (-0.0008, -0.0001, -0.0007, +0.0001, -0.0004), 16% of the gap.
- **Part of the gap comes from choosing the penalty by urgency** (seen afterwards, not planned): with 0.003 on every fold, the value inner ROC-AUC would have chosen, the gap to the compared model halves to -0.0014, still lower on all folds.
- **The penalty trades silence against noise:** ROC-AUC of `<30` is 0.6840, 0.6860, 0.6853, 0.6804, 0.6723 from the strongest to the weakest penalty.
- **Fitting is not worse for everything:** for NO this model ranks better than the refitted counted evidence on all folds (+0.0032 on average).
- **Do counting and fitting hold different things?** Fitted combinations on top of counted evidence, at penalty 0.01, rank `<30` better than counted evidence alone on all folds (average +0.0016). This penalty was read from validation folds, so it is an idea and not a result.
- **Corrected:** the checks were run twice, because in the first version combinations were fitted on column evidence that contained the classes they were tested on.

### Verified
Not needed

### Ideas this raises
- Join this model with the partners, to see whether counted evidence is needed at all.
- Counted evidence plus strongly penalised fitted combinations as an experiment of its own.

## logistic_regression_for_next_step_of_care_and_logistic_regression_for_relapse__all_columns_one_hot_and_scaled__cross_entropy_of_the_two_hidden_routes_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_next_step_of_care_and_logistic_regression_for_relapse__all_columns_one_hot_and_scaled__cross_entropy_of_the_two_hidden_routes_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, maximum likelihood, cut-offs), 5 (model selection)
**Compared with:**
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Two routes back to hospital
**Researcher was in:** FOCUS
**Motivated by:** `share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes`: without a penalty the constant share q still falls to 0. When a relapse comes sooner the higher its risk, the clock c is well determined (0.148 to 0.153 in 5 folds, the same from 5 starts), and the number of diagnoses then reverses between destinations without products, as the idea promised. The effect of earlier inpatient visits is not reproduced. This is the best form of the idea, so it gets the real test before the main alternative, that destinations weaken effects.

### Hypothesis
- What we expect: ROC-AUC of `<30` rises by less than 0.002 over the model with two separate questions on every fold, which is under a third of the 0.006 that corrections per destination gain.
- Why we expect it: mixing two routes can reverse an effect only where the planned route is large and the column points opposite ways on the two routes. That holds for the number of diagnoses. (1) Earlier inpatient visits differ in another way: their effect on whether and on when both fade after a transfer, which mixing cannot produce. (2) This fading is a larger part of what corrections per destination repair than the number of diagnoses.
- What result would prove it wrong: a rise of 0.002 or more on any fold. Reason 1 is wrong if the slopes of earlier inpatient visits per destination are reproduced better than by two separate questions, or if those of the number of diagnoses are not. Reason 2 is wrong if corrections per destination for the number of diagnoses alone lower the log loss as much as corrections for the three counts of earlier visits alone.

### Setup
- Input features: all columns. Numbers are standardised, text and codes are one-hot encoded. `?` is a category of its own, and values seen under 50 times are merged. No products.
- Model: two hidden routes, each a logistic regression on the same columns.
  - a = chance of a next step of care, always early. r = chance of a relapse.
  - The relapse is a rate, and a share c of the follow-up ("clock") passes in 30 days.
  - P(NO) = (1-a)(1-r). P(>30) = (1-a)((1-r)^c - (1-r)). P(<30) = 1 - (1-a)(1-r)^c.
- Training choices: maximum likelihood by gradient descent with curvature (L-BFGS), because the lectures teach EM only for Gaussian mixtures. One L2 penalty per route; bias terms are not penalised. c is held at fixed values and chosen by inner validation, because the penalised likelihood pushes it to 0.
- Rows used: all. The run took 32 minutes, slightly above the limit of 30.

### Model selection
- What was being chosen: C of the planned route, C of relapse, the clock c, and the class factors.
- Values tried: C of the planned route 0.03, 0.1, 0.3 with c 0 (no early relapse), 0.05, 0.1, 0.15, at C of relapse 0.1. Then C of relapse 0.03 and 0.3 at the winner.
- How the winner was picked: urgency score on 3 inner splits. The ranges were set after seeing held-out log loss in the exploration, so they are slightly favourable to this model.
- Winner in each of the 5 folds (C planned, C relapse, c): (0.1, 0.1, 0.05), (0.1, 0.03, 0.1), (0.03, 0.03, 0.1), (0.1, 0.03, 0.1), (0.03, 0.03, 0.1). C of relapse is at the lower edge in 4 folds and C of the planned route in 2. The range was not widened.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.474 | 0.481 | 0.478 | 0.467 | 0.474 | 0.473 |
| Urgency score, training | 0.488 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.001 | -0.002 | -0.003 | -0.000 | +0.001 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.006 | -0.004 | -0.006 | -0.001 | -0.003 |
| ROC-AUC <30, validation | 0.676 | 0.686 | 0.685 | 0.657 | 0.675 | 0.679 |
| ROC-AUC <30, training | 0.692 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | -0.001 | -0.005 | +0.000 | +0.001 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.007 | -0.008 | -0.006 | -0.012 | -0.003 | -0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.686 | 0.610 | 0.646 | - | 0.701 |
| >30 | 0.470 | 0.438 | 0.454 | - | 0.663 |
| <30 | 0.213 | 0.373 | 0.271 | 0.324 | 0.676 |

Macro-F1: 0.457. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,095 | 12,283 | 6,977 |
| >30 | 10,853 | 14,018 | 7,118 |
| <30 | 2,914 | 3,509 | 3,822 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` changed by -0.005 to +0.001, never reaching +0.002.
- **Reason: Partly confirmed.** Mixing cannot make the effect of earlier visits on whether fade; for when it can, as the verifier showed.

### Explanation
- Reason 1: mixing can bend the effect of the number of diagnoses, but not the fading effect of earlier inpatient visits.
  Test: distance between the slopes in the data and those the model implies, per destination, in squared standard errors (smaller is better).
  Result: confirmed.

  | Column | Question | Two routes | Two separate questions |
  |---|---|---|---|
  | Earlier inpatient visits | whether | 141.2 | 128.4 |
  | Earlier inpatient visits | when | 38.4 | 25.5 |
  | Number of diagnoses | whether | 35.2 | 40.5 |
  | Number of diagnoses | when | 15.4 | 21.3 |

  The help is small. After rehabilitation the real slope of the number of diagnoses for when is -0.20; the model gives -0.07.
- Reason 2: fading effects of earlier visits are a larger part of what corrections repair.
  Test: two separate questions with corrections per destination for only some columns; change in log loss.
  Result: confirmed. Three counts of earlier visits lower it from 0.87047 to 0.86940, the number of diagnoses alone to 0.86998. No group dominates: payer and specialty reach 0.86956, the three diagnosis codes 0.86971, admission type and source 0.86987, age 0.86992.
- Does letting relapses be early matter? Yes. With the same penalties and c = 0, log loss is 0.87180 against 0.87098, and ROC-AUC of `<30` is 0.6736 against 0.6764. That only brings the model back to the level of two separate questions (0.87038 and 0.6778).
- Is the clock determined? Not here. Left free, it falls to about 0 from 3 starts in every fold, although c above 0 predicts better. In the exploration without a penalty it was well determined.
- Against corrections per destination, ROC-AUC of `<30` is lower on every fold (average -0.0071).

### Verified
**Does not hold** as a reason to give up the idea. The numbers above are right, but they are about this form of the mixture only.
- Scripts: `verifications/two_hidden_routes_give_no_gain__by_wider_penalties_and_labels_simulated_from_two_routes.py`, `verifications/two_hidden_routes_give_no_gain__by_a_mixture_that_contains_two_separate_questions.py`, `verifications/two_hidden_routes_give_no_gain__by_controls_for_the_freed_planned_route_and_nested_selection.py`.
- This form really gains nothing: with C of relapse from 0.003 to 1 and the usual penalty, ROC-AUC of `<30` stays below two separate questions on average (-0.0007 at best). The edge of the range was not the cause, and likelihood and gradient are correct.
- Why it failed: one clock forces the early share of relapses to follow from their risk. A mixture in which early relapse has its own weights contains two separate questions as a special case.
- With the usual penalty and start its planned route falls to 0, a poor local optimum: started from the solution of the freed route, the training loss is lower on every fold (0.8662 against 0.8684 on fold 1).
- With numbers and destination nearly unpenalised in the route, ROC-AUC of `<30` rises by 0.0070 (0.0053 to 0.0092). The same freedom without a route gives 0.0014, and a route that is always late -0.0003.
- Added to the product of two chances, with C chosen on inner splits, it gives +0.0054 (0.0043 to 0.0066). Urgency rises from 0.4785 to 0.4818, but on 4 of 5 folds: no clear difference.
- It reproduces 0.51 of how effects on when differ from home, against 0.10 for two separate questions, but only 0.42 against 0.35 for whether.
- Uncertain: whether the route is planned care. Its average chance is 0.002 at home and 0.23 after rehabilitation, so a plain extra chance per destination may do as well. C of the route was at its upper edge in all folds.

### Ideas this raises
- A hidden part that lowers returning instead of making it early (tested below).
- The clock (higher risk means sooner) combined with a better model of whether patients return.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, cut-offs), 5 (model selection)
**Compared with:**
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Two routes back to hospital
**Researcher was in:** BROAD
**Motivated by:** `share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes`: mixing two routes reproduces the reversed effect of the number of diagnoses but not that of earlier inpatient visits. In the slopes by destination most columns do not reverse, they fade together: for whether, from home to nursing facility, earlier inpatient visits 0.51 to 0.28, emergency visits 0.21 to 0.05, number of diagnoses 0.13 to 0.02. One number per destination could say this. Other hidden routes were the alternative, but nothing in the slopes pointed to them.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the same two questions without strengths.
- Why we expect it: (1) after a transfer all effects fade by about the same factor, because where the patient goes takes over from what the patient was like, so a single strength per destination and question describes the change. (2) This, and not effects that truly reverse, is most of what hundreds of corrections per destination learn.
- What result would prove it wrong: ROC-AUC of `<30` equal or lower on any fold. Reason 1 is wrong if the strength for nursing facility or rehabilitation is not below 1 (home = 1) in every fold for whether, or if strengths for shuffled destinations gain half as much or more. Reason 2 is wrong if the strengths give less than half of the log loss that corrections chosen for each question gain, on average over the folds.

### Setup
- Input features: all columns, prepared as in the two-question model (numbers standardised, text one-hot, `?` a category, values under 50 rows merged).
- Model: two logistic regressions, whether and then when. log-odds = level of the destination + strength of the destination x (shared weights x columns). Strength is 1 at home and free for the 5 other kinds of destination, in each question.
- Training choices: weights, levels and strengths are fitted together by L-BFGS. The L2 penalty counts the effects patients really get (strength x weight, averaged over patients). A very weak penalty pulls strengths to 1 and levels to 0, so that small groups give finite answers.
- Rows used: all.
- **Repeated run:** the first run penalised the weights alone, which could be avoided with small weights and large strengths; even shuffled destinations got strengths of 2 to 3 for when. The penalty was corrected and the run repeated. The hypothesis was not changed. The first run had urgency 0.4738 and ROC-AUC of `<30` 0.6738, and is replaced.

### Model selection
- What was being chosen: C for each question and the class factors.
- Values tried: whether 0.01, 0.03, 0.1, 0.3; when 0.003, 0.01, 0.03, 0.1.
- How the winner was picked: urgency score on 3 inner splits.
- Winner in each of the 5 folds (whether, when): (0.03, 0.003), (0.03, 0.03), (0.03, 0.03), (0.03, 0.01), (0.03, 0.03). Fold 1 is at the lower edge for when; the range was not widened.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.480 | 0.480 | 0.470 | 0.471 | 0.473 |
| Urgency score, training | 0.487 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.001 | -0.000 | +0.001 | -0.003 | +0.001 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.005 | -0.012 | +0.001 | -0.002 | -0.006 | -0.004 |
| ROC-AUC <30, validation | 0.679 | 0.687 | 0.690 | 0.664 | 0.676 | 0.680 |
| ROC-AUC <30, training | 0.694 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.003 | +0.002 | +0.001 | +0.002 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.006 | -0.011 | -0.000 | -0.007 | -0.005 | -0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.613 | 0.648 | - | 0.703 |
| >30 | 0.472 | 0.424 | 0.447 | - | 0.664 |
| <30 | 0.209 | 0.385 | 0.271 | 0.330 | 0.679 |

Macro-F1: 0.455. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,239 | 11,798 | 7,318 |
| >30 | 10,811 | 13,564 | 7,614 |
| <30 | 2,934 | 3,364 | 3,947 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rose on 4 folds, by 0.0015 on average over all five, and fell by 0.0006 on fold 1.
- **Reason: Partly confirmed.** Effects on whether fade after transfers, but not by one common factor, and fading gives only 29% of the corrections' gain.

### Explanation
- Reason 1: effects fade after a transfer.
  Test: strengths in every fold, and strengths for shuffled destinations.
  Result: its stated test passed for whether. Nursing facility 0.58 to 0.67, rehabilitation 0.45 to 0.55, home with care 0.78 to 0.84, other hospital 0.76 to 0.80. Shuffled destinations gain nothing (log loss 0.87100 against 0.87011 without strengths at the same penalties). For when, only the nursing facility is steady (0.48 to 0.61); rehabilitation runs from 0.09 to 1.24.
- "By about the same factor": rejected. With one strength per group of columns, only some effects on whether fade:

  | Destination | Earlier visits | Diagnoses | Way of recording | All others |
  |---|---|---|---|---|
  | Nursing facility | 0.55 | 0.49 | 0.85 | 1.03 |
  | Rehabilitation | 0.41 | 0.27 | 0.93 | 0.88 |

  So signs of illness fade, and the way of recording hardly does. For when after a nursing facility, the way of recording becomes stronger (2.05).
- Reason 2: fading is most of what corrections learn.
  Test: share of the log-loss gain.
  Result: rejected. Log loss is 0.87038 without corrections, 0.86898 with strengths and 0.86556 with corrections: 29% of the gain. Four strengths per destination reach 0.86824, or 44%.
- **Fold 1:** its strong penalty for when (C = 0.003) is a likely cause of the fall. At the same penalties without strengths, fold 1 is 0.0009 below the comparison model, so the strengths themselves did not cause the fall. Subtracting the saved differences, strengths help on all 5 folds at equal penalties. That is evidence for the reason, not a result.

### Verified
Not needed.

### Ideas this raises
- Something specific to illness must cancel its effect after a transfer, such as a chance of never being seen again (tested below).
- For when after transfers, strengthen only the way of recording.

## logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, maximum likelihood, cut-offs), 5 (model selection), 9 (several starts for a likelihood that is not convex)
**Compared with:**
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Two routes back to hospital
**Researcher was in:** FOCUS
**Motivated by:** `hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died`: writing the chance of returning as a product of two logistic regressions beat hundreds of corrections per destination on whether patients return (log loss 0.6295 against 0.6321) and reproduced 77 to 92% of the fading effects of age, number of diagnoses and earlier inpatient visits. That was only half of the task. This turns it into a model of the three classes, which mattered more than a better model of when patients return.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the model with two separate questions, which differs only in this product.
- Why we expect it: a patient is only recorded as returning if he is ill again AND can still come back to these hospitals. (1) Signs of grave illness and old age raise the first and lower the second. One logistic regression must add them up to one weight; a product keeps them apart, and the weight a patient really gets then depends on how much of the second is left. (2) It is this AND that matters, not just having twice as many weights.
- What result would prove it wrong: ROC-AUC of `<30` equal or lower on any fold. Reason 1 is wrong if age and number of diagnoses do not have opposite signs in the two parts on every fold. Reason 2 is wrong if two parts joined by OR, with the same number of weights, gain half as much log loss or more.

### Setup
- Input features: all columns, prepared as in the two-question model (numbers standardised, text one-hot, `?` a category, values under 50 rows merged). No products of columns.
- Model: P(return) = sigmoid(e1) x sigmoid(e2), with e1 and e2 linear in the same columns. A separate logistic regression, trained on returning patients, gives the early share.
- Training choices: maximum likelihood by L-BFGS with one L2 penalty for both parts. Small random starting weights break the tie between the parts. The parts are interchangeable in the likelihood; the one that age lowers more is called "staying within reach".
- Rows used: all.

### Model selection
- What was being chosen: C for whether, C for when, and the class factors.
- Values tried: 0.003, 0.01, 0.03, 0.1 for each.
- How the winner was picked: urgency score on 3 inner splits.
- Winner in each of the 5 folds (whether, when): (0.1, 0.1), (0.03, 0.03), (0.03, 0.01), (0.1, 0.01), (0.1, 0.03). C for whether is at the upper edge in 3 folds and C for when in fold 1. The range was not widened. In the exploration C = 0.3 had worse held-out log loss for whether than 0.1 (0.6317 against 0.6299).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.483 | 0.485 | 0.474 | 0.474 | 0.477 |
| Urgency score, training | 0.493 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.004 | +0.005 | -0.001 | +0.005 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.008 | +0.005 | +0.002 | -0.003 | -0.001 |
| ROC-AUC <30, validation | 0.681 | 0.688 | 0.690 | 0.666 | 0.679 | 0.682 |
| ROC-AUC <30, training | 0.699 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.001 | +0.003 | +0.004 | +0.004 | +0.004 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.010 | -0.000 | -0.005 | -0.003 | -0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.605 | 0.646 | - | 0.707 |
| >30 | 0.471 | 0.444 | 0.457 | - | 0.667 |
| <30 | 0.214 | 0.387 | 0.275 | 0.333 | 0.681 |

Macro-F1: 0.459. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,840 | 12,445 | 7,070 |
| >30 | 10,323 | 14,189 | 7,477 |
| <30 | 2,811 | 3,473 | 3,961 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, by 0.0007 to 0.0041, 0.0032 on average.
- **Reason: Partly confirmed.** The AND is essential; that it works by separating age and illness passed only a weak test.

### Explanation
- Reason 2: the AND matters, not the number of weights.
  Test: the same two parts joined by OR.
  Result: confirmed. Log loss is 0.86520 with AND, 0.87030 with OR, 0.87038 for two separate questions and 0.87005 for one part at the same penalties. OR gains almost nothing.
- Reason 1: age and illness raise relapse and lower staying within reach.
  Test: signs of the weights in every fold.
  Result: the stated test passed. Number of diagnoses is -0.08 to -0.14 for reach and +0.16 to +0.20 for relapse. Ages 80 to 100 are negative for reach and positive for relapse in every fold, ages 20 to 60 the opposite.
  Limit: signs are a weak test. A second check does not support the reason: taking age out of the reach part raises log loss only to 0.86573, and taking all diagnosis columns out only to 0.86531, of a total gain of 0.0052. Other columns can stand in for them. This is why I wrote "partly confirmed" although the stated test passed.
- What the reach part needs most: the destination. Without it log loss is 0.86718, a loss of 38% of the gain. Without the way of recording it is 0.86578, without earlier visits 0.86532. Average reach is 0.79 at home and 0.60 after a nursing facility; average relapse chance is 0.57 and 0.83.
- Does it explain the changing effects? For whether, mostly: share of the differences from home reproduced is 0.71, against 0.37 for two separate questions, 0.38 for OR and 0.88 for corrections. Distance for earlier inpatient visits falls from 128.4 to 7.6 (corrections 18.1). For when, no: 0.10, against 0.53 for corrections.
- Why corrections still rank `<30` better (by 0.0044 on average, on every fold): they repair timing. Log loss of when is 0.5321 for corrections and 0.5352 here. Log loss of whether is better here, 0.6184 against 0.6202.
- Urgency is 0.0033 higher than for two separate questions but falls by 0.0005 on fold 4: no clear difference. Against corrections it is -0.0008, folds disagree: no clear difference.
- Several starts: three starts reach the same training loss in every fold.
- One network is still better on whether (log loss 0.6120), so the product is not all that networks find.

### Verified
Not needed so far. Needed if this supports the choice of the final model.

### Ideas this raises
- This product for whether, with corrections of the administrative columns per destination for when: each is the better one of the two models at its question.
- Let patients known to have died teach the reach part directly.
- The product for when too: inside `explain` it gave log loss of when 0.5348 against 0.5352, so little is expected.

## product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, maximum likelihood, cut-offs), 5 (model selection), 9 (random starting weights)
**Compared with:**
- logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Two routes back to hospital
**Researcher was in:** FOCUS
**Motivated by:** the first compared experiment: the product of two chances is the better model of whether (log loss 0.6184 against 0.6202 for corrections by destination) but explains nothing about when. Corrections are the better model of when (0.5321 against 0.5352). Using both together is the open question of the direction. It comes before asking what the hidden part is, because a part that adds nothing to the best model of when would matter less.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of both compared models.
- Why we expect it: (1) the two repairs concern separate questions, so together they keep at least 80% of the sum of what each gains alone. (2) For whether, corrections by destination are a noisy copy of the product, so they have little to add once the product is there.
- What result would prove it wrong: ROC-AUC of `<30` equal to or lower than one of the two on any fold. Reason 1 is wrong if less than 80% of the sum is kept on average. Reason 2 is wrong if adding corrections to both parts of the product lowers the log loss of whether by half or more of what they gain over one logistic regression.

### Setup
- Input features: all columns. Numbers are standardised, text and codes are one-hot. `?` is a category, and values under 50 rows are merged. The model of when also gets copies of chosen columns for each kind of destination.
- Model: P(return) = sigmoid(e1) x sigmoid(e2). A logistic regression on returning patients, with corrections by destination, gives the early share.
- Training choices: maximum likelihood by L-BFGS with an L2 penalty. The options for when are exactly those of the second compared model, so only whether differs from it. Against the first compared model two things differ: the corrections, and choosing each question by its own log loss instead of jointly by urgency. The check "product, when uncorrected" in `explain` is chosen the same way as this model.
- Rows used: all; the model of when uses returning patients.
- **Repeated run:** the first run showed a surprise (whether is answered better, but `<30` is not ranked better). Two checks were added to `explain` and the experiment was run again. Nothing else changed.

### Model selection
- What was being chosen: C of the product; corrected columns, their freedom and C for when; class factors.
- Values tried: C of the product 0.01, 0.03, 0.1, 0.3 (0.1 was at the edge before). For when: none, administrative, all others or everything, with freedom 0.1, 0.3, 1, 3 and C 0.01, 0.03.
- How the winner was picked: inner log loss of each question on 3 splits; factors by inner urgency.
- Winner in each of the 5 folds: C of the product 0.1 on all folds, now inside the range. When: administrative columns with freedom 3 on folds 1, 3, 4 and 5, everything with freedom 0.3 on fold 2, always C 0.03. Factors for `>30`: 1.49, 1.53, 1.42, 1.49, 1.45. Factors for `<30`: 4.37, 4.37, 3.96, 4.16, 4.16.
- C 0.03 for when and freedom 3 are at the edge of the inherited grid. That grid was kept so that only one thing changes.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.491 | 0.482 | 0.471 | 0.476 | 0.477 |
| Urgency score, training | 0.500 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.007 | -0.002 | -0.003 | +0.002 | -0.000 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.003 | -0.001 | -0.001 | -0.001 |
| ROC-AUC <30, validation | 0.686 | 0.697 | 0.692 | 0.670 | 0.683 | 0.687 |
| ROC-AUC <30, training | 0.709 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.009 | +0.002 | +0.004 | +0.004 | +0.005 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_chosen_for_each_question__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.002 | -0.001 | +0.001 | -0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.618 | 0.652 | - | 0.707 |
| >30 | 0.473 | 0.448 | 0.460 | - | 0.668 |
| <30 | 0.223 | 0.370 | 0.278 | 0.327 | 0.686 |

Macro-F1: 0.463. Accuracy: 0.531.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,517 | 12,424 | 6,414 |
| >30 | 10,869 | 14,319 | 6,801 |
| <30 | 2,916 | 3,534 | 3,795 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` beats the product alone on all folds, but corrections for both questions on only 2 of 5.
- **Reason: Confirmed.** The two gains add up to 92% of their sum, and corrections add little to the product on whether.

### Explanation
- Differences in ROC-AUC of `<30`: against the product alone +0.0086, +0.0019, +0.0041, +0.0040, +0.0047. Against corrections for both -0.0010, +0.0016, -0.0006, +0.0014, -0.0001 (average +0.0003). Urgency: no clear difference from either (+0.0009 and +0.0001 on average, folds disagree).
- Reason 1: the repairs do not compete.
  Test: each repair alone, both and neither, all chosen the same way.
  Result: confirmed. ROC-AUC of `<30` is 0.6777 with neither, 0.6815 with the product, 0.6825 with corrections for when and 0.6856 with both. The gains are 0.0038, 0.0048 and 0.0079, so 92% of the sum is kept.
- Reason 2: corrections have little to add to the product on whether.
  Test: add corrections of every column to both parts.
  Result: confirmed by the stated limit. Log loss of whether falls from 0.62326 to 0.62020 when corrections are added to one logistic regression, but only from 0.61807 to 0.61731 when they are added to the product. That is 25% of their gain, or 34% with a stronger penalty (0.61703). It is a small addition, not zero.
- **Surprise: whether is answered better than by corrections (0.6181 against 0.6202, better on every fold), so why is `<30` not ranked better?**
  - Where the gain lands: mostly on patients who return late. ROC-AUC of `>30` against NO rises from 0.7000 to 0.7026, `<30` against NO only from 0.7431 to 0.7441. `<30` against `>30` cannot change, because both use the same model of when.
  - **It loses after transfers what it gains at home:** rejected as the main reason. Inside destinations the pattern exists: at home 0.6739 against 0.6728, after rehabilitation 0.6240 against 0.6365, at another hospital 0.6908 against 0.6975. But using the product at home and corrections elsewhere gives 0.6858 against 0.6856 for the product everywhere, and it is better on only 2 of 5 folds.
  - **It lacks how the way of recording changes by destination:** rejected. At C a third of the chosen one, correcting only administrative columns in the product raises ROC-AUC of `<30` from 0.6853 to 0.6859. Correcting only all other columns (illness, treatment, history, patient) raises it to 0.6864, and everything to 0.6866. What the product misses is more in the signs of illness.
- Overfitting: training urgency is 0.500 against 0.479 in validation, and training ROC-AUC of `<30` is 0.706 to 0.712 per fold.
- Margin: the accuracy difference to corrections for both (0.531 against 0.533) is far below the margin of 0.014.

### Verified
Not needed.

### Ideas this raises
- Correct both parts of the product as an experiment of its own. In `explain` this ranked `<30` above corrections for both on every fold (+0.0004 to +0.0030), but above this model on only 4 of 5.

## product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_and_relapse_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_and_relapse_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 9
**Compared with:** product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Two routes back to hospital
**Researcher was in:** FOCUS
**Motivated by:** `chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups`: among returning patients, the hidden chance of relapse says something about when that the model of when without corrections did not know. A higher chance goes with an earlier return at home (slope 0.098, error 0.018) and a later one after a nursing facility (-0.085, error 0.030), rehabilitation (-0.340, error 0.077) and another hospital (-0.197, error 0.056). Staying within reach says nothing about when. This is the first link from the product to when. It mattered more than correcting the product again, which would only refine whether.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the same model without the relapse numbers.
- Why we expect it: (1) relapse is a clock: at home, the more likely it is, the sooner it comes. After a transfer early returns are often steps of care, so the same illness points to a late return. One number per destination can say this, while separate corrections of every sign of illness are too noisy. (2) It is relapse, separated from staying within reach, that carries this, not any score for returning.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if the weight at home is not above those of nursing facility and rehabilitation on every fold, or if one weight for all destinations gains half as much log loss of when or more. Reason 2 is wrong if the log-odds of returning from one logistic regression gain as much as relapse does.

### Setup
- Input features: as in the compared experiment, plus 6 numbers for when: the standardised log-odds of the relapse part, one per kind of destination.
- Model: the compared model is trained first with its own choices, then only its model of when is trained again with the 6 numbers. Whether is identical.
- Training choices: the numbers of training patients come from products that never saw them (3 inner splits), otherwise they would look too reliable.
- Rows used: all; the model of when uses returning patients.

### Model selection
- What was being chosen: how much weaker the penalty on the 6 numbers is, and the class factors. Everything else is chosen as in the compared experiment, with the same winners.
- Values tried: 1, 10, 100.
- How the winner was picked: inner log loss of when, 3 splits; factors by inner urgency.
- Winner in each of the 5 folds: 1 on all folds. This is the lower edge, but the three values differ by at most 0.00005. Factors for `>30`: 1.49, 1.53, 1.45, 1.45, 1.45. Factors for `<30`: 4.48, 4.37, 3.96, 4.06, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.489 | 0.482 | 0.472 | 0.475 | 0.478 |
| Urgency score, training | 0.500 | - | - | - | - | - |
| Urgency score minus `product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.002 | -0.000 | +0.001 | -0.001 | +0.002 |
| ROC-AUC <30, validation | 0.686 | 0.696 | 0.692 | 0.670 | 0.684 | 0.688 |
| ROC-AUC <30, training | 0.709 | - | - | - | - | - |
| ROC-AUC <30 minus `product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.001 | +0.000 | -0.000 | +0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.615 | 0.650 | - | 0.707 |
| >30 | 0.474 | 0.444 | 0.458 | - | 0.669 |
| <30 | 0.220 | 0.377 | 0.277 | 0.329 | 0.686 |

Macro-F1: 0.462. Accuracy: 0.529.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,377 | 12,297 | 6,681 |
| >30 | 10,785 | 14,210 | 6,994 |
| <30 | 2,890 | 3,491 | 3,864 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` changed by -0.0009 to +0.0011 and rose on 3 of 5 folds.
- **Reason: Partly confirmed.** Relapse improves timing on every fold and works by destination; a reversed effect appears only after rehabilitation.

### Explanation
- Urgency: no clear difference (-0.00004 on average, folds disagree).
- Reason 1: relapse is a clock whose meaning depends on the destination.
  Test: weights per destination; one shared weight.
  Result: both stated tests passed. Weights per standard deviation over the folds:

  | Destination | Weights |
  |---|---|
  | Home | 0.13 to 0.18 |
  | Home with care | 0.08 to 0.17 |
  | Nursing facility | -0.07 to +0.07 |
  | Rehabilitation | -0.26 to -0.15 |
  | Other hospital | -0.13 to -0.01 |

  Log loss of when falls on every fold, from 0.53207 to 0.53146 on average. One shared weight reaches only 0.53197, about a sixth of the gain.
  Limit: after a nursing facility the effect disappears rather than reverses. That early returns there are steps of care was not tested.
- Reason 2: it is relapse, not any score for returning.
  Test: the log-odds of returning from one logistic regression, or reach, used in the same way.
  Result: confirmed on average, but not strongly. Returning reaches 0.53172, a bit more than half of the gain, and is better than relapse on fold 2. Reach reaches 0.53197. Relapse and reach together reach 0.53128.
- **Why does better timing not rank `<30` better?** The gain is small and touches only one of the two comparisons behind this score. ROC-AUC of `<30` against `>30` rises from 0.6275 to 0.6285, but `<30` against NO stays at 0.7441. For scale, corrections by destination lower log loss of when by 0.0028, more than four times as much.
- **Numbers of new patients differ from the training ones:** rejected. Average and spread of relapse are 0.85 to 0.93 and 1.52 to 1.58 in training, and 0.87 to 0.91 and 1.54 to 1.58 in validation.

### Verified
Not needed.

### Ideas this raises
- None worth a test on its own: the part of timing that a clock explains is now measured, and it is small.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination_divided_by_root_of_rows_behind_them__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination_divided_by_root_of_rows_behind_them__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties, feature maps), 3 (logistic regression, cut-offs), 4 (naive Bayes), 5 (model selection)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the pairs of naive Bayes know
**Researcher was in:** FOCUS
**Motivated by:** the experiment with undivided combinations: without combinations of under 100 rows its gap to counted evidence falls from 0.0025 to about 0.0008 (0.0007 in the final run). Counting and fitting give equally good evidence when each combination is shrunk only a little and one weight is learned per pair. Joined with the other models, such evidence keeps 82% of the gain of counting, combinations fitted together 32%. So the penalty seems to be in the wrong place, and moving it is a direct test. Letting the weight of a pair differ in nursing homes was the alternative, but it repairs one destination only.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than with undivided combinations on every fold.
- Why we expect it: a common L2 penalty shrinks a combination more the fewer rows it has, so it silences rare combinations, where much of the evidence for `<30` lies. Naive Bayes shrinks all combinations of a pair by one factor. Dividing each combination by the root of its rows (plus 30) makes the penalty do nearly the same.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if, without combinations of under 100 rows, dividing still gains more than half as much as with them.

### Setup
- Input features: evidence of each column, plus one column per combination of a value with the destination, as in the compared model. Each combination column is divided by the root of (its training rows + 30), then all are rescaled so that the average square over all entries is 1. 30 is the caution of the counted model (10 rows) over three classes.
- Model: multinomial logistic regression, one weight per column of evidence, three per combination.
- Training choices: as in the compared model (L-BFGS, L2 penalty on the combinations). Only the division, and the penalty range that suits it, differ.
- Rows used: all
- Time: 28 minutes on the laptop, with the added checks.

### Model selection
- What was being chosen: penalty on the combinations, then factors for `>30` and `<30`.
- Values tried: 0.1, 0.03, 0.01, 0.003, 0.001.
- How the winner was picked: average urgency on 3 inner splits, dividing by class shares; factors by urgency of the pooled inner predictions.
- Winner in each of the 5 folds: 0.01 in all, inside the range; inner ROC-AUC of `<30` agrees. Factors for `>30`: 1.53, 1.49, 1.53, 1.53, 1.57; for `<30`: 4.37, 4.48, 4.37, 4.60, 4.83. All fits converged.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.492 | 0.482 | 0.472 | 0.474 | 0.475 |
| Urgency score, training | 0.513 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.003 | -0.000 | +0.000 | +0.000 | +0.000 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.001 | +0.000 | -0.000 | +0.003 | -0.002 |
| ROC-AUC <30, validation | 0.685 | 0.698 | 0.693 | 0.669 | 0.680 | 0.684 |
| ROC-AUC <30, training | 0.720 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_plus_one_hot_combinations_of_values_with_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.000 | +0.002 | +0.001 | -0.002 | +0.001 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.003 | +0.000 | -0.006 | -0.002 | -0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.611 | 0.648 | - | 0.706 |
| >30 | 0.474 | 0.431 | 0.451 | - | 0.668 |
| <30 | 0.216 | 0.395 | 0.278 | 0.338 | 0.685 |

Macro-F1: 0.459. Accuracy: 0.524.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,147 | 11,936 | 7,272 |
| >30 | 10,713 | 13,783 | 7,493 |
| <30 | 2,817 | 3,384 | 4,044 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` changes by +0.0003 on average, and the folds disagree.
- **Reason: Partly confirmed.** Dividing does act only through rare combinations, but equal shrinking is not what makes counting better; trust per pair matters more.

### Explanation
ROC-AUC of `<30` minus the undivided model: -0.0000, +0.0017, +0.0009, -0.0018, +0.0007. NO is ranked slightly worse (-0.0015 on average, lower on 4 folds). Urgency -0.0005, folds disagree. Counted evidence stays ahead by 0.0025 on average (4 of 5 folds).

- Reason 1: dividing frees the rare combinations.
  Test: divided against undivided at the same penalty (0.01), with all combinations, without the rare ones, and with only them.
  Result: +0.0009, -0.0004 and +0.0030 (the last on all folds). Without the rare ones nothing is gained, so this part passed.
  But the advantage disappears when the undivided model gets its best penalty (0.003): 0.6860 against 0.6849 for the best divided one. With only rare combinations the best values are 0.6793 and 0.6797. **A weaker common penalty frees the rare combinations as well as dividing does.**
- Reason 2, added after the first run: rare combinations help only in pairs that can be trusted, so dividing alone also frees noise.
  Test: divide, and also multiply by the trust naive Bayes has in the pair. Rejected unless this closes half of the gap to counting, beats random strengths on every fold, and beats trust without dividing.
  Result: the gap to the best undivided model is 0.0011 (0.6871 against 0.6860). Dividing with trust gives 0.6870, so it closes about 90%, and at the same penalty it beats random strengths on all folds (0.6829). Trust without dividing already gives 0.6867, so dividing adds only +0.0003, with folds disagreeing. **Trust per pair is confirmed; that it needs the division is not.**
- Reason 3, added after the first run: only separate fitting makes light shrinking possible.
  Test: fit all combinations together under a weak penalty, then learn one weight per pair. Rejected unless this stays behind separate fitting by half of the gap.
  Result: 0.6855 at penalty 0.001 and 0.6862 at 0.0001, against 0.6872 for separate fitting (from the compared experiment's `explain`), lower on all folds. Passed, but the difference is only 0.001. The same weak joint fit *without* a weight per pair gives 0.6723, so **the weight per pair is by far the larger part (+0.014).**
- The best penalties in these comparisons were read from validation folds, for every variant alike. They explain and are not results.
- Link to the method: an L2 penalty treats every weight as equally likely to be large. Here that is wrong between pairs of columns, more than between rare and common combinations.

### Verified
Not needed

### Ideas this raises
- Joint fit with a strength per pair learned from the data (trust), penalty chosen for ranking: 0.6867 to 0.6870 inside `explain`.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__corrections_by_destination_administrative_products_and_evidence_of_pairs_with_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__corrections_by_destination_administrative_products_and_evidence_of_pairs_with_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties, feature maps), 3 (logistic regression, cut-offs), 4 (naive Bayes counts), 5 (model selection), 7 (as in the compared model's script)
**Compared with:** logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** What the pairs of naive Bayes know
**Researcher was in:** FOCUS
**Motivated by:** `evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting`: lightly shrunk evidence with one weight per pair is what helps, counted or fitted. The two questions model has corrections by destination, but gives each its own weight under one common penalty. In `naive_bayes_then_multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_evidence_of_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, networks that received such evidence still needed naive Bayes for half of its gain, perhaps because they give it 600 x 256 weights. A model with one weight per pair tests this. Nursing homes were the alternative, but they are one destination only.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than without the evidence on every fold.
- Why we expect it: the model lacks only the form of this knowledge: one number per pair, whose reliability is learned from all its combinations together. Its corrections must learn each combination from its own rows under one common penalty.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if one-hot combinations of the same pairs reach three quarters of the gain, or if joining the model with naive Bayes still gains a quarter or more of what it gains without the evidence.

### Setup
- Input features: everything the compared model uses (columns one-hot and scaled, corrections by kind of destination, products of administrative columns after a transfer), plus one number per pair of the destination with another varying column, separately for each question. The number is log((seen + 10) / (expected if independent + 10)) for "yes" minus the same for "no". Numbers are cut into ranges of at least 2% of rows, `?` is its own category, categories under 50 rows are merged.
- Model: logistic regression for returning, then logistic regression for early return among returning patients, multiplied into three classes.
- Training choices: training patients get evidence counted without their own inner split. The evidence columns are not rescaled and share the model's L2 penalty. All settings of the compared model stay as it chose them.
- Rows used: all
- Time: 25 minutes on the PC. The file name leaves out "columns with" because a longer name exceeds the limit of the file system.

### Model selection
- What was being chosen: only the factors are new. Corrections, C and the freedom of the products are chosen exactly as in the compared model.
- Values tried: factors on a coarse and then a finer grid.
- How the winner was picked: urgency of pooled predictions on 3 inner splits.
- Winner in each of the 5 folds: factors for `>30`: 1.49, 1.53, 1.53, 1.49, 1.45; for `<30`: 4.48, 4.37, 4.37, 4.16, 4.16. The solver needed at most 189 of 3,000 steps.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.494 | 0.483 | 0.473 | 0.478 | 0.480 |
| Urgency score, training | 0.512 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.000 | +0.001 | +0.002 | +0.000 | -0.001 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.002 | +0.001 | +0.007 | +0.002 |
| ROC-AUC <30, validation | 0.688 | 0.700 | 0.693 | 0.675 | 0.685 | 0.689 |
| ROC-AUC <30, training | 0.723 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.002 | +0.004 | +0.002 | +0.002 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.000 | +0.000 | +0.002 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.613 | 0.649 | - | 0.705 |
| >30 | 0.474 | 0.447 | 0.460 | - | 0.667 |
| <30 | 0.224 | 0.383 | 0.283 | 0.335 | 0.688 |

Macro-F1: 0.464. Accuracy: 0.530.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,275 | 12,408 | 6,672 |
| >30 | 10,778 | 14,306 | 6,905 |
| <30 | 2,833 | 3,483 | 3,929 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on every fold (average +0.0021, smallest +0.0006).
- **Reason: Partly confirmed.** The form of the evidence matters, since one-hot combinations reach 28%; but naive Bayes still brings 60% of its gain.

### Explanation
ROC-AUC of `<30` minus the model without evidence: +0.0006, +0.0020, +0.0035, +0.0022, +0.0021. Urgency +0.0003, folds disagree (no clear difference); against naive Bayes with the same pairs urgency is higher on all folds (+0.0025). The same script without the evidence reproduces the compared model's averages and fold values to four decimals.

- **Where the gain is:** in the question when. With the evidence only in when, `<30` reaches 0.6881 of 0.6884; only in whether, 0.6867 (0.6863 without). Inside destinations, ROC-AUC of `<30` rises on all folds after rehabilitation (+0.0270) and another hospital or institution (+0.0194); at home +0.0010 on all folds. In nursing homes there is no clear change (-0.0004, folds disagree).
- Reason, part 1: the form matters, not only having the combinations.
  Test: the same pairs as one-hot combinations, at three penalties.
  Result: at best +0.0006 for `<30` (0.6869, penalty 0.01), 28% of the gain, below the limit of three quarters. Confirmed. For NO it is the opposite: one-hot combinations gain +0.0018 to +0.0021 and evidence nothing (-0.0002).
- Reason, part 2: with the evidence inside, naive Bayes is no longer needed.
  Test: join naive Bayes with the model with and without evidence.
  Result: it still adds +0.0022 (all folds) against +0.0037, or 60%, far above the limit of a quarter. Rejected.
- Added after the first run: is the rest about how naive Bayes sees single columns (ranges of numbers, counted values) and not about pairs?
  Test: join naive Bayes without any pair with the model with evidence. Rejected unless it gains half of the rest.
  Result: +0.0011 for `<30` (4 of 5 folds), 49%, so it just misses the limit. For when it is 81% (+0.0016 of +0.0019, all folds), for NO 77%. **About half of what naive Bayes still adds is therefore not about pairs.** Of the part that does need pairs, the model took over roughly 60%: it falls from 0.0028 to 0.0011. This split is a calculation made afterwards.
- So too many weights, suspected for the networks, cannot be the whole cause: this model has one weight per pair and question and still gains from the join.
- The best one-model ROC-AUC here (0.6884) stays below the same model without evidence joined with naive Bayes (0.6902). One model does not replace the join.

### Verified
Not needed

### Ideas this raises
- Give the two questions model numbers cut into ranges, or evidence of single columns: about half of what naive Bayes still adds comes without pairs.
- Evidence of destination pairs for when, one-hot combinations for whether: each helps the other question little.

## logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation)
**Compared with:**
- `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the plain model")
- `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the full corrections")

**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** FOCUS
**Motivated by:** In the model with the chances alone, the chances reached 0.0055 of the 0.0066 of the full corrections. In its explanation, the log-odds of the plain model with a weight for each destination gained 0.0029, and both together gained more than either. This asks whether they are two separate parts of what a destination changes, which matters more than refining the surprise.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the same model with the chances alone.
- Why we expect it: (1) a destination changes the meaning of the columns in two separate ways: it makes the usual signs of risk count more or less as a whole, and it changes what it means to look like a patient of another destination. (2) These two are nearly all a destination changes; the thousands of corrections mostly add noise, so 99 numbers do as well, and with fewer patients better.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if either part adds less than 0.001 to the other on average, or if the risk helps as much when it belongs to another patient with the same destination. Reason 2 is wrong if the full corrections add 0.002 or more to the 99 numbers, or if the lead of the 99 numbers over the corrections is not larger with a quarter of the training patients than with all.

### Setup
- Input features: all columns, one-hot (categories under 50 rows merged, `?` its own category) and scaled. Added: nine log-chances of destination and two log-odds of the plain model (`>30` and `<30` against NO), each copied once per real destination: 11 x 9 = 99 columns.
- Model: two first logistic regressions, one for the destination (from all other columns) and one for readmission. A final multinomial logistic regression gets their outputs next to the ordinary columns.
- Training choices: new numbers of training patients come from 5 inner splits (3 inside model selection), so no patient is described by a model that saw them.
- Rows used: all
- Time: 42 minutes on the PC; allowed beforehand for this run.

### Model selection
- What was being chosen: C of the final model, and class factors. C of the first models was fixed at the earlier winners, 0.3 for destination and 0.03 for readmission.
- Values tried: 0.01, 0.03, 0.1; a grid of factors.
- How the winner was picked: urgency score on 3 inner splits.
- Winner in each of the 5 folds: C 0.1, 0.03, 0.01, 0.03, 0.03. Both edges won once, and the range was not widened. Factors for `>30`: 1.53, 1.49, 1.49, 1.53, 1.53; for `<30`: 4.48, 4.48, 4.37, 4.60, 4.48.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.491 | 0.482 | 0.474 | 0.476 | 0.481 |
| Urgency score, training | 0.494 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.004 | +0.003 | +0.002 | +0.000 | +0.001 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.008 | +0.004 | +0.008 | +0.003 | +0.011 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.000 | +0.002 | +0.002 | +0.005 |
| ROC-AUC <30, validation | 0.684 | 0.694 | 0.688 | 0.671 | 0.679 | 0.687 |
| ROC-AUC <30, training | 0.702 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_of_destination_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.002 | +0.000 | +0.003 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.007 | +0.002 | +0.010 | +0.006 | +0.010 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | -0.003 | +0.002 | +0.002 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.692 | 0.601 | 0.643 | - | 0.705 |
| >30 | 0.472 | 0.442 | 0.456 | - | 0.667 |
| <30 | 0.218 | 0.401 | 0.283 | 0.343 | 0.684 |

Macro-F1: 0.461. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,646 | 12,423 | 7,286 |
| >30 | 10,430 | 14,133 | 7,426 |
| <30 | 2,754 | 3,383 | 4,108 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, by 0.0018 on average, but by only 0.00004 on fold 4.
- **Reason: Partly confirmed.** Chances and risk are separate parts; that corrections mostly add noise and lose with few patients was rejected.

### Explanation
Other scores: urgency is higher on all 5 folds than that of the plain model (+0.0067), the full corrections (+0.0026, only +0.0003 on fold 2) and the chances alone (+0.0020, only +0.0003 on fold 4). Accuracy is 0.523 against 0.525 for the chances alone. That difference is far below the margin of 0.014, so the lead over close models may be luck.

Gains are in ROC-AUC of `<30`.

Refits at the chosen C. Gains are over the same model without new columns.

| New numbers | Gain | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Chances | 0.0054 | 0.0057 | 0.0001 | 0.0087 | 0.0057 | 0.0070 |
| Risk | 0.0032 | 0.0042 | 0.0022 | 0.0036 | 0.0026 | 0.0032 |
| Chances and risk | 0.0077 | 0.0099 | 0.0018 | 0.0104 | 0.0064 | 0.0099 |
| Chances and shuffled risk | 0.0052 | 0.0043 | 0.0001 | 0.0092 | 0.0056 | 0.0067 |
| Chances, risk and surprise | 0.0076 | 0.0092 | 0.0023 | 0.0107 | 0.0062 | 0.0098 |
| Full corrections (C 0.03, freedom 0.1) | 0.0070 | 0.0090 | 0.0040 | 0.0083 | 0.0050 | 0.0086 |
| Corrections, chances and risk | 0.0089 | 0.0114 | 0.0036 | 0.0110 | 0.0069 | 0.0118 |

- Reason: (1) Two separate changes.
  Test: add each part to the other; give the risk of another patient with the same destination.
  Result: risk adds 0.0023 to the chances (5 folds). Chances add 0.0045 to the risk (4 folds, -0.0004 on fold 2). Shuffled risk adds nothing (0.0052 against 0.0054). Confirmed.
- Reason: (1, added after the first run) A destination makes the usual risk count more or less.
  Test: slope of the held-out log-odds of the plain model inside each destination. 1 means it counts as much as that model says.
  Result: confirmed for returning, less so for timing.

| Destination | Slope for returning (range over folds) | Slope for `<30` against `>30` |
|---|---|---|
| Home | 1.11 (1.10 to 1.13) | 0.92 |
| Home with care | 0.89 (0.87 to 0.91) | 0.79 |
| Nursing facility | 0.72 (0.68 to 0.75) | 0.55 |
| Rehabilitation | 0.54 (0.49 to 0.58) | 0.61 |
| Other hospital | 0.86 (0.83 to 0.88) | 1.21 |

- Reason: (2) The 99 numbers are nearly all a destination changes, and the rest is noise.
  Test: add the full corrections to the 99 numbers; train on a quarter of the patients.
  Result: the corrections still add 0.0013, positive on all folds but under the limit of 0.002. With a quarter of the patients the 99 numbers do not lead: 0.6713 against 0.6720 for the corrections, a lead of -0.0007 (2 of 5 folds) against +0.0007 with all. **Noise in the corrections:** rejected.
- Reason: (unplanned) With few patients the two first models are too poor.
  Test: train only the final model on a quarter of the patients, with new numbers from first models of all training patients.
  Result: 0.6730, a lead of +0.0010 over the corrections, but on 3 of 5 folds. Weak support only, and the comparison favours the 99 numbers, because their first models saw more patients.
- **The surprise** adds nothing next to the 99 numbers (-0.0001 on average).

### Verified
Not needed

### Ideas this raises
- Compress the corrections themselves, instead of inventing numbers by hand.
- Put the 99 numbers into a stronger model.

## logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regression_then_pca_of_its_corrections__all_columns_one_hot_and_scaled_plus_corrections_for_each_discharge_destination_compressed_to_3_components__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation), 8 (PCA)
**Compared with:** `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the plain model"); `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the full corrections")
**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** FOCUS
**Motivated by:** In the previous experiment, 11 numbers per patient carried as much as about 4,000 corrections. In the model with the chances alone, nine principal components of the patients carried just over half of what the chances did. With a quarter of the patients the corrections were not worse, so they are not mostly noise. The corrections should then follow a few themes. Finding them shows what it is about resembling another destination that matters, which more hand-made numbers would not.

**What is novel:** ordinary PCA keeps what varies most between patients, and we found that variance is not importance. Here PCA is applied to *what every destination would change for a patient*, so variance does mean importance.

### Hypothesis
- What we expect: with only three themes, ROC-AUC of `<30` is higher on every fold than that of the plain model, and on average at least 75% of the gain of the full corrections remains.
- Why we expect it: (1) a destination changes the meaning of the columns along a few shared themes, not column by column. (2) These themes are mostly how much a patient resembles those sent to other destinations, more than how high the usual risk is or what varies most between patients.
- What result would prove it wrong: equal or lower on any fold, or less than 75% remains. Reason 1 is wrong if three random directions keep as much, if corrections for shuffled destinations have three themes as strong, or if themes of different folds agree no more than those of shuffled destinations. Reason 2 is wrong if corrections allowed only along the nine chances keep less than half of the gain, or not more than those along two log-odds, four simple columns, or nine principal components of the patients.

### Setup
- Input features: all columns, one-hot and scaled, plus corrections of every weight for each of six kinds of destination, exactly as in the full corrections.
- Model: the fitted model with corrections is split into common weights and corrections. For every patient, the corrections of all 6 destinations for 3 classes form a profile of 18 numbers (at most 12 independent). PCA of these profiles, with each destination counted by its number of patients, gives the themes. The prediction uses the common weights, the average correction of the real destination, and the profile rebuilt from 3 themes. Nothing is refitted after the compression.
- Training choices: the starting model is fitted by the code of the compared experiment. With all 12 themes it reproduces that model's scores exactly on all folds, so only the compression differs, plus class factors chosen again.
- Rows used: all
- Time: 25 minutes on the PC.

### Model selection
- What was being chosen: C and freedom of the corrections, as in the compared experiment; class factors for the compressed model. The number of themes was fixed at 3 beforehand.
- Values tried: C 0.01, 0.03, 0.1; freedom 0, 0.03, 0.1, 0.3, 1; a grid of factors.
- How the winner was picked: urgency score on 3 inner splits; the PCA was repeated inside each split.
- Winner in each of the 5 folds: C 0.03, 0.01, 0.03, 0.03, 0.03; freedom 0.1, 0.3, 0.1, 0.3, 0.1. Factors for `>30`: 1.49, 1.53, 1.53, 1.57, 1.53; for `<30`: 4.37, 4.48, 4.16, 4.48, 4.26.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.477 | 0.487 | 0.478 | 0.472 | 0.473 | 0.475 |
| Urgency score, training | 0.496 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.000 | +0.005 | -0.001 | +0.005 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.001 | -0.004 | -0.001 | -0.002 | -0.001 |
| ROC-AUC <30, validation | 0.682 | 0.691 | 0.691 | 0.667 | 0.675 | 0.685 |
| ROC-AUC <30, training | 0.705 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.005 | +0.007 | +0.002 | +0.008 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.002 | -0.000 | -0.002 | -0.003 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.605 | 0.644 | - | 0.704 |
| >30 | 0.471 | 0.442 | 0.456 | - | 0.664 |
| <30 | 0.216 | 0.382 | 0.276 | 0.331 | 0.682 |

Macro-F1: 0.458. Accuracy: 0.523.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,862 | 12,459 | 7,034 |
| >30 | 10,677 | 14,143 | 7,169 |
| <30 | 2,870 | 3,458 | 3,917 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, by 0.0052 on average, 78% of the gain of the full corrections.
- **Reason: Partly confirmed.** A few stable themes exist, but they are not mainly resemblance to other destinations; the strongest is the history of illness.

### Explanation
Other scores: urgency against the plain model is +0.0025 on average but -0.0006 on fold 4, so "no clear difference". It is lower than the full corrections on all 5 folds (-0.0015).

Gains are in ROC-AUC of `<30`.

Gains are over the plain model.

| Corrections kept | Gain | Share of the full gain |
|---|---|---|
| None (common weights and average correction only) | -0.0062 | - |
| 1 theme | 0.0040 | 61% |
| 2 themes | 0.0046 | 70% |
| 3 themes (this experiment) | 0.0052 | 78% |
| 5 themes | 0.0065 | 98% |
| All 12 | 0.0066 | 100% |
| Three random directions (average of 10 draws) | -0.0028 | - |

- Reason: (1) A few shared themes.
  Test: random directions; corrections for shuffled destinations; agreement of the themes between folds on the same patients (average canonical correlation, 1 = the same).
  Result: random directions stay below the plain model. The first theme varies 0.047 to 0.065, against 0.004 to 0.008 for shuffled destinations. The second and third themes are only about 2 to 3 times as strong as their shuffled counterparts. Agreement between folds is 0.88 (0.84 to 0.92) against 0.19 (0.12 to 0.32). Confirmed, clearly for the first theme.
- Reason: (2) The themes are resemblance to other destinations.
  Test: allow corrections only along other numbers.
  Result: **rejected.** The chances do no better than four simple columns and worse than principal components of the patients. All rows of this table start from the -0.0062 of "none", because the common weights were trained to be used with corrections.

| Corrections only along | Gain over the plain model | Share of theme 1 explained |
|---|---|---|
| Nine chances of destination | 0.0011 | 0.38 |
| Two log-odds of the plain model | -0.0022 | 0.56 |
| Age, number of diagnoses, days in hospital, inpatient visits | 0.0010 | 0.71 |
| Nine principal components of the patients | 0.0024 | 0.84 |
| Chances and log-odds together | 0.0028 | 0.73 |

- Reason: (found instead) The main theme is the history of illness.
  Test: which columns the first theme is made of, and what it does in each destination.
  Result: inpatient visits make up 38% of it, emergency visits 16%, number of diagnoses 10%, age 6%; administrative columns 6 to 12%. One standard deviation *less* history changes the log-odds of `<30` against NO, compared with the common weights, by -0.38 to -0.42 at home, +0.17 to +0.22 after a nursing facility and +0.23 to +0.29 after rehabilitation, with the same signs on all folds. So history counts for more at home and less after a facility. The next experiment tests whether this is enough for prediction.
- The second theme is largely recording: payer is 17 to 33% of it and administrative columns 37 to 50%. The third has no clear meaning.
- **Overfitting removed by compression:** rejected. Three themes rank `<30` worse than the full corrections on all 5 folds (-0.0014), so what is dropped was signal, not noise.

### Verified
Not needed

### Ideas this raises
- Give only the history of illness a weight for each destination.
- Use PCA of effects instead of PCA of patients for corrections by other columns, such as the payer.

## logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/logistic_regression__all_columns_one_hot_and_scaled_plus_weights_of_earlier_visits_diagnoses_and_age_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`
**Lectures:** 2 (ridge penalty), 3 (logistic regression, cut-offs), 5 (cross-validation)
**Compared with:** `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the plain model"); `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the full corrections"); `logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
**Direction:** Discharge destination that does not fit the patient
**Researcher was in:** FOCUS
**Motivated by:** In the experiment with PCA of the corrections, one theme made mostly of inpatient visits, emergency visits, number of diagnoses and age held most of the gain (61% measured from the plain model). In `slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike`, patients sent home who look like those of a nursing facility already have part of its flat slope, but not all. This asks whether naming the theme is enough for prediction, and whether prediction needs the real destination or only the kind of patient. Adding more themes to a stronger model would raise the score without answering this.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the plain model on every fold, and on average by at least half of what the full corrections gain (0.0033 of 0.0066).
- Why we expect it: (1) what a destination changes is mostly how much the history of illness counts, and these four columns are enough to say it. (2) It is the real place that does this and not only the kind of patient sent there. (3) 36 numbers need no first model and are quickly learned, so with few patients they do better than the thousands of corrections.
- What result would prove it wrong: equal or lower on any fold, or an average gain below 0.0033. Reason 1 is wrong if four other numeric columns give three quarters of the gain or more, or if the gain falls by half or more once the four columns may follow any curve. Reason 2 is wrong if weights by the expected destination give three quarters of the gain or more, or if the real destination adds less than 0.001 to them. Reason 3 is wrong if, with a quarter of the patients, the lead over the corrections is not positive on average and larger than with all.

### Setup
- Input features: all columns as in the plain model, plus inpatient visits, emergency visits, number of diagnoses and age (lower end of its range), scaled and copied once for each of nine real destinations: 36 columns.
- Model: one multinomial logistic regression with an L2 penalty.
- Training choices: raw counts, as in the plain model, so that only the weights by destination are new.
- Rows used: all
- Time: 25 minutes on the PC, mostly for the checks.

### Model selection
- What was being chosen: C and class factors.
- Values tried: 0.01, 0.03, 0.1; a grid of factors.
- How the winner was picked: urgency score on 3 inner splits.
- Winner in each of the 5 folds: C 0.03, 0.03, 0.03, 0.03, 0.01. Factors for `>30`: 1.49, 1.53, 1.53, 1.49, 1.53; for `<30`: 4.37, 4.48, 4.48, 4.37, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.477 | 0.485 | 0.481 | 0.470 | 0.476 | 0.472 |
| Urgency score, training | 0.492 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.002 | +0.003 | +0.003 | +0.002 | +0.002 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.002 | -0.001 | -0.003 | +0.001 | -0.004 |
| Urgency score minus `logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.006 | -0.001 | -0.005 | -0.001 | -0.009 |
| ROC-AUC <30, validation | 0.680 | 0.687 | 0.690 | 0.665 | 0.676 | 0.683 |
| ROC-AUC <30, training | 0.700 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.000 | +0.004 | +0.005 | +0.003 | +0.005 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.006 | -0.001 | -0.003 | -0.001 | -0.003 |
| ROC-AUC <30 minus `logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.004 | -0.007 | +0.001 | -0.006 | -0.003 | -0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.607 | 0.645 | - | 0.703 |
| >30 | 0.473 | 0.431 | 0.451 | - | 0.665 |
| <30 | 0.212 | 0.391 | 0.275 | 0.335 | 0.680 |

Macro-F1: 0.457. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,981 | 12,000 | 7,374 |
| >30 | 10,721 | 13,772 | 7,496 |
| <30 | 2,884 | 3,355 | 4,006 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, by 0.0035 on average, just above the required 0.0033.
- **Reason: Partly confirmed.** History matters, and the real place is needed; that 36 numbers beat the corrections with few patients was rejected.

### Explanation
Other scores: urgency is higher than that of the plain model on all 5 folds (+0.0025), lower than the full corrections on average (-0.0016, higher on fold 4), and lower than the 99 numbers on all folds (-0.0042).

Gains are in ROC-AUC of `<30`.

Refits at the chosen C. Gains are over the same model without new columns.

| New numbers, weights for each destination | Gain | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| History (this experiment) | 0.0034 | 0.0005 | 0.0030 | 0.0040 | 0.0034 | 0.0060 |
| History, shuffled destinations | -0.0009 | -0.0004 | -0.0012 | -0.0015 | -0.0012 | -0.0001 |
| Days in hospital, laboratory tests, procedures, medicines | -0.0005 | 0.0001 | 0.0000 | -0.0003 | -0.0004 | -0.0017 |
| History, by expected destination | 0.0004 | -0.0016 | 0.0004 | 0.0003 | 0.0018 | 0.0012 |
| History, by expected and real destination | 0.0026 | -0.0010 | 0.0020 | 0.0032 | 0.0031 | 0.0057 |
| Curves of the four columns, same for all | -0.0004 | -0.0007 | -0.0001 | 0.0001 | -0.0014 | -0.0001 |
| Curves, and history | 0.0032 | 0.0000 | 0.0032 | 0.0044 | 0.0023 | 0.0059 |

- Reason: (1) The history of illness is what changes.
  Test: four other numeric columns; free curves.
  Result: the other columns gain nothing (-0.0005). With curves the history still adds 0.0036, so it is not a flattening in very ill patients. Confirmed. It is not everything: about half of the gain of the full corrections is missing.
- Reason: (2) The real place is needed.
  Test: weight by the chance of each destination instead of the real one.
  Result: 0.0004 against 0.0034, and the real destination adds 0.0022 to the expected one. Confirmed. This shows that the real destination carries information the other columns do not; it does not show that the place causes the change.
- Reason: (3) Few numbers win with few patients.
  Test: train on a quarter of the patients, C 0.03 for all models.
  Result: 0.6662 against 0.6684 for the corrections, a lead of -0.0022 (-0.0029 with all patients). **Rejected.** Together with the 99 numbers, this is the second time that the corrections kept their lead with few patients: a strong shared penalty makes thousands of small corrections safe.
- Which column matters most: without number of diagnoses the gain falls to 0.0018, without inpatient visits to 0.0025, without age to 0.0028, without emergency visits it stays at 0.0035.
- Total weights for `<30` against NO, per standard deviation, average over folds:

| Destination | Inpatient visits | Emergency visits | Number of diagnoses |
|---|---|---|---|
| Home | 0.69 | 0.26 | 0.10 |
| Home with care | 0.52 | 0.18 | 0.19 |
| Nursing facility | 0.33 | 0.06 | -0.14 |
| Rehabilitation | 0.25 | -0.50 | -0.26 |
| Other hospital | 0.53 | 0.08 | -0.10 |

  Number of diagnoses changes its sign between home and the three transfers on all folds.
- Where it helps: ROC-AUC of `<30` within rehabilitation +0.056, nursing facility +0.006, home and home with care +0.003. For patients sent home without an earlier inpatient visit: +0.004, but only +0.001 for `<30` against `>30`.

### Verified
Not needed

### Ideas this raises
- Add number of diagnoses by destination to models that have no corrections yet; it is the most useful of the four.

## categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3 (logistic regression, penalty), 4 (naive Bayes), 5 (model selection)
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** A model that carries over to new ways of recording. Novel part: naive Bayes counts by comparing patients recorded in the same way, because we found that levels do not carry over.
**Researcher was in:** FOCUS
**Motivated by:** `logistic_regression__named_values_one_hot_and_scaled_plus_one_column_for_each_pattern_of_empty_fields__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: logistic regression carries over better when it learns inside patterns and a new pattern gets the average level. Naive Bayes with pairs counts each value over all ways together, so every value also carries the level of the ways it is common in. Changing the weights of the joined model instead cannot help if all its parts have the wrong level.

### Hypothesis
- What we expect: on ways never seen, urgency is higher on every fold than that of naive Bayes with pairs counted over all patients together.
- Why we expect it: counted over all patients, the evidence of a value mixes what it says about a patient with how often returns are seen where the value is common. Only the first carries over.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if the same model with one single pattern does as well, or if `>30` observed over expected is not nearer to 1. On known ways urgency should show no clear difference.

### Setup
- Input features: all columns as categories, as in the compared model, but every empty payer, specialty, type, source and weight becomes one value, "empty". Numbers are binned as before. Values with fewer than 50 rows are merged.
- Model: evidence of a value for a class = log((rows seen + 1) / (rows expected from the class shares of their own patterns + 1)). For pairs, the expected count assumes independence inside class and pattern, with 10 rows added. One extra column holds the level of each pattern with at least 50 rows; other or new patterns get level 0, the average. Then one weight per column and pair, as in the compared model.
- Training choices: 10 rows of caution for pairs was fixed (chosen in 4 of 5 folds of the compared model) to save time.
- Rows used: all

### Model selection
- What was being chosen: number of pairs, penalty on their weights, class factors
- Values tried: 10, 30, 100, 300 pairs; penalties 0.0001, 0.001, 0.01; the usual factor grid
- How the winner was picked: inner urgency after dividing by class shares, 3 inner splits; then the factors by inner urgency
- Winner in each of the 5 folds: pairs 100, 30, 100, 300, 100; penalty 0.001 in all. Factors for `>30`: 1.53, 1.42, 1.45, 1.53, 1.53. For `<30`: 4.16, 3.96, 4.16, 4.26, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.481 | 0.493 | 0.484 | 0.475 | 0.475 | 0.480 |
| Urgency score, training | 0.544 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.002 | -0.007 | -0.003 | -0.004 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.610 | 0.649 | - | 0.711 |
| >30 | 0.478 | 0.449 | 0.462 | - | 0.673 |
| <30 | 0.217 | 0.384 | 0.277 | 0.333 | 0.687 |

Macro-F1: 0.463. Accuracy: 0.528.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,110 | 12,225 | 7,020 |
| >30 | 10,434 | 14,352 | 7,203 |
| <30 | 2,811 | 3,501 | 3,933 |

### Status
- **Prediction: Supported.** On ways never seen, urgency is higher on every fold, by 0.0005 to 0.0070 (0.4660 against 0.4608).
- **Reason: Rejected.** One single pattern does equally well; the smoothing was confirmed instead by the later experiment with smoothing by class size.

### Explanation
"Never seen" and "new ways" mean that a patient is predicted by a model trained without any patient of the same way of recording, as in `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`.

- Reason: counting inside patterns removes the level of the ways.
  Test 1: the same model with all patients in one pattern (same smoothing, same merged empty fields).
  Result: 0.4660 against 0.4660 on new ways, folds disagree. Rejected.
  Test 2: is the level nearer to the truth? Mean distance of log(observed / expected `>30`) from 0 over the ways.
  Result: 0.191, against 0.201 with one pattern and 0.209 for the ordinary model. Nearer than the ordinary model on every fold, but most of the error stays.
- Why the level can hardly be repaired by design: on new ways, observed over expected `>30` is still 0.58 for payer filled and source empty, and 1.38 for weight recorded. A pattern level is a property of that one place, and nothing in the other ways predicts it.
- **The counting itself works as intended:** an empty payer field has evidence below 0.0006 inside patterns, against 0.017 to 0.032 with one pattern. With one pattern, the evidence of the columns correlates 0.9995 with ordinary naive Bayes.
- **Price on known ways:** ROC-AUC of `>30` is lower on every fold (-0.0024 to -0.0074). Urgency is 0.0029 lower on average, but higher on fold 5 (+0.0012), so no clear difference.
- What really gives the gain: the control differs from the ordinary model only in smoothing and merged codes. The next two experiments separate them.
- In the new-way check, the ordinary model used this model's number of pairs, penalty and factors.

### Verified
Not needed

### Ideas this raises
- Find out whether merging the codes or the smoothing gives the gain (done).

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4, 5
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** A model that carries over to new ways of recording
**Researcher was in:** FOCUS
**Motivated by:** `categorical_naive_bayes_then_logistic_regression__evidence_of_columns_and_chosen_pairs_counted_inside_patterns_of_empty_fields_plus_level_of_each_pattern__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: its control with one pattern did equally well. That control differs from the ordinary model only in smoothing and in merged codes for empty fields, so one of the two must be the cause. Finding it is more useful than another way of counting.

### Hypothesis
- What we expect: on ways never seen, urgency is higher on every fold than with separate codes.
- Why we expect it: type has three codes that mean "not recorded" (5, 6, 8) and source has five (9, 15, 17, 20, 21). Which one is written is a habit of a place. Without that place, few and unusual patients say what its code means.
- What result would prove it wrong: equal or lower on any fold; then smoothing was the cause. The reason is wrong if patients with type and source recorded gain as much, or if merging changes nothing where the codes are written elsewhere too. No clear difference expected on known ways.

### Setup
- Input features: as in the compared model, but the codes for "not recorded" become one value in each column
- Model: as in the compared model
- Training choices: unchanged, so that only the merging differs
- Rows used: all
- The run took 47 minutes, above the limit of 30.

### Model selection
- What was being chosen: rows of caution, number of pairs, penalty, factors
- Values tried: caution 10, 50; pairs 10, 30, 100, 300; penalties 0.0001, 0.001, 0.01; the usual factor grid
- How the winner was picked: inner urgency, 3 inner splits, as in the compared model
- Winner in each of the 5 folds: caution 10 in all; pairs 100, 300, 300, 300, 300; penalty 0.001 in all. Factors for `>30`: 1.45, 1.49, 1.49, 1.45, 1.53. For `<30`: 4.26, 4.37, 4.06, 4.06, 4.37.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.495 | 0.490 | 0.475 | 0.479 | 0.483 |
| Urgency score, training | 0.563 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.001 | -0.001 | -0.003 | -0.001 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.615 | 0.654 | - | 0.714 |
| >30 | 0.482 | 0.450 | 0.465 | - | 0.677 |
| <30 | 0.218 | 0.388 | 0.279 | 0.335 | 0.688 |

Macro-F1: 0.466. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,335 | 12,035 | 6,985 |
| >30 | 10,332 | 14,382 | 7,275 |
| <30 | 2,798 | 3,474 | 3,973 |

### Status
- **Prediction: Supported.** On ways never seen, urgency is higher on every fold, but only by 0.0001 to 0.0030 (0.4615 against 0.4605).
- **Reason: Partly confirmed.** Only patients with empty fields gain, but not because their codes became rare.

### Explanation
"Never seen" and "new ways" mean that a patient is predicted by a model trained without any patient of the same way of recording, as in `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`.

- Reason: the code for "not recorded" is a habit that misleads elsewhere.
  Test 1: log loss saved on new ways, times 1000.
  Result: type and source both empty 3.8 to 8.0 on the folds; both recorded 0.0 to 0.4. Confirmed. Almost all of it is in one way, payer and source empty (7.3 to 14.9).
  Test 2: is it because the codes became rare?
  Result: patients whose code has fewer than 500 remaining rows lose on 4 of 5 folds (-11 to -25; fold 4: +24). Those with 500 or more gain on all folds (2.9 to 5.0). So rarity is rejected: common codes have another meaning elsewhere.
- **Merging the type codes alone** gives 0.4612, most of the small gain.
- **Main cause of the 0.005 in the previous experiment:** not this. Merging gives 0.0010, so smoothing remains.
- On known ways nothing changes clearly (urgency -0.0027 to +0.0045).

### Verified
Not needed

### Ideas this raises
- Smoothing that does not favour a class (done).

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4 (naive Bayes, additive smoothing), 5
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** A model that carries over to new ways of recording
**Researcher was in:** FOCUS
**Motivated by:** `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_all_codes_for_an_empty_field_merged__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: merging gave only 0.001 of the 0.005, so smoothing must give the rest. In `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`, naive Bayes also fell to 0.20 when no patient with a recorded weight was in training. This comes before changing the joined model, because half of that model is naive Bayes.

### Hypothesis
- What we expect: on ways never seen, urgency is higher on every fold than with one row added per class.
- Why we expect it: with one row per class, a value without training rows gets p = 1 / class size. That speaks for the smallest class, `<30`, by about log 4.8 against NO. Sharing the added rows like the class sizes makes the value say nothing.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if patients without a rare value gain as much, or if silencing only the values without any row gives less than half of the gain. No clear difference expected on known ways.

### Setup
- Input features and model: as in the compared model
- Training choices: 3 rows are added to each value as before, but split like the class shares instead of one per class. The smoothing of pairs was already neutral and did not change.
- Rows used: all
- The run took 37 minutes, above the limit of 30.

### Model selection
- What was being chosen, values tried and how the winner was picked: as in the compared model
- Winner in each of the 5 folds: caution 10, 10, 10, 10, 50; pairs 100, 100, 300, 300, 300; penalty 0.001 in all. Factors for `>30`: 1.53, 1.57, 1.49, 1.45, 1.49. For `<30`: 4.37, 4.37, 4.16, 4.26, 4.26.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.496 | 0.487 | 0.477 | 0.480 | 0.478 |
| Urgency score, training | 0.554 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.001 | -0.003 | -0.001 | -0.000 | -0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.700 | 0.607 | 0.650 | - | 0.714 |
| >30 | 0.479 | 0.454 | 0.466 | - | 0.677 |
| <30 | 0.216 | 0.389 | 0.278 | 0.336 | 0.687 |

Macro-F1: 0.464. Accuracy: 0.529.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,946 | 12,285 | 7,124 |
| >30 | 10,129 | 14,512 | 7,348 |
| <30 | 2,740 | 3,515 | 3,990 |

### Status
- **Prediction: Supported.** On ways never seen, urgency is higher on every fold, by 0.0032 to 0.0059 (0.4643 against 0.4597).
- **Reason: Confirmed.** Only patients with a value that training never showed gain, and silencing such values gives almost the whole gain.

### Explanation
"Never seen" and "new ways" mean that a patient is predicted by a model trained without any patient of the same way of recording, as in `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`.

- Reason: additive smoothing is not neutral when classes differ in size.
  Test 1: log loss saved on new ways, times 1000, by the fewest remaining training rows behind any value of a patient.
  Result: no rows 57 to 105; 1 to 49 rows -11.7 to +2.4; 50 rows or more between -0.2 and +0.2. Confirmed.
  Test 2: keep the old model and silence only values without any row.
  Result: 0.4641, which is 0.0044 of the 0.0046 gained. Confirmed.
  Test 3: size of the false evidence.
  Result: a recorded weight, when training had none, speaks for `<30` against NO with 1.58 in log odds, close to the predicted log 4.8 = 1.57.
- It is one way only: urgency on weight recorded rises from 0.202 to 0.448, elsewhere it changes by at most about 0.003.
- `<30` observed over expected on new ways moves from 0.870 to 0.914. So naive Bayes still expects somewhat too many `<30` for other reasons.
- On known ways nothing changes clearly (urgency -0.0035 to +0.0013), because no value there lacks rows.
- **What it means:** part of naive Bayes's measured loss on new ways was this artefact. Repaired, it loses 0.019 instead of 0.024. If training contains patients with recorded weight, as the full training file does, the error only appears for categories that training lacks completely.

### Verified
Not needed

### Ideas this raises
- The same repair inside the best model (done).

## naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py (the name leaves out "for each question", because the full name was too long for a file)
**Lectures:** 2, 3, 4, 5, 9
**Compared with:** naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** A model that carries over to new ways of recording
**Researcher was in:** FOCUS
**Motivated by:** `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` raised urgency on new ways from 0.460 to 0.464 without a cost on known ways. Naive Bayes has half of the weight in the best model, which falls to 0.38 on the same patients. As the candidate for the final model, it is repaired before anything new is built.

### Hypothesis
- What we expect: on ways never seen, urgency is higher on every fold than that of the same joined model with one row per class in naive Bayes.
- Why we expect it: the other two parts can only dilute the false evidence for `<30`, not remove it.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if less than three quarters of the log loss saved comes from patients with recorded weight, or if naive Bayes gets another weight in the join (a change above 0.05). No clear difference expected on known ways.

### Setup
- Input features and model: as in the compared joined model. Two logistic regressions join naive Bayes with pairs, the networks and the two questions model, one for whether and one for when.
- Training choices: only the smoothing of naive Bayes changed. In `explain`, both joins share the same networks and two questions models, so they differ in nothing else.
- Rows used: all
- The run took 37 minutes, above the limit of 30.

### Model selection
- What was being chosen: penalty of each question, then the factors
- Values tried: C = 0.00001 to 1 in steps of 10; the usual factor grid
- How the winner was picked: log loss on 5 splits of held-out predictions; factors by urgency
- Winner in each of the 5 folds: C for whether 0.1 in all; for when 0.1, 0.1, 0.01, 0.01, 0.1. Factors for `>30`: 1.49, 1.45, 1.49, 1.45, 1.45. For `<30`: 4.16, 4.37, 4.26, 4.26, 4.06.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.489 | 0.503 | 0.495 | 0.481 | 0.482 | 0.486 |
| Urgency score, training | 0.546 | - | - | - | - | - |
| Urgency score minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.000 | +0.001 | -0.001 | +0.000 | +0.001 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.007 | +0.008 | +0.003 | +0.003 | +0.008 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.702 | 0.617 | 0.657 | - | 0.720 |
| >30 | 0.484 | 0.464 | 0.474 | - | 0.682 |
| <30 | 0.226 | 0.386 | 0.284 | 0.338 | 0.692 |

Macro-F1: 0.472. Accuracy: 0.538.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,446 | 12,304 | 6,605 |
| >30 | 10,158 | 14,857 | 6,974 |
| <30 | 2,771 | 3,522 | 3,952 |

### Status
- **Prediction: Inconclusive.** On ways never seen, urgency is 0.0010 higher on average, but not on fold 2 (0.4672 against 0.4663).
- **Reason: Partly confirmed.** Patients with recorded weight gain urgency and the joining weights stay, but log loss is not saved.

### Explanation
"Never seen" and "new ways" mean that a patient is predicted by a model trained without any patient of the same way of recording, as in `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`.

- Urgency on new ways, neutral minus one row per class, by fold: +0.0027, -0.0001, +0.0002, +0.0009, +0.0012.
- Reason: the join only dilutes the false evidence.
  Test 1: urgency on patients with recorded weight.
  Result: 0.383 to 0.451, higher on every fold. Confirmed. They are too few (about 570 of 18,300 per fold) to move the whole score much, and the other parts had already diluted the error (0.38, where naive Bayes alone had 0.20).
  Test 2: at least three quarters of the log loss saved comes from them.
  Result: nothing was saved. Log loss is 0.8726 against 0.8724, and slightly worse for these patients too, on every fold. Rejected.
  Test 3: the weight of naive Bayes.
  Result: it changes by less than 0.025 on every fold for both questions. Confirmed.
- Why urgency gains but log loss does not: two errors probably cancelled. These patients return more often than the join expects (`>30` observed over expected 1.30 in the first exploration), and the false evidence for `<30` raised their chance of returning.
  Test: repair the level of returning and timing in both joins.
  Result: the difference disappears (log loss 0.8658 and 0.8658, urgency 0.4775 and 0.4779). So the two differ only in level. This fits the explanation but does not test the cancelling directly.
- Known ways: no clear difference (urgency +0.0001, folds -0.0015 to +0.0010).
- Against the repaired naive Bayes alone: +0.0057 on known ways, +0.0025 on new ways, both on every fold. So the join is still worth its complexity.
- On new ways the repaired join is above naive Bayes and the two questions model on every fold, and above the networks (fold 2: -0.0015) and the plain average (fold 4: -0.0027) on 4 of 5.
- Overfitting: training urgency 0.546, as in the original.
- The margin for 82 models is 0.0142. The error rate is only 0.0019 lower than that of the original join, so the two are equal by this guide.

### Verified
Not needed now. The first exploration and this one support the choice of the joined model, so a verifier is due if it becomes the final model.

### Ideas this raises
- Use the neutral smoothing in the final model. It costs nothing on known ways, and protects against values never counted.

## logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression, maximum likelihood, cut-offs), 5 (model selection)
**Compared with:** logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Hidden route of early returns
**Researcher was in:** BROAD
**Motivated by:** `two_hidden_routes_give_no_gain__by_controls_for_the_freed_planned_route_and_nested_selection`: the route raised ROC-AUC of `<30` by 0.0070, but its chance was 0.002 at home and 0.23 after rehabilitation, and freeing the penalty of the destination alone gave all of the gain. One number per destination might be enough. This comes before adding the route to stronger models, because it decides what would be added.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of two separate questions on every fold, although the route holds only the destination.
- Why we expect it:
  - (1) Dilution. A column that raises relapse adds mostly late returns, so it lowers the early share among returning patients. A constant chance could therefore reverse effects on when.
  - (2) It must be a route of its own that adds patients to both questions. A floor under the chance of an early return, blind to the risk of relapse, cannot do this.
- What result would prove it wrong: an equal or lower ROC-AUC of `<30` on any fold. Reason 1 is wrong if the reproduced share of reversed effects on when does not lose at least half of its rise once the risk of relapse is replaced by its average per destination. Reason 2 is wrong if the floor gives at least half of the gain.

### Setup
- Input features: all columns. Numbers are standardised, text and codes are one-hot encoded. `?` is a category of its own, and values seen under 50 times are merged.
- Model: P(NO) = (1-a)(1-R), P(>30) = (1-a)R(1-e), P(<30) = a + (1-a)Re. R (relapse) and e (a relapse is early) are logistic regressions on all columns. a (always early) is a logistic regression on the discharge destination only.
- Training choices: maximum likelihood by gradient descent with curvature (L-BFGS), and one L2 penalty per part. The search has three starts at the weakest penalty of the route and then moves to stronger ones; the lowest training loss wins.
- Rows used: all.
- **Corrected twice.** The first two runs left the route at 0. The first used a single start. The second tried all starts only at the strongest penalty, from where weaker penalties never left 0. Both faults showed in the training loss: other starts reached a lower one. The hypothesis was not changed. These results replace the earlier ones.

### Model selection
- What was being chosen: C of returning, C of early return, C of the route, and the class factors.
- Values tried: C of returning and of early return 0.01, 0.03, 0.1, chosen without a route. C of the route 0.1, 1, 10.
- How the winner was picked: log loss on 3 inner splits. Factors by inner urgency.
- Winner in each of the 5 folds: returning 0.1, early return 0.03, route 10, the same in all folds. Two winners are at an edge: returning at 0.1 and the route at 10. For the route, inner log loss at 1 and 10 differs by less than 0.0001 on every fold. The ranges were not widened.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.475 | 0.482 | 0.479 | 0.470 | 0.472 | 0.470 |
| Urgency score, training | 0.489 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.002 | -0.001 | +0.001 | -0.002 | -0.002 |
| ROC-AUC <30, validation | 0.680 | 0.689 | 0.688 | 0.664 | 0.677 | 0.681 |
| ROC-AUC <30, training | 0.697 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.001 | +0.002 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.602 | 0.642 | - | 0.701 |
| >30 | 0.467 | 0.442 | 0.455 | - | 0.663 |
| <30 | 0.214 | 0.378 | 0.273 | 0.327 | 0.680 |

Macro-F1: 0.456. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,717 | 12,680 | 6,958 |
| >30 | 10,561 | 14,152 | 7,276 |
| <30 | 2,925 | 3,446 | 3,874 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all folds, by 0.0014 to 0.0030.
- **Reason: Partly confirmed.** It must be a route of its own, but dilution weakens effects on when instead of reversing them.

### Explanation
- Reason 1: dilution by a constant chance reverses effects on when.
  Test: share of the truly reversed effects on when that is reproduced, with and without the risk of relapse in the early share.
  Result: rejected. The share does not rise at all: 0.079 without a route, 0.076 with it. A route with all columns reaches 0.469.
- What dilution does instead: it weakens effects.
  Test: slope of earlier inpatient visits on when, in patients sent to a nursing facility.
  Result: 0.069 in the data, 0.177 without a route, 0.097 with it, and 0.150 when the early share is blind to the risk of relapse. Over all columns, the reproduced share of differences from home on when rises from 0.103 to 0.215, and falls to 0.137 when blind.
- Reason 2: it must be a route of its own.
  Test: a floor under the early share per destination, with its penalty read from the validation fold, which favours this rival.
  Result: confirmed. The floor gains 0.0006 and the route 0.0020, so the floor gives about a third. On fold 4 the floor gains nothing.
- **How much needs the patient?** With the same penalties for the questions, a route of all columns (C 0.03) gains 0.0070 on average, so the destination alone gives under a third. This is evidence for the next experiment only.
- **Local optimum:** rejected for the corrected version. Five other starts per fold, one of them the solution of a route with all columns, end within 0.0000002 of the same training loss.
- With the route, the chance that a relapse is early becomes similar everywhere. On fold 1 it lies between 0.20 and 0.24 for all kinds of destination, against 0.20 to 0.47 when the route was at 0.
- Urgency does not improve: the difference is -0.0006 on average and the folds disagree.

### Verified
Not needed.

### Ideas this raises
- A route whose chance depends on all columns, with its penalty chosen on inner splits (tested next).

## logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:**
- logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Hidden route of early returns
**Researcher was in:** FOCUS
**Motivated by:** the destination-only route (first experiment of this report) gained only 0.0020 and reproduced no reversed effects, while a route of all columns, fitted in its checks, gained 0.0070. So the route seems to depend on the patient. This tests it with penalties chosen inside the training folds and asks which columns carry it, before adding it to stronger models.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than with a route that holds only the destination. A fit at one fixed penalty had already shown this on the same folds, so the reasons are the open part.
- Why we expect it:
  - (1) Planned care: medical columns carry the route more than columns about how the visit was recorded or arranged.
  - (2) A route: what helps is a chance that is always early, not merely a second set of weights for patients who are not sent home.
- What result would prove it wrong: an equal or lower ROC-AUC of `<30` on any fold. Reason 1 is wrong if removing the recording columns from the route costs as much as removing all medical ones, or more. Reason 2 is wrong if one shared set of corrections for all patients not sent home reaches 80% of the gain.

### Setup
- Input features: as in the destination-only route.
- Model: the same, but a depends on all columns. In the route, numbers and destination are penalised 30 times less than the rest, as in the verification.
- Training choices: as before. Inner splits use one start, because all starts had agreed. The final fit uses three, which again agree.
- Against the destination-only route, the columns of the route change and so does its penalty.
- Rows used: all.

### Model selection
- What was being chosen: the same three penalties and the class factors.
- Values tried: C of returning and of early return 0.01, 0.03, 0.1. C of the route 0.01, 0.03, 0.1, 0.3, 1.
- How the winner was picked: inner log loss, 3 splits.
- Winner in each of the 5 folds: returning 0.1, early return 0.03, route 0.1, the same in all folds. The route is no longer at an edge of its range; returning is still at its upper edge.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.488 | 0.480 | 0.471 | 0.477 | 0.476 |
| Urgency score, training | 0.496 | - | - | - | - | - |
| Urgency score minus `logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.005 | +0.002 | +0.001 | +0.005 | +0.006 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.007 | +0.000 | +0.002 | +0.003 | +0.004 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.000 | -0.001 | -0.001 | +0.003 | -0.000 |
| ROC-AUC <30, validation | 0.685 | 0.693 | 0.692 | 0.671 | 0.683 | 0.688 |
| ROC-AUC <30, training | 0.708 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled_with_only_destination_in_route__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.004 | +0.007 | +0.006 | +0.007 |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.005 | +0.006 | +0.008 | +0.008 | +0.010 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_corrections_for_each_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | -0.000 | +0.001 | +0.002 | +0.005 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.684 | 0.613 | 0.646 | - | 0.702 |
| >30 | 0.471 | 0.441 | 0.455 | - | 0.663 |
| <30 | 0.225 | 0.380 | 0.282 | 0.334 | 0.685 |

Macro-F1: 0.461. Accuracy: 0.527.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,269 | 12,472 | 6,614 |
| >30 | 11,082 | 14,121 | 6,786 |
| <30 | 2,941 | 3,411 | 3,893 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all folds, by 0.0038 to 0.0070.
- **Reason: Partly confirmed.** An always-early route beats a second set of weights, but recording columns carry it more than medical ones.

### Explanation
- Reason 1: medical columns carry the route.
  Test: fit the route again without a group of columns; the two questions keep all columns.
  Result: rejected on average. Without recording columns (payer, specialty, admission type and source, weight) ROC-AUC of `<30` falls by 0.0033, without all medical columns by 0.0012. Recording costs more on 4 of 5 folds.

  | Route without | ROC-AUC `<30` | Reversed effects on when reproduced |
  |---|---|---|
  | nothing | 0.6852 | 0.530 |
  | recording columns | 0.6819 | 0.177 |
  | all medical columns | 0.6840 | 0.420 |
  | payer | 0.6839 | 0.288 |
  | admission type and source | 0.6840 | 0.477 |
  | diagnoses | 0.6847 | 0.498 |
  | numbers | 0.6855 | 0.459 |

  It differs by destination (pooled ROC-AUC of `<30`: full route, without recording, without medical):
  - nursing facility 0.607, 0.581, 0.608
  - rehabilitation 0.633, 0.599, 0.589
  - other hospital 0.698, 0.691, 0.674
- Reason 2: it is a route.
  Test: two separate questions with one shared set of corrections for all patients not sent home, with the best freedom read from the validation fold.
  Result: confirmed. This gives 0.0019 of the 0.0075 gain over no route at the same penalties, or 25%.
- Does the chance say something about the patient? Yes. Exchanging it between patients of one destination lowers ROC-AUC of `<30` from 0.6852 to 0.6659, below having no route (0.6777).
- Who has a high chance? Largest weights: payer missing 0.57, weight 100-125 0.53, admission type 6 0.51, first diagnosis 296 0.49, V57 (rehabilitation) 0.48, 507 0.47, admission source 4 0.43, 434 (stroke) 0.39. Lowest: admission type 5 -0.58, first diagnosis 410 (heart attack) -0.54. Among the 1,000 patients with the highest chance, 22% have first diagnosis 434, against 3% of all patients not sent home.
- Is the chance true on unseen patients?

  | Chance a | Patients | Real share of `<30` | Expected with route | Expected without |
  |---|---|---|---|---|
  | 0.2 to 0.3 | 1,487 | 0.288 | 0.288 | 0.220 |
  | 0.3 to 0.5 | 681 | 0.399 | 0.407 | 0.271 |

- Against corrections per destination, ROC-AUC of `<30` is 0.0018 higher, but only on 4 of 5 folds. ROC-AUC of NO is 0.0032 lower on all folds, because the route does not repair whether.

### Verified
Not needed.

### Ideas this raises
- Does the best model already contain the route? (tested next)
- Join it with the product of two chances, which repairs whether (tested below).

## logistic_regressions_for_always_early_route_and_two_conditions_of_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regressions_for_always_early_route_and_two_conditions_of_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 9
**Compared with:**
- logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Hidden route of early returns
**Researcher was in:** FOCUS
**Motivated by:** `patients_on_the_route_of_early_returns__by_risk_of_relapse_by_diagnosis_and_by_way_of_recording`: the route describes unseen patients well, but `route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join` showed no gain for the best model. So its use is a compact model that can be explained. This joins it with the best compact model of whether.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than that of the product of two chances without the route. A verifier had seen this on the same folds with other penalties fixed, so the reasons are the open part.
- Why we expect it:
  - (1) The two hidden parts repair different questions, so together they keep at least 80% of the sum of what each adds alone.
  - (2) The route says with one more weight per column what corrections by destination for when say with one per column and destination.
- What result would prove it wrong: an equal or lower ROC-AUC of `<30` on any fold. Reason 1 is wrong if less than 80% of the sum is kept. Reason 2 is wrong if the corrections, added beside the route, still gain at least half of what they gain without it.

### Setup
- Input features: as in the destination-only route.
- Model: as the route of all columns, but R is the product of two logistic regressions (still within reach, ill again).
- Training choices: maximum likelihood with L2 penalties. The search starts at the fitted product and at the excess of early returns per destination.
- The compared product without a route chose its penalties by inner urgency, this model by inner log loss. The clean comparison at equal penalties is under Explanation.
- Rows used: all.

### Model selection
- What was being chosen: C of returning, C of early return, C of the route, and the class factors.
- Values tried: returning 0.03, 0.1; early return 0.01, 0.03, 0.1; route 0.03, 0.1, 0.3.
- How the winner was picked: inner log loss, 3 splits.
- Winner in each of the 5 folds: 0.1, 0.03, 0.1, the same in all folds. Returning is at its upper edge.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.491 | 0.488 | 0.474 | 0.479 | 0.476 |
| Urgency score, training | 0.500 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.008 | +0.003 | -0.000 | +0.005 | -0.000 |
| Urgency score minus `product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.006 | +0.003 | +0.003 | -0.000 |
| Urgency score minus `logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.008 | +0.003 | +0.001 | +0.000 |
| ROC-AUC <30, validation | 0.687 | 0.695 | 0.694 | 0.673 | 0.684 | 0.689 |
| ROC-AUC <30, training | 0.709 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_staying_within_reach_times_logistic_regression_for_relapse_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.006 | +0.004 | +0.007 | +0.005 | +0.007 |
| ROC-AUC <30 minus `product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.002 | +0.002 | +0.003 | +0.001 | +0.002 |
| ROC-AUC <30 minus `logistic_regressions_for_always_early_route_and_returning_and_early_return__all_columns_one_hot_and_scaled__cross_entropy_of_hidden_route_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.003 | +0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.621 | 0.652 | - | 0.707 |
| >30 | 0.476 | 0.444 | 0.459 | - | 0.668 |
| <30 | 0.226 | 0.378 | 0.283 | 0.333 | 0.687 |

Macro-F1: 0.465. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,640 | 12,165 | 6,550 |
| >30 | 11,044 | 14,202 | 6,743 |
| <30 | 2,887 | 3,482 | 3,876 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all folds, by 0.0043 to 0.0070.
- **Reason: Confirmed.** The two parts repair different questions, and beside the route corrections by destination for when gain nothing.

### Explanation
- Reason 1: the parts repair different questions.
  Test: each part alone and both, at the same penalties, against two separate questions.
  Result: confirmed, narrowly. Two conditions add 0.0038, the route 0.0075 and both 0.0092, which is 82% of the sum against a limit of 80%. The product alone leaves `<30` against `>30` unchanged (0.6226), and the route raises it to 0.6301. The product raises ROC-AUC of NO from 0.7007 to 0.7070, and the route then adds only 0.0004.
- Reason 2: the route replaces corrections for when.
  Test: corrections of the administrative columns, with and without the route.
  Result: confirmed. They gain 0.0041 without the route, on all folds, and -0.0002 beside it.
- Effects reproduced: the share of differences from home is 0.77 for whether and 0.51 for when, against 0.41 and 0.10 for two separate questions.
- Urgency against the product without a route: +0.0031 on average, but only on 3 of 5 folds, so no clear difference. At equal penalties it is +0.0028 on 4 of 5 folds. Against the route with one condition it is higher on all 5 folds (+0.0031).
- Against the product with corrections for when: ROC-AUC of `<30` +0.0013 and urgency +0.0023, each on 4 of 5 folds. No clear difference, with far fewer weights.

### Verified
Not needed. A verifier would be needed before calling this a final model.

### Ideas this raises
- Use this model in the join in the place of the two questions model, trained with it and not only joined through saved predictions.

## ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (ridge), 5 (model selection), 6 (kernels)
**Compared with:** ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share
**Direction:** Kernels built from what we found
**Researcher was in:** BROAD
**Motivated by:** the best kernel so far chose its width by urgency on a single inner split, and the winner jumped between 0.125 and 2. Any new similarity compared with it would also differ in this luck. A steady reference was more useful first than a new similarity.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold than with the settings chosen by urgency on one split.
- Why we expect it: (1) urgency depends on which side of a cut-off a few hundred patients fall, so it ranks settings partly by luck. Squared error uses every patient, so three splits agree. (2) The settings that lost were narrow and left patients with 4 or more earlier inpatient visits without neighbours, so these gain most.
- What result would prove it wrong: not higher on every fold. (1) is wrong if the three splits taken alone disagree about the width as often by squared error as by urgency. (2) is wrong if patients with 4 or more visits do not gain more than the others.

### Setup
- Input features: all columns. Numbers scaled, the rest one-hot, `?` its own category, categories under 50 training rows merged. Each column is multiplied by the square root of the size of its ridge weights (penalty 100).
- Model: RBF kernel ridge regression on three 0/1 targets.
- Training choices: the equations are solved by conjugate gradients. A rough copy of the kernel from 2,000 rows makes the steps larger, so 6 or 7 steps suffice. This changes speed, not the solution: the error calculated anew is at most 0.0008.
- Rows used: all. Time: 9 minutes on the laptop.
- Two things differ from the compared kernel: how the settings are chosen, and the final class choice. ROC-AUC isolates the first.

### Model selection
- What was being chosen: width, penalty, class factors.
- Values tried: widths 0.125, 0.25, 0.5, 1, 2 (times the typical squared distance); penalties 1, 3, 10, 30, 100.
- How the winner was picked: lowest squared error on 3 inner splits; factors by inner urgency.
- Winner in each of the 5 folds: width 1, penalty 3 on all. Factors for `>30`: 1.42, 1.42, 1.42, 1.53, 1.42; for `<30`: 3.96, 3.86, 4.16, 4.06, 4.06.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.485 | 0.496 | 0.490 | 0.477 | 0.480 | 0.481 |
| Urgency score, training | 0.538 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.004 | +0.007 | +0.007 | +0.004 | +0.001 | -0.001 |
| ROC-AUC <30, validation | 0.685 | 0.695 | 0.692 | 0.668 | 0.682 | 0.687 |
| ROC-AUC <30, training | 0.759 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share` | +0.001 | +0.001 | -0.002 | +0.003 | +0.001 | -0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.695 | 0.621 | 0.656 | - | 0.716 |
| >30 | 0.483 | 0.447 | 0.464 | - | 0.677 |
| <30 | 0.221 | 0.385 | 0.280 | 0.334 | 0.685 |

Macro-F1: 0.467. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,648 | 11,810 | 6,897 |
| >30 | 10,622 | 14,308 | 7,059 |
| <30 | 2,803 | 3,502 | 3,940 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rises on 3 folds and falls on 2 (average +0.0005).
- **Reason: Confirmed.** The choice is steadier, though the test passed narrowly, and frequent patients gain most.

### Explanation
- Reason 1: squared error chooses more steadily.
  Test: the width each inner split would choose alone.
  Result: the three splits disagree on 3 of 5 folds by squared error (only 0.5 or 1) and on 4 of 5 by urgency (0.25 to 1). Passed, but narrowly. The clearer sign is that the three splits together choose the same setting on every fold.
- Reason 2: frequent patients gain most.
  Test: change in ROC-AUC of `<30` with 4 or more earlier inpatient visits against fewer.
  Result: +0.0064, -0.0018, +0.1620, +0.1152, +0.0064 (average +0.058) against -0.0008. Larger on every fold, and huge on the two folds that had the narrow width. Confirmed.
- Why the overall ranking of `<30` hardly moves: the group is only 655 of about 18,300 visits per fold, and the setting is a compromise. Over the three classes penalty 3 is best, but on inner splits `<30` alone is ranked best at penalty 10 (0.6833 against 0.6810). NO gains on every fold (+0.0056), `>30` on 4 folds (+0.0046).
- Urgency: +0.0036 on average (+0.0071, +0.0070, +0.0043, +0.0011, -0.0013), and 0.4848 in total. With the old class choice both kernels have 0.4811, so the gain comes from the chosen cut-offs, not from the settings.
- Lead for the next test: a patient takes similarity from each kind of destination in nearly the same proportion as its share of the rows. Patients sent to a nursing facility take 58% from patients sent home, who are 59% of the rows.

### Verified
Not needed

### Ideas this raises
- Make the similarity depend on the destination (tested next).
- Give whether and when their own smoothness (tested below).

## ridge_then_kernel_ridge_regression_rbf_kernel_plus_rbf_kernel_within_each_destination__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_then_kernel_ridge_regression_rbf_kernel_plus_rbf_kernel_within_each_destination__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5, 6
**Compared with:** `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the general kernel")
**Direction:** Kernels built from what we found
**Researcher was in:** BROAD
**Motivated by:** the general distance seems to ignore the destination (58% of a nursing-facility patient's similarity comes from patients sent home), although weights per destination raised ROC-AUC of `<30` by 0.007 in logistic regression. A kernel for each question had no such direct sign of a fault.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the general kernel on every fold.
- Why we expect it: (1) the kernel K times (1 - s + s [same destination]) equals a common function plus a correction for each destination. The general distance cannot see that other columns change meaning, because it barely separates destinations. (2) The correction is the same thing logistic regression learned.
- What result would prove it wrong: not higher on every fold, or s = 0 wins. (1) is wrong if shuffled destinations gain half as much or more, or if patients not sent home are not ranked better within their destination. (2) is wrong if the changes correlate below 0.3 with those in logistic regression.

### Setup
- Input features: as in the general kernel, plus the six kinds of destination used in the logistic regression with corrections.
- Model: RBF kernel ridge with the similarity above. It stays valid: "same destination" is a valid kernel, and products and sums of valid kernels are valid. A patient's similarity to itself stays 1.
- Training choices: as in the general kernel. s = 0 gives exactly the general kernel.
- Rows used: all. Time: 31 minutes on the laptop.
- **Repeated run:** the gain was a surprise, so checks were added to `explain`. The scores are identical.

### Model selection
- What was being chosen: width, s, penalty, class factors.
- Values tried: widths 0.5, 1, 2; s = 0, 0.25, 0.5, 0.75; penalties 1, 3, 10, 30.
- How the winner was picked: lowest squared error on 3 inner splits.
- Winner in each of the 5 folds: width 1, s = 0.25, penalty 3 on all. Factors for `>30`: 1.42, 1.38, 1.45, 1.42, 1.38; for `<30`: 3.76, 3.67, 3.96, 3.96, 3.86.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.486 | 0.499 | 0.487 | 0.478 | 0.481 | 0.485 |
| Urgency score, training | 0.545 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.003 | -0.003 | +0.001 | +0.001 | +0.004 |
| ROC-AUC <30, validation | 0.685 | 0.696 | 0.691 | 0.669 | 0.681 | 0.687 |
| ROC-AUC <30, training | 0.768 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.001 | -0.001 | +0.001 | -0.001 | +0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.635 | 0.662 | - | 0.716 |
| >30 | 0.486 | 0.451 | 0.468 | - | 0.677 |
| <30 | 0.228 | 0.369 | 0.282 | 0.328 | 0.685 |

Macro-F1: 0.470. Accuracy: 0.541.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 31,351 | 11,681 | 6,323 |
| >30 | 11,086 | 14,413 | 6,490 |
| <30 | 2,922 | 3,543 | 3,780 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` changes by +0.0013, -0.0006, +0.0014, -0.0005, +0.0005 (average +0.0004).
- **Reason: Partly confirmed.** The destination does change other columns, but the claim that the general kernel cannot see this was rejected.

### Explanation
- Reason 1, tests planned:
  Shuffled destinations: ROC-AUC of `<30` falls to 0.6814, against 0.6846 without the new part and 0.6850 with the true one. Passed.
  Patients not sent home, ranked within their own kind: 0.6505 to 0.6535, higher on every fold. Passed.
- **The general kernel cannot see the destination's effect on other columns:** rejected.
  Test (added): take the destination out of the distance and give it a separate kernel that is only added. It can then shift a prediction but not change other columns.
  Result: ROC-AUC of `<30` falls from 0.6846 to 0.6783, on every fold, and within the kinds other than home from 0.6505 to 0.6297. So the general kernel already holds about 0.006, close to the 0.007 that corrections gave logistic regression.
- Why it holds it: an RBF kernel is a product of one factor per column, so every column is already combined with the destination. The proportions of similarity were a misleading sign. Few neighbours change sides, yet the small differences in similarity are enough for ridge regression to use.
- Reason 2: the correction is the one logistic regression learned.
  Test: correlation of the changes in the `<30` score.
  Result: 0.52 for the new part. For what the general kernel already holds (general minus "destination only added") it is 0.67. Confirmed.
- A separate kernel model for each destination (s = 1) is worse: 0.6831.
- Urgency 0.4859, +0.0012, folds disagree.

### Verified
Not needed

### Ideas this raises
- Open the general kernel to see what else it already holds (tested below).

## ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5, 6
**Compared with:** `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the general kernel")
**Direction:** Kernels built from what we found
**Researcher was in:** BROAD
**Motivated by:** the inner scores of the previous test: penalty 3 is best for NO, but `<30` is ranked best at 10. One similarity and one smoothness serve two questions. Column weights for each destination were the alternative, but the destination had just added little.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the general kernel on every fold.
- Why we expect it: (1) whether and when depend on different columns, so patients alike for one question are not alike for the other. (2) When is a weaker signal on fewer rows, so it needs a smoother function.
- What result would prove it wrong: not higher on every fold. (1) is wrong if exchanging the column weights does not lower `<30` against `>30` for the kernel of when on every fold. (2) is wrong if when does not choose a larger penalty or width on every fold.

### Setup
- Input features: as in the general kernel, but the column weights come from a ridge regression on the target of each question.
- Model: kernel 1 predicts returning on all rows. Kernel 2 predicts `<30` on returning patients. Both are cut to 0.01-0.99 and multiplied into three probabilities.
- Training choices: solver as in the general kernel.
- Rows used: all; kernel 2 uses returning patients.
- **Repeated run:** the first run tried widths from 0.5 up, and 0.5 won everywhere. Widths 0.125 and 0.25 were added and 8 removed. The winners and scores did not change.

### Model selection
- What was being chosen: width and penalty for each question; class factors.
- Values tried: widths 0.125 to 4; penalties 1 to 300.
- How the winner was picked: lowest squared error of each question on 3 inner splits.
- Winner in each of the 5 folds: whether (0.5, 3), when (0.5, 10) on all. Factors for `>30`: 1.49, 1.53, 1.53, 1.49, 1.49; for `<30`: 4.16, 4.37, 4.16, 4.26, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.485 | 0.494 | 0.491 | 0.477 | 0.480 | 0.484 |
| Urgency score, training | 0.540 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.002 | +0.001 | -0.001 | -0.000 | +0.003 |
| ROC-AUC <30, validation | 0.686 | 0.696 | 0.694 | 0.671 | 0.683 | 0.686 |
| ROC-AUC <30, training | 0.745 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.002 | +0.004 | +0.001 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.701 | 0.609 | 0.652 | - | 0.716 |
| >30 | 0.479 | 0.461 | 0.469 | - | 0.678 |
| <30 | 0.220 | 0.383 | 0.279 | 0.333 | 0.686 |

Macro-F1: 0.467. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,077 | 12,489 | 6,789 |
| >30 | 10,093 | 14,740 | 7,156 |
| <30 | 2,744 | 3,574 | 3,927 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rises on 4 folds and falls on one (average +0.0014).
- **Reason: Partly confirmed.** When needs more smoothing on every fold; a similarity built from each question's own columns was rejected.

### Explanation
- Reason 1: each question needs its own column weights.
  Test: exchange the weights of the two questions.
  Result: the kernel for when loses on only 4 folds (0.6302 to 0.6296 on average). Rejected.
  Both kernels rank slightly better with the common weights of the general kernel (whether 0.7169, when 0.6311, `<30` 0.6870) than with their own (0.7164, 0.6302, 0.6860).
- This is not because the questions use the same columns: their weights have a rank correlation of only 0.17, and they agree on 45% of a patient's 20 nearest among 1,000. A likely cause is noise, because the weights for when come from fewer rows and a weaker signal. That was not tested.
- Reason 2: when needs a smoother function.
  Test: the chosen settings.
  Result: penalty 10 against 3 at the same width, on all folds. Confirmed.
- Where the gain comes from: replacing only the kernel of when gives `<30` 0.6860, replacing only whether 0.6849, against 0.6847 for the general kernel.
- Curves and combinations matter for both questions: ridge regression reaches 0.6986 for whether and 0.6227 for when, against 0.7164 and 0.6302.
- Urgency 0.4849, +0.0001, folds disagree.

### Verified
Not needed

### Ideas this raises
- Two kernels with common column weights (used below).

## ridge_then_kernel_ridge_regression_rbf_kernel_cut_after_combinations_of_two_columns__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_then_kernel_ridge_regression_rbf_kernel_cut_after_combinations_of_two_columns__all_columns_one_hot_and_scaled_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2 (polynomial features), 5, 6 (polynomial and RBF kernels)
**Compared with:** `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the general kernel")
**Direction:** Kernels built from what we found
**Researcher was in:** FOCUS
**Motivated by:** two kernels built from our findings gained almost nothing, because the general one already held what the first added. Knowing what it holds says which similarities can still help. This was more useful than building a third one.

### Hypothesis
- What we expect: ROC-AUC of `<30` differs from the complete RBF kernel by less than 0.002 on every fold.
- Why we expect it: (1) exp(-|x-z|²/2s) = n(x) n(z) (1 + x·z/s + (x·z/s)²/2 + ...). At the winning width the later terms are small, so the kernel is almost a polynomial of degree 2. (2) What it holds beyond single columns is pairs, and those that matter most for `<30` include the destination.
- What result would prove it wrong: a difference of 0.002 or more on any fold. (1) is wrong if single columns alone lose less than 0.004, or if products of three gain on every fold. (2) is wrong if removing the pairs of the destination with other groups costs less `<30` ROC-AUC than removing all pairs without it.

### Setup
- Input features: as in the general kernel, centred.
- Model: the sum above, stopped after the squared term. It stays valid: powers of x·z are valid kernels, and so are positive sums of them and the product with n(x) n(z).
- Training choices: because the sum is finite, the finished model can be written out as one weight per column and per pair of columns. The written-out model matches its own predictions within 0.0035.
- Rows used: all. Time: 47 minutes on the laptop, above the 30-minute limit, because of 12 extra kernels per fold in `explain`.

### Model selection
- What was being chosen: width, penalty, class factors.
- Values tried: widths 0.25 to 4; penalties 1 to 100.
- How the winner was picked: lowest squared error on 3 inner splits.
- Winner in each of the 5 folds: width 2, penalty 1 on all. Penalty 1 is the lowest tried; at a third of it the validation error was higher. Factors for `>30`: 1.45, 1.42, 1.49, 1.49, 1.42; for `<30`: 4.16, 3.86, 4.06, 4.16, 4.06.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.485 | 0.493 | 0.491 | 0.477 | 0.482 | 0.481 |
| Urgency score, training | 0.527 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.003 | +0.001 | -0.001 | +0.002 | +0.000 |
| ROC-AUC <30, validation | 0.681 | 0.692 | 0.688 | 0.665 | 0.678 | 0.684 |
| ROC-AUC <30, training | 0.745 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.003 | -0.004 | -0.003 | -0.003 | -0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.612 | 0.651 | - | 0.714 |
| >30 | 0.482 | 0.454 | 0.467 | - | 0.675 |
| <30 | 0.219 | 0.387 | 0.280 | 0.336 | 0.681 |

Macro-F1: 0.466. Accuracy: 0.531.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,195 | 12,074 | 7,086 |
| >30 | 10,436 | 14,519 | 7,034 |
| <30 | 2,769 | 3,510 | 3,966 |

### Status
- **Prediction: Refuted.** The cut kernel ranks `<30` worse by 0.0027 to 0.0037 on every fold.
- **Reason: Partly confirmed.** Pairs, above all with the destination, carry most of the gain; combinations of three columns also matter a little.

### Explanation
- Reason 1: hardly anything beyond pairs.
  Test: stop the sum earlier or later, at the same width, each at the better of the same three penalties (taken on the validation fold, equally for all).

| Kernel stops after | ROC-AUC `<30` | ROC-AUC NO |
|---|---|---|
| Single columns | 0.6761 | 0.7024 |
| Two columns | 0.6832 | 0.7138 |
| Three columns | 0.6843 | 0.7151 |
| Never (RBF) | 0.6844 | 0.7152 |

  Result: pairs bring 0.0071 of the 0.0083 for `<30`. Three columns gain on every fold at equal penalty, so "hardly anything beyond pairs" is rejected. Beyond three nothing is left. No patient needs a "twin" that resembles them in many columns.
- Reason 2: pairs with the destination matter most for `<30`.
  Test: remove groups of pairs from the opened model.

| Removed | NO | `>30` | `<30` |
|---|---|---|---|
| All pairs | -0.0142 | -0.0170 | -0.0121 |
| Destination with other groups | -0.0032 | -0.0025 | **-0.0063** |
| All pairs without the destination | **-0.0097** | **-0.0127** | -0.0043 |

  Result: larger for `<30` on every fold, and the opposite for NO and `>30` on every fold. Confirmed.
- So the kernel itself separates the two questions: whether rests on pairs without the destination, `<30` on pairs with it.
- Single groups of pairs that matter most. For `<30`: destination with way of recording (-0.0028), earlier visits among themselves, which includes their curves (-0.0027), destination with diagnoses and with earlier visits (-0.0009 each). For NO: way of recording within itself (-0.0030).
- "Without the destination" includes pairs inside one group, and therefore also curves of single columns.
- Urgency 0.4847, no clear difference (-0.0001).

### Verified
Not needed

### Ideas this raises
- Let the kernel see counted evidence of pairs with the destination (tested next).

## naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 4 (naive Bayes), 5, 6
**Compared with:** `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the general kernel"); categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Kernels built from what we found
**Researcher was in:** FOCUS
**Motivated by:** pairs with the destination carry most of what combinations give for `<30`. An RBF kernel treats any two different diagnoses as equally unlike, so it learns each rare combination from its own few patients. Naive Bayes counts these pairs. Dropping pairs that do not matter was the alternative, but could only remove noise.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the general kernel on every fold.
- Why we expect it: (1) patients with different values become neighbours if their pairs with the destination have meant the same, so rare combinations borrow from others. (2) The pair matters, not the description of values by evidence.
- What result would prove it wrong: not higher on every fold. (1) is wrong if patients whose first diagnosis and destination were seen together fewer than 30 times do not gain more than the others. (2) is wrong if evidence of single columns gives half of the gain or more.

### Setup
- Input features: those of the general kernel, plus two numbers for each pair of the destination with another column: evidence for `<30` against `>30`, and for `>30` against NO. These 86 columns are scaled, and all columns are multiplied by the root of their ridge weights.
- Model: naive Bayes counts the evidence (caution 10); the general RBF kernel ridge uses it in its distance.
- Training choices: a training patient's evidence is counted without the patients of the same inner part.
- Rows used: all.
- **Repeated run:** a check was wrong. In the version with evidence of single columns, columns with one value varied by rounding only (1e-7). Scaling them put every new patient far from all others. Corrected; the main model's scores are identical. Two checks about NO were added.

### Model selection
- What was being chosen: width, penalty, class factors.
- Values tried: widths 0.5, 1, 2; penalties 1, 3, 10, 30.
- How the winner was picked: lowest squared error on 3 inner splits.
- Winner in each of the 5 folds: width 1, penalty 3 on all. Factors for `>30`: 1.45, 1.45, 1.45, 1.42, 1.49; for `<30`: 4.06, 4.16, 4.06, 4.06, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.494 | 0.491 | 0.475 | 0.479 | 0.480 |
| Urgency score, training | 0.552 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.001 | +0.001 | -0.002 | -0.000 | -0.000 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.001 | +0.010 | +0.003 | +0.008 | +0.003 |
| ROC-AUC <30, validation | 0.687 | 0.697 | 0.697 | 0.670 | 0.684 | 0.687 |
| ROC-AUC <30, training | 0.772 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.005 | +0.002 | +0.002 | +0.000 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_pairs_with_discharge_destination_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.004 | +0.004 | -0.005 | +0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.694 | 0.616 | 0.652 | - | 0.713 |
| >30 | 0.481 | 0.446 | 0.463 | - | 0.674 |
| <30 | 0.220 | 0.390 | 0.281 | 0.337 | 0.687 |

Macro-F1: 0.465. Accuracy: 0.531.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,379 | 11,901 | 7,075 |
| >30 | 10,636 | 14,252 | 7,101 |
| <30 | 2,780 | 3,473 | 3,992 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds (+0.0018, +0.0051, +0.0023, +0.0024, +0.0002; average +0.0024).
- **Reason: Partly confirmed.** The pairs matter, not the description by evidence; borrowing strength for rare combinations was rejected.

### Explanation
- Reason 1: rare combinations gain most.
  Test: gain in ROC-AUC of `<30` by how often the first diagnosis was seen with the destination.
  Result: under 30 times +0.0015, 30 to 299 times +0.0032, 300 or more +0.0028. Rejected.
- Reason 2: pairs, not the description by evidence.
  Test: evidence of single columns instead.
  Result: 0.6818, below the general kernel (0.6846). Confirmed.
- What the evidence does instead: if it is only added to the similarity (it shifts a prediction but does not decide who is alike), ROC-AUC of `<30` is still 0.6861. So about 0.0015 of the 0.0024 is a simple shift, and only 0.0009 comes from resemblance.
- **Surprise: NO is ranked worse on every fold** (-0.0027).
  Taking weight from the original columns: rejected. With their old weights kept, NO stays at 0.7132 (0.7131 with this model).
  Evidence makes up 46% of all squared distance. The next experiment shows that this space is what harms whether.
- Urgency 0.4841: -0.0007 against the general kernel (folds disagree), +0.0050 against naive Bayes with the same pairs (all folds).

### Verified
Not needed

### Ideas this raises
- Give the evidence only to the kernel for when (tested next).

## naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 4, 5, 6
**Compared with:** ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` ("the general kernel")
**Direction:** Kernels built from what we found
**Researcher was in:** FOCUS
**Motivated by:** evidence of pairs helped `<30` against `>30` and hurt NO, and two kernels gained only through their own smoothness and ranked better with common column weights. Each finding points to where it belongs. Repairing the evidence for NO was the alternative, but whether depends mostly on other pairs.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of the two kernels without evidence on every fold.
- Why we expect it: (1) this evidence is about when. (2) In the kernel for whether it does harm, because a training patient's evidence is counted on fewer patients than a new one's, and a strong model of whether learns this difference.
- What result would prove it wrong: not higher on every fold. (1) is wrong if the kernel for when, all else equal, is not better with the evidence on every fold. (2) is wrong if the evidence harms whether as much or more when it is counted on one half of the patients and the kernel trained on the other.

### Setup
- Input features: whether uses the columns of the general kernel. When also uses the evidence of pairs with the destination. Column weights are the common ones, learned with all three classes.
- Model: two RBF kernel ridge regressions, joined as in the kernel by question.
- Training choices: as in the compared kernels.
- Rows used: all; when uses returning patients.
- Two things change against the kernel by question: the evidence and the common weights. The first check separates them.
- **Repeated run:** reason 2 was rejected, so a check for another reason was added. The scores are identical.

### Model selection
- What was being chosen: width and penalty for each question; class factors.
- Values tried: widths 0.25, 0.5, 1, 2; penalties 1 to 100.
- How the winner was picked: lowest squared error of each question on 3 inner splits.
- Winner in each of the 5 folds: whether (0.5, 3), when (2, 3) on all. Width 2 is the largest tried and was not extended. Factors for `>30`: 1.53, 1.49, 1.53, 1.49, 1.45; for `<30`: 4.37, 4.26, 4.26, 4.26, 4.06.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.486 | 0.495 | 0.494 | 0.477 | 0.480 | 0.485 |
| Urgency score, training | 0.537 | - | - | - | - | - |
| Urgency score minus `ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.003 | +0.001 | +0.000 | +0.002 |
| Urgency score minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.002 | +0.003 | +0.000 | +0.005 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.003 | +0.000 | -0.000 | +0.004 |
| ROC-AUC <30, validation | 0.689 | 0.700 | 0.697 | 0.676 | 0.686 | 0.688 |
| ROC-AUC <30, training | 0.738 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__all_columns_one_hot_and_scaled_times_root_of_ridge_weights_of_each_question__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.003 | +0.005 | +0.003 | +0.001 |
| ROC-AUC <30 minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.000 | +0.006 | +0.002 | +0.001 |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.005 | +0.008 | +0.004 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.701 | 0.611 | 0.653 | - | 0.717 |
| >30 | 0.477 | 0.458 | 0.467 | - | 0.679 |
| <30 | 0.223 | 0.389 | 0.283 | 0.338 | 0.689 |

Macro-F1: 0.468. Accuracy: 0.533.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,174 | 12,531 | 6,650 |
| >30 | 10,140 | 14,652 | 7,197 |
| <30 | 2,731 | 3,533 | 3,981 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds (average +0.0034), and also against the two other kernels.
- **Reason: Partly confirmed.** The evidence is about when; it harms whether by taking up distance, not through the way it is counted.

### Explanation
- Reason 1: the evidence is about when.
  Test: each kernel with and without it, same settings.
  Result: when 0.6292 to 0.6331, higher on every fold. Whether 0.7169 to 0.7132, lower on every fold. For `<30`: no evidence 0.6856, only in when 0.6894, only in whether 0.6853, in both 0.6880. Confirmed.
- **Evidence counted differently for training and new patients:** rejected. Counted on one half and trained on the other, it harms whether by 0.0045. That is no less than the 0.0037 with all rows, or the 0.0045 when both use the same half.
- Reason found instead: evidence takes up distance that whether needs for other columns.
  Test (added): give every patient the evidence of another one, or let the true evidence count for a tenth of its squared distance.
  Result for whether: other patients' evidence 0.7075, true evidence 0.7132, a tenth 0.7166, none 0.7169. The harm nearly vanishes when the evidence takes up little room, and pure noise harms more. Confirmed.
- For when, a tenth of the evidence is as good as all of it (0.6331), and other patients' evidence is harmful (0.6223). **An RBF kernel pays for every column in the distance, useful or not.** That also explains why multiplying columns by their importance was needed in the first place.
- Against the other kernels, ROC-AUC of `<30`: +0.0048 over the general kernel and +0.0024 over evidence for all, both on all folds.
- Urgency 0.4862: +0.0013 over the kernel by question (all folds) and +0.0022 over evidence for all (all folds). Against the general kernel +0.0014, folds disagree.

### Verified
Not needed

### Ideas this raises
- Does it add something to the best joined model? (tested next)
- Choose how much room the evidence gets.

## naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Names used here:** "general kernel" is `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "best joined model" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** experiments/naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 4, 5, 6
**Compared with:** `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` ("the best joined model"); naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Kernels built from what we found
**Researcher was in:** FOCUS
**Motivated by:** `kernels_built_from_findings__by_what_they_add_to_the_best_joined_model_and_to_its_parts`: two models came close to the best model of three kinds, but with weights learned from models that had seen the scored patients. This is the honest version. Adding the kernel to the three parts was the alternative, but it gained only 0.001 and makes the model harder to explain.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher than that of each of the two models alone on every fold. No clear difference in urgency from the best joined model.
- Why we expect it: (1) they know different things and do not only cancel noise: naive Bayes gives each pair of columns its own weight, the kernel compares whole patients. (2) Both questions need both models.
- What result would prove it wrong: not higher than both on every fold. (1) is wrong if joining the kernel with the general kernel gains half as much or more. (2) is wrong if either model gets less than a fifth of the weight in either question on any fold.

### Setup
- Input features: those of the two parts.
- Model: naive Bayes with 300 chosen pairs (smoothing in proportion to class sizes), and the kernel by question with evidence. For each question a logistic regression joins their log-odds, with a penalty that pulls towards equal weights. The method is that of the best joined model.
- Training choices: joining weights and cut-offs are learned from predictions for training patients whom the inner models had not seen (3 splits). The kernel settings are fixed at whether (0.5, 3) and when (2, 3), which won the inner choice in all 5 folds of the previous experiment. Naive Bayes has the fixed settings of the earlier joins.
- Rows used: all. Time: 12 minutes on the PC.

### Model selection
- What was being chosen: the penalty of the join for each question; class factors.
- Values tried: C = 0.00001 to 1.
- How the winner was picked: lowest log loss on 5 inner splits; factors by inner urgency.
- Winner in each of the 5 folds: whether 0.00001, 0.00001, 0.00001, 0.001, 0.00001; when 0.00001, 0.01, 0.00001, 0.1, 0.1. The smallest value means practically equal weights. Factors for `>30`: 1.42, 1.49, 1.42, 1.49, 1.49; for `<30`: 4.06, 4.26, 4.06, 4.26, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.489 | 0.501 | 0.493 | 0.481 | 0.484 | 0.487 |
| Urgency score, training | 0.555 | - | - | - | - | - |
| Urgency score minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.002 | -0.002 | +0.000 | +0.001 | +0.001 |
| Urgency score minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.006 | -0.001 | +0.004 | +0.004 | +0.002 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.005 | +0.006 | +0.004 | +0.004 | +0.009 |
| ROC-AUC <30, validation | 0.692 | 0.703 | 0.698 | 0.680 | 0.689 | 0.691 |
| ROC-AUC <30, training | 0.756 | - | - | - | - | - |
| ROC-AUC <30 minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.000 | +0.000 | +0.001 | +0.001 | -0.001 |
| ROC-AUC <30 minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.002 | +0.003 | +0.003 | +0.003 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.006 | +0.004 | +0.004 | +0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.699 | 0.627 | 0.661 | - | 0.719 |
| >30 | 0.486 | 0.450 | 0.467 | - | 0.682 |
| <30 | 0.226 | 0.389 | 0.286 | 0.340 | 0.692 |

Macro-F1: 0.471. Accuracy: 0.539.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,966 | 11,827 | 6,562 |
| >30 | 10,517 | 14,385 | 7,087 |
| <30 | 2,832 | 3,430 | 3,983 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` beats the kernel (+0.0029) and naive Bayes (+0.0051) on all folds, and urgency ties with the best model.
- **Reason: Confirmed.** Another kernel as partner gives only a third of the gain, and both questions use both models about equally.

### Explanation
- Reason 1: different knowledge, not only less noise.
  Test: join the kernel with the general kernel instead.
  Result: ROC-AUC of `<30` rises from 0.6894 to 0.6903 instead of 0.6923, or 31% of the gain. NO does not rise at all (0.7169, against 0.7192 with naive Bayes). Confirmed.
- Reason 2: both questions need both models.
  Test: shares of the weight.
  Result: naive Bayes gets 0.49 to 0.50 for whether and 0.41 to 0.50 for when. Confirmed. If one question is answered by one model only, ROC-AUC of `<30` falls to between 0.6896 and 0.6912.
- Against the best joined model: urgency 0.4892, difference -0.0002 (-0.0021, -0.0020, +0.0001, +0.0015, +0.0015). ROC-AUC of `<30` +0.0003 (folds disagree), NO -0.0004 (lower on all folds). Accuracy is 0.5386; the difference in accuracy per fold is at most 0.005, below the margin of 0.0143. This is a tie, not a win.
- Against the parts, urgency: +0.0055 over naive Bayes (all folds) and +0.0029 over the kernel (not on fold 2, -0.0006).
- By group, against the best joined model: patients sent to rehabilitation are ranked better on every fold (0.6804 against 0.6569), but there are only about 360 per fold and this was not predicted. Other groups are about the same.

### Verified
**Holds, with one correction** (25 December 2026; the conclusion was that this is a sound choice as the final model).
- **Settings fitted to these folds:** holds. Chosen again inside the training folds, urgency is 0.4891 instead of 0.4892 (-0.0010, 0.0000, +0.0006, -0.0007, +0.0006). None of 27 one-step moves costs more than 0.0016 on average. Slight optimism of about 0.0005, almost all from fold 4. (`verifications/settings_of_naive_bayes_joined_with_kernels_are_not_fitted_to_the_folds__by_one_step_moves_and_choice_inside_training_on_fold_1.py`, `verifications/settings_of_naive_bayes_joined_with_kernels_are_not_fitted_to_the_folds__by_one_step_moves_and_choice_inside_training_on_folds_2_and_3.py`, `verifications/settings_of_naive_bayes_joined_with_kernels_are_not_fitted_to_the_folds__by_one_step_moves_and_choice_inside_training_on_folds_4_and_5.py`)
- **Leak or mistake:** none found. With a random class for every patient, ROC-AUC on validation is 0.494 to 0.514 (folds 1 and 2). The check is weak for naive Bayes, where the reading of the code counts more. (`verifications/naive_bayes_joined_with_kernels_has_no_leak__by_random_classes_given_to_whole_patients.py`)
- **Simpler models:** it beats every simpler saved model on all folds except its own kernel part, `naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` (+0.0057, -0.0006, +0.0035, +0.0042, +0.0020), so by our rule that is "no clear difference"; patients drawn again give +0.0009 to +0.0050, and it wins 8 of 10 new folds. (`verifications/no_simpler_model_does_as_well_as_naive_bayes_joined_with_kernels__by_saved_predictions_of_all_models_and_luck_of_the_winner.py`, `verifications/no_simpler_model_does_as_well_as_naive_bayes_joined_with_kernels__by_new_folds.py`)
- **Correction:** the joining regression is not needed. A plain average of the two parts ties (0.4889; on 10 new folds the join is ahead by 0.0001 to 0.0002, winning 6).
- **Not shown:** design choices were made while looking at these patients; only the test file can measure that.

### Ideas this raises
- Does it lose less than the best joined model on ways of recording it never saw?

## multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** experiments/multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled_plus_levels_of_diagnosis_codes_in_icd9_order__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties, feature maps), 3 (cut-offs), 5 (validation), 9 (networks)
**Compared with:** `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
**Direction:** Is the data the limit, or our methods?
**Researcher was in:** FOCUS
**Motivated by:** `what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it`: what boosting (not taught, comparison only) adds falls to 15% without the order of the codes, to 48% without diagnoses, and to 34% with pairs only. Networks can combine any number of columns, so they lack only the order. Triples for naive Bayes would change the second gap without the first.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than for the same networks without the levels on every fold.
- Why we expect it: a single code has too few patients to learn how its meaning changes with other columns. Neighbours in ICD-9 are related illnesses and can share this. Sharing did not help codes alone, so the gain must come through combinations.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if levels in random order gain half as much or more, or if networks without a hidden layer gain as much.

### Setup
- Input features: all columns one-hot (values under 50 rows merged; "?" is a value like any other) and numbers standardised, as in the compared model. New: for each diagnosis up to 19 columns of 0/1, "is the code at or above this limit". Limits hold equal shares of the training rows. V codes follow the numbers, then E codes; a missing diagnosis gets 0 everywhere.
- Model: 16 networks from different random starts, probabilities averaged.
- Training choices: identical to the compared model.
- Rows used: all

### Model selection
- What was being chosen: hidden layers, learning rate, penalty, epochs; then the cut-offs.
- Values tried: 4 layouts x rates 0.05 to 0.2 x penalties 0.0001 to 0.003, widened at the edge.
- How the winner was picked: held-out cross-entropy on 3 inner splits; cut-offs by inner urgency.
- Winner in each of the 5 folds (rate 0.2 in all): [64], penalty 0.001, 25 epochs; [2048], 0.003, 23; [1024, 256], 0.003, 21; [1024, 256], 0.003, 23; [512, 128], 0.003, 23.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.494 | 0.486 | 0.477 | 0.479 | 0.475 |
| Urgency score, training | 0.506 | - | - | - | - | - |
| Urgency score minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.002 | -0.007 | +0.002 | +0.003 | -0.005 |
| ROC-AUC <30, validation | 0.683 | 0.691 | 0.691 | 0.667 | 0.681 | 0.683 |
| ROC-AUC <30, training | 0.705 | - | - | - | - | - |
| ROC-AUC <30 minus `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.001 | -0.004 | -0.003 | -0.001 | +0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.704 | 0.598 | 0.646 | - | 0.716 |
| >30 | 0.477 | 0.457 | 0.466 | - | 0.677 |
| <30 | 0.212 | 0.391 | 0.275 | 0.334 | 0.683 |

Macro-F1: 0.462. Accuracy: 0.526.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,512 | 12,566 | 7,277 |
| >30 | 9,710 | 14,624 | 7,655 |
| <30 | 2,714 | 3,526 | 4,005 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` fell on 4 folds and rose by 0.0002 on the fifth (average -0.0019); urgency shows no clear difference.
- **Reason: Rejected.** With equal settings the levels gain nothing; a stronger chosen penalty explains the loss.

### Explanation
- **Neighbouring codes share their meaning in combinations:** rejected. Test: same settings, 8 starts, three inputs. ROC-AUC of `<30`: codes only 0.6825, ICD-9 order 0.6826, random order 0.6820. Log loss with the order is slightly worse (0.8595 against 0.8591). Without a hidden layer: 0.6746, 0.6746, 0.6744.
- **The stronger penalty causes the loss:** confirmed by `levels_of_diagnosis_codes_in_networks__by_the_weaker_penalty_of_networks_that_see_codes_only`. Penalty 0.003 instead of 0.001 costs 0.0048 on all folds. Also with 0.001 the levels do not help (-0.0008, higher on 1 fold).
- **It closes the gap to boosting:** rejected. Joined with the best model it changes log loss by -0.00005. Boosting still adds 0.00097 afterwards, against 0.00099 before.

### Verified
Not needed

### Ideas this raises
- None for networks.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4 (naive Bayes, smoothing), 5
**Compared with:** `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
**Direction:** Is the data the limit, or our methods?
**Researcher was in:** FOCUS
**Motivated by:** `what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it`: what boosting (not taught, comparison only) adds falls to 15% without the order of the codes. Naive Bayes holds half of the weight in the best model, and its pairs with diagnoses are what the other parts lack, but it counts every code by itself. Here the pairs can be read, so it can be seen whether ranges are used.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than without the ranges on every fold.
- Why we expect it: a pair of a single code and another value holds few patients, so its evidence is mostly pulled to zero. A range holds about 5% of patients, so its pairs can be counted well.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if ranges in random order gain half as much or more, or if the ranges gain as much without their pairs.

### Setup
- Input features: as in the compared model, plus one column per diagnosis with its range (20 ranges of equal size in ICD-9 order, limits from the training rows, "?" kept as its own value). The ranges take part in the search for pairs.
- Model: evidence of columns and of chosen pairs, one weight each, by a logistic regression.
- Training choices: identical to the compared model, including smoothing in proportion to class sizes.
- Rows used: all

### Model selection
- What was being chosen: caution, number of pairs, penalty on pairs; then the cut-offs.
- Values tried: 10, 50; 10, 30, 100, 300; 0.0001, 0.001, 0.01.
- How the winner was picked: urgency on 3 inner splits, as in the compared model.
- Winner in each of the 5 folds: caution 10, 10, 10, 10, 50; pairs 100, 300, 300, 300, 300; penalty 0.001 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.496 | 0.490 | 0.476 | 0.482 | 0.479 |
| Urgency score, training | 0.555 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | +0.003 | -0.001 | +0.002 | +0.001 |
| ROC-AUC <30, validation | 0.688 | 0.698 | 0.694 | 0.677 | 0.686 | 0.684 |
| ROC-AUC <30, training | 0.759 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | +0.000 | +0.001 | +0.001 | +0.000 | +0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.615 | 0.653 | - | 0.714 |
| >30 | 0.480 | 0.459 | 0.469 | - | 0.677 |
| <30 | 0.221 | 0.378 | 0.279 | 0.331 | 0.688 |

Macro-F1: 0.467. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,332 | 12,335 | 6,688 |
| >30 | 10,348 | 14,677 | 6,964 |
| <30 | 2,802 | 3,568 | 3,875 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rose on all 5 folds, but only by 0.0005; urgency shows no clear difference (+0.0007).
- **Reason: Confirmed.** Random order gains nothing, and neither do ranges without their pairs.

### Explanation
- Reason: related codes can be counted together in pairs.
  Test: same settings, ROC-AUC of `<30`.
  Result: codes only 0.6872; ranges in ICD-9 order 0.6877 (higher on all folds); ranges in random order 0.6869; ranges without their pairs 0.6872. Confirmed, but tiny. 15 to 65 of the chosen pairs contain a range, first of all range of `diag_1` with discharge destination, in every fold.
- **It closes the gap to boosting:** rejected. Joined with the best model it changes log loss by 0.00001. Boosting still adds 0.0010 on all folds.

### Verified
Not needed

### Ideas this raises
- The order is real information, but naive Bayes already gets most of it from the codes.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_and_of_chosen_triples__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_and_of_chosen_triples__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4, 5
**Compared with:** `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
**Direction:** Is the data the limit, or our methods?
**Researcher was in:** FOCUS
**Motivated by:** boosting limited to pairs is nearly as good alone but adds only a third as much to the best model, and the order of the codes did not close the gap. Counting triples is the direct way to give a taught model the other candidate.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than with pairs only on every fold.
- Why we expect it: what three columns say only together is real information that pairs cannot express, and it is what boosting adds to the best model.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if chosen triples agree with the errors of the pairs model on validation patients in no more than half of the cases, or if boosting still adds at least two thirds of what it added before.

### Setup
- Input features: columns and pairs as in the compared model. New: evidence of a triple = log of (seen + 30) / (expected from its three pairs + 30) within each class, centred over the classes. For triples only, numbers and diagnoses (place in ICD-9, missing as -1) are cut into at most 10 ranges, and values under 1.5% of rows are merged.
- Model: a logistic regression gives one weight to each column, pair and triple.
- Training choices: all 4,495 triples of the usable columns are screened by how well their evidence, counted on other patients, agrees with the errors of the pairs model. Pairs are fixed at caution 10, 300 pairs, penalty 0.001, which the compared model chose in most folds.
- Rows used: all

### Model selection
- What was being chosen: number of triples and their penalty; then the cut-offs.
- Values tried: 30, 100, 300; 0.001, 0.01.
- How the winner was picked: log loss on 3 inner splits. (The compared model used urgency.)
- Winner in each of the 5 folds: 300 and 0.01 in all, **both at the edge of the range**, which was not widened. The inner gain is small: log loss 0.85946 against 0.85977 without triples.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.485 | 0.496 | 0.489 | 0.477 | 0.481 | 0.483 |
| Urgency score, training | 0.575 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | -0.000 | +0.002 | -0.000 | +0.001 | +0.005 |
| ROC-AUC <30, validation | 0.688 | 0.698 | 0.693 | 0.676 | 0.686 | 0.687 |
| ROC-AUC <30, training | 0.776 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | -0.000 | +0.000 | +0.000 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.615 | 0.654 | - | 0.715 |
| >30 | 0.482 | 0.449 | 0.465 | - | 0.678 |
| <30 | 0.218 | 0.390 | 0.280 | 0.337 | 0.688 |

Macro-F1: 0.466. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,333 | 12,013 | 7,009 |
| >30 | 10,309 | 14,361 | 7,319 |
| <30 | 2,795 | 3,450 | 4,000 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rose on 4 folds and fell by 0.00004 on fold 2 (average +0.0008).
- **Reason: Partly confirmed.** Triples hold a little real information, but it is not what boosting adds to the best model.

### Explanation
- Reason, first part: triples hold information that pairs cannot express.
  Test: agreement of the 300 chosen triples with the errors of the pairs model on validation patients.
  Result: 53%, 59%, 56%, 54% and 61% agree (chance: 50%), mean z 0.17 to 0.27. Weakly confirmed; the triples overlap, so they are not 300 independent checks. With the same settings, triples lower log loss on all 5 folds (0.8576 to 0.8572) and raise ROC-AUC of `<30` by 0.0002. So part of the +0.0008 against the compared model comes from fixing the settings of the pairs, mainly in fold 5.
- Reason, second part: triples are what boosting adds.
  Test: join with the best model, then add boosting.
  Result: rejected. The triples change the best model's log loss by 0.00001. Boosting still adds 0.00101, against 0.00099 before.
- Among the best triples of every fold are administrative ones: admission source with payer and admission type or discharge destination.

### Verified
Not needed

### Ideas this raises
- More triples with a stronger penalty, since both settings ended at the edge; the size of the gain suggests little.

## logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2 (penalties), 3 (logistic regression), 5 (model selection)
**Compared with:** logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Is the preprocessing good enough?
**Researcher was in:** FOCUS
**Motivated by:** `what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models`: apart from extreme visit counts, the clearest fault of the plain model is the discharge destination. It expects 7 of 100 patients who died to return. The 0/1 column is there, but its small variance lets the common penalty hold its weight back. The visit counts were the alternative, but logarithms and ranges had already been tried for them.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold, by 0.0005 to 0.004. Urgency differs by less than 0.003.
- Why we expect it: numbers have variance 1, while a 0/1 column of a rare value has a variance near 0. One penalty therefore holds back the large effects of rare destinations as much as the small noisy effects of hundreds of diagnosis codes.
- What result would prove it wrong: ROC-AUC of `<30` not higher on some fold. The reason is wrong if any of these is true:
  - destinations do not get a larger scale than diagnoses on every fold
  - putting destinations back to the common scale loses less than half of the log loss gain
  - patients who died are still expected to return in more than 3 of 100 cases

### Setup
- Input features: those of the compared model (8 numbers standardised, the rest one-hot, `?` its own category, categories under 50 rows merged). Each of six families of columns is then multiplied by one scale: destination, diagnoses, administrative, treatment and tests, person, numbers. A larger scale means a weaker penalty.
- Model: softmax logistic regression with factors per class
- Training choices: scales chosen by inner log loss, because it changes smoothly. C and factors chosen by inner urgency, as in the compared model.
- Rows used: all

### Model selection
- What was being chosen: six scales, then C, then two factors
- Values tried: each scale 3 times smaller or larger, repeated while it helped, within 1/30 to 30, two rounds, at C = 0.03. C from 0.001 to 0.3.
- How the winner was picked: inner log loss for scales, inner urgency for C and factors, 3 inner splits
- Winner in each of the 5 folds:
  - destination 27 in all folds (the largest value allowed)
  - diagnoses 1 and administrative 1 in all folds
  - treatment and tests 0.33 in all folds
  - person 0.33, 0.33, 0.33, 1, 9
  - numbers 0.33, 1, 0.33, 0.33, 0.33
  - C 0.03, 0.03, 0.01, 0.03, 0.03

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.482 | 0.480 | 0.469 | 0.474 | 0.473 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.002 | +0.003 | +0.000 | +0.003 |
| ROC-AUC <30, validation | 0.678 | 0.689 | 0.688 | 0.664 | 0.673 | 0.678 |
| ROC-AUC <30, training | 0.697 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | +0.002 | +0.004 | -0.000 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.612 | 0.647 | - | 0.702 |
| >30 | 0.472 | 0.429 | 0.449 | - | 0.663 |
| <30 | 0.212 | 0.385 | 0.273 | 0.330 | 0.678 |

Macro-F1: 0.456. Accuracy: 0.522.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,185 | 11,975 | 7,195 |
| >30 | 10,803 | 13,715 | 7,471 |
| <30 | 2,950 | 3,354 | 3,941 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` rises on 4 folds and is unchanged to slightly lower on fold 4 (average +0.0017).
- **Reason: Confirmed.** Destinations were held back by the common penalty; diagnoses were not, and all three tests passed.

### Explanation
- Reason: one common penalty holds back rare destinations.
  Test 1: scales of destinations and diagnoses.
  Result: 27 against 1 on all folds. A larger scale for diagnoses makes the inner log loss worse on every fold. Confirmed.
  Test 2: put only the destinations back to scale 1.
  Result: log loss 0.8707, against 0.8691 for this model and 0.8705 with one common scale at C = 0.03. The whole gain is lost. Giving only the destinations their scale keeps it (0.8692). Confirmed.
  Test 3: expected returns of patients who died.
  Result: 0.26 of 100, against 5.4 with a common scale at C = 0.03 and 10.8 at C = 0.01. Hospice: 11.3 expected and 11.2 observed, against 20.2 with a common scale at C = 0.03. Confirmed.
- **A weaker penalty for everything does not replace this:** at C = 0.3 the dead are nearly right (1.0), but ROC-AUC of `<30` falls from 0.6771 to 0.6716, because the diagnoses are freed too.
- **Giving every column variance 1 is worse:** ROC-AUC of `<30` is 0.668 to 0.673 at four penalties. It frees all rare columns, also the noisy ones. Leaving 0/1 columns unscaled is the better simple choice.
- **Why urgency hardly moves** (+0.0013 on average, lower on fold 1): most of the repaired errors concern patients who died or went to hospice. I expect these to be predicted NO either way, but did not test it.
- The winning scale of destinations is at the edge of the range. The last step from 9 to 27 improved the inner log loss by under 0.00003, so a wider range should not matter.
- The solver reported 5 times that it stopped at 3,000 iterations. I did not check which fits these were.
- Error rate: the accuracy difference (0.002) is far below the margin (0.014), so a winner here may be luck.

- The run took 123 minutes, because the search for scales was not timed on one fold first.

### Verified
Not needed

### Ideas this raises
- None beyond the later tests of this direction.

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_summaries_of_drugs_visits_and_care_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_summaries_of_drugs_visits_and_care_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4 (naive Bayes), 5
**Compared with:** categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Is the preprocessing good enough?
**Researcher was in:** BROAD
**Motivated by:** `what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models`: summaries added nothing to the finished best model, but they had one weight each, so what a summary says together with another column could not show. A model that searches pairs is the direct test. Networks were the alternative, but there one cannot see which combination uses a summary.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold, by 0.0005 to 0.003.
- Why we expect it: a pair of a summary and another column stands for a combination of three or more original columns, which this model cannot count otherwise.
- What result would prove it wrong: equal or lower on some fold. The reason is wrong if the model keeps half or more of the gain without pairs of a summary with a column it was not made from.

### Setup
- Input features: all 47 columns as categories (numbers in ranges of at least 2% of the rows, `?` its own category, categories under 50 rows merged), plus nine summaries:
  - number of diabetes drugs
  - insulin with other drugs
  - direction of doses
  - all earlier visits
  - kinds of earlier visits
  - medicines per day
  - tests per day
  - medicines per diagnosis
  - blood sugar results with treatment change
- Model: evidence of columns and chosen pairs, one learned weight each, exactly as in the compared model
- Training choices: unchanged, so that only the summaries differ. Each summary uses only the row itself.
- Rows used: all

### Model selection
- What was being chosen: number of pairs, caution, penalty, two factors
- Values tried: 10, 30, 100, 300 pairs; caution 10, 50; penalty 0.0001, 0.001, 0.01
- How the winner was picked: inner urgency, 3 inner splits
- Winner in each of the 5 folds: pairs 100, 300, 300, 300, 100; caution 10, 50, 10, 10, 10; penalty 0.001 in all

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.493 | 0.487 | 0.476 | 0.479 | 0.484 |
| Urgency score, training | 0.559 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.002 | -0.000 | -0.001 | -0.000 | +0.005 |
| ROC-AUC <30, validation | 0.687 | 0.698 | 0.692 | 0.674 | 0.684 | 0.687 |
| ROC-AUC <30, training | 0.761 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.000 | -0.001 | -0.002 | -0.001 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.615 | 0.653 | - | 0.714 |
| >30 | 0.480 | 0.448 | 0.463 | - | 0.677 |
| <30 | 0.220 | 0.387 | 0.280 | 0.336 | 0.687 |

Macro-F1: 0.465. Accuracy: 0.531.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,367 | 12,107 | 6,881 |
| >30 | 10,454 | 14,341 | 7,194 |
| <30 | 2,805 | 3,473 | 3,967 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is lower on 4 folds and higher on fold 5 (average -0.0002).
- **Reason: Rejected.** Pairs with a summary carry no new information; instead they mostly repeat what original columns and pairs already say.

### Explanation
- Reason: a pair with a summary shows a combination of three columns.
  Test: remove the pairs of a summary with a column it was not made from.
  Result: ROC-AUC of `<30` 0.6873 without them, 0.6870 with them. Without anything from the summaries it is 0.6880. Rejected.
- **Pairs with a summary repeat what is known** (added after the first run, because the strongest pair of fold 1, destination with kinds of earlier visits, contains a summary and yet adds nothing): confirmed.
  Test: for the 20 strongest such pairs, how strongly each agrees with the errors of a model without pairs, and with the errors left by the original columns and their pairs. Also how much of each can be rebuilt from the original evidence.
  Result: the average z falls from 8.1 to 2.3, and for the three strongest from 15.6, 15.0 and 12.1 to 2.9, 3.3 and 2.5. The original evidence rebuilds 49% of them on validation patients, and 72% to 80% of the strongest three.
- **They take places away from useful pairs:** on average 79 of 220 chosen pairs contain a summary. If only these stay beside the original columns, ROC-AUC of `<30` is 0.679 instead of 0.687.
- No single summary matters: leaving one out changes urgency by at most 0.0011.

### Verified
Not needed

### Ideas this raises
- None: a doctor's summaries of these columns are already contained in them.

## logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:** logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Is the preprocessing good enough?
**Researcher was in:** FOCUS
**Motivated by:** `preprocessing_choices__each_changed_alone_in_logistic_regression_by_scores_and_by_patients_whose_class_changes`: logarithms raise ROC-AUC of NO on every fold and lower `<30` against `>30` on every fold; ranks do the same. One preparation for both questions is a compromise that a model with two questions can avoid. Repairing the numbers inside a network was the alternative, but it would not show which question needs which shape.

### Hypothesis
- What we expect: ROC-AUC of `<30` is higher on every fold, by 0.0005 to 0.003, and so is ROC-AUC of NO.
- Why we expect it: the chance of returning rises fast with the first earlier visits and then flattens. Among patients who return, the share of early returns keeps rising with every further inpatient visit.
- What result would prove it wrong: ROC-AUC of `<30` not higher on some fold. The reason is wrong if logarithms do not rank `<30` against `>30` worse on every fold, or if giving back only the plain number of inpatient visits repairs less than half of that loss.

### Setup
- Input features: the shared preprocessing. For whether, all 8 numbers enter as log(1 + number), then standardised. For when, they enter as in the compared model.
- Model: two logistic regressions, the second trained only on returning patients; the chances are multiplied, then factors per class
- Training choices: as in the compared model
- Rows used: all

### Model selection
- What was being chosen: C for each question and two factors
- Values tried: C from 0.0001 to 3, all combinations
- How the winner was picked: inner urgency, 3 inner splits
- Winner in each of the 5 folds: C for whether 0.1, 0.1, 0.03, 0.1, 0.1; for when 0.1, 0.03, 0.03, 0.01, 0.03

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.476 | 0.482 | 0.482 | 0.469 | 0.474 | 0.474 |
| Urgency score, training | 0.491 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.002 | +0.000 | +0.000 | +0.002 |
| ROC-AUC <30, validation | 0.677 | 0.686 | 0.686 | 0.663 | 0.674 | 0.678 |
| ROC-AUC <30, training | 0.695 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.001 | -0.001 | +0.001 | -0.001 | -0.000 |
| ROC-AUC NO, validation | 0.703 | 0.706 | 0.707 | 0.699 | 0.701 | 0.702 |
| ROC-AUC NO, training | 0.714 | - | - | - | - | - |
| ROC-AUC NO minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.002 | +0.003 | +0.002 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.605 | 0.645 | - | 0.703 |
| >30 | 0.471 | 0.433 | 0.451 | - | 0.666 |
| <30 | 0.211 | 0.390 | 0.273 | 0.333 | 0.677 |

Macro-F1: 0.456. Accuracy: 0.521.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,846 | 12,237 | 7,272 |
| >30 | 10,440 | 13,857 | 7,692 |
| <30 | 2,903 | 3,351 | 3,991 |

### Status
- **Prediction: Inconclusive.** NO improves on every fold (+0.0022), but `<30` is higher on only one (average -0.0005).
- **Reason: Confirmed.** Whether flattens with earlier visits while when does not, mostly through the number of inpatient visits.

### Explanation
- Reason: the two questions need different shapes.
  Test 1: `<30` against `>30` with each shape in the model of when.
  Result: plain 0.6217, logarithms 0.6201, lower on every fold. Confirmed.
  Test 2: logarithms for when, except a plain number of inpatient visits.
  Result: 0.6219, so the whole loss is repaired. Each of the other seven numbers repairs almost nothing. Confirmed.
- The shapes, averaged over the folds:

| Inpatient visits | Returns: observed | plain | logarithm | Early share: observed | plain | logarithm |
|---|---|---|---|---|---|---|
| 0 | 0.385 | 0.395 | 0.385 | 0.219 | 0.217 | 0.212 |
| 1 | 0.550 | 0.517 | 0.551 | 0.236 | 0.242 | 0.255 |
| 2 | 0.650 | 0.619 | 0.645 | 0.269 | 0.271 | 0.285 |
| 4 to 5 | 0.763 | 0.797 | 0.762 | 0.345 | 0.341 | 0.329 |
| 6 or more | 0.855 | 0.918 | 0.837 | 0.472 | 0.455 | 0.370 |

- For whether, the logarithm of inpatient visits alone gives 57% of the gain in ROC-AUC of returning.
- **Why `<30` does not gain** (added after the first run): the chance of `<30` is returning times early, so a better chance of returning also lifts `>30` patients.
  Test: split the ranking of `<30` by opponent, with when unchanged.
  Result: against NO +0.0015 (higher on every fold), against `>30` -0.0020 (lower on every fold). The two cancel. Confirmed.
- **Urgency is higher on all 5 folds, by 0.0010 on average** (0.0001 to 0.0024), so this model counts as better by our rule. The accuracy difference (0.001) is far below the margin (0.014), so it may be luck.

### Verified
Not needed

### Ideas this raises
- Give the two questions model of the best join the same repair (done).

## logistic_regressions_for_returning_then_for_early_return__corrections_by_destination_and_administrative_products_with_numbers_as_logarithms_for_returning__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/logistic_regressions_for_returning_then_for_early_return__corrections_by_destination_and_administrative_products_with_numbers_as_logarithms_for_returning__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5
**Compared with:**
- logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (the same model without the repair)
- logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (the same repair without corrections and products)

**Direction:** Is the preprocessing good enough?
**Researcher was in:** FOCUS
**Motivated by:** `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: logarithms for whether and plain numbers for when raise ROC-AUC of NO by 0.0022 and urgency by 0.001 on every fold, but in a purely additive model. The question is whether a repair survives in a model that already finds combinations. The two questions model is a part of the best join and still gets plain numbers. Networks were the alternative, but they can bend a straight line by themselves.

### Hypothesis
- What we expect: ROC-AUC of NO is higher on every fold, by 0.001 to 0.003.
- Why we expect it: corrections give each destination its own slope for the visit counts, but every slope is still a straight line.
- What result would prove it wrong: not higher on some fold. The reason is wrong if, over the groups of inpatient visits, the compared model's error in expected returns is already under half of that without corrections, or if the repair does not halve it.

### Setup
- Input features: those of the first compared model. For whether, the 8 numbers enter as log(1 + number).
- Model: whether is a logistic regression with corrections by kind of destination. When is taken unchanged from the first compared model.
- Training choices: to keep the run short, the search for whether covered no corrections, or corrections of all columns with freedom 0.1 or 0.3. The compared model chose one of the last two in all 5 folds.
- Rows used: all

### Model selection
- What was being chosen: corrections, freedom and C for whether; two factors
- Values tried: the three options above, C 0.03 and 0.1
- How the winner was picked: inner log loss; factors by inner urgency; 3 inner splits
- Winner in each of the 5 folds: freedom 0.1 with C 0.1 in folds 1 to 4, freedom 0.3 with C 0.03 in fold 5. These are the compared model's choices.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.497 | 0.480 | 0.475 | 0.476 | 0.481 |
| Urgency score, training | 0.503 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.003 | -0.003 | +0.003 | -0.001 | +0.000 |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.016 | -0.002 | +0.005 | +0.002 | +0.006 |
| ROC-AUC NO, validation | 0.707 | 0.710 | 0.710 | 0.704 | 0.705 | 0.707 |
| ROC-AUC NO, training | 0.725 | - | - | - | - | - |
| ROC-AUC NO minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.002 | +0.003 | +0.001 | +0.002 |
| ROC-AUC NO minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.004 | +0.003 | +0.005 | +0.004 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.690 | 0.616 | 0.651 | - | 0.707 |
| >30 | 0.475 | 0.463 | 0.468 | - | 0.669 |
| <30 | 0.229 | 0.366 | 0.281 | 0.326 | 0.687 |

Macro-F1: 0.467. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,404 | 12,735 | 6,216 |
| >30 | 10,804 | 14,796 | 6,389 |
| <30 | 2,848 | 3,648 | 3,749 |

### Status
- **Prediction: Supported.** ROC-AUC of NO is higher on every fold, by 0.0015 to 0.0030 (average +0.0023).
- **Reason: Confirmed.** Corrections by destination left the curve of the visit counts unrepaired, and logarithms removed most of that error.

### Explanation
- Reason: corrections change slopes, not curves.
  Test: average error of the expected share of returns over groups of inpatient visits.
  Result: 0.0173 without corrections, 0.0158 with them, 0.0035 with logarithms as well. Corrections remove 9% of the error, the repair 78% of the rest. Confirmed.
- **The two improvements add up:** log loss of whether is 0.6237 for the plain model, 0.6202 with corrections, 0.6213 with logarithms and 0.6181 with both. The separate gains (0.0035 and 0.0024) sum to 0.0059, and together they give 0.0056.
- The gain appears for patients sent home (ROC-AUC of NO 0.7066 to 0.7088) and elsewhere (0.6985 to 0.7012).
- **Urgency shows no clear difference** (+0.0006, higher on 3 folds). ROC-AUC of `<30` changes by +0.0004, lower on fold 4, for the reason shown in `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.

### Verified
Not needed

### Ideas this raises
- Put this part into the best join (tested with saved predictions: no gain).

## categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4, 5, 7, 8 (penalties, logistic regression, naive Bayes, model selection, k-means, PCA)
**Compared with:**
- categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Diagnosis codes grouped by what their patients have in common
**Researcher was in:** FOCUS
**Motivated by:** `diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike`: relatives agree on when at a destination. Naive Bayes has one weight per pair of columns, so it can trust that pair and ignore the rest. Shrinking codes towards their group was the alternative, but only makes sense if groups help.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than without groups on every fold, and higher than with ICD-9 ranges.
- Why we expect it: a pair of one code and a destination has few patients; a group has many, and its codes change the destination alike.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if random groups gain half as much, or if groups gain as much without their pairs with the destination.

### Setup
- Input features: every column as categories; plus, for each diagnosis position, the group of the code (20 groups, the same for all positions). Codes under 20 rows share one extra group. `?` is its own category.
- Model: PCA (15 + 15 components of the two profiles), k-means, counted evidence of columns and pairs, logistic regression with one weight each, cut-offs.
- Training choices: as in the compared model. Groups use training folds only and no labels. Evidence of training rows is counted without their own part.
- Rows used: all.

### Model selection
- What was being chosen: caution of pairs, number of pairs, penalty, cut-offs.
- Values tried: caution 10, 50; pairs 10, 30, 100, 300; penalty 1e-4, 1e-3, 1e-2.
- How the winner was picked: urgency on 3 inner splits. The groups were made once on the training folds, without labels, so inner splits shared them.
- Winner in each of the 5 folds: caution 10 and penalty 0.001 in all; pairs 300, 300, 100, 100, 300.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.496 | 0.488 | 0.475 | 0.480 | 0.481 |
| Urgency score, training | 0.552 | - | - | - | - | - |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.000 | -0.000 | +0.001 | -0.003 | -0.000 | +0.003 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.000 | -0.002 | -0.001 | -0.002 | +0.002 |
| ROC-AUC <30, validation | 0.688 | 0.700 | 0.693 | 0.676 | 0.685 | 0.688 |
| ROC-AUC <30, training | 0.757 | - | - | - | - | - |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_smoothed_in_proportion_to_class_sizes_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | +0.000 | -0.000 | -0.000 | +0.004 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_ranges_of_diagnosis_codes_in_icd9_order_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | -0.000 | -0.001 | -0.001 | +0.004 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.702 | 0.599 | 0.646 | - | 0.714 |
| >30 | 0.477 | 0.459 | 0.467 | - | 0.677 |
| <30 | 0.216 | 0.394 | 0.279 | 0.338 | 0.688 |

Macro-F1: 0.464. Accuracy: 0.527.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,563 | 12,568 | 7,224 |
| >30 | 9,916 | 14,668 | 7,405 |
| <30 | 2,658 | 3,552 | 4,035 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of `<30` is higher on 3 folds and lower on 2 (average +0.0011).
- **Reason: Partly confirmed.** Learned groups beat random ones, but pairs with the destination carry only part of the gain in `<30`.

### Explanation
All checks use equal settings, so that chance differences in the inner choice do not hide the effect. Gains in ROC-AUC of `<30`, times 10,000.
- Reason: similar codes behave alike.
  Test: codes dealt at random to groups of the same sizes.
  Result: learned groups +8.3 on all folds (11.7, 7.0, 7.1, 1.3, 14.4); three deals -1.7, -4.5, -2.4. Confirmed.
- Reason: the gain comes through pairs with the destination.
  Test: leave those pairs out.
  Result: +5.2 remains for `<30`, but only 2.5 of 11.5 for `<30` against `>30`. Without any group pairs +2.6. Partly confirmed: true for when, not for all of `<30`.
- **Learned groups are better than ICD-9 here:** not shown. ICD-9 +3.5 with 20 groups, +9.3 with 60; learned +8.3 and +6.3.
- Neither the profile (patients +5.8, companions +7.6) nor the number of groups matters clearly, so the borders look arbitrary.

### Verified
Not needed

### Ideas this raises
- Smooth places instead of groups.

## pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 8
**Compared with:**
- logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Direction:** Diagnosis codes grouped by what their patients have in common
**Researcher was in:** FOCUS
**Motivated by:** `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: group borders look arbitrary and each position was counted apart.
**Note:** its saved motivation says the naive Bayes gain came "mainly from pairs with the destination". That holds for `<30` against `>30`, not for `<30` overall.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than with chapter by destination on every fold.
- Why we expect it: (1) how an illness changes the destination varies smoothly between codes. (2) Rare codes borrow from similar ones.
- What result would prove it wrong: equal or lower on any fold. (1) is wrong if swapped codes gain half as much, or if groups or chapters in the same place gain as much. (2) is wrong if first diagnoses under 200 rows save less log loss per patient than the others.

### Setup
- Input features: all columns as in the additive model. Plus 30 scales per code (15 components of each profile) for the first diagnosis, and the sum of those of the second and third. Each scale has its own weight for each of the kinds of destination. Codes under 20 rows and missing: zero.
- Model: PCA of code profiles, products with the destination, multinomial logistic regression, cut-offs.
- Training choices: the new columns are multiplied by a chosen factor, which acts as their own penalty.
- Rows used: all.
- Compared with the chapter model, the description of the codes, the positions used, the grouping of destinations and the penalty differ. Only the checks at equal settings separate them.

### Model selection
- What was being chosen: factor of the new columns, C, cut-offs.
- Values tried: factor 0.3, 1, 3; C 0.003, 0.01, 0.03, 0.1, 0.3.
- How the winner was picked: urgency on 3 inner splits.
- Winner in each of the 5 folds: factor 1 and C 0.01 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.478 | 0.487 | 0.478 | 0.473 | 0.474 | 0.476 |
| Urgency score, training | 0.494 | - | - | - | - | - |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.002 | -0.002 | +0.007 | -0.000 | +0.004 |
| Urgency score minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | -0.000 | +0.007 | +0.001 | +0.006 |
| ROC-AUC <30, validation | 0.683 | 0.691 | 0.690 | 0.669 | 0.681 | 0.684 |
| ROC-AUC <30, training | 0.701 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled_plus_chapter_of_first_diagnosis_by_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | -0.000 | +0.002 | +0.005 | +0.005 | +0.004 |
| ROC-AUC <30 minus `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.004 | +0.004 | +0.008 | +0.008 | +0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.687 | 0.616 | 0.650 | - | 0.703 |
| >30 | 0.474 | 0.430 | 0.451 | - | 0.665 |
| <30 | 0.216 | 0.384 | 0.276 | 0.332 | 0.683 |

Macro-F1: 0.459. Accuracy: 0.525.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,423 | 11,951 | 6,981 |
| >30 | 10,888 | 13,766 | 7,335 |
| <30 | 2,954 | 3,352 | 3,939 |

### Status
- **Prediction: Inconclusive.** Higher than chapters on 4 folds and tied on fold 1 (-0.00003), average +0.0031; +0.0061 over the additive model on all folds.
- **Reason: Partly confirmed.** Smooth similarity passed every control; rare codes gain most on average, but not on fold 1.

### Explanation
Gains over the additive model at equal settings, ROC-AUC of `<30`, times 10,000.
- Reason: similarity varies smoothly.
  Test: other descriptions of the codes in the same place.
  Result: scales +62.8 (all folds), k-means groups +45.9, chapters +36.0, swapped codes -4.1, +3.7, +11.9. Confirmed.
- Reason: the destination is needed.
  Test: scales without it.
  Result: +9.4, folds disagree. Confirmed.
- Reason: rare codes borrow.
  Test: log loss saved per patient, in thousandths, by rows of the first diagnosis.
  Result: 5.10 under 200 rows, 3.87 for 200 to 1,000, 2.57 above. Under 200 minus all others: -0.06, 3.52, 0.29, 3.68, 2.68. Partly confirmed (4 of 5 folds).
- Both positions matter: first diagnosis only +50.5, second and third only +31.6.
- **What the scales say** (log odds of `<30` against `>30`, compared with home): sent to another hospital, earlier for V57 (+1.62), 296 (+1.27), 295 (+0.85), and later for 396 (-0.31), 410 (-0.27), 411 (-0.24). At home, cancers return earlier (198 +0.27, 197 +0.25, 162 +0.24). This is plausible medically: psychiatric and rehabilitation patients are handed on and come back, while heart patients go elsewhere for a procedure.

### Verified
Not needed

### Ideas this raises
- Give the scales to the two questions model.

## pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 5, 8
**Compared with:**
- logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- `pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Diagnosis codes grouped by what their patients have in common
**Researcher was in:** FOCUS
**Motivated by:** `pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. That model had no other combinations, so the scales could be a compact form of what the project already has.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than the two questions model without scales on every fold.
- Why we expect it: (1) separate corrections learn each code at each destination from its own rows only. (2) This concerns when, not whether.
- What result would prove it wrong: equal or lower on any fold. (1) is wrong if swapped codes gain half as much, or if rare codes do not gain more than common ones. (2) is wrong if the scales in whether alone save as much log loss as in when alone.

### Setup
- Input features: those of the compared model plus the scales by destination, with one factor per question.
- Model: two logistic regressions, whether and when, then cut-offs.
- Training choices: every setting of the compared model kept.
- Rows used: all.

### Model selection
- What was being chosen: factor of the scales for each question, cut-offs.
- Values tried: 0, 0.3, 1, 3.
- How the winner was picked: log loss of that question on 3 inner splits.
- Winner in each of the 5 folds: whether 0.3, when 1.0 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.494 | 0.483 | 0.476 | 0.477 | 0.481 |
| Urgency score, training | 0.507 | - | - | - | - | - |
| Urgency score minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.000 | +0.001 | +0.005 | -0.000 | +0.000 |
| Urgency score minus `pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.007 | +0.005 | +0.003 | +0.003 | +0.005 |
| ROC-AUC <30, validation | 0.689 | 0.700 | 0.692 | 0.675 | 0.685 | 0.691 |
| ROC-AUC <30, training | 0.718 | - | - | - | - | - |
| ROC-AUC <30 minus `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.001 | +0.004 | +0.003 | +0.004 |
| ROC-AUC <30 minus `pca_then_logistic_regression__all_columns_one_hot_and_scaled_plus_components_of_diagnosis_codes_by_kind_of_discharge_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.006 | +0.009 | +0.002 | +0.006 | +0.004 | +0.007 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.689 | 0.615 | 0.650 | - | 0.706 |
| >30 | 0.476 | 0.443 | 0.459 | - | 0.667 |
| <30 | 0.224 | 0.388 | 0.283 | 0.338 | 0.689 |

Macro-F1: 0.464. Accuracy: 0.530.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,365 | 12,163 | 6,827 |
| >30 | 10,866 | 14,180 | 6,943 |
| <30 | 2,835 | 3,437 | 3,973 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0008 to 0.0037 (average +0.0024, to 0.6888).
- **Reason: Partly confirmed.** Similar codes learning together is what helps; that it concerns only when failed.

### Explanation
- **Wrong premise, found after the first run:** on 4 of 5 folds the question when of the compared model corrects only administrative columns, not codes. Any pairing of codes and destinations could have helped. I added separate codes in the same place to `explain` and ran it again. Results replaced, model unchanged.

Gains in ROC-AUC of `<30`, times 10,000:
- Reason: similar codes learn together.
  Test: separate codes with four strengths; swapped codes.
  Result: scales +24.4. Separate codes at best +1.7, then -4.1, -76.1, -293.3 with more freedom. Swapped -9.5, -11.5, -6.0. Confirmed.
- Other descriptions: k-means groups +15.3, **ICD-9 chapters +2.0**, scales without destination +8.4.
- The average patient alone gives +23.8 and companion illnesses alone +15.0, so companions are not needed.
- Reason: rare codes gain more than common ones.
  Test: log loss saved per patient by rows of the first diagnosis, in thousandths.
  Result: 2.06 under 200 rows, 0.87 over 1,000; larger on 4 of 5 folds. Partly confirmed.
- **Only when:** rejected. Log loss falls by 0.00077 with the scales in when and by 0.00053 in whether; on fold 2 whether saves more. For ROC-AUC of `<30`, when gives +21.6 and whether +7.8.

### Verified
Not needed

### Ideas this raises
- Put this model into the best joined model.

## naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 2, 3, 4, 5, 7, 8, 9
**Compared with:**
- naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs
- `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Diagnosis codes grouped by what their patients have in common
**Researcher was in:** FOCUS
**Motivated by:** `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Exchanging parts in the saved predictions raised ROC-AUC of `<30` by 0.0020 and urgency by 0.0021 on all folds. Those joining weights came from models that had seen the scored patients, so a fully nested run was needed.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than the best model on every fold; urgency higher on average.
- Why we expect it: no part of the best model can relate one code to another, and the knowledge is about when.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if swapped codes gain half as much, or if the log loss of whether falls as much as that of when.

### Setup
- Input features: naive Bayes also gets the 20 learned groups; the two questions model also gets the scales by destination. The networks are unchanged.
- Model: three parts joined by log odds with weights for each question, as in the best model.
- Training choices: fixed settings of the best model; factors of the scales 0.3 and 1.0, chosen in all 5 folds of `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Everything is learned inside the training folds.
- Rows used: all.

### Model selection
- What was being chosen: penalty of the joining weights, cut-offs.
- Values tried: C from 1e-5 to 1, in steps of ten.
- How the winner was picked: log loss on inner splits of held-out predictions.
- Winner in each of the 5 folds: field `C` in `results/naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.json`.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.490 | 0.501 | 0.497 | 0.482 | 0.483 | 0.488 |
| Urgency score, training | 0.542 | - | - | - | - | - |
| Urgency score minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.002 | +0.002 | +0.002 | +0.001 | +0.003 |
| Urgency score minus `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.008 | +0.008 | +0.014 | +0.006 | +0.006 | +0.007 |
| ROC-AUC <30, validation | 0.694 | 0.705 | 0.700 | 0.680 | 0.690 | 0.694 |
| ROC-AUC <30, training | 0.745 | - | - | - | - | - |
| ROC-AUC <30 minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.001 | +0.002 | +0.002 | +0.003 |
| ROC-AUC <30 minus `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.007 | +0.005 | +0.005 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.706 | 0.610 | 0.654 | - | 0.720 |
| >30 | 0.482 | 0.472 | 0.477 | - | 0.682 |
| <30 | 0.226 | 0.390 | 0.286 | 0.340 | 0.694 |

Macro-F1: 0.472. Accuracy: 0.537.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,087 | 12,600 | 6,668 |
| >30 | 9,903 | 15,095 | 6,991 |
| <30 | 2,661 | 3,591 | 3,993 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0012 to 0.0027; urgency rises on average only (+0.0011).
- **Reason: Confirmed.** Swapped codes give nothing, and only the question when improves.

### Explanation
- Reason: the parts lacked the relation between codes.
  Test: codes that swap places in both parts.
  Result: true similarity +18.2 (times 10,000, all folds), swapped -0.4. Confirmed.
- Reason: it is about when.
  Test: log loss of each question.
  Result: when -0.00115 on all folds, whether -0.00003. Confirmed.
- Which part brings it: only the two questions model +15.5, only naive Bayes +5.3, both on all folds. The two questions model's weight for when rises from 0.40 to 0.48.
- Urgency: +0.0011, folds -0.0015, +0.0020, +0.0016, +0.0009, +0.0025. Swapped codes give +0.0002, but between -0.0026 and +0.0018 per fold, so urgency is too noisy here.
- Who gains, thousandths of log loss per patient: another hospital 15.98, rehabilitation 0.99, home with care 0.77, home 0.09.
- **Luck:** the margin is 0.0144 for 103 models. Accuracy is slightly lower (0.5369 against 0.5378), so error rate gives no support for a better final classification.

### Verified
Not verified. **Needs a verifier if it becomes a candidate for the final model.**

### Ideas this raises
- Add the kernels as a fourth part.

## pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 4, 5, 6, 8
**Compared with:** naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Diagnosis codes grouped by what their patients have in common
**Researcher was in:** FOCUS
**Motivated by:** `similar_diagnosis_codes_after_a_transfer__by_codes_whose_outcomes_there_were_hidden_and_by_who_gains_in_the_best_model`. With one-hot codes, two different illnesses are always equally far apart for a kernel. The networks were the alternative, but have little weight for when.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than the same kernels without graded distance on every fold.
- Why we expect it: patients with similar illnesses at the same destination become near; the kernel makes the product with the destination itself.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if swapped codes gain half as much, or if the gain in `<30` against `>30` is not larger at another hospital than at home.

### Setup
- Input features: those of the compared model. The kernel for when also gets the 60 places of the diagnoses, without the destination.
- Model: two RBF kernel ridge regressions, whether (unchanged) and when.
- Training choices: the places make up a chosen share of the typical squared distance. Width kept.
- Rows used: all.

### Model selection
- What was being chosen: share of the distance, penalty of the kernel for when, cut-offs.
- Values tried: share 0, 0.05, 0.1, 0.2, 0.4; penalty 1, 3, 10, 30.
- How the winner was picked: squared error of when on 3 inner splits.
- Winner in each of the 5 folds: share 0.2, 0.2, 0.1, 0.2, 0.2; penalty 3 in all.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.487 | 0.497 | 0.493 | 0.480 | 0.480 | 0.487 |
| Urgency score, training | 0.537 | - | - | - | - | - |
| Urgency score minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | -0.000 | +0.002 | -0.000 | +0.001 |
| ROC-AUC <30, validation | 0.691 | 0.700 | 0.697 | 0.677 | 0.689 | 0.690 |
| ROC-AUC <30, training | 0.738 | - | - | - | - | - |
| ROC-AUC <30 minus `naive_bayes_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__columns_one_hot_and_scaled_plus_evidence_of_pairs_with_destination_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | +0.000 | +0.001 | +0.003 | +0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.699 | 0.620 | 0.657 | - | 0.717 |
| >30 | 0.482 | 0.451 | 0.466 | - | 0.680 |
| <30 | 0.224 | 0.389 | 0.284 | 0.339 | 0.691 |

Macro-F1: 0.469. Accuracy: 0.535.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,618 | 12,072 | 6,665 |
| >30 | 10,401 | 14,434 | 7,154 |
| <30 | 2,797 | 3,460 | 3,988 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds, by 0.0001 to 0.0029 (average +0.0013, to 0.6907).
- **Reason: Partly confirmed.** Swapped codes give nothing, but the larger gain at another hospital holds on only 4 of 5 folds.

### Explanation
- Reason: graded distance between illnesses.
  Test: swapped codes, equal settings.
  Result: true places +13.1 (times 10,000, share 0.2, all folds), swapped -3.5 and -3.1. Shares of 0.05 to 0.4 give +11.4 to +13.1, so the choice hardly matters. Confirmed.
- Reason: the kernel uses it with the destination.
  Test: gain in `<30` against `>30` inside destinations.
  Result: another hospital +0.0068, home +0.0037, home with care +0.0077, nursing facility -0.0021. Another hospital beats home on 4 of 5 folds. Partly confirmed: the gain is less tied to that transfer than in the linear models.
- Only when changes: ROC-AUC of NO is unchanged, as designed.
- **Joins from saved predictions (leads only; weights learned on the other folds):**
  - Naive Bayes with graded kernels against naive Bayes with kernels: `<30` +0.0008 (4 of 5 folds), urgency -0.0014 (4 folds lower).
  - Learned groups in naive Bayes as well: `<30` +0.0013 on all folds, urgency +0.0009 (4 of 5).
  - The new joined model plus graded kernels: `<30` +0.0006 and urgency +0.0015, both on all folds. With the old kernels: +0.0004 (4 of 5) and +0.0017 (all). So this urgency gain comes from adding a kernel, not from the similarity.

### Verified
Not needed

### Ideas this raises
- A nested join of four parts.

## ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2 (ridge), 5 (model selection), 8 (PCA)
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel PCA
**Researcher was in:** FOCUS
**Motivated by:** `directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum` showed that kernel directions 1 to 50 are mostly copies of the columns. To say what bending is worth, kernel PCA needs a partner that differs only in the kernel, and none existed on 20,000 rows.

### Hypothesis
- What we expect: urgency within 0.01 of ridge on all columns of the same rows, on every fold.
- Why we expect it: components are sums of columns, so they can say nothing new; and because columns were weighted first, rare facts such as died stay in the leading components, so little is lost.
- What result would prove it wrong: a difference above 0.01 on any fold. The reason is wrong if unweighted PCA with 50 components ranks `<30` as well on every fold.

### Setup
- Input features: numbers standardised, the rest one-hot (categories under 50 rows merged, `?` is its own category), each column multiplied by the square root of the size of its ridge weights (ridge penalty 100).
- Model: PCA, then ridge on three 0/1 targets.
- Training choices: the final class is the largest score divided by the class share, as in the compared experiment.
- Rows used: the same 20,000 random training rows per fold as all earlier 20,000-row kernel experiments.

### Model selection
- What was being chosen: number of components and penalty.
- Values tried: 10, 20, 50, 100, 200, 300, 400 components; penalties 0, 1, 10, 100, 1,000, 10,000.
- How the winner was picked: highest urgency on 5 inner splits.
- Winner in each of the 5 folds: (300, 10), (200, 100), (300, 100), (300, 10), (200, 10).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.458 | 0.466 | 0.463 | 0.452 | 0.453 | 0.455 |
| Urgency score, training | 0.484 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.000 | +0.002 | +0.000 | -0.002 | +0.001 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.548 | 0.611 | - | 0.692 |
| >30 | 0.442 | 0.353 | 0.393 | - | 0.648 |
| <30 | 0.187 | 0.490 | 0.271 | 0.370 | 0.666 |

Macro-F1: 0.425. Accuracy: 0.474.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,048 | 11,596 | 10,711 |
| >30 | 9,561 | 11,304 | 11,124 |
| <30 | 2,558 | 2,664 | 5,023 |

### Status
- **Prediction: Supported.** Urgency differs from ridge by at most 0.0016 on every fold (average +0.0001).
- **Reason: Confirmed.** Ordinary components add nothing to the columns, and weighting keeps what matters when few components are used.

### Explanation
- Reason: weighting keeps the facts that matter in the leading components.
  Test: the same model without weights, 50 components each (penalty 10 with weights, 100 without).
  Result: ROC-AUC of `<30` 0.663 with weights against 0.647 without, higher on every fold (+0.011 to +0.020); urgency 0.455 against 0.443. Confirmed.
- With 200 or more components the weights hardly matter: with chosen settings, urgency is 0.4579 with and 0.4574 without them.
- **Compression helps by removing noise:** rejected. Inner urgency rises steadily with the number of components (0.428 with 10, 0.456 with 50, 0.461 with 300) and never falls.

### Verified
Not needed

### Ideas this raises
- Use it as the straight partner of kernel PCA.

## ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share

**Script:** experiments/ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share.py
**Lectures:** 2, 5, 6 (kernels), 8 (PCA, kernel PCA)
**Compared with:** ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share; ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share
**Direction:** Kernel PCA
**Researcher was in:** FOCUS
**Motivated by:** the spectrum exploration: curved signal is spread over directions 3 to 1000 and more, so kernel PCA should beat ordinary PCA, but only with hundreds of components. That was read off with fixed settings; here everything is chosen on training rows. It came before trying other classifiers, because first it must be clear what the components hold.

### Hypothesis
- What we expect: urgency higher than ordinary PCA on every fold, but not higher than kernel ridge on every fold.
- Why we expect it: (a) the components are curved, so they hold combinations of columns that no sum expresses; (b) kernel ridge uses the same directions and only shrinks the small ones, so cutting them off can at best tie.
- What result would prove it wrong: lower than ordinary PCA on any fold, or higher than kernel ridge on every fold. (a) is wrong if the gain in ROC-AUC of NO and `>30` survives when each component is replaced by its best approximation from single columns, each with any curve. (b) is wrong if a cut without a penalty does as well as shrinking.

### Setup
- Input features: as in the ordinary PCA partner.
- Model: kernel PCA with an RBF kernel; the centred kernel's leading eigenvectors; new patients are placed by their kernel values with the training rows; then ridge.
- Training choices: as in the partner. Only the kernel differs.
- Rows used: the same 20,000 rows.

### Model selection
- What was being chosen: width, number of components, penalty.
- Values tried: widths 0.125, 0.5, 2, 8 (times the median squared distance); 10 to 2,000 components; penalties 0, 0.1, 1, 3, 10, 30, 100.
- How the winner was picked: highest urgency on 5 inner splits.
- Winner in each of the 5 folds (width, components, penalty): (0.5, 1000, 10), (2, 2000, 10), (0.5, 500, 10), (2, 500, 3), (2, 2000, 3). 2,000 is the largest number tried, but the inner score is flat from 500 on (0.4683, 0.4681, 0.4684).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.469 | 0.479 | 0.468 | 0.465 | 0.462 | 0.469 |
| Urgency score, training | 0.505 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_pca_then_ridge_regression__components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.011 | +0.012 | +0.005 | +0.013 | +0.009 | +0.014 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | -0.001 | -0.003 | +0.000 | +0.001 | -0.005 | -0.000 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__random_20000_rows__largest_score_divided_by_class_share` | +0.011 | +0.014 | +0.005 | +0.012 | +0.009 | +0.013 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.565 | 0.623 | - | 0.701 |
| >30 | 0.465 | 0.381 | 0.419 | - | 0.662 |
| <30 | 0.190 | 0.470 | 0.271 | 0.363 | 0.670 |

Macro-F1: 0.438. Accuracy: 0.490.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 27,876 | 11,149 | 10,330 |
| >30 | 9,630 | 12,202 | 10,157 |
| <30 | 2,557 | 2,873 | 4,815 |

### Status
- **Prediction: Supported.** Urgency beats ordinary PCA on all 5 folds (+0.0106) and shows no clear difference from kernel ridge (-0.0014).
- **Reason: Partly confirmed.** Shrinking does beat cutting, but over half of the gain is curves of single columns, not combinations.

### Explanation
- Reason (a): the gain comes from combinations of columns.
  Test: replace every component by what single columns, each with any curve, can say about it.
  Result: ROC-AUC of NO is 0.6915 with ordinary PCA, 0.6970 straightened and 0.7013 for this model; of `>30` 0.6484, 0.6572 and 0.6617. So 56% and 66% of the gains survive. Partly rejected: curves of single numbers give more than half, combinations the rest.
- Reason (b): shrinking beats cutting.
  Test: same width, no penalty, with its own best number of components from the inner splits (50 or 200).
  Result: urgency 0.4599 against 0.4685, lower on every fold (-0.0065 to -0.0106). Confirmed. There is no natural place to cut.
- **Ignoring the label is the main weakness:** mostly rejected. Choosing components by their link with the classes helps when few are kept (20 components: ROC-AUC of `<30` 0.655 against 0.646), but not with 200 (0.6659 against 0.6666).
- ROC-AUC of `<30` rises least (0.6697 against 0.6659) and not on fold 3 (-0.0001).

### Verified
Not needed

### Ideas this raises
- Give the model the curves of single numbers directly, so that components only have to add combinations.
- Use all rows.

## ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5, 6, 8
**Compared with:** ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (the model without components); ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Kernel PCA
**Researcher was in:** FOCUS
**Motivated by:** on 20,000 rows, more than half of kernel PCA's gain survived as curves of single columns, which an additive model with number levels does more cheaply. The model gets those levels and all rows, so what the components still add is combinations. More useful than another classifier, which would inherit the same waste.

### Hypothesis
- What we expect: ROC-AUC of `>30` higher than the additive model on every fold, and lower than kernel ridge on every fold.
- Why we expect it: (a) components after about the 50th hold combinations; (b) most components repeat single columns, and combinations are spread over more directions than the 1,000 kept.
- What result would prove it wrong: either comparison failing on any fold. (a) is wrong if the first 50 components give more than half of the gain of 1,000. (b) is wrong if going from 500 to 1,000 adds less than a tenth of the gain.

### Setup
- Input features: all columns one-hot and scaled, one column per value of each number, plus kernel PCA components of the weighted columns.
- Model: ridge on both parts together. Single columns have penalty 300 (chosen by the additive model in 3 of 5 folds); components have their own penalty.
- Training choices: factors for the final class chosen on inner splits.
- Rows used: all.
- **Numerics:** kernel PCA on all rows was calculated without storing the kernel matrix, by multiplying a block of vectors with it repeatedly (power iteration). This gives the ordinary kernel PCA solution (largest relative error of a direction about 0.01), not a sample.

### Model selection
- What was being chosen: width, number of components (20 to 1,000), penalty (0.3 to 100), factors.
- Values tried: widths 0.125, 0.25, 0.5 and 1 in the final run.
- How the winner was picked: lowest squared error on 3 inner splits.
- Winner in each of the 5 folds: width 0.25, 1,000 components, penalty 10 in all. Factors for `>30` 1.38, 1.38, 1.42, 1.45, 1.45; for `<30` 3.86, 3.76, 3.96, 3.86, 4.26.
- 1,000 is the largest number tried, limited by the memory of the graphics card.
- Run three times, only to widen the range of widths, because the smallest had won in every fold twice. Width 2, tried in the first two runs, was the worst in every fold. The prediction held every time.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.483 | 0.495 | 0.486 | 0.477 | 0.479 | 0.480 |
| Urgency score, training | 0.511 | - | - | - | - | - |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.010 | +0.004 | +0.009 | +0.007 | +0.005 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.001 | -0.004 | -0.000 | -0.001 | -0.001 |
| ROC-AUC >30, validation | 0.676 | 0.678 | 0.676 | 0.674 | 0.675 | 0.677 |
| ROC-AUC >30, training | 0.699 | - | - | - | - | - |
| ROC-AUC >30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.012 | +0.012 | +0.015 | +0.010 | +0.011 | +0.011 |
| ROC-AUC >30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.001 | -0.002 | -0.002 | -0.001 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.691 | 0.621 | 0.654 | - | 0.714 |
| >30 | 0.482 | 0.440 | 0.460 | - | 0.676 |
| <30 | 0.222 | 0.388 | 0.282 | 0.337 | 0.683 |

Macro-F1: 0.465. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,670 | 11,759 | 6,926 |
| >30 | 10,845 | 14,076 | 7,068 |
| <30 | 2,890 | 3,383 | 3,972 |

### Status
- **Prediction: Supported.** ROC-AUC of `>30` beats the additive model (+0.010 to +0.015) and stays below kernel ridge (-0.0005 to -0.0019) on every fold.
- **Reason: Confirmed.** Most of the gain comes after component 50 and still grows at 1,000 on average, though not on fold 1.

### Explanation
- Reason (a): the useful part comes late.
  Test: gain in ROC-AUC of `>30` over the additive model by number of components, penalty 3.
  Result: 0.0024 with 50, 0.0042 with 100, 0.0068 with 200, 0.0097 with 500, 0.0111 with 1,000. The first 50 give 22% (11% to 37% by fold). Confirmed.
- Reason (b): the signal is spread over more than 1,000 directions.
  Test: what components 501 to 1,000 add.
  Result: 13% of the gain on average, above the limit of a tenth, but only 3% on fold 1. Confirmed on average.
- Many components repeat what the additive part already has: single columns explain 90% of components 1-20, 53% of 51-100 and 19% of 501-1,000 on validation patients.
- Urgency: +0.0071 over the additive model on all folds; -0.0013 against kernel ridge, lower on all folds, so kernel ridge is better by our rule, though by very little.
- It loses to kernel ridge most among patients sent to rehabilitation (ROC-AUC of `<30` 0.624 against 0.650) or another hospital (0.689 against 0.706): small groups, whose own directions come late.

### Verified
Not needed

### Ideas this raises
- Take single columns out of the kernel before looking for directions.
- Give the components to a classifier that kernel ridge cannot be.

## ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 5, 6, 8
**Compared with:** ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (the same model without the new part); ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs; ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Kernel PCA
**Researcher was in:** FOCUS
**Motivated by:** ordinary kernel PCA spends its first places on what the additive part already says: single columns explained 96% of components 1-20 and 59% of 101-200, and the first 50 components gave 17% of the gain for `>30` (numbers of the first run of the compared experiment, at width 0.5). This attacks that waste. **Novel under our rules:** ordinary kernel PCA removes only the average before looking for directions; this removes a whole regression, because of our own finding.

### Hypothesis
- What we expect: ROC-AUC of `>30` higher on every fold than with ordinary kernel PCA components.
- Why we expect it: if no component is spent on single columns, the same 1,000 places hold more combinations.
- What result would prove it wrong: equal or lower on any fold. The reason is wrong if single columns still explain over 5% of the new components, or if with 100 components (penalty 3) the gain over the additive model is less than twice that of ordinary kernel PCA. If the second check fails, combinations are not hidden behind single columns but really spread thinly.

### Setup
- Input features, model, training choices, rows: as in the compared kernel PCA experiment (all rows). The one change: everything a sum of single columns with any curve can express is projected out of the feature space first, also for new patients, with quantities learned on training rows.
- **Numerics:** kernel PCA on all rows was calculated without storing the kernel matrix, by multiplying a block of vectors with it repeatedly (power iteration). This gives the ordinary kernel PCA solution (largest relative error of a direction about 0.01), not a sample.

### Model selection
- What was being chosen, values tried, how the winner was picked: as in the compared experiment.
- Winner in each of the 5 folds: width 0.25, 1,000 components, penalty 10 in all. Factors for `>30` 1.49, 1.49, 1.57, 1.45, 1.53; for `<30` 4.06, 3.96, 4.26, 4.06, 4.16.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.483 | 0.493 | 0.489 | 0.475 | 0.480 | 0.481 |
| Urgency score, training | 0.512 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.002 | +0.003 | -0.002 | +0.001 | +0.001 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.008 | +0.007 | +0.007 | +0.008 | +0.006 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.003 | -0.002 | -0.002 | +0.000 | -0.000 |
| ROC-AUC >30, validation | 0.675 | 0.678 | 0.675 | 0.672 | 0.674 | 0.676 |
| ROC-AUC >30, training | 0.699 | - | - | - | - | - |
| ROC-AUC >30 minus `ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.000 | -0.001 | -0.002 | -0.001 | -0.001 |
| ROC-AUC >30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.011 | +0.012 | +0.014 | +0.008 | +0.010 | +0.010 |
| ROC-AUC >30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.002 | -0.001 | -0.003 | -0.003 | -0.002 | -0.002 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.603 | 0.647 | - | 0.713 |
| >30 | 0.477 | 0.467 | 0.472 | - | 0.675 |
| <30 | 0.221 | 0.379 | 0.279 | 0.331 | 0.681 |

Macro-F1: 0.466. Accuracy: 0.531.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 29,781 | 12,745 | 6,829 |
| >30 | 10,137 | 14,937 | 6,915 |
| <30 | 2,739 | 3,623 | 3,883 |

### Status
- **Prediction: Refuted.** ROC-AUC of `>30` is lower than with ordinary kernel PCA on all 5 folds (-0.0005 to -0.0017).
- **Reason: Rejected.** Combinations are spread thinly; repeated single columns were useful because they loosen the additive part's common penalty.

### Explanation
- **Single columns hid the combinations:** rejected.
  Test: explained share of the new components, and the gain with 100 components.
  Result: the removal works exactly (0% explained by single columns). But with 100 components the gain for `>30` is 0.0051 against 0.0042, 1.2 times and not twice, and with 1,000 it is smaller (0.0094 against 0.0111, penalty 3).
- Reason (added after the surprise): the repeats let important columns escape the common penalty of the additive part.
  Test: add only the single-column part of the ordinary components to the additive model, and to this model (penalty 10).
  Result: alone it gains 0.0017 for NO, 0.0010 for `>30` and 0.0007 for `<30`, positive on all folds. Added to this model, the gain for `>30` rises from 0.0108 to 0.0117, against 0.0118 with ordinary components, and for NO from 0.0110 to 0.0124, against 0.0119. Confirmed for NO and `>30`. For `<30` it closes only half of the gap (0.0055 to 0.0065, against 0.0074).
- **The new directions rest on a few unusual patients:** rejected. The most extreme 1% of patients hold 11-12% of the length of new components 51 to 1,000, against 13-16% for ordinary ones.
- Overfitting contributes for `<30`: at penalty 3 the new components gain more than the ordinary ones on training rows (0.0302 against 0.0286) but almost nothing on validation patients (0.0003 against 0.0042).
- What the first combinations are about: discharge destination with number of inpatient visits (58-67% of the clearest direction), and discharge destination or number of inpatient visits with admission source. This agrees with our earlier finding that the destination changes what other columns mean.
- Urgency: no clear difference from ordinary kernel PCA (average -0.0000, folds disagree); +0.0071 over the additive model on all folds.
- One line on what was wrong: the first run was lost because its name was too long for a file. The second had a rounding error that created a false direction on fold 3; it was repaired with an orthonormal basis and checked against an exact 64-bit solution on artificial data. A third run was valid; the last run added the checks above and gave the same scores.

### Verified
Not needed

### Ideas this raises
- Give columns that matter a weaker penalty in the additive model itself.

## ridge_regression_then_kernel_pca_rbf_kernel_then_logistic_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/ridge_regression_then_kernel_pca_rbf_kernel_then_logistic_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3 (logistic regression), 5, 6, 8
**Compared with:** ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs (same components, ridge); ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
**Direction:** Kernel PCA
**Researcher was in:** FOCUS
**Motivated by:** for ridge, cutting off directions is pointless, because kernel ridge shrinks them all. The one thing kernel PCA offers beyond it is that its components are ordinary columns that any taught classifier can use. Logistic regression comes first because it changes only the loss.

### Hypothesis
- What we expect: ROC-AUC of `<30` higher on every fold than ridge on the same components.
- Why we expect it: (a) cross-entropy weighs evidence for a rare class better than squared error on 0/1 targets; (b) this matters more with components, because combinations are fitted from few patients each.
- What result would prove it wrong: equal or lower on any fold. (a) is wrong if `>30`, which is not rare, gains as much. (b) is wrong if the same change of loss gains as much without components.

### Setup
- Input features and rows: the same number levels and the same 1,000 kernel PCA components (width 0.25, chosen by the compared experiment in all folds), all rows.
- Model: logistic regression with three classes; separate L2 penalties for single columns and components.
- Training choices: the penalties are chosen anew, because their scale depends on the loss.
- **Numerics:** kernel PCA on all rows was calculated without storing the kernel matrix, by multiplying a block of vectors with it repeatedly (power iteration). This gives the ordinary kernel PCA solution (largest relative error of a direction about 0.01), not a sample.

### Model selection
- What was being chosen: the two penalties, and the factors.
- Values tried: single columns 30, 100, 300, 1,000; components 1, 3, 10.
- How the winner was picked: lowest cross-entropy on 3 inner splits.
- Winner in each of the 5 folds: single columns 1,000, 300, 300, 300, 300; components 3 in all. Factors for `>30` 1.45, 1.45, 1.45, 1.53, 1.53; for `<30` 4.26, 4.16, 4.06, 4.26, 4.26. On fold 1 the penalty is at the edge, but the average inner score is flat there (0.8611 for both 300 and 1,000).
- Run twice, to widen the penalty range of the single columns. In the first run (30 and 100) the prediction held too.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.495 | 0.489 | 0.476 | 0.478 | 0.484 |
| Urgency score, training | 0.508 | - | - | - | - | - |
| Urgency score minus `ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.003 | -0.001 | -0.002 | +0.004 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.001 | -0.001 | -0.001 | -0.002 | +0.003 |
| ROC-AUC <30, validation | 0.685 | 0.696 | 0.692 | 0.669 | 0.684 | 0.687 |
| ROC-AUC <30, training | 0.715 | - | - | - | - | - |
| ROC-AUC <30 minus `ridge_regression_then_kernel_pca_rbf_kernel_then_ridge_regression__number_levels_plus_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.001 | +0.004 | +0.002 | +0.004 | +0.002 |
| ROC-AUC <30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.000 | +0.001 | +0.002 | -0.000 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.696 | 0.614 | 0.652 | - | 0.715 |
| >30 | 0.480 | 0.459 | 0.469 | - | 0.677 |
| <30 | 0.223 | 0.378 | 0.280 | 0.332 | 0.685 |

Macro-F1: 0.467. Accuracy: 0.534.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,295 | 12,443 | 6,617 |
| >30 | 10,400 | 14,695 | 6,894 |
| <30 | 2,835 | 3,536 | 3,874 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` is higher than with ridge on the same components on all 5 folds (+0.0015 to +0.0043).
- **Reason: Confirmed.** The rare class gains most, and the same change of loss gains less without components.

### Explanation
- Reason (a): the rare class profits most.
  Test: gain of `>30` against that of `<30`.
  Result: 0.0010 against 0.0028, smaller on every fold. Confirmed.
- Reason (b): it matters more with components.
  Test: the same change of loss in additive models with separately chosen penalties: `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` against `ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` (`common.compare`).
  Result: `<30` gains 0.0007 there against 0.0028 here, less on every fold. Confirmed, with the limit that those two models have no number levels.
- Do not use "without components, logistic" in the latest results file for this: it takes the strong penalty chosen for the model with components (300 or 1,000), which is unfair to the additive model.
- Asking the two questions (whether, then when) on the same components, inside `explain`: ROC-AUC of `<30` 0.6858 against 0.6854. Almost nothing. `<30` against `>30` stays at 0.627.
- Against kernel ridge: urgency -0.0006 and ROC-AUC of `<30` +0.0008, and the folds disagree on both. No clear difference.
- Against `ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` (`common.compare`): urgency -0.0007, no clear difference; ROC-AUC of `<30` +0.0029, higher on all folds (+0.0013 to +0.0074).

### Verified
Not needed

### Ideas this raises
- Give the components to a neural network or join this model with naive Bayes.

## naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

**Script:** experiments/naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py
**Lectures:** 1, 2, 3, 4, 5, 6, 7, 8
**Compared with:**
- `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- `pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** What goes into the final model?
**Researcher was in:** FOCUS
**Motivated by:** `join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2` and its second part: the knowledge carries over to new ways of recording, so it is worth having in the simpler model too. The alternative, repairing visit counts and destinations in the kernels, was tried first and gives nothing in the join (`faults_of_the_shared_preprocessing_in_the_two_kernels__by_repairing_visit_counts_and_rare_destinations_one_at_a_time`).

### Hypothesis
- What we expect: ROC-AUC of `<30` higher than the same join without the knowledge on every fold; no clear difference in urgency.
- Why we expect it: (1) neither part can relate one code to another. (2) Both parts need to be told, because naive Bayes trusts the pair of group and destination while the kernel compares whole patients.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if swapped codes gain half as much, or if log loss of whether falls as much as that of when. Reason 2 is wrong if telling one part gives as much as telling both.
- Which model each result favours, written before the run: it replaces the join without the knowledge only if ROC-AUC of `<30` rises on all folds **and** urgency is not lower on average. It is preferred to the join of three told models unless that one has a higher urgency or ROC-AUC of `<30` on all folds.

### Setup
- Input features: naive Bayes gets all columns, chosen pairs and 20 k-means groups of diagnosis codes. The kernel for whether gets the usual weighted columns. The kernel for when also gets the evidence of pairs with the destination and the places of the diagnoses on PCA scales. Groups and places are learned from training visits, without classes. `?` is its own category.
- Model: naive Bayes and the two kernels, joined by log odds with one logistic regression per question.
- Training choices: widths and penalties of the join without the knowledge (0.5 and 3 for whether, 2 and 3 for when). The places make up 0.2 of the typical squared distance, the value chosen in 4 of 5 folds of the graded kernel.
- Rows used: all

### Model selection
- What was being chosen: penalty of the joining weights, cut-offs
- Values tried: C from 0.00001 to 1 in steps of ten
- How the winner was picked: log loss on 5 inner splits of held-out predictions; inner urgency for the cut-offs
- Winner in each of the 5 folds: whether 0.00001 in all; when 0.001, 0.1, 0.00001, 0.1, 0.1. Factors for `>30` are 1.49, 1.49, 1.49, 1.53, 1.42 and for `<30` 4.48, 4.37, 4.26, 4.26, 4.06.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.489 | 0.498 | 0.492 | 0.482 | 0.484 | 0.489 |
| Urgency score, training | 0.551 | - | - | - | - | - |
| Urgency score minus `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.002 | -0.001 | +0.001 | -0.000 | +0.002 |
| Urgency score minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | -0.003 | -0.005 | -0.001 | +0.000 | +0.001 |
| Urgency score minus `pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | -0.001 | +0.002 | +0.004 | +0.003 |
| Urgency score minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.002 | +0.005 | +0.007 | +0.004 | +0.008 |
| ROC-AUC <30, validation | 0.694 | 0.704 | 0.699 | 0.680 | 0.691 | 0.693 |
| ROC-AUC <30, training | 0.754 | - | - | - | - | - |
| ROC-AUC <30 minus `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.001 | +0.001 | +0.001 | +0.002 | +0.002 |
| ROC-AUC <30 minus `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.000 | -0.001 | -0.000 | +0.000 | +0.001 | -0.001 |
| ROC-AUC <30 minus `pca_then_kernel_ridge_regression_rbf_kernel_for_returning_then_for_early_return__one_hot_and_evidence_of_pairs_with_destination_and_components_of_diagnosis_codes_for_when__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.004 | +0.002 | +0.003 | +0.002 | +0.003 |
| ROC-AUC <30 minus `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_kmeans_groups_of_diagnosis_codes_with_similar_patients_and_of_chosen_pairs__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.004 | +0.006 | +0.004 | +0.006 | +0.005 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.702 | 0.615 | 0.656 | - | 0.719 |
| >30 | 0.484 | 0.446 | 0.464 | - | 0.682 |
| <30 | 0.221 | 0.406 | 0.286 | 0.347 | 0.694 |

Macro-F1: 0.469. Accuracy: 0.533.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,377 | 11,884 | 7,094 |
| >30 | 10,164 | 14,273 | 7,552 |
| <30 | 2,725 | 3,362 | 4,158 |

### Status
- **Prediction: Supported.** ROC-AUC of `<30` rises on all folds (+0.0005 to +0.0022, average +0.0012, to 0.6935); urgency does not change (-0.0001).
- **Reason: Confirmed.** Swapped codes give nothing, only the question when improves, and telling both parts gives more than telling one.

### Explanation
- Reason: neither part could relate codes.
  Test: codes swapped at random in both parts, same settings.
  Result: true similarity +0.0012 on all folds, swapped -0.0002. Confirmed.
- Reason: the knowledge is about when.
  Test: log loss of each question.
  Result: when -0.0008 on all folds, whether -0.0001 with folds disagreeing. Confirmed.
- Reason: both parts need it.
  Test: tell only one part.
  Result: only naive Bayes +0.0005 (all folds), only the kernel for when +0.0008 (4 of 5 folds), both +0.0012. Confirmed on average.
- Who gains, thousandths of log loss per patient: another hospital 3.7 (all folds), home with care 0.9 (all folds), home 0.3 (all folds), nursing facility -0.1.
- **Why urgency does not follow:** not tested directly. Swapped codes alone move urgency by -0.0010 to +0.0016 per fold, so an effect this small cannot be seen in it.
- **By the rule written beforehand it does not take the place of the join without the knowledge:** urgency is 0.00015 lower on average (-0.0024, -0.0007, +0.0008, -0.0003, +0.0019). It ties with the join of three told models: urgency -0.0014 and ROC-AUC of `<30` -0.0003, folds disagree in both.
- **Joining weights are not needed:** the plain average of the two parts has urgency +0.00002 against learned weights and ROC-AUC of `<30` -0.00003. Its log loss is 0.0003 worse on all folds.
- **Luck:** the margin is 0.0145 for 106 models. Accuracy is 0.0057 below the join without the knowledge, so the error rate gives no support for either.
- The version without the knowledge, trained again inside `explain`, equals the saved predictions to 3e-8.

### Verified
Not verified. **Needs a verifier before it becomes the final model** (leaks with groups and graded distance, settings of the groups and scales, k-means starts).

### Ideas this raises
- Tell only the kernel for when: no k-means, so no dependence on the machine.
- A plain average instead of joining weights, as its own experiment.

## naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_and_for_returning_times_similarity_to_training_patients__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs

"Candidate" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.

**Script:** experiments/naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_and_for_returning_times_similarity_to_training_patients__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs.py

**Lectures:** 1, 2, 3, 4, 5, 6 (as saved in the script; naive Bayes, kernels, logistic regression, penalties, model selection)

**Compared with:** the candidate

**Direction:** Trust each model only where it knows such patients

**Researcher was in:** FOCUS

**Motivated by:** `naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is`: for whether, the best share of the kernel grew with similarity on all 5 usual folds (0.44 to 0.65), and log loss fell on all folds, by 0.00011. For when, and on ways never seen, it did not. That look learned the weights on validation patients of other folds; this is the honest version. Ways never seen were the alternative, but there the balance hardly followed familiarity.

### Hypothesis
- What we expect: the log loss of whether a patient returns is lower than the candidate's on every fold, by about 0.0001. Urgency shows no clear difference.
- Why we expect it:
  1. The kernels know less about patients who resemble few others, so the learned balance moves towards naive Bayes for them.
  2. They fail there because a kernel ridge with few similar patients answers close to the average.
  3. The gain is tiny because the two models give nearly the same log-odds.
- What result would prove it wrong: log loss not lower on every fold.
  - Reason 1: the kernel's share is not lower for unfamiliar patients on every fold, or a shuffled familiarity gains as much.
  - Reason 2: in the least similar fifth, the kernel's log-odds do not need stretching (slope above 1) more than those of naive Bayes on every fold.
  - Reason 3: moving the balance from one half to three quarters costs more than twice what the squared difference of the log-odds predicts, or more than 0.002.

### Setup
- Input features: all columns, as in the candidate.
- Model:
  - Naive Bayes with pairs and one RBF kernel ridge per question, unchanged from the candidate (missing values and rare values also as there).
  - The join for *when* is that of the candidate.
  - The join for *whether* also gets the similarity, similarity times the average log-odds, and similarity times each model's distance from that average.
- Training choices:
  - Similarity is the logarithm of the average kernel value to the training patients, scaled on the training folds and cut at 4 spreads.
  - For training patients it comes from the 3-split held-out models, so nobody is compared with themselves or their own part. Validation patients differ from them by only 0.003 spreads on average.
  - Similarity and its product with the average are practically unpenalised. Only the changing balance is pulled towards zero, so the model can choose to ignore it.
- Rows used: all.

### Model selection
- What was being chosen: C (inverse penalty) of each join, and the two class cut-offs.
- Values tried: C = 0.00001, 0.0001, 0.001, 0.01, 0.1, 1. Kernel width and penalty were fixed as in the candidate.
- How the winner was picked: log loss on 5 splits of the inner held-out predictions; cut-offs by urgency on the same predictions.
- Winner in each of the 5 folds: C for whether 0.01, 0.01, 0.1, 0.1, 0.01. Cut-off factors (>30, <30): (1.419, 4.055), (1.492, 4.263), (1.455, 4.158), (1.492, 4.158), (1.419, 3.955).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.488 | 0.501 | 0.493 | 0.480 | 0.481 | 0.486 |
| Urgency score, training | 0.555 | - | - | - | - | - |
| Urgency score minus `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` | -0.001 | +0.000 | +0.000 | -0.000 | -0.003 | -0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.697 | 0.630 | 0.662 | - | 0.719 |
| >30 | 0.485 | 0.450 | 0.467 | - | 0.682 |
| <30 | 0.226 | 0.383 | 0.284 | 0.336 | 0.692 |

Macro-F1: 0.471. Accuracy: 0.539.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 31,086 | 11,816 | 6,453 |
| >30 | 10,617 | 14,383 | 6,989 |
| <30 | 2,872 | 3,448 | 3,925 |

The score of the hypothesis, from `explain` in the results file:

| Log loss of whether | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| This model | 0.609579 | 0.607507 | 0.606075 | 0.613296 | 0.611331 | 0.609688 |
| Candidate, saved run | 0.609686 | 0.607502 | 0.606328 | 0.613411 | 0.611408 | 0.609780 |

- Log loss lower by 0.000106 (in 0.00001: -0.5, 25.3, 11.4, 7.7, 9.1).

### Status
- **Prediction: Inconclusive.** Log loss of whether fell by the expected 0.0001 on average, but on four folds only; urgency shows no clear difference.
- **Reason: Partly confirmed.** The balance moves as expected and hardly matters; shrinking towards the average failed its test, and the kernel's weakness stays unexplained.

### Explanation
- Reason 1: for unfamiliar patients the balance belongs nearer to naive Bayes.
  Test: learned shares, and the same join with other things in the place of similarity.
  Result: **confirmed.** The kernel's share for patients one spread below average, average and one spread above is 0.41, 0.53, 0.65, and it rises on every fold. Log loss lower than the join of the same models by:

  | In the place of similarity | Average | Folds (in 0.00001) |
  |---|---|---|
  | Similarity (this model) | 0.000107 | -0.4, 25.4, 11.5, 7.7, 9.3 |
  | Similarity known, one balance | 0.000001 | 0.0, 3.3, 0.1, -1.6, -1.0 |
  | Similarity shuffled | -0.000011 | -8.7, 2.7, 0.3, -1.1, 1.1 |
  | Rows behind the pairs | 0.000050 | -3.1, 20.5, -20.1, 10.8, 17.1 |
  | Earlier inpatient visits | 0.000068 | 4.5, 16.0, -9.6, 9.5, 13.7 |

  - So the changing balance makes the gain, not knowing the similarity. But the plain number of earlier inpatient visits reaches 64% of it. All patients with 4 or more visits are in the least similar fifth, so similarity is partly another name for a long history.
- Reason 3: the balance matters little because the models agree.
  Test: cost of a wrong balance, against the cost calculated from the squared difference of the log-odds.
  Result: **confirmed.** The log-odds correlate 0.908. A quarter more or less costs 0.00072, exactly as predicted (0.00072). A share of 0.75 costs 0.00054. Using only naive Bayes costs 0.0032, only the kernel 0.0026. The learned shift is about 0.12 per spread of similarity, so its gain has to be tiny.
- **Reason 2, few similar patients pull the kernel's answer towards the average:** rejected by the rule written before. In the least similar fifth, the slope needed by the kernel is larger than that of naive Bayes on every fold (1.057 against 0.980), but on fold 4 it is 0.996, not above 1. The effect is small, and stretching all answers alike cannot repair a wrong order.
- Checks added after the first run (same experiment run again; only `explain` changed): why does the kernel rank patients with 4 or more earlier visits worse? ROC-AUC of whether: naive Bayes 0.703, kernel 0.681, lower on all folds; about 655 patients per fold.
  - **The kernel loses the effect of the number of visits:** rejected. Giving the number back raises the kernel to 0.686 and naive Bayes to 0.705, so the gap only shrinks from 0.022 to 0.019.
  - **The penalty shrinks these patients too much:** rejected. A ten times smaller penalty makes them worse (0.657 against 0.681).
  - **The kernel is too local for them:** not decided. An eight times wider kernel with a ten times smaller penalty gives 0.691, less than half of the gap and better on 4 of 5 folds. Over all patients it is worse on every fold (0.714 against 0.717).
- **What the balance does for these patients:** their ROC-AUC rises from 0.704 (join of the same models) to 0.707, on 4 of 5 folds. They are only 3.6% of all rows, which hides it in every overall score.
- **Urgency** is lower by 0.001, almost all from folds 4 and 5. Ranking there did not fall (ROC-AUC of NO and `<30` both higher), so this comes from the cut-offs, not from worse ranking.

### Verified
Not needed (the main agent may decide otherwise if the whole idea is to be given up).

### Ideas this raises
- Before learning any balance for two models, calculate from the difference of their log-odds how much it could gain.
- A separate look at why naive Bayes ranks patients with a long history better than a kernel.

## ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`

**Lectures:** 1, 2, 3, 5, 6, 7, 8

**Compared with:** `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` (look-alikes); `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Patients grouped by what matters for them

**Researcher was in:** FOCUS

**Names used here:** look-alikes: `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by effects: `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by strengths: `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; themes of strengths: `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; additive model: `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; the kernel: `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Effects and strengths are defined in `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients`. "Gain" means ROC-AUC minus the additive model with penalty 300, for NO / >30 / <30, averaged over 5 folds. "Over the kernel's score" means the additive model already has the kernel's three scores as columns.

**Motivated by:** `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients` showed that the effects are real, so groups made of them are not noise. Only the grouping changes against the earlier clustering experiment, so this tests our explanation of why clusters failed.

### Hypothesis
- What we expect: ROC-AUC of NO higher on every fold than with groups of look-alikes.
- Why we expect it:
  1. Look-alike groups say what single columns already say; effects hold only what single columns cannot say.
  2. An effect mixes strength with the patient's own value, so the groups should help mostly through their levels and hardly through separate weights.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if as many groups cut from the kernel's own score, or by destination, gain as much, or if nothing is gained over the kernel's score. Reason 2 is wrong if levels alone give less than half of the gain.

### Setup
- Input features: as in the look-alike experiment (additive columns with number levels, 60 principal components), plus groups. The kernel sees all columns one-hot and scaled, times the root of the ridge weights. Missing values stay a category of their own.
- Model: RBF kernel ridge, then the table of effects (47 columns x 3 classes), then k-means, then ridge regression with a level and 60 component weights per group.
- Training choices: additive columns have penalty 300, as before.
- Rows used: all

### Model selection
- What was being chosen: number of groups, penalty of the group columns, class factors.
- Values tried: 2, 5, 10, 20, 50 groups; penalties 100 to 30,000.
- How the winner was picked: urgency on 3 inner splits.
- Winner in each of the 5 folds: 5, 50, 10, 10, 10 groups; penalty 3,000 in all. Factors for >30: 1.45, 1.53, 1.49, 1.49, 1.45; for <30: 4.16, 4.26, 4.16, 4.06, 4.16. Fold 2 is at the edge (50), where inner urgency was almost flat (0.4785 to 0.4789).

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.482 | 0.490 | 0.485 | 0.476 | 0.478 | 0.480 |
| Urgency score, training | 0.501 | - | - | - | - | - |
| Urgency score minus `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.004 | +0.003 | +0.007 | +0.004 | +0.003 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.005 | +0.003 | +0.007 | +0.006 | +0.005 |
| ROC-AUC NO, validation | 0.710 | 0.711 | 0.712 | 0.706 | 0.709 | 0.711 |
| ROC-AUC NO, training | 0.721 | - | - | - | - | - |
| ROC-AUC NO minus `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.002 | +0.005 | +0.006 | +0.005 | +0.006 |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.004 | +0.008 | +0.008 | +0.007 | +0.009 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.693 | 0.610 | 0.649 | - | 0.710 |
| >30 | 0.479 | 0.445 | 0.461 | - | 0.672 |
| <30 | 0.217 | 0.389 | 0.278 | 0.335 | 0.681 |

Macro-F1: 0.463. Accuracy: 0.528.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,118 | 12,110 | 7,127 |
| >30 | 10,505 | 14,238 | 7,246 |
| <30 | 2,868 | 3,393 | 3,984 |

### Status
- **Prediction: Supported.** ROC-AUC of NO is higher than with look-alikes on all 5 folds, on average by 0.005; urgency by 0.004.
- **Reason: Partly confirmed.** Levels carry the whole gain, as expected; but groups cut from the kernel's own score do as well.

### Explanation

| 20 groups by | Levels only | Levels and weights | Levels and weights, over the kernel's score |
|---|---|---|---|
| Effects | 0.0082 / 0.0085 / 0.0066 | 0.0075 / 0.0078 / 0.0060 | 0.0004 / 0.0007 / 0.0011 |
| The kernel's score | 0.0088 / 0.0092 / 0.0057 | 0.0055 / 0.0057 / 0.0028 | -0.0003 / -0.0004 / -0.0004 |
| Look-alikes | 0.0000 / 0.0003 / -0.0002 | 0.0028 / 0.0028 / 0.0012 | 0.0001 / -0.0000 / -0.0007 |
| Kind of destination (6 groups) | 0.0005 / 0.0001 / 0.0006 | 0.0038 / 0.0030 / 0.0046 | 0.0001 / 0.0001 / 0.0003 |

- **Effect groups hold something the kernel's prediction does not:** rejected for the most part.
  Test: equally many groups cut from the kernel's score, and the gain over the kernel's score.
  Result: score groups gain as much for NO and >30 (0.0088 against 0.0082 for NO). Over the score almost nothing is left, except a small gain for <30 on all folds (0.0011 with weights, 0.0014 with levels only).
- Reason: the groups help through levels, not weights.
  Test: levels only against levels and weights.
  Result: levels alone give 109% of the gain for NO; the added weights only cost. Confirmed.
- Groups handed to the wrong patients lose 0.0001 to 0.0013 for NO.
- **Random starts of k-means:** over 4 starts, the gain for NO varies by at most 0.0008 within a fold and never falls below 0.0047. Groups from different starts agree only partly (adjusted Rand index 0.41 to 0.95), so the gain is stable and the groups are not.

### Verified
Not needed

### Ideas this raises
- Group by strength, which does not depend on the patient's own value.

## ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`

**Lectures:** 1, 2, 3, 5, 6, 7, 8

**Compared with:** the look-alike experiment (as above); the experiment with groups by effects; the additive ridge regression with number levels

**Direction:** Patients grouped by what matters for them

**Researcher was in:** FOCUS

**Names used here:** look-alikes: `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by effects: `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by strengths: `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; themes of strengths: `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; additive model: `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; the kernel: `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Effects and strengths are defined in `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients`. "Gain" means ROC-AUC minus the additive model with penalty 300, for NO / >30 / <30, averaged over 5 folds. "Over the kernel's score" means the additive model already has the kernel's three scores as columns.

**Motivated by:** Groups by effects only passed on the kernel's prediction, so they never tested whether patients who need the same weights can be grouped. Strengths test exactly that.

### Hypothesis
- What we expect: ROC-AUC of NO higher on every fold than with look-alikes. A control of `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` already pointed this way (0.0063 against 0.0028); the script says so. The uncertain part was the reason.
- Why we expect it:
  1. Patients of one group need similar weights, so separate weights work better there.
  2. The rest of the gap to the kernel is lost because each group learns from its own patients only.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if, with 20 groups, the step from levels to weights gains no more than in look-alikes on any fold, or if weights fitted without noise do not reproduce at least 0.10 more of what the kernel changes. Reason 2 is wrong if fitting without noise gains less than half of what is missing.

### Setup
As the experiment with groups by effects. The one change is that k-means gets strengths.
- Rows used: all

### Model selection
- What was being chosen, values tried, how the winner was picked: as in the experiment with groups by effects.
- Winner in each of the 5 folds: 2, 20, 5, 10, 5 groups; penalty 300, 1,000, 10,000, 1,000, 3,000. Factors for >30: 1.49, 1.49, 1.45, 1.42, 1.45; for <30: 4.16, 4.06, 4.06, 3.86, 4.06. The choice jumps because inner urgency is nearly flat. Fold 1 is at the lower edge (2 groups), and no smaller grouping exists.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.479 | 0.486 | 0.485 | 0.470 | 0.476 | 0.477 |
| Urgency score, training | 0.500 | - | - | - | - | - |
| Urgency score minus `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.000 | +0.002 | +0.002 | +0.003 | -0.001 |
| Urgency score minus `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.004 | -0.000 | -0.006 | -0.002 | -0.003 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.001 | +0.003 | +0.002 | +0.004 | +0.002 |
| ROC-AUC NO, validation | 0.707 | 0.708 | 0.713 | 0.702 | 0.707 | 0.705 |
| ROC-AUC NO, training | 0.718 | - | - | - | - | - |
| ROC-AUC NO minus `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | -0.001 | +0.007 | +0.002 | +0.003 | -0.000 |
| ROC-AUC NO minus `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | -0.003 | -0.003 | +0.002 | -0.004 | -0.002 | -0.006 |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.001 | +0.009 | +0.004 | +0.005 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.688 | 0.618 | 0.651 | - | 0.707 |
| >30 | 0.476 | 0.436 | 0.455 | - | 0.668 |
| <30 | 0.216 | 0.379 | 0.276 | 0.330 | 0.677 |

Macro-F1: 0.461. Accuracy: 0.528.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,510 | 11,926 | 6,919 |
| >30 | 10,886 | 13,949 | 7,154 |
| <30 | 2,951 | 3,406 | 3,888 |

### Status
- **Prediction: Inconclusive.** ROC-AUC of NO is 0.002 higher on average, but slightly lower on folds 1 and 5.
- **Reason: Rejected.** Separate weights gain no more than among look-alikes, and learning without noise hardly helps: few groups are too coarse.

### Explanation
- **Patients of a group need the same weights:** rejected.
  Test: the step from levels to levels and weights, with 20 groups.
  Result: 0.0029 for NO against 0.0028 in look-alikes, and lower on fold 2. Strength groups are ahead only through their levels (0.0034 against 0.0000), which again carry part of the prediction.
  Test: fit the weights to a finished score instead of the classes, and see how much of its change comes back (NO).

| 20 groups, share reproduced | Levels | Levels and weights | Added by weights |
|---|---|---|---|
| Aim: the kernel. Strengths | 0.24 | 0.50 | 0.26 |
| Aim: the kernel. Look-alikes | 0.02 | 0.32 | 0.30 |
| Aim: products of 60 components. Strengths | 0.18 | 0.51 | 0.33 |
| Aim: products of 60 components. Look-alikes | 0.04 | 0.53 | 0.49 |

  Result: strength groups reproduce 0.18 more of the kernel in total, which passes that line, but the lead comes from levels. Their weights add no more than those of look-alikes. For a target that does not come from the kernel, they have no lead at all.
- **Each group has too few patients to learn from:** rejected. Fitting without noise raises the gain for NO only from 0.0063 to 0.0070, far below half of the missing 0.0059.
- Reason (found instead): 20 groups cannot express the combinations. Even without noise they reproduce only half of what the kernel changes. `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` tests whether the cutting is the cause.
- **Random starts:** within a fold, the gain for NO varies by up to 0.0024 over 4 starts, as large as the average lead over look-alikes.
- Urgency: +0.001 over look-alikes, folds disagree; -0.003 against groups by effects on all folds.

### Verified
Not needed

### Ideas this raises
- Let weights change gradually along the themes instead of jumping between groups.

## ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`

**Lectures:** 1, 2, 3, 5, 6, 8

**Compared with:** the experiment with groups by strengths; the experiment with groups by effects; the additive ridge regression with number levels; `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**Direction:** Patients grouped by what matters for them

**Researcher was in:** FOCUS

**Names used here:** look-alikes: `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by effects: `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by strengths: `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; themes of strengths: `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; additive model: `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; the kernel: `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Effects and strengths are defined in `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients`. "Gain" means ROC-AUC minus the additive model with penalty 300, for NO / >30 / <30, averaged over 5 folds. "Over the kernel's score" means the additive model already has the kernel's three scores as columns.

**Motivated by:** Groups by strengths failed neither for lack of patients nor because strengths are noise. The remaining suspect was the cutting. Replacing k-means by PCA changes only that.

### Hypothesis
- What we expect: ROC-AUC of NO higher on every fold than with groups made of the same strengths.
- Why we expect it:
  1. Strengths change gradually, and a group replaces them by one value for all its patients.
  2. Few themes are enough.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if 20 groups of the same 5 themes gain as much, or if themes without noise do not reproduce at least 0.10 more. Reason 2 is wrong if 5 themes give less than 80% of the gain of 20. The themes are nothing special if the patients' own components gain as much in their place. They only pass on the prediction if they give over half of the gain without products.

### Setup
- Input features: additive columns with number levels, plus d themes of strengths and all their products with 60 components.
- Model: RBF kernel ridge, then the table of strengths, then PCA, then ridge regression. All themes are divided by the spread of the first, so important themes count more.
- Training choices: additive columns have penalty 300.
- Rows used: all

### Model selection
- What was being chosen: number of themes, penalty, class factors.
- Values tried: 1, 2, 3, 5, 10, 20 themes; penalties 100 to 30,000.
- How the winner was picked: urgency on 3 inner splits.
- Winner in each of the 5 folds: 20, 10, 20, 10, 20 themes; penalty 3,000 in all. Factors for >30: 1.45, 1.49, 1.49, 1.42, 1.53; for <30: 3.86, 4.06, 4.16, 4.16, 4.06. Three folds chose the edge (20). I did not extend the range, because inner urgency from 5 to 20 themes differs by at most 0.0011.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.484 | 0.492 | 0.493 | 0.474 | 0.477 | 0.482 |
| Urgency score, training | 0.505 | - | - | - | - | - |
| Urgency score minus `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.005 | +0.006 | +0.008 | +0.004 | +0.002 | +0.005 |
| Urgency score minus `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | +0.008 | -0.002 | -0.000 | +0.002 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.007 | +0.011 | +0.006 | +0.005 | +0.007 |
| Urgency score minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | -0.001 | +0.006 | -0.002 | +0.000 | -0.000 |
| ROC-AUC NO, validation | 0.714 | 0.717 | 0.718 | 0.710 | 0.711 | 0.713 |
| ROC-AUC NO, training | 0.725 | - | - | - | - | - |
| ROC-AUC NO minus `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.007 | +0.009 | +0.004 | +0.008 | +0.005 | +0.008 |
| ROC-AUC NO minus `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.004 | +0.006 | +0.006 | +0.003 | +0.003 | +0.002 |
| ROC-AUC NO minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.011 | +0.010 | +0.014 | +0.011 | +0.010 | +0.011 |
| ROC-AUC NO minus `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.000 | +0.006 | +0.001 | +0.001 | +0.001 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.697 | 0.610 | 0.650 | - | 0.714 |
| >30 | 0.480 | 0.460 | 0.469 | - | 0.676 |
| <30 | 0.221 | 0.380 | 0.279 | 0.332 | 0.681 |

Macro-F1: 0.466. Accuracy: 0.532.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,103 | 12,404 | 6,848 |
| >30 | 10,330 | 14,722 | 6,937 |
| <30 | 2,785 | 3,567 | 3,893 |

### Status
- **Prediction: Supported.** ROC-AUC of NO is higher than with groups of the same strengths on all 5 folds, on average by 0.007.
- **Reason: Partly confirmed.** Gradual change beats cutting; but five themes give 78% of the gain of twenty for NO, just below the 80% required.

### Explanation
- Reason: strengths change gradually, and cutting loses that.
  Test: the same 5 themes, used gradually or cut into 20 groups (penalty 3,000).
  Result: gain 0.0091 / 0.0091 / 0.0050 against 0.0055 / 0.0051 / 0.0033, although the gradual version has 305 extra columns and the groups 1,220. Without noise it reproduces 0.59 / 0.56 / 0.43 of what the kernel changes, against 0.48 / 0.43 / 0.28. Confirmed.
- **Five themes are enough:** rejected, narrowly.
  Test: gain with 5 against 20 themes. Result: 0.0091 against 0.0117 for NO, 78%.
- Reason: themes of strengths are better than any directions.
  Test: put other numbers in their place.
  Result: the first 5 components of the patients gain 0.0061 / 0.0054 / 0.0021, and 5 random directions of the strengths 0.0082 / 0.0078 / 0.0029. Themes of the wrong patients lose on all folds. Confirmed, but the lead over random directions is small.
- **The themes only pass on the kernel's prediction:** rejected by the rule. Five themes without products give 0.0035 of 0.0089 for NO at penalty 300 (39%). But over the kernel's score, 5 themes with products add only 0.0005 / 0.0007 / -0.0007, so they hold little the kernel does not know.
- Against products of components: ROC-AUC of NO +0.002 and >30 +0.002 on all folds, urgency +0.001, no clear difference.
- Surprise in a control: 5 themes of *effects* without any product gained 0.0114 / 0.0118 / 0.0086. This led to `ridge_then_rbf_kernel_then_pca_of_effects_of_columns_then_ridge_regression__number_levels_plus_effect_themes__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.

### Verified
Not needed

### Ideas this raises
- Themes of effects as the only extra inputs.

## ridge_then_rbf_kernel_then_pca_of_effects_of_columns_then_ridge_regression__number_levels_plus_effect_themes__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs

**Script:** `experiments/ridge_then_rbf_kernel_then_pca_of_effects_of_columns_then_ridge_regression__number_levels_plus_effect_themes__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`

**Lectures:** 1, 2, 3, 5, 6, 8

**Compared with:** `ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; the kernel ridge experiment on all rows with chosen cut-offs; the additive ridge regression with number levels; the experiment with themes of strengths

**Direction:** Patients grouped by what matters for them

**Researcher was in:** FOCUS

**Names used here:** look-alikes: `kmeans_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by effects: `ridge_then_rbf_kernel_then_kmeans_of_effects_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; groups by strengths: `ridge_then_rbf_kernel_then_kmeans_of_strengths_of_columns_then_ridge_regression__number_levels_plus_separate_weights_of_components_for_each_cluster__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; themes of strengths: `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; additive model: `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; the kernel: `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Effects and strengths are defined in `combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients`. "Gain" means ROC-AUC minus the additive model with penalty 300, for NO / >30 / <30, averaged over 5 folds. "Over the kernel's score" means the additive model already has the kernel's three scores as columns.

**Motivated by:** the last control in `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. Kernel PCA needed hundreds of directions of the same kernel.

**What is novel:** PCA of what a kernel says about patients, not of the patients. It follows from our finding that variance is not importance: here, large variation means a large change of the prediction.

### Hypothesis
- What we expect: ROC-AUC of >30 higher on every fold than with 1,000 components of kernel PCA after removing single columns.
- Why we expect it:
  1. Effects are ordered by how much they change a prediction, so a handful of themes holds what matters.
  2. The kernel trusts all combinations equally (one penalty), while themes let each kind of combination get its own weight.
- What result would prove it wrong: equal or lower on any fold. Reason 1 is wrong if 5 themes give less than 90% of the gain of 50. Reason 2 is wrong if themes do not raise >30 on every fold over the kernel's score, or if none of the six columns with the largest effects gets, on all folds, more than 1.25 or less than 0.8 times the kernel's weight.

### Setup
- Input features: additive columns with number levels, plus d themes of effects. No products, and no raw kernel score among the inputs.
- Model: RBF kernel ridge, then the table of effects, then PCA, then ridge regression. The kernel is still needed to calculate the themes of a new patient.
- Rows used: all

### Model selection
- What was being chosen: number of themes, penalty, class factors.
- Values tried: 1, 2, 3, 5, 10, 20, 50 themes; penalties 30 to 30,000.
- How the winner was picked: urgency on 3 inner splits.
- Winner in each of the 5 folds: 50, 20, 20, 50, 50 themes; penalty 30, 10,000, 1,000, 3,000, 300. Factors for >30: 1.45, 1.45, 1.49, 1.49, 1.49; for <30: 3.86, 3.96, 4.26, 4.16, 4.16. 50 is the edge, but 50 themes hold 99% of the variation, so a wider range cannot add much. The penalty hardly matters for so few columns.

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | 0.486 | 0.499 | 0.490 | 0.479 | 0.483 | 0.481 |
| Urgency score, training | 0.499 | - | - | - | - | - |
| Urgency score minus `ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.006 | +0.001 | +0.004 | +0.003 | +0.001 |
| Urgency score minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.003 | -0.000 | +0.002 | +0.003 | +0.001 |
| Urgency score minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.010 | +0.014 | +0.008 | +0.011 | +0.011 | +0.006 |
| Urgency score minus `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.006 | -0.003 | +0.005 | +0.006 | -0.001 |
| ROC-AUC >30, validation | 0.678 | 0.681 | 0.677 | 0.675 | 0.677 | 0.680 |
| ROC-AUC >30, training | 0.688 | - | - | - | - | - |
| ROC-AUC >30 minus `ridge_then_kernel_pca_rbf_kernel_after_removing_number_levels_then_ridge_regression__number_levels_plus_components_of_columns_times_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.003 | +0.003 | +0.002 | +0.003 | +0.003 | +0.003 |
| ROC-AUC >30 minus `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.001 | +0.002 | -0.001 | +0.000 | +0.000 | +0.002 |
| ROC-AUC >30 minus `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.014 | +0.015 | +0.015 | +0.012 | +0.013 | +0.014 |
| ROC-AUC >30 minus `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | +0.002 | +0.004 | +0.001 | +0.002 | +0.004 | +0.003 |

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | 0.698 | 0.614 | 0.653 | - | 0.715 |
| >30 | 0.482 | 0.464 | 0.473 | - | 0.678 |
| <30 | 0.225 | 0.380 | 0.282 | 0.334 | 0.685 |

Macro-F1: 0.469. Accuracy: 0.535.

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | 30,300 | 12,363 | 6,692 |
| >30 | 10,338 | 14,831 | 6,820 |
| <30 | 2,776 | 3,573 | 3,896 |

### Status
- **Prediction: Supported.** ROC-AUC of >30 is higher than with kernel PCA components on all 5 folds, on average by 0.003.
- **Reason: Partly confirmed.** The kernel's equal trust is confirmed; five themes give 87% of the gain of fifty, just below the 90% required.

### Explanation

| Themes | Gain | Gain over the kernel's score |
|---|---|---|
| 1 | 0.0078 / 0.0057 / 0.0052 | 0.0001 / -0.0000 / 0.0005 |
| 2 | 0.0109 / 0.0114 / 0.0052 | 0.0010 / 0.0015 / 0.0007 |
| 3 | 0.0111 / 0.0116 / 0.0074 | 0.0010 / 0.0016 / 0.0014 |
| 5 | 0.0114 / 0.0118 / 0.0086 | 0.0011 / 0.0017 / 0.0016 |
| 20 | 0.0128 / 0.0136 / 0.0086 | 0.0015 / 0.0025 / 0.0013 |
| 50 | 0.0135 / 0.0142 / 0.0089 | 0.0018 / 0.0028 / 0.0012 |

- **Five themes are enough:** rejected, narrowly. They give 87% of the average gain of 50. Two give 75% and three 82%, so the gain is concentrated but has a tail.
- Reason: the kernel trusts all combinations equally, and should not.
  Test: gain over the kernel's score; weight of each column's effects fitted to the classes, divided by the weight fitted to the kernel's score.
  Result: the themes raise >30 on all folds. The ratios lie beyond the limits on all 5 folds for:
  - destination, for <30: 2.2 to 2.4 (the kernel trusts it too little);
  - payer, for NO and >30: 1.4 to 1.8 (too little);
  - earlier inpatient visits: 0.6 to 0.8 for NO, 0.2 to 0.6 for >30, about 0 or below for <30 (too much).

  Confirmed.
- What the themes are:
  - Theme 1 is the same in every fold: earlier inpatient visits (49 to 61%) and destination (27 to 40%). The pair of these two explains 36 to 43% of it on validation patients, and age with inpatient visits 14 to 19%.
  - Theme 2: payer (39 to 48%), admission source (16 to 28%) and specialty (16 to 23%), so the way of recording.
  - Themes 3 to 5 mix destination and inpatient visits, and change order between folds.
- The table matters at least as much as the PCA: 20 random directions of the effects gain 0.0117 / 0.0115 / 0.0079. With 5 numbers PCA clearly matters (0.0114 against 0.0060 for NO).
- Other scores:
  - Against kernel PCA: urgency +0.0030, on all folds.
  - Against the kernel: urgency +0.0017 on average, but -0.0003 on fold 2, so no clear difference. ROC-AUC differences are 0.0007 or less on average and the folds disagree.
  - Error rate against the kernel: lower by 0.0014, far below the margin of 0.0145, so any lead there may be luck.
- Limit of the comparison with kernel PCA: the themes come from a kernel that has seen the classes, while kernel PCA never sees them. That few themes are enough shows how compact the kernel's answers are, not that kernel PCA searched badly.
- Overfitting is small: training urgency 0.499 against 0.486 on validation.

### Verified
Not needed

### Ideas this raises
- Give the kernel for when a separate penalty for combinations with the destination.
