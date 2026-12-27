# Exploration

Looking at the training data to understand it, oldest first. The entry format is defined in `CLAUDE.md`.

## pairs_of_classes__by_variance_explained_with_unlimited_rows

**Script:** explorations/pairs_of_classes__by_variance_explained_with_unlimited_rows.py
**Question:** is `<30` against `>30` hard because the columns lack the information, or because a linear model cannot use it?
**What was done:** for each pair of classes, one unpenalised linear regression on a 0/1 target, with three sets of columns: as they are, any shape per column, and with the products of common columns. A model with m weights fits a known part of the noise in n rows. Removing it (adjusted R²) estimates what the same set could explain with unlimited rows, separate from the shortage of rows. R² was then translated into ROC-AUC, assuming normal scores with equal spread. This was done on all visits, and on one random visit per patient, because the formula assumes independent rows. (Patient numbers were used only to keep one visit each.)
**What we saw:**

| Adjusted R² (translated ROC-AUC), all visits | Columns as they are | Any shape per column | Plus products |
|---|---|---|---|
| `<30` against `>30` | 0.049 (0.646) | 0.051 (0.648) | 0.060 (0.662) |
| `<30` against NO | 0.124 (0.760) | 0.128 (0.764) | 0.149 (0.784) |
| `>30` against NO | 0.115 (0.699) | 0.123 (0.706) | 0.146 (0.725) |

- With one visit per patient the pattern is the same. `<30` against `>30`: 0.056, 0.058, 0.068 (ROC-AUC 0.662, 0.665, 0.679).
- Even with unlimited rows and products, over 90% of the variation between `<30` and `>30` stays unexplained by these columns. The pair is hard mainly because this information is missing, not because a line cannot use it.
- Products hold real extra information for every pair. For `<30` against `>30` they add 0.010; the spread with shuffled labels is 0.0014.
- The best trained model here reaches 0.628 for this pair, so part of the distance to about 0.66 is shortage of rows, and part is the translation, which is too optimistic.
- The method passed three checks. Shuffled labels give 0.000. A planted 3% is found as 0.030 to 0.032. Halves of the rows give about the same adjusted value as all rows although their raw values differ a lot (products, `<30` against `>30`: raw 0.151 and 0.160, adjusted 0.056 and 0.066; all rows 0.108 and 0.060).
**What this does not show:** it covers these sets of columns only: categories under 50 rows are merged, only products of common columns are used, and there are no products of three. The translation into ROC-AUC is too high by 0.001 to 0.021 on all visits (up to 0.031 with one visit per patient), so R² is the safer number. On all visits the rows of one patient are not independent.
**Ideas this raises:**
- A better representation of diagnoses is the main untested place for more information about `<30` against `>30`.
- Use this method to judge a new set of columns before tuning any model.

## numeric_columns__shape_of_the_log_odds_of_each_class

**Script:** explorations/numeric_columns__shape_of_the_log_odds_of_each_class.py
**Question:** logistic regression assumes straight-line log-odds in every numeric column. For which columns is this wrong, and does a logarithm or a split into ranges repair it?
**What was done:** all training rows, the 8 numeric columns one at a time. Observed log-odds of each pair of classes in up to 20 ranges, and the held-out log loss gained over the class shares (0.9456) by a straight line, a straight line in the logarithm, and ranges, over the 5 folds. Run again after a correction: the first version merged the values 0 and 1 of the visit counts.
**What we saw:**
- `number_inpatient` is by far the strongest: 0.0288 as a line, 0.0305 as a logarithm, 0.0304 as ranges. The next, `number_emergency`, gains 0.0083, 0.0092 and 0.0087.
- The log-odds of returning flatten with more visits. For `>30` against NO they are -0.72, -0.07, 0.31 and 0.46 for 0, 1, 2 and 3 inpatient visits, and 0.85 for more.
- `num_medications` rises and then falls: ranges gain 0.0041, a line only 0.0013. `>30` against NO goes from -0.88 (up to 6) to about -0.27 (18 to 24) and back to -0.64 (over 31).
- `number_outpatient` separates returning from not returning, but not when: `<30` against `>30` goes from -1.13 at 0 visits to -1.27 at 3 or more.
- `num_lab_procedures` holds almost nothing (0.0008).
**What this does not show:** each column was examined alone, so the curves may partly come from other columns. Better log loss does not mean a better urgency score.
**Ideas this raises:**
- Use logarithms for the earlier-visit columns.
- Use ranges for `num_medications`.

## every_column__what_it_tells_about_returning_and_about_timing

**Script:** explorations/every_column__what_it_tells_about_returning_and_about_timing.py
**Question:** which columns tell whether a patient returns, which tell when, and what do the values that point to an early return have in common?
**What was done:** every column alone, numeric ones in ranges, on all training rows. Held-out log loss gained (in thousandths) for "returns" on all rows, and for "within 30 days" on returning patients only. Then the values with the most unusual share of early returns, with at least 100 returning rows.
**What we saw:** overall 46.1% return, and 24.3% of those within 30 days.

| Column | Whether | When |
|---|---|---|
| number_inpatient | 28.2 | 4.7 |
| discharge_disposition_id | 14.8 | 10.0 |
| diag_1 | 11.9 | 4.0 |
| diag_2 | 9.5 | 1.2 |
| number_emergency | 8.6 | 0.3 |
| diag_3 | 8.5 | 0.8 |
| number_diagnoses | 7.0 | 0.1 |
| number_outpatient | 6.1 | 0.0 |
| medical_specialty | 5.3 | 1.2 |

- Only discharge disposition, `number_inpatient`, `diag_1`, `medical_specialty`, `diag_2`, `time_in_hospital`, `num_procedures`, `insulin` and `weight` help with timing on every fold; the last four gain under 1.
- Share of early returns among returning patients, by discharge code: home 0.21 (code 1), home with health service 0.24 (6), nursing facility 0.29 (3), another hospital 0.34 (2), other inpatient care 0.42 (5), rehabilitation 0.52 (22), psychiatric hospital 0.62 (28, only 130 rows).
- These places differ less in how many return at all: 0.45, 0.55, 0.50, 0.48, 0.51, 0.53 and 0.61.
- Other early signs: first diagnosis V58 (0.58) and 434 (0.35), and more than 3 inpatient visits (0.39). First diagnoses 786 (0.17) and 486 (0.18) point to later returns.
- Code 11 (died, 1,475 rows) never returns.
**What this does not show:** columns were examined alone, so they may repeat each other. We cannot see whether an early return was planned. Many values were compared, so the smaller deviations may be chance.
**Ideas this raises:**
- Group discharge codes and admission sources by kind of care.
- Test whether early returns from rehabilitation are planned care rather than a worsening condition.

## ranking_of_whether_and_when_patients_return__by_number_of_training_patients

**Script:** explorations/ranking_of_whether_and_when_patients_return__by_number_of_training_patients.py
**Question:** is what remains a lack of patients, or of information that a linear model can use?
**What was done:** binary L2 logistic regressions on 5% to 100% of the training patients, 5 folds, `C` chosen again for each size by inner log loss (0.001 to 0.1, 3 inner splits). ROC-AUC in training and validation.
**What we saw:**

| Question | 5% | 10% | 20% | 40% | 70% | 100% | Training, 100% |
|---|---|---|---|---|---|---|---|
| Returns or not | 0.669 | 0.683 | 0.691 | 0.697 | 0.699 | 0.701 | 0.713 |
| Within 30 days, if returning | 0.586 | 0.596 | 0.608 | 0.616 | 0.619 | 0.622 | 0.647 |
| `<30` against NO | 0.690 | 0.704 | 0.718 | 0.725 | 0.729 | 0.732 | 0.752 |

- Timing is harder in itself, not only because it has fewer rows: with similar numbers of rows, returning reaches 0.697 (29,362 rows) and timing 0.622 (33,787 rows).
- Going from 70% to 100% of patients still adds 0.0015, 0.0036 and 0.0031.
- With all patients, the gap between training and validation is 0.012 for returning and 0.024 for timing.
- If the curves meet between training and validation, more patients could lift a linear model on timing to somewhere between 0.62 and 0.65, still far below returning.
**What this does not show:** whether a non-linear model or a better description of the columns finds more; it only covers this linear model with these columns. That the curves will meet is an assumption. For the two questions with NO, the chosen `C` was mostly 0.1, the edge of the range; a wider search elsewhere found 0.1 best for returning.
**Ideas this raises:**
- Improve the inputs for timing rather than the classifier.

## dependence_between_columns__within_each_class_by_shared_information_and_shared_evidence

**Script:** explorations/dependence_between_columns__within_each_class_by_shared_information_and_shared_evidence.py
**Question:** which columns depend on each other within a class, and which of these dependences make naive Bayes count the same evidence for `<30` twice?
**What was done:** all 47 columns as categories (numbers in bins, categories under 50 rows merged), all 1,081 pairs. Mutual information within classes, minus what shuffled columns give. Then the covariance, within classes, of the two columns' evidence terms of naive Bayes, learned on 4 folds and measured on the fifth: with independent columns it would be 0. (Direction: Naive Bayes. The session was stopped before the researcher reported; this entry was written from the script and the results file.)
**What we saw:**
- Naive Bayes is overconfident by dependence: within classes the variance of the summed evidence is 1.92 times what independent columns would give for `<30` against NO, and 1.67 times for `<30` against `>30`.
- For `<30` against NO the largest pairs are `diag_2` with `diag_3`, `number_emergency` with `number_inpatient`, and `number_inpatient` with `diag_1`. For `<30` against `>30` the largest is discharge disposition with `diag_1`.
- Repeated most, relative to their own evidence (`<30` against NO): `number_diagnoses` (own variance 0.066, 0.164 added by its pairs), `time_in_hospital` (0.047, 0.118) and `num_medications` (0.049, 0.107). Discharge disposition has the most evidence of its own (0.569) and repeats nothing (-0.007).
- For `<30` against `>30` discharge disposition is not alone: its pairs add 0.058 to its own 0.128.
- Dependence and harm are related but not the same (rank correlation 0.83). Admission type and admission source share the second most information (0.48 nats), but carry little evidence, so they are not among the 20 most harmful pairs.
- 144 of the 1,081 pairs share more than 0.01 nats.
**What this does not show:** the categories were formed on the whole file, although without labels. Covariance measures repeated evidence, not whether two columns together say something new.
**Ideas this raises:**
- Give each column its own weight in naive Bayes.

## outcomes_of_most_similar_patients__compared_with_what_ridge_regression_expects

**Script:** explorations/outcomes_of_most_similar_patients__compared_with_what_ridge_regression_expects.py
**Question:** if two patients look almost the same, how much more alike are their outcomes than those of two random patients, and is that more than a linear model expects?
**What was done:** pairs of visits of different patients inside each validation fold, with all columns counting equally or multiplied by the square root of their ridge weights (penalty 100). The covariance of the two outcomes, as a share of the variance, estimates how much of the outcome the columns determine. It is compared with the same quantity for the ridge scores. (Direction: Kernel methods. The session was stopped before the researcher reported; this entry was written from the script and the results file.)
**What we saw:** for the most similar visit, with weighted columns:

| Question | Outcomes agree (standard error) | Ridge expects | Errors of ridge agree |
|---|---|---|---|
| Returning against NO | 0.131 (0.003) | 0.095 | 0.028 |
| `<30` against the rest | 0.052 (0.004) | 0.045 | 0.009 |
| `<30` against `>30`, returning only | 0.060 (0.005) | 0.037 | 0.021 |

- Similar patients agree more than ridge expects for all three questions, so there is something beyond a sum of columns. In absolute size it is small: outcomes of near twins agree by 13% at most, and 5 to 6% for `<30`.
- With all columns counting equally the agreement is weaker (0.099, 0.038, 0.029): weighting finds more relevant neighbours.
- Almost identical patients hardly exist: the most similar visit is still at 0.22 (weighted) to 0.29 of the average distance.
- For `<30` against the rest the extra agreement sits among the patients who are unusual: errors of ridge agree by 0.032 in the fifth farthest from its neighbour, and by 0.002 in the closest fifth.
**What this does not show:** because neighbours are not identical, the numbers are a lower limit of what the columns determine, not the limit itself. For `<30` against `>30`, random pairs already show 0.007 (standard error 0.005), and the errors of random pairs agree by 0.008, so 0.021 is partly noise.
**Ideas this raises:**
- A kernel on weighted columns should gain over ridge, more for returning than for `<30`.

## principal_components_and_kmeans_clusters__compared_with_readmission_under_three_scalings

**Script:** explorations/principal_components_and_kmeans_clusters__compared_with_readmission_under_three_scalings.py
**Question:** do the directions along which visits vary most, and the groups k-means finds, carry information about readmission, and how does that depend on scaling?
**What was done:** all columns, numbers scaled to variance 1 (earlier visits as logarithms), the others one-hot with one of three scalings: 0/1 as they are, every 0/1 column to variance 1, or every original column to variance 1. PCA on all rows; k-means with 2 to 500 clusters trained on the training folds and used on the validation fold (2 of the 5 folds). (Direction: Clustering and dimensionality reduction. The session was stopped before the researcher reported; this entry was written from the script and the results file.)
**What we saw:**
- Variance is not information. With 0/1 columns as they are, 50 of 731 components hold 83% of the variance and 65% of the linear signal for `<30` (71% for NO); for 90% of the signal for `<30` over 200 components are needed.
- The second component, a history of earlier visits, holds 27% of the signal for `<30` alone; the first, a heavy hospital stay, 11%.
- Scaling every 0/1 column to variance 1 destroys the structure: 50 components then hold 14% of the variance, and k-means puts 99.9% of visits into one of 2 clusters.
- ROC-AUC of `<30` when each cluster predicts its own class shares:

| Clusters | 0/1 as they are | Each 0/1 column variance 1 | Each original column variance 1 |
|---|---|---|---|
| 5 | 0.577 | 0.512 | 0.535 |
| 20 | 0.615 | 0.523 | 0.581 |
| 100 | 0.630 | 0.548 | 0.597 |
| 500 | 0.620 | 0.568 | 0.602 |

- For comparison, `number_inpatient` alone gives 0.617, and `number_inpatient` with discharge disposition 0.668: two well chosen columns beat every clustering.
- What clusters are about depends on scaling: number of diagnoses, tests and admission source with 0/1 as they are; changes of medication when every original column has variance 1. Neither lines up with readmission (shared information at most 0.015).
- With few clusters they are fairly stable (agreement of two halves 0.71 for 5, 0.67 for 20), with 100 not (0.38).
**What this does not show:** whether clusters add anything to a model that already has the columns. Components were measured with a linear signal only, on the rows they were computed on. Clusters were tested on 2 folds.
**Ideas this raises:**
- Test what a ridge regression loses on components, and whether giving back the discharge columns repairs it.
- Test whether cluster membership adds combinations of columns to an additive model.

## effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination

**Script:** explorations/effects_of_columns_on_whether_and_when__by_kind_of_discharge_destination.py
**Question:** the effect of a long stay and of many diagnoses on `<30` reverses between destinations. Is this about whether or when patients return, is it real with other columns held fixed, and do early returns after rehabilitation look planned?
**What was done:** all rows, 5 kinds of destination. For each, almost unpenalised logistic regressions for returning, for `<30` among returning patients, and for `<30` against the rest, with 15 readable columns one at a time and all together (plus groups of first diagnoses). "Disagreement" tests whether the 5 slopes differ more than their errors allow; above 9.5 is unlikely by chance (5%). (Direction: Discharge destination and timing. The session was stopped before the researcher reported; this entry was written from the script and the results file.)
**What we saw:**

| Destination | Returning | `<30` among returning | `<30` | Rows |
|---|---|---|---|---|
| Home | 0.450 | 0.207 | 0.093 | 54,187 |
| Home with care | 0.545 | 0.236 | 0.129 | 11,687 |
| Nursing facility | 0.496 | 0.292 | 0.145 | 13,387 |
| Rehabilitation | 0.533 | 0.522 | 0.279 | 1,791 |
| Other hospital | 0.493 | 0.366 | 0.181 | 3,562 |

- Number of diagnoses reverses in *when*, with other columns fixed: slope +0.00 at home and +0.06 with home care, but -0.14 after a nursing facility and -0.20 after rehabilitation (disagreement 19.9). In *whether* it differs too: +0.13 at home, -0.12 after rehabilitation (disagreement 38.2).
- Length of stay is less clear. Alone, its slopes for *when* do not differ reliably (8.9). With other columns fixed they do (17.1), mostly because the slope is negative with home care (-0.13) and other hospitals (-0.13).
- Earlier inpatient visits point to an early return after going home (slope 0.24), hardly after a nursing facility (0.07) or rehabilitation (0.05, standard error 0.08). Earlier emergency visits even point the other way after rehabilitation (-0.39).
- After rehabilitation, early returns are common whatever the illness: 0.60 of returning stroke patients, 0.54 for fractures, 0.50 for bones and joints, 0.51 for circulation.
- They depend on how the visit was recorded: 0.43 when payer and specialty are both known, 0.61 when only the specialty is missing.
- 1,087 visits are themselves rehabilitation stays. 73% of these patients had an earlier inpatient visit, against 33% of all others. 499 patients discharged to rehabilitation return early, so there are enough such stays to be those returns.
**What this does not show:** no visit was linked to another, so it cannot show that an early return *is* the rehabilitation stay. Many slopes were compared, so single ones may be chance.
**Ideas this raises:**
- Let a model correct its weights for each kind of destination.
- Compare patients who leave for rehabilitation with those who arrive for it.

## early_returns_after_transfer__compared_with_profiles_of_rehabilitation_and_psychiatric_stays

**Script:** explorations/early_returns_after_transfer__compared_with_profiles_of_rehabilitation_and_psychiatric_stays.py
**Question:** are early returns after a transfer the next step of planned care? If so, patients who resemble those arriving for rehabilitation should return early after a discharge to rehabilitation, and the same resemblance should say little after a discharge home.
**What was done:** a logistic regression on the training folds learned what distinguishes 1,087 rehabilitation stays (and 2,094 psychiatric stays), from the way of recording (payer, missing fields, race) and from the illness. Its score was applied to other patients of the validation fold, and its ROC-AUC for `<30` against `>30` among returning patients was measured per destination. The rate of rehabilitation stays per payer and missing specialty was added after the first run. (Direction: Discharge destination and timing. The session was stopped before the researcher reported; this entry was written from the script and the results file.)
**What we saw:**

| ROC-AUC of `<30` against `>30`, returning patients | Home | Nursing facility | Rehabilitation |
|---|---|---|---|
| Resemblance by illness | 0.499 | 0.495 | 0.536 |
| Resemblance by way of recording | 0.493 | 0.566 | 0.480 |
| Rate of rehabilitation stays by payer and missing specialty | 0.485 | 0.517 | 0.578 |
| Earlier visits | 0.564 | 0.505 | 0.458 |
| Number of diagnoses | 0.507 | 0.463 | 0.420 |
| Standard error without signal | 0.005 | 0.008 | 0.019 |

- Partly as expected for planned care: after rehabilitation, signs of illness point *away* from an early return, which does not look like complications, and patients recorded where rehabilitation stays are common return early more often (4 standard errors).
- Not as expected: the resemblance fixed before the first run hardly works after rehabilitation (0.536 and 0.480, within 2 standard errors of 0.5).
- By payer and missing specialty, the share of early returns after rehabilitation ranges from 0.39 to 0.92, and after home only from 0.19 to 0.22. The 0.92 rests on 38 patients.
- Psychiatric stays: no clear result; only 67 returning patients were discharged to a psychiatric hospital and are not psychiatric stays themselves.
**What this does not show:** it does not prove that returns are planned. The strongest evidence, the rate by payer and specialty, was added after seeing the first results, and payer stands in for the hospital, which the file does not name.
**Ideas this raises:**
- Test whether a model gains when it knows how common rehabilitation stays are for the same way of recording.

## earlier_inpatient_visits__by_base_rate_and_ranking_inside_each_group

**Script:** explorations/earlier_inpatient_visits__by_base_rate_and_ranking_inside_each_group.py
**Question:** are `<30` patients without earlier inpatient visits missed because `<30` is rarer in their group, or because they are ranked worse inside it?
**What was done:** saved validation predictions of five models (logistic regression with chosen cut-offs, linear regression with products, naive Bayes with pairs, kernel on weighted columns with all rows, neural network), all rows, 5 folds. For each number of earlier visits: ROC-AUC inside the group (ignores the share), recall when the same part of every group is called `<30`, and recall when the odds of `<30` are multiplied so that the group has the share of the other group.
**What we saw:**

| Logistic regression | 0 visits | 1 | 2 | 3 or more | 1 or more |
|---|---|---|---|---|---|
| Share really `<30` | 0.084 | 0.130 | 0.175 | 0.259 | 0.167 |
| Recall of `<30` | 0.195 | 0.381 | 0.542 | 0.871 | 0.576 |
| Precision of `<30` | 0.183 | 0.175 | 0.192 | 0.284 | 0.221 |
| Called `<30` | 0.090 | 0.283 | 0.495 | 0.794 | 0.435 |
| ROC-AUC of `<30` inside the group | 0.642 | 0.609 | 0.558 | 0.620 | 0.640 |
| Recall if the top 20% of the group is called | 0.351 | 0.307 | 0.254 | 0.305 | 0.333 |

- The ranking is not worse without earlier visits. All five models agree (ROC-AUC inside none / some): logistic 0.642 / 0.640, products 0.645 / 0.647, naive Bayes with pairs 0.657 / 0.651, kernel 0.653 / 0.642, network 0.650 / 0.643.
- The share explains the gap. With the odds of the other group and the same rule, recall without visits would rise from 0.195 to 0.818 (naive Bayes with pairs: 0.223 to 0.748). The patients with visits would fall from 0.576 to 0.116.
- That recall would not be free: 66% of the patients without visits who are not `<30` would then be called `<30` too, against 8% now.
- Where the overall ROC-AUC comes from (logistic): 34% of all pairs compare two patients without visits (0.642), 16% two with visits (0.640), and 34% a `<30` with visits against another without (0.919). The remaining 16% compare a `<30` without visits against another patient with visits, and these are mostly lost (0.262).
- Never calling anybody without visits `<30` lowers urgency only from 0.474 to 0.463. The same for patients with visits lowers it to 0.428.
- Different models mostly find the same patients of this group. The top 20% of two models overlap by 69 to 76%; 48% of the real `<30` are in the top 20% of no model, and 22% in that of all five. The average rank of all five models gives 0.640 to 0.664 per fold.
- Probabilities are about right in the group: in the highest twentieth, 0.195 predicted and 0.221 observed (logistic).

**What this does not show:** the group is treated as one; it may hide parts with good and bad ranking. The factors of the final choice were recovered from the saved classes (they reproduce at least 99.9% of them). The saved network has no chosen cut-offs, so only its ranking is meaningful.
**Ideas this raises:**
- Test whether cut-offs per group gain anything when the probabilities are right.
- Look inside the group by discharge destination.

## patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs

**Script:** explorations/patients_with_and_without_earlier_inpatient_visits__by_variance_explained_and_columns_whose_effect_differs.py
**Question:** is there less to know about `<30` without earlier visits, even with unlimited rows, and do columns mean something else for these patients?
**What was done:** all rows, linear regression on 0/1 targets, adjusted R² (removes the noise that many columns fit). First inside each group, with 20 shuffles of the classes as a check. Then on all rows with a second weight for the group on every column, against 5 shuffles of the group.
**What we saw:**

| Adjusted R², main columns / plus products | None | Some |
|---|---|---|
| `<30` against all others | 0.033 / 0.048 | 0.050 / 0.058 |
| `<30` against `>30` | 0.055 / 0.080 | 0.048 / 0.057 |
| `<30` against NO | 0.058 / 0.082 | 0.134 / 0.156 |

- About when patients return, the columns say at least as much without earlier visits as with them. About `<30` against NO they say much less. Shuffled classes give about 0 (spread at most 0.0052).
- Products add more without visits (`<30` against `>30`: +0.026, against +0.009).
- Effects differ between the groups. Second weights add 0.0039 to 0.0540 for `<30` against all others (shuffled groups: 0.0001 to 0.0015), 0.0032 to 0.0522 against `>30` (shuffled: -0.0011 to 0.0025), and 0.0093 to 0.1285 against NO (shuffled: -0.0006 to 0.0016).
- For `<30` against all others, discharge destination differs most (0.0009), then `diag_1`, `diag_3`, age and `diag_2` (0.0007 to 0.0005).
- Without visits, discharge destination is by far the strongest column: alone it explains 2.1% of `<30` against all others (1.0% with visits) and 3.6% of `<30` against `>30` (1.2%).

**What this does not show:** visits of one patient are not independent, so values on all visits may be somewhat off. The evidence for different effects is weakest for `<30` against `>30`. Explained variance is not a gain in urgency.
**Ideas this raises:**
- Give each group its own weights, or common weights with corrections.

## found_and_missed_patients_without_earlier_inpatient_visits__by_discharge_destination_and_signal_left_in_the_errors

**Script:** explorations/found_and_missed_patients_without_earlier_inpatient_visits__by_discharge_destination_and_signal_left_in_the_errors.py
**Question:** is the ranking in this group a general ability, or does it come from a few destinations? Do the columns still explain the models' errors?
**What was done:** saved predictions of the logistic regression with chosen cut-offs and of naive Bayes with pairs, by kind of discharge destination. Then adjusted R² of the errors (real minus predicted probability on validation patients) inside the group, with shuffled errors as a check.
**What we saw,** logistic regression, no earlier inpatient visit:

| Destination | Real `<30` | Share `<30` | Recall | Precision | ROC-AUC `<30` inside |
|---|---|---|---|---|---|
| Home | 2,493 | 0.066 | 0.024 | 0.135 | 0.595 |
| Home with care | 660 | 0.096 | 0.109 | 0.134 | 0.568 |
| Nursing facility | 1,000 | 0.125 | 0.307 | 0.157 | 0.564 |
| Rehabilitation | 346 | 0.270 | 0.905 | 0.272 | 0.584 |
| Other hospital | 331 | 0.142 | 0.607 | 0.197 | 0.640 |
| Died, hospice, unknown or other | 305 | 0.068 | 0.148 | 0.132 | 0.691 |

- The 19% recall is an average of almost nobody (home, 2%) and almost everybody (rehabilitation, 91%).
- Giving every patient only the mean score of the destination already ranks at 0.594, against 0.642 for the full score.
- Found `<30` patients resemble the false alarms, and missed ones resemble the correctly uncalled patients. Mean age: found 71.6, false alarms 72.2, missed 67.6, uncalled and not `<30` 64.8. Mean days in hospital: 5.8, 5.9, 4.4, 4.0.
- Naive Bayes with pairs gains mainly after transfers: ROC-AUC inside rehabilitation 0.662 (logistic 0.584) and other hospital 0.709 (0.640), but only 0.603 (0.595) at home.
- 50,323 of the 60,927 visits have no emergency or outpatient visit either; they are ranked no worse (0.646).
- Something is left in the errors. Main columns explain 0.0029 of the logistic errors and 0.0007 of those of naive Bayes with pairs; with products 0.0152 and 0.0071 (shuffled: -0.0004, spread 0.0012). For comparison, the class itself: 0.032 and 0.044.

**What this does not show:** what is left in the errors is an estimate for unlimited rows and may not be reachable with ours. It was not split by destination. Whether these transfers are planned care is not tested.
**Ideas this raises:**
- Examine the patients sent home separately: is there any information about timing?

## patients_sent_home_without_earlier_inpatient_visits__by_variance_explained_and_models_trained_on_them_alone

**Script:** explorations/patients_sent_home_without_earlier_inpatient_visits__by_variance_explained_and_models_trained_on_them_alone.py
**Question:** among patients sent home without an earlier visit, do the columns lack the information about `<30` against `>30`, or do models trained on everybody miss it?
**What was done:** four groups (home or elsewhere, none or some). (a) Adjusted R² inside each group, on all visits and on one random visit per patient, with 20 shuffles and with made-up results that the columns explain for exactly 1%. (b) Binary logistic regressions with tuned `C` (0.0003 to 0.1, 3 inner splits), trained on the group alone or on everybody, scored on the 5 validation folds. (Patient numbers were used only to keep one visit each.)
**What we saw,** `<30` against `>30`:

| Group | Adjusted R², main columns | Plus products | ROC-AUC, trained on group alone | Trained on everybody |
|---|---|---|---|---|
| Home, none | 0.013 | 0.016 | 0.548 | 0.556 |
| Home, some | 0.045 | 0.052 | 0.600 | 0.604 |
| Elsewhere, none | 0.056 | 0.082 | 0.618 | 0.625 |
| Elsewhere, some | 0.046 | 0.046 | 0.598 | 0.606 |

- For patients sent home without earlier visits, over 98% of the variation between `<30` and `>30` stays unexplained, even with products and unlimited rows. One visit per patient gives the same (0.014 and 0.018).
- The method could have shown otherwise: in this group the planted 1% is found as 0.009 to 0.010 (spread 0.002 to 0.004) and shuffled classes give 0.000. The small signal is therefore real, but tiny.
- Training on the group alone does not reveal anything hidden: 0.548, less than training on everybody (0.556).
- Whether these patients return can be ranked: `>30` against NO 0.658, similar to the other groups (0.662 to 0.682). `<30` against NO is 0.637, the lowest of the four (others 0.667 to 0.715).

**What this does not show:** only main columns and products of common columns were tried, not combinations of three. For the groups with visits, one visit per patient gives somewhat different values (home, some: 0.029 instead of 0.045).
**Ideas this raises:**
- Check whether non-linear models fail in the same place.

## early_against_late_return__by_every_kind_of_model_inside_groups_of_history_and_destination

**Script:** explorations/early_against_late_return__by_every_kind_of_model_inside_groups_of_history_and_destination.py
**Question:** is the failure on patients sent home without an earlier visit a limit of linear models, or do all kinds of model fail there?
**What was done:** saved predictions of six models. `<30` and `>30` patients are ranked by the score of `<30` relative to that of `>30`, average of the 5 folds.
**What we saw,** ROC-AUC of `<30` against `>30`:

| Model | Home, none | Home, some | Elsewhere, none | Elsewhere, some |
|---|---|---|---|---|
| Logistic regression | 0.556 | 0.602 | 0.624 | 0.605 |
| Linear regression with products | 0.558 | 0.605 | 0.642 | 0.616 |
| Naive Bayes with pairs | 0.557 | 0.610 | 0.654 | 0.618 |
| Kernel | 0.562 | 0.603 | 0.645 | 0.613 |
| Neural network | 0.558 | 0.604 | 0.629 | 0.602 |
| Logistic regression in two stages | 0.555 | 0.605 | 0.624 | 0.605 |
| Average of all | 0.563 | 0.611 | 0.646 | 0.617 |

- Six different models lie within 0.007 of each other for patients sent home without a visit, and their average is hardly better (0.563).
- Flexible models do gain where there is information: elsewhere without visits, from 0.624 to 0.654.
- Each of the four groups holds about a quarter of all `<30` patients (24%, 25%, 26%, 25%), but the logistic regression finds 2%, 41%, 36% and 75% of them. Of all the `<30` patients it misses, 39% were sent home without an earlier visit.

**What this does not show:** agreement between models does not prove that no model could do better, but it agrees with the 1.3 to 1.8% estimate, which uses no trained classifier. The saved network has no chosen cut-offs, so its recall must not be used.
**Ideas this raises:**
- Look for further gains among patients sent elsewhere, not among those sent home.

## diagnoses__by_variance_explained_beyond_other_columns_in_each_representation

**Script:** explorations/diagnoses__by_variance_explained_beyond_other_columns_in_each_representation.py
**Question:** the first model gains nothing for `<30` from one-hot diagnosis codes. Is the information absent, already told by the other columns, or lost because codes are rare and separate?
**What was done:** linear regressions on 0/1 targets, with all other columns at any shape (values under 50 rows dropped), then with one form of the diagnoses added. The noise fitted by the extra columns was removed in two ways: adjusted R², and each row's own noise estimated by leaving that row out. This estimates the extra share of variation with unlimited rows. The noise floor comes from 40 simulated outcomes that depend on the other columns only. Done on one random visit per patient (65,932 rows) and on all visits (91,589). Patient numbers were used only to keep one visit each.
**What we saw:** extra variation explained beyond the other columns, in thousandths (own-noise version, one visit per patient):

| Form of the diagnoses | Extra columns | `<30` against the rest | `<30` against `>30` | Returns against NO |
|---|---|---|---|---|
| Other columns only, for scale | - | 42.2 | 50.3 | 110.6 |
| 18 chapters by position | 58 | 0.6 | 2.7 | 2.5 |
| Sections by position | 224 | 2.2 | 5.7 | 4.6 |
| Codes by position, 50+ rows (as in the first model) | 492 | 3.1 | 6.9 | 8.4 |
| Codes by position, 10+ rows | 1,010 | 3.8 | 7.5 | 9.1 |
| Codes in any position, 10+ rows | 531 | 2.6 | 6.7 | 8.2 |
| Codes, plus pairs of sections present together | 972 | 4.6 | 8.6 | 9.8 |
| Codes, plus chapter of `diag_1` times discharge destination | 590 | 8.9 | 12.8 | 9.8 |
| Spread without any signal | - | 0.2 to 0.7 | 0.5 to 1.7 | 0.2 to 0.6 |

(Extra columns are for the `<30` against the rest question.)
- The information is not absent, but mostly told already: alone the codes explain 11.6 for `<30`, beyond the other columns 3.1.
- One-hot codes are wasteful: they fit 10.6 for `<30`, of which 3.1 is real. About 70% is noise.
- What the additive form hides is the illness together with the destination: 5.9 beyond the codes, more than all codes together. The same product with seven other columns was tried; each of the others adds at most 0.9.
- For returning at all, the destination adds little to the illness (1.5). It is about timing.
- All visits give the same picture: codes 5.3, plus the destination 5.3 more.

**What this does not show:** whether a trained model can use it. These are shares with unlimited rows. The products with the destination include the destination's effect on anything that goes with the illness.
**Ideas this raises:**
- Let codes share weights with their section and chapter.
- Give each combination of illness chapter and destination its own weight.

## diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike

**Script:** explorations/diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike.py
**Question:** is the information of the codes held by a few of them, which ones, are related codes alike, and does a first diagnosis say more once the destination is known?
**What was done:** all rows. The outcome was first explained by a linear regression on all columns except the diagnoses. For what was left, the average of each code in one third of the patients was multiplied by its average in another third, so noise cancels on average even for rare codes (30 random splits). "Relatives" are the other codes of the same group, without the code itself. Groups: ICD-9 sections, ICD-9 chapters, most frequent specialty, and k-means (65 groups, after PCA) on the average patient of each code. No labels were used to form groups.
**What we saw:** thousandths of the variation of `<30` against the rest:
- `diag_1` holds 3.6 (spread over splits 0.7), `diag_2` 1.9 (0.6), `diag_3` 1.4 (0.7).
- For `diag_1`, the 5 codes that looked strongest in other patients hold 1.1, 20 hold 1.4 and 100 hold 2.2. So there are a few strong codes and a long thin tail.
- Strongest first diagnoses, observed `<30`: V58 aftercare 0.42 (10.5 standard errors away), pneumonia 486 0.09 (-4.9), 250.6 0.18 (+4.5), heart failure 428 0.14 (+4.3).
- Relatives say almost nothing about a code for `<30`: sections 0.27 (spread 0.43), k-means groups 0.21 (0.47), chapters -0.59 (0.31).
- Sections hold 2.1, but codes dealt at random to the same sections already hold 1.4 (spread over deals 0.5). Much of a section's information is that of its largest code.
- For returning at all, codes with similar patients are somewhat alike (1.5, spread 0.6), ICD-9 neighbours are not clearly so (0.3, spread 0.5).
- `diag_1` with the kind of destination holds 9.2 (1.6), against 3.6 for `diag_1` alone.
- Within patients sent to another short-term hospital (1,893 rows), the first diagnosis holds 14% of the variation of `<30`, against 0.6% at home and 1.0% at home with care.
- A code's deviation at home hardly carries over to other destinations: correlation 0.21 with home care, 0.05 with a nursing facility, -0.02 with rehabilitation, -0.12 with another hospital. These are not corrected for noise, so they are too low.
- Strongest combinations, observed `<30`: V57 (rehabilitation care) sent to another hospital 0.65 (81 rows), V58 at home 0.45 (151), 410 at another hospital 0.06 (327), 434 at rehabilitation 0.35 (298), 715 at home with care 0.02 (523).

**What this does not show:** single codes were picked from hundreds on the whole training file, so smaller deviations may be chance. Spreads are over splits of the same patients, not true standard errors.
**Ideas this raises:**
- Combine the exact code, not the chapter, with the destination.
- Look at what kind of stay the few strong combinations are.

## diagnoses_with_unusual_early_returns__by_illness_behind_them_and_way_of_recording

**Script:** explorations/diagnoses_with_unusual_early_returns__by_illness_behind_them_and_way_of_recording.py
**Question:** do the five combinations of first diagnosis and destination that carry most of the gain describe a planned next step of care?
**What was done:** all rows. Share of `<30`, of returning, and of `<30` among returning, for each combination, for the same destination with other diagnoses, and for the same diagnosis elsewhere. Then by way of recording (payer and specialty missing or known), and with one visit per patient. Patient numbers were used only to count patients and keep one visit each.
**What we saw:**

| Combination | Rows (patients) | `<30` | Same destination, other diagnoses | Same diagnosis, elsewhere | `<30` among returning |
|---|---|---|---|---|---|
| V57 rehabilitation care, sent to another hospital | 81 (79) | 0.65 | 0.14 | 0.09 | 0.90 |
| V58 aftercare, sent home | 151 (108) | 0.45 | 0.09 | 0.32 | 0.60 |
| 434 stroke, sent to rehabilitation | 298 (295) | 0.35 | 0.27 | 0.12 | 0.62 |
| 410 heart attack, sent to another hospital | 327 (325) | 0.06 | 0.18 | 0.11 | 0.15 |
| 715 joint disease, sent home with care | 523 (508) | 0.02 | 0.13 | 0.13 | 0.08 |

- They are mostly about when: V57 at another hospital returns in 73% of cases, and 90% of those within 30 days.
- They do not come from a few patients: with one visit per patient the shares are 0.65, 0.42, 0.36, 0.05 and 0.02.
- V58 fits repeated courses of cancer treatment, partly. 160 of 207 V58 stays have cancer as second or third diagnosis; `<30` is 0.46 with it and 0.28 without (47 rows, difference about 2.4 standard errors). Cancer without V58 gives 0.13. But among returning patients the shares are close (0.59 and 0.52).
- V57, V58 and 715 are mostly planned admissions (63%, 54%, 85%); 410 and 434 are not (3%, 7%).
- V57 and 715 deviate in every way of recording. 434 at rehabilitation deviates clearly only where the payer is known and the specialty missing (0.46 against 0.32); elsewhere it is close to other patients sent there. V58 ranges from 0.24 to 0.69.
- All five together hold 2.5% of all `<30` patients.

**What this does not show:** no visit was linked to another, so we cannot see that a return was planned. The combinations were chosen because they stood out on this file. Early returns after V57 may as well be patients going back to rehabilitation after a complication.
**Ideas this raises:**
- Mark stays by their role in care (rehabilitation, aftercare, planned surgery, transfer for treatment) instead of by illness.

## kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left

**Script:** explorations/kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left.py

**Question:** (1) Which pairs of classes do kernels separate better than ridge, when pairs are ranked by the ratio of two scores? (2) For which patients? (3) Do the kernel's errors still agree between similar patients? (4) Does the kernel add to the model with products, or have both found the same thing?

**What was done:** ("Kernel alone" is `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share`; "products model" is `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`.) saved out-of-fold scores of nine models, all with the same final class choice (score divided by class share). ROC-AUC was compared per fold, per group of patients, and for averages of two models. The agreement of errors was measured between each visit and its 5 most similar visits in the same validation fold. The previous researcher wrote the script; I ran it unchanged.

**What we saw:**

(1) On all rows, the kernel alone beats ridge for all three pairs on all folds:

| Pair | Gain in ROC-AUC |
|---|---|
| `>30` against NO | +0.0144 |
| `<30` against NO | +0.0109 |
| `<30` against `>30` | +0.0099 (0.629 against 0.619) |

(2) Gain over ridge in ROC-AUC of `<30`, by group:

| Group | Visits | Kernel alone | Products model |
|---|---|---|---|
| No earlier inpatient visit | 60,927 | +0.0159 (all folds) | +0.0074 (all folds) |
| 1 to 3 | 27,387 | +0.0099 (all folds) | +0.0075 (all folds) |
| 4 or more | 3,275 | **-0.0623** (+0.0135, +0.0016, -0.1654, -0.1429, -0.0181) | -0.0032 (folds disagree) |
| Discharged home | 54,187 | +0.0074 (all folds) | +0.0030 (all folds) |
| Nursing facility or rehabilitation (3, 22) | 14,398 | +0.0258 (all folds) | +0.0151 (all folds) |
| Home with care (6) | 11,589 | +0.0014 (folds disagree) | +0.0017 (folds disagree) |

- The collapse for 4 or more visits is on folds 3 and 4, exactly the two where the narrow width 0.125 was chosen.

(3) Errors still agree between similar patients (share of the variance, standard error in brackets):

| Question | Ridge | Kernel alone | Products model |
|---|---|---|---|
| Returning | 0.0226 (0.0014) | 0.0132 (0.0013) | 0.0116 (0.0013) |
| `<30` | 0.0115 (0.0016) | 0.0102 (0.0016) | 0.0091 (0.0016) |

- For returning, both models use up about half of the agreement that ridge leaves. For `<30` there is no clear change.

(4) The average of the kernel alone and the products model beats the products model on every fold:
- ROC-AUC: NO +0.0030, `>30` +0.0036, `<30` +0.0058, `<30` against `>30` +0.0050.
- Urgency with the same class choice: 0.4829 against 0.4789, higher on all folds.
- Averaging the products model with ridge on number levels makes all six ROC-AUC values worse on every fold, so averaging alone does not explain the gain.

**What this does not show:**
- The averages were not chosen or tuned as an experiment. An average of two equally good models of the same kind was not tried, so part of the gain may only be less noise.
- The standard errors treat visits as independent, although they share neighbours.
- The 20,000-row polynomial kernel has a variance explained of -0.71 for `<30`, although it ranks well. A few extreme scores would produce this; I did not check.

**Ideas this raises:**
- Let the kernel correct ridge, so that unusual patients fall back to ridge (tested next).
- Combine the kernel and the products model in one experiment with chosen cut-offs.
- Use the kernel for patients without earlier inpatient visits.

## empty_payer_field_and_early_return__after_transfer_compared_with_home

**Script:** explorations/empty_payer_field_and_early_return__after_transfer_compared_with_home.py
**Question:** why does an unrecorded payer go with early returns after a transfer but not after going home: is it the patient or the place?
**What was done:** all rows. Slopes of the empty payer field for whether and when, alone and with other columns held fixed. The same comparison inside 16 groups of first diagnoses. Then ROC-AUC of `<30` against `>30` among returning patients from administrative columns only, on the 5 folds: columns one by one, their combinations, and k-means groups. Last, whether ways of recording with many arrivals from another facility have more early returns after a transfer.
**What we saw:**

| Destination | Returning: payer recorded, empty | `<30` among returning: payer recorded, empty | Slope for when, patient fixed (error) |
|---|---|---|---|
| Home | 0.444, 0.458 | 0.210, 0.203 | -0.02 (0.04) |
| Home with care | 0.564, 0.513 | 0.235, 0.239 | +0.06 (0.07) |
| Nursing facility | 0.497, 0.494 | 0.263, 0.366 | +0.45 (0.06) |
| Other hospital | 0.454, 0.547 | 0.322, 0.417 | +0.52 (0.12) |
| Rehabilitation | 0.531, 0.540 | 0.513, 0.544 | +0.15 (0.16) |

- It is not a different mix of patients: the slope for any transfer is 0.44 alone and 0.44 with illness, age and history fixed. It is still 0.43 with the other empty fields, specialty, source and type fixed too.
- It appears in 15 of 16 groups of first diagnoses, for example lungs 0.27 against 0.37 and heart failure 0.28 against 0.39. The exception is rehabilitation care (0.60 against 0.58).
- After a nursing facility it changes only when patients return, not how many. After another hospital more of them also return.
- It is not the same for every code: strong for 3 (nursing facility) and 2 (another hospital), absent for 4 and 5.
- Administrative columns as a whole tell more after a transfer: average ROC-AUC 0.592 one by one, 0.610 with all products of two columns (higher on all folds) and 0.607 for exact combinations. After going home: 0.534, 0.537 and 0.520.
- Early returns as the next step of care, recorded as a new visit: hardly supported. The rate of arrivals from a facility in the same way of recording gives 0.531 after a transfer against 0.513 after home, and 0.434 after rehabilitation, the opposite direction.

**What this does not show:** which hospital or which year a visit belongs to, since the file names neither. The empty field may stand for a hospital, a group of hospitals or a period. No visit was linked to another.
**Ideas this raises:**
- Give a timing model the combinations of administrative columns after a transfer (tested in the last experiment above).

## early_returns_of_patients_sent_home_without_earlier_inpatient_visit__by_own_models_and_cost_of_more_alarms

**Script:** explorations/early_returns_of_patients_sent_home_without_earlier_inpatient_visit__by_own_models_and_cost_of_more_alarms.py
**Question:** can the `<30` patients whom hardly any model of this direction finds be found at all, and what would it cost?
**What was done:** patients sent home (code 1) with no earlier inpatient visit: 41% of all patients and 24% of all `<30`. On the 5 folds, the ranking of two models trained on everybody was compared with models trained only on this group (about 30,400 rows, 1,990 `<30`), also with about 3,200 products of columns. `C` was chosen on inner splits. Then the riskiest patients not yet called `<30` were also called `<30`, starting from the saved predictions of the last experiment above.
**What we saw:**

| Model | `<30` against the rest | `<30` against `>30` |
|---|---|---|
| Two-question model with corrections and products, all patients | 0.603 | 0.521 |
| Plain logistic regression, all patients | 0.595 | 0.520 |
| Own model for this group | 0.592 | 0.522 |
| Own model with products | 0.598 | 0.526 |
| Own model for returning, used as a ranking | 0.592 | 0.484 |

- The signal is not hidden by the other patients: an own model is no better.
- What little ranking there is comes from whether they return. When is almost a guess: 0.52.
- More patients help slowly: 0.573, 0.582 and 0.592 with a quarter, half and all of the group's patients.
- Even the riskiest tenth has only 11% `<30`, against 33% for transferred patients without an earlier inpatient visit.
- Also calling the next 400 of them `<30` in each fold lowers urgency by 0.003, on every fold; 800 lower it by 0.005. For transferred patients without an earlier visit the cost is 0.001 and 0.004.
- The saved model finds 2% of them, against 55% of transferred `<30` patients without an earlier visit.

**What this does not show:** that no model could do better; only linear models, with and without products, were tried on this group. The added alarms were evaluated on the validation folds to show the cost, not to choose anything.
**Ideas this raises:**
- Report this group separately for the final model: it is a limit of the data more than of the cut-offs.

## models_with_products__how_much_of_their_gain_comes_from_patients_who_died

**Script:** explorations/models_with_products__how_much_of_their_gain_comes_from_patients_who_died.py
**Question:** patients who died in hospital cannot return, whatever their other columns say. An additive model cannot switch off their other risks, but products can. Is this obvious case most of the gain of models with products?
**What was done:** saved validation predictions of 7 models, compared with `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` on all patients, without the patients who died (codes 11, 19, 20, 21), also without hospice (13, 14), and with a rule that ranks everyone who died last for returning. It loads predictions from other directions and trains nothing. Direction: Clustering and dimensionality reduction, FOCUS, motivated by "died" being the most enlarged column in `ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
**What we saw:**
- 1,484 visits ended in death, and all of them are NO. After hospice (687 visits) 6.0% are `<30`.
- The additive model does make this mistake: patients who died with 2 or more earlier inpatient visits get a mean `<30` score of 0.098, against 0.012 with weighted components. But 97% of those who died are already predicted NO.
- It explains little of the gains over `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`:

| Model | Gain ROC-AUC `<30`, all patients | Without patients who died | Gain urgency, all | Without patients who died |
|---|---|---|---|---|
| `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` | 0.0060 | 0.0056 | 0.0066 | 0.0065 |
| `pca_then_ridge_regression__number_levels_plus_products_of_components__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | 0.0048 | 0.0049 | 0.0068 | 0.0068 |
| `ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` | 0.0082 | 0.0075 | 0.0085 | 0.0083 |
| Weighted RBF kernel, all rows | 0.0098 | 0.0093 | 0.0047 | 0.0043 |
| 16 averaged neural networks | 0.0102 | 0.0092 | 0.0066 | 0.0066 |

- The rule alone gives `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` +0.0013 for ROC-AUC of `<30` and +0.0003 urgency.
- `ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` has the highest average urgency gain of these models, but the neural networks rank all three classes better (NO +0.0149 against +0.0116).

**What this does not show:** which other interactions make up the gain. The models differ in how they choose the final class, so their urgency scores are not a pure comparison of ranking.
**Ideas this raises:**
- Report every model's scores without the patients who died, because the clinical question only concerns those who can return.

## averaged_networks_products_naive_bayes_pairs_and_kernel__by_what_their_corrections_share_and_what_averaging_adds

**Script:** explorations/averaged_networks_products_naive_bayes_pairs_and_kernel__by_what_their_corrections_share_and_what_averaging_adds.py
**Question:** four different non-linear models reach the same urgency. Do they correct the logistic regression in the same way, and does each hold something the others lack?
**What was done:** saved validation predictions of the 16 averaged networks, products of columns, naive Bayes with pairs, the kernel on all rows, and two logistic regressions as controls. A "correction" is the part of a model's log-odds that the logistic regression does not explain, within each fold. Models were combined by averaging their probabilities with equal weights. Cut-offs for each fold were chosen on the predictions of the other four.
**What we saw:**

| Correlation of corrections | Returning or not | `<30` or `>30` |
|---|---|---|
| networks with products | 0.62 | 0.34 |
| networks with naive Bayes with pairs | 0.66 | 0.36 |
| networks with kernel | 0.71 | 0.44 |
| products with naive Bayes with pairs | 0.46 | 0.24 |
| products with kernel | 0.50 | 0.40 |
| naive Bayes with pairs with kernel | 0.55 | 0.33 |

- With shuffled patients the correlation is 0.00. So the models largely share what they find about whether patients return, and agree much less about when.
- Averaging two different non-linear models ranks `<30` against `>30` better than the better of the two on all 5 folds for five of the six pairs (+0.0020 to +0.0034). Networks with the kernel gain on 4 folds (+0.0009).
- Networks with naive Bayes with pairs gain on all folds for all three classes: +0.0018 NO, +0.0026 `>30`, +0.0024 `<30`.
- The control behaves differently: averaging the networks with a logistic regression lowers every class on average (`<30` by 0.0011). So the gains are not a general effect of averaging.
- Urgency of the averages: products with naive Bayes 0.4872 (+0.0037 over the better member, all folds); networks, products and naive Bayes 0.4884 (+0.0043, all folds); all four 0.4880.
- Even the average of all four reaches only 0.6358 for `<30` against `>30`.

**What this does not show:** the urgency values are only a guide. The combinations were picked after seeing the scores, and the models behind the cut-off predictions had been trained on rows of the scored fold. Low agreement about timing can mean different knowledge or different noise; this exploration cannot separate them. Regression scores were raised to at least 0.01 to turn them into probabilities. The kernel and the products use squared error, so part of the differences may come from the loss.
**Ideas this raises:**
- Test an average of networks, products and naive Bayes with pairs as an experiment, with cut-offs chosen on inner splits (other directions seem to have started on this).

## averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge

**Script:** explorations/averages_of_different_kinds_of_models__gain_split_into_less_noise_and_different_knowledge.py

**Question:** (1) Which averages of the saved models rank better than their best member, and does the gain reach the urgency score and the share of `<30` found when 20% are flagged? (2) How much of what two kinds disagree about is noise from the choice of training patients, and how much is a lasting difference? (3) With the same number of patients, is an average of two kinds better than an average of two models of the same kind?

**What was done:**
- Kinds:
  - "products": `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`
  - "naive Bayes": `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
  - "kernel": `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__largest_score_divided_by_class_share`
  - "networks": `multilayer_perceptrons_16_random_starts_averaged__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
  - "two questions": `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
  - "components": `ridge_regression_then_pca_then_ridge_regression__number_levels_plus_products_of_components_of_columns_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
  - "additive ridge", a control: `ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- (1) uses saved validation predictions of all averages of the six kinds, with the final class from division by class shares.
- (2) and (3): in each fold the training patients were split into two separate halves. Each kind was trained on each half with fixed settings: L1 penalty 135; caution 10, 300 pairs, pair penalty 0.001; kernel width 0.5 and penalty 10; one hidden layer of 256, 21 epochs, 8 starts; two questions `C` 0.1 and 0.03; 100 components, penalty 3000.
- Two models of the same kind trained on different patients disagree only through noise. The product of the errors of two models trained on different halves contains no shared training noise, so it measures lasting error (the bias and variance of lecture 2).

**What we saw:**

(1) Averages of saved models. "Folds" counts folds above the best member on that fold:

| Average | ROC-AUC NO | `>30` | `<30` | Urgency | `<30` found in top 20% |
|---|---|---|---|---|---|
| naive Bayes alone | 0.7143 | 0.6770 | 0.6875 | 0.4807 | 0.4049 |
| networks alone | 0.7175 | 0.6789 | 0.6845 | 0.4813 | 0.4010 |
| two questions alone | 0.7050 | 0.6663 | 0.6863 | 0.4802 | 0.4087 |
| products + kernel | 0.7141 | 0.6763 | 0.6862 (5) | 0.4829 (3) | 0.4057 (2) |
| naive Bayes + networks | 0.7193 | 0.6816 | 0.6903 (5) | 0.4850 (5) | 0.4073 (2) |
| naive Bayes + networks + two questions | 0.7174 | 0.6796 | 0.6915 (5) | 0.4857 (4) | 0.4127 (2) |
| all six | 0.7174 | 0.6798 | 0.6907 (4) | 0.4850 (3) | 0.4094 (1) |

- Beyond three kinds nothing is gained. Averaging additive ridge with products lowers all three class ROC-AUC values on every fold.
- Without patients who died, the average of all six still ranks `<30` better than its best member on 4 folds (+0.0017).

(2) Noise against lasting difference:
- Training noise costs 0.005 to 0.012 of the variance of `<30`. The best kind explains only about 0.05 (squared error 0.949, naive Bayes and two questions). The components model is noisiest for `<30` (0.0117), and additive ridge least noisy (0.0049).
- Share of the squared disagreement between two of the six strong kinds that is lasting: 0.45 to 0.67 for NO (whether a patient returns), and 0.28 to 0.55 for `<30`. For products + kernel it is 0.64 and 0.48; for naive Bayes + networks 0.54 and 0.46.
- A lasting difference is not automatically useful. Without training noise, the plain average of products + kernel would be worse than the better of the two for every class on every fold (`<30`: -0.0018 of the variance). Only naive Bayes + components would be better for all three classes on every fold. For `<30`, naive Bayes + two questions would also be better on every fold (+0.0009).

(3) Same number of patients: two kinds on different halves, minus the better of the two same-kind averages (folds above 0 in brackets):

| Pair | ROC-AUC NO | `>30` | `<30` | Urgency |
|---|---|---|---|---|
| products + kernel | -0.0014 (0) | -0.0016 (0) | -0.0035 (0) | -0.0020 (1) |
| products + networks | -0.0024 (0) | -0.0021 (0) | -0.0023 (0) | -0.0009 (1) |
| kernel + networks | -0.0004 (0) | -0.0002 (2) | -0.0005 (2) | -0.0005 (2) |
| naive Bayes + kernel | +0.0015 (5) | +0.0009 (4) | +0.0012 (5) | +0.0010 (4) |
| naive Bayes + networks | +0.0009 (5) | +0.0010 (5) | +0.0007 (3) | +0.0011 (3) |
| naive Bayes + components | +0.0013 (5) | +0.0009 (5) | +0.0000 (3) | +0.0004 (3) |
| naive Bayes + two questions | -0.0010 (1) | -0.0019 (0) | +0.0013 (5) | +0.0022 (4) |

- So the gain of the kernel plus the products reported earlier comes from less noise: two kernels do better.
- Only pairs with naive Bayes beat same-kind averages on ROC-AUC of `<30` on every fold.
- The best weights without noise, learned on 4 folds and used on the fifth, are far from equal, some strongly negative (products -0.87 to -0.96 for `<30`). Their error is lower than that of the plain average on every fold.

**What this does not show:**
- Halves have more noise than all rows, so the noise shares are upper estimates for full models.
- The kinds were compared on the validation folds that later experiments use.
- "When" was not split by itself; `<30` mixes whether and when.
- Very unequal weights help only without noise. With real predictions they would amplify it.

**Ideas this raises:**
- Join naive Bayes, networks and the two questions model (done next).
- Learn weights for each question separately (done).
- Find out what naive Bayes holds that the others lack (done).

## naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something

**Script:** explorations/naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something.py

**Question:** What do the networks and the two questions model lack that naive Bayes with pairs supplies: evidence of pairs, evidence of rare categories, weights that are counted instead of fitted together, numbers cut into ranges, or only one more model?

**What was done:** Networks and two questions model were joined by the logistic regression for each question of `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`. A third model was added, each time a different variant. Weights were learned on inner held-out predictions, and gains measured on the 5 validation folds. All rows were used.

**What we saw:** without a third model, ROC-AUC is 0.7174 for NO, 0.6894 for `<30`, and 0.6334 for "when" (`<30` against `>30`). Gain from the third model (folds above 0):

| Third model | ROC-AUC NO | ROC-AUC `<30` | when |
|---|---|---|---|
| naive Bayes with pairs | +0.0021 (5) | +0.0028 (5) | +0.0034 (5) |
| the same, categories under 1,000 rows merged | +0.0007 (5) | +0.0009 (4) | +0.0015 (5) |
| naive Bayes without pairs | +0.0001 (1) | +0.0001 (2) | +0.0003 (4) |
| logistic regression on the same categories | -0.0001 | +0.0002 | +0.0000 |
| networks from other random starts | +0.0001 | +0.0001 | -0.0000 |

- **One more model of a kind already present adds nothing.** Counting instead of fitting, and ranges of numbers, add nothing either.
- **The pairs carry the gain,** and about two thirds of it disappears when values with fewer than 1,000 rows are merged.
- For patients with the rarest third of first diagnoses, merging removes the whole gain for `<30` (from +0.0026 to -0.0007). For the most common third, most of it stays (from +0.0031 to +0.0020).

**What this does not show:**
- Merging removes rare values from single columns too. Single columns alone add nothing, so this should matter little.
- It does not say which pairs matter.
- All gains are small.

**Ideas this raises:**
- Give the evidence of pairs to one model directly (done next).
- Name the few pairs with uncommon values that carry most of the gain.

## patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ

**Script:** explorations/patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ.py
**Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
**Motivated by:** `linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` found large differences in NO and `>30` between patterns, but did not hold the patients fixed. What a pattern does decides what a remedy could be.
**Question:** with the patient held fixed, which single number per pattern describes the outcomes of new patients best: a share of missing late returns, or a shift of the odds of returning?
**What was done:** all rows, 5 folds.
- Logistic regression without the five administrative columns (C = 0.03) gives each patient's probabilities.
- One number per pattern (at least 200 training rows) is learned on inner out-of-fold probabilities and scored on the validation fold.
- Control: patterns shuffled within home, transferred and other.

**What we saw:** gain in validation log loss, times 1000, average of 5 folds.

| Form | All, one number per pattern | Home | Transferred, own number per place |
|---|---|---|---|
| Late returns missing (`>30` multiplied, rest to NO) | 2.59 | 2.90 | 0.51 |
| Odds of `>30` against NO, `<30` fixed | 2.68 | 3.00 | 1.02 |
| Odds of returning, timing fixed | 2.40 | 2.58 | 0.99 |
| Timing, returning fixed | 0.37 | 0.15 | 3.03 |
| Odds of `<30` only | 0.16 | -0.23 | 3.08 |
| Two numbers: returning and timing | 2.76 | 2.73 | 4.03 |

- At home, exchanging only `>30` and NO beats shifting returns on all 5 folds. The stricter form, a fixed share missing, beats it on 4 of 5 (fold 3: 2.78 against 2.89).
- After a transfer, timing matters most. Two numbers beat a shift of returning on every fold.
- Shuffled patterns gain about nothing (all patients: between -0.74 and +0.50).
- Observed divided by expected, with standard errors:

| Pattern | Rows | `>30` | `<30` |
|---|---|---|---|
| `P----` | 600 | 0.55 (0.05) | 1.03 (0.11) |
| `PS---` | 595 | 0.68 (0.05) | 0.83 (0.10) |
| `PST--` | 258 | 0.58 (0.09) | 1.04 (0.17) |
| `P-T--` | 203 | 0.54 (0.09) | 0.68 (0.19) |
| `-S---` | 2,599 | 1.17 (0.03) | 0.93 (0.06) |
| `-S--W` | 244 | 1.78 (0.09) | 1.06 (0.20) |
| `-STOW` | 207 | 1.41 (0.09) | 1.19 (0.20) |

- In `P----` and `PS---`, `>30` is low at every level of risk: 0.42, 0.60, 0.56 and 0.63, 0.70, 0.68 by third of expected `>30` (errors 0.07 to 0.14).
- Patients in these two patterns do not have fewer earlier inpatient visits (0.67 and 0.83, against 0.68 in `P-TO-` and 0.66 in `PSTO-`).

**What this does not show:** which form is "the truth". The two one-number forms differ by only about 0.0003 log loss, and all ratios are relative to the average way of recording. A place whose patients really return late less often would look the same as short follow-up. Returns to another hospital would probably also remove early returns, so they fit less well, but this was not tested.
**Ideas this raises:**
- Is the group without late returns a time or a place?
- How much do models lose on a pattern they never saw?

## patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them

**Script:** explorations/patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them.py
**Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
**Motivated by:** `patterns_of_empty_fields__by_whether_late_returns_are_missing_or_all_returns_differ`: with payer filled and source empty, about half to two thirds of the expected `>30` appear, but roughly as many `<30` as expected. If this were a period near the end of the data, similar patients with filled fields should show it too.
**Question:** do patients outside the group, but with the same drugs, tests and diagnosis codes, also lack `>30`?
**What was done:** all rows, 5 folds. A logistic regression recognises each group from drugs, tests and codes only. Patients outside the group are sorted by how much they look like it. Expected classes come from a model without administrative columns, drugs, tests or exact codes.
**What we saw:**
- Habits of care recognise the group with ROC-AUC 0.94 to 0.96, mainly by a glucose serum test and few laboratory procedures.
- Inside the group, observed over expected is 0.58 (error 0.03) for `>30` and 0.92 (0.06) for `<30`.
- The 5% of outsiders most like the group do **not** lack `>30`: 1.08 (0.02), with `<30` 1.00 (0.04). The top tenth is above the lowest fifth on all folds (+0.03 to +0.07).
- Recorded weight: the group has `>30` 1.29 (0.02). Its 5% closest outsiders have 1.02 (0.02).
- Payer and type both empty: the group has `>30` 1.17 (0.02), but its 5% closest outsiders have 0.87 (0.02), the opposite direction.
- The glucose test was done for 51% to 93% of patients in the four patterns of the group, but for 1% in `P-TO-` and almost nobody in `PSTO-`.
- Codes V85, 327 and 338 (435 patients) go with `>30` 0.76 (0.06) and `<30` 1.03 (0.14). None of these patients is in the group.

**What this does not show:** what the group is. It is narrow and has its own habits, so a hospital or a short period at one hospital fits better than a period for everybody. That codes V85, 327 and 338 came into use late is general knowledge, not in the project files, and should not be used in the report without a source.
**Ideas this raises:**
- Test whether the group is the later part of a place that is also seen earlier.

## groups_with_and_without_late_returns__by_whether_they_look_like_one_place_at_two_times

**Script:** explorations/groups_with_and_without_late_returns__by_whether_they_look_like_one_place_at_two_times.py
**Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
**Motivated by:** `patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them`: glucose tests are also common when payer and source are both empty, where late returns are not missing. A place that first left the payer empty, then recorded it, and then stopped being followed would look like this.
**Question:** (1) Do the two groups with an empty source have similar habits? (2) Does the glucose test mark the same lack of `>30` when the source is filled? (3) Do codes that came into use late go with fewer `>30`?
**What was done:** (1) ROC-AUC of telling two groups apart from habits, equal numbers of rows. (2) and (3) observed over expected classes, as before.
**What we saw:** the reading was mostly not supported.
1. With all habits, the two groups are told apart with 0.85, against 0.97 and 0.96 for the group without late returns against patients with a filled source. Without the glucose test the first value stays 0.85 and the others fall to 0.87 and 0.91. So the likeness rests mostly on that one test.
2. No. With test, filled payer and **filled** source, `>30` is 1.28 (0.06), not low. In the group itself it is low with the test (0.60) and without it (0.43). The effect belongs to the empty source together with a filled payer, not to the test.
3. Mixed. V85 0.64 (0.09) and 338 0.67 (0.17), but 327 1.00 (0.11). The old obesity code 278 also has 0.82 (0.04), so illness explains part of it.
- Among tested patients, earlier inpatient visits are higher in the group without late returns (0.75, error 0.04) than in the one with both fields empty (0.52, 0.02).

**What this does not show:** time order. The file has no date.
**Ideas this raises:**
- Only a date or hospital column could settle this. The order of `encounter_id` may stand for time, but the project removes that column. Whether it may be used is the user's decision.

## ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them

**Script:** explorations/ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them.py
**Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
**Motivated by:** `patterns_with_few_late_returns__by_whether_other_patients_with_the_same_habits_of_care_also_lack_them`: a way of recording stands for a narrow place or period. Our folds never show what happens on a new one, because every way is in all folds.
**Question:** how much worse is a way of recording predicted when it was left out of training than when equally many random rows were left out, and does one number per group repair it?
**What was done:** 5 folds, 9 ways of recording, C = 0.03. Three logistic regressions: all columns, no administrative columns, and all columns plus products of administrative columns. The random-rows control was run for the first two.
**What we saw:**

| Model | Urgency known | Never seen | ROC-AUC `>30` known | Never seen | ROC-AUC `<30` known | Never seen |
|---|---|---|---|---|---|---|
| All columns | 0.475 | 0.450 | 0.663 | 0.627 | 0.677 | 0.670 |
| No administrative columns | 0.465 | 0.456 | 0.650 | 0.634 | 0.676 | 0.669 |
| All columns and administrative products | 0.474 | 0.445 | 0.669 | 0.621 | 0.673 | 0.667 |

- **The order turns around.** Products rank `>30` best on known ways and worst on new ones.
- It is not the smaller training set: leaving out random rows costs all columns less than 0.001 urgency.
- The level is wrong more than the ranking. For all columns, observed over expected `>30` ranges from 0.53 (payer filled, source empty) to 1.38 (payer and source empty). Inside a way, ROC-AUC of `>30` falls by at most 0.025.
- Extra log loss against random rows, times 1000, all columns / no administrative columns: `P-TO-` about 28 / 6, weight recorded 44 / 10, payer filled and source empty 57 / 59. For the last group, dropping the columns does not help.
- Values never seen are not the main reason. Only 0% to 13% of a group has an administrative value with fewer than 50 remaining training rows, and the group with 13% is not the one that loses most.
- One number per group repairs part of it (all columns, log loss, number learned from all training patients of the group):

| Way of recording | Not repaired | Share of missing late returns | Shift of returning |
|---|---|---|---|
| Payer filled, source empty | 0.873 | **0.781** | 0.802 |
| Weight recorded | 0.944 | 0.914 | **0.909** |
| Payer and source empty | 0.922 | 0.903 | **0.899** |

- About 300 patients are nearly enough: 0.784 instead of 0.781 for the first group.

**What this does not show:** performance in a real new hospital. These ways are only stand-ins, and one way can hold several hospitals. The pooled ROC-AUC compares patients scored by different models, so part of its fall is a difference of level between ways.
**Ideas this raises:**
- Give each pattern its own level, so that other weights are learned inside patterns.
- Compare the models that tie in the same way.

## models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training

**Script:** explorations/models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training.py
**Notation:** a pattern such as `P-TO-` shows which fields are filled, in the order payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty. "Never seen" means that each validation patient is predicted by a model trained without any patient of the same way of recording (9 ways, 91,553 rows), with the class factors chosen on known ways. "Expected" classes come from a logistic regression that sees no administrative columns.
**Motivated by:** `ways_of_recording_never_seen_in_training__by_what_three_logistic_regressions_lose_on_them`: the order of three models turned around on new ways, so this may separate models that tie in our folds.
**Question:** how much do three of our best models lose on ways of recording never seen?
**What was done:** each model is trained again without each way of recording, with the settings and class factors it had chosen in that fold. "Known" uses the saved predictions of the same patients.

Models:
- Products: `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`
- Naive Bayes with pairs: `categorical_naive_bayes_then_logistic_regression__evidence_of_each_column_and_of_chosen_pairs_with_one_weight_each__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`
- Two questions: `logistic_regression_for_returning_then_logistic_regression_for_early_return__columns_with_corrections_by_destination_plus_products_of_administrative_columns_after_transfer__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`

**What we saw:**

| Model | Urgency known | Never seen | ROC-AUC `>30` known | Never seen | ROC-AUC `<30` known | Never seen |
|---|---|---|---|---|---|---|
| Products | 0.483 | 0.458 | 0.673 | 0.636 | 0.680 | 0.670 |
| Naive Bayes with pairs | 0.484 | 0.460 | 0.677 | 0.651 | 0.687 | 0.672 |
| Two questions | 0.481 | 0.453 | 0.666 | 0.628 | 0.686 | 0.673 |

- All lose about as much as plain logistic regression with all columns (0.025): products 0.026, naive Bayes 0.024, two questions 0.029. The expectation that all three lose clearly more is not supported, and the two-question model loses most, not least.
- On new ways, naive Bayes has higher urgency than the products on all 5 folds (+0.0006 to +0.0045), and higher ROC-AUC of `>30` on all folds.
- Naive Bayes gives too much probability to `<30` on new ways: observed is 0.87 of expected (0.99 on known ways). The other two stay at 0.99.

**What this does not show:** The class factors were chosen on training rows that include the way of recording that was left out, a small leak that may make the losses look too small. the network, the kernel, the products of components and the averages were not checked. The random-rows control was not repeated for these models.
**Ideas this raises:**
- Naive Bayes with pairs without the administrative columns (tested below).
- The same check for any candidate for the final model.

## surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model

**Script:** `explorations/surprise_of_the_discharge_destination__by_outcome_and_what_it_adds_to_a_finished_model.py`
**Motivated by:** Corrections of every weight for each kind of destination raise ROC-AUC of `<30` by 0.007. Before building a readmission model on the surprise, it is cheaper to see whether the destination can be predicted at all, from which columns, and whether anything is left for the surprise to explain.
**Question:** How well can the destination be predicted, and from the patient or the hospital? Within a destination, do patients for whom it was unlikely return differently than the plain logistic regression expects? Which description of the fit adds most?
**What was done:**
- All training rows, with the 5 common folds. A multinomial logistic regression (L2) predicts nine kinds of destination from all other columns, never from `readmitted`: home, home with care, nursing facility, rehabilitation, other hospital, hospice, died, left against advice, unknown or outpatient.
- Surprise is minus the logarithm of the held-out probability of the real destination.
- New numbers were then put next to the saved log-odds and the destination of the plain model `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, in a small logistic regression trained on four folds and scored on the fifth.

**What we saw:**
- The destination is predictable: log loss 1.003 with all columns, 1.075 with medical columns, 1.197 with five administrative columns (`payer_code`, `medical_specialty`, `admission_type_id`, `admission_source_id`, `weight`), and 1.334 using only the shares. ROC-AUC with all columns: home 0.818, home with care 0.739, nursing facility 0.853, rehabilitation 0.885, other hospital 0.703, hospice 0.871, died 0.890.
- "Unknown or outpatient" is predicted by administrative columns (ROC-AUC 0.914, against 0.775 from medical columns), so its surprise describes recording.
- After a nursing facility, the share of `<30` rises with each fifth of surprise: 0.106, 0.133, 0.144, 0.158, 0.182. Real minus expected share goes from -0.031 to +0.037.
- After rehabilitation it falls: 0.332, 0.285, 0.279, 0.240, 0.257. Real minus expected share goes from +0.077 to -0.004.
- After going home, real minus expected share only moves from -0.008 to +0.006. For patients sent home without an earlier inpatient visit it moves from -0.009 to -0.001, with no steady pattern.

| Added to the plain model | Gain in ROC-AUC `<30` | Folds above 0 |
|---|---|---|
| Surprise, one weight | 0.0013 | 5 |
| Surprise, one weight per destination | 0.0017 | 5 |
| Shuffled surprise, one weight per destination | -0.0001 | - |
| Chances of all destinations, shared weights | 0.0002 | 3 (one more is 0.0000 after rounding) |
| Chances, weights per destination | 0.0036 | 4 |
| Log-odds of the model with full corrections | 0.0057 | 5 |

- Next to the model with full corrections, the surprise adds 0.0003 (4 folds) and the chances -0.0003.

**What this does not show:** The new numbers were added to a finished model, not trained with it. The nursing facility and rehabilitation patterns are associations, not effects of the place.
**Ideas this raises:**
- Put chances and surprise inside one readmission model.
- Give the chances their own weights for each real destination.
- Find out which columns the surprise after a nursing facility comes from.

## surprise_of_the_discharge_destination__by_columns_it_comes_from_and_place_expected_instead

**Script:** `explorations/surprise_of_the_discharge_destination__by_columns_it_comes_from_and_place_expected_instead.py`
**Motivated by:** In `logistic_regression_for_destination_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_surprise_of_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`, a surprise from only five administrative columns ranked nursing facility patients better than one from all medical columns. The meaning of the surprise had to be settled before refining it.
**Question:** From which columns must the surprise be calculated? Does the place expected instead matter? Does the effect remain among patients recorded in the same way?
**What was done:** Held-out chances were calculated from 12 sets of columns. Inside each destination, one number at a time was added to the log-odds of the plain model, trained on four folds and scored on the fifth.
**What we saw:** (weights are per standard deviation, `<30` against NO, average over folds)

| Surprise after a nursing facility, calculated from | Gain in ROC-AUC `<30` | Folds above 0 | Gain in `<30` against `>30` | Folds above 0 |
|---|---|---|---|---|
| All columns | 0.0118 | 5 | 0.0130 | 5 |
| Payer alone | 0.0103 | 5 | 0.0107 | 4 |
| Medical columns only | 0.0043 | 3 | 0.0024 | 3 |

- **Recording is part of it.** Nursing facility patients without a payer are more surprising than Medicare patients (1.58 against 1.07) and return early more often than expected (0.181 against 0.151 expected). Medicare patients do so less often (0.128 against 0.143 expected).
- **A medical part remains.** In all seven groups with similar recording, the medical surprise after a nursing facility has a positive weight for `<30` on every fold (averages 0.138 to 0.153). It raises `>30` too (0.034 to 0.122), so it speaks more about returning than about timing.
- **Looking like patients who died or went to hospice reverses its meaning.** The sign was the same on all folds, also with medical columns only:

| Real destination | Weight, all columns | Weight, medical columns |
|---|---|---|
| Home | +0.087 | +0.091 |
| Home with care | +0.158 | +0.142 |
| Nursing facility | -0.116 | -0.107 |
| Rehabilitation | -0.178 | -0.213 |
| Other hospital | -0.243 | -0.229 |

**What this does not show:** Whether facility patients who resemble those who died really die later; deaths after discharge are not recorded. Many numbers were compared here, so small gains can be luck. The groups were chosen by hand.
**Ideas this raises:**
- Test the chance of dying alone, with one weight for each destination.
- Test the missing payer after a transfer in the direction "What the way of recording means".

## pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model

**Script:** explorations/pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model.py

**Question:** When naive Bayes joins the networks and the two questions model, does its gain come from pairs of medical columns, pairs of columns about recording, or pairs of one of each?

**What was done:** Mode BROAD. All rows, 5 folds, 18 minutes on the PC. Recording columns: `payer_code`, `medical_specialty`, `admission_type_id`, `admission_source_id`, `weight` (mostly empty). All others, including the discharge destination, count as medical. Pairs were ranked on training rows only. Naive Bayes was refitted with each set of pairs (caution 10, penalty 0.001) and joined with the saved validation predictions of the partners. Motivated by `naive_bayes_joined_with_networks_and_two_questions_model__by_which_part_of_naive_bayes_adds_something`: the pairs carry the gain, but not which. Kinds of columns came first, because looking at single values straight away would mean searching thousands.

**What we saw:** the partners alone have ROC-AUC 0.7176 for NO, 0.6890 for `<30` and 0.6323 for when. Gain from adding naive Bayes (folds above 0):

| Pairs used | Number | ROC-AUC NO | ROC-AUC `<30` | When |
|---|---|---|---|---|
| none | 0 | +0.0000 (2) | -0.0000 (2) | +0.0005 (5) |
| all 300 | 300 | +0.0019 (5) | +0.0029 (5) | +0.0040 (5) |
| medical only, strongest 10 | 10 | +0.0003 (5) | +0.0016 (5) | +0.0022 (5) |
| mixed only, strongest 10 | 10 | +0.0002 (3) | +0.0006 (3) | +0.0013 (5) |
| recording only, all 10 | 10 | +0.0002 (4) | -0.0000 (3) | +0.0011 (5) |
| medical only, strongest 30 | 30 | +0.0005 (5) | +0.0018 (5) | +0.0021 (5) |
| mixed only, strongest 30 | 30 | +0.0005 (5) | +0.0008 (4) | +0.0018 (5) |
| medical without the destination, strongest 30 | 30 | +0.0003 (4) | +0.0003 (4) | +0.0006 (4) |
| 30 pairs at random | 30 | +0.0000 (2) | +0.0001 (3) | +0.0009 (5) |
| without medical | 99-106 | +0.0008 (5) | +0.0009 (4) | +0.0025 (5) |
| without mixed | 203-210 | +0.0012 (5) | +0.0020 (5) | +0.0031 (5) |
| without as many others as mixed, similar strength | 203-210 | +0.0012 (5) | +0.0022 (5) | +0.0036 (5) |
| without recording | 291-292 | +0.0016 (5) | +0.0029 (5) | +0.0033 (5) |
| without as many others as recording, similar strength | 291-292 | +0.0017 (5) | +0.0026 (5) | +0.0038 (5) |
| without the discharge destination | 270-272 | +0.0012 (5) | +0.0004 (4) | +0.0018 (5) |
| without `diag_1` | 272-277 | +0.0015 (5) | +0.0017 (5) | +0.0028 (5) |
| without `number_inpatient` | 277-280 | +0.0017 (5) | +0.0021 (5) | +0.0031 (5) |
| without `payer_code` | 267-273 | +0.0014 (5) | +0.0027 (5) | +0.0035 (5) |

- **With equal numbers of pairs, medical pairs add most to `<30`,** but only because of the destination. Medical pairs without it add +0.0003.
- Recording pairs are strong for their number: 8 or 9 of 10 have z above 3, against 57 to 64 of 703 to 741 medical pairs. They still add nothing to `<30`. They do add to when alone, but +0.0005 of that is there without any pair.
- For NO no kind dominates.

**What this does not show:**
- Calling the destination medical is a choice. It is a decision about care, but it is also written down by the hospital.
- Leaving out as many others as medical is not a fair control: there are about 200 medical pairs and only 100 others, so all others were removed. Only the mixed and recording controls are fair.
- The saved predictions for training rows come from models that saw labels of the validation fold. They only feed a few joining weights, so the effect should be small, but it was not measured.
- All gains are small.

**Ideas this raises:**
- Which destinations and which companion columns carry the gain? (done next)
- Recording pairs matter for NO and `>30`: does that part hold for ways of recording never seen?

## pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model

**Script:** explorations/pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model.py

**Question:** Do pairs with the destination alone give the gain for `<30`? For which destinations, with which companion columns, with how many rows behind them, and by moving whole destinations or by reordering patients inside them?

**What was done:** Mode FOCUS. All rows, 5 folds, 7 minutes on the PC. Only the 42 or 43 pairs with `discharge_disposition_id`, joined with the partners as before. Evidence was set to zero for some patients, companion columns or combinations, and the weights refitted. Motivated by `pairs_of_columns__medical_against_recording_by_what_they_add_to_networks_and_two_questions_model`: the destination carries most of the `<30` gain although the two questions model already corrects by destination. This was preferred to the recording pairs, which help only NO and `>30`.

**What we saw:** all destination pairs give ROC-AUC NO +0.0004, `<30` +0.0022 (+0.0029, +0.0019, +0.0032, +0.0014, +0.0014) and when +0.0027, each on 5 folds. ROC-AUC of `<30` in detail (folds above 0):

| Part | Alone | Left out |
|---|---|---|
| Patients sent to another hospital or institution (about 700 per fold) | +0.0004 (4) | +0.0012 (5) |
| Nursing home | +0.0003 (4) | +0.0014 (5) |
| Home with care | +0.0001 (2) | +0.0017 (5) |
| Home | +0.0001 (3) | +0.0019 (5) |
| Rehabilitation | +0.0000 (2) | +0.0019 (5) |
| Died or hospice | +0.0000 (2) | +0.0019 (5) |
| Destination not recorded | +0.0000 (2) | +0.0020 (5) |
| Companion: diagnoses (4 pairs) | +0.0011 (5) | +0.0010 (5) |
| Companion: recording (5 pairs) | +0.0006 (5) | +0.0015 (5) |
| Companion: history (3 pairs) | +0.0001 (2) | +0.0019 (5) |
| Companion: person (3), amount of care (4), diabetes medicines and tests (23-24) | at most +0.0001 | at least +0.0021 |
| Combinations with under 100 rows | +0.0004 (4) | +0.0012 (5) |
| Combinations with 100 to 999 rows | +0.0008 (4) | +0.0010 (4) |
| Combinations with 1,000 rows or more | +0.0002 (3) | +0.0017 (5) |
| Average shift of each destination | +0.0000 (2) | - |
| Only differences inside each destination | +0.0020 (5) | - |

- **The evidence reorders patients inside a destination.** It does not move whole destinations.
- Inside a destination, ROC-AUC of `<30` changes most for another hospital or institution (+0.0216, all folds, from 0.698) and rehabilitation (+0.0147, all folds, from 0.636). At home it is +0.0014.
- **Inside nursing homes the ranking gets worse on all folds (-0.0035),** although leaving out their evidence costs overall gain. This was not explained.
- Patients who died, or went to a hospice, are not the source.
- Combinations with under 100 rows are 4% of the entries but carry a good part of the gain, those with under 1,000 rows (17%) most of it.

**Known weakness found later:** the weights per column and pair used for training patients were learned on evidence that contained their own classes. No validation patient was involved, so gains are not inflated, but they may be slightly too small; the size was not measured.

**What this does not show:** parts overlap and do not add up. Small groups can hardly move the overall ROC-AUC, so "alone +0.0000" does not mean that nothing is learned there. Evidence removed for one destination also changes the weights for the others.

**Ideas this raises:**
- Name the pairs of values (done next).
- Why does pair evidence harm the ranking inside nursing homes? One weight per pair for all destinations may be wrong there.

## pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients

**Script:** explorations/pairs_of_values_that_networks_and_two_questions_model_get_wrong__found_one_by_one_and_checked_on_other_patients.py

**Question:** Which pairs of values have clearly more or fewer `<30` (or returning) patients than the joined partners expect, are they medical, does the error repeat on other patients, and how much gain do they explain?

**What was done:** Mode FOCUS. All rows, 5 folds, 52 seconds on the PC. Every single value and every pair of values with at least 30 training rows was compared with the number the partners expect. The strongest was corrected and the search repeated, until none passed the limit. The limit is the largest deviation found anywhere in 10 draws of classes from the partners' own probabilities. Corrections were then applied to validation patients. Motivated by `pairs_with_the_discharge_destination__by_which_destinations_and_companion_columns_add_to_networks_and_two_questions_model`: four diagnosis pairs give half of the destination gain, and half is lost without about 4% of patients. Values can be read as medicine or recording, columns cannot.

**What we saw:** for `<30`, 2 or 3 pairs of values pass the limit in each fold (limits 4.9 to 5.8 standard errors). "Seen" and "expected" count validation patients in the folds that found the pair:

| Pair of values | Folds | Kind | Validation rows | `<30` seen | Expected |
|---|---|---|---|---|---|
| Sent to another short term hospital (2) and first diagnosis V57, rehabilitation care | 5 | medical | 81 | 53 | 20.8 |
| Sent to another short term hospital (2) and specialty Psychiatry | 3 | medical and recording | 25 | 14 | 6.0 |
| Sent to another short term hospital (2) and first diagnosis 296, mood disorders | 1 | medical | 5 | 1 | 2.0 |
| Sent to psychiatric hospital (28) and no emergency visit | 1 | medical | 15 | 5 | 3.1 |
| First diagnosis V58, aftercare, and no A1C test | 1 | medical | 27 | 10 | 6.8 |

- **No pair of two recording values was found.**
- The errors repeat: 84% of the size seen in training returns in validation, and 10 of 11 findings keep their direction.
- **They explain little.** Correcting them gives ROC-AUC of `<30` +0.0005, +0.0004, +0.0001, +0.0006, +0.0002 (average about +0.0004), against +0.0029 for all 300 pairs. They cover 0.1% to 0.25% of patients.
- **More is there than can be named.** 41 to 61 values and pairs of values deviate by more than 4 standard errors, against 6.6 to 9.6 in the average draw. They overlap, so they are not 41 to 61 separate facts.
- For returning, the only finding on all folds is death in hospital: 0 of 1,475 returned, 46.4 expected. Correcting it changes the ranking by at most 0.0001.

**What this does not show:** a strict limit favours large single errors. V57 at another hospital was already known from `diagnoses_with_unusual_early_returns__by_illness_behind_them_and_way_of_recording`, so it is confirmed here, not discovered. Folds share most of their training rows, so "5 folds" is not five independent findings. Whether these stays are planned returns cannot be seen, because visits were not linked. The search looked at `<30` and at returning, not at when.

**Ideas this raises:**
- Are the many weak combinations learned better when they share strength? (tested in the second experiment below)
- Psychiatric stays sent on to another hospital: a second possible step of care beside rehabilitation, seen on few rows.

## ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination

**Script:** explorations/ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination.py
**Motivated by:** the constant-share mixture implies odds(early : late) = q/(1-q) + odds(a)/(r(1-q)). The slope for when is then (share of the excess) x (w_a - (1-r) w_r): it grows where the planned route is large but keeps its sign. That fits the number of diagnoses (0.00, -0.14, -0.20) and contradicts earlier inpatient visits (0.24, 0.07, 0.05). So the idea was compared with rivals before an experiment was spent on it.
**Question:** Which story of early returns fits unseen patients best, which reproduces the slopes inside each destination without products, and is q determined by the data?
**What was done:** All columns, all rows, the 5 outer folds, C = 0.03 everywhere. Four stories: planned route with a constant share q of early relapses; the same with q = 0; a clock without a planned route; planned route with a clock. References: softmax, two separate questions, softmax with corrections per destination. Several starts, fixed values of q, and labels simulated from fitted models. Slopes of 15 readable columns in 6 kinds of destination were compared with the data.
**What we saw:**

| Model | Held-out log loss | ROC-AUC `<30` | Differences from home reproduced, when |
|---|---|---|---|
| Two separate questions | 0.87047 | 0.6777 | 0.10 |
| Softmax | 0.87045 | 0.6771 | 0.11 |
| Planned route, q = 0 | 0.87200 | 0.6750 | 0.15 |
| Two routes, constant share | 0.87200 | 0.6750 | 0.15 |
| Planned route and clock | 0.87200 | 0.6750 | 0.15 |
| Clock without planned route | 0.87777 | 0.6516 | 0.01 |
| Softmax with corrections | 0.86604 | 0.6834 | 0.58 |

- q and c fell to about 0 in every fold and from every start, so the two mixtures became the model with q = 0. All were worse than two separate questions on every fold.
- Held-out log loss was slightly better with q or c fixed near 0.05 to 0.1 than at 0 in most folds, which suggested that the penalty causes the 0.
- The U-shape of the early share does not need hidden routes: two separate questions give 0.24, 0.22 and 0.31 for the lowest, a middle and the highest tenth of risk (data 0.26, 0.23, 0.31).

**What this does not show:** whether q = 0 is a fact about patients or an effect of the penalty (next exploration). The simulated truths had q near 0, so they could not show whether a larger q would be found.
**Repeated run:** a label said 75 slopes where 90 were summed, and the q = 0 model showed an unused start value as its q. Both were corrected and the run repeated; nothing else changed.
**Ideas this raises:**
- Loosen the penalty on the planned route before judging q.

## share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes

**Script:** explorations/share_of_early_relapses__by_penalty_by_lowest_early_share_and_by_simulated_routes.py
**Motivated by:** `ways_a_return_can_be_early__compared_by_likelihood_and_by_effects_they_reproduce_in_each_destination`: q fell to 0, yet held-out log loss was as good or slightly better with q near 0.1. With q above 0 the planned route must become very unlikely for most patients, which needs large weights that the L2 penalty forbids. Giving up for that reason would be wrong.
**Question:** Is q = 0 a fact about the patients or an effect of the penalty? The routes would be rescued if a version beat two separate questions on every fold and reproduced clearly more than 10 to 15% of the differences from home.
**What was done:** (1) Readable columns and destinations with almost no penalty, 5 starts. (2) All columns with C of the planned route 0.03, 0.1, 0.3 and q or c free or fixed at 0.05, 0.1, 0.15. (3) Labels simulated with q = 0.15. (4) Real early share among the returning patients with the lowest predicted share. (5) Slopes per destination.
**What we saw:**
- Almost no penalty: constant q is still 0 (at most 0.005) in all folds and from all 5 starts. The clock c is 0.148 to 0.153 in all folds, the same from all starts.
- Simulated q = 0.15: found again as 0.158 and 0.162 with few columns and almost no penalty. With all columns and a penalty it came back as about 0 (0.06 at best, with C = 1). So with few columns q = 0 is a fact about the data, while with all columns the penalty hides q.
- Best version with all columns (clock 0.1, both C 0.1): log loss 0.0004 below two separate questions on average, but higher on folds 2 and 3. Not rescued.
- Upper limit for q: the real early share is 0.11 among the 1% of returning patients with the lowest predicted share (422 rows) and 0.15 among the lowest 10%.
- The clock with few columns gives slopes for when of the number of diagnoses of 0.02 (home), -0.08 (nursing facility), -0.18 (rehabilitation); the data give 0.00, -0.14, -0.20. For earlier inpatient visits it gives 0.11, 0.09, 0.07 against 0.24, 0.07, 0.05. Its total distance to all slopes for when is worse than that of two separate questions (376 against 298).

**What this does not show:** that next steps of care do not exist. It shows that this mixture does not describe the reversed effects. Few columns and all columns differ in penalty and in columns at once.
**Ideas this raises:**
- Test the planned route with a clock as a full model (done).
- Most effects fade instead of reversing; one strength per destination could say that (done).

## hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died

**Script:** explorations/hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died.py
**Motivated by:** `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_with_one_strength_of_all_effects_per_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`: after a transfer the effects of illness on whether patients return fade, while those of the way of recording hardly do. A planned route cannot do this, but its mirror image can: a patient who dies or is cared for elsewhere is recorded as NO. If illness raises both the risk of relapse and the risk of never being seen again, the two cancel where the second is large.
**Question:** Is P(return) = (1 - d) r closer to the data than one logistic regression, does it reproduce the fading effects, and is d what its name says? It fails if held-out log loss is not lower in every fold, if less than half of the difference of the three effects from home is reproduced, or if d ranks patients who died no better than the plain model's chance of NO does.
**What was done:** Both versions were trained without patients who died (1,484) or went to hospice (687). Few readable columns with almost no penalty (5 starts), and all columns with C 0.03, 0.1, 0.3. For the check with real deaths, everybody was described as sent home, so that the destination gave nothing away.
**What we saw:**

| Model | Log loss of whether | Differences from home reproduced, three effects |
|---|---|---|
| One logistic regression, C 0.03 | 0.63449 | 0.16 |
| Two hidden parts, C 0.03 | 0.62954 | 0.77 |
| Two hidden parts, C 0.1 | 0.62994 | 0.85 |
| Corrections per destination | 0.63205 | 0.90 |
| Few columns: one logistic regression | 0.64368 | 0.00 |
| Few columns: two hidden parts | 0.63956 | 0.82 |

- Two hidden parts beat one logistic regression on every fold, with few and with all columns, and every start gives the same loss.
- Age reverses without products (C 0.1): 0.12 at home and -0.12 after a nursing facility; data 0.13 and -0.16.
- They also gain among patients sent home (0.6178 against 0.6213, C 0.03), so this is not only about transfers.
- Check with real deaths, ROC-AUC for died / hospice:

  | Score | Died | Hospice |
  |---|---|---|
  | d (never seen again), all columns | 0.660 | 0.753 |
  | Risk of falling ill, all columns | 0.598 | 0.698 |
  | Chance of NO of one logistic regression | 0.478 | 0.423 |
  | Age alone | 0.654 | 0.704 |
  | Model trained to predict death or hospice | 0.878 | 0.823 |

**What this does not show:** that d is death. It passes the stated check, but for patients who died it is hardly better than age alone, and the other part ranks them above 0.5 too. The parts are interchangeable and are named by the weight of age, which itself favours this result. The corrections and strengths were trained including the patients who died; the one logistic regression is the exact comparison.
**Ideas this raises:**
- Make it a model of three classes (done).
- Check d within age groups. **This check is still needed before calling d a chance of dying or leaving.**

## chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups

**Script:** explorations/chance_of_staying_within_reach__against_simpler_shapes_and_by_patients_known_to_have_died_inside_age_groups.py
**Motivated by:** `hidden_chance_of_never_being_seen_again__by_effects_it_reproduces_and_by_patients_known_to_have_died`: the hidden chance ranked real deaths hardly better than age (0.660 against 0.654), and in the experiment with the product the destination carried 38% of the gain. So the hidden part may only be a name for age, for a ceiling by destination, or for a bend in the chance of returning.
**Question:** Is "staying within reach" more than a name for something simpler? Limits set beforehand:
- only a name if a simpler shape reaches 80% of the product's gain
- not dying or leaving if it ranks real deaths or hospice below 0.55 inside age groups, or no better than relapse does
- not a stable property if two models trained on different patients agree with rank correlation below 0.7 at home
- if patients leave its reach during the follow-up, low reach must go with early returns

**What was done:** All columns, 5 outer folds, C 0.03 and 0.1. Trained without patients who died or went to hospice. For real deaths, everybody was described as sent home. Labels were also drawn from a model with corrections by destination and no hidden parts.
**What we saw:**

| Shape of the chance of returning | Log loss of whether, best C | Share of the product's gain |
|---|---|---|
| One logistic regression | 0.63449 | 0 |
| Curve of one score | 0.63349 | 0.20 |
| One ceiling for everybody | 0.63291 | 0.32 |
| Ceiling for each destination | 0.63185 | 0.53 |
| Ceiling by destination and way of recording | 0.63126 | 0.65 |
| Network with 2 hidden units | 0.63000 | 0.91 |
| Product of two chances | 0.62954 | 1 |

- **Not a simpler shape:** none of the simpler ones reaches 80%. The network has about as many weights as the product, is free to choose how to join its two units, and does slightly worse on average.
- **Not produced by effects that merely differ by destination:** with labels drawn without hidden parts, corrections gain more than the product (0.0025 against 0.0009). In the real data it is the other way round (0.0030 against 0.0050).
- **More than age, but weak for deaths.** ROC-AUC, always inside the same age group:

  | Score | Died | Hospice | Died, also same number of diagnoses | Hospice, also same number of diagnoses |
  |---|---|---|---|---|
  | Never seen again (1 - reach) | 0.597 | 0.682 | 0.572 | 0.673 |
  | Relapse | 0.558 | 0.646 | 0.506 | 0.585 |
  | Chance of NO of one logistic regression | 0.490 | 0.448 | 0.535 | 0.507 |

  It stays above relapse on every fold, for deaths by only 0.0002 on fold 3.
- **Not stable for a patient:** two models trained on different halves agree about reach with a rank correlation of only 0.49 to 0.60 at home (0.55 to 0.68 after a nursing facility). For relapse it is 0.91 to 0.92 at home, and for the product of both 0.92 to 0.93.
- **Reach says almost nothing about when:** slope at home -0.036 (error 0.016) beside the model of when, and no clear effect elsewhere. This fits patients who were out of reach from the start better than patients lost during the follow-up.
- **Relapse does:** its slope beside the model of when is 0.098 at home (error 0.018), 0.110 at home with care (0.034), -0.085 after a nursing facility (0.030), -0.340 after rehabilitation (0.077) and -0.197 at another hospital (0.056).

**What this does not show:**
- That reach is death. Naming the parts by the weight of age favours that reading, and deaths known here happened in hospital, not afterwards.
- The halves had half the rows, so with all rows reach may be somewhat more stable.
- Each shape was compared at its best C on the same held-out folds, which is slightly favourable to all of them.
- The model of when used here had no corrections by destination.

**Ideas this raises:**
- Give relapse to the model of when, with one weight per destination (done: product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_and_relapse_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs).
- Do larger models already contain this shape? (done, next exploration)

## chance_of_returning_as_a_product__by_what_it_adds_to_networks_to_naive_bayes_with_pairs_and_to_their_join

**Script:** explorations/chance_of_returning_as_a_product__by_what_it_adds_to_networks_to_naive_bayes_with_pairs_and_to_their_join.py
**Motivated by:** product_of_two_logistic_regressions_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_and_scaled_plus_corrections_by_destination_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs has a better log loss of whether (0.6181) than corrections by destination (0.6202), and a network with two hidden units reaches 91% of the product's gain. So a full network may already contain the product.
**Question:** On whether patients return, does the product add knowledge to a network, to naive Bayes with pairs, or to the join of three models? It counts only if log loss falls on every fold, and by at least twice as much as when corrections by destination are added instead. It is only less noise if the gain over one network at least halves over 16 averaged networks.
**What was done:** Saved held-out predictions of 7 finished models, all rows. Their log-odds of returning were joined by a logistic regression, trained on the predictions of 4 folds and scored on the fifth.
**What we saw:** gain in log loss of whether (average; number of folds where it fell)

| Starting model (log loss) | Adding the product | Adding corrections by destination |
|---|---|---|
| One logistic regression (0.6237) | 0.0057; 5 | 0.0035; 5 |
| Naive Bayes with pairs (0.6132) | 0.0009; 5 | 0.0005; 5 |
| One network (0.6121) | 0.0002; 5 | 0.0003; 5 |
| 16 networks (0.6113) | 0.0001; 4 | 0.0002; 4 |
| Join of three models (0.6093) | 0.00002; 3 | 0.00001; 3 |

- **Networks already know it:** the small gain over one network falls to less than a third over 16 networks, so it is mostly less noise.
- **Naive Bayes with pairs gains on every fold,** but slightly less than twice what corrections add, so it misses the limit set beforehand. One network adds four times as much to it (0.0036).
- **The best model gains nothing.** The join gives the product a small negative weight (-0.08), and ROC-AUC of `<30` does not rise on any fold.

**What this does not show:** the joining weights are learned from predictions of models that had seen the patients of the scored fold, so tiny gains are not reliable. The model was added next to the join, not put in the place of one of its parts.
**Ideas this raises:** none for the final model.

## evidence_of_pairs_with_discharge_destination__counted_against_fitted_by_what_they_add_to_networks_and_two_questions_model

**Script:** explorations/evidence_of_pairs_with_discharge_destination__counted_against_fitted_by_what_they_add_to_networks_and_two_questions_model.py

**Question:** Joined with the networks and the two questions model, do fitted combinations gain at least three quarters of what counted evidence of the same pairs gains for `<30`? Then the partners only lack the combinations. If they gain less than half, the way of learning matters. Which step between fitting and counting makes the difference?

**What was done:** Mode FOCUS. All rows, 5 folds, 15 minutes on the PC. Each kind of evidence was given to the partners through a logistic regression per question, learned on predictions for patients the added model had not seen. Penalties 0.01 and 0.003 for combinations fitted together (the two values the one-hot experiment chose). The pull for separately fitted ones was chosen on training rows (0.00003 or 0.0001; range 0.01 to 0.00003). Motivated by the one-hot experiment: 75% of the gain *alone* does not show what the *partners* lack. Repairing the evidence in nursing homes was the alternative, but it concerns one destination. Corrected once: fitted combinations had been trained on column evidence that contained the classes they were tested on.

**What we saw:** partners alone: ROC-AUC NO 0.7176, `<30` 0.6890, when 0.6323. Gain when joined (folds above 0):

| Evidence added | `<30` | When | `<30` of that model alone |
|---|---|---|---|
| No pairs | -0.0000 (2) | +0.0005 (5) | 0.6762 |
| Counted | +0.0022 (5) | +0.0027 (5) | 0.6871 |
| Fitted together, penalty 0.01 | +0.0003 (3) | +0.0006 (4) | 0.6840 |
| Fitted together, penalty 0.003 | +0.0007 (5) | +0.0007 (4) | 0.6860 |
| Fitted together, 0.003, then one weight per pair | +0.0004 (4) | +0.0010 (5) | 0.6833 |
| Fitted separately, then one weight per pair | +0.0018 (5) | +0.0025 (5) | 0.6873 |
| Counted, and also fitted together, 0.01 | +0.0028 (5) | +0.0033 (5) | - |
| Counted, and also fitted separately | +0.0021 (5) | +0.0026 (5) | - |

- **An ordinary joint fit gives the partners at most a third of what counting gives (32%),** although alone it looks almost as good.
- **Separate fitting with one weight per pair gives 82%.** Added on top of counting it brings nothing, so both hold the same knowledge.
- For NO no evidence gains more than +0.0005.

**What this does not show:** the differences are a few thousandths. Saved partner predictions for training rows come from models that saw classes of the validation fold; this feeds only a few joining weights. Joint fits with weaker penalties were not joined with the partners.

**Ideas this raises:**
- What still separates counting from separate fitting? (done next)
- Is the penalty in the wrong place? (first experiment below)

## evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting

**Script:** explorations/evidence_of_pairs_with_discharge_destination__by_what_it_is_compared_with_and_by_counting_or_fitting.py

**Question:** Naive Bayes compares the patients of a combination with what its two values predict; a fitted weight compares them with what all columns predict. Naive Bayes takes the logarithm of cautious counts; a fitted weight is pulled by a penalty. Which of the two differences makes counting better?

**What was done:** Mode FOCUS. All rows, 5 folds, 14 minutes on the PC. Both differences were exchanged one at a time, always with one learned weight per pair. Caution (3, 10, 30, 100) or pull (0.001 to 0.00001) was chosen on training rows with evidence of other patients. Motivated by the exploration above: a joint fit gives the partners little and separate fitting only part of the gain, so two differences were left. Giving the combinations as inputs was the alternative, but they had just been shown to add little. Corrected once, for the same leak. *Note for the log: the motivation saved in the script quotes +0.0008 and +0.0011 from the uncorrected run; the corrected values are +0.0007 and +0.0018. The question is unchanged.*

**What we saw** (folds above 0):

| Evidence | `<30`, gain over partners | `<30`, alone | When, gain over partners |
|---|---|---|---|
| Naive Bayes | +0.0025 (5) | 0.6876 | +0.0031 (5) |
| Counted against its two values | +0.0022 (5) | 0.6872 | +0.0027 (5) |
| Fitted against its two values | +0.0022 (5) | 0.6872 | +0.0026 (5) |
| Counted against the whole model | +0.0018 (5) | 0.6872 | +0.0025 (5) |
| Fitted against the whole model | +0.0018 (5) | 0.6872 | +0.0024 (5) |

- **Counting or fitting makes no difference** (at most 0.0001 on average) once each combination is judged alone and each pair has one weight.
- What it is compared with matters a little, and only when joined: +0.0004 for comparing with the two values.
- Naive Bayes keeps a further +0.0003 over "counted against its two values". By algebra these two differ mainly in how caution acts on combinations that are more or less common than expected. This was not isolated.
- Light shrinking is preferred: caution 3 (the edge of the range) in all folds for naive Bayes, and a pull of 0.00003 or 0.0001.

**What this does not show:** the evidence is not identical. For `<30` its correlation with that of naive Bayes is about 0.93 for counting against the two values and about 0.61 for fitting against the whole model, yet they rank equally well alone. Only pairs with the destination were studied. Caution below 3 was not tried.

**Ideas this raises:**
- Move the penalty from the combination to the pair inside a joint model. (next)
- Give the evidence to a model that keeps one weight per pair. (last test)

## slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike

**Script:** `explorations/slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike.py`
**Motivated by:** In the experiment with PCA of the corrections, the main theme was made of earlier visits, number of diagnoses and age, which count for more at home and less after a facility. Before building on it, it must be clear whether the place matters or only the kind of patient sent there; in that case a curve or a product with the patient's own columns would do the same.
**Question:** How steeply does returning rise with the history of illness in each destination? Do patients sent home who look like those sent to a facility already show the flat slope? Is it only a flattening in the most ill? Is it flattest among patients who resemble those who died?
**What was done:** "History" is the log-odds of returning from a logistic regression of all columns except the destination, trained only on patients sent home in the other four folds. Its slope was measured in each destination. Patients sent home were then weighted by chance(destination) / chance(home), capped, so that they look like those sent there. The five folds are separate patients, so they give five separate estimates.
**What we saw:** slope of returning, average over folds. The last column counts folds in which the look-alikes at home are steeper than the destination.

| Destination | At home | At home, looking alike | Really there | Folds alike > there |
|---|---|---|---|---|
| Home with care | 1.01 | 0.84 | 0.77 | 4 |
| Nursing facility | 1.01 | 0.73 | 0.58 | 4 |
| Rehabilitation | 1.01 | 0.91 | 0.48 | 4 |
| Other hospital | 1.01 | 0.91 | 0.70 | 5 |

- For home with care and nursing facility, more than half of the flattening is the kind of patient. After rehabilitation or another hospital, most of it remains with the place.
- For `<30` against `>30`, the slope after a nursing facility is 0.34 against 0.78 for its look-alikes (5 folds).
- **Flattening in the most ill is not enough as an explanation.** The slope does fall in the third with the most history, also at home (0.67 against 1.11 and 1.15). But in every third it is flatter in each destination than at home, for example after a nursing facility 0.70, 0.75, 0.37.
- **No sign that early death explains it.** With a high instead of a low chance of dying, the slope falls about as much at home (1.09 to 0.89) as after a nursing facility (0.74 to 0.56), and not at all after rehabilitation (0.52 to 0.53).
- Rehabilitation patients have about the same history as patients sent home (-0.16 against -0.19), but 28% return early, against 9% at home and 10% of the look-alikes.

**What this does not show:** Look-alikes match only on recorded columns. "The place" therefore includes everything staff knew and did not record. For the nursing facility and rehabilitation the look-alikes count for only about 660 and 160 patients per fold, and their slopes vary a lot (rehabilitation 0.32 to 1.25). Deaths after discharge are not recorded.
**Ideas this raises:**
- Test whether prediction needs the real or only the expected destination (done in the history experiment: the real one).

## chances_of_each_discharge_destination__by_the_part_history_of_illness_explains_and_the_part_it_does_not

**Script:** `explorations/slope_of_the_history_of_illness_in_each_discharge_destination__by_patients_sent_home_who_look_alike.py`
**Motivated by:** In the history experiment, four columns weighted by the real destination gain 0.0034, while in earlier checks the nine chances gain 0.0054. The open question of the direction is what the resemblance carries beyond the history. Putting the new numbers into a stronger model would test their use but not explain them.
**Question:** Do chances and history gain the same or different things? If each chance is split into the part that numeric columns explain and the rest, which part gains? Is what remains medical or administrative? Which chances are needed?
**What was done:** The 5 common folds, all rows, C 0.03. Every new number has one weight per real destination. Each chance was split with a linear regression on curves of eight numeric columns (the four history columns, days in hospital, laboratory tests, procedures, medicines). 27 minutes on the PC.
**What we saw:** (chances gain 0.0051 here instead of 0.0054, because C is fixed)

| New numbers | Gain | Gain over history alone | Folds above history |
|---|---|---|---|
| History | 0.0034 | - | - |
| Chances | 0.0051 | 0.0017 | 4 |
| Chances and history | 0.0061 | 0.0028 | 4 |
| Part of the chances explained by numeric columns | 0.0019 | -0.0015 | 1 |
| Part not explained | 0.0020 | -0.0013 | 2 |
| Part not explained, and history | 0.0056 | 0.0022 | 4 |
| Same, but that part shuffled within destinations | 0.0022 | -0.0012 | 0 |
| Medical chances and history | 0.0051 | 0.0018 | 5 |
| Administrative chances and history | 0.0053 | 0.0019 | 4 |

- **History and resemblance overlap only in part.** The part of the chances that numeric columns cannot explain still adds 0.0022 to the history, and nothing when shuffled.
- This part speaks about *when*: next to the history it doubles the gain in `<30` against `>30`, from 0.0027 to 0.0054.
- Medical and administrative columns contribute about equally to it.
- **No single chance is essential.** Leaving out the home, facility, death or remaining chances changes the gain with history by +0.0004, -0.0009, -0.0009 and -0.0004.
- The unexplained part helps most after another hospital (+0.019 within it) and a nursing facility (+0.009). The history helps most after rehabilitation (+0.053).
- Numeric columns explain 69% of the chance of a nursing facility, but only 16% of another hospital and 10% of "unknown or outpatient".

**What this does not show:** Fold 2 disagrees in most comparisons with history. Many sets were compared, so differences below about 0.001 should not be read. "Not explained" refers to curves of single columns, not their combinations.
**Ideas this raises:**
- Use the unexplained part only in the question *when* of a model with two questions.

## three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen

**Script:** explorations/three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen.py
**Researcher was in:** BROAD
**Motivated by:** `models_that_tie__by_what_each_loses_on_ways_of_recording_never_seen_in_training`: three models lose 0.024 to 0.029 urgency on new ways, and two of them are parts of the best model. Its lead over its best part is only 0.005, so a slightly larger loss would remove it, and the choice of the final model depends on this. Building a sturdier model first would not say whether the present one needs replacing.
**Question:** does the joined model still beat its three parts and their plain average on ways never seen? Is the loss one of level or ranking? Would weights and cut-offs learned from ways left out serve better? Expected: a lead on all folds, and a loss of at least 0.024.
**What was done:** 5 folds. The parts were trained as in the joined model, then again without each of 9 ways, keeping joining weights and factors.
- Repair: a shift of returning and one of timing per way, learned from all training patients of that way.
- Control: equally many random rows left out instead of `P-TO-`.
- Leak check: joining weights and cut-offs learned without the tested way.
- "Never seen": each validation patient is predicted by models trained without any patient of the same way of recording (9 ways; the group "other" is left out). "Known" is scored on the same patients. Class factors were chosen on training rows that include the way.
- A way such as `P-TO-` shows which fields are filled: payer (P), specialty (S), type (T), admission source (O), weight (W); a dash means empty.

**What we saw:**

| Model | Urgency known | Never seen | Never seen, level repaired | Log loss known | Never seen |
|---|---|---|---|---|---|
| Naive Bayes with pairs | 0.4853 | 0.4614 | 0.4737 | 0.8575 | 0.8765 |
| Networks | 0.4829 | 0.4613 | 0.4710 | 0.8569 | 0.8797 |
| Two questions | 0.4806 | 0.4515 | 0.4668 | 0.8650 | 0.8905 |
| Plain average | 0.4883 | 0.4615 | 0.4763 | 0.8550 | 0.8747 |
| Joined | 0.4892 | 0.4654 | 0.4773 | 0.8531 | 0.8725 |

- The joined model never seen, by fold: 0.4732, 0.4672, 0.4583, 0.4635, 0.4649.
- Joined minus others, never seen: naive Bayes +0.0023 to +0.0057, two questions +0.0118 to +0.0158, plain average +0.0001 to +0.0073 (all folds). Networks -0.0006 to +0.0063 (4 of 5 folds). Its log loss is lower than that of every part and of the average on all folds.
- Loss of urgency: joined 0.0238, naive Bayes 0.0238, networks 0.0217, two questions 0.0291, plain average 0.0268. The expected "at least as much as naive Bayes" is a tie.
- **Level against ranking:** the two numbers per way win back 0.0119 of 0.0238, half of it (more than a third on every fold). The rest stays. ROC-AUC inside ways falls from 0.7148 to 0.6999 for whether and from 0.6314 to 0.6179 for when, on all folds.
- **Not the smaller training set:** for `P-TO-`, the joined model has 0.4827 known, 0.4841 with random rows left out and 0.4581 never seen.
- **The leak is harmless:** with weights and cut-offs learned without the way, urgency is 0.4660 instead of 0.4654.
- **Other joining weights do not help:** learned from ways left out, they trust naive Bayes more for whether (0.61 to 0.70 instead of about 0.5), but urgency is 0.4644. This is a diagnosis only, because those tables come from models that saw the tested way.
- Worst ways, joined, known to never seen: payer filled and source empty 0.431 to 0.387, weight recorded 0.441 to 0.381. Naive Bayes alone falls from 0.442 to 0.204 on weight recorded.
- Leaving out "payer filled, source empty" changes little: 0.4890 known, 0.4666 never seen.

**What this does not show:** performance in a real new hospital. The ways are stand-ins, and one can hold several hospitals. The repair used all training patients of the way.
**Ideas this raises:**
- Why does naive Bayes fail completely on patients with a recorded weight?
- Which columns lose their meaning on a new way?

## ranking_lost_on_a_way_of_recording_never_seen__by_columns_whose_weights_differ_and_by_number_of_local_patients

**Script:** explorations/ranking_lost_on_a_way_of_recording_never_seen__by_columns_whose_weights_differ_and_by_number_of_local_patients.py
**Researcher was in:** FOCUS
**Motivated by:** `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`: two numbers per way repair half of the loss, and the rest is ranking inside a way. No remedy can be chosen before we know whose effects differ. Administrative columns could simply be dropped, but different effects of illness or care could only be learned from local patients.
**Question:** (1) how much ranking inside a way is lost, with and without the administrative columns? (2) How much returns if the weights of one group of columns come from the model that knew the way? (3) How many local patients bring it back? Expected: administrative columns bring back more than half, and a model without them loses less than half as much.
**What was done:** logistic regression (C = 0.03), one for whether and one for when. 5 folds, 9 ways, one shared list of columns per fold so that weights can be exchanged. ROC-AUC inside each way, averaged by validation patients.
**What we saw:**

| ROC-AUC inside ways | Whether | When |
|---|---|---|
| Known | 0.6976 | 0.6188 |
| Random rows left out | 0.6968 | 0.6175 |
| Never seen | 0.6854 | 0.6092 |
| Known, no administrative columns | 0.6893 | 0.6168 |
| Never seen, no administrative columns | 0.6807 | 0.6104 |

- **Whether:** administrative weights bring back 0.0062 of the 0.0122 lost, on every fold about half. Then diagnoses 0.0021, size of the stay 0.0015, drugs and tests 0.0014, discharge destination 0.0011, age, sex and race 0.0008. Earlier visits bring back 0.0000: their effect is the same everywhere.
- **When:** administrative 0.0040 of 0.0096, discharge destination 0.0027, diagnoses 0.0016, earlier visits 0.0001.
- **Dropping administrative columns is no cure.** That model still loses 0.0086 for whether, 70% as much (expected: less than half). On new ways it ranks whether worse than the model with them on every fold (-0.0027 to -0.0065). For when there is no clear difference.
- **Local patients help slowly.** For whether, 300 bring back 0.0010, 1,000 bring 0.0025, and 3,000 bring 0.0049 of 0.0128 (the 5 ways that are large enough). For when: 0.0006, 0.0017, 0.0028.

**What this does not show:** the joined model itself; this is logistic regression. The shares of the groups need not add up, because columns are related. Local patients were added with the same weight as all others; counting them more could work faster.
**Ideas this raises:**
- Count local patients more, or let them correct a few weights with a strong penalty.
- For the report: earlier visits are the evidence that carries over; administrative columns and steps of care are local.

## route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join


**Script:** explorations/route_of_early_returns__by_what_it_adds_to_networks_naive_bayes_two_questions_and_their_join.py
**Researcher was in:** FOCUS
**Motivated by:** the experiment with a route of all columns: the route depends on the patient and rests much on recording columns. The best single models already combine the destination with recording columns, so they may contain it. This decides whether the direction can help the best model.
**Question:** Does the route add knowledge to a network, to 16 networks, to naive Bayes with pairs, to the two questions model with corrections and administrative products, or to the join of three? It counts only if ROC-AUC of `<30` rises on every fold and by at least twice as much as when two questions without a route are added instead.
**What was done:** saved held-out predictions of 8 finished models, all rows. Their log-odds of whether and when were joined by a logistic regression, learned on the predictions of 4 folds and scored on the fifth. Cut-offs were chosen the same way.
**What we saw:** gain in ROC-AUC of `<30` (average; folds where it rose)

| Starting model | Adding the route | Adding destination-only route | Adding two questions without route | Adding corrections and products |
|---|---|---|---|---|
| One network (0.6844) | 0.0042; 5 | 0.0011; 5 | 0.0002; 3 | 0.0047; 5 |
| 16 networks (0.6846) | 0.0039; 5 | 0.0010; 5 | 0.0002; 4 | 0.0044; 5 |
| Naive Bayes with pairs (0.6876) | 0.0029; 5 | 0.0011; 5 | 0.0009; 5 | 0.0033; 5 |
| Corrections and products (0.6865) | 0.0012; 4 | 0.0003; 4 | 0.0000; 2 | - |
| Join of three models (0.6922) | 0.00004; 3 | -0.00001; 3 | 0.0001; 4 | -0.0002; 0 |

- **Networks do not know the route,** unlike the product of two chances. The gain over 16 networks is nearly that over one, so it is not only less noise. Naive Bayes with pairs also lacks part of it.
- **The best model gains nothing.** Urgency of the join changes by -0.0015 when the route is added (lower on 4 of 5 folds).
- **The route says nearly the same as the corrections and products already in the join.** In their place, ROC-AUC of `<30` changes by only -0.0003 (folds disagree), but urgency falls by 0.0024 on all folds.

**What this does not show:** the joining weights are learned from predictions of models that had seen the patients of the scored fold, so tiny gains are not reliable. The route was joined through its log-odds, not trained together with the other models.
**Ideas this raises:** none for the best model.

## patients_on_the_route_of_early_returns__by_risk_of_relapse_by_diagnosis_and_by_way_of_recording


**Script:** explorations/patients_on_the_route_of_early_returns__by_risk_of_relapse_by_diagnosis_and_by_way_of_recording.py
**Researcher was in:** FOCUS
**Motivated by:** recording columns carry the route more than medical ones, which speaks against planned care, but the patients with the highest chance are often stroke, hip and joint patients sent to rehabilitation, which speaks for it. As the best model gains nothing, what is left to learn is what the route means.
**Question:** (A) Do patients with a high chance of the route return early even when their risk of relapse is low? (B) Do medical columns raise real early returns both where the recording columns point to the route and where they do not? (C) Does the route take the same share from NO and from `>30`, as its form demands?
**What was done:** the route of all columns, trained on 4 folds with the penalties chosen in all folds of its experiment (0.1, 0.1, 0.03), applied to the fifth. All rows; A and B use the 18,740 patients sent to a nursing facility, rehabilitation or another hospital.
**What we saw:**
- **(A) Yes.** In the third with the highest chance and the lowest risk of relapse, 21.7% return early. The route expects 22.8%, no route 14.4%, corrections by destination 19.2%. Over the 9 cells of thirds by chance and risk, the squared error in units of chance is 14.6 for the route, 191 without it and 25.4 for corrections (about 9 if a model is right).
- **(B) Yes, both raise it independently.** Halves are taken inside each destination.

  | Real share of `<30` | Recording low | Recording high |
  |---|---|---|
  | Medical low | 0.120 | 0.160 |
  | Medical high | 0.156 | 0.221 |

  Medical columns raise it by 0.036 (standard error 0.007) and 0.061 (0.008), recording columns by 0.040 (0.007) and 0.065 (0.008). Each rise is above 2 standard errors inside each of the three destinations too. The route overstates the medical rise (it expects 0.049 and 0.079), above all in nursing facilities (0.039 and 0.067 expected, 0.020 and 0.043 real).
- **(C) Yes, within error.** Where the chance is 0.3 or more (736 patients), both classes should shrink to 0.62 of their relapse part. NO shrinks to 0.60 (0.03) and `>30` to 0.70 (0.045). All other groups are also within about 2 standard errors.
- **Named first diagnoses, sent to the three destinations:** for rehabilitation (V57), 35.5% return early both with and without a recorded payer (76 and 110 patients), more than the route expects (24.7% and 31.7%). After a heart attack it is 12.4% and 13.5%.

**What this does not show:** that these returns were planned. No column says so. The groups in A come from the route's own chance, which favours it a little in the comparison with corrections. Recording columns may stand for hospitals that take their own patients back, or for something else; the data cannot settle it.
**Ideas this raises:**
- A compact model with two conditions and a route (tested next).

## kernels_built_from_findings__by_what_they_add_to_the_best_joined_model_and_to_its_parts

**Names used here:** "general kernel" is `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "best joined model" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** explorations/kernels_built_from_findings__by_what_they_add_to_the_best_joined_model_and_to_its_parts.py
**Researcher was in:** FOCUS
**Motivated by:** the kernel by question with evidence is one of the best single models, so it matters whether it knows something the best joined model lacks.
**Question:** does it raise ROC-AUC of `<30` or urgency of the best joined model on every fold, and more than the general kernel does? Which part of the join could it replace?
**What was done:** saved validation predictions of three kernels, the best joined model and three single models (naive Bayes with pairs, 16 networks, two questions with corrections and products), all rows. Their log-odds of whether and when were joined by logistic regression, learned on four folds and scored on the fifth. Cut-offs were chosen the same way.
**What we saw:** gain in ROC-AUC of `<30` (all 5 folds up unless stated)

| Starting model | Adding the kernel by question with evidence | Adding the general kernel |
|---|---|---|
| Naive Bayes with pairs (0.6876) | +0.0047 | +0.0029 |
| 16 networks (0.6846) | +0.0059 | +0.0031 |
| Corrections and products (0.6865) | +0.0045 | +0.0030 |
| Best joined model (0.6920) | **+0.0008** | +0.0001 (3 folds) |

- The kernel adds a little to the best joined model, on every fold: NO +0.0004, `<30` +0.0008. The general kernel adds nothing, and the kernel with shuffled patients gives -0.0001. Urgency rises by 0.0010, but not on every fold (-0.0010, +0.0006, +0.0022, +0.0000, +0.0034).
- In the place of the networks, `<30` rises on all folds (+0.0011) and urgency shows no clear difference (+0.0006). In the place of naive Bayes, `<30` changes by -0.0004 and urgency by -0.0013, both with folds disagreeing.
- **Naive Bayes with pairs and this kernel alone** reach urgency 0.4896 and ROC-AUC of `<30` 0.6922, about the same as the best joined model here (0.4881 and 0.6920).

**What this does not show:** the joining weights come from models that had seen the patients of the scored fold, so tiny gains are not reliable. Many combinations were looked at.
**Ideas this raises:**
- Test the join of naive Bayes and the kernel properly (done next).

## two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three

**Names used here:** "A" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "B" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** explorations/two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three.py
**Researcher was in:** BROAD
**Motivated by:** B ties with A on known ways (0.4892 against 0.4894) but was never tried on new ways of recording, where A falls to 0.467. This came before stability, because a larger loss on new ways would decide the choice whatever the stability.
**Question:** does B lose more or less than A when all patients with one way of recording are left out of training?
- Rule written before the run: urgency on new ways that is higher on all 5 folds favours that model. If the folds disagree, a model is favoured only if log loss and ROC-AUC of `<30` inside ways both agree on all 5 folds. Otherwise neither is favoured.
- Expected: B loses more ranking, because an RBF kernel multiplies over the columns. A value never seen makes a patient less similar to everybody, and the answer shrinks towards the average.
- That reason is wrong if the spread of the kernels' log-odds inside ways does not shrink more than that of naive Bayes on all folds.

**What was done:** 5 folds, all rows.
- B was trained as in its own script, with fixed kernel settings. Both parts were then trained again without each of the 9 ways, keeping joining weights and factors.
- Patients, ways, scoring and choice of cut-offs are those used for A. A's numbers are read from its saved run.
- Check that the two are comparable: naive Bayes is part of both models, and its urgency on new ways is identical in both runs (difference 0.0000 on every fold).
- Repair: two numbers per way, learned from all training patients of that way.
- Control: equally many random rows left out instead of `P-TO-`.
- Time: 33 minutes on the laptop.

**What we saw:**

| Model | Urgency known | Never seen | Never seen, level repaired | Log loss never seen |
|---|---|---|---|---|
| A | 0.4894 | 0.4672 | 0.4775 | 0.8726 |
| B | 0.4892 | 0.4666 | 0.4769 | 0.8728 |
| Naive Bayes with pairs alone | 0.4852 | 0.4647 | 0.4737 | 0.8741 |
| Kernels by question alone | 0.4861 | 0.4604 | 0.4732 | 0.8809 |
| Plain average of B's two parts | 0.4888 | 0.4670 | 0.4770 | 0.8726 |

- B on new ways, by fold: 0.4734, 0.4682, 0.4592, 0.4651, 0.4671.
- **B minus A on new ways, urgency:** -0.0006 (-0.0047, -0.0001, -0.0018, +0.0017, +0.0017). The folds disagree.
- **The second part of the rule does not decide either:** log loss +0.0002 and ROC-AUC of `<30` inside ways +0.0001, and the folds disagree for both. **Neither model is favoured.**
- Loss of urgency from known to new ways: A 0.0221, B 0.0225.
- With the level repaired, B minus A is -0.0007, and the folds disagree.
- **The expected shrinking is there but small.** For whether, the kernels keep 0.948 of their spread and naive Bayes 0.957. For when, 0.995 against 1.020. The kernels keep less on every fold, so the reason was not refuted. This does not show that shrinking causes the loss.
- **The kernels alone are the weaker part on new ways.**
  - They lose 0.0258 urgency, naive Bayes 0.0205 (larger on 4 of 5 folds).
  - ROC-AUC inside ways for whether falls by 0.0169 against 0.0133, on all folds.
  - Joined with naive Bayes this disadvantage is not visible against A. So the expectation that B loses more than A was wrong.
- B beats its kernels on new ways on every fold (+0.0063). It beats naive Bayes on 4 of 5 folds (+0.0019, fold 1: -0.0015).
- The learned joining weights add nothing over the plain average on new ways (-0.0004).
- Not the smaller training set: for `P-TO-`, B has 0.4831 known, 0.4808 with random rows left out and 0.4577 never seen.
- By way, B minus A on new ways:
  - Lower on all 5 folds for `--TO-` (-0.0052).
  - Higher on 4 of 5 folds for weight recorded (+0.0059, about 580 patients per fold).
  - This is 1 of 9 ways looked at without a prediction, so it may be chance.
- B is slightly further off in level: `>30` observed over expected is 1.037 on new ways, against 1.025 for A.

**What this does not show:** performance in a real new hospital, since the ways are stand-ins. A was not trained again, so the two can be compared by fold but not patient by patient.
**Ideas this raises:**
- None that would change the choice.

## two_tied_joined_models__by_what_new_folds_and_other_random_starts_change

**Names used here:** "A" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "B" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** explorations/two_tied_joined_models__by_what_new_folds_and_other_random_starts_change.py
**Researcher was in:** BROAD
**Motivated by:** both models tie on the same 5 folds on which earlier work compared about 90 models and fixed most settings. A score that rests on luck with these folds falls when patients are dealt into other folds. Comparing how simple the models are needs no run.
**Question:** (1) Do they still tie on other folds? (2) How many patients get another class when only the training patients change, and when only the random starts of A's networks change?
- Rule written before the run: urgency higher on all 10 new folds favours that model. Otherwise, a model that gives fewer patients another class, by at least 1 percentage point in all 3 pairs of partitions, is favoured on that point only.
- Expected: still a tie, scores as high as before, and B a little steadier because it has no random starts. The reason is wrong if other starts change the class of fewer than 1 in 100 patients.

**What was done:** patients were dealt into 5 folds twice more (seeds 101 and 102), keeping all visits of a patient together.
- Both models were trained on all training rows with unchanged settings. Naive Bayes was shared, and joining weights and cut-offs were learned again.
- A was also scored with networks from other random starts, all else fixed.
- Patients were drawn again 300 times to see how large a difference chance alone makes.
- Time: 46 minutes on the PC, above the 30-minute limit.

**What we saw:**

| Folds | A, urgency (spread over folds) | B, urgency (spread over folds) | B minus A | B minus A with patients drawn again, 95% |
|---|---|---|---|---|
| Usual | 0.4894 (0.0093) | 0.4892 (0.0078) | -0.0002 | -0.0020 to +0.0015 |
| Seed 101 | 0.4887 (0.0041) | 0.4891 (0.0027) | +0.0005 | -0.0014 to +0.0019 |
| Seed 102 | 0.4885 (0.0043) | 0.4888 (0.0044) | +0.0004 | -0.0015 to +0.0023 |

- **Still a tie.** On the 10 new folds B is higher on 4 and lower on 6, on average +0.0004.
- **No sign of luck with the usual folds.** Neither model falls by more than 0.001 on new folds.
- ROC-AUC, B minus A on the 10 new folds: `<30` 0.0000, NO -0.0002, `>30` -0.0005 (B higher on 6, 4 and 3 folds).

| Visits given another class | A | B |
|---|---|---|
| Usual folds against seed 101 | 8.7% | 9.0% |
| Usual folds against seed 102 | 8.3% | 9.0% |
| Seed 101 against seed 102 | 8.7% | 8.9% |
| Only other random starts of the networks | 1.4% to 2.5% per fold | has none |

- **B is not steadier.** It changes slightly more classes, 0.2 to 0.7 percentage points, below the 1 point of the rule. **Neither model is favoured.**
- The random starts are a real source of chance in A: they change more than 1 in 100 patients on every fold. But they move its urgency by at most 0.0015 on a fold, and changing the training patients matters far more. So the expectation that B would be steadier was wrong.
- Of the real `<30` patients, 6.4% to 7.2% (A) and 6.8% to 7.3% (B) are found with one partition and missed with another.
- A and B give different classes to 7.4% to 7.5% of visits. That is fewer than one model against itself with other training patients.
- The balance between classes is less stable than urgency: recall of `<30`, B minus A, runs from -0.041 to +0.040 on the new folds, with average -0.0002. This comes from the choice of cut-offs, not from the ranking.

**What this does not show:** the new folds contain the same patients on whom the settings were chosen. This rules out luck with the partition, not settings fitted to these patients. How sensitive each model is to its fixed settings was not tested. The three partitions are not independent, so the 10 folds are not 10 separate confirmations.
**Ideas this raises:**
- Cut-offs averaged over several inner partitions might steady the recall of `<30` in either model.

## boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** explorations/boosting_not_taught_and_for_comparison_only__against_the_best_model_and_joined_with_it.py
**Question:** Gradient boosted trees are not taught and are a comparison only, never a candidate or a part of one. Do they do better than the best model on the same folds, and do they know something it does not?
Fixed before running:
- Better or worse: urgency above or below on all 5 folds. The same rule applies to log loss and ROC-AUC.
- Adds something: the join lowers log loss on all 5 folds, and by more than any taught model joined the same way.
- Large enough to matter: at least 5% more log loss explained.

**What was done:**
- `HistGradientBoostingClassifier`, all rows, same 5 folds. Numbers and age as numbers, the rest as real categories. Each diagnosis both as a category (common codes) and as a number (place in ICD-9; V and E codes missing there).
- Tuned per fold by log loss on 3 inner splits: leaves, rows per leaf, L2 penalty, share of columns per split, codes kept as categories. 40 to 44 settings tried per fold, ranges widened at the edge.
- Final model: rate 0.025, 277 to 1,084 rounds, average of 5 seeds. Cut-offs chosen on inner predictions as in the best models.

**What we saw:**

| | Best model | Boosting | Difference | Folds where boosting is worse |
|---|---|---|---|---|
| Urgency | 0.4894 | 0.4846 | -0.0048 | 5 |
| Accuracy | 0.5378 | 0.5363 | -0.0015 | 3 |
| Log loss | 0.8530 | 0.8557 | +0.0027 | 5 |
| Log loss of whether | 0.6092 | 0.6114 | +0.0022 | 5 |
| Log loss of when | 0.5286 | 0.5297 | +0.0011 | 5 |
| ROC-AUC NO | 0.7196 | 0.7161 | -0.0035 | 5 |
| ROC-AUC `>30` | 0.6823 | 0.6784 | -0.0039 | 5 |
| ROC-AUC `<30` | 0.6920 | 0.6887 | -0.0033 | 5 |
| ROC-AUC `<30` against `>30` | 0.6367 | 0.6346 | -0.0021 | 3 |

Joined with the best model, minus best alone:

| Added | Log loss | Urgency | ROC-AUC `<30` | `<30` against `>30` |
|---|---|---|---|---|
| Boosting | -0.0011 (5 folds) | +0.0032 (5) | +0.0014 (5) | +0.0026 (5) |
| Any one of 5 taught models | 0.0000 to -0.0001 | -0.0002 to +0.0005 | -0.0001 to +0.0001 | -0.0001 to +0.0002 |
| All 5 taught models | 0.0000 | +0.0007 | +0.0001 | +0.0004 |

- Log loss explained: 9.79% by the best model, 9.51% by boosting, 9.91% by the join. That is 1.2% more in relative terms (3.5% more for when). **Below the 5% limit fixed beforehand.**
- By the fixed rules: worse, adds something, not large enough to matter.
- The gain is spread out. Log loss saved, whether + when: home without earlier visit 19.7 + 14.5; elsewhere without earlier visit 23.2 + 14.3; home with visits 12.1 + 2.1; elsewhere with visits 5.1 + 6.2.
- Boosting alone beats the best model in log loss of both questions only for rehabilitation (destination 22; 1,791 patients; 3 and 4 of 5 folds). There ROC-AUC of `<30` is 0.657 for the best model, 0.670 for boosting and 0.669 joined.
- For patients sent home without an earlier visit, `<30` against `>30` rises only from 0.564 to 0.573.

**What this does not show:**
- One tuned model of one kind is not a proof about all methods.
- The 5 taught controls are relatives of the best model's parts, so they do not measure noise reduction by an independent model (tested below).
- About 11 groups were looked at, so rehabilitation may stand out by chance.

**Ideas this raises:**
- Split the gain into less noise and knowledge (done).
- Take abilities away from boosting (done).

## what_boosting_adds_to_the_best_model__split_into_less_noise_and_different_knowledge

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** explorations/what_boosting_adds_to_the_best_model__split_into_less_noise_and_different_knowledge.py
**Question:** Boosting is not taught and is used only to understand the best model. Would a second copy of the best model, trained on other patients, add as much?
Fixed before running: "best + boosting" from different halves must beat both same-kind joins on all 5 folds in log loss. Whether and when are judged separately.
**What was done:** training patients split into two halves per fold. Each half trains the three parts of the best model (fixed settings, equal weights) and boosting (5 seeds, fixed settings). Pairs of models from different halves are joined.

**What we saw:**

| Joined, different halves | Log loss | Whether | When | ROC-AUC `<30` |
|---|---|---|---|---|
| Best + best | 0.8563 | 0.6120 | 0.5297 | 0.6902 |
| Boosting + boosting | 0.8571 | 0.6125 | 0.5305 | 0.6875 |
| Best + boosting | 0.8555 | 0.6113 | 0.5296 | 0.6901 |

- Best + boosting minus best + best: log loss -0.0008 on 5 folds, but only -0.0001 on two of them. Whether: -0.0007 on 5 folds, practically zero on two.
- **When: -0.0002, better on 3 folds only, so undecided.** ROC-AUC of `<30` -0.0001 (2 folds up).
- By the fixed rule, boosting has a little different knowledge about **whether**. What it adds about **when** and to the ranking of `<30` can be had just as well by steadying the best model.
- 50% (NO), 44% (`>30`) and 40% (`<30`) of the squared disagreement between the two is lasting; the rest is training noise.

**What this does not show:** half the patients means more noise than in the full models. The fixed settings of the parts were chosen earlier on all rows.
**Ideas this raises:** none new.

## what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** explorations/what_boosting_adds_to_the_best_model__by_taking_combinations_and_columns_away_from_it.py
**Question:** Boosting is not taught and is used only to understand the best model. Which ability or which columns carry what it adds?
Fixed before running: an ability is the blind spot if boosting without it adds less than half. A version loses something only if its join is worse on all 5 folds.
**What was done:** fixed settings (32 leaves, 100 rows per leaf, L2 30, 20% of columns, 7 codes as categories, rate 0.05, 2 seeds), rounds chosen per version on one inner split, each version joined with the best model.

**What we saw:**

| Version | Log loss alone | Log loss saved in the join | Share of full | Folds worse than full |
|---|---|---|---|---|
| Full | 0.8560 | 0.00099 | 100% | - |
| Without drugs | 0.8562 | 0.00119 | 120% | 1 |
| Without numbers of the stay | 0.8583 | 0.00073 | 74% | 3 or 4 |
| Without earlier visits | 0.8789 | 0.00064 | 64% | 4 |
| Without diagnoses | 0.8600 | 0.00048 | 48% | 5 |
| At most two columns combined | 0.8576 | 0.00034 | 34% | 5 |
| Without administrative columns | 0.8653 | 0.00031 | 31% | 5 |
| Codes only as categories, no order | 0.8633 | 0.00015 | 15% | 5 |
| Each column alone | 0.8672 | 0.0000 | 0% | 5 |

- Clearest result: boosting limited to pairs is among the best versions alone but adds a third. What it adds lies in **combinations, mostly of three or more columns**, and leans on administrative columns and diagnoses.
- Drugs can be left out without loss.

**What this does not show:**
- **The "no order" version is confounded.** It is worse alone than having no diagnoses, so 200 categories probably made it overfit. Its 15% does not prove that the order is the blind spot.
- A weaker version may add less only because it is weaker.
- The shares are ratios of very small numbers.

**Ideas this raises:** give taught models the order of the codes (done twice); give naive Bayes triples (done).

## levels_of_diagnosis_codes_in_networks__by_the_weaker_penalty_of_networks_that_see_codes_only

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** explorations/levels_of_diagnosis_codes_in_networks__by_the_weaker_penalty_of_networks_that_see_codes_only.py
**Question:** The networks with levels of diagnosis codes chose a stronger penalty and ended worse. Is that the levels, or the penalty?
Fixed before running: the levels help if ROC-AUC of `<30` is higher on all 5 folds. The penalty explains the loss if codes only are better at 0.001 than at 0.003 on all folds.
**What was done:** 256 units, rate 0.2, 21 epochs, 16 starts averaged, three inputs, penalties 0.001 and 0.003, 5 folds.

**What we saw:**

| ROC-AUC `<30` (log loss) | Penalty 0.001 | Penalty 0.003 |
|---|---|---|
| Codes only | 0.6853 (0.8565) | 0.6805 (0.8617) |
| Levels in ICD-9 order | 0.6845 (0.8574) | 0.6808 (0.8619) |
| Levels in random order | 0.6841 (0.8583) | 0.6801 (0.8628) |

- The stronger penalty costs 0.0048 ROC-AUC of `<30` on all 5 folds, enough to explain the earlier loss of 0.0019.
- With the good penalty the levels still do not help: ROC-AUC of `<30` -0.0008 (higher on 1 fold), log loss worse on all 5 folds.
- The real order harms less than a random one on average, so it holds something, but less than the extra columns cost.

**What this does not show:** one network size only, and only 20 levels per diagnosis.
**Ideas this raises:** none.

## planted_combinations_of_three_columns__by_how_much_boosting_not_taught_recovers_of_what_the_best_model_misses

**Names used here:** "best model": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`; "join": the log odds of whether and of when, weighted by one logistic regression per question, learned on the saved validation predictions of the 4 other folds and scored on the fifth. The models behind those predictions were partly trained on patients of the fifth fold, a slight dependence that is the same for all candidates.
**Script:** explorations/planted_combinations_of_three_columns__by_how_much_boosting_not_taught_recovers_of_what_the_best_model_misses.py
**Question:** Boosting is not taught and is used only as a measuring stick. If combinations of three columns existed that the best model does not know, how much would joined boosting recover?
Fixed before running: under a quarter of a plant worth 0.005 means the small real gain says little about hidden combinations; over half means such structure can be ruled out. Without a plant the gain must be about zero.
**What was done:** classes were simulated from the best model's probabilities, plus random effects for every combination of values of 3 or 100 random triples of columns, scaled to be worth exactly 0.005 or 0.02 of log loss. Boosting (fixed settings, 2 seeds) was trained on the simulated classes and joined as in the real data.

**What we saw:**

| Plant | Log loss possible | Recovered | Share |
|---|---|---|---|
| Nothing | 0 | -0.00002 | - |
| 3 strong triples, 0.005 | 0.0050 | 0.0002 | 4% |
| 3 strong triples, 0.02 | 0.0194 | 0.0012 | 6% |
| 100 weak triples, 0.005 | 0.0049 | 0.00001 | 0.3% |
| 100 weak triples, 0.02 | 0.0197 | 0.0035 | 18% |

- The control passes. **By the fixed rule, the small real gain says little about hidden combinations.**
- The real gain (0.0011) is as large as what a plant of 3 triples worth 0.02 gives. The best model saves about 0.093 of log loss in total, so a hidden part of that size cannot be excluded by boosting.
- Such structure would be present in the columns but not learnable from about 73,000 training rows, at least not by boosting.

**What this does not show:** the plants are hard, with an unrelated random effect for each combination. Real effects are probably smoother and easier to find, so recovery may be higher in reality. One random draw per plant.
**Ideas this raises:** repeat with smooth plants (for example "both numbers high and sent to a facility") to get a fairer detection limit.


(Results tables left empty for `python -m common.table <name> --score "ROC-AUC <30"`)

## what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models

**Names used here:** "plain" model: `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "best join": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** explorations/what_the_shared_preprocessing_loses__by_value_errors_contradictions_and_what_repairs_add_to_two_models.py
**Question:** Which columns and values are predicted wrongly by the plain logistic regression and still by the best joined model? How many rows contradict themselves or are copies? Which repaired descriptions of a visit add to the two models?
**What was done:** All rows, held-out predictions of both models, adjusted once per question ("whether", "when") on the other folds. Three checks:
1. Copies, contradictions and extreme values.
2. For every value of every column, observed minus expected returns. "Excess" is the sum of squared standard errors minus the number of values, so about 0 means no error.
3. Repaired descriptions added to the finished predictions, with a control that takes them from a random patient.

**What we saw:**
- **The table is clean.** No two rows have the same 47 columns. No row says "no change" while a dose moved, "no diabetes medicine" while a drug is given, has more diabetes drugs than medicines, or more diagnoses filled in than counted.
- 17,422 rows say "change" although no dose moved. All of them have at least two drugs, and both models predict them correctly (errors under 0.4 standard errors).
- 9 "newborn" admissions are 10 years or older. 3 rows have an unknown gender.
- **The plain model has two faults, both in "whether":**

| Column | Excess, plain model | Excess, best join |
|---|---|---|
| number_emergency | 3,184 | -9 |
| number_inpatient | 1,212 | 46 |
| discharge_disposition_id | 192 | 19 |
| number_outpatient | 135 | 8 |
| num_medications | 57 | -13 |

- The visit counts have long tails: the largest number of emergency visits is 80 standard deviations above the mean. Almost all of the emergency excess (3,173) comes from values with under 50 rows (187 patients).
- The plain model expects 7.1 of 100 patients who died to return (none does) and 11.6 of 100 too many in hospice. The best join still expects 1.0 and 3.8 too many.
- Drugs, blood tests, age, race, payer and specialty show no excess in either model.
- **Added to the plain model** (log loss of "whether" gained, x 100,000): one column per value of the numbers 173, earlier visits together 171, flags for contradictions and special rows 168. All three gain on every fold. The third includes the flags for died and hospice.
- Drug summaries (-14), age as a number (-2), care per day (0) and blood sugar with treatment (+1) add nothing.
- **Added to the best join,** nothing gains on every fold for either question. All summaries together lose 11 for whether and 73 for when. The random control loses 18 and 59.
- Keeping values from 10 rows up lowers ROC-AUC of `<30` on every fold for diagnoses, in both models (-0.0011 plain, -0.0007 best).

**What this does not show:** Repairs were only added on top of finished predictions, so combinations with other columns and replaced choices are not tested. Several visits of one patient make the excess slightly too large.
**Ideas this raises:**
- Give rare destinations a weaker penalty.
- Give summaries to a model that searches for pairs.
- Change each preprocessing choice and train again.

## preprocessing_choices__each_changed_alone_in_logistic_regression_by_scores_and_by_patients_whose_class_changes

**Names used here:** "plain" model: `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`; "best join": `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
**Script:** explorations/preprocessing_choices__each_changed_alone_in_logistic_regression_by_scores_and_by_patients_whose_class_changes.py
**Question:** Which preprocessing choices change the scores of the plain logistic regression by more than training on other patients does, and is any alternative better on every fold?
**What was done:** Trained again from scratch with one choice changed, on the 5 folds. C (0.01 or 0.03) and cut-offs were chosen on 3 inner splits. Control: the usual choices with 90% of the patients.
**What we saw:** The usual choices give urgency 0.4745. (5) means the same direction on all 5 folds.

| Changed choice | Urgency | ROC-AUC NO | ROC-AUC `<30` | `<30` against `>30` | Patients of 100 with another class |
|---|---|---|---|---|---|
| Control: 90% of the patients | -0.0003 | -0.0002 | -0.0009 | -0.0015 | 5.9 |
| Merge values under 10 rows | -0.0008 (5) | 0.0000 | +0.0002 | 0.0000 | 5.6 |
| Merge under 200 rows | -0.0015 (5) | -0.0013 (5) | -0.0022 (5) | -0.0017 | 7.1 |
| Merge under 1,000 rows | -0.0088 (5) | -0.0087 (5) | -0.0089 (5) | -0.0072 (5) | 14.0 |
| Merge only diagnoses under 1,000 | -0.0042 (5) | -0.0033 (5) | -0.0026 (5) | -0.0044 (5) | 12.0 |
| Numbers as logarithms | 0.0000 | +0.0024 (5) | -0.0006 | -0.0020 (5) | 7.8 |
| Numbers cut at the 99th percentile | -0.0002 | +0.0008 (5) | -0.0001 | -0.0001 | 2.8 |
| Numbers as ranks | -0.0030 (5) | +0.0014 (5) | -0.0043 (5) | -0.0074 (5) | 10.7 |
| Age as one number | -0.0003 | -0.0003 | -0.0004 | -0.0009 | 5.1 |
| Empty fields filled with the most common value | -0.0029 (5) | -0.0027 (5) | -0.0001 | -0.0012 | 7.5 |
| Columns with one value in 99% of rows dropped | -0.0003 | -0.0002 | -0.0001 | -0.0001 | 1.8 |

- No alternative is better in urgency on every fold. The limit of 50 rows is a good one: 10 is slightly worse, and 200 and 1,000 are clearly worse.
- Filling in empty fields, a standard cleaning step, hurts on every fold. The empty field itself is information.
- Logarithms and ranks pull in two directions: better for whether a patient returns, worse for when.

**What this does not show:** It covers a linear model only, with two penalties to choose from. Changes were not combined.
**Ideas this raises:**
- Prepare the numbers differently for each question.

## repaired_preprocessing__by_what_it_adds_to_the_best_joined_model_and_in_the_place_of_its_parts

**Script:** explorations/repaired_preprocessing__by_what_it_adds_to_the_best_joined_model_and_in_the_place_of_its_parts.py
**Question:** Does the best joined model gain on every fold when its two questions model gets logarithms for whether, when its naive Bayes gets summaries, or when patients who died are set to never return?
**What was done:** Saved held-out predictions were joined by question, with weights learned on the other folds. "Best join" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`. "Usual three parts" is the same join made again here from its saved parts (urgency 0.4876).
**What we saw:**

| Change to the usual three parts | Urgency | ROC-AUC NO | ROC-AUC `<30` | Log loss of whether |
|---|---|---|---|---|
| Logarithms for whether in the two questions model | -0.0001 | 0.0000 | 0.0000 | 0.0000 |
| Summaries in naive Bayes | -0.0003 | -0.0001 | +0.0001 | 0.0000 |
| Patients who died never return | 0.0000 | 0.0000 | +0.0001 | -0.0002 (5) |
| All three | -0.0006 | 0.0000 | +0.0001 | -0.0002 |
| Without the two questions model | -0.0020 (5) | 0.0000 | -0.0013 (5) | 0.0000 |

- **Why the logarithms are lost:** alone, the repaired part gains 0.0023 ROC-AUC of NO on every fold. The join does not need that part for whether: leaving it out changes ROC-AUC of NO by less than 0.0001 on average. It is there for when, which the repair does not touch.
- **Naive Bayes and networks already know the curve.** For 6 or more inpatient visits the usual two questions model expects 5.8 of 100 returns too many, naive Bayes 0.4 too many and networks 1.2 too few.
- Added to the best join as a fourth part, naive Bayes with summaries and the repaired two questions model give no gain (urgency -0.0002 and -0.0004).
- The additive model with logarithms for whether, added as a fourth part, gives urgency +0.0011 on all 5 folds. ROC-AUC of `<30` rises on only 4 folds (+0.0002), and it was the best of many comparisons, so I treat it as probably luck.

**What this does not show:** The joining weights come from saved predictions of other folds, whose models had seen the scored patients, so small differences are not reliable. The join was not trained again.
**Ideas this raises:** none worth a test.

## diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike

**Script:** explorations/diagnosis_codes_that_share_patients_or_companions__by_whether_they_change_other_columns_alike.py
**Researcher was in:** BROAD
**Motivated by:** `diagnosis_codes__by_which_codes_carry_information_beyond_other_columns_and_which_codes_are_alike` grouped first diagnoses by their average patient, but only for codes alone, one kind of profile and one position. Whether relatives agree in combination decides if any grouping can help a model.
**Question:** does the deviation of a code's relatives, in other patients, tell its own deviation, alone or at a value of another column? Is that more so for learned groups than for ICD-9 neighbours or random deals?
**What was done:**
- All rows. Codes with 20 or more rows, all three positions as one list.
- Two profiles without labels: the average patient (all non-diagnosis columns), and companion illnesses (codes recorded in the same visit). PCA to 15 components each, then k-means with 20, 60 or 150 groups.
- Controls: ranges in ICD-9 order, and 40 random deals with the same group sizes.
- What a linear regression left unexplained was compared between relatives in two separate halves of the patients (40 splits).
- Rule fixed before running: a grouping knows something if it is above all 40 deals.

**What we saw** (thousandths of variation held by relatives; largest random deal in brackets):

| | ICD-9, 20 | Both profiles, 20 | ICD-9, 60 | Both profiles, 60 |
|---|---|---|---|---|
| When, codes alone | 1.13 (1.35) | 2.57 (1.72) | 2.45 (2.02) | 4.65 (3.19) |
| When, at a destination | 3.97 (1.87) | 6.27 (2.51) | 3.88 (6.75) | 7.32 (4.24) |
| Whether, codes alone | 1.21 (3.12) | 4.78 (1.41) | 2.40 (3.79) | 5.70 (6.40) |
| Whether, at a destination | 0.52 (0.73) | 1.27 (0.65) | 0.98 (1.65) | 1.99 (2.62) |

- For *when*, the destination is the only one of 18 partner columns with consistent agreement. One other cell of the table passed (`num_medications`, average patient, 20 groups).
- For *whether*, learned groups also agree with several other columns, such as earlier inpatient visits and admission source, but less strongly.
- The earlier finding "nothing for `<30`" concerned first diagnoses alone and `<30` against the rest. With three positions and the question when, codes alone do agree.
- **Many groups make medical sense:** kidney disease (403, 585, 250.4, 404), psychosis (296, 298, 312), dementia (290, 293, 294, 331), addiction (291, 303, 304), fractures and spine injuries (805, 807, 808), joint disease (715, 736), childbirth (642, 648, 654, 659), cancers (162, 196, 197, 198).
- They cross ICD-9 chapters, for example diabetic kidney disease with kidney failure. Some large groups are mixed, such as 428, 427, 496, 511.

**What this does not show:** whether a model gains. Many cells were tested, so single passes may be luck. The unexplained part was calculated on the same rows, so several values for a cell itself are negative. Each deal used one split, so deals spread more than the averages they are compared with.
**Ideas this raises:** give the groups to naive Bayes; use smooth places instead of groups.

## similarity_of_diagnosis_codes__by_the_patients_own_values_and_by_which_facts_of_the_average_patient_carry_it

**Script:** explorations/similarity_of_diagnosis_codes__by_the_patients_own_values_and_by_which_facts_of_the_average_patient_carry_it.py
**Researcher was in:** FOCUS
**Motivated by:** the two questions model with scales, `pca_then_logistic_regressions_for_returning_and_for_early_return__corrections_by_destination_administrative_products_and_components_of_diagnosis_codes_by_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`. A code's average patient resembles the patient himself, so the scales might only replace missing corrections of the patient's own columns.
**Question:** is this knowledge about illnesses, or a detour to the patient's own values? Which facts carry it?
**What was done:** two questions model with fixed typical settings, 5 folds. The patient's own place on the same PCA axes was added by destination, with and without the diagnoses. Profiles were then made from one family of columns, or from all but that family. Rule fixed before: it is about illnesses if the diagnoses still gain on all folds, and at least half as much, once the patient's own place is there.
**What we saw** (gain in ROC-AUC of `<30`, times 10,000):

| Added by destination | Average | Folds |
|---|---|---|
| Diagnoses | 25.0 | 5.9, 17.6, 31.3, 26.6, 43.4 |
| Patient's own place | 8.9 | 0.8, 8.9, 13.5, 12.5, 8.6 |
| Both | 29.5 | 6.0, 23.1, 42.6, 29.6, 46.3 |
| Diagnoses, once the patient's place is there | 20.6 | 5.2, 14.2, 29.0, 17.1, 37.7 |
| The same, patient's place with a weaker penalty | 18.0 | 5.0, 9.8, 28.0, 12.4, 34.6 |

- The rule is met: it is knowledge about illnesses.

| Profile from one family only | Gain | All but that family |
|---|---|---|
| Care during the stay | 20.1 | 20.9 |
| Where discharged to | 18.9 | 23.3 |
| Medical specialty | 17.4 | 23.0 |
| Earlier visits and number of diagnoses | 12.8 | 25.2 |
| Payer and weight recorded | 8.0 | 26.5 |
| Age, sex and race | 6.8 | 25.2 |
| How admitted | 4.3 | 26.1 |

- No family is indispensable.
- Axis 1 runs from obstetrics, young and planned stays (648, 715, 722) to serious illness of old age (507, 482, 38, 434). Axis 2 runs from diabetic crises and psychiatry without procedures (250.13, 250.11, 296, 295) to planned operations (715, 722, 440, 153).

**What this does not show:** settings came from earlier outer folds. The axes are those of the first fold. "All but" profiles still contain related columns.
**Ideas this raises:** the patient's own place by destination also helps whether (ROC-AUC of NO +0.0009, or +0.0016 with a weaker penalty).

## similar_diagnosis_codes_after_a_transfer__by_codes_whose_outcomes_there_were_hidden_and_by_who_gains_in_the_best_model

**Script:** explorations/similar_diagnosis_codes_after_a_transfer__by_codes_whose_outcomes_there_were_hidden_and_by_who_gains_in_the_best_model.py
**Researcher was in:** FOCUS
**Motivated by:** the joined model `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, where patients sent to another hospital, 2% of all, gained far more than others. One known strong code there (V57, 81 patients) could have explained everything.
**Question:** do codes really borrow from each other, and is the gain general?
**What was done:**
- First diagnoses were split into 5 parts. All training patients with those codes at a destination were removed, and exactly those codes predicted there. The scales use no outcomes, so hidden patients still count in the profiles.
- Second part: saved predictions of the best model and of the new one.
- Rule fixed before: codes borrow if the scales save log loss of when on average and on at least 4 of 5 folds, and more than swapped codes do.

**What we saw** (`<30` against `>30` among returning patients):

| | ROC-AUC without scales | Gain by scales | Gain by swapped codes |
|---|---|---|---|
| Another hospital, outcomes seen | 0.724 | +0.058 | +0.019 |
| Another hospital, **outcomes hidden** | 0.680 | **+0.078** (all folds, 0.061 to 0.087) | -0.004 |
| All destinations but home, seen | 0.641 | +0.0062 | -0.0013 |
| All destinations but home, **hidden** | 0.631 | **+0.0045** (all folds) | -0.0050 |

- The rule is met in both cases; log loss is saved on all 5 folds.
- 59% of the log loss saved in the best model comes from patients sent to another hospital, 19% from V57 there.
- The gain in ROC-AUC of `<30` holds on every fold without V57 (+0.0016) and without all patients sent to another hospital (+0.0011).
- **Early returns after such a transfer:** V57 rehabilitation (observed 0.65; the model said 0.31, now 0.39) and 296 mood disorders (0.67; 0.28, now 0.36). **Rarer:** heart disease 414 (0.083; 0.118, now 0.101) and 410 (0.064; 0.110, now 0.097).

**What this does not show:** about 180 returning patients per fold at another hospital. Second and third diagnoses were not hidden. We cannot see whether these returns were planned.
**Ideas this raises:** predictions for V57 and 296 after a transfer are still far too low.

## directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum

**Script:** explorations/directions_of_weighted_rbf_kernel__by_curvedness_and_signal_along_the_spectrum.py
**Question:** Is the signal about each class, above all the part a linear model misses, in a few leading kernel directions or spread over many small ones? Are the leading directions curved? How does this depend on the width, and how does ordinary PCA compare?
**What was done:** The same 20,000 random training rows per fold as the earlier kernel experiments, measured on validation patients, average of 5 folds. RBF kernel on columns multiplied by the square root of their ridge weights, with widths 0.125, 0.5, 2 and 8 times the median squared distance. The first 2,000 directions were calculated one by one, and everything after them as one block, from the complete kernel ridge solution. "Curved" means not explained by a regression on the columns. (Researcher was in BROAD. Lectures 6 and 8.)
**What we saw:**
- The leading directions are mostly copies of the columns. At width 0.5 the columns explain 90% of directions 1-2, 84% of 21-50, 54% of 101-200, 32% of 201-500 and 3% of 1001-2000. With one column per number value, they explain 96-97% of the first 20.
- The first directions have a meaning: number of inpatient visits; emergency against referral admission; sent home against more diagnoses and longer stays.
- The part ridge misses is spread out. At width 0.5 its squared correlation with `>30` is 0.0009 in directions 1-2, 0.0028 in 11-20, 0.0018 in 101-200, 0.0024 in 201-500 and 0.0009 in 501-1000. For `<30` it is at most 0.0002 in the first 20 and 0.0007 in both 21-50 and 501-1000.
- For ordinary PCA of the same columns this leftover is almost zero in every part (at most 0.0005).
- Cutting is worse than shrinking. At width 0.5 the best cut without a penalty reaches urgency 0.460 (100 directions), and all directions with penalty 10 reach 0.470. Without a penalty, ROC-AUC of `<30` falls from 0.663 with 100 directions to 0.630 with 2,000.
- A wide kernel becomes ordinary PCA: at width 8 the first three directions correlate at least 0.99 with ordinary components.

**What this does not show:** Settings were fixed, not chosen. At width 8 the last directions are imprecise (relative error about 0.2), but their eigenvalues are tiny. The signal of separate parts does not add up exactly on validation patients.
**Ideas this raises:**
- Train kernel PCA against ordinary PCA on the same rows, with everything chosen inside training.
- Take the single columns out before looking for directions.

(Note: the first version asked for all 20,000 directions, did not fit on the graphics card and was cancelled. The question and motivation did not change.)

## join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2

**Second part of the same test:** `join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_3_and_4_and_5`
**Names used here:**
- "A" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- "B" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- "C" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`

**Script:** explorations/join_of_three_models_told_which_diagnosis_codes_are_alike__by_what_it_keeps_on_ways_of_recording_never_seen_folds_1_and_2.py, and the same name ending in `_folds_3_and_4_and_5.py`
**Researcher was in:** BROAD
**Motivated by:** C ranks `<30` better than A and B on all folds, but urgency ties. The profiles of the codes use payer, specialty and weight, the columns that define a way of recording, so C could lose its lead exactly there. This came before giving the knowledge to B, because knowledge lost on new ways would not be worth adding.
**Question:** does C keep its lead when all patients with one way of recording are left out of training, and do the columns that define the ways cause any loss?
- Rule 1, written before the run: the knowledge carries over if ROC-AUC of `<30` on new ways is above A's on all 5 folds and at least half of the known gain is kept.
- Rule 2: C is favoured over B if urgency is higher on all 5 folds, or if ROC-AUC of `<30` and log loss are both better on all 5 folds. B is favoured if C's urgency is lower on all 5 folds or the knowledge is lost. Otherwise new ways do not decide.
- Expected: it carries over. That reason is wrong if profiles without the five defining columns gain clearly more on all folds.

**What was done:** 5 folds, all rows. C's parts were trained as in its own experiment, then again without each of 9 ways, keeping joining weights and cut-offs. A second version learned the profiles without payer, specialty, weight, type and source of admission. A and B were read from their saved runs on the same patients. As a check, C's networks, which are also in A, differ from A's saved run by at most 0.0004 in ROC-AUC. Time: 18 minutes on the PC and 23 on the laptop.
**What we saw:**

| C minus | Score | Known ways | Never seen | Never seen, by fold |
|---|---|---|---|---|
| A | ROC-AUC `<30` | +0.0021 | +0.0018 | +0.0013, +0.0005, +0.0017, +0.0026, +0.0032 |
| A | Urgency | +0.0017 | +0.0006 | -0.0035, +0.0019, +0.0011, +0.0009, +0.0026 |
| B | ROC-AUC `<30` | +0.0018 | +0.0015 | +0.0007, +0.0015, +0.0007, +0.0002, +0.0047 |
| B | Urgency | +0.0019 | +0.0013 | +0.0012, +0.0020, +0.0029, -0.0007, +0.0009 |
| B | Log loss | -0.0009 | -0.0006 | -0.0003, -0.0011, -0.0002, +0.0005, -0.0017 |

- **Rule 1 is met:** the gain over A is there on all folds, and 84% of it is kept.
- **Rule 2 does not decide:** against B, urgency and log loss are each better on 4 of 5 folds only.
- C's urgency falls from 0.4910 to 0.4679 (0.4779 with two numbers per way repaired). It loses 0.0232.
- Profiles without the defining columns change nothing: ROC-AUC of `<30` -0.0002 on new ways, and the folds disagree. The reason was not refuted.
- Both told parts gain on new ways on all folds: naive Bayes +0.0017, the two questions model +0.0027.
- C has lower recall of `<30` than B on new ways (-0.016, lower on all folds), because its cut-offs differ.

**What this does not show:** performance in a real new hospital. C contains k-means groups, which differ between machines, and each fold was run on one machine only.
**Ideas this raises:**
- Give the same knowledge to the simpler model B.

## faults_of_the_shared_preprocessing_in_the_two_kernels__by_repairing_visit_counts_and_rare_destinations_one_at_a_time

**Script:** explorations/faults_of_the_shared_preprocessing_in_the_two_kernels__by_repairing_visit_counts_and_rare_destinations_one_at_a_time.py
**Researcher was in:** FOCUS
**Motivated by:** `logistic_regression__all_columns_one_hot_and_scaled_with_one_scale_for_each_family_of_columns__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` and `logistic_regression_for_returning_then_logistic_regression_for_early_return__all_columns_one_hot_numbers_as_logarithms_for_returning_and_as_they_are_for_when__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs` found two faults. A kernel measures distance, so an extreme count makes a patient unlike everybody. Training the whole candidate with repaired kernels only makes sense if a kernel gains.
**Question:** do logarithms of the three visit counts, or a ridge regression that hardly holds back destinations (scale 27 while the weights are learned), improve the kernel for whether, the kernel for when, or their join with naive Bayes?
- Rule written before the run: a kernel suffers from a fault if the log loss of its question falls on all 5 folds with the repair, and by more than with a control (scale 27 for medical specialty).
- A repair is adopted only if, joined with naive Bayes, that log loss also falls on all folds and urgency is not lower on average.
- Expected: logarithms help whether and harm when, destinations gain nothing, and nothing is left in the join.

**What was done:** 5 folds, all rows, each version at 2 widths and 3 penalties. Every version did best at the candidate's own setting. Joins use saved predictions of naive Bayes, with weights learned on the other folds. Time: 14 minutes.
**What we saw** (change in log loss, times 100,000; negative is better):

| Repair | Whether | Whether by fold | When | When by fold |
|---|---|---|---|---|
| Logarithms of visits | -20 | -14, +26, -11, -25, -76 | -22 | -19, -23, -13, -13, -42 |
| Destinations hardly held back | -6 | -11, -10, +8, -8, -9 | -11 | -34, +6, -11, -4, -14 |
| Both | -25 | -22, +16, -2, -32, -84 | -34 | -56, -16, -23, -18, -55 |
| Control | -5 | -8, -4, -6, +2, -10 | -3 | -5, 0, -4, 0, -5 |

- **The kernel for when suffers from the visit counts** by the rule. The kernel for whether does not (4 of 5 folds). This is the opposite of what I expected.
- The gain sits with extreme patients. With 6 or more earlier inpatient visits, logarithms save 19.9 thousandths of log loss per patient for whether and 2.3 for when. With none they change less than 0.1.
- **Destinations are hardly a fault here.** The kernel expects 1.6 of 100 patients who died to return. Freeing destinations gives 1.5, and hospice falls from 14.4 to 13.9 (observed 11.4).
- **Nothing is adopted:**
  - Logarithms for when, joined with naive Bayes: log loss of when -0.0001 (fold 3 practically 0), ROC-AUC of `<30` +0.0002 on all folds, urgency -0.0001 on average. That misses the rule by a hair.
  - Logarithms for whether, joined: log loss of whether +0.00005 and urgency -0.0009.
  - Both repairs in both kernels, joined: urgency -0.0005.

**What this does not show:** the best setting was picked on the scored folds, equally for all versions. The joins are not nested.
**Ideas this raises:** none worth a test.

## candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101

**Second part of the same test:** `candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_102`
**Names used here:**
- "B" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- "B told" is `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`
- "C" is `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`

**Script:** explorations/candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101.py, and the same name ending in `_seed_102.py`
**Researcher was in:** BROAD
**Motivated by:** B told ranks `<30` better than B on all usual folds but failed its rule by 0.00015 urgency, far less than the differences between folds. C beats B in urgency on 4 of 5 folds only. New folds with unchanged models can decide this. A join of four parts would be one more variant on the same folds.
**Question:** is C better than B in urgency, and does B told keep its better ranking without losing urgency? Rules written before the run, for the 10 new folds together:
1. C is proposed if its urgency beats B on at least 8 of 10 folds and the interval, with patients drawn again, lies above 0 for both seeds.
2. If not, B told is proposed if its ROC-AUC of `<30` beats B on all 10 folds and its average urgency is not lower.
3. If neither, B stays.
- Learned joining weights are needed only if they win at least 8 of 10 folds in urgency.

**What was done:** patients dealt into 5 new folds twice (seeds 101 and 102, the same folds used for B before). All parts trained with unchanged settings, and 500 draws of patients. Time: 17 minutes on each machine.
**What we saw:**

| Model | Urgency, seeds 101 and 102 | ROC-AUC `<30`, seeds 101 and 102 |
|---|---|---|
| B | 0.4891, 0.4887 | 0.6924, 0.6929 |
| B told | 0.4896, 0.4893 | 0.6939, 0.6940 |
| C | 0.4904, 0.4897 | 0.6944, 0.6948 |
| B, plain average | 0.4892, 0.4885 | 0.6925, 0.6930 |
| B told, plain average | 0.4891, 0.4905 | 0.6938, 0.6941 |
| C, plain average | 0.4896, 0.4900 | 0.6940, 0.6949 |

| Difference | Urgency | Folds higher | 95% intervals, seeds 101 and 102 | ROC-AUC `<30` | Folds higher |
|---|---|---|---|---|---|
| C minus B | +0.0011 | 8 of 10 | -0.0005 to +0.0034; -0.0006 to +0.0032 | +0.0019 | 9 of 10 |
| B told minus B | +0.0005 | 5 of 10 | -0.0010 to +0.0019; -0.0008 to +0.0021 | +0.0013 | 10 of 10 |
| C minus B told | +0.0006 | 6 of 10 | -0.0009 to +0.0029; -0.0012 to +0.0027 | +0.0006 | 7 of 10 |

- **Rule 1 fails:** C wins 8 folds, but both intervals contain 0.
- **Rule 2 is met: B told is proposed.** Its log loss is also lower than B's on all 10 folds (-0.0006).
- **Learned weights are not needed for B or B told:** they win 6 and 4 of 10 folds. The plain average costs 0.0002 log loss.
- For C the average is worse in ROC-AUC of NO on all 10 folds (-0.0014), because the two questions model gets a third of the weight there instead of 0.02 for whether.

**What this does not show:**
- This was a second look at B told after a narrow failure, on the same patients. It reduces the luck of the folds, not of designs chosen on these patients.
- The urgency condition of rule 2 was met by 0.0005. Test 5 later showed that k-means groups on another machine move the average urgency by about 0.001, so this condition could have failed on other machines. The ranking gain is firmer.

**Ideas this raises:** none beyond those of the experiment.

## naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_1_and_2

**Second part of the same test:** `naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_3_and_4_and_5`
**Names used here:** "B", "B told" and "C" are the same three models as in `candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101`.
**Script:** explorations/naive_bayes_and_kernels_told_which_diagnosis_codes_are_alike__by_what_they_keep_on_ways_of_recording_never_seen_folds_1_and_2.py, and the same name ending in `_folds_3_and_4_and_5.py`
**Researcher was in:** FOCUS
**Motivated by:** `candidates_for_the_final_model_told_which_diagnosis_codes_are_alike__by_new_folds_and_patients_drawn_again_seed_101` and its second part propose B told, which was never tried on new ways of recording. In C a linear model carried most of the knowledge there; here a kernel does, and kernels suffer most on new ways. This could still overturn the proposal.
**Question:** does B told keep its gain when all patients with one way of recording are left out of training? Rules written before the run:
1. The proposal is withdrawn in favour of B if its urgency on new ways is lower on all 5 folds, or if less than a quarter of the known gain in ROC-AUC of `<30` is left.
2. It is withdrawn in favour of C if C has the higher urgency on all 5 folds.
3. Otherwise it stands. The plain average may replace learned weights unless it is worse on all 5 folds.

**What was done:** the same procedure, patients and 9 ways as for B and C, which were read from their saved runs.
- **The test was run twice, with an unchanged script.** In the first run, naive Bayes with groups differed from the same model in C's run by up to 0.0022 ROC-AUC. In every fold the two runs had been on different machines.
- I repeated the run with the machines swapped. The difference became exactly 0 on all folds, so the machine was the cause.
- `results/` holds the second run, which matches C's machines. The first run was checked but is not kept there, because a rerun replaces the results file.

**What we saw:**

| On new ways | First run | Second run | Second run by fold |
|---|---|---|---|
| Urgency of B told | 0.4662 | 0.4654 | 0.4676, 0.4670, 0.4621, 0.4630, 0.4675 |
| Urgency minus B | -0.0004 | -0.0012 | -0.0058, -0.0013, +0.0029, -0.0021, +0.0005 |
| Urgency minus C | -0.0016 | -0.0024 | -0.0070, -0.0033, 0.0000, -0.0014, -0.0004 |
| ROC-AUC `<30` minus B | +0.0014 | +0.0019 | +0.0015, +0.0011, +0.0010, +0.0036, +0.0025 |
| The same on known ways | +0.0012 | +0.0015 | +0.0007, +0.0006, +0.0013, +0.0026, +0.0023 |
| Plain average minus learned weights, urgency | +0.0010 | +0.0005 | +0.0005, +0.0015, +0.0009, +0.0009, -0.0013 |

- **The proposal stands in both runs.** The whole gain in ranking `<30` is kept. Urgency is above B on 3 folds in the first run and 2 in the second. C is not above it on all folds: 4 of 5 in the first run, and 4 with one practically equal in the second.
- **It is a weak pass:** in urgency, B told is the lowest of the three on average on new ways. With the level of each way repaired it is above B on all folds in the second run (+0.0010).
- **k-means groups depend on the machine.** The kernels alone, which use the PCA places but no groups, change by less than 0.00001 in ROC-AUC between the runs. So the groups change, not the PCA. Between the runs, urgency of B told on new ways moved by -0.0024, -0.0027, +0.0011, -0.0022 and +0.0022.

**What this does not show:** performance in a real new hospital. Two machines are only two samples of how much the groups can vary.
**Ideas this raises:**
- Measure B told with several k-means starts, or tell only the kernel for when.

## urgency_score__by_added_knowledge_of_whether_and_when_patients_return

**Script:** explorations/urgency_score__by_added_knowledge_of_whether_and_when_patients_return.py
**Researcher was in:** BROAD
**Motivated by:** `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` ranks `<30` better on all folds and urgency does not move. Before another model is built, we should know what our measure and rule can show.
**Question:** (1) Is the best model's urgency what its probabilities allow? (2) How does urgency rise with ROC-AUC of whether (returning against NO) and when (`<30` against `>30`)? (3) How large must a true gain be to pass the rule in 50% and 80% of repetitions? (4) Which question pays more?
- Rule written before the run: use the curve only if real average urgency and both real ROC-AUCs lie inside the central 95% of the repetitions without added knowledge.
- Expected: agreement; a gain of 0.001 ROC-AUC is worth less than 0.001 urgency and passes in fewer than 1 in 5; whether pays more per 0.01 ROC-AUC.

**What was done:** saved validation predictions of `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, all rows. Cut-offs were chosen again each time, on the other 4 folds.
- **Spread (the inventor's way):** log-odds are multiplied, class shares are kept, and classes are drawn from the new chances.
- **Evidence (added by me):** each patient gets a random piece of evidence that is right on average, and Bayes' rule adds it to the log-odds. Classes and shares stay untouched, so both models are scored on the same patients. This allows paired tests of our rule.
- 200 repetitions with classes drawn from the model, 60 with the real classes.
- The first run had a mistake in the "best possible rule" (its steps were too large and it never settled). I corrected that part and ran the script again; all numbers here are from the second run.

**What we saw:**

*The simulation agrees on average.*

| Average | Real | Simulated | Central 95% |
|---|---|---|---|
| Urgency | 0.4891 | 0.4859 | 0.4822 to 0.4904 |
| ROC-AUC whether | 0.7192 | 0.7174 | 0.7142 to 0.7202 |
| ROC-AUC when | 0.6365 | 0.6391 | 0.6331 to 0.6447 |
| ROC-AUC `<30` | 0.6923 | 0.6959 | 0.6911 to 0.7007 |

- The probabilities are right on average: expected and real share returning are 0.461 and 0.461; early among the returning, 0.243 and 0.243. In tenths of patients the largest error is 0.011 for whether and 0.023 for when.
- **It does not agree fold by fold.** Fold 1 really scores 0.5015; the simulation gives 0.484 with a spread of 0.004. Real folds differ more than independent drawn classes do.

*The final class choice is close to the best possible.*
- The best rule under these probabilities expects 0.4864; the best pair of factors on a coarse grid expects 0.4859.
- That rule, learned from the probabilities of the other folds, scores 0.5006, 0.4921, 0.4811, 0.4837, 0.4874 on real classes. As published: 0.5006, 0.4931, 0.4809, 0.4840, 0.4872.

*The curve (evidence, drawn classes).* Each cell gives the ROC-AUC gain, then the urgency gain, then the share that passes the rule.

| Strength | Only whether | Only when | Both (whether / when) |
|---|---|---|---|
| 0.05 | +0.0004, +0.0003, 13% | +0.0007, +0.0003, 11% | +0.0004 / +0.0007, +0.0006, 15% |
| 0.10 | +0.0016, +0.0010, 24% | +0.0028, +0.0011, 24% | +0.0016 / +0.0028, +0.0019, 41% |
| 0.15 | +0.0035, +0.0021, 61% | +0.0062, +0.0021, 39% | +0.0035 / +0.0062, +0.0041, 76% |
| 0.20 | +0.0061, +0.0036, 83% | +0.0108, +0.0036, 71% | +0.0061 / +0.0108, +0.0073, 98% |
| 0.25 | +0.0095, +0.0055, 98% | +0.0163, +0.0055, 89% | +0.0095 / +0.0163, +0.0111, 99.5% |
| 0.50 | +0.0343, +0.0200, 100% | +0.0546, +0.0190, 100% | +0.0343 / +0.0546, +0.0393, 100% |
| 1.00 | +0.1039, +0.0623, 100% | +0.1480, +0.0548, 100% | +0.1039 / +0.1480, +0.1202, 100% |
| perfect | +0.283, +0.250 | +0.362, +0.204 | urgency 1 |

- **Both ways of adding knowledge give the same curve.** Spreading whether by 0.01 ROC-AUC lifts urgency from 0.4859 to 0.4912; spreading when by 0.01 lifts it to 0.4896.
- Needed to pass the rule:

| Knowledge added | 50% of the time | 80% of the time |
|---|---|---|
| Only whether, ROC-AUC (urgency) | +0.0029 (+0.0018) | +0.0058 (+0.0034) |
| Only when, ROC-AUC (urgency) | +0.0078 (+0.0026) | +0.0136 (+0.0046) |
| Both, ROC-AUC of `<30` (urgency) | +0.0025 (+0.0025) | +0.0049 (+0.0047) |

- With the real classes the needs for both are similar: urgency +0.0029 and +0.0055.
- **Whether pays more per point of ROC-AUC, but not in every currency.** At strength 0.25 each question brings 0.0055 urgency. Whether improves log loss by 0.0066 for that, when by only 0.0025. So per unit of log loss, when pays more.
- ROC-AUC of `<30` and log loss see small gains much earlier: for both questions at strength 0.10 they pass in 89% and 99.5%, urgency in 41%.

**What this does not show:**
- What follows holds only if the probabilities are right. It does not say whether the columns contain more information.
- Drawn classes are independent, while visits of one patient are not. The chance movement between folds is therefore too small.

**Ideas this raises:**
- Judge small steps by log loss or ROC-AUC, and keep urgency for the final decision.
- Do not search for other final class rules for this model.

## models_already_trained__by_whether_added_knowledge_predicts_their_urgency

**Script:** explorations/models_already_trained__by_whether_added_knowledge_predicts_their_urgency.py
**Researcher was in:** FOCUS
**Motivated by:** `urgency_score__by_added_knowledge_of_whether_and_when_patients_return` gives a smooth curve from evenly spread artificial evidence. Real models gain knowledge about some patients and not others, so the curve had to be checked on them before using it.
**Question:** (1) If a weaker saved model gets evidence until both its ROC-AUCs equal the best model's, does its urgency equal the best model's real urgency? (2) How large is a gap between real models before one is higher on all 5 folds, and does a gap seen on 4 folds return on the fifth?
- Rule written before the run: the curve holds if real gaps against predicted gaps have a slope of 0.75 to 1.25 and the average error is below 0.002.

**What was done:** 74 different saved models trained on all rows whose scores are chances (the best model and 73 others). Models sharing the same probabilities were kept once. Both chances were rescaled with one slope and one level learned on the other folds. Cut-offs were chosen again. 10 draws of evidence per model.

**What we saw:**
- **The curve holds by the rule.** Slope 1.03, correlation 0.99, average error 0.0018 against an average real gap of 0.0122. One very weak model (gap 0.091) supports this line strongly. For the 48 models with a predicted gap below 0.012 the slope is 1.12, the correlation 0.88 and the error 0.0018.
- **Real gaps are 0.0018 larger than predicted on average.** The next exploration examines this.
- Real pairs of models:

| Average urgency gap | Pairs | Higher on all 5 folds | Same sign on the left-out fold |
|---|---|---|---|
| 0 to 0.0005 | 135 | 0% | 53% |
| 0.001 to 0.0015 | 118 | 8% | 60% |
| 0.002 to 0.003 | 201 | 25% | 76% |
| 0.003 to 0.004 | 213 | 50% | 84% |
| 0.004 to 0.005 | 206 | 70% | 90% |
| 0.005 to 0.0075 | 446 | 87% | 93% |
| 0.01 to 0.02 | 552 | 96% | 96% |

- In the last column, pairs are grouped by the size of the gap on the other 4 folds.
- **A straight line through the real models misleads.** It gives 0.0031 urgency per 0.01 of whether and 0.0053 per 0.01 of when, the opposite of the curve. The two ROC-AUCs are correlated 0.80 across models, so the line cannot separate them. The next exploration can.

**What this does not show:** the pairs share models and patients, so they are not independent. They are grouped by the observed gap, not the true one. The best model was picked partly for its score.

**Ideas this raises:**
- For a new model, state in advance the ROC-AUC gains it needs, read from the curve.

## rule_of_all_five_folds__by_how_often_it_sees_true_gains_between_models_that_differ_like_real_ones

**Script:** explorations/rule_of_all_five_folds__by_how_often_it_sees_true_gains_between_models_that_differ_like_real_ones.py
**Researcher was in:** FOCUS
**Motivated by:** three things left open by `models_already_trained__by_whether_added_knowledge_predicts_their_urgency`. Real close pairs differ more from fold to fold than models that only gain evidence. Real gaps are 0.0018 larger than predicted. The straight line contradicts the curve about which question pays more.
**Question:** (1) How often does the rule see a true gain, and how often does one of two equal models pass? (2) Why did the told model not gain urgency? (3) If a weaker model takes over only the best model's answer to whether, or only to when, which closes more of the gap? (4) Where do the extra 0.0018 come from?
- Expected: (1) a true gain of 0.001 passes in fewer than 1 in 5, equal models in about 1 in 16 counting both directions, and 80% needs about 0.005. (2) The expected gain is smaller than chance. (3) Whether closes more. (4) No expectation.

**What was done:** two artificial models each get their own evidence, so that their log-odds differ as much as those of a real pair, and one truly knows more (200 repetitions).
- The told-model pair: the best model against the told model named in the first entry.
- The three-model pair: the best model against `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
- Parts 2 to 4 use the real classes. Part 3 uses the models of the previous exploration and no evidence.

**What we saw:**

*1. The rule.*

| Told-model pair, true urgency gain | Urgency passes | ROC-AUC `<30` passes | Log loss passes |
|---|---|---|---|
| none | 5.5% (other direction 9%) | 4.5% (1.5%) | 2% (4%) |
| +0.0004 | 10% | 22% | 73% |
| +0.0011 | 23% | 65% | 99.5% |
| +0.0019 | 39% | 89% | 100% |
| +0.0030 | 59% | 96% | 100% |
| +0.0043 | 78% | 99% | 100% |
| +0.0057 | 91% | 100% | 100% |

| Needed urgency gain | 50% | 80% |
|---|---|---|
| Told-model pair | 0.0025 | 0.0045 |
| Three-model pair | 0.0027 | 0.0046 |

- **The motivation was partly wrong.** Realistic disagreement hardly changes the needed gain (first exploration: 0.0025 and 0.0047).
- For the three-model pair, equal models pass in 3% and 3.5%. So between two equal models one "wins" in about 6.5% to 14.5% of cases. The expected 1 in 16 fits this pair but is too low for the told-model pair.
- A true gain of about 0.001 passes in 23% and 17.5%, close to the expected 1 in 5.
- The simulated pairs disagree somewhat more than the real ones: 4.5% of patients change class against 3.6% in reality, and 10.6% against 7.2%.

*2. The told model.*

| Gain of the told model | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| ROC-AUC whether | +0.0002 | +0.0005 | -0.0001 | +0.0001 | -0.0000 | +0.0005 |
| ROC-AUC when | +0.0022 | +0.0008 | +0.0022 | +0.0018 | +0.0040 | +0.0023 |
| Urgency, cut-offs chosen again | -0.0000 | -0.0005 | -0.0007 | +0.0000 | +0.0002 | +0.0008 |
| Urgency, same fixed cut-offs | -0.0002 | -0.0012 | +0.0000 | -0.0013 | +0.0007 | +0.0006 |
| Urgency, average over 49 nearby pairs of cut-offs | +0.0010 | +0.0006 | +0.0008 | +0.0013 | +0.0011 | +0.0010 |

- **Too small a gain: supported.** When ranks 0.0022 better, which the curve values at under 0.001 urgency. The average difference between such models moves by 0.0011 through chance alone. Evidence giving the same ROC-AUCs on the real classes changes urgency by -0.0002, so no visible gain was to be expected.
- **Newly chosen cut-offs hide it: rejected.** With one common pair of cut-offs there is no gain either.
- **It ranks better only far from the cut-off: not supported.** With 20% of patients called `<30`, near the 19% to 21% really used, F2 of `<30` rises by 0.0029 on average (4 of 5 folds). The gains at other shares jump about without a pattern.
- **A small gain appears once cut-offs are averaged,** on all 5 folds. At any single pair of cut-offs, the luck of the few patients next to the border is as large as the gain. I did not measure how often equal models would show the same on all 5 folds, so this is a sign, not proof.

*3. Which question.* For the 62 models that are 0.005 to 0.04 behind (average 0.0126):

| Taken over from the best model | Average gap closed | Average ROC-AUC behind | Urgency per 0.01 ROC-AUC |
|---|---|---|---|
| Whether | 0.0081 | 0.0139 | 0.0058 |
| When | 0.0045 | 0.0114 | 0.0039 |

- Whether closes more in 56 of the 62 models. This agrees with the curve, uses real models only, and settles the contradiction with the straight line.

*4. The extra 0.0018: unexplained.*
- **Evenly spread evidence: rejected as a general reason.** Evidence for one patient in five predicts about the same gap. For the logistic regression with chosen cut-offs it is 0.0129, against 0.0139 when spread evenly and 0.0147 in reality. It helps for one of two groups of networks (0.0050 against 0.0033; real 0.0069), hardly for the other.
- **The best model scoring above its own promise: rejected.** It does (+0.0034), but the logistic regression does so more (+0.0059).
- Every gap is measured against the same best model, so one lucky offset of that model would shift all of them together. The size would fit, but I did not test this.

**What this does not show:** the artificial advantage is spread over all patients and both questions. The chance figures assume independent visits.

**Ideas this raises:**
- For small steps, compare urgency averaged over nearby cut-offs, after checking how often equal models pass that.
- Aim new work at whether if the goal is urgency, unless a gain in when is much easier to get.

## naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is

**Script:** explorations/naive_bayes_and_kernels_by_question__by_whether_the_better_of_the_two_changes_with_how_familiar_a_patient_is.py

**Researcher was in:** BROAD

**Motivated by:** `kernel_ridge_and_product_models__by_who_is_ranked_better_and_what_errors_are_left`: a narrow kernel collapsed for patients with 4 or more earlier visits, who resemble few others. `two_models_joined_by_question__by_what_they_lose_on_ways_of_recording_never_seen_against_the_join_of_three`: on ways never seen the kernels lose more than naive Bayes. The present kernels are wide, so this may be gone. Looking first is cheaper than training a new join, because without a changing balance no such join can gain.

**Question:** Does the best balance move towards naive Bayes for patients unfamiliar to the kernels, and towards the kernels for patients whose pairs were seldom counted?
- Rule written before the run: go on only if, for whether or for when, on usual folds or on ways never seen, all three hold:
  - letting the balance depend on a familiarity lowers the log loss on all 5 folds, against a join that knows the familiarity but keeps one balance;
  - it does so by more than with the familiarity shuffled between patients;
  - the balance moves in the expected direction.
- Expected: nothing on usual folds, perhaps a small movement on ways never seen.

**What was done:** all rows, 5 folds, 23 minutes on the PC.
- Both models of the candidate were trained on the training folds, and again without each way of recording. All scores are for validation patients.
- Familiarity to a kernel is the logarithm of the average similarity to its training patients. Familiarity to naive Bayes is the average log(1 + training rows behind a pair), with pairs counted by the size of their weight.
- The joins were learned on the validation predictions of the other four folds. Controls: shuffled familiarity, and the number of earlier inpatient visits.
- Planted check: outcomes were drawn from a model in which the kernel's share runs from 0.25 to 0.75 with familiarity.
- Check on the models: the plain average of the two correlates 0.9995 to 0.9997 with the saved scores of the candidate.

**What we saw:**

*Usual folds, whether*

| Balance depends on | Log loss lower by | Folds (in 0.00001) | Kernel share: unfamiliar, average, familiar |
|---|---|---|---|
| Similarity to training patients | 0.000111 | 2.5, 21.5, 11.8, 8.2, 11.3 | 0.44, 0.55, 0.65 |
| The same, shuffled | 0.000027 | 11.8, -4.7, -2.8, -0.8, 10.0 | 0.63, 0.53, 0.43 |
| Rows behind the pairs | 0.000061 | 17.2, 9.2, -11.0, 1.6, 13.5 | 0.46, 0.54, 0.61 |
| Both familiarities | 0.000104 | 9.0, 20.5, 0.4, 6.8, 15.3 | 0.42, 0.55, 0.67 |
| Earlier inpatient visits | 0.000051 | 12.3, 11.6, -1.8, -5.0, 8.4 | 0.59, 0.53, 0.47 (few, average, many visits) |

- **The rule is met only here**, by similarity to the training patients. The share moves in the expected direction inside each of the 5 folds.
- In the fifth of patients least similar to others, the kernel is worse by 0.0049 log loss (worse on all folds). In the most similar fifth it is better by 0.0043 (4 of 5 folds).
- Rows behind the pairs moves the balance the opposite way from what was expected. Patients whose pairs are rare need *more* naive Bayes, not less.
- **The collapse is smaller but not gone.** For 4 or more earlier inpatient visits (3,275 patients), the kernel's ROC-AUC for whether is lower by 0.022, on all folds (-0.004, -0.039, -0.020, -0.029, -0.018).

*Usual folds, when*
- Nothing gains on all folds: similarity -0.000015, rows behind the pairs -0.000009. The share even moves the wrong way (0.59 unfamiliar, 0.43 familiar), and the folds disagree.

*Ways never seen*
- For whether, the kernel's share for an average patient falls from 0.55 to 0.33. The kernel is worse in all five fifths of similarity (by 0.0045 to 0.0092 log loss).
- Letting the balance follow similarity gives +0.000015 for whether and +0.000040 for when; folds disagree.
- For when, earlier inpatient visits gain more (+0.000079, 4 of 5 folds) than either familiarity.
- **The kernel's familiarity hardly notices a new way:** it falls by only 0.05 spreads. That of naive Bayes falls by 0.61 spreads.
- Learned on usual folds and used on new ways, the similarity balance is worse for whether (-0.000082, worse on 4 of 5 folds) and +0.000062 for when (4 of 5 folds).

*Urgency, cut-offs from the other folds*

| Join | Usual folds | Ways never seen |
|---|---|---|
| Plain average | 0.4897 | 0.4709 |
| Knows similarity, one balance | 0.4896 | 0.4710 |
| Balance follows similarity | 0.4895 | 0.4709 |
| Balance follows both familiarities | 0.4882 | 0.4713 |

*Planted check*
- Even a balance that really runs from 0.25 to 0.75 lowers log loss for whether by only 0.00012 (similarity, 4 of 5 folds) to 0.00021 (rows behind the pairs, all folds).
- For when, the planted change was not found reliably (+0.000000 and +0.000060; folds disagree).

**What this does not show:**
- For when, the look is too weak to exclude a real change. It shows only that such a change would be worth almost nothing.
- The joins on ways never seen were learned from the same kinds of new ways in other folds, which is kinder than a truly new way.
- Seven versions were compared for each question, so one passing by luck is possible. The next experiment tests it honestly.
- The spread between two shufflings of the same familiarity reaches 0.00006 to 0.0001 log loss (for when, -0.000034 and +0.000061 on almost the same patients). Differences of that size for when mean nothing.

**Ideas this raises:**
- Learn the similarity balance for whether inside the training folds (tested next).
- On a new way, shift the whole balance towards naive Bayes. The urgencies above suggest no gain.

## combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients

**Script:** `explorations/combinations_a_kernel_learned__by_pca_of_the_effect_and_strength_of_each_column_in_two_halves_of_patients.py`

**Question:** If PCA is given the effect or the strength of each column instead of the patients, do the combinations form a few real themes? Fixed before running:
- "A few" means the first 5 components hold at least half of the variation two kernels agree on.
- A theme "matches" if its scores for the same new patients correlate by at least 0.8 with those of one theme found with the other kernel.
- Themes are real only if the kernels agree on clearly more than two kernels trained on simulated additive classes.

**The two tables:** The RBF kernel is a product over the original columns, so the prediction with column j set to any other value can be calculated exactly.
- **Effect:** the prediction minus the average prediction when column j takes the values of other training patients, minus the same number averaged over training patients with the same value of j.
- **Strength (my improvement):** how strongly column j moves this patient's prediction along the column's usual curve, *whatever value the patient has*. An effect is roughly strength times how unusual the patient's value is, so two patients who need the same weight but have opposite values get opposite effects.

Both are zero in an additive model (for strengths, after subtracting the average). Units are the spread of each class.

**Leakage:** tables of training patients come from kernels trained on 3 inner splits that never saw them. Tables of validation patients come from a kernel trained on all training patients.

**Two limits that apply to all four experiments:**
- Kernel width 1.0 and penalty 3 were fixed. They had won on inner splits in all 5 folds of `ridge_regression_then_kernel_ridge_regression_rbf_kernel__all_columns_one_hot_and_scaled_then_multiplied_by_square_root_of_ridge_weights__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.
- When settings are chosen on inner splits, the tables are not calculated again inside each split. Inner scores are therefore slightly optimistic. They only make the choice and are not reported as results.

**What was done:** Two kernels were trained on separate patients (36,667 and 36,610 rows) and both read on 18,312 new patients. All columns were used. The same was repeated with classes simulated from an additive model. The calculation was checked by brute force for 5 columns: the largest difference was 0.0002, while average effects are 0.017 to 0.099.

**What we saw:**

| | Effects | Strengths |
|---|---|---|
| Variation both kernels agree on, real classes | 0.0282 | 0.0149 |
| The same, simulated additive classes | 0.0026 | 0.0012 |
| Share of agreed variation in the first 1 / 3 / 5 / 10 themes | 26 / 44 / 56 / 76% | 54 / 76 / 92 / 100% |
| First theme found separately: correlation of scores | 0.77 | 0.92 |
| Themes 2 to 5 found separately: correlation | 0.31 to 0.58 | 0.37 to 0.64 |

- The combinations are real: 11 and 13 times the agreement of the simulated classes.
- Both tables pass the rule for "a few". Only the first theme of strengths passes the rule for "matching".
- First theme of effects: earlier inpatient visits (61%) and discharge destination (29%). Second: payer, destination, inpatient visits and admission source.
- First theme of strengths: how much earlier inpatient visits count (63%). Single columns explain it partly, most of all the destination (40%) and the number of diagnoses (29%). In the fifth of patients where the history counts least, 42% are NO; where it counts most, 73%.

**What this does not show:** Whether themes help prediction. Later themes may be real as a set and still swap places between kernels, so failing the matching rule does not mean they are noise. Each kernel had 40% of the rows.

**Ideas this raises:**
- Groups made of effects, and groups made of strengths, each with their own weights.

## groups_of_patients_a_kernel_treats_alike__by_whether_kmeans_finds_real_groups_or_cuts_a_gradual_change

**Script:** `explorations/groups_of_patients_a_kernel_treats_alike__by_whether_kmeans_finds_real_groups_or_cuts_a_gradual_change.py`

**Question:** Do patients form separate groups by what matters for them? Fixed before running, groups are real if:
1. k-means removes at least 0.05 more of the variation than on artificial patients from one normal distribution with the same averages, spreads and correlations;
2. kernels from two separate halves put the same new patients into the same groups (adjusted Rand index of at least 0.5).

**What was done:** k-means with 2, 3, 5, 10 and 20 groups on strengths, effects and look-alike components of 18,312 new patients. Two kernels were trained on separate halves of the others.

**What we saw (strengths):**

| Groups | Variation left, real | Variation left, one normal distribution | Same groups from two kernels | Same groups, another start |
|---|---|---|---|---|
| 2 | 0.775 | 0.789 | 0.63 | 1.00 |
| 3 | 0.712 | 0.732 | 0.26 | 1.00 |
| 5 | 0.628 | 0.664 | 0.23 | 0.90 |
| 10 | 0.529 | 0.591 | 0.29 | 0.63 |
| 20 | 0.453 | 0.532 | 0.27 | 0.64 |

- **No number of groups passes both rules.** With 2 groups the kernels agree, but the groups are hardly tighter than in one cloud. With 10 or 20 they are tighter, but the kernels disagree.
- The first theme has one hump and no gap. Patients per tenth of its range: 449, 831, 1,355, 1,961, 2,405, 2,765, 2,809, 2,582, 1,806, 981.
- Effects pass at no number either: agreement between kernels is 0.15 to 0.29, and the advantage over one normal distribution is at most 0.042.
- The 5 groups by strengths, described. They are useful as a picture, not as real types:

| Share of patients | Who they are | NO / >30 / <30 | What matters for them |
|---|---|---|---|
| 23% | Healthier: 91% home, 14% over 70, 0.1 inpatient visits | 72 / 23 / 5% | An earlier inpatient visit counts 1.4 to 1.5 times as much as usual (NO, >30) |
| 22% | Old and transferred: 78% over 70, 49% to a nursing facility | 50 / 36 / 14% | Earlier inpatient visits count 0.6 to 0.7 times |
| 8% | Frequent visitors: 3.6 inpatient visits | 26 / 49 / 25% | One more inpatient visit counts 0.6 to 0.7 times (NO, >30); emergency visits 0.3 to 0.4 times |
| 25% | Mostly home, average history | 49 / 40 / 11% | Number of medications counts 1.5 to 1.8 times |
| 21% | Mixed, many medications | 56 / 34 / 10% | Number of diagnoses counts 1.7 to 2 times for NO and >30; medications hardly count |

**What this does not show:** That no groups exist for any other method or table. At 10 and 20 groups, look-alikes also beat one normal distribution by 0.06 to 0.08, so passing rule 1 there says little.

**Ideas this raises:**
- Use the themes gradually rather than as groups. This was already tested in `ridge_then_rbf_kernel_then_pca_of_strengths_of_columns_then_ridge_regression__number_levels_plus_strength_themes_and_their_products_with_components_of_columns__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`.

## themes_of_what_a_kernel_says_about_patients__by_what_they_add_to_the_best_joined_models_and_to_naive_bayes

**Script:** `explorations/themes_of_what_a_kernel_says_about_patients__by_what_they_add_to_the_best_joined_models_and_to_naive_bayes.py`

**Question:** Do the best joined models gain from the themes of effects? A useful gain was fixed beforehand as higher ROC-AUC of <30 *and* lower log loss on all 5 folds. Expected: no gain.

**What was done:** Saved validation predictions of all rows were joined by logistic regression for whether and for when. Weights and cut-offs were learned on the other four folds.

**What we saw:**

| Change | ROC-AUC NO | >30 | <30 | <30 against >30 | Log loss | Urgency |
|---|---|---|---|---|---|---|
| Join of naive Bayes and kernels, adding the themes model | +0.0002 | +0.0003 | +0.0002 (4 of 5 folds) | +0.0007 (5 of 5) | -0.0001 (4 of 5) | +0.0002, folds disagree |
| The same join told which codes are alike, adding the themes model | +0.0002 | +0.0003 | +0.0001 | +0.0005 (5 of 5) | -0.0001 (4 of 5) | +0.0007 (5 of 5) |
| Kernel alone, adding the themes model | +0.0009 | +0.0015 | +0.0016 (5 of 5) | +0.0034 (5 of 5) | -0.0010 (5 of 5) | +0.0003, folds disagree |
| Naive Bayes with pairs and kernel, adding the themes model | +0.0005 | +0.0008 | +0.0004 (5 of 5) | +0.0014 (5 of 5) | -0.0005 (4 of 5) | +0.0014 (5 of 5) |

- The rule for a useful gain is not met in either join, as expected.
- The kernel alone gains 0.0016 for <30. Once naive Bayes with pairs is there, it gains 0.0004. This fits naive Bayes already having learned how far to trust each pair.

**What this does not show:** What themes of the two kernels by question would add. The +0.0007 urgency is positive on all folds, but below the 0.001 that we do not read as an effect.

**Ideas this raises:** none for the final model.

## class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients

**Script:** explorations/class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients.py
**Words used here:** "never seen" means that each validation patient is predicted by models trained without any patient of that way (9 ways, group "other" left out). Shares are estimated from the way's patients in the training folds with classes hidden, and scored on the validation fold. "(5)" means the value rose on 5 of 5 folds.

**Researcher was in:** BROAD
**Motivated by:** `three_models_joined_by_question__by_what_the_join_and_its_parts_lose_on_ways_of_recording_never_seen`: two numbers per way learned from outcomes win back half of the loss. EM might find them without outcomes, but the classes overlap strongly. If it fails where its assumption holds, a result on real ways means nothing.
**Question:** does EM with fixed class descriptions recover the shares of a place, how many patients does it need, and what does it do when its assumption is false?
- Expected with changed shares: 3,000 patients close at least 80% of the gap, the plain average less than 25%, and 300 patients are too noisy to help.
- Expected with relabelled outcomes: less than 10% of the gap closed.
- Expected with other patients, or real ways that the model knows: EM overshoots and raises log loss.

**What was done:**
- Logistic regression, all columns, C = 0.03. Inside the training folds of each of the 5 folds, it was trained on two thirds. Places were drawn from half of the remaining third and scored on the other half. Validation folds were never touched.
- 10 draws per setting. EM repeats only the M-step for the shares. The likelihood is concave in the shares, so the start does not matter.
- One step means the plain average of the predictions.

**What we saw** (3,000 patients unless stated; log loss gain is times 1000, positive is good):

| Place | Gap closed, plain average | Gap closed, EM | Largest share error of EM | Gain, plain average | Gain, EM | Gain, two numbers from outcomes |
|---|---|---|---|---|---|---|
| Late returns halved | 0.10 | 0.97 | 0.041 | 11.7 | 57.8 (5) | 71.1 |
| Late returns 1.4 times | 0.11 | 1.19 | 0.053 | 8.3 | 24.7 (5) | 41.1 |
| Early returns halved | 0.06 | 1.08 | 0.043 | 1.5 | -32.2 (3) | 18.2 |
| Early returns doubled | 0.06 | 0.77 | 0.053 | 4.4 | 34.7 (5) | 44.6 |
| Nothing changed | - | - | 0.046 | -0.1 | -12.9 (0) | -0.3 |
| Same patients, half of the late returns recorded as NO | -0.00 | -0.07 | 0.202 | -0.2 | -22.7 (0) | 86.0 |
| More patients with earlier inpatient visits | 0.86 | 5.16 | 0.358 | -3.9 | -462 (0) | -0.1 |

- **EM can work, but is weakly determined.** With 300 patients it raises log loss on all folds in every kind of place. With 1,000 it helps clearly on all folds only when early returns are doubled.
- **One step is too timid.** It closes 6 to 11% of the gap, because classes that overlap this much pull the average back to the old shares.
- **Changed outcomes are invisible to EM**, as expected.
- **Different patients mislead it.** With more patients who had earlier visits, real shares were 0.472/0.391/0.136 (NO, `>30`, `<30`) and the untouched model already predicted 0.483/0.383/0.134. EM said 0.146/0.374/0.480.
- **Real ways that the model knows:** the model's average is off by at most 0.04 per class in eight of nine ways (not `payer filled, source empty`). EM still gives absurd shares in most, such as 0.000/1.000/0.000 for `weight recorded` and 0.020/0.980/0.000 for `P--O-`. It raises log loss on every fold in all nine.
- **Calibration is good, so it does not explain the failure.** Expected and observed shares in ten groups run from 0.039/0.036 to 0.271/0.259 for `<30`, and from 0.131/0.119 to 0.584/0.558 for `>30`. The largest error is 0.03 for NO, in the lowest tenth (0.208 expected, 0.238 observed).
- **Expectations met** except one: with early returns doubled, EM closed 77%, not 80%.
- **Urgency inside one artificial place falls even with the real shares** (by 0.027 to 0.105 at 3,000 patients). The cut-offs were chosen for the old shares. I did not test this reason, so judge these places by log loss.

**What this does not show:** what happens on a way never seen. The artificial shifts are larger than most real ones.
**Ideas this raises:**
- Even under ideal conditions EM's error of 0.04 to 0.05 is as large as the level errors in several real ways.
- Does EM fail in the same way when the way is new?

## class_shares_of_a_new_way_of_recording_by_em__on_ways_never_seen_against_a_repair_learned_from_outcomes

**Script:** explorations/class_shares_of_a_new_way_of_recording_by_em__on_ways_never_seen_against_a_repair_learned_from_outcomes.py
**Words used here:** "never seen" means that each validation patient is predicted by models trained without any patient of that way (9 ways, group "other" left out). Shares are estimated from the way's patients in the training folds with classes hidden, and scored on the validation fold. "(5)" means the value rose on 5 of 5 folds.

**Researcher was in:** FOCUS
**Motivated by:** `class_shares_of_a_new_place_by_em__on_artificial_places_with_changed_shares_changed_outcomes_or_changed_patients`: EM works when its assumption holds, but takes different patients for different shares. That test did not cover a way never seen, where the level really is wrong.
**Question:** do shares found by EM lower log loss or raise urgency on ways left out of training?
- Expected: no, harm in all nine ways, less without administrative columns.
- Expected worst: `weight recorded`, `P--O-` and `payer and type empty, source filled`. Right direction but too far only in `payer filled, source empty`.
- If a way were only another mix of the same patients, (a) medical columns could not recognise it inside the class NO, and (b) the error of the level would point the same way as the movement of the average prediction away from the old shares.

**What was done:** 5 folds, 9 ways, logistic regression (C = 0.03) with and without administrative columns, compared with one step, the real shares in EM's formula, and two numbers learned from outcomes.
**What we saw:**

| Method | All columns: urgency | Log loss | No administrative columns: urgency | Log loss |
|---|---|---|---|---|
| Way known | 0.4749 | 0.8705 | 0.4653 | 0.8778 |
| Never seen, no adaptation | 0.4505 | 0.8909 | 0.4562 | 0.8865 |
| Plain average (one step) | 0.4368 (0) | 0.9045 | 0.4549 (2) | 0.8881 |
| EM | 0.3868 (0) | 4.5204 | 0.3920 (0) | 1.6039 |
| Real shares in EM's formula | 0.4584 (5) | 0.8832 | 0.4632 (5) | 0.8810 |
| Two numbers from outcomes | 0.4661 (5) | 0.8784 | 0.4652 (5) | 0.8800 |

(In brackets: folds with higher urgency than no adaptation.)

- **EM raises log loss on every fold in all nine ways**, with both models.
- **My guesses about where it fails worst were mostly wrong.** All columns:

| Way | Real shares | Average prediction | EM | Log loss, never seen | Log loss, EM |
|---|---|---|---|---|---|
| `payer and type empty, source filled` | 0.482/0.396/0.122 | 0.441/0.449/0.110 | 0.006/0.994/0.000 | 0.928 | 8.02 |
| `payer and source empty` | 0.491/0.406/0.103 | 0.592/0.295/0.113 | 0.798/0.000/0.202 | 0.922 | 8.00 |
| `P-TO-` | 0.507/0.380/0.113 | 0.589/0.293/0.118 | 0.716/0.000/0.284 | 0.912 | 7.49 |
| `-STO-` | 0.560/0.328/0.112 | 0.577/0.309/0.114 | 0.774/0.000/0.226 | 0.873 | 6.22 |
| `payer filled, source empty` | 0.681/0.210/0.110 | 0.508/0.394/0.098 | 0.270/0.730/0.000 | 0.873 | 3.22 |
| `--TO-` | 0.556/0.321/0.124 | 0.485/0.392/0.122 | 0.095/0.735/0.170 | 0.900 | 1.90 |
| `weight recorded` | 0.413/0.475/0.112 | 0.539/0.354/0.107 | 0.472/0.523/0.005 | 0.944 | 1.89 |
| `P--O-` | 0.466/0.441/0.093 | 0.544/0.344/0.112 | 0.585/0.255/0.159 | 0.899 | 1.24 |
| `PSTO-` | 0.576/0.317/0.107 | 0.556/0.341/0.104 | 0.730/0.198/0.072 | 0.859 | 0.95 |

- Only `payer and type empty, source filled` was a correct guess. In `payer filled, source empty` even the direction was wrong.
- **(a) EM's assumption is false in every way.** Inside the class NO, medical columns recognise the way with ROC-AUC 0.72 (`-STO-`, `PSTO-`) to 0.96 (`payer filled, source empty`).
- **(b) The movement of the average prediction points the wrong way, if anywhere.** Against the error of the level, the correlation over nine ways is -0.54 for NO and -0.61 for `>30`, with slopes -1.05 and -1.24. A slope of -1 means that the movement says nothing about the real shares. This rests on nine points: 92% and 95% of random orders give a higher correlation, so it is suggestive only.

**Verified:** holds for new ways of recording, in a narrower form (`em_cannot_read_the_level_of_a_new_way_of_recording__by_gentler_em_fewer_columns_and_class_descriptions_free_to_change`, `em_reads_patients_who_differ_inside_a_class_as_other_shares__by_changing_only_the_shares_or_only_the_patients`).
- None of 228 versions of EM (few steps, softened probabilities, fewer columns, one question at a time, class descriptions that may change) finds the level clearly better than assuming the old shares. The best in hindsight adds 0.0007 urgency of 0.0082 possible.
- EM run to its end harms (0.3882). Gentle EM beats the untouched model on all 5 folds, but only by about as much as the old shares do.
- The reason passed a direct test: if only the patients inside the classes change, the average error of a share is 0.230; if only the shares change, 0.035.
- Real shifts between ways are about as small as EM's own error. On specialties and payer codes left out, EM moves in the right direction but too far, without a clear gain.
- "Real shares in EM's formula" is not the ceiling: making the average prediction equal the real shares gives 0.4668 instead of 0.4584.

**Correction:** the first run printed a wrong "slope" (computed after standardising). It was fixed and run again. All other numbers I compared were identical.
**What this does not show:** that a mix of classes never changes between ways. EM also fails where the level is right, so its failure alone cannot separate "other mix" from "other outcomes recorded", as the inventor hoped. Tests (a) and (b) speak against a mere change of mix.
**Ideas this raises:**
- Take the movement back instead of enlarging it.
- Take the level from a model that sees only medical columns.

## level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties

**Script:** explorations/level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties.py
**Words used here:** "never seen" means that each validation patient is predicted by models trained without any patient of that way (9 ways, group "other" left out). Shares are estimated from the way's patients in the training folds with classes hidden, and scored on the validation fold. "(5)" means the value rose on 5 of 5 folds.

**Researcher was in:** FOCUS
**Motivated by:** `class_shares_of_a_new_way_of_recording_by_em__on_ways_never_seen_against_a_repair_learned_from_outcomes`: the average prediction moves the wrong way on new ways and EM enlarges this. If the movement is an accident of unknown administrative values, it should be taken back.
**Question:** which guess of the level that needs no outcomes is best?
- Expected on ways: at most 0.5 of the movement is kept, medical columns win back at least a third of the outcome repair on every fold, and smoothed EM switches itself off.
- Control, medical specialties left out in the same way: patients really differ there, so the part kept is near 1 and the old shares harm on every fold. If the old shares help there too, the reason is wrong.

**What was done:** logistic regression with all columns, 5 folds, 9 ways and 9 specialties. Class factors make the way's average prediction equal to a target: the old shares, a point between the old shares and the model's own average, or the average of a model without administrative columns. The part kept and the additive smoothing of EM were chosen on the other groups' training patients.
**What we saw:**

| Method | Ways: urgency (change; folds up) | Ways: log loss | Specialties: urgency (change; folds up) | Specialties: log loss |
|---|---|---|---|---|
| Group known | 0.4749 | 0.8705 | 0.4687 | 0.8689 |
| Never seen | 0.4505 | 0.8909 | 0.4576 | 0.8738 |
| Never seen, model without administrative columns | 0.4562 (+0.0058; 5) | 0.8865 | 0.4547 (-0.0029; 1) | 0.8811 |
| Level: old shares | 0.4584 (+0.0080; 5) | 0.8850 | 0.4540 (-0.0037; 2) | 0.8782, worse on 5 folds |
| Level: chosen part kept | 0.4559 (+0.0055; 5) | 0.8868 | 0.4580 (+0.0003; 2) | 0.8737 |
| **Level: medical columns** | **0.4586 (+0.0081; 5)** | 0.8849 | 0.4616 (+0.0040; 3) | 0.8739 |
| EM, chosen smoothing | 0.4505 (+0.0000; 2) | 0.8909 | 0.4577 (+0.0001; 3) | 0.8737 |
| Two numbers from outcomes | 0.4661 (+0.0157; 5) | 0.8784 | 0.4652 (+0.0075; 4) | 0.8716 |

- **Expectations met.** On ways the part kept was -0.5 to 0.25. On specialties it was 1.0 to 1.5.
- **EM cannot be rescued by smoothing.** On ways it chose the strongest smoothing (1,000 imagined patients per real one) for every way and fold, which is no EM at all. On specialties it mostly chose 3, with no clear gain.
- **The reason passed this control,** but not a later one with elective visits, which overlap strongly with physician referral (`level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2`), so it is open. Nephrology shows real differences: real shares 0.426/0.415/0.158, average prediction 0.466/0.394/0.140, old shares 0.541/0.348/0.111. Forcing the old shares there raises log loss from 0.946 to 0.974.
- On ways, old shares and medical columns tie (folds disagree). Only the medical level does no clear harm on specialties, so it is the safer choice here. It is not safe in general: it raises log loss on every fold for patients transferred in (`level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2`).
- Using both models beats the model without administrative columns alone on all 5 folds (0.4586 against 0.4562).
- **It is not a cure for every way.** Log loss rises in `payer filled, source empty` (0.873 to 0.903), `payer and type empty, source filled` (0.928 to 0.953) and `PSTO-` (0.859 to 0.864).

**What this does not show:** independent confirmation on other ways. The idea came from the same nine ways it was scored on. Specialties are a control for the reason, not a repeat of the gain. The models used to choose the part kept had seen the tested way.
**Ideas this raises:** try it in the best joined model.

## level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2

**Second part of the same test:** `level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_3_and_4_and_5`

**Scripts:** explorations/level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2.py and explorations/level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_3_and_4_and_5.py
**Words used here:** "never seen" means that each validation patient is predicted by models trained without any patient of that way (9 ways, group "other" left out). Shares are estimated from the way's patients in the training folds with classes hidden, and scored on the validation fold. "(5)" means the value rose on 5 of 5 folds.

**Researcher was in:** FOCUS
**Motivated by:** `level_of_a_new_way_of_recording__from_old_shares_or_medical_columns_or_smoothed_em_on_ways_and_on_specialties`: the repair wins back half of the outcome repair for logistic regression. The joined model errs in the same direction in the large ways.
**Question:** does the repair work for the best joined model? Expected: at least +0.004 urgency on every fold, old shares nearly as good, EM and plain average harmful on every fold. Control: when the way is known, the same step lowers urgency.
**What was done:** the three parts were trained as in the joined model, then again without each way. Joining weights and cut-offs were kept. The level came from a logistic regression without administrative columns.
**What we saw:**

| Method | Urgency | Change (folds up) | Log loss | F1 `>30` | F2 `<30` |
|---|---|---|---|---|---|
| Way known | 0.4891 | +0.0236 (5) | 0.8530 | 0.4755 | 0.3375 |
| Never seen | 0.4656 | - | 0.8725 | 0.3997 | 0.3581 |
| Plain average | 0.4532 | -0.0124 (0) | 0.8773 | 0.3489 | 0.3766 |
| EM | 0.2926 | -0.1729 (0) | 4.2814 | 0.0412 | 0.4095 |
| Level: old shares | 0.4698 | +0.0042 (5) | 0.8726 | 0.4396 | 0.3299 |
| **Level: medical columns** | **0.4710** | **+0.0054 (5)** | 0.8725 | 0.4415 | 0.3339 |
| Real shares in EM's formula | 0.4724 | +0.0068 (5) | 0.8680 | 0.4180 | 0.3574 |
| Two numbers from outcomes | 0.4776 | +0.0120 (5) | 0.8658 | 0.4567 | 0.3320 |
| Way known, level from medical columns | 0.4872 | -0.0019 against known (0) | 0.8564 | 0.4699 | 0.3383 |

- Change by fold for the medical level: 0.0054, 0.0081, 0.0054, 0.0060, 0.0023. The average met the expectation, but fold 5 did not reach 0.004.
- It wins back 45% of what outcomes win back, and 23% of the whole loss.
- EM is worse here than for logistic regression. In `-STO-`, `P--O-`, `P-TO-` and `weight recorded` it removes the class `>30` completely.
- **Warning sign:** log loss does not improve. F1 of `>30` rises while F2 of `<30` falls on all folds. The next test examines this.
- Log loss by way improves in `P--O-` (0.883 to 0.873), `P-TO-` (0.885 to 0.881), `payer and source empty` (0.901 to 0.892) and `--TO-` (0.881 to 0.878). It worsens in `payer filled, source empty` (0.866 to 0.895), `payer and type empty, source filled` (0.897 to 0.928), `PSTO-` (0.848 to 0.852) and `weight recorded` (0.932 to 0.936).
- **Control passed:** the step does not help when the way is known. Whether it helps when the way is new depends on the group (`level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2`).

- **Against the old shares** the medical level gains only 0.0012 (+0.0002, +0.0032, +0.0023, +0.0030, -0.0026): no clear difference. Most of the repair is available without looking at the new patients at all.

**What this does not show:** whether the gain is knowledge of each way or one shift that all new ways need.
**Ideas this raises:** compare with one common shift and with new cut-offs.

## gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2

**Second part of the same test:** `gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_3_and_4_and_5`

**Scripts:** explorations/gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2.py and explorations/gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_3_and_4_and_5.py
**Words used here:** "never seen" means that each validation patient is predicted by models trained without any patient of that way (9 ways, group "other" left out). Shares are estimated from the way's patients in the training folds with classes hidden, and scored on the validation fold. "(5)" means the value rose on 5 of 5 folds.

**Researcher was in:** FOCUS
**Motivated by:** `level_of_a_new_way_of_recording__from_medical_columns_or_em_in_the_three_models_joined_by_question_folds_1_and_2`: urgency rises but log loss does not. The gain could be only another choice of cut-offs.
**Question:** what remains if (a) every way gets the average factors of the other ways, and (b) both the untouched and the repaired model get cut-offs chosen on other ways left out?
- Expected for the join: the common shift gives more than half of the gain, and with new cut-offs the repair no longer wins on all folds.
- Expected for logistic regression: less than half, and the repair still wins on all folds.
- Expected: 100 patients give 80% of the gain.

**What was done:** as in the previous test, plus logistic regression with all columns. One random draw of 30, 100 and 300 patients per way.
**What we saw:** change in urgency against never seen (folds up)

| Method | Joined (0.4656) | Logistic regression (0.4504) |
|---|---|---|
| Own level of each way | +0.0054 (5) | +0.0085 (5) |
| One common shift | +0.0022 (4) | -0.0009 (2) |
| Own level without the common shift | +0.0033 (5) | +0.0067 (5) |
| New cut-offs only | +0.0009 (3) | -0.0030 (0) |
| Own level and new cut-offs | +0.0041 (5) | +0.0075 (5) |
| Own level from 30 patients | +0.0040 (5) | +0.0083 (5) |
| Own level from 100 patients | +0.0055 (5) | +0.0086 (5) |
| Own level from 300 patients | +0.0052 (5) | +0.0082 (5) |

- **My suspicion about the join was refuted.** The common shift explains 41% of its gain, not more than half. The own level beats the common shift on all folds (+0.0006 to +0.0058). With new cut-offs for both, the repaired model still wins on all folds (+0.0008 to +0.0058, average +0.0033).
- **For logistic regression the expectations held.** The whole gain belongs to the single ways: own level minus common shift is +0.0094 urgency, and log loss is lower on all folds.
- **For the join the evidence is weaker.** Its log loss is no better than with the common shift (folds disagree). So the repair improves its decisions, not its probabilities.
- **100 patients without outcomes are enough,** as expected. Even 30 give most of the gain. The method needs only two averages, while EM needs thousands of patients.

**What this does not show:** a real new hospital. Small differences between the runs (0.4504 or 0.4505 for logistic regression, 0.4654 in the older exploration or 0.4656 for the join) do not affect the conclusions.
**Ideas this raises:** repeat the repair on groupings it was not found on (done in `level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2`, where it did not hold in general).

## level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2

**Other parts of the same test:** `level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_3_and_4`, `level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_fold_5`

**Scripts:**
- explorations/level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_1_and_2.py
- explorations/level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_folds_3_and_4.py
- explorations/level_read_from_medical_columns__by_payers_and_referrals_and_transfers_and_elective_visits_never_seen_in_the_join_with_kernels_fold_5.py

**Researcher was in:** FOCUS
**Motivated by:** `gain_from_the_level_read_from_medical_columns__by_one_common_shift_for_all_new_ways_and_by_new_cutoffs_folds_1_and_2`: the repair raised urgency on all folds, and a common shift explained only 41% of it. But it was found and scored on the same nine ways, so it might fit only them. The main agent asked for other groups, in the candidate for the final model.
**Question:** does the unchanged repair help on groups it was not found on? Written before the run:
- **Counting groups (the label is an office entry):** (1) the nine payer codes with at least 900 patients, together; (2) physician and clinic referral (admission sources 1 and 2), together.
- **Controls (patients really differ):** (3) transferred in from a hospital, nursing or other facility (sources 4, 5, 6); (4) elective visits (type 3).
- **Not used:** empty codes, because empty fields defined the nine ways; the emergency room and emergency type, because over half of all rows would leave training.
- **Confirmed for a counting set if** urgency rises on all 5 folds and beats one common shift on average and on at least 4 folds. Both sets: general. One: partly. None: it does not carry over.
- **The reason is not supported if** a control also rises on all 5 folds. The reason was: administrative values push the level by accident, real differences of patients do not.
- **Expected:** both sets confirmed, with a gain of about 0.002.

**What was done:** each of the 15 groups was left out of training in each of the 5 folds, and the join was trained again. Joining weights and cut-offs were kept. The level came from the group's training patients without outcomes. The medical model left out the same five administrative columns as before, because payer, source and type are already among them.
**What we saw:** change against never seen (folds where the value rose)

| Set | Urgency known | Never seen | Own level (the repair) | Common shift, other groups of the set | Common shift, all other groups | Two numbers from outcomes |
|---|---|---|---|---|---|---|
| Payers (counts) | 0.4878 | 0.4711 | +0.0063 (3) | +0.0063 (3) | -0.0120 (1) | +0.0090 (5) |
| Referrals (counts) | 0.4936 | 0.4320 | +0.0440 (5) | +0.0332 (5) | +0.0154 (5) | +0.0386 (5) |
| Transferred in (control) | 0.4394 | 0.4426 | +0.0097 (3) | +0.0070 (4) | +0.0049 (3) | -0.0230 (0) |
| Elective (control) | 0.4885 | 0.4392 | +0.0342 (5) | - | +0.0211 (5) | +0.0285 (5) |

| Set | Log loss known | Never seen | Own level (folds where it rose) | Two numbers from outcomes |
|---|---|---|---|---|
| Payers | 0.8506 | 0.8604 | 0.8590 (2) | 0.8577 (0) |
| Referrals | 0.8355 | 0.8667 | 0.8487 (0) | 0.8484 (0) |
| Transferred in | 0.7404 | 0.7549 | **0.7911 (5)** | 0.7483 (0) |
| Elective | 0.8214 | 0.8455 | 0.8400 (2) | 0.8370 (0) |

- **Payers: not confirmed.** Urgency by fold changed by +0.0097, -0.0012, +0.0150, +0.0086 and -0.0005. The repair equals the common shift of the other payers (difference 0.0000, folds disagree), so nothing was learned about the single payer.
- **Referrals: confirmed.** The repair beats the common shift of the set on all folds (+0.0059 to +0.0169).
  - This rests on one group. For physician referral, log loss falls on 5 folds (0.869 to 0.850). For clinic referral it falls on only 2 (0.813 to 0.814 on average).
- **Transferred in: no reliable gain, as expected, and real harm to the probabilities.** Log loss rises on every fold in all three sources.
- **Elective: urgency rose on all 5 folds, which I had said must not happen.** By my own rule the reason is not supported as stated.
  - The control was also badly chosen. In the training file, 14,521 of the 16,912 elective visits come by physician referral, so it largely repeats the one group that worked. I should have checked this before the run.
- **What separates success from harm is which average lies closer to the real shares.** This was seen afterwards and is not a planned test:

| Group | Real shares (NO/`>30`/`<30`) | Join's average | Medical average | Largest error, join | Largest error, medical |
|---|---|---|---|---|---|
| Physician referral | 0.569/0.325/0.106 | 0.654/0.258/0.088 | 0.555/0.338/0.107 | 0.085 | 0.014 |
| Elective | 0.594/0.302/0.104 | 0.648/0.261/0.090 | 0.556/0.335/0.109 | 0.055 | 0.038 |
| From a hospital | 0.691/0.212/0.098 | 0.645/0.261/0.094 | 0.566/0.328/0.106 | 0.049 | 0.124 |
| From a nursing facility | 0.614/0.275/0.111 | 0.577/0.283/0.140 | 0.519/0.338/0.143 | 0.037 | 0.095 |
| From another facility | 0.733/0.174/0.093 | 0.704/0.219/0.077 | 0.588/0.315/0.097 | 0.045 | 0.145 |

- For transfers, the join was already right that more patients have NO. The medical model does not see this, and the repair removes it.
- Among payers the two averages are similar, so there is little to repair. The largest error is smaller for the medical average in 6 of 9 payers.
- **Urgency flatters the repair here.** With fixed cut-offs, moving predictions from NO to `>30` raises F1 of `>30` even when the probabilities get worse. For transfers, urgency rises on average while log loss rises on all folds. For referrals and elective visits, the repair even beats the one learned from outcomes in urgency (+0.0440 against +0.0386, and +0.0342 against +0.0285), which a better level alone would not explain. Read both scores together.

**What this does not show:**
- What happens in a real new hospital.
- That the repair works for physician referral for the reason I gave. One successful group cannot establish a reason.
- The groups overlap between sets, so the four sets are not independent evidence.

**Ideas this raises:**
- The two averages can be compared without outcomes, but their disagreement does not say which one is right. They disagree for physician referral (repair helps) and for transfers (repair harms). Some outcomes from the new place seem necessary.

## repeated_early_return_rows__by_what_scores_become_when_copies_are_made_before_the_split_deliberately_wrong

**Script:** explorations/repeated_early_return_rows__by_what_scores_become_when_copies_are_made_before_the_split_deliberately_wrong.py
**Warning:** two setups are **deliberately wrong validation**, allowed by the user on 27 December 2026 for this exploration only. No score here may be compared with our models: the task is `<30` against the rest, on a sample, with fixed settings.
**Question:** Can repeating `<30` rows before the split produce ROC-AUC near 0.95 from data where honest validation gives under 0.70, only for models that can memorise rows, and only through the copies? This follows Albahli 2025 (`papers/paper_ideas.md`, section 4), who reports 0.96 for a random forest but 0.60 for logistic regression on scores that imply balanced test rows.
**What was done:**
- Rows: 16,000 random patients of the training file (22,271 visits, 2,498 of them `<30`), 5 folds. All columns, scaled and one-hot, learned from the training part; values under 50 rows merged, `?` its own category.
- Balancing as in the paper: cut the majority to 5:1, then repeat random `<30` rows until the classes are equal.
- Models with fixed settings: logistic regression (L2 penalty, C = 0.03); a loose one (every value its own column, C = 10); kernel ridge regression (penalty 1) with an RBF kernel of five widths, σ² from 0.03 (narrowest) to 8 (widest) times the median squared distance.
- Setups: (1) no repeating; (2) repeated in training only; (3) as 2, with the scored rows balanced on their own; (4) visits split at random, so patients are on both sides, then repeated in training only; (5) WRONG ON PURPOSE: repeated before a random split; (6) WRONG ON PURPOSE: as 5, but copies of a random half of the scored `<30` rows are taken out of training. Setups 2 and 5 were repeated with shuffled outcomes, where nothing can be learned.
- Seven predictions with numbers were written in the script before the run.

**What we saw:** ROC-AUC, average of 5 folds:

| Model | 1. No repeating | 2. Repeated in training only | 3. Scored rows balanced alone | 4. Patients on both sides | 5. WRONG: repeated before split | 2, outcomes shuffled | 5 (WRONG), outcomes shuffled |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.658 | 0.658 | 0.656 | 0.662 | 0.695 | 0.506 | 0.573 |
| Loose logistic regression | 0.613 | 0.607 | 0.606 | 0.615 | 0.756 | 0.502 | 0.675 |
| RBF width 8 (widest) | 0.663 | 0.661 | 0.659 | 0.666 | 0.699 | 0.501 | 0.584 |
| RBF width 2 | 0.664 | 0.660 | 0.659 | 0.664 | 0.749 | 0.501 | 0.668 |
| RBF width 0.5 | 0.646 | 0.641 | 0.641 | 0.646 | 0.887 | 0.503 | 0.873 |
| RBF width 0.125 | 0.632 | 0.633 | 0.631 | 0.640 | 0.991 | 0.503 | 0.991 |
| RBF width 0.03 (narrowest) | 0.606 | 0.575 | 0.574 | 0.578 | 0.993 | 0.499 | 0.992 |

At a cut-off of 0.5:

| Model and setup | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic regression, 2 | 0.663 | 0.178 | 0.555 |
| Logistic regression, 3 | 0.614 | 0.629 | 0.557 |
| Logistic regression, 5 (WRONG) | 0.635 | 0.645 | 0.602 |
| Narrowest kernel, 2 | 0.878 | 0.269 | 0.052 |
| Narrowest kernel, 5 (WRONG) | 0.963 | 0.945 | 0.986 |

- **The copies are the cause.** In setup 5, 98.5% of the scored `<30` rows have a copy in training. In setup 6, with the same trained model and the same other rows, ROC-AUC of `<30` rows with and without a copy is 1.000 and 0.581 for the narrowest kernel, 0.998 and 0.636 for width 0.125, and 0.708 and 0.648 for logistic regression. The direction is the same on all folds for every model, and without copies each is back near its honest score. The narrowest kernel finds 100% of the rows with a copy and 0.25% of the others.
- **Nothing needs to be learned:** with shuffled outcomes the two narrowest kernels still reach 0.99.
- **Balanced scored rows are a separate effect:** they change average ROC-AUC by at most 0.0024, but lift the precision of logistic regression from 0.178 to 0.629.
- **Patients on both sides** add only 0.003 to 0.008 on average here, although 33% of scored rows have their patient in training. The folds differ from those of setup 2, so this small gain is not reliable.
- **The mistake reverses the choice of model:** on all 5 folds the narrowest kernel is first in setup 5 and last in setups 1 and 2.
- **Why:** a narrow kernel (L6) gives weight almost only to nearly identical rows, so it works like a lookup table: a copied `<30` row finds itself, and rows of the other class are never copied. A wide kernel or a penalised linear model shares its weights among many patients. A linear model is not fully protected: with rare values and a weak penalty it rises from 0.607 to 0.756. L5 p31 warns that similar points must stay on one side of the split.
- **Predictions:** all held on average, except that the precision of the two narrowest kernels started at 0.269 and 0.254, not below 0.25. One single fold of setup 3 moved ROC-AUC by 0.013, above the 0.01 predicted.

**What this does not show:** It shows what the mistake can produce, not that any paper made it. The narrowest kernel's accuracy, precision and recall resemble the paper's random forest (0.963, 0.961, 0.966), which is not proof. Trees, nearest neighbours and SMOTE were not used, as they were not taught, so nothing direct follows for Hu 2020. Our logistic regression reaches 0.695 in the wrong setup against their 0.60, unexplained; they coded categories as whole numbers. The loose logistic regression differs in two things, columns and penalty. One sample, one seed. The small effect of mixed patients is no reason to relax our rule on patients.
**Ideas this raises:**
- Report: compare papers by how they validated before comparing their models.
- Report: the shuffled outcomes are the shortest demonstration of why balancing must come after the split.
- Does a neural network memorise as much? The paper's network has an accuracy of only 0.694.

## errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race

**Script:** explorations/errors_of_the_candidate_model_for_early_returns__by_age_sex_and_race.py
**Question:** For groups of age, sex and race: how many real `<30` does the candidate find, how many false alarms does it raise, how well does it rank, and are its chances right?
**What was done:**
- Saved validation predictions of the candidate, all rows.
- Groups were fixed after seeing row counts only: at least 1,500 rows, otherwise joined with a neighbour. So ages 0 to 30 are one group, and Asian and Other are one group. `?` in race is "missing". 3 rows of unknown sex were left out of the comparison by sex.
- Rule fixed before the run: a gap to all other patients is **real** if it has the same sign on all 5 folds and fewer than 0.05/15 of 2,000 shuffles reach it. Shuffles were made within fold and within `<30` / not `<30`.
- Expected: recall rises with age because `<30` becomes more common; ROC-AUC falls with age; no real gap in ROC-AUC by sex or race.

**What we saw:** "[low, high]" is a 95% interval from the 5 folds, here and in the four explorations that follow; 5 folds make it wide and rough. "Candidate" is the model named in the script. Scores are pooled over the validation folds; * = real by the rule.

| Group | Rows | Real `<30` | Missed | Base rate | Mean chance | Recall | Precision | False alarm rate | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Everybody | 91,589 | 10,245 | 6,262 | 0.112 | 0.112 | 0.389 | 0.226 | 0.168 | 0.692 |
| 0-30 | 2,240 | 246 | 115 | 0.110 | 0.103 | 0.533* | 0.333 | 0.131* | 0.794* |
| 30-40 | 3,399 | 383 | 209 | 0.113 | 0.108 | 0.454 | 0.260 | 0.164 | 0.749* |
| 40-50 | 8,770 | 929 | 566 | 0.106 | 0.105 | 0.391 | 0.257 | 0.134* | 0.720* |
| 50-60 | 15,529 | 1,507 | 974 | 0.097 | 0.099 | 0.354* | 0.246 | 0.116* | 0.709 |
| 60-70 | 20,204 | 2,252 | 1,395 | 0.111 | 0.111 | 0.381 | 0.236 | 0.155* | 0.691 |
| 70-80 | 23,452 | 2,770 | 1,681 | 0.118 | 0.118 | 0.393 | 0.214 | 0.193* | 0.673* |
| 80-90 | 15,466 | 1,877 | 1,130 | 0.121 | 0.123 | 0.398 | 0.200 | 0.220* | 0.655* |
| 90-100 | 2,529 | 281 | 192 | 0.111 | 0.114 | 0.317 | 0.164 | 0.202* | 0.624* |
| Female | 49,217 | 5,563 | 3,338 | 0.113 | 0.114 | 0.400 | 0.230 | 0.171 | 0.695 |
| Male | 42,369 | 4,682 | 2,924 | 0.111 | 0.110 | 0.375 | 0.221 | 0.164 | 0.689 |
| AfricanAmerican | 17,242 | 1,939 | 1,166 | 0.112 | 0.115 | 0.399 | 0.215 | 0.184* | 0.688 |
| Asian or Other | 1,964 | 191 | 115 | 0.097 | 0.095 | 0.398 | 0.230 | 0.143 | 0.700 |
| Caucasian | 68,478 | 7,749 | 4,743 | 0.113 | 0.113 | 0.388 | 0.229 | 0.166 | 0.692 |
| Hispanic | 1,846 | 197 | 109 | 0.107 | 0.104 | 0.447 | 0.245 | 0.164 | 0.751 |
| Race missing | 2,059 | 169 | 129 | 0.082 | 0.078 | 0.237* | 0.167 | 0.105* | 0.666 |

- Gaps in recall to all others, over folds: 0-30 +0.129 [-0.011, +0.269], 50-60 -0.041 [-0.060, -0.022], race missing -0.149 [-0.236, -0.061], 90-100 -0.073 [-0.182, +0.036].
- **Chances are right:** observed minus mean chance is at most 0.007 in any group, and every interval contains 0.
- **The expectation about recall was wrong.** Recall does not rise with age, and the base rate hardly changes with age (0.097 to 0.121). ROC-AUC falls at every step, as expected.
- Sex: recall differs by 0.025 (1.3% of shuffles), not real by the rule. ROC-AUC does not differ (31% of shuffles).
- Hispanic patients: ROC-AUC is 0.06 higher (0.15% of shuffles), but the folds disagree, so uncertain.
- Described only, not tested: below 50 years recall is 0.472 for women and 0.375 for men.

**What this does not show:**
- Why the gaps exist, or that race, sex or age causes them.
- Shuffles treat visits as independent, so they are too optimistic; the sign rule over folds is the safeguard.
- With 15 groups and 3 scores, some gaps near the threshold are luck.
- Asian or Other, Hispanic and race missing each have fewer than 200 `<30`.

**Ideas this raises:**
- Why does ranking fall with age?
- Do the gaps in recall belong to the group or to the kind of visit?

## ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models

**Script:** explorations/ranking_of_early_returns_by_age__by_mix_of_patients_strength_of_signals_and_own_models.py
**Question:** Is the reason (1) chances that lie closer together, which the model knows, (2) another mix of patients, (3) weaker signals, or (4) a model that serves the old badly? Expected: 1 and 3 hold, 2 explains a part, 4 fails.
**What was done:**
- Slope = change of ROC-AUC per ten years, a straight line through the 8 age groups, on each fold.
- (1) The ROC-AUC the chances themselves expect. (2) Rows weighted so that every age group has the same mix of earlier inpatient visits, then also destination, then also empty payer and specialty.
- (3) and (4) used a new logistic regression for `<30` against all others, with the usual one-hot and scaled columns. It was trained on 4 folds, with the penalty chosen on inner splits. For (3), its log-odds were split by family of columns. For (4), it was trained on one age band only.

**What we saw:**

| Version | Slope per ten years | Part of its own reference |
|---|---|---|
| As it is | -0.0211 [-0.0274, -0.0148] | |
| Expected by the chances | -0.0177 [-0.0203, -0.0152] | 84% |
| Without patients who died or went to hospice | -0.0244 [-0.0309, -0.0179] | 116% |
| Same mix of earlier inpatient visits | -0.0170 [-0.0231, -0.0109] | 81% |
| Same mix, also of destination | -0.0196 [-0.0243, -0.0150] | 89% of -0.0219 |
| Same mix, also of way of recording | -0.0148 [-0.0216, -0.0080] | 77% of -0.0191 |

(The last two use only cells that all ages share, 98% and 86% of rows. Their reference is the slope on those rows with their own mix.)

- **Reason 1 holds** (needed 70%). The exception is above 90 years: 0.625 observed, 0.662 expected.
- **Reason 2 is rejected as the main reason:** more than half of the slope remains.
- **Reason 3 holds.** The table shows how far real `<30` patients lie above the others in log-odds. Earlier visits separate less at 70 to 100 than below 50 on all 5 folds.

| Family | Below 50 | 50-70 | 70-100 | 70-100 minus below 50 |
|---|---|---|---|---|
| Earlier visits | 0.398 | 0.171 | 0.099 | -0.299 [-0.396, -0.203] |
| Diagnoses | 0.126 | 0.101 | 0.045 | -0.081 [-0.101, -0.062] |
| Drugs, tests and stay | 0.037 | 0.023 | 0.019 | -0.018 [-0.022, -0.014] |
| Way of recording | 0.020 | 0.019 | 0.015 | -0.005 [-0.030, +0.021] |
| Discharge destination | 0.056 | 0.119 | 0.153 | +0.097 [+0.075, +0.119] |
| All | 0.644 | 0.438 | 0.331 | -0.313 [-0.400, -0.227] |

- The raw shares agree. From 0 to 4+ earlier inpatient visits, the share of `<30` rises from 0.063 to 0.378 below 50, but only from 0.098 to 0.267 at 70 to 100. An old patient without earlier visits is already at more risk, and one with many is at less.
- **Reason 4 is rejected.** ROC-AUC on each band:

| Band | Trained on all | Trained on the band only | Difference | Candidate |
|---|---|---|---|---|
| Below 50 | 0.720 | 0.711 | -0.008 [-0.019, +0.002] | 0.740 |
| 50-70 | 0.681 | 0.675 | -0.006 [-0.013, +0.001] | 0.700 |
| 70-100 | 0.644 | 0.638 | -0.006 [-0.008, -0.004], lower on all folds | 0.664 |

- Averaging the common and the own model helps only below 50 (+0.0044 [+0.0016, +0.0073], all folds).
- Chosen C: all rows 0.1 on every fold; below 50 0.01 on every fold; 50-70 0.03, 0.1, 0.1, 0.1, 0.1; 70-100 0.1, 0.03, 0.1, 0.1, 0.1.

**What this does not show:**
- That nothing could rank the old better. Only one kind of own model, a linear one, was tried.
- Why earlier visits say less about the old. Death after discharge would fit, but it is not recorded.
- The families are read from a logistic regression, not from the candidate itself.
- The script was run twice. In the first run C ended at 0.1, the winner on most folds, so 0.3 and 1 were added. The choices and the results reported here did not change.

**Ideas this raises:**
- Is the best number of earlier visits to act on different for young and old patients?
- Would a small correction by age for patients below 50 help the candidate, as it helps logistic regression?

## recall_and_false_alarms_by_age_sex_and_race__compared_with_patients_of_equal_history_destination_and_recording

**Script:** explorations/recall_and_false_alarms_by_age_sex_and_race__compared_with_patients_of_equal_history_destination_and_recording.py
**Question:** Does the gap vanish (1) if the classes were as common in the group as in the others, (2) against others with the same mix of earlier inpatient visits, destination and empty fields? (3) Does the group say anything about `<30` beyond the chances?
**What was done:**
- (1) Bayes' rule on the chances: same patients, same cut-offs, class shares of the others.
- (2) All other patients weighted to the group's mix.
- (3) One level per group added to the log-odds, learned on the other folds, judged by log loss on the scored fold.
- Rule fixed before the run: **explained** if less than half remains and the interval contains 0; **unexplained** if more than half remains and the interval excludes 0; anything else is undecided.
- Expected: missing race and 50 to 60 are explained by base rate or kind of visit, the high recall below 30 is not explained by the base rate, and check 3 finds nothing.

**What we saw:** gap to all others

| Gap | As it is | Same class shares | Same visits | + destination | + way of recording |
|---|---|---|---|---|---|
| Recall, 0-30 | +0.129 [-0.011, +0.269] | +0.094 [-0.049, +0.237] | -0.061 [-0.193, +0.072] | +0.022 [-0.125, +0.170] | +0.010 [-0.135, +0.155] |
| Recall, 50-60 | -0.041 [-0.060, -0.022] | +0.043 [-0.009, +0.096] | -0.060 [-0.081, -0.040] | -0.012 [-0.033, +0.008] | -0.017 [-0.038, +0.003] |
| Recall, race missing | -0.149 [-0.236, -0.061] | -0.053 [-0.168, +0.062] | -0.077 [-0.167, +0.013] | -0.120 [-0.213, -0.027] | -0.091 [-0.179, -0.002] |
| Recall, 90-100 | -0.073 [-0.182, +0.036] | -0.154 [-0.237, -0.070] | -0.024 [-0.130, +0.083] | -0.129 [-0.240, -0.018] | -0.098 [-0.211, +0.015] |
| False alarms, 80-90 | +0.062 [+0.049, +0.076] | +0.010 [-0.005, +0.025] | +0.058 [+0.044, +0.072] | -0.018 [-0.034, -0.003] | -0.015 [-0.031, +0.001] |
| False alarms, race missing | -0.064 [-0.106, -0.023] | -0.005 [-0.034, +0.024] | -0.018 [-0.061, +0.024] | -0.019 [-0.062, +0.024] | -0.011 [-0.053, +0.031] |
| False alarms, AfricanAmerican | +0.020 [+0.005, +0.036] | +0.014 [-0.004, +0.031] | +0.010 [-0.006, +0.027] | +0.027 [+0.010, +0.044] | +0.021 [+0.005, +0.038] |

- **50 to 60 years: explained** by visits with destination. Equal class shares also remove the gap, but turn it to +0.043, so they correct too much.
- **Race missing: explained by the class shares, by the rule fixed beforehand, though the interval is wide** (NO 0.678, `>30` 0.239, `<30` 0.082), with 36% of the gap left. It is **not** explained by the kind of visit, with 61% left after all three. These patients are recorded as returning less than their history and destination suggest.
- **Below 30: explained by the kind of visit,** not clearly by the class shares (73% left, interval contains 0). They have more earlier visits, which raises recall, and other destinations, which lowers it.
- **False alarms among the old** (80-90) come mostly from destination.
- **False alarms among African American patients** remain at an equal kind of visit. Recall against equal visits is not lower either (+0.023 [-0.010, +0.056]), so they are called `<30` somewhat more often in general. Their chances are nearly right (0.115 expected, 0.112 observed).
- **Check 3 finds nothing.** Change in log loss per patient from group levels (positive = better): age -0.00013, sex -0.00001, race -0.00004, none better on all folds.

**What this does not show:**
- Cause. Equal class shares explain a gap by arithmetic; they do not say why a group returns less.
- For missing race, whether these patients truly return less or are followed less well.
- The mix uses 4 levels of visits, 5 kinds of destination and 2 empty fields. Finer differences stay in the remaining gap.
- The chances of the other folds come from models that saw the scored fold, so check 3 is slightly generous, and it still found nothing.
- Cut-offs were recovered from the saved classes and reproduce 99.99% of them.

**Ideas this raises:**
- Do patients with missing race lack mainly `>30`, as the 1.8% found earlier by their pattern of empty fields do?

## equal_recall_for_groups_of_age_sex_and_race__by_what_cutoffs_for_each_group_cost

**Script:** explorations/equal_recall_for_groups_of_age_sex_and_race__by_what_cutoffs_for_each_group_cost.py
**Question:** What does it cost to find the same share of `<30` in every group?
**What was done:**
- One factor for `<30` per group, learned on four folds and scored on the fifth. The factor for `>30` stayed as it is.
- (a) Equal recall, as many called as now. (b) Only groups below the overall recall are raised to it. (c) Equal false alarm rate, as many called as now. (d) Best urgency. (e) One factor for everybody with as many calls as (b). Also (a) with 20 random groupings of the same sizes.
- Rule fixed before the run: a repair works if the range of recall falls by more than half; it has a clear price if urgency falls on all 5 folds.
- Expected: (a) works and costs less than 0.003 urgency; (b) finds fewer than (e) for the same alarms; (d) gains nothing clear.

**What we saw:**

| Groups | Rule | Range of recall | Urgency minus now (average; folds) | `<30` found minus now | False alarms minus now |
|---|---|---|---|---|---|
| Age | now | 0.216 | | (3,982 found) | (13,641) |
| Age | a | 0.010 | -0.0009; -0.0027, -0.0011, +0.0006, -0.0023, +0.0010 | -31 | +30 |
| Age | b | 0.148 | -0.0002; -0.0026, +0.0003, -0.0003, +0.0002, +0.0014 | +124 | +701 |
| Age | c | 0.305 | -0.0025; -0.0069, -0.0006, +0.0002, -0.0043, -0.0009 | -44 | +60 |
| Age | d | 0.251 | -0.0029; -0.0038, -0.0026, -0.0026, -0.0050, -0.0006 | -11 | +470 |
| Age | e | 0.205 | +0.0002; -0.0012, +0.0002, +0.0013, -0.0003, +0.0008 | +128 | +697 |
| Sex | now | 0.025 | | | |
| Sex | a | 0.000 | -0.0010; -0.0008, -0.0011, -0.0000, -0.0043, +0.0012 | -22 | +56 |
| Race | now | 0.210 | | | |
| Race | a | 0.021 | -0.0007; +0.0002, -0.0011, +0.0003, -0.0039, +0.0008 | -20 | +41 |
| Race | b | 0.054 | -0.0002; -0.0011, -0.0003, -0.0003, -0.0003, +0.0008 | +66 | +420 |
| Race | c | 0.125 | -0.0008; -0.0016, -0.0002, +0.0001, -0.0033, +0.0010 | -23 | +22 |
| Race | d | 0.379 | -0.0020; -0.0034, -0.0014, -0.0014, -0.0049, +0.0010 | +87 | +824 |
| Race | e | 0.219 | +0.0001; -0.0002, +0.0005, +0.0001, -0.0005, +0.0007 | +76 | +410 |

- **(a) works for age, sex and race and has no clear price.** The 20 random groupings cost the same on average: -0.0008 (age), -0.0007 (sex), -0.0007 (race). So the small average loss is about what learning several factors costs anyway.
- **The price falls inside the groups.** Under (a):
  - Race missing: recall 0.237 to 0.396, 27 more found for 180 more false alarms, false alarm rate 0.105 to 0.201.
  - 90 to 100: recall 0.317 to 0.377, 17 more for 133 false alarms.
  - 50 to 60: recall 0.354 to 0.388, 51 more for 243 false alarms.
  - Below 30: recall falls from 0.533 to 0.382, losing 37 found patients.
- **(b) against (e) was only partly as expected.** For race, targeting finds 10 fewer patients with 10 more false alarms. For age it is practically equal (124 against 128).
- **(c) and (d) make things worse.** Equal false alarm rates widen the range of recall by age. Factors chosen for urgency lower it on all 5 folds for age, which is overfitting to small groups.
- Equal recall and equal false alarm rates cannot both be reached by cut-offs here, because ranking and class shares differ between groups.

**What this does not show:**
- That equal recall is the right aim. That is a clinical and ethical judgement.
- An honest score of a new model. The chances used to learn the factors come from models that saw the scored fold, so this is an exploration and not a result.
- Recovered cut-offs differ from the original ones for a few rows (3,982 found here, 3,983 in the first exploration). Urgency per fold agrees within 0.0002.

**Ideas this raises:**
- If a hospital wants more `<30` found, one lower cut-off for everybody buys about as much as raising the weak groups.

## early_returns_of_patients_below_50_years__by_sex_and_earlier_visits_and_with_frequent_visitors_left_out

**Script:** explorations/early_returns_of_patients_below_50_years__by_sex_and_earlier_visits_and_with_frequent_visitors_left_out.py
**Question:** (1) Does the better ranking of the young rest on frequent visitors? (2) Is the gap in recall between women and men below 50 real, and is it the mix of visits? (3) Which young `<30` patients are missed?
**What was done:** patient numbers may not be used, so frequent visitors are recognised by their row (4 or more earlier inpatient visits). Rules fixed before the run: (1) yes if less than half of the slope remains without them; (2) real if the sign is the same on all 5 folds and the interval excludes 0.
**What we saw:**

| Rows kept | ROC-AUC 0-30 | 40-50 | 60-70 | 80-90 | 90-100 | Slope per ten years | Part left |
|---|---|---|---|---|---|---|---|
| All | 0.785 | 0.721 | 0.690 | 0.655 | 0.625 | -0.0211 [-0.0274, -0.0148] | |
| Fewer than 4 earlier inpatient visits | 0.729 | 0.691 | 0.679 | 0.649 | 0.620 | -0.0148 [-0.0212, -0.0084] | 70% |
| Fewer than 2 | 0.703 | 0.669 | 0.666 | 0.643 | 0.607 | -0.0116 [-0.0216, -0.0015] | 55% |
| None | 0.661 | 0.652 | 0.654 | 0.641 | 0.610 | -0.0075 [-0.0196, +0.0046] | 35% |

- **(1) No, not mainly.** 70% remains without frequent visitors. Without any earlier inpatient visit the fall is no longer clear, which again points to earlier visits.
- **(2) Not real by the rule.** Women minus men: +0.091 [+0.009, +0.172], but fold 4 is -0.006. Men with the women's mix of earlier inpatient visits: +0.027 [-0.066, +0.119], so the number of visits may explain much of the gap, but the interval is too wide to say how much.
- **(3) The missed are the first-time patients:**

| Age | Kind of visit | Rows | Share `<30` | Real `<30` | Missed | Recall | Part of the missed |
|---|---|---|---|---|---|---|---|
| Below 30 | No earlier visit, sent home | 1,344 | 0.042 | 57 | 56 | 0.018 | 49% |
| Below 30 | 1 to 3, sent home | 424 | 0.172 | 73 | 45 | 0.384 | 39% |
| Below 30 | 4 or more | 191 | 0.471 | 90 | 2 | 0.978 | 2% |
| Below 50 | No earlier visit, sent home | 7,953 | 0.056 | 443 | 425 | 0.041 | 48% |
| Below 50 | 4 or more | 868 | 0.378 | 328 | 12 | 0.963 | 1% |
| 50 and older | No earlier visit, sent home | 30,034 | 0.068 | 2,050 | 2,017 | 0.016 | 38% |
| 50 and older | 4 or more | 2,407 | 0.286 | 688 | 45 | 0.935 | 1% |

- So the high recall of the young hides a split: nearly everyone with 4 or more visits is found, almost nobody without one who is sent home.

**What this does not show:**
- How many different patients stand behind the 191 rows below 30 with 4 or more visits. Without patient numbers, one person with many rows cannot be excluded, only made less important by leaving such rows out.
- Leaving out patients by the strongest column lowers ROC-AUC for everybody, so the parts left are rough.
- The question about sex came from looking at the same data.
- The script was run twice. An empty cell crashed the quick check, so a guard was added; no number changed by more than 1e-13.

**Ideas this raises:** none beyond those above.
