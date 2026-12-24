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
