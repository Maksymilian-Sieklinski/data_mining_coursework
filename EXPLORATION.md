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
