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
