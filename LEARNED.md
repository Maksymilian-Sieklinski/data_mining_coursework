# What we have learned

At most 15 one-sentence conclusions, each naming its source. The rules are in `CLAUDE.md`.

"First model" is `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class`.

- The first model misses 96% of `<30` patients because the class is rare, not because it learned nothing: its probabilities are about right, and dividing them by the class shares raises recall from 0.04 to 0.42 (first model).
- Choosing the final class for the urgency score raises it from 0.396 to 0.474, and tuning the penalty gives only 6% of that gain (`logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- For logistic regression, class weights, dividing by class shares, searched cut-offs and a derived loss matrix are the same tool: all give 0.473 to 0.475 (`logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__balanced_class_weights__all_rows__chosen_cutoffs`, `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__costs_derived_from_urgency_score`).
- Whether and when a patient returns are two different questions: the probability of returning keeps only 28% of the ability to tell `<30` from `>30` (ROC-AUC 0.53 against 0.62), and timing depends most on the discharge destination (`logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score`).
- Half of the `<30` patients have no earlier inpatient visit, and the logistic regression finds only 19% of them, against 87% of those with three or more (`logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- Many weak columns each add a little: shrinking weights helps, but removing columns does not (`logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l1_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- The ranking of `<30` rests mainly on earlier visits and discharge disposition; one-hot diagnosis codes add nothing to it when the other columns are present (first model), although alone the first diagnosis is among the best columns for timing (`every_column__what_it_tells_about_returning_and_about_timing`).
- Squared error costs almost nothing against cross-entropy once cut-offs are chosen (urgency 0.473 against 0.474); only untuned and without cut-offs does it look much worse (`ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- The share of `>30` stops rising for patients with many earlier visits, which a straight line overshoots and one column per value repairs (`ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- Products of columns hold real information that additive models miss, worth +0.007 urgency on all folds; for `<30` a few dozen products carry most of it (`linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- For `<30`, nearly all of that information is the discharge destination changing what other columns mean: a long stay and many diagnoses go with more early returns after going home, but fewer after a nursing facility or rehabilitation (`linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- Which administrative fields were left empty predicts NO and `>30` but not `<30`, so part of the score may reflect how visits were recorded and not transfer to another hospital (`linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- `<30` against `>30` is hard mainly because these columns lack the information: a linear model with products would explain only about 6% of the variation even with unlimited rows (`pairs_of_classes__by_variance_explained_with_unlimited_rows`), and more patients help little (`ranking_of_whether_and_when_patients_return__by_number_of_training_patients`).

**Open questions** (at most 5)

- Do models that are not limited to products of two columns find more about `<30` against `>30`?
- Do the diagnoses hold no information about `<30`, or is it lost by treating every code as a separate category?
- Are early returns from rehabilitation and other care facilities planned care, and can the columns show it?
- Can the `<30` patients without earlier inpatient visits be found at all?
