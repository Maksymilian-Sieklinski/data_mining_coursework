# What we have learned

At most 15 one-sentence conclusions, each naming its source. The rules are in `CLAUDE.md`.

"First model" is `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class`.

- The first model misses 96% of `<30` patients because the class is rare, not because it learned nothing: its probabilities are about right, and dividing them by the class shares raises recall from 0.04 to 0.42 (first model).
- `<30` and `>30` are hard to tell apart (ROC-AUC 0.61), while `<30` against NO is easier (0.73), so the model sees whether patients return better than when (first model).
- The ranking of `<30` rests mainly on earlier visits and discharge disposition; removing the one-hot diagnosis codes does not lower it (first model).
- Squared error costs almost nothing against cross-entropy once cut-offs are chosen (urgency 0.473 against 0.474); only untuned and without cut-offs does it look much worse (`ridge_regression__all_columns_one_hot_and_scaled__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- The share of `>30` stops rising for patients with many earlier visits, which a straight line overshoots and one column per value repairs (`ridge_regression__all_columns_one_hot_and_scaled_plus_number_levels__squared_error_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs`).
- Products of columns hold real information that additive models miss, worth +0.007 urgency on all folds; for `<30` a few dozen products carry most of it (`linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- For `<30`, nearly all of that information is the discharge destination changing what other columns mean: a long stay and many diagnoses go with more early returns after going home, but fewer after a nursing facility or rehabilitation (`linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- Which administrative fields were left empty predicts NO and `>30` but not `<30`, so part of the score may reflect how visits were recorded and not transfer to another hospital (`linear_regression__number_levels_plus_products_of_administrative_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`).
- `<30` against `>30` is hard mainly because these columns lack the information: even with unlimited rows, a linear model with products of two columns would explain only about 6% of the variation (`pairs_of_classes__by_variance_explained_with_unlimited_rows`).

**Open questions** (at most 5)

- Do models that are not limited to products of two columns find more about `<30` against `>30`?
- Do the diagnoses hold no information about `<30`, or is it lost by treating every code as a separate category?
