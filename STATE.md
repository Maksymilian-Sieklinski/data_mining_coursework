# Research state

Written only by the main agent. The rules are in `CLAUDE.md`.

## First round: in progress
- Linear and polynomial regression: tried: linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs
- Logistic regression: tried: logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs
- Naive Bayes: not yet
- Kernel methods: not yet
- Clustering: not yet
- Dimensionality reduction: not yet
- Neural networks: not yet

## Directions
- **First model.** BROAD. From: the project rules. **Closed:** its question was answered; it is the reference for later results.
- **Logistic regression and the final class choice:** how much of the failure on `<30` can be repaired by how costs, class sizes and penalties are handled, and what remains? BROAD. From: the first model. **Closed:** the final class choice repairs 0.078 of urgency and all ways of adding costs tie; what remains is weak information about timing. Reopen if a new description of the columns improves the ranking of `<30`.
- **Linear and polynomial regression:** what does fitting 0/1 targets with squared error lose or gain, and do products of columns hold information that a linear model misses? BROAD. From: the first round. Novel part: products of learned risk scores. **Closed:** squared error loses about 0.001 urgency; products gain 0.007, for `<30` through the discharge destination. Reopen if a new representation of the columns makes other products worth testing.
- **Naive Bayes:** how much does the independence assumption cost on these columns, and which columns break it? BROAD. From: the first round. **Active**
- **Kernel methods:** does similarity between patients hold information that a linear model on the same rows misses? BROAD. From: the first round. **Active**
- **Neural networks:** can learned features separate the classes better than logistic regression, above all `<30` from `>30`? BROAD. From: the first round. **Active**
- **Clustering and dimensionality reduction:** does structure found without labels line up with readmission, and what is lost when columns are compressed? BROAD. From: the first round. **Active**
- **Diagnoses:** do they hold information about `<30` that separate codes hide? FOCUS, following the first model, where removing them changed nothing. **Waiting** for a free place; it decides whether better input could help every method.
- **Discharge destination and timing:** what decides when a returning patient comes back, why do effects reverse between destinations, and can a model use this to find `<30` patients who are missed now? FOCUS, following `linear_regression__number_levels_plus_products_of_discharge_with_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs` and `logistic_regression_for_returning__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__two_chosen_cutoffs_on_one_score`. From: our findings. Novel: treats whether and when as two questions with their own inputs, and lets destinations share or correct effects, because we found that both differ. **Active**
- **Logistic regression with the chosen products:** do the two best parts add up? FOCUS, following `linear_regression__number_levels_plus_products_of_common_columns__squared_error_l2_penalty_and_l1_penalty_on_products__no_class_balancing__all_rows__chosen_cutoffs`. From: our findings. **Waiting** for a free place; it shows whether the two best parts add up.
