# What we have learned

At most 15 one-sentence conclusions, each naming its source. The rules are in `CLAUDE.md`.

"First model" is `logistic_regression__all_columns_one_hot_and_scaled__cross_entropy_l2_penalty__no_class_balancing__all_rows__most_probable_class`.

- The first model misses 96% of `<30` patients because the class is rare, not because it learned nothing: its probabilities are about right, and dividing them by the class shares raises recall from 0.04 to 0.42 (first model).
- `<30` and `>30` are hard to tell apart (ROC-AUC 0.61), while `<30` against NO is easier (0.73), so the model sees whether patients return better than when (first model).
- The ranking of `<30` rests mainly on earlier visits and discharge disposition; removing the one-hot diagnosis codes does not lower it (first model).

**Open questions** (at most 5)

- Is `<30` against `>30` hard because the columns lack the information, or because a linear model cannot use it?
- Do the diagnoses hold no information about `<30`, or is it lost by treating every code as a separate category?
