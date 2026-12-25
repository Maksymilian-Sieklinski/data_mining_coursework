# Handover to the next session

Written on 25 December 2026. Read this after `CLAUDE.md`, `STATE.md` and `LEARNED.md`. Delete or update parts once they are used.

## Where things stand
- Nothing is running or waiting in the queue, and every finished result has a log entry.
- No researcher is active. The subagents of the old session cannot be resumed: start new ones from the plans below.
- The limit is **7 subagents at once**, set and tested with the user. The user's other session rules: keep each run under about 30 minutes, 10 tests are a maximum, end the turn while researchers run, and report a closed direction in at most 5 plain sentences.
- `BLOCK_0.md` is answered: no. Do not use the order of `encounter_id` as a stand-in for time.
- The inventor was used once. All 4 of its ideas were taken up.

## Before a final model is chosen
- Candidate: `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, urgency 0.489. It equals the earlier joined model on known ways of recording and is safer when a value was never counted.
- Tied with it: `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, simpler, not yet checked on new ways of recording.
- The candidate keeps its lead on new ways of recording. **It has not been verified.** Launch the verifier when the directions that could still change it have closed (choice between two tied models, boosting as a measuring stick, kernel PCA).
- The test file has never been used.

## Tools for writing the logs
In `.claude/log_tools/`, run from the project folder:
- `python3 .claude/log_tools/getrep.py <agent id> <out.md>` saves the last report of a subagent. If it reported twice, only the second one is taken.
- `python3 .claude/log_tools/putlog.py <report.md> <name>["=ROC-AUC <30"] ...` appends entries to the right log, fills the results table and warns about long Status lines. Headings must be `## <full name>`.
- `.venv/bin/python .claude/log_tools/flat.py <name part> [words]` prints averages over the folds of what `explain` saved. A short part of a name can pick the wrong file.
- `ed.py` has `learned(prefix, new)` and `state(prefix, text)` for replacing lines in `LEARNED.md` and `STATE.md`.
