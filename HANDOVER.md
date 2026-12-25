# Handover to the next session

Written on 25 December 2026. Read this after `CLAUDE.md`, `STATE.md` and `LEARNED.md`. Delete or update parts once they are used.

## Where things stand
- Directions marked active in `STATE.md` have researchers and runs. Look for results without a log entry.
- The limit is **7 subagents at once**, set and tested with the user. The user's other session rules: keep each run under about 30 minutes, 10 tests are a maximum, end the turn while researchers run, and report a closed direction in at most 5 plain sentences.
- `BLOCK_0.md` is answered: no. Do not use the order of `encounter_id` as a stand-in for time.
- The inventor was used once. All 4 of its ideas were taken up.

- Scripts with long training can set `KEEP_MODELS = True` (see `common/README.md`), so that a new check in `explain` needs no new training. The user asked that kept models are deleted when they are no longer needed: when a direction closes, run `python -m common.models` and delete what is left.

## Before a final model is chosen

- Candidate: `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, urgency 0.489: naive Bayes and a kernel for each question.
- It ties on every check with `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, which has three kinds of model. The candidate is preferred only because it is simpler, not because it scores better.
- **Its verifier was launched on 25 December 2026** while kernel PCA and diagnosis codes grouped by similarity were still running, and before the repaired inputs of the kernels were tested (waiting in `STATE.md`). If one of them changes the candidate, the changed part must be verified again. Look in `verifications/` and `results/` for what it did.
- A third model now ties on urgency (0.490) and ranks `<30` better on all folds: `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`. It is not verified and not checked on new ways of recording. The active direction "What goes into the final model" decides between them.
- The test file has never been used.

## Tools for writing the logs
In `.claude/log_tools/`, run from the project folder:
- `python3 .claude/log_tools/getrep.py <agent id> <out.md>` saves the last report of a subagent. If it reported twice, only the second one is taken.
- `python3 .claude/log_tools/putlog.py <report.md> <name>["=ROC-AUC <30"] ...` appends entries to the right log, fills the results table and warns about long Status lines. Headings must be `## <full name>`.
- `.venv/bin/python .claude/log_tools/flat.py <name part> [words]` prints averages over the folds of what `explain` saved. A short part of a name can pick the wrong file.
- `ed.py` has `learned(prefix, new)` and `state(prefix, text)` for replacing lines in `LEARNED.md` and `STATE.md`.
