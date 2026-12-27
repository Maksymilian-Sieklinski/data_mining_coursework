# Handover to the next session

Written on 25 December 2026. Read this after `CLAUDE.md`, `STATE.md` and `LEARNED.md`. Delete or update parts once they are used.

## Where things stand
- Directions marked active in `STATE.md` have researchers and runs. Look for results without a log entry.
- The limit is **7 subagents at once**, set and tested with the user. The user's other session rules: keep each run under about 30 minutes, 10 tests are a maximum, end the turn while researchers run, and report a closed direction in at most 5 plain sentences.
- `BLOCK_0.md` is answered: no. Do not use the order of `encounter_id` as a stand-in for time.
- The inventor was used once. All 4 of its ideas were taken up.
- **The user asked on 25 December 2026 to use the inventor again once most work is done,** for novel directions and interesting combinations. It was launched on 26 December 2026, after all directions had closed. It proposed 4 ideas; all became directions, listed at the end of `STATE.md`. Tell it what is new since its first round: the kernel opened into pairs, illnesses that are alike learned from the visits, different shapes of the visit counts for whether and when, the hidden route of early returns, what boosting adds, and the user's interest in kernel methods, PCA and kernel PCA. Choose the final model only after its ideas worth testing have been tested.

- Scripts with long training can set `KEEP_MODELS = True` (see `common/README.md`), so that a new check in `explain` needs no new training. The user asked that kept models are deleted when they are no longer needed: when a direction closes, run `python -m common.models` and delete what is left.

## Where the work stopped on 26 December 2026
- All directions are closed, logged and committed, including the four ideas of the inventor's second round. Nothing is running and no models are kept.
- Since then, two directions from the papers were closed on 27 December 2026 (missed patients, and balancing before splitting), and the final model was chosen and tested. **What is left is the report.**

## How the final model was chosen (done: the candidate below)

- Candidate: `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_two_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, urgency 0.489: naive Bayes and a kernel for each question.
- It ties on every check with `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_with_naive_bayes_smoothed_by_class_size__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`, which has three kinds of model. The candidate is preferred only because it is simpler, not because it scores better.
- **It has been verified and holds** (see "Verified" in its entry). A plain average of its two parts does as well as the learned join. If the final model gets another part or other inputs, verify what changed.
- Two models told which illnesses are alike rank `<30` better on all usual folds, but tie on urgency: `naive_bayes_and_kernel_ridge_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` (0.489, proposed by the researcher) and `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regressions__log_odds_of_models_told_which_diagnosis_codes_are_alike__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs` (0.490). Both were checked on new ways of recording and new folds. Neither is verified.
- Their k-means groups differ between the PC and the laptop and move urgency by about 0.001. Before choosing one: verify leaks, the fixed settings of the groups and scales, and several k-means starts, and train it on one named machine. Telling only the kernel for when needs no k-means, but was seen only inside `explain`.
- The test file was used on 27 December 2026 for the candidate, and once more afterwards for the closest contender, without changing the choice (`final/RESULT.md`). Do not use it again.

## Tools for writing the logs
In `.claude/log_tools/`, run from the project folder:
- `python3 .claude/log_tools/getrep.py <agent id> <out.md>` saves the last report of a subagent. If it reported twice, only the second one is taken.
- `python3 .claude/log_tools/putlog.py <report.md> <name>["=ROC-AUC <30"] ...` appends entries to the right log, fills the results table and warns about long Status lines. Headings must be `## <full name>`.
- `.venv/bin/python .claude/log_tools/flat.py <name part> [words]` prints averages over the folds of what `explain` saved. A short part of a name can pick the wrong file.
- `ed.py` has `learned(prefix, new)` and `state(prefix, text)` for replacing lines in `LEARNED.md` and `STATE.md`.
