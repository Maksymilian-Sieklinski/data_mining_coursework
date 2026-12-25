# Handover to the next session

Written on 25 December 2026. Read this after `CLAUDE.md`, `STATE.md` and `LEARNED.md`. Delete or update parts once they are used.

## Where things stand
- Nothing is running or waiting in the queue, and every finished result has a log entry.
- No researcher is active. The subagents of the old session cannot be resumed: start new ones from the plans below.
- The limit is **7 subagents at once**, set and tested with the user. The user's other session rules: keep each run under about 30 minutes, 10 tests are a maximum, end the turn while researchers run, and report a closed direction in at most 5 plain sentences.
- `BLOCK_0.md` is still open. It asks whether one exploration may use the order of `encounter_id`.
- The inventor was used once. All 4 of its ideas were taken up.

## Before a final model is chosen
- The best score is 0.4892, from `naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_logistic_regression_for_each_question__log_odds_of_the_three_models__cross_entropy_l2_penalty_towards_equal_weights__no_class_balancing__all_rows__chosen_cutoffs`.
- **It has not been verified.** A verifier must check its fixed settings and how much it depends on the way of recording.
- The test file has never been used.

## Direction: Two routes back to hospital (4 tests left)
1. **First:** the product of two chances for whether patients return, with corrections of administrative columns per destination for when. Log loss is better for the product on whether (0.6184 against 0.6202) and for the corrections on when (0.5321 against 0.5352). Compare with both parent models.
2. Is "not within reach" more than age? Rank patients who really died inside age groups (now 0.660 for the hidden chance, 0.654 for age alone), or let them teach that part directly.
3. The product together with a clock, in which a higher risk also means a sooner return.
4. Three parts instead of two: one network is still better on whether (0.6120).
- **Verifier needed** before the mixture of planned care and relapse is given up for good. Its weak point: C of relapse lay at the edge of its range in 4 folds.
- Code: `fit_story`, `compare_slopes` (first exploration), `fit_product`, `fit_reduced` (product experiment), `fit_strengths` (strength experiment). The gradients of `fit_product` and `fit_reduced` were not checked separately, and `fit_reduced` does not stop when it fails to converge.

## Direction: What the pairs of naive Bayes know (5 tests left)
1. **First:** do fitted combinations add as much to the networks and the two questions model as counted evidence does? If yes, those models only lack the combinations as inputs. If no, counting itself matters. Cheap: use held-out predictions and `joined` from the first exploration.
2. **Unfinished explanation** of the experiment with one-hot combinations: "Unexplained" needs two more tested reasons. (a) Counting estimates each table separately, fitting estimates about 9,400 correlated combinations together. (b) One weight shared by the classes is a stronger restriction than three. Add both to `explain` and run it again; this does not count as a new test.
3. Pair evidence makes the ranking of `<30` inside nursing homes worse on all folds (-0.0035). Let the weight of a pair differ there.
4. Counted evidence plus strongly penalised fitted combinations, with the penalty chosen on inner splits.
- Code: `joined`, `numbers`, `held_out`, `rows_behind`, `Cells`, `Combinations`, `train`.

## Direction: Discharge destination that does not fit the patient (5 tests left)
1. **First:** a finished script that was never run: `experiments/logistic_regressions_for_destination_and_readmission_then_logistic_regression__all_columns_one_hot_and_scaled_plus_chances_and_risk_with_weights_for_each_destination__cross_entropy_l2_penalty__no_class_balancing__all_rows__chosen_cutoffs.py`. Its hypothesis is fixed inside. It passed the quick check and may take more than 30 minutes. The combination already gained 0.0075 in an `explain` on the same folds, so its checks teach more than its score.
2. Four simple columns (age, number of diagnoses, days in hospital, earlier inpatient visits) with a weight per destination: 0.0037 inside `explain`, more than the chance of dying.
3. The 81 numbers inside a stronger model, such as products or a network.
- Do not rename or delete the first exploration on surprise or the experiment with chances and surprise: later scripts import them.
- Compare the chance of dying here with the hidden "within reach" part of the direction on two routes. Both say that signs of grave illness mean something else after a transfer.

## Direction: A model that carries over to new ways of recording (10 tests left)
**READ in code or results (not re-run)**
- The best model (`naive_bayes_and_perceptrons_and_logistic_regressions_by_question_then_...`) took about 80 s per fold for `fit` on the laptop. That is 4 rounds (3 inner splits and all rows) of its 3 parts. The 42 minutes came mostly from the six-kinds check in its `explain`.
- Rows per way: P-TO- 26,765; PSTO- 23,233; -STO- 16,312; --TO- 12,501; payer and source empty 4,329; weight recorded 2,835; payer and type empty, source filled 2,312; payer filled, source empty 1,656; P--O- 1,610.
- Its explain output saves weights, C and factors per fold, but not the intercepts. The joining model must therefore be fitted again.

**PLAN 1, first: exploration on the GPU.** Does the best model survive on new ways? It affects the final model most.
- Per fold: `fit_parts` and `fit_weights` once, then the 3 parts without each of the 9 ways, keeping joining weights and factors fixed. Compare known and never seen for each part, the plain average and the joined model, with and without "payer filled, source empty".
- Also learn a shift of returning and of timing from training patients of the way (a local repair), to split the loss into level and ranking.
- My expectation: the joined model stays above its parts but loses at least as much as naive Bayes (0.024).
- Time, estimated from the 80 s: about 20 s per round, so 45 rounds take 15 min plus 7 min of fitting, about 22 min before overheads. If too slow, split by folds or ways. A random-rows control nearly doubles it; run it separately or for the largest ways only.

**PLAN 2, processor only: naive Bayes with evidence counted inside patterns** (possibly novel).
- Evidence of a value = log(rows seen in class k / rows expected from the class shares of each pattern), plus one level per pattern. By my algebra, not run: an empty field gets evidence of about 0, a new pattern gets the average level, and one single pattern gives back ordinary naive Bayes except for smoothing.
- Pairs: expected counts from independence inside class and pattern.
- Controls: levels only, stratified counts only, and the same smoothing with one pattern.
- Fix caution 10, 300 pairs, penalty 0.001 (the settings already in `train_kind`); the full search is likely to exceed 30 min with the new-way check.

**PLAN 3, later ideas**
- Administrative columns only for whether, not for when.
- A switch: the best model for patterns with enough training rows, a robust one otherwise. It nearly keeps the known score by construction, so only the robust half is a finding.
- Cut-offs chosen on ways left out inside training. Clean nesting needs models without each pair of ways: 36 per fold, 180 in total. Feasible for logistic regression, too slow for the joined model.

**Reusable code** (names shortened; find with `grep -n "def "`)
- `explorations/ways_of_recording_never_seen...py`: `group_of` (the 9 ways and "other").
- `explorations/patterns_of_empty_fields...py`: `pattern_of`, `EMPTY`, `best`, `returning`, `timing`, `late_missing`, `losses`.
- `experiments/logistic_regression__all_columns_except_administrative...py`: `never_seen`, `inside_patterns`, `short`, `without`, `named`.
- `experiments/logistic_regression__named_values...pattern_of_empty_fields...py`: `Columns`, `own(average=True)` (average level for new patterns), `repaired`.
- `explorations/averages_of_different_kinds...py`: `train_kind(kind, X, y)` returns a predict function. `fit_parts` is in the plain-average experiment; `fit_weights` and `join` in the joined one.
- `experiments/categorical_naive_bayes...chosen_pairs_with_one_weight_each...chosen_cutoffs.py`: `prepare`, `with_pairs`, `pair_tables`, `fit_weights`.

**Traps**
- `train_kind` fixes naive Bayes at caution 10 and 300 pairs, while `models_that_tie__...` used the settings of each fold. Its 0.460 is therefore not exactly comparable; score the part again in the same run.
- Pooled ROC-AUC on new ways mixes 9 different models, so part of its fall is a difference of level. Always add `inside_patterns`.
- The new-way scores leave out the group "other". Score known ways on the same patients.
- Factors in those checks come from a fold's full training rows, including the left-out way. That is a small leak in "never seen", also in the existing numbers.
- Training the joining model on left-out predictions of other ways leaks too: those models saw the way being tested. Use it only as a diagnosis, or nest it.
- `own` stores fitted models by number of training rows, and `once` by row counts and first and last index. Two ways of equal size would collide; the current sizes differ, but check smaller subsets.
- Dropping administrative columns from the two questions part is not just `without(X)`: its timing question uses corrections and products of exactly those columns (`WHEN = ("administrative", 3.0)`). I did not check whether it runs without them.

## Tools for writing the logs
In `.claude/log_tools/`, run from the project folder:
- `python3 .claude/log_tools/getrep.py <agent id> <out.md>` saves the last report of a subagent. If it reported twice, only the second one is taken.
- `python3 .claude/log_tools/putlog.py <report.md> <name>["=ROC-AUC <30"] ...` appends entries to the right log, fills the results table and warns about long Status lines. Headings must be `## <full name>`.
- `.venv/bin/python .claude/log_tools/flat.py <name part> [words]` prints averages over the folds of what `explain` saved. A short part of a name can pick the wrong file.
- `ed.py` has `learned(prefix, new)` and `state(prefix, text)` for replacing lines in `LEARNED.md` and `STATE.md`.
