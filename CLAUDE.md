# Predicting hospital readmission of diabetic patients

Coursework research project. Claude runs experiments mostly on its own; the user later reads
the results and proposes directions. The goal is **depth of understanding, not the highest score**:
the brief marks the reasoning, including why methods fail.

## The problem
- Predict `readmitted` for one hospital visit. The final output is always one of three classes:
  `NO`, `>30` (readmitted after 30 days), `<30` (readmitted within 30 days).
- Models with several stages are allowed if they end in these three classes.
- Training classes: NO 49,355 (54%), >30 31,989 (35%), <30 10,245 (11%).
- Missing a real `<30` patient is worse than a false alarm: the patient may come to harm.
- Predictions must work for patients never seen before. Never use patient-specific information,
  such as the outcome of the same patient's other visits.

## Hard constraints
1. **Only methods taught in the lectures** (`presentations_data/`), alone or combined.
   `NOTES.md` section 1 lists them. Methods that were only mentioned are not allowed unless the
   user says so.
   Read `NOTES.md` for them; open a PDF only if the notes are not enough, then improve the notes.
2. **Never use `Dataset/diabetic_data_test.csv`** for exploring, training, choosing or comparing.
   It is used once, for the final model, and only when the user asks for it.
   Never change either data file.
3. **Never invent a number.** Every number in the logs comes from a script that was run.

## Files
| Path | Contents |
|---|---|
| `CLAUDE.md` | These rules and definitions |
| `NOTES.md` | Techniques from the lectures: idea, assumptions, strengths, weaknesses, lecture number. No suggestions about what to try |
| `EXPERIMENTS.md` | Experiments only: tests of a hypothesis |
| `EXPLORATION.md` | Explorations only: looking at the data to understand it |
| `LEARNED.md` | What we concluded, in at most 15 sentences |
| `experiments/<name>.py` | One script per experiment |
| `explorations/<name>.py` | One script per exploration |
| `results/<name>.json` | Scores saved by `common/`, never edited by hand |
| `common/` | Shared code that knows nothing about any method |

Do not store graphs. Write findings as numbers.

## Workflow
1. Read `LEARNED.md`, then the relevant parts of `NOTES.md` and the logs. Do not repeat past work.
2. Choose an experiment or an exploration (see "Research broadly").
3. For an experiment, write its entry up to and including the hypothesis **before** running.
4. Run it. If it crashes, does not converge or is too slow, fix it until it runs.
   Training on fewer rows is allowed if the name and the entry say so.
5. Complete the entry, including the tests of the explanation.
6. Update `LEARNED.md`.
7. Continue with the next one. The user decides when to stop.

Record everything that was run, including what did not work. Never edit a hypothesis after
seeing a result. If a bug is found later, fix it, rerun, replace the results and add one line
saying what was wrong.

### Research broadly
The aim is to understand the whole problem, not to polish one idea.

**Areas.** Every experiment belongs to exactly one area: the area of **the thing it changes**
compared with the earlier experiment. For example, filling missing values differently in an
existing model belongs to input features. An experiment compared with nothing belongs to the area of its model.

1. Linear and polynomial regression, with their penalties
2. Logistic regression
3. Naive Bayes
4. Kernel methods
5. Clustering
6. Dimensionality reduction
7. Neural networks
8. Input features: missing values, grouping of categories, new features
9. Class imbalance and final class choice
10. Structure: several stages, or several models working together

**Stage 1: cover every area.**
- Start with explorations of the target, the missing values and the main groups of columns.
- The first experiment is a simple logistic regression, as a baseline for the others.
- Then do one **fair try** in every area before doing a second one in any area.

A try is fair only if all three are true:
1. The preprocessing suits the method, for example scaled numbers for methods using distances.
2. Its main settings were chosen by model selection. If the winner is the smallest or largest
   value tried, the range was extended, unless the value cannot go further.
3. Its Explanation is complete.

**Stage 2: go deeper where there is a reason.**
- Every new experiment comes from something specific: a tested explanation, an exploration, a
  combination of earlier findings, or a request from the user. "Motivated by" in the entry names
  it. "It might score higher" is not a reason.
- At most 3 experiments in a row in one area. The next one is then in the area with the fewest
  experiments that still has an untested idea.
- After 2 experiments in a row in one area without a better model, leave that area. Return only
  with a new reason that came from elsewhere.
- Do not run an experiment that only changes the values tried for a setting. That is model
  selection and belongs inside one experiment.
- After an "Unexplained" result, do an exploration of that question next.

A direct request from the user overrides these limits.

### When the user's request does not fit the problem
Say that it does not fit, explain why, and propose what would. Do not silently run a substitute.
Wait for the user's choice on that idea, and continue with other work meanwhile.

## Names
The script, the results file and the log heading use exactly the same name. Always refer to other
experiments by full name. Codes (`E07`), versions (`v2`) and words such as "improved" or "test"
are forbidden. Someone who has not read the entry must be able to say what was trained.

### Experiments
`<model>__<input features>__<training objective>__<class imbalance>__<training rows>__<final class choice>`

All six parts are always written, separated by two underscores:

| Part | Meaning | Examples |
|---|---|---|
| Model | What is trained; join combined methods with `_then_` | `logistic_regression`, `<first method>_then_<second method>` |
| Input features | Columns used and how they were transformed | `all_columns_one_hot_and_scaled` |
| Training objective | The loss, plus the type of penalty | `cross_entropy_no_penalty`, `squared_error_l2_penalty` |
| Class imbalance | What is done about the classes' different sizes | `no_class_balancing`, `balanced_class_weights`, `oversampled_rare_classes` |
| Training rows | Which rows the model is trained on | `all_rows`, `random_20000_rows` |
| Final class choice | How model output becomes one class | `most_probable_class`, `chosen_cutoffs` |

- For combined methods, the last four parts describe the final classifier. Setup covers the rest.
- Tuned values, such as penalty strength, go under "Model selection", not in the name.
- Beware of library defaults: scikit-learn's logistic regression applies an L2 penalty unless it
  is turned off. The name must state what really happened.

A seventh part, `__other_<description>`, is **forbidden unless all three are true**:
1. Without it, two different experiments would have the same name, or the name would mislead.
2. The information truly fits none of the six parts.
3. It is a choice about the method, not a comment, reason, result, tuned value or version.

If it is used, Setup must contain the line "`other` was needed because ...". Most experiments
never need it.

### Explorations
`<what was examined>__<how it was examined>`, for example
`readmission_classes__by_number_of_earlier_inpatient_visits`.

## Validation
- 5-fold cross-validation on the training file: train on 4 folds, score on the fifth, rotate.
- All visits of one patient are in the same fold, so no validation patient appears in training.
- Every experiment uses the same folds and the same random seed.
- **Nothing is learned from the validation fold.** Averages, scaling, category lists, filling of
  missing values, clusters and so on are calculated on the training folds, then applied to it.
- If a script chooses a value (model selection), it splits its own training rows again with the
  helper from `common/`. Those inner scores only make the choice; they are never reported as results.

## Scores
For one class:
- **Precision:** of the patients predicted as this class, the share that is right.
- **Recall:** of the patients really in this class, the share that was found.
- **F1:** combines precision and recall equally.
- **F2:** combines them, but one missed case counts as much as four false alarms.
- **ROC-AUC:** the chance that a random patient of this class gets a higher score for the class
  than a random patient outside it. 0.5 is guessing. It does not depend on the final class choice.

**Urgency score** = average of F2 for `<30`, F1 for `>30` and F1 for `NO`. It is the main score.
The 4-to-1 ratio is our judgement and must not be changed after seeing results.

| Reference strategy | Urgency score | Macro-F1 | Accuracy |
|---|---|---|---|
| Always predict NO | 0.23 | 0.23 | 0.54 |
| Guess randomly, using the class shares | 0.33 | 0.33 | 0.42 |

**"Better"** means a higher urgency score on **all 5 folds**. Otherwise write "no clear
difference". Always report the size of the difference too.

`common/` calculates, for every experiment:
1. Urgency score, validation: average and each fold. This alone decides which model is better.
2. Urgency score, training: average.
3. Urgency score difference from each compared experiment: average and each fold.
4. Precision, recall, F1 and ROC-AUC for each class, and F2 for `<30`: averages over the folds.
   If the model gives no scores to rank patients by, ROC-AUC is "not available".
5. Macro-F1 (average of the three F1 scores) and accuracy: averages.
6. Confusion matrix: counts added over the 5 validation folds.

All except number 2 are measured on validation folds. If a hypothesis is about another score,
that score is also reported and compared on each fold.

## Shared code and script interface
`common/` loads the data, provides the folds, calls the script, calculates the scores and saves them
to `results/<name>.json`. It contains no preprocessing, tuning or other method choices.

- It removes `encounter_id` and `patient_nbr` before a script sees the data, and uses `patient_nbr`
  only to keep patients together. It changes nothing else.
- It keeps the original text: `?` means missing, but `None` in `A1Cresult` and `max_glu_serum`
  means the test was not done.
- It finds compared experiments through their names in `COMPARE_TO`, reads their results files and
  subtracts fold by fold. If one is missing, it stops and says which experiment to run first.

Each experiment script provides:

```python
NAME = "..."          # the full name
HYPOTHESIS = "..."    # same text as in the entry
COMPARE_TO = [...]    # full names of earlier experiments, or an empty list
LECTURES = [...]      # lecture numbers

def fit(X_train, y_train): ...   # preprocessing, model selection and training; returns the model
def predict(model, X): ...       # returns the classes, and scores per class if available
def explain(...): ...            # the tests used in the Explanation field
```

Preprocessing is free, but the name summarises it and Setup describes it fully, including what
happens to missing values. Columns holding codes, such as `admission_type_id`, are categories,
not quantities.

## Comparing experiments
- Change one thing at a time. Everything else, including preprocessing, stays the same as in the
  compared experiment.
- A combination of methods is compared with each method it combines.

## Experiment entry
Add new entries at the end of `EXPERIMENTS.md`, with exactly these fields:

```markdown
## <full name>

**Script:** path
**Lectures:** numbers and topics
**Compared with:** full names, or "none"
**Area:** one of the 10 areas
**Motivated by:** the earlier finding, exploration or user request that led to this, or "covering the area" in stage 1

### Hypothesis
- What we expect: a named score and a direction that can be checked on each fold
- Why we expect it:
- What result would prove it wrong:

### Setup
- Input features: which columns, and how they were transformed
- Model: what it is; if methods are combined, how they connect
- Training choices: each one, and why it was made
- Rows used: all, or how many and why

### Model selection
- What was being chosen:
- Values tried:
- How the winner was picked:
- Winner in each of the 5 folds:
(or "Nothing was chosen")

### Results
| Score | Average | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|
| Urgency score, validation | | | | | | |
| Urgency score, training | | - | - | - | - | - |
| Urgency score minus <compared experiment> | | | | | | |

(one "minus" row per compared experiment; if the hypothesis is about another score, add the
same validation and "minus" rows for that score)

| Class | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| NO | | | | - | |
| >30 | | | | - | |
| <30 | | | | | |

Macro-F1: ... Accuracy: ...

| Really is \ Predicted as | NO | >30 | <30 |
|---|---|---|---|
| NO | | | |
| >30 | | | |
| <30 | | | |

### Status: Supported / Refuted / Inconclusive
One sentence linking the results to the hypothesis.

### Explanation
- Reason:
  Test:
  Result: the numbers, then confirmed or rejected

### Ideas this raises
At most 3, one line each.
```

**Status** is about the hypothesis, not about whether the model is good:
- **Supported:** the expected effect appeared on all 5 folds.
- **Refuted:** the opposite effect appeared on all 5 folds.
- **Inconclusive:** the folds disagree.

**Explanation** says why the result happened. **This is the most important part of the entry.** The
coursework is marked mainly on understanding why methods work or fail, not on the score. An
experiment without a serious attempt at an explanation is unfinished, whether the result was good,
bad or as expected. Never skip or shorten it to start the next experiment sooner.

- The first reason is the "why" from the hypothesis. Add another if it is rejected or the outcome
  was a surprise.
- Every reason must be tested with an extra check that could have shown it to be wrong. Examples:
  compare training and validation scores (overfitting), train on fewer rows (would more data
  help?), remove one component (does it matter?), inspect weights, inspect wrong predictions.
- Link the reason to the method's assumptions in `NOTES.md` where possible, for example "naive Bayes
  counts correlated columns twice".
- Say only what the check shows. A confirmed reason is supported by evidence, not proven.
- Keep rejected reasons, one line each: `**Overfitting:** rejected. <numbers and what they show>`
- "Unexplained" is allowed only after 3 clearly different reasons were tested and rejected. Then
  write what has been ruled out, and add the open question to `LEARNED.md`.

## Exploration entry
Add new entries at the end of `EXPLORATION.md`. Use only the training file. What an exploration
finds is an idea; an experiment must test whether it helps prediction.

```markdown
## <name>

**Script:** path
**Question:** what we want to understand
**What was done:** columns, rows and method used
**What we saw:** the numbers
**What this does not show:** limits of the finding
**Ideas this raises:** at most 3, one line each
```

## LEARNED.md
- At most 15 bullets, one sentence each, naming the experiment or exploration behind it.
- Edit, merge or replace bullets instead of only adding. Remove what later work contradicts.
- Below them, at most 5 open questions, one sentence each.
- The last line gives the number of experiments done in each of the 10 areas.
