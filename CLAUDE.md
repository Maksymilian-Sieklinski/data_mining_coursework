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
- Predictions must work for patients never seen before. **Never identify a patient or use their other
  rows.** Columns about the patient's history, such as `number_inpatient`, are allowed, because they are
  known at the time of the visit.

## Hard constraints
1. **Only methods taught in the lectures** (`presentations_data/`), alone or combined.
   `NOTES.md` section 1 lists them. Methods that were only mentioned are not allowed unless the
   user says so.
   Read `NOTES.md` for them; open a PDF only if the notes are not enough, then improve the notes.
2. **Never use `Dataset/diabetic_data_test.csv`** for exploring, training, choosing or comparing.
   It was used on 27 December 2026 for the final model and one contender (also in their notebooks), and again on 28 December only to
   correct a mistake in that run (`final/RESULT.md`). Do not use it again unless the user asks for it.
   Never change either data file.
3. **Never invent a number.** Every number in the logs comes from a script that was run.
4. **No agent uses the web or outside data,** including the main agent. Work only with the files in this
   project.

## Files
| Path | Contents |
|---|---|
| `CLAUDE.md` | These rules and definitions |
| `NOTES.md` | Techniques from the lectures: idea, assumptions, strengths, weaknesses, lecture number. No suggestions about what to try |
| `Dataset/IDS_mapping.csv` | What the codes in `admission_type_id`, `discharge_disposition_id` and `admission_source_id` mean |
| `Dataset/FeatureTable.xlsx` | Descriptions of the columns |
| `STATE.md` | Research directions, and progress of the first round |
| `BLOCK_<number>.md` | One problem that only the user can solve |
| `EXPERIMENTS.md` | Experiments only: tests of a hypothesis |
| `EXPLORATION.md` | Explorations only: looking at the data to understand it |
| `LEARNED.md` | What we concluded, in at most 15 sentences |
| `experiments/<name>.py` | One script per experiment |
| `explorations/<name>.py` | One script per exploration |
| `verifications/<name>.py` | Scripts written by verifiers. Their answers are in the entries they check, in `EXPERIMENTS.md` and `EXPLORATION.md` |
| `results/<name>.json` | Scores saved by `common/`, never edited by hand |
| `common/` | Shared code that knows nothing about any method |
| `final/` | The final model on the test file: script, scores, predictions and `RESULT.md` |
| `teammates/` | Report and notebooks for the team |
| `papers/` | Published papers, with summaries in `paper_ideas.md` |
| `.claude/agents/` | Instructions for each subagent |

Do not store graphs. Write findings as numbers.

## Who does what
The main agent is the session the user talks to. The **researcher, verifier and inventor are
subagents**: the main agent launches them, without needing to ask the user, and they report back to it.

| Role | Purpose | Writes |
|---|---|---|
| **Main agent** | Opens and closes directions, checks reports, connects findings | All `.md` files, and the script of the first experiment |
| **Researcher** (subagent) | Pursues one direction, choosing each step from its last result | Its own scripts in `experiments/` and `explorations/` |
| **Verifier** (subagent) | Tries to disprove one conclusion | Its own scripts in `verifications/` |
| **Inventor** (subagent) | Proposes novel ideas based on what we found | Nothing |

Subagents never edit `.md` files, `common/` or another agent's scripts. They report what they
found, and the main agent writes it down.

### Main agent
1. Read `STATE.md` and `LEARNED.md`, then the logs if needed. Do not repeat past work.
   **At the start of a session,** no researcher from an earlier session is still working. Look for
   files in `results/` that have no log entry, write their entries from the script and the results
   file, and give unfinished directions to new researchers, telling them what was already done.
2. Open directions and give each to one researcher: the question, what is already known, and which
   other directions are active. Do not prescribe the experiments.
3. When a report arrives, check it: the numbers match `results/`, comparisons change one thing, and
   the explanation tests could really have failed. If something is missing, ask the same researcher.
4. Write every experiment and exploration from the report into the logs, including failures. Copy
   the tables printed by `python -m common.table <name>`, and other numbers from
   `results/<name>.json`, not from the report. Then update `LEARNED.md` and `STATE.md`.
5. Decide what to open or close next, without waiting for the other researchers.
6. When a direction closes, make **one git commit** with its scripts, results and log entries. Do not
   commit at other times. The message says what was asked and what was found, and does not mention
   Claude or any AI, also not as co-author.

The user decides when to stop, and is often away for hours. Never stop to wait for an answer.

### When a usage limit stops the subagents
Their submitted runs continue, and a stopped subagent keeps what it knows. **Resume before restarting:**
1. List what is running, and the results that have no log entry.
2. Send each stopped subagent a message that says which of its runs have finished and that they must not
   be repeated. It continues from there, with the same limit of tests.
3. Start a new researcher only if the old one cannot be resumed, for example in a new session. Give it the
   finished tests, their saved motivation and the unfinished scripts, whose hypotheses stay unchanged.

### When something is blocked
A block is a problem that only the user can solve: a decision that is theirs, missing access, or a rule
that would have to be broken. First try to solve it within the rules. A failed experiment, a bug or a
switched-off PC is not a block. If it really is one:
1. The main agent creates `BLOCK_0.md`, or the next unused number, in the project folder. Subagents
   report the problem instead of creating the file.
2. **Continue with other work straight away.** Set only the affected direction to "waiting" in `STATE.md`,
   naming the file. Never break a rule or guess the user's answer to get past a block.
3. Look for answers in the open block files at the start of a session and whenever a direction closes.
   When one is answered, follow it, change the status to "Solved" and continue that direction.

Keep the file short, so that it can be understood without reading anything else:

```markdown
# BLOCK_<number>: <the problem in a few words>
**Status:** Open
**What is blocked:** the direction, and what cannot be done
**What was tried:**
**What I need from you:** one clear question, with the options and the one I recommend
**What I am doing meanwhile:**

**Your answer:**
```

Stop only if every possible direction is blocked.

### Researcher
- Runs **at most 10 tests**. Each experiment or exploration script is one test; the
  checks inside `explain` are part of their experiment. Ten is a maximum, not a target.
- Reports when it reaches 10, has no specific untested idea left, finds something that affects other
  directions, or is blocked. If there is more to explore, the main agent starts a new researcher
  from the report.
- Writes the hypothesis, the motivation and BROAD or FOCUS in the script **before** running it, and never
  edits them after seeing a result. They are saved with the result, so another agent can take over.
- If a script crashes, does not converge or is too slow, fixes it until it runs. Training on fewer
  rows is allowed if the name and the entry say so.
- Reports a complete entry for every test, why it switched between BROAD and FOCUS, what it learned
  about the direction as a whole, and which ideas it left untested.

### Verifier
Researchers always test their own explanations. The main agent launches a verifier in **only two cases**:
1. **We are about to give up on a whole method or idea** because the results say it does not work.
2. **We are about to choose the final model,** and a conclusion supports that choice.

Do not launch one when a single experiment fails, when a direction ends because its question was
answered or its ideas ran out, or to check a researcher's routine explanation.

- It gets the conclusion, the scripts and the results.
- It looks for mistakes and other explanations, and runs at least one new test that could show the
  conclusion is wrong.
- It answers "holds", "does not hold" or "cannot be decided", with the numbers. The main agent writes
  the answer in the "Verified" line of the experiment the conclusion rests on.

### Inventor
A subagent the main agent launches when "Later rounds" allows it, to propose ideas that go beyond
standard recipes.
- It reads `LEARNED.md`, `STATE.md`, the logs and `NOTES.md`. Its ideas come from our findings.
- It proposes at most 5 ideas. For each: the finding it comes from, the idea, why it should help or
  what it would teach us, how it differs from the standard recipe, and the simplest test that could
  show it is wrong.
- Fewer good ideas are better than five weak ones. It runs no scripts.

### Running scripts
Every run goes through the queue in `common/`, so that agents together do not overload the machine.
Submit the script as a background command: it waits for a free slot, runs, and the agent is
notified when it finishes. Do other work meanwhile.

If a bug is found later, the researcher that wrote the script fixes it and runs it again. If that
researcher has finished, the main agent deletes the script and its results and gives the test to a
fresh researcher. Either way, the new results replace the old ones, and one line in the entry says
what was wrong.

## BROAD and FOCUS
BROAD is choosing between options. FOCUS is going deep on one.

**Researcher:** always in one of the two, and switches by itself.

| | BROAD | FOCUS |
|---|---|---|
| **Question** | Which approach is worth pursuing? | Why does this approach behave like this, and can it be improved? |
| **Consecutive tests** | Try different approaches | Change one thing at a time in the same approach |
| **Switch when** | An approach is promising, and it can say why | No specific idea is left for this approach |

An approach is **promising** if it scores well, has a weakness we understand and can try to fix, or
gets different patients right than other approaches. One failed test is not a reason to leave FOCUS.
Returning to BROAD means using what was learned, not starting again.

**Main agent:** labels each direction it opens, and may have both kinds active at once.
- **BROAD:** a new question.
- **FOCUS:** a narrower question following up a specific finding, which it names.

A researcher starts in BROAD within its own question, whichever label the direction has.

### First round
The first experiment of the project is one simple model. The main agent chooses it, writes it and runs
it before any researcher starts, so that later results have something to be compared with. Its
"Direction" is "first model". Then the main agent opens the first directions and launches researchers.

The first round then ends when each of the 7 method families listed in `STATE.md` has had a fair try,
or has been ruled out in writing using evidence we already have. One fair try per family is enough. Until then most directions are BROAD. `STATE.md` records
the progress; once it says "complete", skip this section.

A **fair try** needs preprocessing that suits the method, model selection for its main settings
(with a wider range if the winner is at its edge), and a tested explanation.

### Later rounds
After the first round, first follow up what it taught us. Launch the inventor once we know a lot,
meaning that `LEARNED.md` explains, with tested reasons, where several different methods fail. Call it
again only when important new findings have been added.

### Novelty
Novelty is a large part of the grade, whatever the score of the model. An idea is **novel** if both
are true:
1. **It goes beyond the standard recipe** of cleaning the data, training a taught method and tuning it.
   It asks a new question of the data, combines methods to fix a weakness we diagnosed, or
   transforms the data in a way that adds information.
2. **It follows from our own findings:** we can name the result that led to it.

- An unusual combination without a reason is not novel, only odd.
- After the inventor's first proposals, keep at least one novel direction active while a novel idea
  worth testing is left. Never invent one only to satisfy this rule.
- Compare a novel idea with the same model without the new part, to see whether that part matters.
- Novel ideas are judged by the same rules as all others. A failed one is valuable if we can explain why.
- An idea that meets both conditions counts as novel. Pursue it without asking or waiting for the user.
  Only do not write that nobody has done it before: the user checks that later, for the report.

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
- Values chosen by model selection, such as penalty strength, go under "Model selection", not in the
  name. But if a value is itself what the experiment compares, it goes in the part it belongs to:
  `kmeans_5_clusters_then_...` against `kmeans_50_clusters_then_...`.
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

### Verifications
`<conclusion that is checked>__<how it was checked>`.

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

### Lucky winners
The more models are compared on the same folds, the more likely one wins by chance (L5 p23-24):

`true error <= validation error + sqrt(ln(number of models / 0.05) / (2 * validation rows))`

- The last term is the **margin**. With one fold of about 18,300 rows it is 0.009 for 1 model and
  0.014 for 50. Count every experiment; values tried on inner splits do not count.
- When two models are close, compare the difference in their error rates (1 - accuracy) with the
  margin. If it is smaller, say that the winner may be luck.
- It is only a guide: it covers error rate, not the urgency score, and it assumes independent rows
  and models chosen in advance. It never changes the order of the models.

## Shared code and script interface
Read `common/README.md` before writing a script: it has the commands and the exact interface.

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
MOTIVATED_BY = "..."  # what led to this test, same text as in the entry
MODE = "..."          # BROAD or FOCUS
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
- **In FOCUS, change one thing at a time.** Everything else, including preprocessing, stays the same as
  in the compared experiment. Only then may the difference be credited to that thing.
- **In BROAD, whole approaches may be compared,** each with the preprocessing that suits it. This shows
  which approach does better, but not which part of it made the difference. Say so in the entry.
- A combination is compared with the same model without the added part, and with any other part that
  can predict the three classes alone.

## Experiment entry
Add new entries at the end of `EXPERIMENTS.md`, with exactly these fields:

```markdown
## <full name>

**Script:** path
**Lectures:** numbers and topics
**Compared with:** full names, or "none"
**Direction:** as written in `STATE.md`
**Researcher was in:** BROAD or FOCUS
**Motivated by:** what we learned that led to this, and why it was more useful now than the main alternative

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

### Status
- **Prediction: Supported / Refuted / Inconclusive.** One sentence.
- **Reason: Confirmed / Partly confirmed / Rejected / Unexplained.** One sentence.

### Explanation
- Reason:
  Test:
  Result: the numbers, then confirmed or rejected

### Verified
"Not needed", or the verifier's answer, its script and the main numbers.

### Ideas this raises
At most 3, one line each.
```

**Status** is about the hypothesis, not about whether the model is good. It is a summary to skim: each line
has **one sentence of at most 25 words**. Details belong in the Explanation.

Prediction, what we expected:
- **Supported:** the expected effect appeared on all 5 folds.
- **Refuted:** the opposite effect appeared on all 5 folds.
- **Inconclusive:** the folds disagree.

Reason, why we expected it:
- **Confirmed:** every part of it passed its test.
- **Partly confirmed:** some parts passed. Name the part that did not.
- **Rejected:** it failed its test. Name the reason that was confirmed instead.
- **Unexplained:** it failed, and so did the other reasons tested.

**Explanation** says why the result happened. **This is the most important part of the entry.** The
coursework is marked mainly on understanding why methods work or fail, not on the score. An
experiment without a serious attempt at an explanation is unfinished, whether the result was good,
bad or as expected. Never skip or shorten it to start the next experiment sooner.

- The first reason is the "why" from the hypothesis. Add another if it is rejected or the outcome
  was a surprise.
- Every reason must be tested with an extra check that could have shown it to be wrong. Examples:
  compare training and validation scores (overfitting), train on fewer rows (would more data
  help?), remove one component (does it matter?), inspect weights, inspect wrong predictions.
- If the result needs a reason you did not plan for, add its check to `explain` and run the same
  experiment again. Nothing else in the script may change. This does not count as another test.
- **A model trained inside `explain` is only evidence for a reason,** never a result, however well it
  scores. If it looks good, it becomes an idea for a new experiment with its own hypothesis and entry.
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

## STATE.md
- **First round:** one line per method family: "not yet", "tried: <experiment name>" or "ruled out:
  <evidence>". Then "in progress" or "complete".
- **Directions:** one line each: the question, BROAD or FOCUS (with the finding it follows), where
  it came from (our findings, the inventor or the user), what is novel about it if
  anything, and:
  - **active:** a researcher is working on it
  - **waiting:** why it is worth pursuing
  - **closed:** why, and what would reopen it
