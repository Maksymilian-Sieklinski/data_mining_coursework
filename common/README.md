# Shared code: how to use it

## Commands
Run them from the project folder.

| Command | What it does |
|---|---|
| `python -m common.run experiments/<name>.py --quick` | Runs 2 folds on 3,000 patients to find crashes. Shows and saves no scores |
| `python -m common.run experiments/<name>.py` | The real run. Waits in the queue, runs, saves, prints a summary |
| `python -m common.status` | What is running and waiting |
| `.venv/bin/python -m common.compare <name A> <name B>` | Score differences, and whether they get different patients right |
| `python -m common.table <name>` | Prints the finished Results section for the log. `--score "<score>"` adds the score of the hypothesis. Only the main agent needs it |
| `python -m common.setup_machines` | Installs the libraries on both machines. Only the main agent runs this |

- Runs use the PC first. If it has no free place, or its GPU is busy, they use the laptop (2 places).
  Quick checks use the laptop only when the PC cannot be reached.
- Each machine does one GPU run at a time. Set `GPU = True` only if the script really needs it.
- Always do the quick check first. It does not count as a test.
- **A quick check has only about 3,300 training rows** and 2 GB of memory. A script that takes a fixed
  number of rows must allow for fewer: `n = min(20_000, len(X_train))`. Otherwise the check fails
  although the script is correct.
- Start the real run as a background command: `cd <project folder> && python -m common.run ...`. The
  `cd` is needed each time, because a subagent's folder resets between commands. Add nothing after
  the run, since that can hide a failure.
- You are notified when it ends. If you have nothing else to do meanwhile, end your turn with a short
  message: the notification wakes you. Subagents give their final report only after all their runs
  have finished.
- To cancel a run, stop its background command.
- Editing a script after submitting it does not change the run already submitted.
- `common.run` also works for `explorations/` and `verifications/`.

## An experiment script
```python
NAME = "..."          # the full name, same as the file name
MOTIVATED_BY = "..."  # what led to this test, and why it was more useful now than the main alternative
MODE = "FOCUS"        # or "BROAD": what the researcher was in
HYPOTHESIS = "..."
COMPARE_TO = [...]    # full names of earlier experiments, or []
LECTURES = [...]
# Optional:
MEMORY_GB = 3         # stopped if it uses more; the largest possible is 42
GPU = False           # True to use the graphics card
KEEP_MODELS = False   # True to keep the trained models until you delete them
USES = [...]          # other experiments whose saved predictions this script loads

def fit(X_train, y_train):        # returns the model, any object
def predict(model, X):            # returns the classes, or (classes, scores)
def explain(folds):               # returns a dict with the numbers of the explanation tests
def rows_used(model):             # only if fit trains on some of the rows: their X_train.index values
```

- The constants must be written as plain values, because they are read without running the script:
  `COMPARE_TO = ["full_name"]`, not `[BASELINE]`. Otherwise the run is refused.
- `MOTIVATED_BY` and `MODE` are saved with the results, so that another agent can take over if this one is lost.
  A new experiment or exploration is refused without them.
- `X` is a pandas table without the ID columns. `y` holds `"NO"`, `">30"` or `"<30"`.
- Keep the index of `X_train`: the helpers use it to keep patients together.
- Scores from `predict` need 3 columns, in the order of `CLASSES`: `NO`, `>30`, `<30`.
- Without `rows_used`, the training score covers all training rows, even those never used.
- In `explain`, each fold has `number`, `model`, `X_train`, `y_train`, `X_valid`, `y_valid`,
  `predicted`, `class_scores` and `scores`. It can call `fit` again, for example on fewer rows.
- `explain` must also work with the 2 folds of a quick check.
- Models are not kept after a run unless the script sets `KEEP_MODELS = True`. To add a check to `explain`, run
  the experiment again: with the same data, folds and seeds it trains the same models.
- Set `KEEP_MODELS = True` if training takes more than about 10 minutes. A repeated run then loads the models
  instead of training them, as long as **only the function `explain` changed**: put new checks and their imports
  inside it. It trains again if anything else changed, or if it runs on the other machine. `kept_models` in the
  results says what happened. Models trained inside `explain` are not kept, and neither is anything `fit` stores
  outside the model it returns.
- **Delete kept models as soon as you are done with the experiment,** and before your final report:
  `python -m common.models --delete <name>`. `python -m common.models` lists what is still kept.
- Return everything you want to see: text printed by a script is not kept.
- If `fit` chooses settings, keep the chosen values and their inner scores in the model, and return them
  from `explain` for each fold. The log needs them.
- Each run has 2 cores. Random seeds are set before every fold, for PyTorch only if it is imported at
  the top of the script. Pass `SEED` to `np.random.default_rng` and to `random_state` yourself.

## Other scripts
- Exploration: `NAME`, `MOTIVATED_BY`, `MODE`, `QUESTION` and `explore(X, y)`, which returns a dict.
- Verification: `NAME`, `CONCLUSION` and `verify(X, y)`, which returns a dict.

Both receive the whole training file and may use the optional constants and the helpers.

## Helpers
```python
from common.data import CLASSES
from common.folds import SEED, inner_splits, outer_folds
from common.scores import all_scores, urgency_score
from common.predictions import load    # load("<name>"), if listed in COMPARE_TO or USES
```
- `inner_splits(X_train, y_train, n_splits=5)`: model selection inside `fit`. Returns positions for
  `.iloc`. Library options that split at random do not keep patients together.
- `outer_folds(X, y)`: the 5 folds of every experiment, for verifications.

## Other files
`Dataset/IDS_mapping.csv` and `Dataset/FeatureTable.xlsx` are on both machines. Scripts find them with
`Path(os.environ["READMISSION_PROJECT"]) / "Dataset/IDS_mapping.csv"`.

## Results
`results/<name>.json` holds every score for each fold, the averages, the differences, the confusion matrix, the
output of `explain`, the library warnings, the time, the memory and the machine. If a compared
experiment is run again, the stored differences are out of date: use `common.compare`.

- The scores are saved before `explain` runs. If it fails, the file is marked `"explanation_missing": true`.
  Correct `explain` and run the experiment again. A complete result is never replaced by such a file.
- Running a script again replaces its own results. A script cannot replace the results of another script.

The limits of each machine are in `common/machines.toml`.
