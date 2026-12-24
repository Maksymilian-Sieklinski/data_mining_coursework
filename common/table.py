"""Prints the Results section of an entry, ready for EXPERIMENTS.md. Changes no file.

    python -m common.table <name>
    python -m common.table <name> --score "ROC-AUC <30"     adds rows for the score in the hypothesis
"""
import argparse
import json

from common.run import CLASSES, ROOT, Problem, average


def cell(number, sign=False):
    return "n/a" if number is None else f"{number:{'+' if sign else ''}.3f}"


def row(*cells):
    return "| " + " | ".join(cells) + " |"


def table(result, extra_scores=()):
    folds = result["scores"]
    lines = [row("Score", "Average", *(f"Fold {i}" for i in range(1, 6))), "|---" * 7 + "|"]
    for score in ("urgency", *extra_scores):
        if score not in folds[0]:
            raise Problem(f"There is no score `{score}`. Choose from: {', '.join(folds[0])}")
        title = "Urgency score" if score == "urgency" else score
        values = [f[score] for f in folds]
        lines.append(row(f"{title}, validation", cell(average(values)), *map(cell, values)))
        lines.append(row(f"{title}, training", cell(average([f[score] for f in result["training_scores"]])), *"-----"))
        for name, change in result["differences"].items():
            values = change[score]
            lines.append(row(f"{title} minus `{name}`", cell(average(values), True), *(cell(v, True) for v in values)))

    lines += ["", row("Class", "Precision", "Recall", "F1", "F2", "ROC-AUC"), "|---" * 6 + "|"]
    mean = result["averages"]["validation"]
    for c in CLASSES:
        lines.append(row(c, *("-" if s == "F2" and c != "<30" else cell(mean[f"{s} {c}"])
                              for s in ("precision", "recall", "F1", "F2", "ROC-AUC"))))
    lines += ["", f"Macro-F1: {cell(mean['macro-F1'])}. Accuracy: {cell(mean['accuracy'])}.", "",
              row("Really is \\ Predicted as", *CLASSES), "|---" * 4 + "|"]
    lines += [row(c, *(f"{n:,}" for n in counts)) for c, counts in zip(CLASSES, result["confusion"])]
    if result.get("explanation_missing"):
        lines += ["", "**The explanation is missing: `explain` failed.**"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="python -m common.table")
    parser.add_argument("name")
    parser.add_argument("--score", action="append", default=[])
    options = parser.parse_args()
    path = ROOT / f"results/{options.name}.json"
    if not path.exists():
        raise Problem(f"There are no results for `{options.name}`.")
    result = json.loads(path.read_text())
    if result["kind"] != "experiment":
        raise Problem("Only experiments have a Results table.")
    print(table(result, options.score))


if __name__ == "__main__":
    try:
        main()
    except Problem as problem:
        raise SystemExit(f"FAILED: {problem}")
