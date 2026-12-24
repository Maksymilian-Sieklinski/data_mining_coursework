"""Compares two finished experiments, including whether they get different patients right.

    .venv/bin/python -m common.compare <name A> <name B>
"""
import argparse
import json

from common.data import CLASSES
from common.predictions import load
from common.run import differences, line


def main():
    parser = argparse.ArgumentParser(prog="python -m common.compare")
    parser.add_argument("a")
    parser.add_argument("b")
    names = parser.parse_args()
    with open(f"results/{names.a}.json") as file:
        result = json.load(file)
    print(f"A = {names.a}\nB = {names.b}\n\nA minus B: average | folds 1 to 5")
    for score, values in differences(result, names.b).items():
        print(line(score, values, sign=True))

    a, b = load(names.a), load(names.b)
    if not a.index.equals(b.index) or not (a["real"] == b["real"]).all():
        raise SystemExit("The two experiments were not scored on the same rows.")
    a_right, b_right = a["predicted"] == a["real"], b["predicted"] == b["real"]
    print("\nReally is | rows | both right | only A right | only B right | both wrong")
    for name in [*CLASSES, "any"]:
        rows = (a["real"] == name) | (name == "any")
        counts = [rows, rows & a_right & b_right, rows & a_right & ~b_right,
                  rows & ~a_right & b_right, rows & ~a_right & ~b_right]
        print(f"{name} | " + " | ".join(str(int(c.sum())) for c in counts))
    print(f"\nSame prediction on {(a['predicted'] == b['predicted']).mean():.1%} of rows")


if __name__ == "__main__":
    main()
