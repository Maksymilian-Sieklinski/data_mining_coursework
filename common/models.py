"""Keeps the trained models of an experiment for a while, so that a new check in `explain` needs no new training.

    python -m common.models                    lists what is kept, on every machine
    python -m common.models --delete <name>    deletes the kept models of one experiment, on every machine

Used by common.worker if a script sets KEEP_MODELS = True. Models stay on the machine that trained them.
"""
import argparse
import ast
import hashlib
import os
import re
import sys
from pathlib import Path

from common.machines import MachineUnavailable, load as load_machines

FOLDER = "saved_models"


def _tree(path, without_explain=False):
    tree = ast.parse(Path(path).read_text())
    if without_explain:
        tree.body = [s for s in tree.body if not (isinstance(s, ast.FunctionDef) and s.name == "explain")]
    return tree


def _imported(tree):
    """The project files a script imports, also inside functions."""
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        for name in names:
            path = Path(name.replace(".", "/") + ".py")
            if path.exists():
                yield path


def fingerprint(script, environment):
    """Changes if anything that can affect training changes: the script except `explain`, the project files
    it imports, the libraries or the saved predictions it may load."""
    tree = _tree(script, without_explain=True)
    parts, waiting, seen = [environment, ast.dump(tree)], [Path("common/worker.py"), *_imported(tree)], set()
    while waiting:
        path = waiting.pop()
        if path not in seen:
            seen.add(path)
            waiting += _imported(_tree(path))
    parts += [f"{p} {p.read_text()}" for p in sorted(seen)]
    parts += [f"{p.name} {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in sorted(Path("results/predictions").glob("*.npz"))]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


class Store:
    """The kept models of one experiment on this machine."""

    def __init__(self, name, script, environment):
        self.folder = Path(os.environ["READMISSION_PROJECT"]) / FOLDER / name
        self.key = fingerprint(script, environment)
        self.notes = {}

    def path(self, fold):
        return self.folder / f"{self.key}_fold{fold}.joblib"

    def get(self, fold):
        """The kept model, or None if there is none or it cannot be read."""
        import joblib
        if not self.path(fold).exists():
            return None
        try:
            model = joblib.load(self.path(fold))
        except Exception as problem:
            print(f"fold {fold}: the kept model cannot be read: {problem!r}", flush=True)
            return None
        self.notes[fold] = "loaded, not trained again"
        return model

    def put(self, fold, model):
        """Keeps the model. A model that cannot be kept never stops the run."""
        import joblib
        temporary = self.path(fold).with_suffix(".new")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            for old in self.folder.glob(f"*_fold{fold}.joblib"):
                old.unlink()    # trained by an earlier form of the script
            joblib.dump(model, temporary)
            temporary.replace(self.path(fold))
            self.notes[fold] = f"trained and kept, {self.path(fold).stat().st_size / 1e6:.0f} MB"
        except Exception as problem:
            temporary.unlink(missing_ok=True)
            self.notes[fold] = f"trained, could not be kept: {problem!r}"[:300]


def main():
    parser = argparse.ArgumentParser(prog="python -m common.models")
    parser.add_argument("--delete", metavar="NAME")
    name = parser.parse_args().delete
    if name is not None and not re.fullmatch(r"[A-Za-z0-9_]+", name):
        sys.exit("FAILED: give the full name of one experiment.")
    failed = False
    for machine in {m.project: m for m in load_machines()[0]}.values():
        place = f"{machine.project}/{FOLDER}"
        try:
            machine.call(["mkdir", "-p", place], timeout=60)
            if name:
                machine.call(["rm", "-rf", f"{place}/{name}"], timeout=60)
            print(f"{machine.name}:\n{machine.call(['du', '-h', place], timeout=60).decode()}")
        except MachineUnavailable as problem:
            failed = True
            print(f"{machine.name}: not reached, so nothing was deleted or listed there: {problem}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
