"""Runs a script through the queue and saves its results.

    python -m common.run experiments/<name>.py            the real run
    python -m common.run experiments/<name>.py --quick    checks for crashes, saves nothing

Works the same for explorations/ and verifications/. Standard library only, so any Python 3.11+
can start it; the script itself runs in the project's environment.
"""
import argparse
import ast
import hashlib
import io
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

from common import jobs
from common.machines import ROOT, MachineUnavailable, load
from common.supervise import (FINISHED, LOST_CONTACT, SCRIPT_FAILED, TOO_MUCH_MEMORY, WRONG_ENVIRONMENT)

KINDS = {"experiments": "experiment", "explorations": "exploration", "verifications": "verification"}
CONSTANTS = ["NAME", "MOTIVATED_BY", "MODE", "HYPOTHESIS", "QUESTION", "CONCLUSION", "COMPARE_TO", "LECTURES", "MEMORY_GB",
             "GPU", "USES"]
REQUIRED = {"experiment": ["NAME", "HYPOTHESIS", "COMPARE_TO", "LECTURES"], "exploration": ["NAME", "QUESTION"],
            "verification": ["NAME", "CONCLUSION"]}
REASONING = ["MOTIVATED_BY", "MODE"]    # saved with the results, so that they outlive the agent that wrote them
CLASSES = ["NO", ">30", "<30"]
SHOWN = 15_000    # characters of the explanation shown on screen
SETUP = "Run `python -m common.setup_machines` first."


class Problem(Exception):
    """Something the author of the script must know about."""


def read_settings(path, kind):
    """Reads the constants at the top of a script without running it."""
    settings = {}
    for statement in ast.parse(path.read_text()).body:
        targets = statement.targets if isinstance(statement, ast.Assign) else [getattr(statement, "target", None)]
        for name in (t.id for t in targets if isinstance(t, ast.Name) and t.id in CONSTANTS):
            try:
                settings[name] = ast.literal_eval(statement.value)
            except (ValueError, TypeError):
                raise Problem(f"{name} must be written as a plain value, without variables or calculations.")
    missing = [name for name in REQUIRED[kind] if name not in settings]
    if missing:
        raise Problem(f"The script must define {', '.join(missing)}.")
    # Scripts that already have results may be older than this rule, and can still be run again.
    if kind != "verification" and not (ROOT / f"results/{settings['NAME']}.json").exists():
        missing = [name for name in REASONING if not str(settings.get(name, "")).strip()]
        if missing:
            raise Problem(f"The script must define {', '.join(missing)}. See common/README.md.")
    if settings.get("MODE", "BROAD") not in ("BROAD", "FOCUS"):
        raise Problem('MODE must be "BROAD" or "FOCUS".')
    return settings


def check_owner(name, script):
    """Stops a script from replacing the results of another one, for example after copying it."""
    path = ROOT / f"results/{name}.json"
    if path.exists():
        owner = json.loads(path.read_text())["script"]
        if owner != script:
            raise Problem(f"The results of `{name}` belong to {owner}. Change NAME in {script}.")


def freeze(folder, needed):
    """Copies all code and the needed earlier results, so later edits cannot affect this run."""
    for part in ("common", *KINDS):
        for source in (ROOT / part).glob("*.py"):
            (folder / part).mkdir(parents=True, exist_ok=True)
            shutil.copy(source, folder / part)
    (folder / "results/predictions").mkdir(parents=True)
    for name in needed:
        if not (ROOT / f"results/{name}.json").exists():
            raise Problem(f"There are no results for `{name}`. Run it first.")
        shutil.copy(ROOT / f"results/{name}.json", folder / "results")
        saved = ROOT / f"results/predictions/{name}.npz"
        if saved.exists():
            shutil.copy(saved, folder / "results/predictions")


def send(machine, source, target):
    package = io.BytesIO()
    with tarfile.open(fileobj=package, mode="w") as archive:
        archive.add(source, arcname=".")
    machine.call(["mkdir", "-p", target])
    machine.call(["tar", "-C", target, "-xf", "-"], data=package.getvalue())


def fetch(machine, source, target):
    package = machine.call(["tar", "-C", source, "-cf", "-", "output"])
    with tarfile.open(fileobj=io.BytesIO(package)) as archive:
        archive.extractall(target, filter="data")


def execute(machine, slot, folder, job):
    """Runs the job on the machine and returns the supervisor's exit code. Its output is then in
    `folder/output`. Raises MachineUnavailable if another machine should be tried."""
    shutil.rmtree(folder / "output", ignore_errors=True)
    (folder / "job.json").write_text(json.dumps({**job, "slot": slot, "project": machine.project}))
    place = str(folder)
    if machine.ssh:
        place = f"{machine.project}/jobs/{folder.name}_{uuid.uuid4().hex[:6]}"
        send(machine, folder, place)
    command = machine.command([machine.python, "-m", "common.supervise"], folder=place)
    messages = folder / "supervisor.txt"
    try:
        with open(messages, "w") as output:
            run = subprocess.Popen(command, cwd=folder, stdin=subprocess.PIPE, stdout=output,
                                   stderr=subprocess.STDOUT)
        try:
            while run.poll() is None:
                try:
                    run.stdin.write(b".")    # sign of life
                    run.stdin.flush()
                except BrokenPipeError:
                    pass
                try:
                    run.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            try:
                run.stdin.close()    # if it is still running, this makes the supervisor stop it
            except BrokenPipeError:
                pass
            try:
                run.wait(timeout=20)
            except subprocess.TimeoutExpired:
                run.kill()
        code = run.returncode
        if code == WRONG_ENVIRONMENT:
            raise Problem(f"{machine.name}: the libraries differ from the laptop's. {SETUP}")
        if code not in (FINISHED, SCRIPT_FAILED, TOO_MUCH_MEMORY):
            said = messages.read_text(errors="replace").replace("\0", "").strip()[-500:]
            reason = "lost contact" if code == LOST_CONTACT else f"stopped with code {code}: {said}"
            if machine.ssh:
                raise MachineUnavailable(f"{machine.name}: {reason}")
            raise Problem(f"The run could not be supervised: {reason}")
        if machine.ssh:
            fetch(machine, place, folder)
        return code
    finally:
        if machine.ssh:
            try:
                machine.call(["rm", "-r", place], timeout=60)
            except MachineUnavailable:
                pass    # a small leftover on the other machine


def average(values):
    return None if any(v is None for v in values) else sum(values) / len(values)


def differences(result, name):
    """Every score minus the same score of an earlier experiment, fold by fold."""
    other = json.loads((ROOT / f"results/{name}.json").read_text())
    return {score: [None if a[score] is None or b[score] is None else a[score] - b[score]
                    for a, b in zip(result["scores"], other["scores"])]
            for score in result["scores"][0]}


def complete(result, settings, kind, script, machine, folder):
    """Adds everything that is only known on the laptop."""
    result = {
        "name": settings["NAME"], "kind": kind, "script": script,
        **{k.lower(): settings[k] for k in (*REASONING, "HYPOTHESIS", "QUESTION", "CONCLUSION", "COMPARE_TO", "LECTURES")
           if k in settings},
        "machine": machine.name, **json.loads((folder / "output/run.json").read_text()), **result}
    if kind == "experiment":
        result["differences"] = {name: differences(result, name) for name in settings["COMPARE_TO"]}
        result["averages"] = {
            "validation": {s: average([f[s] for f in result["scores"]]) for s in result["scores"][0]},
            "training urgency": average([f["urgency"] for f in result["training_scores"]]),
            "urgency differences": {n: average(d["urgency"]) for n, d in result["differences"].items()}}
        experiments = {p.stem for p in (ROOT / "results").glob("*.json")
                       if json.loads(p.read_text())["kind"] == "experiment"}
        result["number_of_models"] = len(experiments | {result["name"]})
        result["margin"] = math.sqrt(math.log(result["number_of_models"] / 0.05)
                                     / (2 * min(result["validation_rows"])))
    return result


def save(result, folder):
    results = ROOT / "results"
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    if (folder / "output/predictions.npz").exists():
        shutil.copy(folder / "output/predictions.npz", results / f"predictions/{result['name']}.npz")
    temporary = folder / "final.json"
    temporary.write_text(json.dumps(result, indent=1))
    shutil.copy(temporary, results / f"{result['name']}.json")


def show(number, sign=False):
    return "n/a" if number is None else f"{number:{'+' if sign else ''}.4f}"


def line(label, values, sign=False):
    return f"{label}: {show(average(values), sign)} | " + " ".join(show(v, sign) for v in values)


def compact(value, indent=0):
    """Rounded text with short parts on one line. The results file keeps every digit."""
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1 else f"{value:.3f}"
    if not isinstance(value, (dict, list)):
        return str(value)
    if isinstance(value, dict):
        parts = [f"{k}: {compact(v, indent + 1)}" for k, v in value.items()]
    else:
        parts = [compact(v, indent + 1) for v in value]
    line = ", ".join(parts)
    if len(line) <= 110 and "\n" not in line:
        return f"{{{line}}}" if isinstance(value, dict) else f"[{line}]"
    return "".join(f"\n{'  ' * indent}{'- ' if isinstance(value, list) else ''}{part}" for part in parts)


def report(result):
    """The text the agent sees."""
    print(f"FINISHED {result['name']}")
    print(f"{result['machine']}, {result['seconds']} s, peak memory {result['peak_memory_gb']} GB")
    if result["kind"] == "experiment":
        folds = result["scores"]
        print("\nAverage | folds 1 to 5")
        print(line("Urgency, validation", [f["urgency"] for f in folds]))
        print(f"Urgency, training: {show(average([f['urgency'] for f in result['training_scores']]))}")
        for name, change in result["differences"].items():
            print(line(f"Urgency minus {name}", change["urgency"], sign=True))
        print("\nClass | precision | recall | F1 | F2 | ROC-AUC")
        for c in CLASSES:
            print(" | ".join([c, *(show(average([f[f"{s} {c}"] for f in folds]))
                                   for s in ("precision", "recall", "F1", "F2", "ROC-AUC"))]))
        print(f"\nMacro-F1 {show(average([f['macro-F1'] for f in folds]))}, "
              f"accuracy {show(average([f['accuracy'] for f in folds]))}")
        print(f"\nReally is \\ predicted as | {' | '.join(CLASSES)}")
        for c, row in zip(CLASSES, result["confusion"]):
            print(f"{c} | " + " | ".join(map(str, row)))
        print(f"\nMargin for {result['number_of_models']} models on one fold: {show(result['margin'])}")
    for text, count in result["warnings"].items():
        print(f"WARNING ({count} times) {text}")
    findings = compact(result.get("explain", result.get("findings")))
    print("\nExplain:" if result["kind"] == "experiment" else "\nFindings:")
    print(findings if len(findings) <= SHOWN else findings[:SHOWN] + "\n... the rest is in the results file")
    print(f"\nSaved to results/{result['name']}.json")


def main():
    parser = argparse.ArgumentParser(prog="python -m common.run")
    parser.add_argument("script", type=Path)
    parser.add_argument("--quick", action="store_true", help="only check for crashes; saves no scores")
    options = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))    # so that `finally` runs

    script = options.script.resolve()
    kind = KINDS.get(script.parent.name)
    if kind is None or script.parent.parent != ROOT or not script.exists():
        raise Problem("The script must be a file in experiments/, explorations/ or verifications/.")
    if not (ROOT / "uv.lock").exists():
        raise Problem(SETUP)
    settings = read_settings(script, kind)
    check_owner(settings["NAME"], f"{script.parent.name}/{script.name}")
    machines, limits = load()
    memory = limits["quick_memory_gb"] if options.quick else settings.get("MEMORY_GB", limits["default_memory_gb"])
    job = {
        "kind": kind, "script": f"{script.parent.name}/{script.name}", "quick": options.quick,
        "memory_gb": memory, "gpu": bool(settings.get("GPU", False)), "cores": limits["cores_per_run"],
        "environment": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    if not any(jobs.fits(job, m) for m in machines):
        raise Problem(f"No machine can give {memory} GB. The largest has {max(m.memory_gb for m in machines)} GB.")

    job_id = f"{time.strftime('%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    folder = jobs.FOLDER / "jobs" / job_id
    folder.mkdir(parents=True)
    try:
        freeze(folder, {*settings.get("COMPARE_TO", []), *settings.get("USES", [])})
        jobs.add(job_id, settings["NAME"], memory, job["gpu"], options.quick)
        while True:
            machine, slot = jobs.wait_for_turn(job_id, machines)
            try:
                code = execute(machine, slot, folder, job)
                break
            except MachineUnavailable as problem:
                print(f"{problem}\nBack in the queue.", flush=True)
                jobs.back_to_waiting(job_id, machine, str(problem))
        jobs.remove(job_id)

        log = (folder / "output/log.txt").read_text(errors="replace")
        failure = None
        if code == TOO_MUCH_MEMORY:
            advice = "Quick checks cannot get more." if options.quick else "Use less, or set MEMORY_GB in the script."
            failure = f"Stopped: it used more than {memory} GB. {advice}\n{log[-1500:]}"
        elif code == SCRIPT_FAILED:
            failure = f"The script failed.\n{log[-4000:]}"
        output = folder / "output/result.json"
        if failure and (options.quick or not output.exists()):
            raise Problem(failure)
        result = json.loads(output.read_text())
        if options.quick:
            for text, count in result["warnings"].items():
                print(f"WARNING ({count} times) {text}")
            print("QUICK CHECK PASSED. No scores were saved or shown.")
            return
        result = complete(result, settings, kind, job["script"], machine, folder)
        check_owner(result["name"], job["script"])
        if failure:
            earlier = ROOT / f"results/{result['name']}.json"
            if earlier.exists() and "explanation_missing" not in json.loads(earlier.read_text()):
                raise Problem(f"`explain` failed. The earlier complete results were kept.\n{failure}")
        save(result, folder)
        report(result)
        if failure:
            raise Problem(f"`explain` failed, but the scores above were saved. Correct it and run again.\n{failure}")
    finally:
        jobs.remove(job_id)
        if re.fullmatch(r"\d{4}_\d{6}_[0-9a-f]{6}", folder.name):
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Problem as problem:
        print(f"FAILED: {problem}")
        sys.exit(1)
