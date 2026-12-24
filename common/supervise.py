"""Watches one run on the machine where it runs. Started by common.run, never by hand.

It gives the run its cores, stops it if it uses more memory than it asked for, and stops it if the
laptop disappears (no sign of life on standard input). Standard library only.
"""
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

FINISHED, SCRIPT_FAILED, TOO_MUCH_MEMORY, LOST_CONTACT, WRONG_ENVIRONMENT = 0, 10, 11, 12, 13
SILENCE_LIMIT = 120    # seconds


def session_processes(session):
    found = []
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            try:
                fields = (folder / "stat").read_text().rpartition(")")[2].split()
            except OSError:
                continue    # it ended meanwhile
            if int(fields[3]) == session:
                found.append(int(folder.name))
    return found


def memory_gb(session):
    """Memory of all processes of the run. Memory they share is counted once."""
    total = 0
    for pid in session_processes(session):
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
        except OSError:
            continue
    return total / 1024**2


def stop(session):
    for pid in session_processes(session):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main():
    job = json.loads(Path("job.json").read_text())
    project = Path(job["project"])
    lock = project / "uv.lock"
    if not lock.exists() or hashlib.sha256(lock.read_bytes()).hexdigest() != job["environment"]:
        print("The libraries on this machine differ from the laptop's.")
        return WRONG_ENVIRONMENT

    threads = 2 * job["cores"]    # two hardware threads per core
    if not job["quick"]:
        available = sorted(os.sched_getaffinity(0))
        mine = available[job["slot"] * threads:(job["slot"] + 1) * threads]
        if mine:
            os.sched_setaffinity(0, mine)
    os.nice(10)
    environment = {**os.environ, "READMISSION_PROJECT": str(project), "PYTHONHASHSEED": "0"}
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        environment[name] = str(job["cores"])
    if not job["gpu"]:
        environment["CUDA_VISIBLE_DEVICES"] = ""

    Path("output").mkdir()
    start = last_sign = time.monotonic()
    peak, code = 0.0, None
    with open("output/log.txt", "w") as log:
        run = subprocess.Popen([sys.executable, "-m", "common.worker"], stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment)
        try:
            while run.poll() is None:
                if select.select([0], [], [], 1)[0]:
                    if not os.read(0, 1024):
                        code = LOST_CONTACT
                        break
                    last_sign = time.monotonic()
                if time.monotonic() - last_sign > SILENCE_LIMIT:
                    code = LOST_CONTACT
                    break
                used = memory_gb(run.pid)
                peak = max(peak, used)
                if used > job["memory_gb"]:
                    code = TOO_MUCH_MEMORY
                    break
        finally:
            stop(run.pid)
            run.wait()
    if code is None:
        code = FINISHED if run.returncode == 0 else SCRIPT_FAILED
    Path("output/run.json").write_text(json.dumps({
        "seconds": round(time.monotonic() - start, 1), "peak_memory_gb": round(peak, 2)}))
    return code


if __name__ == "__main__":
    sys.exit(main())
