"""The queue: a small file shared by all waiting and running scripts. Standard library only.

There is no central program. Every `common.run` adds itself, and looks every few seconds whether it
is its turn.
"""
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from common.machines import ROOT

FOLDER = ROOT / ".queue"
OFFLINE_SECONDS = 300    # how long to wait before trying an unreachable machine again


def _started(pid):
    """When a process started, so that a reused process number is not mistaken for the old one."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
    except OSError:
        return None


@contextmanager
def queue():
    """Opens the queue for changes while nobody else can use it."""
    FOLDER.mkdir(exist_ok=True)
    with open(FOLDER / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = FOLDER / "queue.json"
        state = json.loads(path.read_text()) if path.exists() else {"jobs": {}, "offline": {}}
        # Forget runs whose command was killed.
        state["jobs"] = {k: j for k, j in state["jobs"].items() if _started(j["pid"]) == j["pid_started"]}
        state["offline"] = {k: o for k, o in state["offline"].items() if o["until"] > time.time()}
        yield state
        temporary = FOLDER / "queue.json.new"
        temporary.write_text(json.dumps(state, indent=1))
        temporary.replace(path)


def add(job_id, name, memory_gb, gpu, quick):
    with queue() as state:
        state["jobs"][job_id] = {
            "name": name, "memory_gb": memory_gb, "gpu": gpu, "quick": quick, "submitted": time.time(),
            "machine": None, "slot": None, "pid": os.getpid(), "pid_started": _started(os.getpid())}


def remove(job_id):
    with queue() as state:
        state["jobs"].pop(job_id, None)


def next_starts(state, machines):
    """Decides which waiting jobs may start now: {job id: (machine name, slot)}.

    First come, first served. If a job must wait for a slot or memory, later jobs may not use the
    machines it is waiting for, so a large job is never overtaken forever. A job that only waits
    for a GPU holds back other GPU jobs, but not the rest. A backup machine is only used while
    every other machine that fits the job is offline.
    """
    slots = {m.name: set(range(m.slots)) for m in machines}
    memory = {m.name: m.memory_gb for m in machines}
    gpu_free = {m.name: m.gpu for m in machines}

    def take(job, machine, slot):
        slots[machine].discard(slot)
        memory[machine] -= job["memory_gb"]
        if job["gpu"]:
            gpu_free[machine] = False

    for job in state["jobs"].values():
        if job["machine"]:
            take(job, job["machine"], job["slot"])

    starts, held, gpu_held = {}, set(), set()
    waiting = [(j["submitted"], k) for k, j in state["jobs"].items() if not j["machine"]]
    for _, job_id in sorted(waiting):
        job = state["jobs"][job_id]
        possible = [m for m in machines if m.name not in state["offline"] and fits(job, m)]
        possible = [m for m in possible if not m.backup] or possible
        for m in possible:
            if m.name in held or (job["gpu"] and (m.name in gpu_held or not gpu_free[m.name])):
                continue
            if slots[m.name] and memory[m.name] >= job["memory_gb"]:
                slot = min(slots[m.name])
                take(job, m.name, slot)
                starts[job_id] = (m.name, slot)
                break
        else:
            for m in possible:
                if job["gpu"] and not gpu_free[m.name]:
                    gpu_held.add(m.name)
                else:
                    held.add(m.name)
    return starts


def fits(job, machine):
    """Whether the job could run there if the machine were empty."""
    return (machine.quick == job["quick"] and job["memory_gb"] <= machine.memory_gb
            and (machine.gpu or not job["gpu"]))


def wait_for_turn(job_id, machines):
    """Returns (machine, slot) when the job may start."""
    while True:
        with queue() as state:
            start = next_starts(state, machines).get(job_id)
            if start:
                state["jobs"][job_id]["machine"], state["jobs"][job_id]["slot"] = start
        if start:
            return next(m for m in machines if m.name == start[0]), start[1]
        time.sleep(2)


def back_to_waiting(job_id, machine, reason):
    """The machine could not be used: avoid it for a while. The job keeps its place in the line."""
    with queue() as state:
        state["offline"][machine.name] = {"until": time.time() + OFFLINE_SECONDS, "reason": reason}
        state["jobs"][job_id]["machine"] = state["jobs"][job_id]["slot"] = None
