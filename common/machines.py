"""The machines that can run scripts, and how to reach them. Standard library only."""
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]


class MachineUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Machine:
    name: str
    slots: int
    memory_gb: float
    gpu: bool = False
    quick: bool = False
    backup: bool = False         # only used while no other suitable machine can be reached
    ssh: str = ""                # empty means this computer
    project: str = str(ROOT)     # the project folder on that machine
    uv: str = "uv"

    @property
    def python(self):
        return f"{self.project}/.venv/bin/python"

    def command(self, args, folder=None):
        """The full command that runs `args` on this machine. Arguments must not contain spaces."""
        if not self.ssh:
            return list(args)
        place = ["--cd", folder] if folder else []
        return [*SSH, self.ssh, " ".join(["wsl", *place, "-e", *args])]

    def call(self, args, data=None, timeout=300):
        """Run a short command and return its output. Raises MachineUnavailable if it fails."""
        feed = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
        try:
            done = subprocess.run(self.command(args), capture_output=True, timeout=timeout, **feed)
        except subprocess.TimeoutExpired:
            raise MachineUnavailable(f"{self.name}: no answer after {timeout} s")
        if done.returncode:
            message = (done.stderr or done.stdout).decode(errors="replace").replace("\0", "").strip()
            raise MachineUnavailable(f"{self.name}: `{' '.join(args)}` failed: {message[-500:]}")
        return done.stdout


def load():
    """Returns (machines, settings)."""
    settings = tomllib.loads((ROOT / "common/machines.toml").read_text())
    machines = [Machine(name=key, **value) for key, value in settings.items() if isinstance(value, dict)]
    return machines, {k: v for k, v in settings.items() if not isinstance(v, dict)}
