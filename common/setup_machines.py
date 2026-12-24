"""Installs the same libraries on every machine and copies the data files.

    python -m common.setup_machines

Run it once, and again whenever pyproject.toml changes. Never copies the test file.
"""
import hashlib
import io
import subprocess
import sys
import tarfile

from common.machines import ROOT, MachineUnavailable, load

DATA = ["Dataset/diabetic_data_training.csv", "Dataset/IDS_mapping.csv", "Dataset/FeatureTable.xlsx"]
FILES = ["pyproject.toml", "uv.lock", ".python-version", *DATA]
SHOW = ("import sys,numpy,pandas,sklearn,scipy,torch;"
        "print(sys.version.split()[0],numpy.__version__,pandas.__version__,sklearn.__version__,"
        "scipy.__version__,torch.__version__,'GPU:',torch.cuda.is_available())")


def main():
    subprocess.run(["uv", "sync"], cwd=ROOT, check=True)
    here = subprocess.run([ROOT / ".venv/bin/python", "-c", SHOW], capture_output=True, text=True, check=True)
    print(f"laptop: {here.stdout.strip()}")

    for machine in (m for m in load()[0] if m.ssh and not m.quick):
        try:
            machine.call(["true"], timeout=60)
        except MachineUnavailable as problem:
            sys.exit(f"Cannot reach {problem}")
        try:
            machine.call([machine.uv, "--version"], timeout=60)
        except MachineUnavailable:
            sys.exit(f"{machine.name}: uv is missing. Install it there, in Ubuntu, with:\n"
                     "  curl -LsSf https://astral.sh/uv/install.sh | sh")
        package = io.BytesIO()
        with tarfile.open(fileobj=package, mode="w") as archive:
            for name in FILES:
                archive.add(ROOT / name, arcname=name)
        machine.call(["mkdir", "-p", f"{machine.project}/jobs"])
        machine.call(["tar", "-C", machine.project, "-xf", "-"], data=package.getvalue())
        print(f"{machine.name}: files copied, installing libraries (slow the first time)", flush=True)
        machine.call([machine.uv, "sync", "--frozen", "--project", machine.project], timeout=3600)

        for data in DATA:
            there = machine.call(["sha256sum", f"{machine.project}/{data}"]).decode().split()[0]
            if there != hashlib.sha256((ROOT / data).read_bytes()).hexdigest():
                sys.exit(f"{machine.name}: {data} was not copied correctly")
        # Sent as a file, because quotes do not survive the trip through Windows.
        machine.call(["tee", f"{machine.project}/show_versions.py"], data=SHOW.encode())
        print(f"{machine.name}: {machine.call([machine.python, f'{machine.project}/show_versions.py']).decode().strip()}")


if __name__ == "__main__":
    main()
