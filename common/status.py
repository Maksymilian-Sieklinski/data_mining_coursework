"""Shows what is running and waiting:  python -m common.status"""
import time

from common import jobs


def main():
    with jobs.queue() as state:
        pass
    now = time.time()
    for title, wanted in (("RUNNING", True), ("WAITING", False)):
        print(title)
        chosen = [j for j in state["jobs"].values() if bool(j["machine"]) == wanted]
        for job in sorted(chosen, key=lambda j: j["submitted"]):
            place = f"{job['machine']} slot {job['slot']}, " if wanted else ""
            print(f"  {job['name']}{' (quick check)' if job['quick'] else ''}\n    {place}{job['memory_gb']} GB"
                  f"{', GPU' if job['gpu'] else ''}, submitted {(now - job['submitted']) / 60:.0f} min ago")
        if not chosen:
            print("  nothing")
    for name, offline in state["offline"].items():
        print(f"OFFLINE {name}, next try in {offline['until'] - now:.0f} s: {offline['reason']}")


if __name__ == "__main__":
    main()
