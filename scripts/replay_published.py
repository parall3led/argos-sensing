"""Run published building trials again and compare every saved number.

A few maps from each row by default, or all of them with `all`. A difference
means that a change altered behaviour, or that NumPy or MuJoCo did.
"""
import json
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from argos_sensing.spatial.building import CONDITIONS
from argos_sensing.spatial.pilot import Policy
from argos_sensing.spatial.recovery import BEFORE, RECOVERY
from argos_sensing.spatial.stress import rollout
from argos_sensing.spatial.unmapped import SYSTEMS

RESULTS = Path(__file__).resolve().parent.parent/"results"/"building"


def load(name):
    return json.loads((RESULTS/name).read_text())


def rows():
    """(name, condition, policy, saved trials) for every row with full trials."""
    stress, recovery, unmapped = map(load, ("stress.json", "recovery.json", "unmapped.json"))
    for condition, entry in stress["schedules"].items():
        for name, row in entry.items():
            if name != "learned":            # its weights are saved rounded
                policy = Policy("never", pause=None) if name == "never" else Policy(name, stress["settings"][name])
                yield f"stress {condition} {name}", condition, policy, row["trials"]
    for name, change in (("before", {}), ("walls and feel", RECOVERY)):
        yield f"recovery {name}", "everything", replace(BEFORE, **change), recovery["trials"][name]
    for fault, entry in unmapped["trials"].items():
        for name, trials in entry.items():
            yield f"unmapped {fault} {name}", replace(CONDITIONS[fault], unmapped=12), SYSTEMS[name], trials


def check(job):
    name, condition, policy, saved = job
    again = rollout(saved["seed"], condition, policy)
    short = {k: round(v, 4) if isinstance(v, float) else v for k, v in again.items()}
    return name, saved["seed"], {k: (saved[k], short[k]) for k in saved if saved[k] != short[k]}


def main():
    each = None if "all" in sys.argv[1:] else 2
    jobs = [(name, condition, policy, t) for name, condition, policy, trials in rows() for t in trials[:each]]
    with Pool() as pool:
        wrong = [r for r in pool.imap_unordered(check, jobs, chunksize=2) if r[2]]
    for name, seed, difference in wrong[:10]:
        print(f"{name}, map {seed}: saved and now {difference}")
    print(f"{len(jobs)-len(wrong)} of {len(jobs)} published trials repeat exactly.")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
