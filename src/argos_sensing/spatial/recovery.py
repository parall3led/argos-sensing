"""Can a robot that has lost its place find it again?

Adds recovery to the building stress test and measures each part of it.
Schedules are tuned again on maps 1000-1095 with recovery on. Everything is
then frozen for maps 3000-3191, which nothing else has used.
"""
import argparse
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from .building import BUDGET, CONDITIONS, LIMIT
from .pilot import Policy
from .stress import GRID, compare, learn, runs, save, score, summarize

TUNE, TEST = range(1000, 1096), range(3000, 3192)
BEFORE = Policy("fixed", 12)                     # the full system of the stress test
PARTS = {
    "before": {},
    "feel only": dict(feel=True),
    "walls only": dict(walls=True),
    "walls and feel": dict(walls=True, feel=True),
    "plus look": dict(walls=True, feel=True, look=True),
    "plus look, reserve": dict(walls=True, feel=True, look=True, reserve=6),
}
RECOVERY = PARTS["walls and feel"]


def tune(pool):
    """Best setting of each schedule with recovery on and every fault on."""
    best, log = {}, {}
    for name, choices in {**GRID, "learned": learn(pool, extra=RECOVERY)}.items():
        rows = [runs(pool, Policy(name, c, **RECOVERY), "everything", TUNE) for c in choices]
        scores = [score(r) for r in rows]
        best[name] = choices[int(np.argmax(scores))]
        log[name] = [dict(setting=c, score=s, arrived=sum(t["arrived"] for t in r))
                     for c, s, r in zip(choices, scores, rows)]
        print("tuned", name, best[name], [(e["arrived"], round(e["score"], 3)) for e in log[name]], flush=True)
    return best, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    parts, schedules = {}, {}
    with Pool(args.workers) as pool:
        for condition in CONDITIONS:
            rows = {k: runs(pool, replace(BEFORE, **v), condition, TEST) for k, v in PARTS.items()}
            parts[condition] = {k: dict(summarize(r), versus_before=compare(rows["before"], r),
                                        versus_both=compare(rows["walls and feel"], r),
                                        arrivals=[t["arrived"] for t in r]) for k, r in rows.items()}
            print(f"{condition:11s}", {k: round(v["arrived"], 3) for k, v in parts[condition].items()}, flush=True)
            if condition == "everything":
                trials = {k: rows[k] for k in ("before", "walls and feel")}
        settings, log = tune(pool)
        rows = {k: runs(pool, Policy(k, v, **RECOVERY), "everything", TEST) for k, v in settings.items()}
        for k, r in rows.items():
            schedules[k] = dict(summarize(r), versus_fixed=compare(rows["fixed"], r), arrivals=[t["arrived"] for t in r])
            print("schedule", k, round(schedules[k]["arrived"], 3), schedules[k]["versus_fixed"], flush=True)
    save(args.out/"recovery.json", dict(
        budget=BUDGET, limit=LIMIT, maps=[TEST.start, TEST.stop-1], tuning_maps=[TUNE.start, TUNE.stop-1],
        parts=parts, settings=settings, tuning=log, schedules=schedules, trials=trials))


if __name__ == "__main__":
    main()
