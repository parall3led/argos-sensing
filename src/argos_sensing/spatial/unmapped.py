"""What happens when there is furniture that the robot's floor plan lacks?

Recovery trusts the floor plan, so a moved chair is evidence against the truth.
This adds 0 to 18 pieces to each building without telling the robot, and
measures three repairs to the pilot, one at a time and together. Everything was
chosen on maps 0-143 and frozen for maps 4000-4191, which nothing else has used.
"""
from dataclasses import replace
from multiprocessing import Pool

from . import options
from .building import BUDGET, CONDITIONS, LIMIT
from .pilot import Policy
from .recovery import BEFORE, RECOVERY
from .stress import compare, runs, save, summarize

TEST = range(4000, 4192)
PIECES = [0, 6, 12, 18]
FAULTS = ("clean", "everything")
RECOVERED = Policy("expected", 4., **RECOVERY)       # the best system of the recovery benchmark
REPAIRS = {"backing up": dict(rear=True), "checking the goal": dict(confirm=.9), "map repair": dict(mend=.1)}
REPAIRED = {k: v for change in REPAIRS.values() for k, v in change.items()}
# The three main systems run at every number of pieces, the rest at 0 and 12.
SYSTEMS = {"stress test": BEFORE, "recovery": RECOVERED, "all three": replace(RECOVERED, **REPAIRED)}
SINGLE = {name: replace(RECOVERED, **change) for name, change in REPAIRS.items()}
SCHEDULES = {"fixed 12, all three": Policy("fixed", 12, **RECOVERY, **REPAIRED),
             "uncertainty 0.2, all three": Policy("threshold", .2, **RECOVERY, **REPAIRED)}


def main():
    args = options.parser(__doc__, "results/building").parse_args()
    cells, trials = {}, {}
    with Pool(args.workers) as pool:
        for fault in FAULTS:
            for pieces in PIECES:
                condition = replace(CONDITIONS[fault], unmapped=pieces)
                policies = {**SYSTEMS, **(SINGLE if pieces in (0, 12) else {}),
                            **(SCHEDULES if pieces in (0, 12) and fault == "everything" else {})}
                rows = {k: runs(pool, p, condition, TEST) for k, p in policies.items()}
                cells.setdefault(fault, {})[pieces] = {
                    k: dict(summarize(r), versus_recovery=compare(rows["recovery"], r),
                            versus_all=compare(rows["all three"], r), arrivals=[t["arrived"] for t in r])
                    for k, r in rows.items()}
                if pieces == 12:
                    trials[fault] = {k: rows[k] for k in ("recovery", "all three")}
                print(f"{fault:11s}{pieces:3d} pieces", {k: f"{sum(t['arrived'] for t in r)}/{len(r)}"
                                                         for k, r in rows.items()}, flush=True)
    save(args.out/"unmapped.json", dict(budget=BUDGET, limit=LIMIT, maps=[TEST.start, TEST.stop-1],
                                        repairs=REPAIRED, cells=cells, trials=trials))


if __name__ == "__main__":
    main()
