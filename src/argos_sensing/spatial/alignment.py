"""Does lining up consecutive images improve tracking under a compute budget?

Each capture already reprojects the last image into the new view to price it.
Here the same reprojection also corrects the position estimate (`change.align`)
before the beacon update. Runs use the 14-frame motion-priced budget from
`compute`. The temperature is chosen on maps 40-47 and frozen for 100-131.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from .compute import paired_interval
from .experiment import rollout
from .world import BUDGET

SCHEDULES = [("fixed", 1), ("fixed", 2), ("fixed", 5), ("fixed", 12), ("threshold", .02)]
TEMPERATURES = [.1, .3, 1.]


def run(job):
    seed, name, setting, temperature = job
    return rollout(seed, name, setting, budget=("motion", BUDGET), align=temperature)


def summary(rows):
    out = {k: float(np.mean([r[k] for r in rows]))
           for k in ("success", "requests", "rmse", "compute_motion")}
    out["rmse_by_map"] = [r["rmse"] for r in rows]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/compute"))
    args = parser.parse_args()
    with Pool(2) as pool:
        tuning = {t: summary(pool.map(run, [(i, "fixed", 1, t) for i in range(40, 48)]))["rmse"]
                  for t in TEMPERATURES}
        temperature = min(tuning, key=tuning.get)
        rows = []
        for name, setting in SCHEDULES:
            plain = summary(pool.map(run, [(i, name, setting, None) for i in range(100, 132)]))
            lined = summary(pool.map(run, [(i, name, setting, temperature) for i in range(100, 132)]))
            rows.append(dict(schedule=name, setting=setting, plain=plain, aligned=lined,
                             rmse_change=lined["rmse"] - plain["rmse"],
                             paired_bootstrap95=paired_interval(plain["rmse_by_map"],
                                                                lined["rmse_by_map"])))
            lo, hi = rows[-1]["paired_bootstrap95"]
            print(f"{name:9s} {setting:<5} rmse {100*plain['rmse']:5.2f} -> {100*lined['rmse']:5.2f} cm "
                  f"({100*lo:+.2f} to {100*hi:+.2f})  success {plain['success']:.2f} -> "
                  f"{lined['success']:.2f}  compute {plain['compute_motion']:.2f} -> "
                  f"{lined['compute_motion']:.2f}", flush=True)
    result = dict(budget_frames=BUDGET, pricing="motion", temperature=temperature,
                  tuning_rmse={str(k): v for k, v in tuning.items()}, maps=[100, 131],
                  schedules=rows)
    (args.out/"alignment.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
