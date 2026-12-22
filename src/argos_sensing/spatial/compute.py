"""What does a compute budget buy when a capture is priced by what changed?

The benchmark charges one credit per capture. Here the same 14 units are a
compute budget in full-frame equivalents, and a capture costs the share of the
image that has to be reprocessed (see `change`). Three prices are compared:

- flat      every capture costs one frame, as in the benchmark;
- deadband  the share of tiles that moved past a deadband since the last capture;
- motion    the same, after the last image is reprojected into the new view
            with its range image and the change in the estimated pose.

Schedules are tuned on maps 40-47 and frozen for maps 100-131.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from . import change
from .experiment import rollout
from .world import BUDGET

PRICINGS = ("flat", "deadband", "motion")
GRID = {"fixed": [1, 2, 3, 5, 8, 12],
        "threshold": [.02, .04, .08, .12, .2],
        "change": [.05, .1, .2, .35, .5, 1., 2.]}
KEYS = ("success", "requests", "rmse", "steps", "compute", "compute_exact", "compute_motion")


def mean(rows, trials=False):
    out = {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
    if trials:
        out["rmse_by_map"] = [r["rmse"] for r in rows]
    return out


def paired_interval(a, b, draws=10_000, seed=2026):
    """95% bootstrap interval over maps for the mean of b - a."""
    diff = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def spent(summary, pricing):
    return summary[{"flat": "requests", "deadband": "compute", "motion": "compute_motion"}[pricing]]


def tune(pricing, frames=BUDGET, seeds=range(40, 48)):
    """Best setting per schedule family under a compute budget: every map
    reached, then lowest mean position error."""
    best = {}
    for name, choices in GRID.items():
        scored = []
        for p in choices:
            s = mean([rollout(i, name, p, budget=(pricing, frames)) for i in seeds])
            scored.append((-s["success"], s["rmse"], p))
        best[name] = min(scored)[2]
    return best


def learn(pricing, frames=BUDGET):
    """Population search over the benchmark's linear request rule, scored
    under a compute budget. Same search as the benchmark: ten candidates on
    four maps for four generations (maps 0-15), then the best of four
    finalists on maps 40-47."""
    rng = np.random.default_rng(2026)

    def fitness(w, seeds):
        s = mean([rollout(i, "learned", w, budget=(pricing, frames)) for i in seeds])
        return s["success"] - s["rmse"]
    centre, spread = np.zeros(6), np.ones(6)
    finalists = []
    for generation in range(4):
        population = rng.normal(centre, spread, (10, 6))
        scores = [fitness(w, range(4*generation, 4*generation+4)) for w in population]
        elite = population[np.argsort(scores)[-3:]]
        centre, spread = elite.mean(0), elite.std(0)+.12
        finalists.append(elite[-1].tolist())
    return max(finalists, key=lambda w: fitness(w, range(40, 48)))


def frontier(seeds):
    """Every setting with no limit on captures, priced all three ways."""
    return [dict(schedule=name, setting=p,
                 **mean([rollout(i, name, p, budget=("flat", 10**6)) for i in seeds]))
            for name, choices in GRID.items() for p in choices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/compute"))
    parser.add_argument("--min-pixels", type=int, default=change.MIN_PIXELS,
                        help="moved pixels needed to charge an 8x8 tile")
    args = parser.parse_args()
    change.MIN_PIXELS = args.min_pixels
    args.out.mkdir(parents=True, exist_ok=True)
    held_out = range(100, 132)
    budgeted = {}
    for pricing in PRICINGS:
        params = tune(pricing)
        params["learned"] = learn(pricing)
        budgeted[pricing] = {
            name: dict(setting=p, **mean([rollout(i, name, p, budget=(pricing, BUDGET))
                                           for i in held_out], trials=True))
            for name, p in params.items()}
    best = {pricing: min(rows.values(), key=lambda r: (-r["success"], r["rmse"]))
            for pricing, rows in budgeted.items()}
    versus = {pricing: dict(
        mean_rmse_change=best[pricing]["rmse"] - best["flat"]["rmse"],
        paired_bootstrap95=paired_interval(best["flat"]["rmse_by_map"],
                                           best[pricing]["rmse_by_map"]))
        for pricing in PRICINGS[1:]}
    result = dict(budget_frames=BUDGET, min_pixels=args.min_pixels, maps=[held_out.start, held_out.stop-1],
                  budgeted=budgeted, best_vs_flat=versus, frontier=frontier(held_out))
    (args.out/"compute.json").write_text(json.dumps(result, indent=2)+"\n")
    for pricing, rows in budgeted.items():
        for name, r in rows.items():
            setting = "linear" if name == "learned" else r["setting"]
            print(f"{pricing:9s} {name:9s} setting {setting:<6} success {r['success']:.2f} "
                  f"captures {r['requests']:5.1f} spent {spent(r, pricing):5.2f} "
                  f"rmse {100*r['rmse']:.1f} cm")
    print(json.dumps(versus, indent=2))


if __name__ == "__main__":
    main()
