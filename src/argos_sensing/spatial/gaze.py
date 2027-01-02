"""Choose where to look from the estimated pose and the known beacon map."""
from functools import partial
import json
from multiprocessing import Pool

import numpy as np

from . import options
from .world import HEIGHT, FOV
from .experiment import rollout, summarize


def aim(mu, pan, beacons, weights):
    """Score candidate headings. No access to simulator state or sensor noise."""
    delta = beacons - np.r_[mu, HEIGHT]
    ranges = np.linalg.norm(delta, axis=1)
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    turns = np.arctan2(np.sin(angles-pan), np.cos(angles-pan))
    axis = np.column_stack((np.cos(angles), np.sin(angles)))
    projection = axis @ (delta[:, :2] / np.maximum(ranges[:, None], 1e-8)).T
    visible = (projection >= np.cos(FOV/2)) & (ranges <= 5.16)
    features = np.column_stack((ranges/5, abs(turns)/np.pi, visible.sum(axis=1),
                                np.maximum(projection, 0) @ (ranges <= 5.16)))
    return float(turns[np.argmax(features @ weights)])


def run(seed, weights):
    gaze = None if weights is None else partial(aim, weights=weights)
    return rollout(seed, "fixed", 12, gaze=gaze)


def fit(pool):
    rng = np.random.default_rng(43)
    candidates = rng.normal(size=(16, 4))
    # Prefer arrival, then low drift. All schedules request at steps 0, 12, ...
    def loss(w):
        rows = pool.starmap(run, [(seed, w) for seed in range(8)])
        return np.mean([r["rmse"] + 2*(1-r["success"]) for r in rows])
    return min(candidates, key=loss).tolist()


def benchmark(pool):
    weights = fit(pool)
    rows = {name: pool.starmap(run, [(seed, w) for seed in range(200, 264)])
            for name, w in [("nearest", None), ("learned", weights)]}
    summary = {}
    for name, trials in rows.items():
        summary[name] = summarize(trials)
        summary[name]["hit_rate"] = sum(r["hits"] for r in trials)/sum(r["requests"] for r in trials)
    changes = np.array([b["rmse"]-a["rmse"] for a, b in zip(*rows.values())])
    rng = np.random.default_rng(44)
    interval = np.quantile(rng.choice(changes, (5000, len(changes))).mean(1), [.025, .975])
    return dict(weights=weights, summary=summary, delta_rmse=float(changes.mean()),
                paired_bootstrap95=interval.tolist(), trials=rows)


if __name__ == "__main__":
    args = options.parser(__doc__, "results/gaze").parse_args()
    with Pool(args.workers) as pool:
        result = benchmark(pool)
    (args.out/"scores.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["summary"], result["paired_bootstrap95"])
