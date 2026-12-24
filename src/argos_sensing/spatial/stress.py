"""Which abilities keep a robot on course when its sensing goes wrong?

Runs the building benchmark: seven conditions, five capture schedules and an
ablation of the onboard abilities. Settings are tuned on maps 1000-1023 with
every fault on, then frozen for maps 2000-2095.
"""
import argparse
import json
import re
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from .building import BUDGET, CONDITIONS, LIMIT, Building
from .compute import paired_interval
from .pilot import FEATURES, Pilot, Policy
from .tracker import Trust, wrap

TRAIN, TUNE, TEST = range(0, 48), range(1000, 1024), range(2000, 2096)
ARRIVED = .6            # metres from the goal, judged on the true position
GRID = {"fixed": [4, 6, 8, 12, 16],
        "threshold": [.05, .1, .15, .2, .3],
        "expected": [1., 2., 3., 4., 5.]}
# Each entry takes one ability away from the full system.
ABLATIONS = {
    "full": {},
    "no gate": dict(trust=Trust(gate=False)),
    "no self-doubt": dict(trust=Trust(doubt=False)),
    "no rewind": dict(trust=Trust(rewind=False)),
    "no bias learning": dict(trust=Trust(learn=False)),
    "nearest-beacon aim": dict(aim="nearest"),
    "no stop-and-look": dict(pause=None),
    "no room memory": dict(adapt=False),
}


def rollout(seed, condition, policy, record=None):
    """One run. The evaluator alone compares the estimate with the truth."""
    world = Building(seed, CONDITIONS[condition] if isinstance(condition, str) else condition)
    pilot = Pilot(world.layout, world.pose[2], policy)
    errors, turns, inside, bumps = [], [], [], 0
    while world.t < LIMIT:
        action = pilot.decide()
        if pilot.done:
            break
        packet = world.step(*action)
        used = pilot.sense(packet)
        bumps += packet.bump
        x, p, pose = pilot.tracker.x, pilot.tracker.p, world.pose
        error = x[:2] - pose[:2]
        errors.append(float(np.linalg.norm(error)))
        turns.append(float(wrap(x[2]-pose[2])))
        # Is the truth inside the 95% ellipse the robot claims?
        inside.append(bool(error @ np.linalg.inv(p[:2, :2]) @ error < 5.99))
        if record:
            record(world, pilot, action, packet, used)
    distance = float(np.linalg.norm(world.pose[:2]-world.layout.goal))
    arrived = pilot.done and distance < ARRIVED
    return dict(seed=seed, arrived=int(arrived), outcome="arrived" if arrived else
                "mistaken" if pilot.done else "out of time",
                captures=BUDGET-world.left, rmse=float(np.sqrt(np.mean(np.square(errors)))),
                heading_rmse=float(np.degrees(np.sqrt(np.mean(np.square(turns))))),
                coverage=float(np.mean(inside)), bumps=bumps, holds=pilot.holds, steps=world.t,
                travel=world.travel, accepted=pilot.tracker.accepted, rejected=pilot.tracker.rejected)


def _job(job):
    return rollout(*job)


def runs(pool, policy, condition, seeds):
    return pool.map(_job, [(s, condition, policy) for s in seeds], chunksize=4)


def summarize(rows):
    n, z = len(rows), 1.96
    p = float(np.mean([r["arrived"] for r in rows]))
    centre = (p + z*z/(2*n))/(1+z*z/n)
    width = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    out = {k: float(np.mean([r[k] for r in rows])) for k in
           ("arrived", "captures", "heading_rmse", "coverage", "bumps", "holds", "steps", "travel")}
    out["median_rmse"] = float(np.median([r["rmse"] for r in rows]))
    out["wilson95"] = [max(0., float(centre-width)), min(1., float(centre+width))]
    out["mistaken"] = sum(r["outcome"] == "mistaken" for r in rows)
    out["out_of_time"] = sum(r["outcome"] == "out of time" for r in rows)
    return out


def score(rows):
    """Arrivals first. Position error, capped at a metre, breaks ties."""
    return float(np.mean([r["arrived"] - .1*min(r["rmse"], 1.) for r in rows]))


def learn(pool, condition="everything", extra=None):
    """Population search over a linear request rule, on maps apart from the
    tuning maps. Twelve candidates share eight maps in each of six generations."""
    rng = np.random.default_rng(2026)
    centre, spread, finalists = np.zeros(FEATURES), np.ones(FEATURES), []
    for g in range(6):
        population = rng.normal(centre, spread, (12, FEATURES))
        maps = TRAIN[8*g:8*g+8]
        jobs = [(s, condition, Policy("learned", tuple(w), **(extra or {}))) for w in population for s in maps]
        rows = pool.map(_job, jobs, chunksize=4)
        fitness = [score(rows[i*8:i*8+8]) for i in range(len(population))]
        elite = population[np.argsort(fitness)[-4:]]
        centre, spread = elite.mean(0), elite.std(0) + .1
        finalists += [tuple(map(float, elite[-1])), tuple(map(float, centre))]
    return finalists[-6:]


def tune(pool, condition="everything"):
    best, log = {}, {}
    for name, choices in {**GRID, "learned": learn(pool, condition)}.items():
        scores = [score(runs(pool, Policy(name, c), condition, TUNE)) for c in choices]
        best[name] = choices[int(np.argmax(scores))]
        log[name] = [dict(setting=c, score=s) for c, s in zip(choices, scores)]
        print("tuned", name, best[name], [round(s, 3) for s in scores], flush=True)
    return best, log


def save(path, result):
    """Four decimals, with every trial on a line of its own."""
    def short(v):
        if isinstance(v, dict):
            return {k: short(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [short(x) for x in v]
        return round(v, 4) if isinstance(v, float) else v
    text = json.dumps(short(result), indent=1)
    path.write_text(re.sub(r"[\[{][^\[\]{}]*[\]}]", lambda m: " ".join(m.group().split()), text)+"\n")


def compare(base, rows, key="arrived"):
    a, b = [r[key] for r in base], [r[key] for r in rows]
    return dict(change=float(np.mean(b)-np.mean(a)), paired_bootstrap95=paired_interval(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        settings, log = tune(pool)
        policies = {"never": Policy("never", pause=None), **{k: Policy(k, v) for k, v in settings.items()}}
        # The full system uses whichever schedule tuned best.
        chosen = max(log, key=lambda k: max(s["score"] for s in log[k]))
        full = policies[chosen]
        schedules, ablations = {}, {}
        for condition in CONDITIONS:
            trials = {k: runs(pool, p, condition, TEST) for k, p in policies.items()}
            schedules[condition] = {k: dict(summarize(r), versus_fixed=compare(trials["fixed"], r),
                                            trials=r) for k, r in trials.items()}
            base, ablations[condition] = trials[chosen], {}
            for name, change in ABLATIONS.items():
                r = base if name == "full" else runs(pool, replace(full, **change), condition, TEST)
                ablations[condition][name] = dict(summarize(r), versus_full=compare(base, r),
                                                  arrivals=[t["arrived"] for t in r])
            print(f"{condition:11s}", {k: round(v["arrived"], 2) for k, v in schedules[condition].items()},
                  {k: round(v["arrived"], 2) for k, v in ablations[condition].items()}, flush=True)
    result = dict(budget=BUDGET, limit=LIMIT, maps=[TEST.start, TEST.stop-1], chosen=chosen,
                  settings=settings, tuning=log, conditions={k: vars(v) for k, v in CONDITIONS.items()},
                  schedules=schedules, ablations=ablations)
    save(args.out/"stress.json", result)


if __name__ == "__main__":
    main()
