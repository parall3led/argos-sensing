"""Tune schedules on validation maps, then freeze and evaluate on unseen maps."""
import json
from multiprocessing import Pool
import numpy as np

from . import options
from .world import Room, BUDGET, LIMIT
from .change import Pricer, view_shift


def decide(name, params, obs, shift=0.):
    if not obs.remaining or name == "never":
        return False
    if name == "always":
        return True
    if name == "fixed":
        return obs.step % params == 0
    if name == "threshold":
        return obs.sigma >= params
    if name == "change":
        # Capture once the mapped beacons should have moved this far across
        # the image since the last capture (in fields of view).
        return shift >= params
    if name != "learned":
        raise ValueError(name)
    features = [1, min(obs.sigma*10, 3), abs(obs.turn)/np.pi,
                obs.remaining/BUDGET, min(obs.since/10, 2), min(obs.distance/4, 1)]
    return np.dot(features, params) > 0


def rollout(seed, name, params=None, record=None, *, gaze=None, price=False, budget=None,
            align=None):
    """`price` records what each capture costs in compute without changing
    the run. `budget=(pricing, frames)` replaces the capture credits with a
    compute budget: captures are allowed until that many full-frame
    equivalents are spent under "flat", "deadband" or "motion" pricing.
    `align=temperature` also corrects the position estimate at each capture by
    lining the previous image up with the new one (see `change.align`).
    """
    room = Room(seed)
    pricer = Pricer(seed, temperature=align) if price or budget or align else None
    if budget:
        room.left = LIMIT  # the compute budget is the limit, not the credits
    spent = lambda: {"flat": requests, "deadband": sum(pricer.costs),
                     "motion": sum(pricer.costs_motion)}[budget[0]]
    ref_mu, ref_pan = room.mu.copy(), room.pan
    errors, requests, gains, hits = [], 0, 0., 0
    peak, recovered = 0., None
    for _ in range(LIMIT):
        if budget:
            # The schedule sees whole frames of compute left, as it saw credits.
            room.left = max(0, int(np.ceil(budget[1] - spent())))
        obs, command = room.plan()
        turn = obs.turn
        if gaze is not None:
            turn = gaze(room.mu.copy(), room.pan, room.beacons.copy())
        shift = view_shift(room.mu, room.pan + np.clip(turn, -.7, .7), room.beacons,
                           ref_mu, ref_pan) if name == "change" else 0.
        request = decide(name, params, obs, shift)
        if budget and spent() >= budget[1]:
            request = False
        if align:
            # Line the images up before the beacon update, while the drift
            # since the last capture is still in the estimate.
            gain, seen = room.step(command, turn, request,
                                   lambda r: pricer.capture(r, step=r.t+1))
        else:
            gain, seen = room.step(command, turn, request)
            if request and pricer:
                pricer.capture(room)
        if request:
            if pricer:
                pricer.settle(room)
            ref_mu, ref_pan = room.mu.copy(), room.pan
        requests += int(request)
        gains += gain
        hits += int(seen > 0)
        error = float(np.linalg.norm(room.mu-room.data.qpos))
        errors.append(error)
        if error > .35 and peak == 0:
            peak = room.t
        if peak and recovered is None and error < .15:
            recovered = room.t-peak
        if record:
            record(room, request, seen)
        # Only the evaluator observes true arrival and error.
        success = np.linalg.norm(room.data.qpos-room.route[-1]) < .38
        if success or room.travel >= 17-1e-8:
            break
    result = dict(seed=seed, success=int(success), requests=requests, hits=hits,
                  rmse=float(np.sqrt(np.mean(np.square(errors)))), information=gains,
                  distance=float(room.travel), steps=room.t, drifted=bool(peak),
                  recovery_steps=recovered)
    if pricer:
        # Compute in full-frame equivalents: 1.0 is one whole image processed.
        result["compute"] = float(sum(pricer.costs))
        result["compute_exact"] = float(sum(pricer.costs_exact))
        result["compute_motion"] = float(sum(pricer.costs_motion))
    return result


def score(rows):
    return float(np.mean([r["success"] - .02*r["requests"] - .003*r["steps"]
                          + .004*r["information"] for r in rows]))


def priced(seed, name, params):
    return rollout(seed, name, params, price=True)


def tune(pool):
    rng = np.random.default_rng(2026)
    def evaluate(name, params, seeds):
        return score(pool.starmap(rollout, [(i, name, params) for i in seeds]))
    # Population search over a linear request policy. No pose labels as features.
    mean, spread = np.zeros(6), np.ones(6)
    candidates = []
    for generation in range(4):
        population = rng.normal(mean, spread, (10, 6))
        seeds = range(4*generation, 4*generation+4)
        fitness = [evaluate("learned", w, seeds) for w in population]
        elite = population[np.argsort(fitness)[-3:]]
        mean, spread = elite.mean(0), elite.std(0)+.12
        candidates.append(elite[-1].tolist())
    params = {"always": None, "never": None}
    for name, choices in [("fixed", [3, 5, 8, 12]),
                          ("threshold", [.04, .08, .12, .2]),
                          ("change", [.1, .2, .35, .5, .75, 1., 1.5, 2.]), ("learned", candidates)]:
        params[name] = max(choices, key=lambda p: evaluate(name, p, range(40, 48)))
    return params


def summarize(rows):
    n = len(rows)
    p = sum(r["success"] for r in rows)/n
    z = 1.96
    center = (p + z*z/(2*n))/(1+z*z/n)
    width = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    result = {key: float(np.mean([r[key] for r in rows]))
              for key in ("success", "requests", "rmse", "information", "distance", "steps",
                          "compute", "compute_exact", "compute_motion") if key in rows[0]}
    result["wilson95"] = [max(0., center-width), min(1., center+width)]
    result["drifted"] = sum(r["drifted"] for r in rows)
    result["recovered"] = sum(r["recovery_steps"] is not None for r in rows)
    return result


def main():
    args = options.parser(__doc__, "results/spatial").parse_args()
    with Pool(args.workers) as pool:
        params = tune(pool)
        rows = {k: pool.starmap(priced, [(i, k, p) for i in range(100, 132)]) for k, p in params.items()}
    summary = {k: summarize(v) for k, v in rows.items()}
    (args.out/"experiment.json").write_text(json.dumps(
        dict(params=params, summary=summary, trials=rows), indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
