"""Save runs for the browser replay: `replay.html` and `replay-data.js`.

The page reads saved episodes and redraws the camera view from the geometry.
It opens from disk, with no server.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np

from .building import BUDGET, FOV, TOP
from .pilot import Policy
from .recovery import BEFORE, RECOVERY
from .stress import ABLATIONS, rollout

SYSTEMS = [
    ("With recovery", "recovery", "It also tracks many places it might be. Touching a wall, or driving on "
     "freely, rules places out. After a bump it tries again a little to one side."),
    ("Without recovery", "full", "It rejects sightings that do not fit, applies late results at the moment "
     "of capture and learns its own gyro bias and wheel scale. It does not learn from bumps."),
    ("No outlier gate", "no gate", "It believes every sighting, including the one in five that carries "
     "another beacon's ID."),
    ("No rewinding", "no rewind", "It treats a result from a second ago as if it described the present."),
    ("No bias learning", "no bias learning", "It assumes a perfect gyro and full grip, so heading and "
     "distance errors keep building."),
    ("Wheels and gyro only", None, "It never uses the camera."),
]


def deltas(column):
    """Centimetres (or hundredths of a radian), as differences."""
    whole = np.rint(np.asarray(column)*100).astype(int)
    return np.diff(whole, prepend=0).tolist()


def episode(seed, policy, name, condition="everything"):
    rows, people, cloud, seen, marks = [], [], [], {}, {k: [] for k in ("shots", "bumps", "waits", "stops")}
    layout = {}

    def record(world, pilot, action, packet, used):
        i, pose, x = len(rows), world.pose, pilot.tracker.x
        values, vectors = np.linalg.eigh(pilot.tracker.p[:2, :2])
        long, short = np.sqrt(5.99*np.maximum(values[::-1], 0))
        rows.append([pose[0], pose[1], np.arctan2(np.sin(pose[2]), np.cos(pose[2])), world.pan, x[0], x[1],
                     long, short, np.arctan2(vectors[1, 1], vectors[0, 1]), np.linalg.norm(x[:2]-pose[:2])])
        people.append(world.people.ravel())
        if pilot.particles:
            order = np.argsort(pilot.particles.s[::40, 0])
            cloud.append(pilot.particles.s[::40, :2][order].ravel())
        if used:
            seen[i] = [[int(b), int(ok)] for b, ok in used]
        for key, on in (("shots", action[3]), ("bumps", packet.bump), ("waits", packet.blocked),
                        ("stops", not action[0] and not action[1])):
            if on:
                marks[key].append(i)
        layout["world"] = world
    result = rollout(seed, condition, policy, record)
    world = layout["world"]
    names = ("x", "y", "yaw", "pan", "ex", "ey", "a", "b", "tilt", "err")
    return world, dict(name=name, outcome=result["outcome"], n=len(rows),
                       off=float(np.linalg.norm(world.pose[:2]-world.layout.goal)),
                       steps={k: deltas(c) for k, c in zip(names, np.array(rows).T)},
                       people=[deltas(c) for c in np.array(people).T],
                       cloud=[deltas(c) for c in np.array(cloud).T], seen=seen, **marks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    parser.add_argument("--maps", type=int, nargs="+", default=[3025, 3012, 3009])
    args = parser.parse_args()
    saved = json.loads((args.out/"stress.json").read_text())
    recovery = json.loads((args.out/"recovery.json").read_text())
    maps = []
    for seed in args.maps:
        runs = []
        for name, key, about in SYSTEMS:
            change = RECOVERY if key == "recovery" else ABLATIONS.get(key)
            policy = Policy("never", pause=None) if key is None else replace(BEFORE, **change)
            world, run = episode(seed, policy, name)
            runs.append(dict(run, about=about))
            print(seed, name, run["outcome"], run["n"])
        plan = world.layout
        tops = np.r_[np.full(len(plan.walls), 2*TOP), 2*plan.heights]
        maps.append(dict(seed=seed, walls=len(plan.walls), boxes=np.column_stack([plan.boxes, tops]).round(3).tolist(),
                         beacons=plan.beacons.round(3).tolist(), goal=plan.goal.tolist(),
                         lights=world.lights.tolist(), grip=world.grip.round(2).tolist(), runs=runs))
    ends = [sum(m["runs"][i]["outcome"] == "arrived" for m in maps) for i in (0, 1)]
    picked = f"Of the {len(maps)} shown, it arrives in {ends[0]} with recovery and {ends[1]} without."
    count = recovery["maps"][1]-recovery["maps"][0]+1
    rate = {k: v["arrived"] for k, v in recovery["parts"]["everything"].items()}
    less = {k: v["arrived"] for k, v in saved["ablations"]["everything"].items()}
    note = (f"These are {len(maps)} of the {count} buildings used to test recovery. With all five faults on, the "
            f"robot arrived in {rate['walls and feel']:.0%} of them with recovery and {rate['before']:.0%} without. "
            f"In an earlier test on other buildings, removing the outlier gate or rewinding left "
            f"{less['no gate']:.0%} each. {picked}")
    data = dict(fov=float(FOV), budget=BUDGET, note=note, maps=maps)
    (args.out/"replay-data.js").write_text("window.ARGOS=" + json.dumps(data, separators=(",", ":")) + ";\n")
    (args.out/"replay.html").write_text((Path(__file__).parent/"replay.html").read_text())


if __name__ == "__main__":
    main()
