"""How do runs fail? Watches the training maps with every fault on.

This is what the recovery work was built from. It uses maps 0-143 and reads
the simulator's truth, so it explains runs and never feeds a decision.
"""
import argparse
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from .building import REACH, room_of
from .recovery import BEFORE, RECOVERY
from .stress import rollout, save

MAPS, LOST = range(144), .6       # metres of error that count as lost


def watch(job):
    seed, policy = job
    rows = []

    def record(world, pilot, action, packet, used):
        q, x, plan = world.pose[:2], pilot.tracker.x[:2], world.layout
        near = np.linalg.norm(plan.beacons[:, :2]-q, axis=1) < REACH
        rows.append([np.linalg.norm(x-q), world.left, action[3], sum(ok for _, ok in used), packet.bump,
                     (plan.sees(q, plan.beacons) & near).any(), room_of(x) != room_of(q),
                     np.linalg.norm(q-plan.goal)])
    out = rollout(seed, "everything", policy, record)
    r = np.array(rows, float)
    out = {k: out[k] for k in ("seed", "outcome", "captures", "bumps", "steps", "rmse")}
    out["from_goal"] = float(r[-1, 7])
    lost = np.flatnonzero(r[:, 0] > LOST)
    out["lost_at"] = int(lost[0]) if len(lost) else None
    if len(lost):
        after = r[lost[0]:]
        out.update(left_when_lost=int(after[0, 1]), captures_after=int(after[:, 2].sum()),
                   used_after=int(after[:, 3].sum()), beacon_in_view=float(after[:, 5].mean()),
                   wrong_room=float(after[:, 6].mean()), touching=float(after[:, 4].mean()))
    return out


def digest(rows):
    failed = [r for r in rows if r["outcome"] != "arrived"]
    lost = [r for r in failed if r["lost_at"] is not None]
    early = [r for r in lost if r["left_when_lost"] > 0]
    mean = lambda k, rows: float(np.mean([r[k] for r in rows])) if rows else None
    return dict(runs=len(rows), arrived=len(rows)-len(failed), failed_lost=len(lost), lost_with_captures_left=len(early),
                median_left_when_lost=float(np.median([r["left_when_lost"] for r in early])) if early else None,
                captures_after=mean("captures_after", early), used_after=mean("used_after", early),
                beacon_in_view=mean("beacon_in_view", lost), wrong_room=mean("wrong_room", lost),
                touching=mean("touching", lost),
                mistaken_from_goal=sorted(round(r["from_goal"], 2) for r in failed if r["outcome"] == "mistaken"),
                lost_then_arrived=sum(r["lost_at"] is not None for r in rows if r["outcome"] == "arrived"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    args = parser.parse_args()
    result = dict(maps=[MAPS.start, MAPS.stop-1], lost_beyond=LOST)
    with Pool(2) as pool:
        for name, policy in (("before", BEFORE), ("recovery", replace(BEFORE, **RECOVERY))):
            rows = pool.map(watch, [(s, policy) for s in MAPS], chunksize=4)
            result[name] = dict(digest(rows), runs_detail=rows)
            print(name, digest(rows), flush=True)
    save(args.out/"diagnosis.json", result)


if __name__ == "__main__":
    main()
