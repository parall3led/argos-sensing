"""The building's camera image, and what each capture of it costs to process.

Rendered pixels never reach the pilot. Pricing watches a run without changing
it: frames are rendered along the true path at a fixed rate and priced as in
`change`, with the last image moved by the robot's own estimate.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

from .building import CONDITIONS, room_of
from .change import HEIGHT, WIDTH, Ingest, MotionIngest, degrade
from .pilot import Policy
from .render import cast
from .stress import rollout, save


def shoot(world, width=320, height=192):
    """Shaded colour image and range image from the robot's true pose."""
    ids, depths, normals, xyz = cast(world.model, world.data, world.eye, world.heading,
                                     width, height, world.body)
    walls = 1 + len(world.layout.walls)
    floor = ids == 0
    rgb = np.full_like(xyz, [123, 160, 195])
    rgb[floor] = [64, 86, 108]
    rgb[floor & (np.mod(xyz[:, :2], 1).min(axis=1) < .025)] = [119, 156, 178]
    wall = (ids > 0) & (ids < walls)
    rgb[wall & (xyz[:, 2] < .14)] = [43, 62, 90]
    rgb[wall & (abs(xyz[:, 2]-1.25) < .04)] = [81, 216, 201]
    rgb[(ids >= walls) & (ids < world.first)] = [150, 132, 118]
    rgb[(ids >= world.first) & (ids < world.first_person)] = [255, 165, 58]
    rgb[ids >= world.first_person] = [226, 122, 150]
    shade = (.86 + normals @ [.16, -.12, .23]) / (1+.08*depths)
    # Exposure rises to 33 ms in the dark, which recovers part of the brightness.
    shade *= np.minimum(1., world.lights[room_of(np.nan_to_num(xyz))]*.033/.008)
    rgb[ids < 0], shade[ids < 0] = [28, 44, 64], 1
    pixels = np.clip(rgb*shade[:, None], 0, 255).astype(np.uint8).reshape(height, width, 3)
    return Image.fromarray(pixels), np.where(depths >= 0, depths, np.nan).reshape(height, width)


def price(job):
    """Mean cost per frame when one is taken every `every` decisions."""
    seed, condition, every = job
    exact, banded, estimated, true = Ingest(0, least=1), Ingest(), MotionIngest(), MotionIngest()
    costs = []

    def record(world, pilot, action, packet, used):
        if pilot.t % every:
            return
        image, depth = degrade(*shoot(world, WIDTH, HEIGHT), seed, world.t)
        x, pose = pilot.tracker.x, world.pose
        costs.append([exact.cost(image), banded.cost(image),
                      estimated.cost(image, depth, (*x[:2], x[2]+pilot.pan)),
                      true.cost(image, depth, (*pose[:2], world.heading))])
    rollout(seed, condition, Policy("fixed", 8), record)
    return np.mean(costs, axis=0).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    args = parser.parse_args()
    maps, result = range(2000, 2016), {}
    with Pool(2) as pool:
        for condition in CONDITIONS:
            for every in (1, 2, 4, 8):
                rows = pool.map(price, [(s, condition, every) for s in maps])
                mean = dict(zip(("exact", "deadband", "motion", "motion_true_pose"),
                                np.mean(rows, axis=0).tolist()))
                result.setdefault(condition, {})[every] = dict(mean, motion_by_map=[r[2] for r in rows])
                print(condition, every, {k: round(v, 3) for k, v in mean.items()}, flush=True)
    save(args.out/"price.json", dict(maps=[maps.start, maps.stop-1], frames=result))


if __name__ == "__main__":
    main()
