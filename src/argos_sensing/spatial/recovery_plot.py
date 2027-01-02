"""Chart and side-by-side animation for the recovery benchmark."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from .building import BUDGET, CONDITIONS
from .recovery import BEFORE, PARTS, RECOVERY
from .render import BG, BLUE, GOLD, LIGHT, MINT, MUTED, label
from .stress import rollout
from .stress_plot import NAMES, PINK, RED, Scene, animate, grid, outside

TITLES = {"before": "Before", "feel only": "Try to one side", "walls only": "Walls as a sensor",
          "walls and feel": "Both (recovery)", "plus look": "Both + look around",
          "plus look, reserve": "Same, 6 captures saved"}


def chart(folder, data):
    parts, columns = data["parts"], list(CONDITIONS)
    im = Image.new("RGB", (1060, 500), BG)
    draw = ImageDraw.Draw(im)
    n, left, width = data["maps"][1]-data["maps"][0]+1, 250, 112
    label(draw, (30, 24), "ARGOS   /   Finding the way back", 27, bold=True)
    label(draw, (30, 64), f"Arrivals in {n} buildings not used before, {data['budget']} captures each", 17, MUTED)
    for j, c in enumerate(columns):
        words = NAMES[c].split("\n")
        for k, w in enumerate(words):
            label(draw, (left+(j+.5)*width, 140-18*(len(words)-1-k)), w, 14, MUTED, anchor="mm")

    def changed(c, k):
        against = "versus_both" if k.startswith("plus") else "versus_before"
        return k != "before" and outside(parts[c][k][against]["paired_bootstrap95"])
    grid(draw, left, 158, [(k, TITLES[k]) for k in PARTS], columns, lambda c, k: parts[c][k]["arrived"], changed, width)
    label(draw, (30, 446), "Outlined: differs from Before (rows 2 to 4) or from Both (last two rows),", 15, MUTED)
    label(draw, (30, 467), "paired 95% interval over maps", 15, MUTED)
    im.save(folder/"recovery.png")


SYSTEMS = {"BEFORE": BEFORE, "WITH RECOVERY": replace(BEFORE, **RECOVERY)}
KEY = [("True path", MINT), ("Estimate", BLUE), ("Beacon", GOLD), ("Person", PINK), ("Places it may be", "#ffe08a")]


def duel(path, seed, condition="everything", systems=SYSTEMS, title="all five faults", key=KEY, skip=4):
    """The same building under two versions of the robot, on one clock."""
    scenes, ends = [], []
    for policy in systems.values():
        scene, frames = Scene("", 28.4, (12, 12)), []

        def record(world, pilot, action, packet, used, scene=scene, frames=frames):
            im = Image.new("RGB", (592, 446), BG)
            draw = ImageDraw.Draw(im)
            scene.floor(draw, world, pilot, used)
            error = np.linalg.norm(pilot.tracker.x[:2]-world.pose[:2])
            touched = "Touching something" if len(world.strangers) else "Touching a wall"
            text, colour = (touched, RED) if packet.bump else ("Driving", MUTED)
            label(draw, (12, 410), text, 18, colour, True)
            label(draw, (578, 412), f"Error {error:.2f} m     {BUDGET-world.left} of {BUDGET} captures", 16, LIGHT, anchor="ra")
            frames.append(im)
        out = rollout(seed, condition, policy, record)
        ends.append(out)
        draw = ImageDraw.Draw(frames[-1])
        draw.rectangle((0, 404, 260, 440), fill=BG)
        label(draw, (12, 410), out["outcome"].capitalize(), 18, MINT if out["arrived"] else RED, True)
        scenes.append(frames)
    images = []
    for t in [*range(0, max(map(len, scenes)), skip), max(map(len, scenes))-1]:
        im = Image.new("RGB", (1200, 560), BG)
        draw = ImageDraw.Draw(im)
        label(draw, (12, 16), f"ARGOS   /   Building {seed}, {title}", 24, bold=True)
        label(draw, (1186, 22), f"{(t+1)*.25:05.2f} s", 18, MINT, anchor="ra")
        for i, (frames, name) in enumerate(zip(scenes, systems)):
            label(draw, (12+600*i, 62), name, 14, MUTED, True)
            im.paste(frames[min(t, len(frames)-1)], (600*i, 78))
        x = 20
        for text, colour in key:
            draw.circle((x, 540), 5, colour)
            label(draw, (x+12, 540), text, 15, MUTED, anchor="lm")
            x += 40 + 8*len(text)
        images.append(im)
    animate(path, images, 150)
    return [e["outcome"] for e in ends]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    parser.add_argument("--map", type=int, default=3025)
    args = parser.parse_args()
    chart(args.out, json.loads((args.out/"recovery.json").read_text()))
    print(duel(args.out/"recovery.gif", args.map))
