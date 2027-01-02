"""Charts and an animated run from the building benchmark's saved results."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from .building import BUDGET, CELL, COLS, CONDITIONS, FOV, RADIUS
from .building_view import shoot
from .pilot import Policy
from .render import BG, BLUE, GOLD, LIGHT, MINT, MUTED, label
from .stress import ABLATIONS, rollout

PINK, RED, VIOLET = "#e27a96", "#ff6b6b", "#cd78d7"
NAMES = {"clean": "No faults", "dark": "Dark\nrooms", "people": "People", "mismatch": "Wrong\nmatches",
         "delay": "Late\nresults", "slip": "Slippery\nfloors", "everything": "All five\nat once"}
TITLES = {"never": "Wheels and gyro only", "fixed": "Fixed interval", "threshold": "Uncertainty",
          "expected": "Expected information", "learned": "Learned"}
WITHOUT = {"full": "Full system", "no gate": "No outlier gate", "no self-doubt": "No self-doubt",
           "no rewind": "No rewinding", "no bias learning": "No bias learning",
           "nearest-beacon aim": "No wall-aware aim", "no stop-and-look": "No stop-and-look",
           "no room memory": "No room memory"}


def blend(a, b, t):
    a, b = [np.array([int(c[i:i+2], 16) for i in (1, 3, 5)]) for c in (a, b)]
    return tuple(np.rint(a + (b-a)*np.clip(t, 0, 1)).astype(int).tolist())


def grid(draw, x, y, rows, columns, value, changed, width=108, height=44):
    """Heat table of arrival rates. `changed` marks cells whose paired interval excludes zero."""
    for i, (key, title) in enumerate(rows):
        label(draw, (x-16, y+i*height+height/2), title, 16, anchor="rm")
        for j, column in enumerate(columns):
            v = value(column, key)
            box = (x+j*width+2, y+i*height+2, x+(j+1)*width-2, y+(i+1)*height-2)
            draw.rounded_rectangle(box, 5, fill=blend("#1b2c42", "#1f8a76", v**1.5))
            mark = changed(column, key)
            label(draw, ((box[0]+box[2])/2, (box[1]+box[3])/2), f"{v:.0%}", 17,
                  LIGHT, bold=mark, anchor="mm")
            if mark:
                draw.rounded_rectangle(box, 5, outline=LIGHT, width=2)


def outside(interval):
    return interval[0] > 0 or interval[1] < 0


def chart(folder, data):
    columns = list(CONDITIONS)
    schedules = [(k, TITLES[k]) for k in data["schedules"]["clean"]]
    rows = [(k, WITHOUT[k]) for k in ABLATIONS]
    im = Image.new("RGB", (1060, 830), BG)
    draw = ImageDraw.Draw(im)
    n = data["maps"][1]-data["maps"][0]+1
    label(draw, (30, 24), "ARGOS   /   Arrivals when sensing goes wrong", 27, bold=True)
    label(draw, (30, 64), f"{n} unseen buildings per cell, {data['budget']} captures each", 17, MUTED)
    left, width = 250, 112
    def header(y):
        for j, c in enumerate(columns):
            words = NAMES[c].split("\n")
            for k, w in enumerate(words):
                label(draw, (left+(j+.5)*width, y-18*(len(words)-1-k)), w, 14, MUTED, anchor="mm")
    label(draw, (30, 118), "WHEN TO CAPTURE", 15, MINT, True)
    header(148)
    grid(draw, left, 164, schedules, columns, lambda c, k: data["schedules"][c][k]["arrived"],
         lambda c, k: k != "fixed" and outside(data["schedules"][c][k]["versus_fixed"]["paired_bootstrap95"]), width)
    y = 164+44*len(schedules)+34
    label(draw, (30, y-6), "TAKE ONE ABILITY AWAY", 15, MINT, True)
    grid(draw, left, y+20, rows, columns, lambda c, k: data["ablations"][c][k]["arrived"],
         lambda c, k: k != "full" and outside(data["ablations"][c][k]["versus_full"]["paired_bootstrap95"]), width)
    label(draw, (30, 830-32), "Outlined: differs from the fixed interval (top) or the full system (bottom), "
          "paired 95% interval over maps", 15, MUTED)
    im.save(folder/"stress.png")


class Scene:
    """Draws one decision: floor plan on the left, camera view on the right."""

    def __init__(self, title, scale=30, at=(30, 104)):
        self.title, self.k, self.at = title, scale, at
        self.path, self.belief, self.shots, self.frames = [], [], [], []

    def xy(self, p):
        return self.at[0]+self.k*p[0], self.at[1]+self.k*(13.5-p[1])

    def box(self, draw, x, y, w, h, fill):
        draw.rectangle([self.xy((x-w, y+h)), self.xy((x+w, y-h))], fill=fill)

    def floor(self, draw, world, pilot, used):
        """The building from above, with both paths and what was just seen."""
        plan, pose, x = world.layout, world.pose, pilot.tracker.x
        for i, light in enumerate(world.lights):
            c = (np.array([i % COLS, i//COLS])+.5)*CELL
            self.box(draw, *c, *CELL/2, "#24405c" if light == 1 else "#132234")
            if world.grip[i] < 1:
                for a in np.arange(-2.1, 2.2, .6):
                    for b in np.arange(-1.8, 1.9, .6):
                        draw.circle(self.xy(c+[a, b]), 1.4, "#6f8fb0")
        for (a, b, w, h), z in zip(plan.furniture, plan.heights):
            self.box(draw, a, b, w, h, "#8a7a6d" if z > .5 else "#5b5f69")
        for box in world.strangers:
            self.box(draw, *box, VIOLET)
        for wall in plan.walls:
            self.box(draw, *wall, "#7d9bb8")
        for b in plan.beacons:
            draw.circle(self.xy(b), 4, GOLD)
        draw.circle(self.xy(plan.goal), 11, outline=MINT, width=2)
        for p in world.people:
            draw.circle(self.xy(p), .22*self.k, PINK)
        if pilot.particles:
            for p in pilot.particles.s[::6, :2]:
                draw.circle(self.xy(p), 1.6, "#ffe08a")
        for x0, y0, w, h in pilot.found:           # what the robot has put on its own map
            draw.rectangle([self.xy((x0-w, y0+h)), self.xy((x0+w, y0-h))], outline=LIGHT, width=2)
        self.path.append(self.xy(pose))
        self.belief.append(self.xy(x))
        for line, colour in ((self.path, MINT), (self.belief, BLUE)):
            if len(line) > 1:
                draw.line(line, colour, 3)
        # 95% ellipse of the claimed position uncertainty.
        values, vectors = np.linalg.eigh(pilot.tracker.p[:2, :2])
        a = np.linspace(0, 2*np.pi, 40)
        ring = (vectors*np.sqrt(5.99*np.maximum(values, 1e-6))) @ np.stack([np.cos(a), np.sin(a)])
        draw.line([self.xy(x[:2]+q) for q in ring.T], BLUE, 2)
        for s in (-FOV/2, FOV/2):
            d = np.array([np.cos(world.heading+s), np.sin(world.heading+s)])
            draw.line([self.path[-1], self.xy(pose[:2]+1.6*d)], LIGHT, 1)
        draw.circle(self.path[-1], RADIUS*self.k, MINT)
        for i, ok in used:
            draw.line([self.belief[-1], self.xy(plan.beacons[i])], MINT if ok else RED, 2)
            draw.circle(self.xy(plan.beacons[i]), 7, outline=MINT if ok else RED, width=2)

    def __call__(self, world, pilot, action, packet, used):
        pose, x = world.pose, pilot.tracker.x
        im = Image.new("RGB", (1180, 532), BG)
        draw = ImageDraw.Draw(im)
        label(draw, (30, 22), f"ARGOS   /   {self.title}", 25, bold=True)
        label(draw, (1150, 28), f"{world.t*.25:05.2f} s", 18, MINT, anchor="ra")
        label(draw, (30, 74), "FLOOR PLAN", 14, MUTED, True)
        label(draw, (664, 74), "CAMERA", 14, MUTED, True)
        self.floor(draw, world, pilot, used)
        im.paste(shoot(world, 486, 292)[0], (664, 104))
        if action[3]:
            draw.rectangle((663, 103, 1150, 396), outline=GOLD, width=3)
        for k, (text, colour) in enumerate([("True path", MINT), ("Estimate", BLUE), ("Beacon", GOLD), ("Person", PINK)]):
            draw.circle((672+k*122, 424), 5, colour)
            label(draw, (684+k*122, 424), text, 15, MUTED, anchor="lm")
        status, colour = "Driving", MUTED
        if packet.bump:
            status, colour = "Touching a wall", RED
        elif packet.blocked:
            status, colour = "Waiting for a person", PINK
        elif used:
            bad = sum(not ok for _, ok in used)
            good = len(used)-bad
            parts = [f"{good} sighting{'s'*(good > 1)} used"]*(good > 0) + [f"{bad} rejected"]*(bad > 0)
            status, colour = ", ".join(parts), MINT if good else RED
        elif action[3]:
            status, colour = "Capture", GOLD
        elif not action[0] and not action[1]:
            status, colour = "Stopped to look", GOLD
        label(draw, (664, 448), status, 20, colour, True)
        error = np.linalg.norm(x[:2]-pose[:2])
        label(draw, (664, 484), f"Error {error:.2f} m     claimed ±{1.96*pilot.tracker.sigma:.2f} m     "
              f"{BUDGET-world.left} of {BUDGET} captures", 16, LIGHT)
        self.frames.append(im)


def replay(folder, data, seed, condition="everything"):
    chosen = data["chosen"]
    policy = Policy(chosen, data["settings"][chosen])
    scene = Scene(f"Building {seed}, all five faults")
    outcome = rollout(seed, condition, policy, scene)
    last = ImageDraw.Draw(scene.frames[-1])
    last.rectangle((660, 444, 1170, 476), fill=BG)
    label(last, (664, 448), outcome["outcome"].capitalize(), 20, MINT if outcome["arrived"] else RED, True)
    animate(folder/"building.gif", [*scene.frames[:-1:2], scene.frames[-1]])
    return outcome


def animate(path, images, pause=170):
    """Save a GIF with one palette, keeping room for the small bright marks."""
    w, h = images[0].size
    sample = Image.new("RGB", (w, 3*h), BG)
    for i, f in enumerate((images[0], images[len(images)//2])):
        sample.paste(f, (0, h*i))
    for i, colour in enumerate((MINT, BLUE, GOLD, PINK, RED, LIGHT, MUTED)):
        sample.paste(colour, (i*160, 2*h, i*160+160, 3*h))
    palette = sample.quantize(128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in images]
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=[pause]*(len(frames)-1)+[1800], loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/building"))
    parser.add_argument("--map", type=int, default=2018)
    args = parser.parse_args()
    results = json.loads((args.out/"stress.json").read_text())
    chart(args.out, results)
    print(replay(args.out, results, args.map))
