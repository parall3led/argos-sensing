"""Headless 3D observer replay. Rendered pixels never enter the policy."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
from .world import FOV, BUDGET
from .experiment import rollout

BG, LIGHT, MUTED = "#0e1c2c", "#f4f8fd", "#a9bbd0"
MINT, GOLD, BLUE = "#45e0be", "#ffb468", "#84acff"


def label(draw, xy, text, size=17, color=LIGHT, bold=False, anchor="la"):
    file = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
    font = ImageFont.truetype(str(Path(get_data_path())/"fonts/ttf"/file), size)
    draw.text(xy, text, fill=color, font=font, anchor=anchor)


def cast(model, data, eye, heading, width, height, body=1):
    """Pinhole rays from `eye` and what each one hits: geom ids (-1 for
    nothing), ranges, surface normals and world points."""
    y, x = np.mgrid[:height, :width]
    u = (x-width/2)*np.tan(FOV/2)*2/width
    v = (height/2-y)*np.tan(FOV/2)*2/width
    c, s = np.cos(heading), np.sin(heading)
    rays = np.stack([c+s*u, s-c*u, v], axis=-1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    ids = np.empty(len(rays), np.int32)
    depths = np.empty(len(rays))
    normals = np.empty_like(rays)
    mj.mj_multiRay(model, data, eye, rays.ravel(), None, True, body,
                   ids, depths, normals.ravel(), len(rays), 30.)
    return ids, depths, normals, eye + rays*depths[:, None]


def shoot(room, width=320, height=192):
    """Shaded colour image and range image, NaN where a ray hits nothing."""
    ids, depths, normals, xyz = cast(room.model, room.data, room.eye, room.pan, width, height)
    floor = ids == 0
    rgb = np.full_like(xyz, [123, 160, 195])
    rgb[ids < 0] = [28, 44, 64]
    rgb[floor] = [64, 86, 108]
    rgb[floor & (np.mod(xyz[:, :2], 1).min(axis=1) < .025)] = [119, 156, 178]
    rgb[(ids > 0) & (xyz[:, 2] < .14)] = [43, 62, 90]
    rgb[(ids > 0) & (abs(xyz[:, 2]-1.25) < .04)] = [81, 216, 201]
    rgb[ids >= room.first] = [255, 165, 58]
    shade = (.86 + normals @ [.16, -.12, .23]) / (1+.08*depths)
    shade[ids < 0] = 1
    pixels = np.clip(rgb*shade[:, None], 0, 255).astype(np.uint8).reshape(height, width, 3)
    return Image.fromarray(pixels), np.where(depths >= 0, depths, np.nan).reshape(height, width)


def camera(room, width=320, height=192, depth=False):
    return shoot(room, width, height)[1 if depth else 0]


def replay(folder, params):
    frames, path, belief = [], [], []
    def xy(p):
        return (40+38*p[0], 361-38*p[1])

    def record(room, request, hits):
        im = Image.new("RGB", (1040, 476), BG)
        draw = ImageDraw.Draw(im)
        label(draw, (32, 23), "ARGOS   /   Indoor navigation", 26, bold=True)
        label(draw, (1005, 28), f"MAP 100     {room.t*.25:05.2f} s", 18, MINT, anchor="ra")
        label(draw, (34, 82), "01    POSITION ESTIMATE", 15, MUTED, True)
        label(draw, (530, 82), "02    CAMERA PREVIEW", 15, MUTED, True)
        draw.rectangle((40, 133, 496, 361), fill="#192f46")
        for x, y, w, h in room.walls:
            draw.rectangle([xy((x-w, y+h)), xy((x+w, y-h))], fill="#6683a0")
        for b in room.beacons:
            draw.circle(xy(b), 5, GOLD)
        draw.circle(xy(room.route[-1]), 12, outline=MINT, width=2)
        path.append(xy(room.data.qpos))
        belief.append(xy(room.mu))
        for line, color in ((path, MINT), (belief, BLUE)):
            if len(line) > 1:
                draw.line(line, color, 3)
            draw.circle(line[-1], 5, color)
        for a in (room.pan-FOV/2, room.pan+FOV/2):
            d = np.array([np.cos(a), np.sin(a), 0.])
            _, r = room.ray(d)
            draw.line([path[-1], xy(room.data.qpos+d[:2]*min(r, 2.2))], LIGHT, 2)
        im.paste(camera(room).resize((480, 288)), (529, 108))
        label(draw, (35, 384), "●  True path", 16, MINT)
        label(draw, (177, 384), "●  Estimate", 16, BLUE)
        label(draw, (317, 384), "●  Beacon", 16, GOLD)
        label(draw, (35, 432), f"Learned sensing     /     {BUDGET-room.left} of {BUDGET} captures", 18)
        status = ("Beacon acquired" if hits else "No detection") if request else "Inertial tracking"
        label(draw, (530, 432), status, 18, GOLD if request else MUTED, True)
        label(draw, (1007, 432), f"Error  {np.linalg.norm(room.mu-room.data.qpos):.2f} m",
              18, LIGHT, anchor="ra")
        frames.append(im)
    rollout(100, "learned", params, record)
    frames[0].save(folder/"indoor.gif", save_all=True, append_images=frames[1:],
                   duration=[230]*(len(frames)-1)+[1300], loop=0)


def chart(folder, summary):
    im = Image.new("RGB", (1080, 515), BG)
    draw = ImageDraw.Draw(im)
    label(draw, (30, 24), "ARGOS   /   Sensing across 32 unseen maps", 27, bold=True)
    for x, title in zip([32, 260, 550, 824], ["Schedule", "Success", "Captures", "Position RMSE"]):
        label(draw, (x, 92), title, 18, MUTED, True)
    for i, (key, title) in enumerate(zip(["always", "never", "fixed", "threshold", "change", "learned"],
                                         ["Every step", "Inertial only", "Every 12 steps", "Uncertainty",
                                          "View change", "Learned"])):
        row = summary[key]
        y = 141 + i*53
        label(draw, (32, y), title, 18)
        for x, value, maximum, color, text in [
            (260, row["success"], 1, MINT, f'{row["success"]:.1%}'),
            (550, row["requests"], BUDGET, GOLD, f'{row["requests"]:.2f}'),
            (824, row["rmse"], 1.5, BLUE, f'{row["rmse"]:.3f} m')]:
            draw.rectangle((x, y+5, x+134, y+16), fill="#233950")
            if value:
                draw.rectangle((x, y+5, x+134*value/maximum, y+16), fill=color)
            label(draw, (x+146, y), text, 17)
    label(draw, (32, 467), "14 captures per episode    /    Lower position error means more accurate tracking", 17, MUTED)
    im.save(folder/"comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/spatial"))
    folder = parser.parse_args().out
    data = json.loads((folder/"experiment.json").read_text())
    chart(folder, data["summary"])
    replay(folder, data["params"]["learned"])
