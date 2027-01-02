"""Render paired gaze results from the repository root."""
import json

import numpy as np
from matplotlib.figure import Figure

from . import options


def plot(folder):
    scores = json.loads((folder / "scores.json").read_text())
    trials = scores["trials"]
    mint, blue, white = "#45e0be", "#84acff", "#eef6ff"
    fig = Figure(figsize=(11, 3.7), facecolor="#0e1c2c")
    fig.text(.035, .86, "Where should the camera look?", color=white, size=20, weight="bold")
    fig.text(.96, .87, f'{len(trials["nearest"])} paired maps', ha="right", color=mint, size=14)
    for i, (title, key, scale) in enumerate([
            ("Captures with a detection", "hit_rate", 1),
            ("Mean position error (RMSE)", "rmse", 100)]):
        ax = fig.add_axes([.038+i*.51, .19, .435, .49])
        ax.set(xlim=(0, 1), ylim=(0, 2.4))
        ax.axis("off")
        ax.text(0, 2.24, title, color=white, size=14, weight="bold")
        for y, name, label, color in [(1.34, "nearest", "Nearest beacon", blue),
                                       (.34, "learned", "Learned aim", mint)]:
            value = scores["summary"][name][key]*scale
            length = value if not i else value/16
            text = f"{value:.1%}" if not i else f"{value:.2f} cm"
            ax.text(0, y+.22, label, color=white, size=12)
            ax.text(1, y+.22, text, ha="right", color=color, size=13, weight="bold")
            ax.barh(y, 1, height=.13, color="#293d52")
            ax.barh(y, length, height=.13, color=color)
    lo, hi = np.array(scores["paired_bootstrap95"])*100
    fig.text(.038, .075, f"Change in mean error with learned aim    /    95% bootstrap interval   {lo:+.2f} to {hi:+.2f} cm",
             color="#bbcee3", size=12)
    fig.savefig(folder / "comparison.png", dpi=140)


if __name__ == "__main__":
    plot(options.parser(__doc__, "results/gaze", workers=False).parse_args().out)
