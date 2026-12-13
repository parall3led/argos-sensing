"""Render remembered capture outcomes and the latest estimated route."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Wedge

from .experiment import rollout
from .memory import SpatialMemory
from .world import Room


def render(seed=100):
    memory = SpatialMemory()
    route = [(1, 3)]
    shots = []

    def record(room, request, seen):
        route.append(tuple(room.mu))
        if request:
            shots.append((*room.mu, np.degrees(room.pan), seen))

    for n in range(4):
        rollout(seed, "fixed", 5, memory=memory, noise_seed=10000 + 4 * seed + n,
                record=record if n == 3 else None)
    room = Room(seed)
    bg, ink, muted = "#09121f", "#edf5ff", "#9fb5cc"
    cyan, amber = "#58ece1", "#ff9857"
    fig = Figure(figsize=(12, 7.5), facecolor=bg)
    ax = fig.add_axes([.05, .13, .9, .72])
    ax.set(xlim=(-.13, 12.13), ylim=(-.13, 6.13), aspect="equal")
    ax.axis("off")
    for (x, y), count in np.ndenumerate(memory.visits):
        ax.add_patch(Rectangle((x, y), .98, .98, color="#152438"))
        if count:
            ax.add_patch(Rectangle((x, y), .98, .98, color="#3384bb",
                                   alpha=min(.68, count / 24)))
    for x, y, w, h in room.walls:
        ax.add_patch(Rectangle((x-w, y-h), w*2, h*2, color="#90abc3"))
    ax.scatter(*room.beacons[:, :2].T, marker="D", c=ink, s=42)
    for x, y, angle, hits in shots:
        color = cyan if hits else amber
        ax.add_patch(Wedge((x, y), .88, angle-38, angle+38, color=color, alpha=.26))
        ax.scatter(x, y, s=86, c=color, edgecolors=bg, linewidths=2, zorder=5)
    ax.plot(*np.array(route).T, color=ink, lw=2, zorder=4)
    for x, label in ((1, "START"), (11, "GOAL")):
        ax.text(x, 2.55, label, color=ink, size=10, weight="bold", ha="center")
    ax.scatter(11, 3, s=150, facecolors="none", edgecolors=ink, linewidths=2, zorder=6)
    def label(x, y, text, size=11, color=muted):
        fig.text(x, y, text, color=color, fontsize=size, weight="bold")
    label(.055, .91, "ARGOS   /   Spatial memory", 22, ink)
    label(.056, .865, f"MAP {seed}     •     PASS 04     •     ESTIMATED ROUTE", 10)
    label(.71, .915, f"{np.count_nonzero(memory.visits)} cells visited", 14, cyan)
    label(.71, .868, f"{len(shots)} captures this pass")
    label(.055, .065, "■   Visit density", 11, "#64afe0")
    label(.26, .065, "◆   Beacon", 11, ink)
    label(.43, .065, "●   Detection", 11, cyan)
    label(.62, .065, "●   Miss", 11, amber)
    label(.77, .065, "Grid spacing   1 m")
    fig.savefig(Path("results/spatial/memory.png"), dpi=120)


if __name__ == "__main__":
    render()
