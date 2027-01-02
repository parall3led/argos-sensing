"""Chart the compute needed for a given tracking error under each capture price."""
import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import options

BG, WHITE, MUTED, GRID = "#0e1c2c", "#eef6ff", "#a9bbd0", "#22364c"
SERIES = [("flat", "requests", "One frame per capture", "#d6883c", "o"),
          ("deadband", "compute", "Changed tiles only", "#6c93ec", "s"),
          ("motion", "compute_motion", "Changed tiles, last view moved", "#2bb394", "D")]


def plot(folder):
    data = json.loads((folder / "compute.json").read_text())
    rows = sorted((r for r in data["frontier"] if r["schedule"] == "fixed"),
                  key=lambda r: r["setting"])
    budget = data["budget_frames"]
    fig = Figure(figsize=(11, 5.2), facecolor=BG)
    fig.text(.045, .91, "What a capture costs decides how often to look",
             color=WHITE, size=19, weight="bold")
    fig.text(.045, .85, "Fixed-interval schedules on 32 unseen maps. Each row of points is one "
             "schedule, priced three ways.", color=MUTED, size=11.5)
    ax = fig.add_axes([.075, .13, .615, .64], facecolor=BG)
    for key, column, label, color, marker in SERIES:
        x = [r[column] for r in rows]
        y = [100*r["rmse"] for r in rows]
        ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, mec=BG, mew=1.5, zorder=3)
    # Name the schedules once, on the flat-priced line.
    for r in rows:
        every = "every step" if r["setting"] == 1 else f'every {r["setting"]}'
        ax.annotate(every, (r["requests"], 100*r["rmse"]), xytext=(0, 9),
                    textcoords="offset points", color=MUTED, size=9.5, ha="center")
    ax.axvline(budget, color=MUTED, lw=1, ls=(0, (4, 4)), zorder=1)
    ax.text(budget+.4, ax.get_ylim()[1]*.97, f"{budget}-frame budget", color=MUTED, size=10.5, va="top")
    ax.set_xlim(0, 44)
    ax.set_ylim(0, None)
    ax.set_xlabel("Compute spent per run (full-frame equivalents)", color=MUTED, size=11)
    ax.set_ylabel("Mean position error (cm)", color=MUTED, size=11)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    best = {k: min(v.values(), key=lambda r: (-r["success"], r["rmse"]))
            for k, v in data["budgeted"].items()}
    fig.text(.725, .735, f"Lowest error within {budget} frames", color=MUTED, size=11, va="top")
    for i, (key, _, label, color, marker) in enumerate(SERIES):
        y = .585 - i*.15
        row = best[key]
        fig.lines.append(Line2D([.725, .7385, .752], [y+.055]*3, color=color, lw=2.5, marker=marker,
                                ms=7, mec=BG, mew=1.5, markevery=[1], transform=fig.transFigure))
        fig.text(.762, y+.055, label, color=WHITE, size=11, va="center")
        fig.text(.725, y-.02, f'{100*row["rmse"]:.1f} cm', color=WHITE, size=19, weight="bold")
        fig.text(.832, y-.012, f'{row["requests"]:.0f} captures', color=MUTED, size=10.5)
    lo, hi = (100*v for v in data["best_vs_flat"]["motion"]["paired_bootstrap95"])
    fig.text(.725, .10, f"Third against first: {lo:+.1f} to {hi:+.1f} cm\n(95% paired bootstrap over maps)",
             color=MUTED, size=10, va="bottom")
    fig.savefig(folder / "frontier.png", dpi=140)


if __name__ == "__main__":
    plot(options.parser(__doc__, "results/compute", workers=False).parse_args().out)
