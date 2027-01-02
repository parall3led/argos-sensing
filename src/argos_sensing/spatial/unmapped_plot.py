"""Chart and side-by-side animation for furniture that the floor plan lacks."""
import json
from dataclasses import replace

from matplotlib.figure import Figure

from . import options
from .building import CONDITIONS
from .recovery_plot import KEY, duel
from .stress_plot import VIOLET
from .unmapped import SYSTEMS

BG, WHITE, MUTED, GRID = "#0e1c2c", "#eef6ff", "#a9bbd0", "#22364c"
LINES = [("all three", "With the three repairs", "#2bb394", "D"), ("recovery", "Recovery", "#6c93ec", "s"),
         ("stress test", "Stress-test robot", "#d6883c", "o")]
PANELS = [("clean", "Nothing else wrong"), ("everything", "All five faults on")]


def chart(folder, data):
    n = data["maps"][1]-data["maps"][0]+1
    fig = Figure(figsize=(11, 5.4), facecolor=BG)
    fig.text(.045, .91, "Furniture the robot was never told about", color=WHITE, size=19, weight="bold")
    fig.text(.045, .85, f"Arrivals in {n} buildings not used before. Bars are 95% intervals.", color=MUTED, size=11.5)
    for i, (fault, title) in enumerate(PANELS):
        ax = fig.add_axes([.075+.475*i, .12, .36, .54], facecolor=BG)
        ax.set_title(title, color=WHITE, size=12.5, loc="left", pad=12)
        cells = {int(k): v for k, v in data["cells"][fault].items()}
        for j, (key, name, colour, marker) in enumerate(LINES):
            x = sorted(cells)
            y = [100*cells[k][key]["arrived"] for k in x]
            low, high = zip(*[[100*v for v in cells[k][key]["wilson95"]] for k in x])
            shifted = [v+.16*(j-1) for v in x]          # so that the bars do not hide each other
            ax.vlines(shifted, low, high, color=colour, lw=1.5, alpha=.55, zorder=2)
            ax.plot(shifted, y, color=colour, lw=2, marker=marker, ms=8, mec=BG, mew=1.5, zorder=5-j, label=name)
            ax.annotate(f"{y[-1]:.0f}%", (shifted[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                        color=WHITE, size=12, weight="bold", va="center")
        ax.set(xlim=(-.9, max(cells)+2.4), ylim=(0, 104), xticks=sorted(cells), yticks=range(0, 101, 25))
        ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
        ax.set_xlabel("Pieces of furniture missing from its map", color=MUTED, size=11)
        ax.tick_params(colors=MUTED, length=0, labelsize=10.5)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.036, .835), ncol=3,
               frameon=False, labelcolor=MUTED, fontsize=11, handletextpad=.5, columnspacing=1.6)
    fig.savefig(folder/"unmapped.png", dpi=140)


def main():
    parser = options.parser(__doc__, "results/building", workers=False)
    parser.add_argument("--map", type=int, default=4007)
    args = parser.parse_args()
    chart(args.out, json.loads((args.out/"unmapped.json").read_text()))
    key = [*KEY[:4], ("Not on its map", VIOLET), ("Added by the robot", "#f4f8fd"), KEY[4]]
    print(duel(args.out/"unmapped.gif", args.map, replace(CONDITIONS["everything"], unmapped=12),
               {"RECOVERY": SYSTEMS["recovery"], "WITH THE THREE REPAIRS": SYSTEMS["all three"]},
               "all five faults, 12 pieces not on its map", key))


if __name__ == "__main__":
    main()
