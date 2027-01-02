"""Plot the success and sensing cost of each evaluated policy."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(folder):
    rows = json.loads((folder / "eval.json").read_text())
    profiles = list(dict.fromkeys(tuple(r["profile"]) for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor="#101d30")
    fig.subplots_adjust(left=.22, right=.93, top=.70, bottom=.14, wspace=.28)
    fig.text(.04, .89, "ARGOS   /   What does sensing buy?", color="white",
             size=18, weight="bold")
    fig.text(.04, .81, "Noise profile     /     odometry · landmark · bias",
             color="#b3c9da", size=11)
    for ax, key, title, factor, limit in zip(
            axes, ("success_rate", "mean_senses"), ("Success (%)", "Requests per episode"),
            (100, 1), (100, 20)):
        ax.set_facecolor("#101d30")
        ax.set_title(title, color="white", loc="left", size=13)
        ax.set_xlim(-.03*limit, 1.04*limit)
        ax.set_ylim(len(profiles)-.5, -.5)
        ax.set_yticks(range(len(profiles)))
        ax.set_yticklabels(["  ·  ".join(f"{x:g}" for x in p) for p in profiles]
                           if ax is axes[0] else [])
        ax.tick_params(colors="#b3c9da", length=0, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(color="#30465f", axis="x")
        for i, (policy, label, color) in enumerate([
                ("no_sensing", "Odometry only", "#c6d4e6"),
                ("fixed_rate", "Fixed rate", "#52e0c2"),
                ("uncertainty_threshold", "Uncertainty threshold", "#ffae68"),
                ("reinforce", "REINFORCE", "#90a8ff")]):
            subset = [r for r in rows if r["policy"] == policy]
            ax.scatter([r[key]*factor for r in subset],
                       [profiles.index(tuple(r["profile"])) + (i-1.5)*.17 for r in subset],
                       color=color, s=45, label=label, zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               labelcolor="white", frameon=False, fontsize=11)
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    render(parser.parse_args().run_dir)
