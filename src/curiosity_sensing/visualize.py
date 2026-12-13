"""Render learning curves from a run directory.

If sibling runs (`<run_id>_baseline_<pol>`) exist in the same `runs/` dir with
the same base `run_id`, their curves are overlaid for comparison. The headline
curves.png is a 4-panel summary matching the plan: learning curve, sensing
rate, mean error, success rate.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_metrics(run_dir: Path) -> dict[str, np.ndarray]:
    path = run_dir / "metrics.csv"
    rows: list[list[str]] = []
    with path.open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for row in reader:
            rows.append(row)
    if not rows:
        return {}
    arr = np.array(rows)
    out = {header[i]: arr[:, i] for i in range(len(header))}
    return out


def _companion_runs(run_dir: Path) -> list[tuple[str, Path]]:
    """Find companion baseline runs for overlay plotting."""
    parent = run_dir.parent
    base = run_dir.name
    out: list[tuple[str, Path]] = []
    for sibling in parent.iterdir():
        if not sibling.is_dir():
            continue
        if sibling == run_dir:
            continue
        name = sibling.name
        for pol in ("fixed_rate", "uncertainty_threshold", "reinforce"):
            if name == f"{base}_baseline_{pol}":
                out.append((pol, sibling))
    return sorted(out)


def plot_curves(run_dir: Path, out_path: Path | None = None) -> Path:
    primary = _read_metrics(run_dir)
    if not primary:
        raise RuntimeError(f"no metrics in {run_dir}")
    others = [(name, _read_metrics(p)) for name, p in _companion_runs(run_dir)]
    others = [(n, m) for n, m in others if m]

    def _col(m, key, dtype=float):
        return np.array([dtype(x) for x in m[key]])

    step = _col(primary, "step", int)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True)
    fig.suptitle(f"Curiosity Sensing — {run_dir.name}", fontsize=12)

    def _plot(ax, key, title, ylabel, color_primary):
        y = _col(primary, key)
        ax.plot(step, y, color=color_primary, label=f"primary ({_policy_of(run_dir)})",
                linewidth=1.8)
        for i, (name, m) in enumerate(others):
            s2 = _col(m, "step", int)
            y2 = _col(m, key)
            ax.plot(s2, y2, label=name, linewidth=1.2, alpha=0.9,
                    color=_COMPANION_COLORS[i % len(_COMPANION_COLORS)])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    _plot(axes[0, 0], "mean_return", "Learning curve (mean episode return)",
          "return", "#1f4e79")
    _plot(axes[0, 1], "mean_sensing_rate", "Sensing rate per step",
          "P(sense)", "#9c4a1c")
    _plot(axes[1, 0], "mean_err", "Mean true-distance to goal",
          "distance", "#6b2070")
    _plot(axes[1, 1], "success_rate", "Rolling success rate",
          "P(success)", "#2b7a0b")
    axes[1, 0].set_xlabel("train step")
    axes[1, 1].set_xlabel("train step")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if out_path is None:
        out_path = run_dir / "curves.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


_COMPANION_COLORS = ["#d95f02", "#7570b3", "#e7298a", "#66a61e"]


def _policy_of(run_dir: Path) -> str:
    import json
    p = run_dir / "config.json"
    if not p.exists():
        return run_dir.name
    try:
        return json.loads(p.read_text()).get("policy", "?")
    except Exception:
        return "?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    out = plot_curves(args.run_dir)
    print(f"Wrote curves: {out}")


if __name__ == "__main__":
    main()
