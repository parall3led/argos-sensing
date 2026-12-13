"""Animate one sampled world's trajectory from a training run.

Reads `replay.npz` written by `train.py`, finds the first fully captured
episode (or the longest prefix we have), and renders:
  - landmarks (small gray squares)
  - goal (green circle)
  - true agent trajectory (orange line)
  - belief mean trajectory (blue dashed)
  - 2-sigma belief ellipse at the current frame
  - sense events: amber star at reading location with a line back to the agent
  - HUD: step, sense budget remaining, last reward

Uses `matplotlib.animation.PillowWriter` to produce a plain `.gif` with no
imageio dependency.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse


def _select_episode(episode: np.ndarray) -> tuple[int, int]:
    """Return (start, end_exclusive) indices of the first full episode we have."""
    if episode.size == 0:
        return 0, 0
    first = int(episode[0])
    # Find the start of episode `first + 1` (or end of array).
    change = np.where(episode != first)[0]
    if change.size == 0:
        return 0, episode.size
    start = 0
    end = int(change[0])
    # If first frame of the capture was mid-episode, hop to next full one.
    if end < 20 and change.size > 1:
        start = int(change[0])
        # end = start of episode after that
        second_change = np.where(episode[start:] != episode[start])[0]
        if second_change.size:
            end = start + int(second_change[0])
        else:
            end = episode.size
    return start, end


def animate(run_dir: Path, out_path: Path | None = None, fps: int = 12) -> Path:
    data = np.load(run_dir / "replay.npz", allow_pickle=False)
    episode = data["episode"]
    start, end = _select_episode(episode)
    if end - start < 2:
        start, end = 0, episode.size
    sl = slice(start, end)
    agent = data["agent"][sl]
    goal = data["goal"][sl]
    landmarks = data["landmarks"][sl]
    belief_mu = data["belief_mu"][sl]
    belief_cov = data["belief_cov"][sl]
    sensed = data["sensed"][sl]
    reading = data["reading"][sl]
    sense_remaining = data["sense_remaining"][sl]
    reward = data["reward"][sl]
    step = data["step"][sl]
    T = agent.shape[0]

    # Figure.
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.set_facecolor("#0e1512")
    ax.set_aspect("equal", adjustable="box")
    # Arena bounds inferred from captured data.
    lo = float(np.minimum(agent.min(), landmarks.min()) - 1.0)
    hi = float(np.maximum(agent.max(), landmarks.max()) + 1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([])
    ax.set_yticks([])
    # Static elements.
    goal_point = ax.scatter([goal[0, 0]], [goal[0, 1]], s=180, marker="o",
                            c="#2b7a0b", edgecolors="white", linewidths=1.2,
                            zorder=3, label="goal")
    landmark_scat = ax.scatter(landmarks[0, :, 0], landmarks[0, :, 1], s=70,
                               marker="s", c="#bfbfbf", alpha=0.8, zorder=1,
                               label="landmark")
    # Dynamic elements.
    (true_line,) = ax.plot([], [], color="#ffd166", linewidth=2.0, zorder=2,
                            label="true path")
    (belief_line,) = ax.plot([], [], color="#4ea2ff", linewidth=1.2, linestyle="--",
                              zorder=2, label="belief path")
    agent_marker = ax.scatter([], [], s=80, c="#ffd166", edgecolors="white",
                               linewidths=1.0, zorder=4, label="agent")
    belief_marker = ax.scatter([], [], s=50, c="#4ea2ff", marker="+",
                                zorder=4, label="belief mu")
    sense_marker = ax.scatter([], [], s=120, c="#ff6b6b", marker="*",
                               edgecolors="white", linewidths=0.8, zorder=5,
                               label="sense reading")
    ellipse = Ellipse(xy=(0, 0), width=1.0, height=1.0, angle=0.0,
                      edgecolor="#4ea2ff", facecolor="none", linewidth=1.0, alpha=0.6)
    ax.add_patch(ellipse)
    hud = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
                  color="white", family="monospace", fontsize=9,
                  bbox=dict(facecolor="#1a1f1b", alpha=0.7, edgecolor="none"))
    ax.legend(loc="lower right", fontsize=7, framealpha=0.7)

    def ellipse_from_cov(mu, cov):
        """2-sigma axis-aligned-ish ellipse from 2x2 cov."""
        vals, vecs = np.linalg.eigh(cov + np.eye(2) * 1e-6)
        vals = np.maximum(vals, 1e-6)
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        w = 2 * 2 * np.sqrt(vals[0])  # 2-sigma
        h = 2 * 2 * np.sqrt(vals[1])
        return w, h, angle

    def update(i):
        true_line.set_data(agent[: i + 1, 1], agent[: i + 1, 0])  # xy swap? arena is y,x stored
        # We stored positions as (y, x) in env — but swap only if that's the case.
        # env.agent is (B, 2) in (row, col) ordering? Looking at env.py: delta is
        # (dy, dx) so axis 0 is "y" (row-like). For scatter we want (x, y).
        true_line.set_data(agent[: i + 1, 1], agent[: i + 1, 0])
        belief_line.set_data(belief_mu[: i + 1, 1], belief_mu[: i + 1, 0])
        agent_marker.set_offsets(np.array([[agent[i, 1], agent[i, 0]]]))
        belief_marker.set_offsets(np.array([[belief_mu[i, 1], belief_mu[i, 0]]]))
        if sensed[i]:
            sense_marker.set_offsets(np.array([[reading[i, 1], reading[i, 0]]]))
            sense_marker.set_alpha(1.0)
        else:
            sense_marker.set_offsets(np.empty((0, 2)))
        w, h, ang = ellipse_from_cov(belief_mu[i], belief_cov[i])
        ellipse.set_center((belief_mu[i, 1], belief_mu[i, 0]))
        ellipse.set_width(w)
        ellipse.set_height(h)
        ellipse.set_angle(ang)
        # Update landmarks (they can shift slightly across resets; here they stay).
        landmark_scat.set_offsets(np.column_stack([landmarks[i, :, 1], landmarks[i, :, 0]]))
        goal_point.set_offsets(np.array([[goal[i, 1], goal[i, 0]]]))
        hud.set_text(
            f"step {int(step[i])}\n"
            f"sense budget {int(sense_remaining[i])}\n"
            f"reward      {reward[i]:+.2f}\n"
            f"{'SENSED' if sensed[i] else '      '}"
        )
        return true_line, belief_line, agent_marker, belief_marker, sense_marker, ellipse, hud

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=False)
    if out_path is None:
        out_path = run_dir / "replay.gif"
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--fps", type=int, default=12)
    args = p.parse_args()
    out = animate(args.run_dir, fps=args.fps)
    print(f"Replay written: {out}")


if __name__ == "__main__":
    main()
