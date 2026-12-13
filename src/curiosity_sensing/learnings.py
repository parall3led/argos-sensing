"""Auto-analyzer + durable cross-run log writer.

Two layers (same pattern as curiosity-ecosystem):
  - Per-run `observations.md`: flags notable events found in metrics/events.
  - `results/learnings.md`: append-only log with a dated section per run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import datetime as _dt
import csv
import json


@dataclass
class RunObservations:
    run_id: str
    seed: int
    policy: str
    steps: int
    episodes_done: int
    final_success: float
    final_return: float
    final_sensing_rate: float
    final_err: float
    mean_senses_per_ep: float
    notable: list[str] = field(default_factory=list)


def analyze(run_dir: Path) -> RunObservations:
    config = json.loads((run_dir / "config.json").read_text())
    rows: list[list[str]] = []
    with (run_dir / "metrics.csv").open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for row in reader:
            rows.append(row)
    idx = {k: i for i, k in enumerate(header)}
    last = rows[-1] if rows else [""] * len(header)
    final_success = float(last[idx["success_rate"]]) if rows else 0.0
    final_return = float(last[idx["mean_return"]]) if rows else 0.0
    final_sensing = float(last[idx["mean_sensing_rate"]]) if rows else 0.0
    final_err = float(last[idx["mean_err"]]) if rows else 0.0
    episodes_done = int(last[idx["episodes_done"]]) if rows else 0

    # Scan events for drift / bias / drop patterns.
    senses: list[int] = []
    biased_counts: dict[str, int] = {"biased": 0, "unbiased": 0}
    ep_returns: list[float] = []
    ep_success: list[bool] = []
    events_path = run_dir / "events.jsonl"
    if events_path.exists():
        with events_path.open() as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("kind") == "episode_end":
                    senses.append(int(obj.get("senses_used", 0)))
                    ep_returns.append(float(obj.get("episode_return", 0.0)))
                    ep_success.append(bool(obj.get("success", False)))
    mean_senses = (sum(senses) / len(senses)) if senses else 0.0

    notable: list[str] = []
    # Drift divergence: belief error often above threshold.
    err_vals = [float(r[idx["mean_belief_err"]]) for r in rows]
    if err_vals and max(err_vals) > 5.0 and err_vals[-1] > 2.5:
        notable.append(
            f"Belief drift sustained: final belief error {err_vals[-1]:.2f} with peak {max(err_vals):.2f}."
        )
    if final_success < 0.3:
        notable.append(
            f"Policy underperformed: final success rate {final_success:.2f} — "
            "likely insufficient training steps or hyperparameter mismatch."
        )
    if final_success >= 0.8:
        notable.append(
            f"Strong success rate ({final_success:.2f}); the policy reliably reaches the goal."
        )
    if mean_senses >= 0.9 * config["env"]["sense_budget"]:
        notable.append(
            f"Sensing budget nearly exhausted every episode (mean {mean_senses:.1f} of {config['env']['sense_budget']}); "
            "cost of sensing may be too low relative to shaping."
        )
    if 0 < mean_senses <= 0.5:
        notable.append(
            f"Very low mean senses per episode ({mean_senses:.2f}); "
            "policy relies on odometry alone — fragile under bias/drop."
        )
    # Variance across episodes.
    if ep_returns:
        import statistics
        if len(ep_returns) > 10:
            sd = statistics.pstdev(ep_returns)
            if sd > 10.0:
                notable.append(
                    f"Episode-return variance high (sd {sd:.1f}); a noise-sensitive policy."
                )
    if not notable:
        notable.append("No standout events; dynamics stayed within nominal ranges.")

    return RunObservations(
        run_id=config["run_id"],
        seed=int(config["seed"]),
        policy=config.get("policy", "?"),
        steps=int(config["steps"]),
        episodes_done=episodes_done,
        final_success=final_success,
        final_return=final_return,
        final_sensing_rate=final_sensing,
        final_err=final_err,
        mean_senses_per_ep=mean_senses,
        notable=notable,
    )


def write_run_observations(obs: RunObservations, run_dir: Path) -> Path:
    path = run_dir / "observations.md"
    lines = [
        f"# Observations: {obs.run_id}",
        "",
        f"- Policy: `{obs.policy}`",
        f"- Seed: `{obs.seed}`",
        f"- Steps: {obs.steps}",
        f"- Episodes completed: {obs.episodes_done}",
        f"- Final success rate: {obs.final_success:.3f}",
        f"- Final mean return: {obs.final_return:.3f}",
        f"- Final mean sensing rate: {obs.final_sensing_rate:.3f}",
        f"- Mean senses per episode: {obs.mean_senses_per_ep:.2f}",
        "",
        "## Notable",
        "",
    ]
    lines.extend(f"- {item}" for item in obs.notable)
    path.write_text("\n".join(lines) + "\n")
    return path


def append_to_learnings(obs: RunObservations, learnings_path: Path) -> None:
    header = (
        "# Curiosity Sensing — Learnings Log\n"
        "\n"
        "Append-only log. Each run adds a dated section with what the metrics\n"
        "showed and any notable events the analyzer flagged. Hand-written\n"
        "insights can be added by editing a run's section directly.\n"
        "\n"
    )
    if not learnings_path.exists():
        learnings_path.parent.mkdir(parents=True, exist_ok=True)
        learnings_path.write_text(header)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    section = [
        f"## {stamp} — {obs.run_id} ({obs.policy})",
        "",
        f"- Seed: `{obs.seed}` · Steps: {obs.steps} · Episodes: {obs.episodes_done}",
        f"- Success rate (final): {obs.final_success:.3f} · "
        f"Mean return (final): {obs.final_return:.3f}",
        f"- Mean sensing rate: {obs.final_sensing_rate:.3f} · "
        f"Mean senses/ep: {obs.mean_senses_per_ep:.2f}",
        "",
        "**Notable:**",
    ]
    section.extend(f"- {item}" for item in obs.notable)
    section.append("")
    with learnings_path.open("a") as fh:
        fh.write("\n".join(section) + "\n")
