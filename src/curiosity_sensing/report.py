"""Generate a self-contained REPORT.md from a run directory.

Embeds curves.png + replay.gif, headline metrics table, and a three-policy
comparison from eval.json (when present).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .events import summarize_events


def _read_metrics(run_dir: Path) -> dict[str, list[str]]:
    path = run_dir / "metrics.csv"
    out: dict[str, list[str]] = {}
    with path.open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        for key in header:
            out[key] = []
        for row in reader:
            for k, v in zip(header, row):
                out[k].append(v)
    return out


def generate(run_dir: Path) -> Path:
    config = json.loads((run_dir / "config.json").read_text())
    m = _read_metrics(run_dir)
    events = summarize_events(run_dir / "events.jsonl")
    obs_md = ""
    obs_path = run_dir / "observations.md"
    if obs_path.exists():
        obs_md = obs_path.read_text().strip()

    last = -1
    final_return = float(m["mean_return"][last]) if m.get("mean_return") else 0.0
    final_success = float(m["success_rate"][last]) if m.get("success_rate") else 0.0
    final_err = float(m["mean_err"][last]) if m.get("mean_err") else 0.0
    final_sensing = float(m["mean_sensing_rate"][last]) if m.get("mean_sensing_rate") else 0.0
    final_sps = float(m["steps_per_sec"][last]) if m.get("steps_per_sec") else 0.0
    episodes_done = int(m["episodes_done"][last]) if m.get("episodes_done") else 0

    ep_returns = events.get("episode_returns", []) or []
    ep_success = events.get("successes", []) or []
    ep_senses = events.get("senses_used", []) or []
    n_ep = len(ep_returns)
    mean_ret_all = sum(ep_returns) / n_ep if n_ep else 0.0
    succ_rate_all = (sum(1 for x in ep_success if x) / n_ep) if n_ep else 0.0
    mean_senses_all = sum(ep_senses) / n_ep if n_ep else 0.0

    lines = [
        f"# Curiosity Sensing Report — {config['run_id']}",
        "",
        f"- Policy: `{config.get('policy', '?')}`",
        f"- Seed: `{config['seed']}`",
        f"- Steps: {config['steps']} · Batch: {config.get('batch', '?')}",
        f"- Arena: {config['env']['arena_size']}×{config['env']['arena_size']}  ·  "
        f"landmarks: {config['env']['n_landmarks']}  ·  sense budget: {config['env']['sense_budget']}",
        "",
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Episodes completed | {episodes_done} |",
        f"| Mean episode return (rolling, final) | {final_return:.3f} |",
        f"| Mean episode return (all) | {mean_ret_all:.3f} |",
        f"| Success rate (rolling, final) | {final_success:.3f} |",
        f"| Success rate (all) | {succ_rate_all:.3f} |",
        f"| Mean senses per episode (all) | {mean_senses_all:.2f} / {config['env']['sense_budget']} |",
        f"| Mean sensing rate per step (final) | {final_sensing:.3f} |",
        f"| Mean true distance to goal (final) | {final_err:.3f} |",
        f"| Env steps/sec (final snapshot) | {final_sps:.0f} |",
        "",
    ]

    # Three-policy comparison table from eval.json if present.
    eval_path = run_dir / "eval.json"
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text())
        # Group by (policy, profile).
        lines += [
            "## Held-out evaluation (three-policy comparison)",
            "",
            "Noise profiles are `(odom_std, landmark_std, bias_scale)` and are not "
            "encountered during training in this exact form.",
            "",
            "| Policy | Profile | Mean return | Success | Senses/ep | Final dist |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in eval_data:
            prof = r["profile"]
            lines.append(
                f"| {r['policy']} | ({prof[0]:.2f}, {prof[1]:.2f}, {prof[2]:.2f}) | "
                f"{r['mean_return']:.2f} | {r['success_rate']:.2f} | "
                f"{r['mean_senses']:.2f} | {r['mean_final_distance']:.2f} |"
            )
        lines.append("")

    lines += [
        "## Figures",
        "",
        "![learning curves](./curves.png)",
        "",
        "![replay](./replay.gif)",
        "",
        "## Auto-analyzer notes",
        "",
        obs_md if obs_md else "_(no observations)_",
        "",
        "## Interpreting these numbers",
        "",
        _interpret(config, final_success, final_sensing, succ_rate_all),
        "",
    ]
    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n")
    return report_path


def _interpret(config, final_success, final_sensing, succ_rate_all) -> str:
    bits: list[str] = []
    pol = config.get("policy", "?")
    if final_success >= 0.6:
        bits.append(
            f"The `{pol}` policy converged to a success rate of "
            f"{final_success:.0%} on the training-time noise mix — the agent "
            "reaches the goal most of the time within the 80-step cap."
        )
    elif final_success >= 0.3:
        bits.append(
            f"The `{pol}` policy achieved partial success ({final_success:.0%}); "
            "the learning curve rises but has not saturated."
        )
    else:
        bits.append(
            f"The `{pol}` policy did not learn a competent nav strategy "
            f"({final_success:.0%} success). Likely causes: lr too small, "
            "entropy bonus pinning the sense prob high, or distance shaping "
            "too weak relative to crash penalty."
        )
    if final_sensing > 0:
        bits.append(
            f"At the end of training the policy spends roughly {final_sensing:.2f} "
            "of its step budget on sensing — the sign of a nontrivial tradeoff "
            "between cost (per-sense) and information gain (EKF correction)."
        )
    bits.append(
        "The three-policy evaluation table (above) shows whether learned "
        "sensing beats fixed-rate / uncertainty-threshold baselines on held-out "
        "sensor profiles. Expect REINFORCE to do best on profiles close to the "
        "training distribution and lose to the uncertainty-threshold baseline "
        "on extreme out-of-distribution noise, where a model-based rule "
        "generalizes better than a learned reflex."
    )
    return "\n\n".join(bits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    out = generate(args.run_dir)
    print(f"Report written: {out}")


if __name__ == "__main__":
    main()
