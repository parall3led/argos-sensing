"""Held-out evaluation suite.

Run a trained-or-baseline policy on a fixed grid of noise profiles. Produces
per-profile and aggregate stats: mean episode return, success rate, mean
senses used per episode, mean final distance.

Example:
    python -m curiosity_sensing.evaluate --run-dir results/runs/main

If the run directory contains a saved REINFORCE checkpoint (`policy.npz`),
that policy is evaluated too. Otherwise only the baselines run — useful on
its own for calibrating difficulty.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .env import BatchedNavEnv, EnvConfig
from .belief import EKFBelief, BeliefConfig
from .policies import (
    FixedRateAgent, FixedRateConfig,
    UncertaintyThresholdAgent, UncertaintyThresholdConfig,
    REINFORCEAgent, REINFORCEConfig,
)
from .train import FEATURE_DIM, _build_obs


def _make_policy(name: str, batch: int, seed: int, checkpoint: Path | None = None):
    if name == "fixed_rate":
        return FixedRateAgent(batch, FixedRateConfig(), seed=seed)
    if name == "uncertainty_threshold":
        return UncertaintyThresholdAgent(batch, UncertaintyThresholdConfig(), seed=seed)
    if name == "reinforce":
        pol = REINFORCEAgent(FEATURE_DIM, batch, REINFORCEConfig(), seed=seed)
        if checkpoint is not None and checkpoint.exists():
            data = np.load(checkpoint)
            pol.W_m = data["W_m"].astype(np.float32)
            pol.b_m = data["b_m"].astype(np.float32)
            pol.W_s = data["W_s"].astype(np.float32)
            pol.b_s = np.float32(data["b_s"])
            pol.baseline = float(data["baseline"])
        return pol
    raise ValueError(f"unknown policy: {name}")


def run_profile(
    policy_name: str,
    profile: tuple[float, float, float],
    *,
    seed: int,
    batch: int,
    episodes: int,
    checkpoint: Path | None,
) -> dict:
    """Evaluate `policy_name` on a fixed noise profile. Returns summary stats."""
    rng = np.random.default_rng(seed)
    env_cfg = EnvConfig(
        odom_noise_std=profile[0],
        landmark_noise_std=profile[1],
        bias_scale=profile[2],
    )
    env = BatchedNavEnv(env_cfg, batch, rng)
    # Pin all worlds' noise profiles to the exact triplet for a clean eval.
    env.noise_profile[:, 0] = profile[0]
    env.noise_profile[:, 1] = profile[1]
    env.noise_profile[:, 2] = profile[2]

    belief = EKFBelief(batch, BeliefConfig(process_std=profile[0], obs_std=profile[1]))
    belief.mu[:] = env.agent
    pol = _make_policy(policy_name, batch, seed=seed + 11, checkpoint=checkpoint)

    returns: list[float] = []
    successes: list[bool] = []
    senses: list[int] = []
    final_distances: list[float] = []
    episodes_done = 0
    max_steps = env_cfg.max_steps * 2 * (episodes // batch + 4)
    for _ in range(max_steps):
        obs = _build_obs(env, belief)
        motion, sense = pol.act(obs)
        prev_episode_id = env.episode_id.copy()
        env.step(motion, sense)
        # Re-pin noise profiles after auto-reset.
        env.noise_profile[:, 0] = profile[0]
        env.noise_profile[:, 1] = profile[1]
        env.noise_profile[:, 2] = profile[2]
        finished = env.episode_id != prev_episode_id
        belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
        if env.sensed_this_step.any():
            lm_pos = env.landmarks[np.arange(env.B), env.reading_landmark]
            belief.update_from_reading(
                env.sensed_this_step, lm_pos, env.reading,
                obs_std=env.noise_profile[:, 1],
            )
        if finished.any():
            idx = np.where(finished)[0]
            # Record stats from the finished episodes BEFORE belief reset.
            # (env.success + episode_return refer to the just-ended episode
            # because auto-reset overwrites these — we grab them from the
            # event log is better; here we rely on the sink side. For eval
            # we just intercept by reading from a local sink.)
            belief.reset(idx, mu_init=env.agent[idx])
            pol.reset(idx)
            episodes_done += idx.size
        if episodes_done >= episodes:
            break

    # Pull stats from a one-shot in-memory sink. Simpler: re-run with sink.
    # Instead, run eval once more with an in-memory list sink.
    return _rerun_with_sink(policy_name, profile, seed=seed, batch=batch,
                            episodes=episodes, checkpoint=checkpoint)


def _rerun_with_sink(
    policy_name: str, profile, *, seed: int, batch: int, episodes: int,
    checkpoint: Path | None,
) -> dict:
    rng = np.random.default_rng(seed)
    env_cfg = EnvConfig(
        odom_noise_std=profile[0],
        landmark_noise_std=profile[1],
        bias_scale=profile[2],
    )
    env = BatchedNavEnv(env_cfg, batch, rng)
    env.noise_profile[:, 0] = profile[0]
    env.noise_profile[:, 1] = profile[1]
    env.noise_profile[:, 2] = profile[2]
    belief = EKFBelief(batch, BeliefConfig(process_std=profile[0], obs_std=profile[1]))
    belief.mu[:] = env.agent
    pol = _make_policy(policy_name, batch, seed=seed + 11, checkpoint=checkpoint)

    returns, successes, senses, finals = [], [], [], []
    def sink(step, kind, **kw):
        if kind == "episode_end":
            returns.append(float(kw["episode_return"]))
            successes.append(bool(kw["success"]))
            senses.append(int(kw["senses_used"]))
            finals.append(float(kw["final_distance"]))
    env.event_sink = sink

    max_outer = (episodes // batch + 4) * env_cfg.max_steps * 2
    for _ in range(max_outer):
        obs = _build_obs(env, belief)
        motion, sense = pol.act(obs)
        prev_episode_id = env.episode_id.copy()
        env.step(motion, sense)
        env.noise_profile[:, 0] = profile[0]
        env.noise_profile[:, 1] = profile[1]
        env.noise_profile[:, 2] = profile[2]
        finished = env.episode_id != prev_episode_id
        belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
        if env.sensed_this_step.any():
            lm_pos = env.landmarks[np.arange(env.B), env.reading_landmark]
            belief.update_from_reading(
                env.sensed_this_step, lm_pos, env.reading,
                obs_std=env.noise_profile[:, 1],
            )
        if finished.any():
            idx = np.where(finished)[0]
            belief.reset(idx, mu_init=env.agent[idx])
            pol.reset(idx)
        if len(returns) >= episodes:
            break
    returns = returns[:episodes]
    successes = successes[:episodes]
    senses = senses[:episodes]
    finals = finals[:episodes]
    n = max(1, len(returns))
    return {
        "policy": policy_name,
        "profile": list(profile),
        "episodes": len(returns),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "std_return": float(np.std(returns)) if returns else 0.0,
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "mean_senses": float(np.mean(senses)) if senses else 0.0,
        "mean_final_distance": float(np.mean(finals)) if finals else 0.0,
    }


# Held-out noise profiles (odom, landmark, bias_scale).
HELDOUT_PROFILES = [
    (0.20, 0.30, 1.0),  # low noise, low bias
    (0.35, 0.50, 2.0),  # training-like mid
    (0.60, 0.80, 2.0),  # noisy sensor
    (0.35, 0.50, 4.0),  # occasional heavy bias
    (0.75, 1.20, 3.0),  # bad sensor + bad odom
]


def evaluate_all(
    run_dir: Path,
    policies: Iterable[str] = ("fixed_rate", "uncertainty_threshold", "reinforce"),
    *,
    seed: int = 100,
    batch: int = 128,
    episodes_per_profile: int = 256,
) -> Path:
    checkpoint = run_dir / "policy.npz"
    records = []
    for pol in policies:
        if pol == "reinforce" and not checkpoint.exists():
            # No trained model found; skip with a note instead of failing.
            continue
        for prof in HELDOUT_PROFILES:
            rec = _rerun_with_sink(
                pol, prof, seed=seed, batch=batch,
                episodes=episodes_per_profile, checkpoint=checkpoint,
            )
            records.append(rec)
    out_path = run_dir / "eval.json"
    out_path.write_text(json.dumps(records, indent=2))
    # Also write a readable summary CSV.
    csv_path = run_dir / "eval.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "policy", "odom_std", "landmark_std", "bias_scale", "episodes",
            "mean_return", "std_return", "success_rate", "mean_senses",
            "mean_final_distance",
        ])
        for r in records:
            w.writerow([
                r["policy"], r["profile"][0], r["profile"][1], r["profile"][2],
                r["episodes"],
                f"{r['mean_return']:.3f}", f"{r['std_return']:.3f}",
                f"{r['success_rate']:.3f}", f"{r['mean_senses']:.2f}",
                f"{r['mean_final_distance']:.3f}",
            ])
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=100)
    args = p.parse_args()
    out = evaluate_all(
        args.run_dir,
        seed=args.seed,
        batch=args.batch,
        episodes_per_profile=args.episodes,
    )
    print(f"Evaluation written: {out}")


if __name__ == "__main__":
    main()
