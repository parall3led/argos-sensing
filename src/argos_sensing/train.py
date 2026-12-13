"""Batched training + rollout driver.

CLI:
    python -m argos_sensing.train --policy reinforce --steps 20000 \
        --run-id main

Keeps the hot loop numpy-only. One step does, in order:
  1. Build `obs` dict from env state + EKF belief.
  2. `policy.act(obs)` -> motion, sense.
  3. `env.step(motion, sense)` -> reward, auto-reset finished worlds.
  4. `belief.predict(last_odom)` + optional `belief.update_from_reading(...)`.
  5. `policy.observe(..., reward)` for learners.
  6. Periodic snapshot to CSV + replay buffer.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .env import BatchedNavEnv, EnvConfig
from .belief import EKFBelief, BeliefConfig
from .events import JsonlEventLogger
from .policies import (
    FixedRateAgent, FixedRateConfig,
    UncertaintyThresholdAgent, UncertaintyThresholdConfig,
    REINFORCEAgent, REINFORCEConfig,
)


# Feature layout for the policy's observation vector:
#   [last_odom_x, last_odom_y,                # 2
#    sensed_this_step, reading_x_rel, reading_y_rel,  # 3
#    remaining_budget_frac,                   # 1
#    belief_cov_tr, belief_cov_sqrt,          # 2
#    belief_mu_minus_goal_x, _y,              # 2
#    distance_to_goal_belief,                 # 1
#    steps_frac]                              # 1
# Total = 12
FEATURE_DIM = 12


def _build_obs(env: BatchedNavEnv, belief: EKFBelief) -> dict:
    cfg = env.cfg
    size = np.float32(cfg.arena_size)
    budget_frac = (env.sense_remaining / max(1, cfg.sense_budget)).astype(np.float32)
    steps_frac = (env.steps / max(1, cfg.max_steps)).astype(np.float32)
    # Reading relative to agent — zero if not sensed.
    reading_rel = env.reading.copy()
    sensed_mask = env.sensed_this_step.astype(np.float32)
    reading_rel[~env.sensed_this_step] = 0.0
    reading_rel_x = reading_rel[:, 0] / size
    reading_rel_y = reading_rel[:, 1] / size
    cov_tr = belief.trace()
    cov_sqrt = np.sqrt(np.maximum(cov_tr * 0.5, 1e-8))
    d_goal = (env.goal - belief.mu).astype(np.float32)
    d_mag = np.linalg.norm(d_goal, axis=1) / size

    features = np.stack([
        env.last_odom[:, 0] / size,
        env.last_odom[:, 1] / size,
        sensed_mask,
        reading_rel_x,
        reading_rel_y,
        budget_frac,
        cov_tr / 10.0,
        cov_sqrt / 5.0,
        d_goal[:, 0] / size,
        d_goal[:, 1] / size,
        d_mag,
        steps_frac,
    ], axis=1).astype(np.float32)

    return {
        "features": features,
        "belief_mu": belief.mu.copy(),
        "belief_cov_trace": cov_tr,
        "goal": env.goal.copy(),
        "sense_remaining": env.sense_remaining.copy(),
    }


def _make_policy(name: str, batch: int, seed: int):
    name = name.lower()
    if name == "fixed_rate":
        return FixedRateAgent(batch, FixedRateConfig(), seed=seed)
    if name == "uncertainty_threshold":
        return UncertaintyThresholdAgent(batch, UncertaintyThresholdConfig(), seed=seed)
    if name == "reinforce":
        return REINFORCEAgent(FEATURE_DIM, batch, REINFORCEConfig(), seed=seed)
    raise ValueError(f"unknown policy: {name}")


def run(
    out_dir: Path,
    *,
    policy: str = "reinforce",
    seed: int = 0,
    steps: int = 15000,
    batch: int = 128,
    snapshot_every: int = 150,
    run_id: str | None = None,
    env_cfg: EnvConfig | None = None,
    log_events: bool = True,
    replay_frames: int = 160,
) -> Path:
    if run_id is None:
        run_id = f"run_{int(time.time())}"
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    env_cfg = env_cfg or EnvConfig()
    env = BatchedNavEnv(env_cfg, batch, rng)
    belief = EKFBelief(batch, BeliefConfig(process_std=env_cfg.odom_noise_std,
                                           obs_std=env_cfg.landmark_noise_std))
    # Belief starts at true position + small uncertainty (fair initialization).
    belief.mu[:] = env.agent
    policy_seed = seed + 11
    pol = _make_policy(policy, batch, policy_seed)

    event_sink = None
    if log_events:
        event_sink = JsonlEventLogger(run_dir / "events.jsonl")
        env.event_sink = event_sink

    # Capture replay for a single world (world 0). We save sequential frames.
    replay = {"frames": []}

    csv_path = run_dir / "metrics.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "step", "mean_err", "mean_belief_err", "mean_sensing_rate",
            "success_rate", "mean_return", "episodes_done", "steps_per_sec",
        ])
        episode_returns_window: list[float] = []
        success_window: list[bool] = []
        sense_window: list[float] = []
        episodes_done = 0
        last_wall = time.time()
        last_step_for_rate = 0

        # Buffers across steps for computing rolling episode stats from events.
        last_event_idx = 0

        for t in range(steps):
            obs = _build_obs(env, belief)
            motion, sense = pol.act(obs)
            # Step env; this may reset some worlds internally.
            prev_episode_id = env.episode_id.copy()
            env.step(motion, sense)
            # Any world whose episode_id changed finished this step.
            finished = env.episode_id != prev_episode_id
            # Predict + update belief for all worlds first (using this step's odom).
            # For worlds that just reset, re-anchor the belief to the new true pos.
            belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
            if env.sensed_this_step.any():
                # For sensed worlds, the reading corresponds to the chosen landmark.
                lm_idx = env.reading_landmark
                # Gather chosen landmark positions per world.
                lm_pos = env.landmarks[np.arange(env.B), lm_idx]
                belief.update_from_reading(
                    env.sensed_this_step, lm_pos, env.reading,
                    obs_std=env.noise_profile[:, 1],
                )
            if finished.any():
                idx = np.where(finished)[0]
                belief.reset(idx, mu_init=env.agent[idx])
                pol.reset(idx)
                episodes_done += idx.size
            # Hand reward back to the policy.
            pol.observe(obs, motion, sense, env.last_reward)

            # Running tallies (ring windows).
            sense_window.append(float(sense.mean()))
            if len(sense_window) > 500:
                sense_window.pop(0)

            # Pull any just-ended episode events to compute rolling stats.
            # For simplicity we use env.last_reward + env.episode_return via the
            # event sink buffer below; but we can just query env for the ones
            # that finished this step.
            if finished.any():
                idx = np.where(finished)[0]
                # The pre-reset episode_return was emitted to the event sink;
                # we also cache it here for quick in-memory stats.
                for _ in idx:
                    pass  # events already captured by sink

            if t % snapshot_every == 0 or t == steps - 1:
                # Compute metrics summary.
                now = time.time()
                dt = max(now - last_wall, 1e-6)
                sps = (t - last_step_for_rate) * env.B / dt
                last_wall = now
                last_step_for_rate = t
                mean_err = float(env.true_distance().mean())
                belief_err = float(
                    np.linalg.norm(belief.mu - env.agent, axis=1).mean()
                )
                sens_rate = float(np.mean(sense_window)) if sense_window else 0.0
                # Pull recent episode stats from the event log buffer using the
                # sink's rolling in-memory state is awkward — instead compute on
                # the fly from the last `k` events written to disk is slow. We
                # keep a cheap in-memory ring instead by sniffing finished mask
                # at each step. Fallback: sample from events.jsonl at snapshot
                # time.
                succ_rate, ret_mean = _recent_episode_stats(run_dir / "events.jsonl", window=500)
                writer.writerow([
                    t, f"{mean_err:.4f}", f"{belief_err:.4f}",
                    f"{sens_rate:.4f}", f"{succ_rate:.4f}",
                    f"{ret_mean:.4f}", episodes_done, f"{sps:.0f}",
                ])
                fh.flush()

            # Capture replay frames from world 0 over a stretch of its episode.
            if len(replay["frames"]) < replay_frames:
                replay["frames"].append({
                    "step": t,
                    "episode": int(env.episode_id[0]),
                    "agent": env.agent[0].copy(),
                    "goal": env.goal[0].copy(),
                    "landmarks": env.landmarks[0].copy(),
                    "belief_mu": belief.mu[0].copy(),
                    "belief_cov": belief.cov[0].copy(),
                    "sensed": bool(env.sensed_this_step[0]),
                    "reading": (env.agent[0] + env.reading[0]) if env.sensed_this_step[0] else None,
                    "sense_remaining": int(env.sense_remaining[0]),
                    "reward": float(env.last_reward[0]),
                    "done_this_step": bool(finished[0]),
                })

    # Flush any remaining policy updates.
    pol.update()

    # Save REINFORCE checkpoint if applicable.
    if isinstance(pol, REINFORCEAgent):
        np.savez(
            run_dir / "policy.npz",
            W_m=pol.W_m, b_m=pol.b_m, W_s=pol.W_s,
            b_s=np.asarray(pol.b_s), baseline=np.asarray(pol.baseline),
        )

    # Dump config, replay, and close event stream.
    (run_dir / "config.json").write_text(json.dumps({
        "seed": seed, "steps": steps, "batch": batch,
        "snapshot_every": snapshot_every, "policy": policy,
        "env": asdict(env_cfg), "run_id": run_id,
    }, indent=2))

    # Save replay as npz for the animator.
    _save_replay(run_dir / "replay.npz", replay["frames"])

    if event_sink is not None and hasattr(event_sink, "close"):
        event_sink.close()

    return run_dir


def _recent_episode_stats(path: Path, window: int = 500) -> tuple[float, float]:
    """Read tail of events.jsonl to compute recent episode success + return.
    Cheap because the file is small and we touch it once per snapshot."""
    if not path.exists():
        return 0.0, 0.0
    try:
        with path.open() as fh:
            lines = fh.readlines()
    except OSError:
        return 0.0, 0.0
    episodes: list[dict] = []
    for line in reversed(lines):
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("kind") != "episode_end":
            continue
        episodes.append(obj)
        if len(episodes) >= window:
            break
    if not episodes:
        return 0.0, 0.0
    succ = sum(1 for e in episodes if e.get("success")) / len(episodes)
    ret = sum(float(e.get("episode_return", 0.0)) for e in episodes) / len(episodes)
    return succ, ret


def _save_replay(path: Path, frames: list[dict]) -> None:
    if not frames:
        return
    T = len(frames)
    agent = np.stack([f["agent"] for f in frames])
    goal = np.stack([f["goal"] for f in frames])
    landmarks = np.stack([f["landmarks"] for f in frames])
    belief_mu = np.stack([f["belief_mu"] for f in frames])
    belief_cov = np.stack([f["belief_cov"] for f in frames])
    sensed = np.array([f["sensed"] for f in frames], dtype=bool)
    reading = np.stack([
        f["reading"] if f["reading"] is not None else np.array([np.nan, np.nan], dtype=np.float32)
        for f in frames
    ])
    sense_remaining = np.array([f["sense_remaining"] for f in frames], dtype=np.int32)
    reward = np.array([f["reward"] for f in frames], dtype=np.float32)
    done_this = np.array([f["done_this_step"] for f in frames], dtype=bool)
    episode = np.array([f["episode"] for f in frames], dtype=np.int64)
    step = np.array([f["step"] for f in frames], dtype=np.int64)
    np.savez_compressed(
        path, step=step, episode=episode, agent=agent, goal=goal,
        landmarks=landmarks, belief_mu=belief_mu, belief_cov=belief_cov,
        sensed=sensed, reading=reading, sense_remaining=sense_remaining,
        reward=reward, done_this_step=done_this,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--policy", type=str, default="reinforce",
                   choices=["reinforce", "fixed_rate", "uncertainty_threshold"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--snapshot-every", type=int, default=150)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--no-events", action="store_true")
    args = p.parse_args()
    out = run(
        args.out,
        policy=args.policy,
        seed=args.seed,
        steps=args.steps,
        batch=args.batch,
        snapshot_every=args.snapshot_every,
        run_id=args.run_id,
        log_events=not args.no_events,
    )
    print(f"Run artifacts written to: {out}")


if __name__ == "__main__":
    main()
