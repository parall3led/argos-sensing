"""Vectorized 2D navigation environment.

Design notes:
  - B parallel worlds stepped in lockstep. All per-step math is numpy-batched.
  - Each world has: agent position, goal position, K landmarks, and a per-world
    sensor noise profile. True position is hidden from the policy; only noisy
    odometry (and optional landmark reads) are observed.
  - The action is a tuple `(motion_action, sense_bit)`. Motion is one of 4
    cardinal directions. The sense bit chooses whether to spend one tick of a
    finite budget on a landmark observation.
  - Reward shaping: closer-to-goal shaping term + terminal success bonus,
    minus per-sense cost, minus crash penalty for leaving the arena.
  - All state tuples (`agent`, `goal`, `landmarks`, `noise_profile`) are
    exposed as plain numpy arrays so baselines + RL code can share them.

The env is intentionally algorithm-agnostic. See `policies.py` for the three
agents and `train.py` for the rollout loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


NUM_MOTION_ACTIONS = 4
# dy, dx per motion action: N, S, E, W (toroidal-free arena with crash margin).
MOTION_DELTA = np.array(
    [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32
)


@dataclass
class EnvConfig:
    """Config for the batched 2D nav world.

    All units are abstract; `arena_size` defines the square [0, size] world.
    `max_steps` caps an episode. `success_radius` is the goal tolerance.
    `odom_noise_std` is the per-step odometry drift noise added to the belief.
    `landmark_noise_std` is the sensor reading noise (post-bias).
    `bias_prob` / `bias_scale` govern how often a sensor reading is biased by a
    constant offset — this is the kind of nuisance signal a smart policy may
    learn to guard against by requesting *more* reads near the goal.
    """
    arena_size: float = 20.0
    n_landmarks: int = 4
    max_steps: int = 80
    success_radius: float = 1.5
    step_size: float = 1.0
    sense_cost: float = 0.05
    crash_penalty: float = 2.0
    success_bonus: float = 10.0
    distance_shaping: float = 0.10
    sense_budget: int = 20
    odom_noise_std: float = 0.35
    landmark_noise_std: float = 0.50
    bias_prob: float = 0.10
    bias_scale: float = 2.0
    drop_prob: float = 0.05


@dataclass
class EnvState:
    """Compact dump of true/latent state for one world — used for diagnostics
    and replay. The policy never sees these directly."""
    agent: np.ndarray        # (B, 2) true position
    goal: np.ndarray         # (B, 2)
    landmarks: np.ndarray    # (B, K, 2)
    sensed_this_step: np.ndarray  # (B,) bool
    reading: np.ndarray      # (B, 2) last landmark reading (noisy, zero if not sensed)
    reading_landmark: np.ndarray  # (B,) int index of landmark used this step
    sense_remaining: np.ndarray   # (B,) int
    steps: np.ndarray        # (B,) int
    done: np.ndarray         # (B,) bool
    success: np.ndarray      # (B,) bool
    last_reward: np.ndarray  # (B,) float
    episode_return: np.ndarray  # (B,) float
    noise_profile: np.ndarray    # (B, 3) (odom_std, landmark_std, bias_scale)
    biased_mask: np.ndarray  # (B,) bool whether reading was biased this step


class BatchedNavEnv:
    """B parallel 2D nav worlds. All state as parallel numpy arrays."""

    def __init__(self, cfg: EnvConfig, batch_size: int, rng: np.random.Generator):
        self.cfg = cfg
        self.B = batch_size
        self.rng = rng
        self.K = cfg.n_landmarks

        self.agent = np.zeros((self.B, 2), dtype=np.float32)
        self.goal = np.zeros((self.B, 2), dtype=np.float32)
        self.landmarks = np.zeros((self.B, self.K, 2), dtype=np.float32)
        self.steps = np.zeros(self.B, dtype=np.int32)
        self.sense_remaining = np.zeros(self.B, dtype=np.int32)
        self.done = np.zeros(self.B, dtype=bool)
        self.success = np.zeros(self.B, dtype=bool)
        self.episode_return = np.zeros(self.B, dtype=np.float32)
        self.last_reward = np.zeros(self.B, dtype=np.float32)
        self.noise_profile = np.zeros((self.B, 3), dtype=np.float32)

        # Last-step diagnostic fields (updated on step()).
        self.sensed_this_step = np.zeros(self.B, dtype=bool)
        self.reading = np.zeros((self.B, 2), dtype=np.float32)
        self.reading_landmark = np.zeros(self.B, dtype=np.int32)
        self.biased_mask = np.zeros(self.B, dtype=bool)
        self.last_odom = np.zeros((self.B, 2), dtype=np.float32)
        # Per-world episode-id count — used by event sinks to tag episodes.
        self.episode_id = np.zeros(self.B, dtype=np.int64)

        # Optional event sink: sink(step_global:int, kind:str, **fields).
        self.event_sink = None
        self._global_step = 0

        self.reset_all()

    # ---------- reset / seed ----------

    def _sample_profiles(self, idx: np.ndarray) -> None:
        """Sample a noise profile per world. Broad prior at reset lets a single
        training run see variation the way held-out eval will."""
        n = idx.size
        # Odometry noise: around the config mean with 0.5x-1.5x jitter.
        self.noise_profile[idx, 0] = self.cfg.odom_noise_std * (
            0.5 + self.rng.random(n).astype(np.float32)
        )
        self.noise_profile[idx, 1] = self.cfg.landmark_noise_std * (
            0.5 + self.rng.random(n).astype(np.float32)
        )
        self.noise_profile[idx, 2] = self.cfg.bias_scale * (
            0.5 + self.rng.random(n).astype(np.float32)
        )

    def reset_all(self) -> None:
        idx = np.arange(self.B)
        self._reset_worlds(idx)
        # Automatic resets within step() must leave the final reward readable.
        self.last_reward.fill(0.0)
        self.last_finished = np.zeros(self.B, dtype=bool)
        self.finished_indices = np.empty(0, dtype=np.intp)

    def _reset_worlds(self, idx: np.ndarray) -> None:
        if idx.size == 0:
            return
        size = self.cfg.arena_size
        # Spawn agent and goal in opposite thirds of the arena with some noise.
        n = idx.size
        self.agent[idx, 0] = self.rng.uniform(1.0, size / 3.0, n).astype(np.float32)
        self.agent[idx, 1] = self.rng.uniform(1.0, size / 3.0, n).astype(np.float32)
        self.goal[idx, 0] = self.rng.uniform(2 * size / 3.0, size - 1.0, n).astype(np.float32)
        self.goal[idx, 1] = self.rng.uniform(2 * size / 3.0, size - 1.0, n).astype(np.float32)
        # Landmarks: K uniformly scattered points.
        lm = self.rng.uniform(1.0, size - 1.0, (n, self.K, 2)).astype(np.float32)
        self.landmarks[idx] = lm
        self.steps[idx] = 0
        self.sense_remaining[idx] = self.cfg.sense_budget
        self.done[idx] = False
        self.success[idx] = False
        self.episode_return[idx] = 0.0
        self.sensed_this_step[idx] = False
        self.reading[idx] = 0.0
        self.reading_landmark[idx] = 0
        self.biased_mask[idx] = False
        self.last_odom[idx] = 0.0
        self.episode_id[idx] += 1
        self._sample_profiles(idx)

    # ---------- step ----------

    def step(self, motion: np.ndarray, sense_bit: np.ndarray) -> np.ndarray:
        """Apply one environment step. `motion` is (B,) int in [0, 4),
        `sense_bit` is (B,) int in {0, 1}."""
        motion = motion.astype(np.int32, copy=False)
        sense_bit = sense_bit.astype(np.int32, copy=False)

        prev_dist = np.linalg.norm(self.agent - self.goal, axis=1)

        # Move the agent. Attempt a motion; clip to arena. Count a crash if
        # the attempted move left the bounds.
        step_size = np.float32(self.cfg.step_size)
        delta = MOTION_DELTA[motion] * step_size
        proposed = self.agent + delta
        oob = (
            (proposed[:, 0] < 0.0) | (proposed[:, 0] > self.cfg.arena_size) |
            (proposed[:, 1] < 0.0) | (proposed[:, 1] > self.cfg.arena_size)
        )
        proposed = np.clip(proposed, 0.0, self.cfg.arena_size)
        # Only apply the move for worlds still running; dead worlds just hold.
        act_mask = ~self.done
        true_delta = proposed - self.agent
        true_delta[self.done] = 0.0
        np.copyto(self.agent, proposed, where=act_mask[:, None])

        # Noisy odometry delta: policy sees this (not the true delta).
        odom_std = self.noise_profile[:, 0:1]
        noise = self.rng.standard_normal(size=(self.B, 2)).astype(np.float32) * odom_std
        self.last_odom = true_delta + noise

        # Sense step: if sense_bit=1 and budget>0, pick the nearest landmark
        # and emit a noisy reading. Occasionally the reading is biased.
        can_sense = (sense_bit == 1) & (self.sense_remaining > 0) & act_mask
        self.sensed_this_step[:] = False
        self.biased_mask[:] = False
        self.reading[:] = 0.0
        if can_sense.any():
            idx = np.where(can_sense)[0]
            # Pick nearest landmark per world.
            lm = self.landmarks[idx]                          # (n, K, 2)
            a = self.agent[idx][:, None, :]                   # (n, 1, 2)
            d2 = np.sum((lm - a) ** 2, axis=2)                # (n, K)
            nearest = np.argmin(d2, axis=1)                   # (n,)
            self.reading_landmark[idx] = nearest.astype(np.int32)
            chosen = lm[np.arange(idx.size), nearest]         # (n, 2)
            lm_std = self.noise_profile[idx, 1:2]
            lm_noise = self.rng.standard_normal(size=(idx.size, 2)).astype(np.float32) * lm_std
            biased = self.rng.random(idx.size) < self.cfg.bias_prob
            bias_scale = self.noise_profile[idx, 2]
            # Bias direction ±; stretches reading in a random axis.
            axis = self.rng.integers(0, 2, idx.size)
            sign = np.where(self.rng.random(idx.size) < 0.5, -1.0, 1.0).astype(np.float32)
            bias = np.zeros((idx.size, 2), dtype=np.float32)
            bias[np.arange(idx.size), axis] = bias_scale.astype(np.float32) * sign
            bias *= biased[:, None].astype(np.float32)
            reading = chosen - self.agent[idx] + lm_noise + bias
            # Optional drop: throw out the reading entirely.
            drop = self.rng.random(idx.size) < self.cfg.drop_prob
            take = ~drop
            self.sensed_this_step[idx[take]] = True
            self.biased_mask[idx[take]] = biased[take]
            self.reading[idx[take]] = reading[take]
            # The sense bit still costs budget even if dropped (you asked for it).
            self.sense_remaining[idx] = np.maximum(0, self.sense_remaining[idx] - 1)

        # Rewards.
        new_dist = np.linalg.norm(self.agent - self.goal, axis=1)
        shaping = (prev_dist - new_dist) * self.cfg.distance_shaping
        sense_cost = can_sense.astype(np.float32) * self.cfg.sense_cost
        crash = oob.astype(np.float32) * self.cfg.crash_penalty
        success = new_dist <= self.cfg.success_radius
        success_bonus = success.astype(np.float32) * self.cfg.success_bonus

        reward = shaping - sense_cost - crash + success_bonus
        # Only count reward for still-live worlds.
        reward = reward * act_mask.astype(np.float32)
        self.last_reward = reward.astype(np.float32)
        self.episode_return += self.last_reward

        self.steps += act_mask.astype(np.int32)
        timeout = self.steps >= self.cfg.max_steps
        # Mark done for newly successful or timed-out worlds.
        new_done = (success | timeout) & act_mask
        self.success = self.success | (success & act_mask)
        # Emit end-of-episode events before we overwrite.
        self.last_finished = new_done
        finished = self.finished_indices = np.flatnonzero(new_done)
        if finished.size and self.event_sink is not None:
            for b in finished:
                self.event_sink(
                    self._global_step, "episode_end",
                    world=int(b),
                    episode=int(self.episode_id[b]),
                    success=bool(self.success[b]),
                    final_distance=float(new_dist[b]),
                    senses_used=int(self.cfg.sense_budget - self.sense_remaining[b]),
                    episode_return=float(self.episode_return[b]),
                    steps=int(self.steps[b]),
                    odom_std=float(self.noise_profile[b, 0]),
                    landmark_std=float(self.noise_profile[b, 1]),
                )
        self.done = self.done | new_done

        # Auto-reset finished worlds so the batch stays full.
        if finished.size:
            self._reset_worlds(finished)

        self._global_step += 1
        return reward  # transition reward, independent of auto-reset state

    # ---------- observations for policies ----------

    def true_distance(self) -> np.ndarray:
        return np.linalg.norm(self.agent - self.goal, axis=1).astype(np.float32)

    def snapshot_state(self) -> EnvState:
        return EnvState(
            agent=self.agent.copy(),
            goal=self.goal.copy(),
            landmarks=self.landmarks.copy(),
            sensed_this_step=self.sensed_this_step.copy(),
            reading=self.reading.copy(),
            reading_landmark=self.reading_landmark.copy(),
            sense_remaining=self.sense_remaining.copy(),
            steps=self.steps.copy(),
            done=self.done.copy(),
            success=self.success.copy(),
            last_reward=self.last_reward.copy(),
            episode_return=self.episode_return.copy(),
            noise_profile=self.noise_profile.copy(),
            biased_mask=self.biased_mask.copy(),
        )
