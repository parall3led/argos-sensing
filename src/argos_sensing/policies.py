"""Three policies for the nav task.

All policies share the same interface so the training loop can swap them:

    motion, sense = policy.act(obs_dict)
    policy.observe(obs_dict, motion, sense, reward)
    policy.update()

`obs_dict` is a batched dict of numpy arrays produced by `_build_obs` in
`train.py`. Keep policies tiny (linear is fine); the point is to compare
behavior, not peak performance.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .env import NUM_MOTION_ACTIONS


# ---------- base ----------


class BasePolicy:
    name = "base"

    def reset(self, idx: np.ndarray) -> None:
        """Called when the worlds at `idx` finish an episode."""

    def act(self, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def observe(
        self,
        obs: dict,
        motion: np.ndarray,
        sense: np.ndarray,
        reward: np.ndarray,
    ) -> None:
        pass

    def update(self) -> None:
        pass


# ---------- goal-seeking helper ----------


def greedy_motion_toward_goal(
    belief_mu: np.ndarray, goal: np.ndarray, rng: np.random.Generator,
    epsilon: float = 0.0,
) -> np.ndarray:
    """Move axis-aligned toward the goal using the belief position.
    `epsilon` adds exploration noise over the chosen axis.
    """
    dxdy = goal - belief_mu  # (B, 2)
    # Dominant axis: 0 => N/S, 1 => E/W.
    dom = (np.abs(dxdy[:, 1]) > np.abs(dxdy[:, 0])).astype(np.int32)  # 1 means east/west
    # Direction along that axis.
    pick_x = dxdy[np.arange(dxdy.shape[0]), dom]
    # N=0, S=1, E=2, W=3
    actions = np.where(
        dom == 0,
        np.where(pick_x < 0, 0, 1),  # vertical: y<0 => N (index 0), else S
        np.where(pick_x < 0, 3, 2),  # horizontal: x<0 => W (3), else E (2)
    ).astype(np.int32)
    if epsilon > 0:
        rand_mask = rng.random(actions.shape[0]) < epsilon
        if rand_mask.any():
            actions[rand_mask] = rng.integers(0, NUM_MOTION_ACTIONS, rand_mask.sum())
    return actions


# ---------- baseline 1: fixed-rate ----------


@dataclass
class FixedRateConfig:
    period: int = 4          # sense every `period` steps
    epsilon: float = 0.05


class FixedRateAgent(BasePolicy):
    """Sense every k steps; motion is greedy-toward-goal on the belief."""
    name = "fixed_rate"

    def __init__(self, batch: int, cfg: FixedRateConfig | None = None, seed: int = 0):
        self.cfg = cfg or FixedRateConfig()
        self.B = batch
        self.step_counter = np.zeros(self.B, dtype=np.int32)
        self.rng = np.random.default_rng(seed)

    def reset(self, idx: np.ndarray) -> None:
        self.step_counter[idx] = 0

    def act(self, obs: dict):
        motion = greedy_motion_toward_goal(
            obs["belief_mu"], obs["goal"], self.rng, epsilon=self.cfg.epsilon
        )
        sense = ((self.step_counter % self.cfg.period) == 0).astype(np.int32)
        # Respect budget.
        sense = sense * (obs["sense_remaining"] > 0).astype(np.int32)
        self.step_counter += 1
        return motion, sense


# ---------- baseline 2: uncertainty threshold ----------


@dataclass
class UncertaintyThresholdConfig:
    trace_threshold: float = 1.5
    epsilon: float = 0.05


class UncertaintyThresholdAgent(BasePolicy):
    """Sense when EKF uncertainty (trace of cov) exceeds a threshold."""
    name = "uncertainty_threshold"

    def __init__(
        self, batch: int, cfg: UncertaintyThresholdConfig | None = None, seed: int = 0
    ):
        self.cfg = cfg or UncertaintyThresholdConfig()
        self.B = batch
        self.rng = np.random.default_rng(seed)

    def act(self, obs: dict):
        motion = greedy_motion_toward_goal(
            obs["belief_mu"], obs["goal"], self.rng, epsilon=self.cfg.epsilon
        )
        tr = obs["belief_cov_trace"]
        sense = (tr > self.cfg.trace_threshold).astype(np.int32)
        sense = sense * (obs["sense_remaining"] > 0).astype(np.int32)
        return motion, sense


# ---------- REINFORCE ----------


@dataclass
class REINFORCEConfig:
    lr_motion: float = 3.0
    lr_sense: float = 5e-3
    baseline_decay: float = 0.98
    update_every: int = 50     # steps
    entropy_bonus: float = 0.0
    gamma: float = 0.95        # discount — small to stabilize credit assignment
    grad_clip: float = 5.0


class REINFORCEAgent(BasePolicy):
    """Pure-numpy policy-gradient agent.

    Two heads on the same observation:
      - motion head: softmax over 4 directions
      - sense head: bernoulli (logit)

    Both heads share the obs; gradients are computed independently from the
    log-probs. A single moving-average baseline is subtracted from the return.
    """
    name = "reinforce"

    def __init__(
        self, obs_dim: int, batch: int, cfg: REINFORCEConfig | None = None, seed: int = 0
    ):
        self.cfg = cfg or REINFORCEConfig()
        self.rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.B = batch
        # Motion head: (NUM_MOTION_ACTIONS, obs_dim) + bias.
        self.W_m = np.zeros((NUM_MOTION_ACTIONS, obs_dim), dtype=np.float32)
        self.b_m = np.zeros(NUM_MOTION_ACTIONS, dtype=np.float32)
        # Sense head: single logit.
        self.W_s = np.zeros(obs_dim, dtype=np.float32)
        self.b_s = np.float32(-1.0)  # start biased against spending budget
        self.baseline = 0.0
        # Rolling trajectory buffers (lists of per-step batched arrays).
        self._obs: list[np.ndarray] = []
        self._motion: list[np.ndarray] = []
        self._sense: list[np.ndarray] = []
        self._finished = []
        self._reward: list[np.ndarray] = []
        self._steps_since_update = 0

    # ---------- forward ----------

    def _motion_probs(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.W_m.T + self.b_m
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return p.astype(np.float32)

    def _sense_prob(self, x: np.ndarray) -> np.ndarray:
        logit = x @ self.W_s + self.b_s
        # Sigmoid.
        return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32)

    def act(self, obs: dict):
        x = obs["features"]
        pm = self._motion_probs(x)
        ps = self._sense_prob(x)
        u = self.rng.random(x.shape[0])
        cdf = np.cumsum(pm, axis=1)
        motion = (u[:, None] < cdf).argmax(axis=1).astype(np.int32)
        sense = (self.rng.random(x.shape[0]) < ps).astype(np.int32)
        # Zero out sense when budget is exhausted — avoids wasted gradient.
        sense = sense * (obs["sense_remaining"] > 0).astype(np.int32)
        return motion, sense

    # ---------- buffer + update ----------

    def observe(self, obs, motion, sense, reward):
        self._obs.append(obs["features"].copy())
        self._motion.append(motion.copy())
        self._sense.append(sense.copy())
        self._finished.append(obs.get("finished"))
        self._reward.append(reward.copy())
        self._steps_since_update += 1
        if self._steps_since_update >= self.cfg.update_every:
            self.update()

    def update(self) -> None:
        if not self._obs:
            return
        obs = np.concatenate(self._obs, axis=0)              # (T*B, D)
        motion = np.concatenate(self._motion, axis=0)         # (T*B,)
        sense = np.concatenate(self._sense, axis=0)           # (T*B,)
        rew = np.concatenate(self._reward, axis=0)            # (T*B,)
        T = len(self._obs)
        B = self._reward[0].shape[0]
        # Compute per-step discounted returns within the rolling window,
        # treating the buffer as T parallel truncated rollouts.
        R = np.zeros((T, B), dtype=np.float32)
        rew_t = np.stack(self._reward, axis=0)  # (T, B)
        running = np.zeros(B, dtype=np.float32)
        for t in range(T - 1, -1, -1):
            if self._finished[t] is not None:
                running[self._finished[t]] = 0
            running = rew_t[t] + self.cfg.gamma * running
            R[t] = running
        returns = R.reshape(-1)                              # (T*B,)
        # Baseline (moving average on batch mean).
        batch_mean = float(returns.mean()) if returns.size else 0.0
        self.baseline = self.cfg.baseline_decay * self.baseline + (1 - self.cfg.baseline_decay) * batch_mean
        adv = returns - self.baseline
        # Normalize adv for stability.
        a_std = max(float(adv.std()), 1e-3)
        adv = adv / a_std

        # Motion grad.
        pm = self._motion_probs(obs)
        onehot_m = np.zeros_like(pm)
        onehot_m[np.arange(motion.size), motion] = 1.0
        grad_logits_m = (onehot_m - pm) * adv[:, None]
        # Entropy regularization: encourage uniform under low signal.
        logp = np.log(np.maximum(pm, 1e-8))
        ent_grad = pm * ((pm * logp).sum(axis=1, keepdims=True) - logp)
        grad_logits_m += self.cfg.entropy_bonus * ent_grad
        gW_m = grad_logits_m.T @ obs / max(1, obs.shape[0])
        gb_m = grad_logits_m.sum(axis=0) / max(1, obs.shape[0])

        # Sense grad: log p(a=1) = log(ps), log p(a=0) = log(1-ps).
        ps = self._sense_prob(obs)
        # d/dlogit log p(a) = (a - ps)
        grad_logit_s = (sense.astype(np.float32) - ps) * adv
        grad_logit_s *= obs[:, 5] > 0  # budget fraction before action
        gW_s = (grad_logit_s[:, None] * obs).sum(axis=0) / max(1, obs.shape[0])
        gb_s = float(grad_logit_s.sum() / max(1, obs.shape[0]))

        # Clip + step.
        def _clip(g):
            n = float(np.linalg.norm(g))
            if n > self.cfg.grad_clip:
                g = g * (self.cfg.grad_clip / n)
            return g
        gW_m = _clip(gW_m.astype(np.float32))
        gb_m = _clip(gb_m.astype(np.float32))
        gW_s = _clip(gW_s.astype(np.float32))

        self.W_m += self.cfg.lr_motion * gW_m
        self.b_m += self.cfg.lr_motion * gb_m
        self.W_s += self.cfg.lr_sense * gW_s
        self.b_s += np.float32(self.cfg.lr_sense * gb_s)

        self._obs.clear()
        self._motion.clear()
        self._sense.clear()
        self.last_gradient = float(np.linalg.norm(gW_m))
        self.last_entropy = float(-(pm * logp).sum() / len(pm))
        self._finished.clear()
        self._reward.clear()
        self._steps_since_update = 0
