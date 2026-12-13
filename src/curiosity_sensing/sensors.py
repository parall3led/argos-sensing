"""Standalone sensor models.

The env itself keeps sensor logic inline for speed, but the exact same
observation model lives here as plain functions so policies, tests, and the
EKF belief tracker can reuse it without pulling in the whole env.

Two pieces:
  - `landmark_reading`: deterministic ground-truth reading of a landmark, no
    noise. Used inside EKF updates.
  - `apply_sensor_noise`: injects the Gaussian noise + occasional constant
    bias + occasional full drop characteristic of a real cheap sensor.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SensorConfig:
    landmark_noise_std: float = 0.5
    bias_prob: float = 0.10
    bias_scale: float = 2.0
    drop_prob: float = 0.05


def landmark_reading(agent_pos: np.ndarray, landmark_pos: np.ndarray) -> np.ndarray:
    """Noise-free landmark reading. Shape: broadcasts over leading dims."""
    return landmark_pos - agent_pos + agent_pos  # == landmark_pos; keeps shape explicit


def apply_sensor_noise(
    reading: np.ndarray,
    rng: np.random.Generator,
    cfg: SensorConfig,
    per_sample_noise_std: np.ndarray | float | None = None,
    per_sample_bias_scale: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (noisy_reading, biased_mask, dropped_mask).

    `per_sample_noise_std` and `per_sample_bias_scale` allow per-world sampling
    of a noise profile without a Python loop.
    """
    shape = reading.shape
    std = (
        np.asarray(per_sample_noise_std, dtype=np.float32)
        if per_sample_noise_std is not None
        else np.float32(cfg.landmark_noise_std)
    )
    scale = (
        np.asarray(per_sample_bias_scale, dtype=np.float32)
        if per_sample_bias_scale is not None
        else np.float32(cfg.bias_scale)
    )
    std_b = std.reshape(-1, 1) if std.ndim else std
    noise = rng.standard_normal(size=shape).astype(np.float32) * std_b
    biased = rng.random(shape[0]) < cfg.bias_prob
    axis = rng.integers(0, 2, shape[0])
    sign = np.where(rng.random(shape[0]) < 0.5, -1.0, 1.0).astype(np.float32)
    bias = np.zeros_like(reading)
    bias[np.arange(shape[0]), axis] = (
        (scale.reshape(-1) if scale.ndim else np.full(shape[0], float(scale), dtype=np.float32))
        * sign
    )
    bias *= biased[:, None].astype(np.float32)
    dropped = rng.random(shape[0]) < cfg.drop_prob
    out = reading + noise + bias
    out[dropped] = 0.0
    return out.astype(np.float32), biased & ~dropped, dropped


def default_profile(batch: int, rng: np.random.Generator, cfg: SensorConfig) -> np.ndarray:
    """Sample `batch` noise profiles (odom_std, landmark_std, bias_scale). The
    env has its own copy for its hot path; this is for tests + eval."""
    out = np.zeros((batch, 3), dtype=np.float32)
    out[:, 0] = cfg.landmark_noise_std * (0.5 + rng.random(batch).astype(np.float32))
    out[:, 1] = cfg.landmark_noise_std * (0.5 + rng.random(batch).astype(np.float32))
    out[:, 2] = cfg.bias_scale * (0.5 + rng.random(batch).astype(np.float32))
    return out
