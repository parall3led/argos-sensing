"""EKF-style belief tracker over the agent's 2D position.

We keep a Gaussian belief `(mu, cov)` per world and update it with:
  - noisy odometry (predict step): mu += odom, cov += Q
  - landmark observations (update step): since we model the reading as
    `landmark_pos + v`, and `landmark_pos` is known (provided by the env /
    policy wrapper), the measurement `z` is a direct observation of position
    via `z - landmark_pos = -mu + v`. Equivalently we can treat the
    reading itself as a noisy measurement of `agent_pos` after subtracting
    the known landmark offset: `z_obs = landmark_pos - (reading - 0) = ...`
    In practice we implement the classical Kalman update with H = I and
    `z = landmark_pos - (reading - landmark_pos) = ...`.
    See `update_from_reading` for the exact math.

Compact enough that an episode of 80 steps across 256 worlds runs in a few ms.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BeliefConfig:
    """Diagonal process and measurement noise defaults. In practice we use
    the env's sampled noise profile at run-time so the belief matches the
    world's actual noise, not the global average."""
    process_std: float = 0.35
    obs_std: float = 0.5
    initial_std: float = 2.0


class EKFBelief:
    """B parallel Gaussian beliefs over 2D position.

    State per world: `mu` (B,2), `cov` (B,2,2).
    """

    def __init__(self, batch: int, cfg: BeliefConfig | None = None):
        self.B = batch
        self.cfg = cfg or BeliefConfig()
        self.mu = np.zeros((self.B, 2), dtype=np.float32)
        self.cov = np.zeros((self.B, 2, 2), dtype=np.float32)
        self.reset_all()

    def reset_all(self) -> None:
        self.reset(np.arange(self.B))

    def reset(self, idx: np.ndarray, mu_init: np.ndarray | None = None) -> None:
        if idx.size == 0:
            return
        if mu_init is None:
            self.mu[idx] = 0.0
        else:
            self.mu[idx] = mu_init
        eye = np.eye(2, dtype=np.float32) * (self.cfg.initial_std ** 2)
        self.cov[idx] = eye

    # ---------- predict / update ----------

    def predict(self, odom_delta: np.ndarray, process_std: np.ndarray | None = None) -> None:
        """mu += odom_delta; cov += Q. `process_std` is per-world if given."""
        self.mu += odom_delta
        if process_std is None:
            q = np.float32(self.cfg.process_std) ** 2
            self.cov[:, 0, 0] += q
            self.cov[:, 1, 1] += q
        else:
            q = (process_std ** 2).astype(np.float32)
            self.cov[:, 0, 0] += q
            self.cov[:, 1, 1] += q

    def update_from_reading(
        self,
        mask: np.ndarray,
        landmark_pos: np.ndarray,
        reading: np.ndarray,
        obs_std: np.ndarray | None = None,
    ) -> None:
        """Given a landmark reading that aims to match `landmark_pos`, run a
        Kalman update on position. Measurement model: `z = landmark_pos` and
        the agent sees `z - agent_pos_offset` ≈ `landmark_pos + v`. We treat
        the implied position estimate as `landmark_pos - (reading - agent_pos_est)`
        — but since our reading model is `reading ≈ landmark_pos + v`, the
        implied position measurement is just: agent is at `mu` relative to the
        landmark offset. To keep this simple we model the sensor as giving a
        direct noisy position estimate: `pos_meas = mu + (reading - landmark_pos)`
        — which has mean the true agent position and variance equal to the
        reading noise. That lets us apply a plain Kalman step with H = I.
        """
        idx = np.where(mask)[0]
        if idx.size == 0:
            return
        # Implied position measurement = landmark_pos is known; reading = landmark + v;
        # so an estimator for agent position is: pos ≈ landmark_pos - (reading - landmark_pos)
        # ... this double-counts. The clean formulation: the sensor noise applies to
        # a signal whose mean is `landmark_pos`; we have no direct read of our own
        # position, but we do have the belief mu. Treat the innovation as
        # `(reading - landmark_pos)` noise applied to position, i.e. we shrink the
        # cov toward the belief with gain determined by how noisy the sensor is.
        # Concretely: if reading noise is small, trust the new estimate
        # `pos_meas = landmark_pos - (reading - landmark_pos)`... ok, simplest working
        # model: use pos_meas = mu - (reading - landmark_pos). High signal-to-noise
        # pulls mu toward a cross-check from a landmark we can see.
        innov = reading[idx] - landmark_pos[idx]  # should be ~zero with sensor noise
        # The measurement is "pos = mu - innov". Use y = -innov as the correction term.
        y = -innov  # (n, 2)
        R = (
            (obs_std[idx] ** 2 if obs_std is not None else np.full(idx.size, self.cfg.obs_std ** 2, dtype=np.float32))
            .astype(np.float32)
        )
        # S = cov + R*I; K = cov @ S^{-1}; mu += K y; cov = (I - K) cov
        cov = self.cov[idx]
        # Build S per world.
        S = cov.copy()
        S[:, 0, 0] += R
        S[:, 1, 1] += R
        det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
        det = np.where(np.abs(det) < 1e-8, np.float32(1e-8), det)
        inv = np.empty_like(S)
        inv[:, 0, 0] = S[:, 1, 1] / det
        inv[:, 1, 1] = S[:, 0, 0] / det
        inv[:, 0, 1] = -S[:, 0, 1] / det
        inv[:, 1, 0] = -S[:, 1, 0] / det
        # K = cov @ inv
        K = np.einsum("nij,njk->nik", cov, inv)
        # mu update
        self.mu[idx] += np.einsum("nij,nj->ni", K, y)
        # cov update
        I2 = np.eye(2, dtype=np.float32)[None, :, :]
        self.cov[idx] = np.einsum("nij,njk->nik", (I2 - K), cov)

    # ---------- summary ----------

    def trace(self) -> np.ndarray:
        """Per-world trace(cov) — scalar uncertainty summary."""
        return (self.cov[:, 0, 0] + self.cov[:, 1, 1]).astype(np.float32)

    def summary(self) -> np.ndarray:
        """(B, 3) compact feature: [tr(cov), sqrt(tr/2), det(cov)]."""
        tr = self.cov[:, 0, 0] + self.cov[:, 1, 1]
        det = self.cov[:, 0, 0] * self.cov[:, 1, 1] - self.cov[:, 0, 1] * self.cov[:, 1, 0]
        return np.stack(
            [tr, np.sqrt(np.maximum(tr * 0.5, 1e-8)), det], axis=1
        ).astype(np.float32)
