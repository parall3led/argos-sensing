"""EKF-style belief tracker over the agent's 2D position.

We keep a Gaussian belief `(mu, cov)` per world and update it with:
  - noisy odometry (predict step): mu += odom, cov += Q
  - relative landmark readings L - position + noise, inverted using
    the known landmark location L to give a position observation (H = I).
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
        """Correct sensed rows with the residual of L - reading against mu."""
        idx = np.flatnonzero(mask)
        if not idx.size:
            return
        y = landmark_pos[idx] - reading[idx] - self.mu[idx]
        R = (
            (obs_std[idx] ** 2 if obs_std is not None else np.full(idx.size, self.cfg.obs_std ** 2, dtype=np.float32))
            .astype(np.float32)
        )
        # S = cov + R*I; K = cov @ S^{-1}; mu += K y; cov = (I - K) cov
        cov = self.cov[idx]
        # Isotropic initialization and scalar noise preserve P = pI.
        # Keep the dense inverse's operation order for seeded comparisons.
        p = cov[:, 0, 0]
        if (np.array_equal(p, cov[:, 1, 1]) and
                not cov[:, 0, 1].any() and not cov[:, 1, 0].any()):
            s = p + R
            gain = p * (s / np.maximum(s * s, 1e-8))
            self.mu[idx] += gain[:, None] * y
            self.cov[idx, 0, 0] = self.cov[idx, 1, 1] = (1 - gain) * p
            return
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
