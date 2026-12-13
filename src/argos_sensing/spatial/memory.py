"""Map-local, heading-conditioned visibility memory from paid captures."""
import numpy as np


class SpatialMemory:
    def __init__(self):
        # 1 m cells and eight 45 degree camera sectors.
        self.visits = np.zeros((12, 6), dtype=int)
        self.attempts = np.zeros((12, 6, 8), dtype=int)
        self.successes = np.zeros_like(self.attempts)

    def cell(self, estimate):
        return tuple(np.clip(np.floor(estimate).astype(int), 0, [11, 5]))

    def observe(self, estimate, pan, seen=None):
        cell = self.cell(estimate)
        self.visits[cell] += 1
        if seen is not None:
            sector = int(np.rint(pan * 4 / np.pi)) % 8
            key = (*cell, sector)
            self.attempts[key] += 1
            self.successes[key] += int(seen > 0)

    def turn(self, estimate, pan, fallback):
        cell = self.cell(estimate)
        attempts = self.attempts[cell]
        if not attempts.any():
            return fallback
        # Beta(1,1) prior. Prefer the planner's bearing among similar views.
        headings = np.arange(8) * np.pi / 4
        distance = np.angle(np.exp(1j * (headings - pan - fallback)))
        target = np.argmin(abs(distance))
        if self.successes[cell][target] * 2 >= attempts[target]:
            return fallback
        quality = (self.successes[cell] + 1) / (attempts + 2)
        best = np.argmax(quality - .08 * abs(distance))
        return float(np.angle(np.exp(1j * (headings[best] - pan))))

    def save(self, path):
        np.savez_compressed(path, visits=self.visits, attempts=self.attempts,
                            successes=self.successes)

    @classmethod
    def load(cls, path):
        memory = cls()
        with np.load(path, allow_pickle=False) as data:
            for key in ("visits", "attempts", "successes"):
                getattr(memory, key)[:] = data[key]
        return memory
