"""A second opinion on where the robot is, which treats walls as a sensor.

The Kalman filter in `tracker` holds one guess and ignores the floor plan.
Once it is wrong it can sit in the next room, waiting for beacons that a wall
hides. This particle filter keeps many guesses at once and drops those that
contradict what was felt: a robot that has just touched something is not in
open floor, and one that drove on freely did not go through a wall.

It gets the same `Packet`s as the tracker and no simulator truth.
"""
import numpy as np

from .building import (BEARING_STD, DT, FOV, RADIUS, REACH, SIZE, range_std)
from .tracker import wrap

COUNT = 1200
CELL = .05                 # resolution of the clearance map, metres
WRONG = .25                # assumed share of wrong matches
KEEP = 12                  # decisions of history kept for late results


def clearance_map(plan):
    """Distance to the nearest obstacle on a 5 cm grid. Kept with the plan."""
    if not hasattr(plan, "_clear"):
        n = np.ceil(SIZE/CELL).astype(int)
        x, y = [(np.arange(k)+.5)*CELL for k in n]
        best = np.full(n, np.inf)
        for cx, cy, w, h in plan.boxes:
            dx, dy = np.maximum(np.abs(x-cx)-w, 0), np.maximum(np.abs(y-cy)-h, 0)
            np.minimum(best, np.hypot(dx[:, None], dy[None]), out=best)
        plan._clear = best
    return plan._clear


class Particles:
    def __init__(self, plan, x, p, seed=455):
        self.plan, self.map = plan, clearance_map(plan)
        self.rng = np.random.default_rng(seed)
        self.s = x + self.rng.normal(size=(COUNT, 5))*np.sqrt(np.diag(p))
        self.w = np.full(COUNT, 1/COUNT)
        self.past = [self.s[:, :3].copy()]        # poses after each recent decision
        self.pans, self.t = [0.], 0
        self.gap = self._gap(self.s)
        self.share = 1.                           # weight on the most likely place
        self.explained = 1.                       # weight on guesses a wall or furniture explains the last bump for

    def _gap(self, s):
        i = np.clip((s[:, :2]/CELL).astype(int), 0, np.array(self.map.shape)-1)
        inside = ((s[:, :2] > 0) & (s[:, :2] < SIZE)).all(axis=1)
        return np.where(inside, self.map[i[:, 0], i[:, 1]], 0.)

    def move(self, packet, pan):
        """Dead reckoning for every guess, then check it against the walls."""
        s, rng = self.s, self.rng
        turn = packet.turned - s[:, 3]*DT + rng.normal(0, np.deg2rad(.1), COUNT)
        d = packet.rolled*(1-s[:, 4]) + rng.normal(0, .01+.03*abs(packet.rolled), COUNT)
        if packet.bump:
            d = d*rng.random(COUNT)               # some of it was pushing, not moving
        mid = s[:, 2] + turn/2
        new = s.copy()
        new[:, 0] += d*np.cos(mid)
        new[:, 1] += d*np.sin(mid)
        new[:, 2] += turn
        new[:, 3] += rng.normal(0, np.deg2rad(.01), COUNT)
        new[:, 4] += rng.normal(0, .03*np.sqrt(abs(packet.rolled)), COUNT)
        gap = self._gap(new)
        if packet.bump:
            stuck = gap < RADIUS-.03              # stays where it was, touching
            new[stuck, :2], gap[stuck] = s[stuck, :2], self.gap[stuck]
            near = packet.person is not None and packet.person[0] < .6
            if packet.rolled and not near:        # a person may be what it touched
                touching = np.minimum(gap, self.gap) < RADIUS+.07
                self.explained = float(self.w @ touching)
                self.w = self.w*np.where(touching, 1., .1)
        else:
            self.w = self.w*np.where(gap < RADIUS-.05, .05, 1.)
        self.s, self.gap = new, gap
        self.t += 1
        self.past.append(new[:, :3].copy())
        self.pans.append(pan)
        self.past, self.pans = self.past[-KEEP:], self.pans[-KEEP:]
        self._settle()

    def see(self, step, detections, beacons):
        """Weigh every guess by a capture's sightings, at the pose it was taken."""
        back = self.t - (step+1)                  # step k is stored after decision k
        if back >= len(self.past):
            return
        pose, pan = self.past[-1-back], self.pans[-1-back]
        for i, r, bearing in detections:
            d = beacons[i, :2] - pose[:, :2]
            error = np.hypot(d[:, 0], d[:, 1]) - r
            aside = wrap(np.arctan2(d[:, 1], d[:, 0]) - pose[:, 2] - pan - bearing)
            sr, sb = 1.5*range_std(r)+.04, 3*BEARING_STD
            fit = np.exp(-.5*((error/sr)**2 + (aside/sb)**2))/(2*np.pi*sr*sb)
            like = (1-WRONG)*fit + WRONG/(REACH*FOV)
            surprise = float(self.w @ fit)*REACH*FOV
            self.w = self.w*like
            self.w /= self.w.sum()
            if surprise < .5:
                self._plant(back, beacons[i], r, bearing+pan)
        self._settle()

    def _plant(self, back, beacon, r, bearing):
        """No guess explains this sighting. Move a tenth of them to where the
        robot would have to be for it to be right, keeping their headings. They
        start with little weight, so it takes a second sighting that agrees
        before they win. One wrong match should not move the robot."""
        k = self.rng.choice(COUNT, COUNT//10, replace=False)
        pose = self.past[-1-back][k]
        angle = pose[:, 2] + bearing + self.rng.normal(0, .03, len(k))
        reach = r + self.rng.normal(0, .05, len(k))
        shift = beacon[:2] - np.stack([reach*np.cos(angle), reach*np.sin(angle)], 1) - pose[:, :2]
        for p in self.past[-1-back:]:
            p[k, :2] += shift
        self.s[k, :2] += shift
        self.gap = self._gap(self.s)
        free = self.gap[k] >= RADIUS-.05
        self.w[k] = np.where(free, .1/COUNT, 1e-6)
        self.w /= self.w.sum()

    def _settle(self):
        """Resample when few guesses carry most of the weight."""
        self.w = self.w/max(self.w.sum(), 1e-300)
        if 1/np.square(self.w).sum() > COUNT/2:
            return
        edges = (self.rng.random() + np.arange(COUNT))/COUNT
        k = np.minimum(np.searchsorted(np.cumsum(self.w), edges), COUNT-1)
        self.s = self.s[k] + self.rng.normal(size=(COUNT, 5))*[.015, .015, .004, .0002, .003]
        self.past = [p[k] for p in self.past]
        self.gap = self._gap(self.s)
        self.w = np.full(COUNT, 1/COUNT)

    def best(self, size=.3):
        """The most likely place: its state, covariance and share of the weight.

        Weight can sit on both sides of a doorway, where the average would be
        the one place the robot is not. So take the heaviest patch of floor."""
        n = np.ceil(SIZE/size).astype(int)
        i = np.clip((self.s[:, :2]/size).astype(int), 0, n-1)
        total = np.zeros(n+2)
        np.add.at(total, (i[:, 0]+1, i[:, 1]+1), self.w)
        patch = sum(total[1+a:n[0]+1+a, 1+b:n[1]+1+b] for a in (-1, 0, 1) for b in (-1, 0, 1))
        centre = (np.array(np.unravel_index(np.argmax(patch), patch.shape))+.5)*size
        # Start from everything in the patch, then keep what is close together.
        near = (np.abs(self.s[:, :2]-centre) <= 1.5*size+1e-9).all(axis=1)
        for _ in range(3):
            w = self.w*near
            share = w.sum()
            if share < 1e-9:
                break
            centre = (w[:, None]*self.s[:, :2]).sum(0)/share
            near = np.linalg.norm(self.s[:, :2]-centre, axis=1) < 1.5*size
        w = w/max(share, 1e-9)
        heading = np.arctan2(w @ np.sin(self.s[:, 2]), w @ np.cos(self.s[:, 2]))
        x = np.r_[centre, heading, w @ self.s[:, 3], w @ self.s[:, 4]]
        off = self.s - x
        off[:, 2] = wrap(off[:, 2])
        p = (w[:, None]*off).T @ off + np.diag([.03, .03, .01, .001, .01])**2
        return x, p, float(share)

    def support(self, position, radius=.35):
        """Share of the weight within `radius` of a position."""
        return float(self.w[np.linalg.norm(self.s[:, :2]-position, axis=1) < radius].sum())
