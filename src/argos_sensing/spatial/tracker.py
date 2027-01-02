"""Onboard pose estimate from wheels, a gyro and beacon sightings.

An extended Kalman filter over position, heading, gyro bias and wheel scale.
Four behaviours can be switched off to measure what each is worth:

- `gate`    reject a sighting that the current uncertainty cannot explain;
- `doubt`   when most recent sightings were rejected, suspect the estimate
            instead of the camera and widen its uncertainty;
- `rewind`  apply a late result at the time of its capture, then replay the
            odometry since. Without it, late results are used as if current;
- `learn`   estimate gyro bias and wheel scale instead of assuming zero.
"""
from dataclasses import dataclass
import numpy as np

from .building import DT, BEARING_STD, range_std

GATE = 9.21    # 99% point of a chi-square with two degrees of freedom
BIAS_STD, SCALE_STD = np.deg2rad(.5), .05


@dataclass(frozen=True)
class Trust:
    gate: bool = True
    doubt: bool = True
    rewind: bool = True
    learn: bool = True


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def sighting(state, beacon):
    """Expected range and body-frame bearing of a beacon, and their Jacobian."""
    dx, dy = beacon[0]-state[0], beacon[1]-state[1]
    r = max(np.hypot(dx, dy), .1)
    h = np.zeros((2, 5))
    h[0, :2] = -dx/r, -dy/r
    h[1, :3] = dy/r**2, -dx/r**2, -1
    return np.array([r, np.arctan2(dy, dx) - state[2]]), h


class Tracker:
    def __init__(self, start, heading, trust=Trust()):
        self.trust = trust
        self.x = np.array([*start, heading, 0., 0.])
        self.p = np.diag([.02, .02, np.deg2rad(1), BIAS_STD, SCALE_STD])**2
        if not trust.learn:
            self.p[3:] = 0
        self.log = []                  # per decision: odometry, bump, pan, state after it
        self.fresh = 0                # results of captures before this step are ignored
        self.recent = []              # was each of the last few sightings accepted?
        self.accepted = self.rejected = self.doubts = 0

    def _advance(self, x, p, rolled, turned, bump):
        """Dead reckoning over one decision."""
        # Wheels keep turning against a wall. While touching something, assume
        # no progress and doubt the whole distance.
        pushed, rolled = (rolled, 0.) if bump else (0., rolled)
        d, turn = rolled*(1-x[4]), turned - x[3]*DT
        mid = x[2] + turn/2
        c, s = np.cos(mid), np.sin(mid)
        x = x + [d*c, d*s, turn, 0, 0]
        f = np.eye(5)
        f[0, 2], f[1, 2] = -d*s, d*c
        f[0, 3], f[1, 3], f[2, 3] = d*s*DT/2, -d*c*DT/2, -DT
        f[0, 4], f[1, 4] = -rolled*c, -rolled*s
        p = f @ p @ f.T
        along = .01**2 + (.03*d)**2 + pushed**2
        p[:2, :2] += along*np.outer([c, s], [c, s]) + .004**2*np.eye(2)
        p[2, 2] += np.deg2rad(.1)**2
        if self.trust.learn:
            p[3, 3] += np.deg2rad(.01)**2
            p[4, 4] += .03**2*abs(d)       # floors differ from room to room
        else:
            # Without the two states their spread goes into the noise instead.
            p[2, 2] += (BIAS_STD*DT)**2
            p[:2, :2] += (SCALE_STD*d)**2*np.outer([c, s], [c, s])
        return x, p

    def predict(self, packet, pan):
        self.x, self.p = self._advance(self.x, self.p, packet.rolled, packet.turned, packet.bump)
        self.log.append([packet.rolled, packet.turned, packet.bump, pan, self.x, self.p])

    def _fuse(self, x, p, pan, detections, beacons):
        """Apply one capture's sightings in turn. Returns the state and which were used."""
        used = []
        for i, r, bearing in detections:
            expected, h = sighting(x, beacons[i])
            error = np.array([r, bearing+pan]) - expected
            error[1] = wrap(error[1])
            spread = h @ p @ h.T + np.diag([range_std(r)**2, BEARING_STD**2])
            inverse = np.linalg.inv(spread)
            ok = not self.trust.gate or error @ inverse @ error < GATE
            used.append(bool(ok))
            if ok:
                gain = p @ h.T @ inverse
                x = x + gain @ error
                p = (np.eye(5) - gain @ h) @ p
                p = (p + p.T)/2
        return x, p, used

    def receive(self, step, detections, beacons):
        """Use the result of the capture taken at `step`. Returns, for each
        detection, whether it was accepted."""
        if step < self.fresh:
            return [False]*len(detections)
        late = self.trust.rewind and step < len(self.log)-1
        x, p, pan = (*self.log[step][4:], self.log[step][3]) if late else (self.x, self.p, self.log[step][3])
        start = x, p
        x, p, used = self._fuse(x, p, pan, detections, beacons)
        self.recent = (self.recent + used)[-6:]
        widened = False
        if self.trust.gate and self.trust.doubt and len(self.recent) > 3 and np.mean(self.recent) < .4:
            # One wrong match is the camera's fault. A run of them is ours.
            # Two or more sightings in one image can check each other, so keep
            # widening until they fit. A lone one may itself be the wrong match.
            # Without learning, the wheel scale has to stay out of it.
            wider = start[1] + np.diag([0, 0, 0, 0, SCALE_STD*self.trust.learn])**2
            for _ in range(6 if len(detections) > 1 else 1):
                wider = wider*4
                x, p, used = self._fuse(start[0], wider, pan, detections, beacons)
                if np.mean(used) > .5:
                    break
            self.recent, widened = [], True
            self.doubts += 1
        self.accepted += sum(used)
        self.rejected += len(used) - sum(used)
        if any(used) or widened:
            if late:
                self.log[step][4:] = x, p
                for entry in self.log[step+1:]:
                    x, p = self._advance(x, p, *entry[:3])
                    entry[4:] = x, p
            self.x, self.p = x, p
            self.log[-1][4:] = x, p
        return used

    def restart(self, x, p):
        """Take on another estimate. Captures from before it no longer apply."""
        self.x, self.p = np.array(x), np.array(p)
        self.log[-1][4:] = self.x, self.p
        self.fresh, self.recent = len(self.log)-1, []

    @property
    def sigma(self):
        """Position standard deviation per axis, metres."""
        return float(np.sqrt((self.p[0, 0] + self.p[1, 1])/2))
