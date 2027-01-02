"""Onboard decisions: where to drive, where to look, when to look, when to stop.

The pilot holds the floor plan, the beacon map and its own tracker. It sees
the building only through `Packet`s. It has no access to the true pose, the
lights, the floors or the people.
"""
from dataclasses import dataclass, field
from math import erfc, sqrt
import numpy as np

from .building import (BEARING_STD, BUDGET, COLS, DOOR, DT, FOV, PAN_RATE, RADIUS, REACH, ROWS,
                       SPEED, SPIN, detect_chance, range_std, room_of)
from .particles import Particles
from .tracker import Tracker, Trust, wrap

MARGIN = DOOR - RADIUS - .05     # sideways room in a doorway, metres
PATIENCE = 8                     # most decisions spent waiting at one place
FEATURES = 7


@dataclass(frozen=True)
class Policy:
    """`schedule` and `setting` choose when to capture. `aim` chooses where the
    camera points. `pause` is the chance of clipping a doorway above which the
    robot stops and looks first; None never stops."""
    schedule: str = "expected"
    setting: object = 1.
    aim: str = "informative"
    pause: float | None = .1
    adapt: bool = True           # learn which rooms return detections
    trust: Trust = field(default_factory=Trust)
    # Recovery, off by default so that the published stress test repeats.
    walls: bool = False          # keep a particle filter that uses walls as a sensor
    feel: bool = False           # after a bump, try again to one side
    look: bool = False           # when stuck, stop and look where it would help (needs `walls`)
    reserve: int = 0             # captures kept back for that
    # For a floor plan that is out of date. Off by default as well.
    rear: bool = False           # a bump while backing up is behind: stop backing up
    confirm: float = 0.          # at the goal, look around until this share of the guesses agrees (needs `walls`)
    mend: float = 0.             # put what it touches on its map, unless this share of the guesses
                                 # was next to something already there (needs `walls`)

    def __post_init__(self):
        if (self.look or self.confirm or self.mend) and not self.walls:
            raise ValueError("look, confirm and mend need the particle filter: set walls=True")


class Pilot:
    def __init__(self, layout, heading, policy):
        self.map, self.policy = layout, policy
        self.tracker = Tracker(layout.start, heading, policy.trust)
        self.rooms = room_of(layout.beacons)
        self.pan, self.t, self.left, self.since = 0., 0, BUDGET, 0
        # Detections and misses seen in each room, starting from a mild prior.
        self.seen, self.missed = np.full(COLS*ROWS, 4.), np.full(COLS*ROWS, 1.)
        self.asked = {}              # captures without a result yet: step -> expected beacons
        self.reverse = self.waited = self.holds = 0
        self.place = self.person = None
        self.particles = Particles(layout, self.tracker.x, self.tracker.p) if policy.walls else None
        self.way, self.found = layout, []      # the floor plan it steers by, and what it has added to it
        self.doubted = self.resets = 0
        self.sweep, self.looked, self.looks, self.looking = [], -99, 0, False
        self.checks = 0              # looks around taken at the goal
        self.tries, self.free = 0, 0   # bumps in a row, decisions driven since the last
        self.backed, self.behind = 0, False    # decisions spent backing up, something touched behind
        self.done = False

    # ---------- looking ----------

    def _in_reach(self):
        """Beacons that should be in reach of the estimate: their numbers and
        ranges, and how each sighting would bear on position and heading."""
        x, plan = self.tracker.x, self.map
        d = plan.beacons[:, :2] - x[:2]
        r = np.maximum(np.hypot(*d.T), .1)
        ids = np.flatnonzero(r < REACH)
        ids = ids[plan.sees(x[:2], plan.beacons[ids])] if len(ids) else ids
        d, r = d[ids], r[ids]
        radial = np.stack([-d[:, 0]/r, -d[:, 1]/r, 0*r], axis=1)
        across = np.stack([d[:, 1]/r**2, -d[:, 0]/r**2, -np.ones(len(r))], axis=1)
        outer = lambda h: h[:, :, None]*h[:, None]
        return ids, r, np.arctan2(d[:, 1], d[:, 0]) - x[2], outer(radial), outer(across), range_std(r)**2

    def outlook(self, spin=0., reach=None):
        """Beacons that should be in reach, their bearings, and the information
        each would add about position and heading if captured."""
        ids, r, bearings, radial, across, spread = self._in_reach() if reach is None else reach
        chance = detect_chance(r, spin)
        if self.policy.adapt:
            chance = chance*(self.seen/(self.seen+self.missed))[self.rooms[ids]]
        added = radial*(chance/spread)[:, None, None] + across*(chance/BEARING_STD**2)[:, None, None]
        return ids, bearings, added

    def _prior(self):
        """Information the estimate already has, and its log determinant."""
        prior = np.linalg.inv(self.tracker.p[:3, :3])
        return prior, np.linalg.slogdet(prior)[1]

    def gain(self, bearings, added, pans, prior=None):
        """Expected drop in log uncertainty (nats) from a capture at each pan."""
        prior, before = self._prior() if prior is None else prior
        inside = np.abs(wrap(bearings[None] - np.asarray(pans)[:, None])) < FOV/2
        after = prior + np.einsum("pn,nij->pij", inside.astype(float), added)
        return .5*(np.linalg.slogdet(after)[1] - before)

    def _aim(self, bearings, added, prior=None):
        """Pan that the camera should turn to."""
        if self.policy.aim == "nearest":
            d = self.map.beacons[:, :2] - self.tracker.x[:2]
            i = np.argmin(np.hypot(*d.T))
            return float(np.arctan2(d[i, 1], d[i, 0]) - self.tracker.x[2])
        if not len(bearings):
            return 0.
        # Turning costs time and blurs the image, so prefer nearby headings.
        turns = np.abs(wrap(bearings - self.pan))
        return float(bearings[np.argmax(self.gain(bearings, added, bearings, prior) - .3*turns)])

    # ---------- driving ----------

    def _steer(self):
        """Pure pursuit down the route field from the estimated position."""
        x = self.tracker.x
        points, door, gap = self.way.ahead(x[:2])
        carrot = self.map.goal if len(points) < 5 else points[4]
        if self.policy.feel and self.tries > 1:
            # Feel for the opening: a little to one side, then the other, then
            # further out each time, but no further than the estimate may be off.
            ahead = (carrot-x[:2])/max(np.linalg.norm(carrot-x[:2]), .1)
            offset = .2*(self.tries//2)*(1 if self.tries % 2 else -1)
            limit = min(2*self.tracker.sigma, 1.)
            carrot = carrot + min(max(offset, -limit), limit)*np.array([-ahead[1], ahead[0]])
        error = wrap(np.arctan2(*(carrot-x[:2])[::-1]) - x[2])
        if self.person and abs(self.person[1]) < 1.6:
            # Pass whoever is ahead on the side closer to the route.
            r, bearing = self.person
            room = np.arcsin(min(1., .65/r))
            if abs(wrap(error-bearing)) < room:
                error = bearing + room*(1 if wrap(error-bearing) > 0 else -1)
        near = np.linalg.norm(self.map.goal - x[:2])
        speed = min(SPEED, near/DT)*max(0., np.cos(error))**2 if abs(error) < 1. else 0.
        return speed, float(np.clip(.6*error/DT, -SPIN, SPIN)), near, door if gap < .3 else None

    def _risk(self, near, door):
        """Chance that the next move goes wrong because the estimate is off,
        and a name for the place, so that waiting there is bounded."""
        p = self.tracker.p
        if near < .8:
            return float(np.exp(-.5*.5**2/max(self.tracker.sigma**2, 1e-9))), "goal"
        if door is not None:
            side = 1 - int(self.map.doors[door, 2])
            return erfc(MARGIN/sqrt(2*max(p[side, side], 1e-9))), door
        return 0., None

    def _request(self, gain, door):
        kind, setting = self.policy.schedule, self.policy.setting
        if kind == "never" or self.left <= self.policy.reserve:
            return False
        if kind == "always":
            return True
        if kind == "fixed":
            return self.t % setting == 0
        if self.asked:
            return False             # a result is on its way: decide once it is in
        if kind == "threshold":
            return self.tracker.sigma >= setting
        if kind == "expected":
            return gain >= setting
        if kind != "learned":
            raise ValueError(kind)
        return float(np.dot(self.features(gain, door), setting)) > 0

    def features(self, gain, door):
        t = self.tracker
        return [1, min(t.sigma*5, 3), min(np.degrees(np.sqrt(t.p[2, 2]))/3, 3), min(gain/2, 3),
                self.left/BUDGET, min(self.since/20, 2), float(door is not None)]

    def _plan_sweep(self, most=4):
        """Pans worth a capture, judged from many guesses at where the robot is."""
        cloud, plan = self.particles, self.map
        k = cloud.rng.choice(len(cloud.w), 16, p=cloud.w)
        pans = self.pan + np.arange(8)*np.pi/4
        hits = np.zeros((len(k), len(pans), len(plan.beacons)))
        for a, pose in enumerate(cloud.s[k, :3]):
            d = plan.beacons[:, :2] - pose[:2]
            r = np.hypot(*d.T)
            chance = detect_chance(r, 0.)*(self.seen/(self.seen+self.missed))[self.rooms]
            chance = chance*(r < REACH)*plan.sees(pose[:2], plan.beacons)
            off = wrap(np.arctan2(d[:, 1], d[:, 0]) - pose[2] - pans[:, None])
            hits[a] = (np.abs(off) < FOV/2-.05)*chance
        chosen, left = [], np.ones((len(k), len(plan.beacons)))
        while len(chosen) < min(most, self.left):
            worth = (hits*left[:, None]).sum(-1).mean(0)
            best = int(np.argmax(worth))
            if worth[best] < .3:
                break
            chosen.append(float(pans[best]))
            left = left*(1-hits[:, best])
        return sorted(chosen, key=lambda p: abs(wrap(p-self.pan)))

    def _sweep(self):
        """Stand still, turn to each planned pan in turn and capture there."""
        if not self.sweep:                        # wait for the last results
            return 0., 0., 0., False
        turn = float(np.clip(wrap(self.sweep[0]-self.pan), -PAN_RATE, PAN_RATE))
        steady = abs(turn) < .05
        if steady:
            self.sweep.pop(0)
            self.asked[self.t] = []
            self.left -= 1
        self.pan += turn
        return 0., 0., turn, steady

    def decide(self):
        """One decision: (speed, spin, pan change, capture?)."""
        if self.policy.look and self.left and not self.sweep and not self.reverse and self.t-self.looked > 40 and \
                (self.tries > 1 or self.particles.share < .5):
            self.sweep, self.looked = self._plan_sweep(), self.t
            self.looks += bool(self.sweep)
            self.looking = bool(self.sweep)
        if self.looking:
            if self.sweep or self.asked:
                return self._sweep()
            self.looking, self.tries = False, 0
        speed, spin, near, door = self._steer()
        if self.policy.confirm and near < .3 and self.left and not self.reverse and self.checks < 3 and \
                self.particles.support(self.map.goal, .6) < self.policy.confirm:
            self.checks += 1
            self.sweep = self._plan_sweep()
            self.looking = bool(self.sweep)
            if self.looking:
                return self._sweep()
        risk, place = self._risk(near, door)
        if place != self.place:
            self.place, self.waited = place, 0
        reach, prior = self._in_reach(), self._prior()
        ids, bearings, added = self.outlook(0., reach)
        aim = self._aim(bearings, added, prior)
        turn = float(np.clip(wrap(aim-self.pan), -PAN_RATE, PAN_RATE))
        if self.reverse:
            self.reverse -= 1
            speed, spin = -.35, 0.
        # Stop only if looking can help and there is budget to look with.
        best = self.gain(bearings, added, [aim], prior)[0] if len(ids) else 0.
        useful = self.left > self.policy.reserve and best > .3
        hold = (self.policy.pause is not None and risk > self.policy.pause and self.waited < PATIENCE
                and (useful or self.asked) and not self.reverse)
        if hold:
            speed = spin = 0.
            self.waited += 1
            self.holds += 1
        elif near < .3:
            self.done = True         # the robot believes it has arrived
        ids, bearings, added = self.outlook(spin + turn/DT, reach)
        gain = self.gain(bearings, added, [self.pan+turn], prior)[0] if len(ids) else 0.
        request = self._request(gain, door)
        if hold and useful and not self.asked and gain > .7*best:
            request = True           # on target and no longer blurred
        if request:
            # What a working camera should return from here.
            inside = np.abs(wrap(bearings-self.pan-turn)) < FOV/2 - .1
            sharp = detect_chance(np.linalg.norm(self.map.beacons[ids, :2]-self.tracker.x[:2], axis=1),
                                  spin+turn/DT) > .8
            self.asked[self.t] = ids[inside & sharp]
            self.left -= 1
        self.pan += turn
        return speed, spin, turn, bool(request)

    def sense(self, packet):
        """Fold one packet into the estimate. Returns accepted detections."""
        self.tracker.predict(packet, self.pan)
        self.person = packet.person
        self.free += packet.rolled > .1
        bump = packet.bump and not packet.blocked
        if self.policy.rear:
            bump = self._in_front(bump, packet.rolled)
        if bump and not self.reverse:
            self.reverse = 3 + (min(self.tries//2, 3) if self.policy.feel else 0)
            self.tries, self.free = self.tries+1, 0
        elif self.free > 8:
            self.tries = 0
        self.t += 1
        self.since += 1
        used = []
        for step, detections in packet.results:
            flags = self.tracker.receive(step, detections, self.map.beacons)
            used += [(i, ok) for (i, _, _), ok in zip(detections, flags)]
            found = {i for i, ok in zip([d[0] for d in detections], flags) if ok}
            for i in self.asked.pop(step, []):
                (self.seen if i in found else self.missed)[self.rooms[i]] += 1
            if any(flags):
                self.since = 0
        if self.particles:
            self._second_opinion(packet)
            if self.policy.mend and bump and packet.rolled > 0:
                self._mend(packet)
        return used

    def _mend(self, packet):
        """Something was touched where the floor plan shows open floor. Put a
        30 cm square just ahead of where the robot thinks it is, and go round.
        Anything larger is found one touch at a time."""
        x = self.tracker.x
        ahead = x[:2] + (RADIUS+.12)*np.array([np.cos(x[2]), np.sin(x[2])])
        if packet.person and packet.person[0] < .6 or self.particles.explained > self.policy.mend:
            return                   # a person, or a wall it knows about
        if np.linalg.norm(self.map.doors[:, :2]-ahead, axis=1).min() < .6:
            return                   # more likely the door frame, and it must not block the door
        self.found.append([*ahead, .15, .15])
        self.way = self.map.around(self.found)
        self.tries = 0

    def _in_front(self, bump, rolled):
        """Is this contact something in the way ahead? The bumper does not say
        where it was touched, but the robot knows which way it was driving."""
        if rolled < -.02:
            self.backed += 1
            # The first decision starts out still touching what is in front.
            if bump and self.backed > 1:
                self.reverse, self.behind = 0, True
            return False
        self.backed = 0
        if rolled < .02:
            return False             # turning on the spot: nothing new
        leaving, self.behind = self.behind, False
        return bump and not leaving  # pulling away from what was behind

    def _second_opinion(self, packet):
        """Drop the filter's estimate once the particles have left it."""
        cloud, x = self.particles, self.tracker.x
        cloud.move(packet, self.pan)
        for step, detections in packet.results:
            cloud.see(step, detections, self.map.beacons)
        if self.t % 4 == 0:
            cloud.share = cloud.best()[2]
        self.doubted = self.doubted+1 if cloud.support(x[:2]) < .1 else 0
        # Pushing at the same spot is reason enough to change estimates.
        if self.doubted >= 2 or (self.tries > 1 and self.free == 0 and packet.bump and self.reverse > 2):
            best, spread, share = cloud.best()
            if share > .25:
                self.tracker.restart(best, spread)
                # What it added was placed from the estimate it just gave up.
                self.way, self.found = self.map, []
                self.doubted = 0
                self.resets += 1
