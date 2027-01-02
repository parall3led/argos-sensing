"""A procedural building with the sensing problems the three-room map leaves out.

`Layout` is the floor plan: walls, doors, furniture, beacons and the route
field. The robot carries a copy of it. `Building` is the simulated truth: the
robot's real pose, the lights, slippery floors, people and sensor faults. It
hands the robot `Packet`s and nothing else.
"""
from bisect import bisect_right
from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot
import mujoco as mj
import numpy as np

COLS, ROWS, CELL = 4, 3, np.array([5., 4.5])
SIZE = CELL*[COLS, ROWS]
WALL, DOOR, RADIUS = .08, .45, .2      # half thickness, half width, robot radius
EYE, TOP, BEACON = .78, 1.3, .1        # camera height, wall half height, beacon radius
DT, SUBSTEPS, LIMIT, BUDGET = .25, 25, 420, 30
SPEED, SPIN, PAN_RATE = .8, 1.4, .7    # m/s, rad/s, rad per decision
FOV, REACH = np.deg2rad(76), 6.
# Range noise follows stereo: r^2 * disparity error / (focal * baseline), with
# the D455's 95 mm baseline, 447 px focal length at 848 wide and 0.1 px error.
FOCAL, BASELINE, DISPARITY = 447., .095, .1
BEARING_STD = np.deg2rad(.5)
GRID = .15
SHIFTS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def range_std(r):
    return .01 + np.square(r)*DISPARITY/(FOCAL*BASELINE)


def detect_chance(r, spin, light=1.):
    """Chance that a beacon in clear view is detected. `spin` is how fast the
    camera turns during the exposure (rad/s). Dark rooms lengthen the exposure,
    up to 33 ms, so turning blurs the beacon more. Blur past half the beacon's
    width starts to cost detections."""
    exposure = np.minimum(.033, .008/np.maximum(light, 1e-3))
    blur = np.abs(spin)*exposure*FOCAL
    width = 2*BEACON*FOCAL/np.maximum(r, .3)
    return .97*np.clip(light/.4, 0, 1)*np.clip(1.5 - blur/width, 0, 1)


@dataclass(frozen=True)
class Conditions:
    dark: float = 0.      # share of rooms with the lights nearly off
    people: int = 0       # walking through the building
    mismatch: float = 0.  # chance that a detection carries a nearby beacon's ID
    delay: int = 0        # decisions between a capture and its result
    slip: float = 0.      # share of rooms with a slippery floor
    unmapped: int = 0     # pieces of furniture that the robot's floor plan lacks


CONDITIONS = {
    "clean": Conditions(),
    "dark": Conditions(dark=.5),
    "people": Conditions(people=8),
    "mismatch": Conditions(mismatch=.2),
    "delay": Conditions(delay=4),
    "slip": Conditions(slip=.5),
    "everything": Conditions(.5, 8, .2, 4, .5),
}


@dataclass
class Packet:
    """Everything the robot senses in one decision."""
    rolled: float                 # wheel odometry, metres
    turned: float                 # integrated gyro, radians
    bump: bool                    # touching something
    blocked: bool                 # someone close ahead: the drive has stopped
    person: tuple | None          # nearest person within 1.5 m: range, bearing
    results: list = field(default_factory=list)  # (capture step, detections)


def room_of(p):
    c = np.clip((np.asarray(p)[..., :2]/CELL).astype(int), 0, [COLS-1, ROWS-1])
    return c[..., 1]*COLS + c[..., 0]


def clearance(points, boxes):
    """Distance from each point to the nearest box edge, zero inside a box."""
    gap = np.abs(points[..., None, :] - boxes[:, :2]) - boxes[:, 2:4]
    return np.linalg.norm(np.maximum(gap, 0), axis=-1).min(axis=-1)


class Layout:
    """Floor plan for one seed. Shared by every run on that map."""

    def __init__(self, seed):
        rng = np.random.default_rng([int(seed), 11])
        self.seed = seed
        rooms = [(c, r) for r in range(ROWS) for c in range(COLS)]
        pairs = [((c, r), (c+1, r)) for c, r in rooms if c < COLS-1] + \
                [((c, r), (c, r+1)) for c, r in rooms if r < ROWS-1]
        # A random spanning tree of doors, then two more so some routes loop.
        root = {a: a for a in rooms}
        def find(a):
            return a if root[a] == a else find(root[a])
        doors, spare = [], []
        for i in rng.permutation(len(pairs)):
            a, b = map(find, pairs[i])
            (spare if a == b else doors).append(pairs[i])
            root[a] = b
        doors += spare[:2]
        w, h = SIZE
        walls = [(w/2, 0, w/2, WALL), (w/2, h, w/2, WALL), (0, h/2, WALL, h/2), (w, h/2, WALL, h/2)]
        self.doors = []                # x, y, axis the robot travels along
        for a, b in pairs:
            axis = 0 if a[1] == b[1] else 1        # which way the door is crossed
            along = 1-axis                         # which way the wall runs
            at, low = CELL[axis]*b[axis], CELL[along]*a[along]
            spans = [(low, low+CELL[along])]
            if (a, b) in doors:
                mid = low + rng.uniform(1., CELL[along]-1.)
                self.doors.append((at, mid, axis) if axis == 0 else (mid, at, axis))
                spans = [(low, mid-DOOR), (mid+DOOR, low+CELL[along])]
            for s, e in spans:
                box = np.zeros(4)
                box[[axis, along, 2+axis, 2+along]] = at, (s+e)/2, WALL, (e-s)/2
                walls.append(tuple(box))
        self.doors, self.walls = np.array(self.doors), np.array(walls)
        # Start and goal at opposite ends of the door graph.
        links = {a: [b for d in doors for b in d if a in d and b != a] for a in rooms}
        def farthest(a):
            hops, queue = {a: 0}, [a]
            for q in queue:
                for b in links[q]:
                    if b not in hops:
                        hops[b] = hops[q]+1
                        queue.append(b)
            return queue[-1]
        first = farthest(rooms[rng.integers(len(rooms))])
        self.start, self.goal = [(np.array(a)+.5)*CELL for a in (first, farthest(first))]
        self.furniture, self.heights = self._furnish(rng)
        self.boxes = np.vstack([self.walls, self.furniture]) if len(self.furniture) else self.walls
        self.tall = np.r_[np.full(len(self.walls), True), self.heights*2 > EYE]
        self.beacons = self._mount(rng)
        self._open(self._gaps(self.boxes))

    @staticmethod
    def _gaps(boxes):
        """Distance from the centre of every route cell to the nearest box."""
        n = np.ceil(SIZE/GRID).astype(int)
        return clearance((np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1)+.5)*GRID, boxes)

    def _open(self, gaps):
        """Plan the route to the goal. Cells near a wall cost more, which
        centres it in doorways. Cells inside one cost a lot but stay finite, so
        an estimate that has drifted into a wall still has a way out."""
        self.gaps = gaps
        self.cost = np.where(gaps < RADIUS+.05, 500., 1 + 6*np.maximum(.7-gaps, 0))
        _, self.follow = self.route(self.goal)
        self.ways = {}                 # the next stretch of route from each cell, once asked for

    def around(self, boxes):
        """This floor plan with the route led around more boxes. Walls, sight
        lines and beacons stay as they were."""
        plan = copy(self)
        plan._open(np.minimum(self.gaps, self._gaps(np.asarray(boxes, float))))
        return plan

    def _wall_spot(self, rng, c, r, depth):
        """A point `depth` in from a random wall of room (c, r), and that wall's axis."""
        axis, side = rng.integers(2), rng.integers(2)
        p = np.array([c, r])*CELL
        p[axis] += (WALL+depth) if side == 0 else CELL[axis]-WALL-depth
        p[1-axis] += rng.uniform(.6, CELL[1-axis]-.6)
        return p, axis

    def _furnish(self, rng):
        items, heights = [], []
        for r in range(ROWS):
            for c in range(COLS):
                for _ in range(rng.integers(0, 4)):
                    deep, wide = rng.uniform(.2, .35), rng.uniform(.3, .6)
                    p, axis = self._wall_spot(rng, c, r, deep)
                    half = np.array([deep, wide] if axis == 0 else [wide, deep])
                    if (np.linalg.norm(self.doors[:, :2]-p, axis=1) < 1.5).any():
                        continue
                    if any((np.abs(p-np.array(q[:2])) < half+q[2:4]+.05).all() for q in items):
                        continue
                    items.append((*p, *half))
                    heights.append(rng.choice([.22, .37, .9]))   # bench, desk, cabinet
        return np.array(items).reshape(-1, 4), np.array(heights)

    def _mount(self, rng):
        """Zero to three beacons a room, on walls, clear of doors and cabinets."""
        spots = []
        for r in range(ROWS):
            for c in range(COLS):
                for _ in range(rng.choice(4, p=[.15, .3, .35, .2])):
                    p, _ = self._wall_spot(rng, c, r, BEACON+.02)
                    near_door = (np.linalg.norm(self.doors[:, :2]-p, axis=1) < .8).any()
                    if near_door or (len(self.furniture) and clearance(p, self.furniture) < BEACON+.02):
                        continue
                    if any(np.linalg.norm(p-q[:2]) < .6 for q in spots):
                        continue
                    spots.append((*p, rng.uniform(1., 1.9)))
        return np.array(spots)

    @staticmethod
    def cell(p):
        i = (np.asarray(p)/GRID).astype(int)
        return tuple(np.clip(i, 0, np.ceil(SIZE/GRID).astype(int)-1))

    def route(self, target):
        """Cost-to-go from every cell to `target`, and the next cell to visit."""
        cost = self.cost
        n = cost.shape
        total = np.full(np.add(n, 2), np.inf)
        total[tuple(np.add(self.cell(target), 1))] = 0
        inner = total[1:-1, 1:-1]
        ways = [(total[1+dx:n[0]+1+dx, 1+dy:n[1]+1+dy], cost*np.hypot(dx, dy)) for dx, dy in SHIFTS]
        while True:
            old = inner.copy()
            for near, price in ways:
                np.minimum(inner, near+price, out=inner)
            if np.array_equal(old, inner):
                break
        steps = np.stack([near+price for near, price in ways])
        follow = np.argmin(steps, axis=0)
        follow[self.cell(target)] = len(SHIFTS)            # arrived: stay
        return inner.copy(), follow

    def path(self, start, follow=None, limit=2000):
        """Cell centres from `start` down the route field."""
        follow = self.follow if follow is None else follow
        i, out = np.array(self.cell(start)), []
        while len(out) < limit:
            out.append((i+.5)*GRID)
            if follow[tuple(i)] == len(SHIFTS):
                break
            i = i + SHIFTS[follow[tuple(i)]]
        return np.array(out)

    def ahead(self, p, cells=11):
        """The next stretch of route from p as points, the door nearest to it,
        and how close the two come. The same for every p in a cell."""
        i = self.cell(p)
        if i not in self.ways:
            way = [np.array(i)]
            while len(way) < cells and self.follow[tuple(way[-1])] < len(SHIFTS):
                way.append(way[-1] + SHIFTS[self.follow[tuple(way[-1])]])
            points = (np.array(way)+.5)*GRID
            gaps = np.linalg.norm(points[:, None] - self.doors[None, :, :2], axis=-1).min(axis=0)
            door = int(np.argmin(gaps))
            self.ways[i] = points, door, float(gaps[door])
        return self.ways[i]

    def sees(self, p, targets):
        """Which targets have a clear line from p, by the floor plan alone."""
        p, d = np.asarray(p, float), targets[:, None, :2] - p
        boxes = self.boxes[self.tall]
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        a = (boxes[:, :2]-boxes[:, 2:4]-p)/d
        b = (boxes[:, :2]+boxes[:, 2:4]-p)/d
        enter = np.minimum(a, b).max(-1)
        leave = np.maximum(a, b).min(-1)
        return ~((enter < leave) & (leave > 0) & (enter < 1)).any(-1)


# Benchmarks go over the same maps once per policy, so keep them all. A smaller
# cache than the number of maps would miss every time.
layout_for = lru_cache(maxsize=256)(Layout)


@lru_cache(maxsize=1024)
def strangers(seed, count):
    """Furniture that someone has moved in since the floor plan was drawn, as
    boxes and half heights. It stands at least 0.7 m from everything else and
    clear of the doors, so there is always a way past."""
    plan, rng = layout_for(seed), np.random.default_rng([int(seed), 37])
    out, heights = np.zeros((0, 4)), []
    for _ in range(200):
        if len(out) == count:
            break
        half, p = rng.uniform(.15, .3, 2), rng.uniform(.8, SIZE-.8)
        height = rng.choice([.22, .37, .9])
        nearby = np.vstack([plan.boxes, out])
        gap = np.abs(nearby[:, :2]-p) - nearby[:, 2:] - half
        if np.linalg.norm(np.maximum(gap, 0), axis=1).min() < .7:
            continue
        if np.linalg.norm(np.vstack([plan.doors[:, :2], plan.start, plan.goal])-p, axis=1).min() < 1.2:
            continue
        out = np.vstack([out, [*p, *half]])
        heights.append(height)
    return out, np.array(heights)


@lru_cache(maxsize=1024)
def crowd(seed, count, unmapped=0):
    """Walking routes: each person goes back and forth between two rooms."""
    plan, rng = layout_for(seed), np.random.default_rng([int(seed), 23])
    if count and unmapped:             # people see what the floor plan lacks
        plan = plan.around(strangers(seed, unmapped)[0])
    out = []
    for _ in range(count):
        a, b = rng.choice(COLS*ROWS, 2, replace=False)
        ends = [(np.array([i % COLS, i // COLS])+.5)*CELL + rng.uniform(-.8, .8, 2) for i in (a, b)]
        way = plan.path(ends[0], plan.route(ends[1])[1])
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
        # Plain lists: looking up one point at a time is quicker than in arrays.
        out.append((way.T.tolist(), length.tolist(), rng.uniform(.5, 1.1), rng.uniform(0, length[-1])))
    return out


def along(s, way, length):
    """The point `s` metres along a walking route."""
    i = bisect_right(length, s) - 1
    if i >= len(length)-1:
        return [c[-1] for c in way]
    gap, rest = length[i+1]-length[i], s-length[i]
    return [(c[i+1]-c[i])/gap*rest + c[i] for c in way]


class Building:
    """Physics, people, lights and sensor faults for one map."""

    def __init__(self, seed, conditions=Conditions()):
        self.layout, self.conditions = layout_for(seed), conditions
        plan, n = self.layout, len(self.layout.beacons)
        # One stream per effect, drawn in full before the run. Changing the
        # schedule, or switching one fault on, cannot shift any other stream.
        lights, floor, wheel, gyro, camera, wrong = [
            np.random.default_rng([int(seed), k]) for k in range(31, 37)]
        rooms = COLS*ROWS
        self.lights = np.where(lights.random(rooms) < conditions.dark, .12, 1.)
        self.grip = np.where(floor.random(rooms) < conditions.slip, floor.uniform(.8, .95, rooms), 1.)
        self.scale = 1 + wheel.normal(0, .02)
        self.wheel_noise = wheel.normal(0, .008, LIMIT)
        self.gyro_bias = gyro.normal(0, np.deg2rad(.4)) + np.cumsum(gyro.normal(0, np.deg2rad(.01), LIMIT))
        self.gyro_noise = gyro.normal(0, np.deg2rad(.05), LIMIT)
        self.range_noise = camera.normal(0, 1, (LIMIT, n))
        self.bearing_noise = camera.normal(0, BEARING_STD, (LIMIT, n))
        self.luck = camera.random((LIMIT, n))
        # A mismatched detection reports one of the three beacons closest to it.
        apart = np.linalg.norm(plan.beacons[:, None, :2]-plan.beacons[None, :, :2], axis=-1)
        near = np.argsort(apart, axis=1)[:, 1:4]
        swap = wrong.random((LIMIT, n)) < conditions.mismatch
        pick = near[np.arange(n), wrong.integers(0, near.shape[1], (LIMIT, n))]
        self.reported = np.where(swap, pick, np.arange(n))
        self.strangers, self.stranger_heights = strangers(seed, conditions.unmapped)
        self.crowd = [list(p) + [1, 0] for p in crowd(seed, conditions.people, conditions.unmapped)]
        self._compile()
        self.pan = 0.                       # relative to the body
        self.t, self.left, self.travel = 0, BUDGET, 0.
        self.pending = []

    def _compile(self):
        plan = self.layout
        parts = [f'<geom type="plane" size="{SIZE[0]} {SIZE[1]} .1"/>']
        tops = np.r_[np.full(len(plan.walls), TOP), plan.heights]
        for (x, y, w, h), z in zip(plan.boxes, tops):
            parts.append(f'<geom type="box" pos="{x} {y} {z}" size="{w} {h} {z}"/>')
        for x, y, z in plan.beacons:
            parts.append(f'<geom type="sphere" size="{BEACON}" pos="{x} {y} {z}" contype="0" conaffinity="0"/>')
        for (x, y, w, h), z in zip(self.strangers, self.stranger_heights):
            parts.append(f'<geom type="box" pos="{x} {y} {z}" size="{w} {h} {z}"/>')
        for _ in self.crowd:
            parts.append('<body mocap="true" pos="0 0 -5"><geom type="cylinder" size=".22 .85"/></body>')
        heading = self._opening()
        xml = f"""<mujoco><option timestep="{DT/SUBSTEPS}"/><worldbody>{''.join(parts)}
          <body name="robot" pos="0 0 .3"><joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/><joint type="hinge" axis="0 0 1"/>
          <geom name="robot" type="cylinder" size="{RADIUS} .25" mass="8"/></body>
          </worldbody></mujoco>"""
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        self.data.qpos[:] = [*plan.start, heading]
        self.body = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "robot")
        self.first = 1 + len(plan.boxes)                  # first beacon geom
        self.first_stranger = self.first + len(plan.beacons)
        self.first_person = self.first_stranger + len(self.strangers)
        self._walk(0.)
        mj.mj_forward(self.model, self.data)

    def _opening(self):
        """Start facing along the route. The robot is told this heading."""
        way = self.layout.path(self.layout.start)
        d = way[min(6, len(way)-1)] - self.layout.start
        return float(np.arctan2(d[1], d[0]))

    # ---------- truth, for the evaluator and the renderer ----------

    @property
    def pose(self):
        return self.data.qpos.copy()

    @property
    def heading(self):
        return float(self.data.qpos[2] + self.pan)

    @property
    def eye(self):
        return np.r_[self.data.qpos[:2], EYE]

    @property
    def people(self):
        return self.data.mocap_pos[:, :2].copy()

    # ---------- dynamics ----------

    def _walk(self, dt):
        """People stop for the robot and turn back after waiting two seconds."""
        x, y = map(float, self.data.qpos[:2])
        for i, person in enumerate(self.crowd):
            way, length, pace, s, sign, wait = person
            far = lambda s: hypot(*(a-b for a, b in zip(along(s, way, length), (x, y))))
            near = far(s)
            if near < .9 and far(min(max(s + sign*(pace*dt+.1), 0.), length[-1])) < near:
                wait += 1
                if wait > 8:
                    sign, wait = -sign, 0
            else:
                s, wait = s + sign*pace*dt, 0
                if not 0 < s < length[-1]:
                    s, sign = min(max(s, 0.), length[-1]), -sign
            person[3:] = [s, sign, wait]
            self.data.mocap_pos[i] = [*along(s, way, length), .85]

    def _proximity(self):
        """The nearest person within 1.5 m as (range, bearing), and whether they
        stand in the strip of floor just ahead of the robot."""
        if not self.crowd:
            return None, False
        d = self.people - self.data.qpos[:2]
        r = np.linalg.norm(d, axis=1)
        c, s = np.cos(self.data.qpos[2]), np.sin(self.data.qpos[2])
        ahead, aside = d @ [c, s], d @ [-s, c]
        i = int(np.argmin(r))
        person = (float(r[i]), float(np.arctan2(aside[i], ahead[i]))) if r[i] < 1.5 else None
        return person, bool(((ahead > 0) & (ahead < .85) & (np.abs(aside) < .22+RADIUS)).any())

    def step(self, speed, spin, pan_delta, request):
        """Advance one decision and return what the robot senses."""
        if self.t >= LIMIT:
            raise ValueError("Time budget exhausted")
        _, blocked = self._proximity()
        speed = 0. if blocked and speed > 0 else float(np.clip(speed, -SPEED, SPEED))
        spin, pan_delta = np.clip(spin, -SPIN, SPIN), np.clip(pan_delta, -PAN_RATE, PAN_RATE)
        self._walk(DT)
        before, q = self.pose, self.data.qpos
        grip = self.grip[room_of(q[:2])]
        bump = False
        for _ in range(SUBSTEPS):
            self.data.qvel[:] = [grip*speed*np.cos(q[2]), grip*speed*np.sin(q[2]), spin]
            mj.mj_step(self.model, self.data)
            bump |= self.data.ncon > 0
        mj.mj_forward(self.model, self.data)
        self.pan += pan_delta
        self.travel += float(np.linalg.norm(q[:2]-before[:2]))
        # The encoders count wheel rotation. A wheel that slips or pushes
        # against a wall still turns, so they report distance not covered.
        rolled = speed*DT*self.scale + (self.wheel_noise[self.t] if speed else 0.)
        turned = q[2]-before[2] + self.gyro_bias[self.t]*DT + self.gyro_noise[self.t]
        if request and self.left:
            self.left -= 1
            self.pending.append((self.t, self._capture(spin + pan_delta/DT)))
        ready = [p for p in self.pending if p[0] + self.conditions.delay <= self.t]
        self.pending = self.pending[len(ready):]
        self.t += 1
        return Packet(float(rolled), float(turned), bool(bump), blocked, self._proximity()[0], ready)

    def _capture(self, spin):
        """Detections as (reported ID, range, bearing from the camera axis)."""
        out, geom = [], np.array([-1], np.int32)
        for i, beacon in enumerate(self.layout.beacons):
            d = beacon - self.eye
            flat = float(np.hypot(d[0], d[1]))
            bearing = np.arctan2(d[1], d[0]) - self.heading
            bearing = np.arctan2(np.sin(bearing), np.cos(bearing))
            if abs(bearing) > FOV/2 or flat > REACH:
                continue
            light = self.lights[room_of(beacon)]
            if self.luck[self.t, i] >= detect_chance(flat, spin, light):
                continue
            mj.mj_ray(self.model, self.data, self.eye, d/np.linalg.norm(d), None, True, self.body, geom)
            if geom[0] != self.first+i:
                continue
            # Low light also makes stereo matching worse. The robot is not told.
            noise = range_std(flat)/np.sqrt(min(1., light/.4))
            out.append((int(self.reported[self.t, i]), max(.05, flat+noise*self.range_noise[self.t, i]),
                        float(bearing+self.bearing_noise[self.t, i])))
        return out
