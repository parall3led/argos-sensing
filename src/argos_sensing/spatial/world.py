"""MuJoCo indoor floor plan and pitched, steerable range camera."""
from dataclasses import dataclass
import mujoco as mj
import numpy as np

HEIGHT = .78
FOV = np.deg2rad(76)
DT = .25
LIMIT = 88
BUDGET = 14


@dataclass(frozen=True)
class Observation:
    step: int
    remaining: int
    sigma: float
    distance: float
    turn: float
    since: int


def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)


class Room:
    def __init__(self, seed, memory=None, noise_seed=None):
        self.memory = memory
        layout, imu, camera = [np.random.default_rng(s) for s in
                               np.random.SeedSequence(seed).spawn(3)]
        if noise_seed is not None:
            imu, camera = [np.random.default_rng(s) for s in
                           np.random.SeedSequence(noise_seed).spawn(2)]
        doors = layout.uniform(1.5, 4.5, 2)
        self.route = np.array([(x+dx, y) for x, y in zip([4, 8], doors)
                               for dx in (-.6, .6)] + [(11., 3.)])
        self.walls = [(6, 0, 6, .08), (6, 6, 6, .08),
                      (0, 3, .08, 3), (12, 3, .08, 3)]
        for x, y in zip([4, 8], doors):
            self.walls.extend([(x, (y-.76)/2, .09, (y-.76)/2),
                               (x, (6+y+.76)/2, .09, (6-y-.76)/2)])
        self.beacons = np.array([(x+layout.uniform(-.4, .4), y, layout.uniform(.85, 1.8))
                                 for x in (2, 6, 10) for y in (.3, 5.7)])
        parts = ['<geom type="plane" size="14 8 .1"/>']
        for x, y, w, h in self.walls:
            parts.append(f'<geom type="box" pos="{x} {y} 1.3" size="{w} {h} 1.3"/>')
        for x, y, z in self.beacons:
            parts.append(f'<geom type="sphere" size=".16" pos="{x} {y} {z}"/>')
        xml = """<mujoco><option timestep=".01"/><worldbody>""" + ''.join(parts) + """
          <body pos="0 0 .3"><joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <geom type="cylinder" size=".19 .25" mass="2"/></body>
          </worldbody></mujoco>"""
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        self.data.qpos[:] = [1, 3]
        mj.mj_forward(self.model, self.data)
        self.first = 1 + len(self.walls)
        # Pre-sample noise by time and beacon so requests cannot shift the streams.
        self.accel_noise = imu.normal(0, .055, (LIMIT, 2)) + imu.normal(0, .009, 2)
        self.depth_noise = camera.normal(0, .045, (LIMIT, len(self.beacons)))
        self.mu = self.data.qpos.copy()
        self.velocity = np.zeros(2)
        self.last_v = np.zeros(2)
        self.cov = np.zeros((2, 2))  # position and velocity, independent axes
        self.pan = 0.
        self.waypoint = self.t = self.since = 0
        self.left = BUDGET
        self.travel = 0.

    @property
    def eye(self):
        return np.r_[self.data.qpos, HEIGHT]

    def move(self, command):
        before = self.data.qpos.copy()
        for _ in range(25):
            self.data.qvel[:] = command
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        delta = self.data.qpos - before
        self.travel += np.linalg.norm(delta)
        # Sample horizontal specific force from successive interval velocities.
        v = delta / DT
        accel = (v - self.last_v) / DT + self.accel_noise[self.t]
        self.last_v = v
        self.velocity += DT * accel
        self.mu += DT * self.velocity
        f = np.array([[1, DT], [0, 1]])
        self.cov = f @ self.cov @ f.T + .07**2 * np.outer([DT**2, DT], [DT**2, DT])
        self.since += 1

    def ray(self, direction):
        geom = np.array([-1], np.int32)
        distance = mj.mj_ray(self.model, self.data, self.eye, unit(direction),
                             None, True, 1, geom)
        return int(geom[0]), distance

    def capture(self):
        """Return sparse depth detections (mapped ID, unit bearing, center range)."""
        if not self.left:
            raise ValueError("Camera budget exhausted")
        self.left -= 1
        detections = []
        for i, beacon in enumerate(self.beacons):
            direction = unit(beacon - self.eye)
            along = direction[:2] @ [np.cos(self.pan), np.sin(self.pan)]
            if along < np.cos(FOV/2):
                continue
            geom, depth = self.ray(direction)
            if geom == self.first+i and depth <= 5:
                detections.append((i, direction, depth+.16+self.depth_noise[self.t, i]))
        return detections

    def correct(self, detections):
        if not detections:
            return 0.
        estimates = [self.beacons[i, :2] - d[:2]*r for i, d, r in detections]
        residual = np.mean(estimates, axis=0) - self.mu
        prior = self.cov[0, 0]
        gain = self.cov[:, 0] / (prior + .045**2/len(estimates))
        self.mu += gain[0]*residual
        self.velocity += gain[1]*residual
        self.cov -= np.outer(gain, self.cov[0])
        self.since = 0
        return float(np.log(max(prior, 1e-12)/max(self.cov[0, 0], 1e-12)))

    def plan(self):
        while self.waypoint < len(self.route)-1 and np.linalg.norm(
                self.route[self.waypoint]-self.mu) < .22:
            self.waypoint += 1
        diff = self.route[self.waypoint]-self.mu
        vectors = self.beacons[:, :2]-self.mu
        target = vectors[np.argmin(np.linalg.norm(vectors, axis=1))]
        turn = np.arctan2(target[1], target[0]) - self.pan
        turn = np.arctan2(np.sin(turn), np.cos(turn))
        if self.memory is not None:
            turn = self.memory.turn(self.mu, self.pan, turn)
        obs = Observation(self.t, self.left, np.sqrt(self.cov[0, 0]),
                          np.linalg.norm(diff), turn, self.since)
        return obs, diff / max(DT, obs.distance)

    def step(self, velocity, pan_delta, request):
        """An explicit zero velocity permits stop-and-look actions."""
        if self.t >= LIMIT or self.travel >= 17:
            raise ValueError("Movement budget exhausted")
        self.pan += np.clip(pan_delta, -.7, .7)
        speed = min(1., (17-self.travel)/DT)
        self.move(unit(velocity)*min(speed, np.linalg.norm(velocity)))
        paid = bool(request and self.left)
        hits = self.capture() if paid else []
        gain = self.correct(hits)
        if self.memory is not None:
            self.memory.observe(self.mu, self.pan, len(hits) if paid else None)
        self.t += 1
        return gain, len(hits)
