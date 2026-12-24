"""Price a capture by how much of the image changed since the last capture.

A perception pipeline that carries change does work in proportion to what
moved, so two captures of nearly the same view should not cost the same as two
unrelated ones. This module gives each capture a compute cost between 0 and 1:
the share of image tiles holding at least one pixel that moved more than a
deadband away from a per-pixel reference. The reference only moves when a
pixel leaves the deadband, so every reference pixel stays within the deadband
of the frame it last saw.

Pricing only observes a rollout. Pixels never reach a schedule, the filter or
the random streams of the benchmark.
"""
import numpy as np

from .world import FOV, HEIGHT as EYE_HEIGHT

WIDTH, HEIGHT, TILE = 160, 96, 8
DEADBAND = 8  # grey levels; near the 99th percentile of the frame noise below
# A tile is reprocessed when at least this many of its 64 pixels moved. Lone
# noise impulses pass the deadband on 0.6% of pixels, which would mark a third
# of all tiles in a still scene. Downstream layers absorb an isolated pixel.
MIN_PIXELS = 3


def view_shift(mu, pan, beacons, ref_mu, ref_pan, reach=5.):
    """Largest predicted move of a mapped beacon across the image, in fields
    of view, between a reference estimate and the current one.

    It uses the position estimate, the commanded pan and the map. It never
    sees the true pose, walls or pixels.
    """
    def bearings(position, heading):
        d = beacons[:, :2] - position
        a = np.arctan2(d[:, 1], d[:, 0]) - heading
        return np.arctan2(np.sin(a), np.cos(a)), np.linalg.norm(d, axis=1)
    now, distance = bearings(mu, pan)
    before, _ = bearings(ref_mu, ref_pan)
    near = distance <= reach
    if not near.any():
        near = distance <= distance.min()
    move = np.arctan2(np.sin(now - before), np.cos(now - before))
    return float(np.abs(move[near]).max() / FOV)


def sensor_noise(seed, step, shape):
    """Temporal noise for one grey frame, indexed by map and step so that
    skipping a capture cannot shift it. Small Gaussian noise, a wider tail on
    3.5% of pixels and rare large impulses. Frame-to-frame differences are
    zero on 49% of pixels, at most one level on 91%, with a 99.9th percentile
    of 26 levels. An infrared recording from a RealSense D455 measured 47%,
    85% and 28.
    """
    rng = np.random.default_rng([int(seed), int(step), 455])
    noise = np.rint(rng.normal(0, .5, shape))
    tail = rng.random(shape) < .035
    noise[tail] += np.rint(rng.laplace(0, 3., int(tail.sum())))
    impulse = rng.random(shape) < .0012
    noise[impulse] += rng.integers(-45, 46, int(impulse.sum()))
    return noise


FAR = 30.  # range given to pixels whose ray hits nothing
RANGE_NOISE = .045  # metres, the benchmark's beacon range noise


def frame(room, seed, noisy=True, step=None):
    """Grey image and range image for the room's true pose and pan."""
    step = room.t if step is None else step
    from .render import shoot  # render imports the experiment module
    image, depth = shoot(room, WIDTH, HEIGHT)
    return degrade(image, depth, seed, step, noisy)


def degrade(image, depth, seed, step, noisy=True):
    """Grey image and range image as the sensor would report them."""
    grey = np.asarray(image.convert("L"), dtype=np.float64)
    depth = np.nan_to_num(depth, nan=FAR)
    if noisy:
        grey = grey + sensor_noise(seed, step, grey.shape)
        rng = np.random.default_rng([int(seed), int(step), 456])
        depth = np.where(depth < FAR, depth + rng.normal(0, RANGE_NOISE, depth.shape), FAR)
    return np.clip(grey, 0, 255).astype(np.uint8), np.maximum(depth, .05)


def reproject(image, depth, from_pose, to_pose):
    """Predict the image at `to_pose` from an image and range image taken at
    `from_pose`. A pose is (x, y, pan). Returns the prediction and a mask of
    pixels it could not fill.

    Each pixel is lifted to a 3D point, moved into the new camera and drawn
    nearest-first. One pass fills single-pixel gaps left by magnification.
    """
    h, w = image.shape
    focal = w / (2*np.tan(FOV/2))
    y, x = np.mgrid[:h, :w]
    u, v = (x - w/2)/focal, (h/2 - y)/focal
    c, s = np.cos(from_pose[2]), np.sin(from_pose[2])
    rays = np.stack([c + s*u, s - c*u, v], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    points = np.r_[from_pose[:2], EYE_HEIGHT] + rays*depth[..., None]
    c, s = np.cos(to_pose[2]), np.sin(to_pose[2])
    rel = points - np.r_[to_pose[:2], EYE_HEIGHT]
    along = rel[..., 0]*c + rel[..., 1]*s
    safe = np.maximum(along, 1e-6)
    px = np.rint((rel[..., 0]*s - rel[..., 1]*c)/safe*focal + w/2).astype(int)
    py = np.rint(h/2 - rel[..., 2]/safe*focal).astype(int)
    ok = (along > .05) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    distance = np.linalg.norm(rel, axis=-1)
    order = np.argsort(-distance[ok])  # far first, so near points overwrite
    predicted = np.full((h, w), np.nan)
    nearest = np.full((h, w), np.inf)
    predicted[py[ok][order], px[ok][order]] = image[ok][order]
    nearest[py[ok][order], px[ok][order]] = distance[ok][order]
    # Fill gaps from the nearest-range neighbour.
    pad_i = np.pad(predicted, 1, constant_values=np.nan)
    pad_d = np.pad(nearest, 1, constant_values=np.inf)
    shifts = [(dy, dx) for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)]
    around_d = np.stack([pad_d[dy:dy+h, dx:dx+w] for dy, dx in shifts])
    around_i = np.stack([pad_i[dy:dy+h, dx:dx+w] for dy, dx in shifts])
    best = np.argmin(around_d, axis=0)
    fill = np.take_along_axis(around_i, best[None], axis=0)[0]
    gaps = np.isnan(predicted)
    predicted[gaps] = fill[gaps]
    return predicted, np.isnan(predicted)


def tile_share(mask, tile, least=1):
    """Share of tiles with at least `least` marked pixels."""
    h, w = mask.shape
    rows, cols = -(-h // tile), -(-w // tile)
    padded = np.zeros((rows*tile, cols*tile), int)
    padded[:h, :w] = mask
    return float((padded.reshape(rows, tile, cols, tile).sum(axis=(1, 3)) >= least).mean())


class Ingest:
    """Per-pixel reference with a deadband; reports the changed share of tiles."""

    def __init__(self, deadband=DEADBAND, tile=TILE, least=None):
        least = MIN_PIXELS if least is None else least  # read when built, so a run can set it
        self.deadband, self.tile, self.least = int(deadband), int(tile), int(least)
        self.reference = None

    def cost(self, image):
        image = np.asarray(image, dtype=np.int16)
        if self.reference is None:
            self.reference = image.copy()
            return 1.  # nothing to reuse on the first capture
        moved = np.abs(image - self.reference) > self.deadband
        self.reference[moved] = image[moved]
        return tile_share(moved, self.tile, self.least)


class MotionIngest:
    """Deadband ingest that first moves its reference into the new view.

    The reference image is reprojected with the range image from the last
    capture and the change in the *estimated* pose. Only tiles where that
    prediction is missing or off by more than the deadband are paid for.
    Estimate error, occlusion and view-dependent shading all show up as cost.
    Where the prediction is kept, the reference can differ from the frame by
    more than the deadband at an edge (see the one-pixel allowance below).
    """

    def __init__(self, deadband=DEADBAND, tile=TILE, least=None):
        least = MIN_PIXELS if least is None else least  # read when built, so a run can set it
        self.deadband, self.tile, self.least = int(deadband), int(tile), int(least)
        self.reference = self.depth = self.pose = None

    def cost(self, image, depth, pose):
        image = np.asarray(image, dtype=np.float64)
        if self.reference is None:
            self.reference, self.depth, self.pose = image.copy(), depth, pose
            return 1.
        predicted, missing = reproject(self.reference, self.depth, self.pose, pose)
        # Reprojection lands on whole pixels, so an edge can sit one pixel
        # off. A pixel agrees when it lies within the deadband of the range
        # of predicted values in its 3x3 neighbourhood.
        h, w = image.shape
        pad = np.pad(predicted, 1, mode="edge")
        around = np.stack([pad[dy:dy+h, dx:dx+w] for dy in range(3) for dx in range(3)])
        low = np.where(np.isnan(around), np.inf, around).min(axis=0)
        high = np.where(np.isnan(around), -np.inf, around).max(axis=0)
        wrong = missing | (image < low - self.deadband) | (image > high + self.deadband)
        self.reference = np.where(wrong, image, predicted)
        self.depth, self.pose = depth, pose
        return tile_share(wrong, self.tile, self.least)


def align(room, image, reference, depth, ref_pose, ref_var, temperature, points=5, overlap=.5):
    """Correct the position estimate by lining the last image up with this one.

    The drift since the last capture has variance q = var - ref_var. Candidate
    offsets on a grid out to two standard deviations of that drift are scored
    by how well the reprojected reference matches the new image. Each offset
    is weighted by exp(-score/temperature) times the drift prior, and the
    weighted mean and variance are applied to the room's filter. A view with
    nothing to line up on leaves the weights at the prior, so nothing moves.
    Nothing is done when less than `overlap` of the new view was visible in
    the last one: with little in common, a wrong offset can score best.

    This measures motion since the last capture. It cannot remove the error
    the estimate already had then, so the variance never drops below ref_var.
    Returns the shift applied, in metres.
    """
    var = room.cov[0, 0]
    q = var - ref_var
    if q <= 1e-6:
        return 0.
    image = np.asarray(image, dtype=np.float64)
    _, missing = reproject(reference, depth, ref_pose, (*room.mu, room.pan))
    if 1 - missing.mean() < overlap:
        return 0.
    steps = np.linspace(-2, 2, points)*np.sqrt(q)
    offsets, scores = [], []
    for dx in steps:
        for dy in steps:
            predicted, missing = reproject(reference, depth, ref_pose,
                                           (room.mu[0]+dx, room.mu[1]+dy, room.pan))
            seen = ~missing
            scores.append(np.minimum(np.abs(image - predicted)[seen], 40.).mean() if seen.any() else 40.)
            offsets.append((dx, dy))
    offsets, scores = np.array(offsets), np.array(scores)
    weight = np.exp(-(scores - scores.min())/temperature - (offsets**2).sum(axis=1)/(2*q))
    weight /= weight.sum()
    shift = weight @ offsets
    left = float(weight @ ((offsets - shift)**2).sum(axis=1))/2  # per-axis variance
    removed = q - left
    if removed <= 0:
        return 0.
    # The same update the filter makes for a beacon, sized to remove `removed`.
    gain = room.cov[:, 0]*removed/var**2
    residual = shift*var/removed
    room.mu += gain[0]*residual
    room.velocity += gain[1]*residual
    room.cov -= np.outer(gain, room.cov[0])
    return float(np.linalg.norm(shift))


class Pricer:
    """Compute cost of each capture in a rollout under three kinds of reuse."""

    def __init__(self, seed, noisy=True, temperature=None):
        self.seed, self.noisy, self.temperature = seed, noisy, temperature
        self.ref_var, self.shifts = 0., []
        self.exact, self.banded, self.moved = Ingest(0, least=1), Ingest(), MotionIngest()
        self.costs_exact, self.costs, self.costs_motion = [], [], []

    def capture(self, room, step=None):
        image, depth = frame(room, self.seed, self.noisy, step)
        if self.temperature and self.moved.reference is not None:
            self.shifts.append(align(room, image, self.moved.reference, self.moved.depth,
                                     self.moved.pose, self.ref_var, self.temperature))
        self.costs_exact.append(self.exact.cost(image))
        self.costs.append(self.banded.cost(image))
        # The estimated position and the commanded pan, never the true pose.
        self.costs_motion.append(self.moved.cost(image, depth, (*room.mu, room.pan)))

    def settle(self, room):
        """Record the estimate the capture ended with, after any beacon update."""
        self.moved.pose = (*room.mu, room.pan)
        self.ref_var = room.cov[0, 0]
