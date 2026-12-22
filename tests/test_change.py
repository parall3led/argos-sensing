import inspect
import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from argos_sensing.spatial import change as ch
from argos_sensing.spatial.world import Room, BUDGET, FOV
from argos_sensing.spatial.experiment import rollout, decide


def shots(dpos=(0, 0), dpan=0., noisy=True, seed=100):
    """Two captures of one room: before and after a known camera move."""
    room = Room(seed)
    room.pan = .3
    first = ch.frame(room, seed, noisy), (*room.data.qpos, room.pan)
    room.data.qpos[:] += dpos
    mj.mj_forward(room.model, room.data)
    room.pan += dpan
    room.t += 1
    return first, (ch.frame(room, seed, noisy), (*room.data.qpos, room.pan))


def costs(a, b, pose_error=0.):
    (image0, depth0), pose0 = a
    (image1, depth1), pose1 = b
    exact, banded, moved = ch.Ingest(0, least=1), ch.Ingest(), ch.MotionIngest()
    for ingest in (exact, banded):
        assert ingest.cost(image0) == 1
    assert moved.cost(image0, depth0, pose0) == 1
    pose1 = (pose1[0]+pose_error, pose1[1], pose1[2])
    return exact.cost(image1), banded.cost(image1), moved.cost(image1, depth1, pose1)


def test_still_camera_is_free_only_with_a_deadband():
    exact, banded, moved = costs(*shots())
    assert exact > .99          # sensor noise touches every tile
    assert banded < .05 and moved < .05


def test_noise_matches_the_recorded_camera_and_ignores_request_history():
    a, b = (ch.sensor_noise(7, t, (96, 160)) for t in (3, 4))
    step = np.abs(a - b)
    assert .40 < (step == 0).mean() < .55      # D455 infrared: 47%
    assert .80 < (step <= 1).mean() < .95      # 85%
    assert 15 < np.percentile(step, 99.9) < 40  # 28
    np.testing.assert_array_equal(a, ch.sensor_noise(7, 3, (96, 160)))


def test_deadband_reference_stays_within_the_deadband():
    (image0, _), _ = shots()[0]
    (image1, _), _ = shots(dpos=(.25, 0))[1]
    ingest = ch.Ingest()
    ingest.cost(image0)
    ingest.cost(image1)
    assert np.abs(ingest.reference - image1.astype(int)).max() <= ch.DEADBAND


def test_motion_compensation_pays_for_what_is_new():
    # A small pan brings in a strip about 0.05/FOV of the image wide.
    _, banded, moved = costs(*shots(dpan=.05))
    assert moved < .15 < banded
    # A step forward changes most tiles unless the view is reprojected.
    _, banded, moved = costs(*shots(dpos=(.25, 0)))
    assert moved < .1 and banded > .3
    # A wrong position estimate costs more than a right one.
    assert costs(*shots(dpos=(.25, 0)), pose_error=.3)[2] > 2*moved


def test_a_half_turn_is_paid_in_full():
    first, turned = shots(dpan=np.pi)
    assert min(costs(first, turned)) > .9


def test_reprojection_is_identity_for_an_unmoved_camera():
    (image, depth), pose = shots(noisy=False)[0]
    predicted, missing = ch.reproject(image.astype(float), depth, pose, pose)
    assert not missing.any()
    np.testing.assert_array_equal(predicted, image)


def test_view_shift_uses_estimates_only():
    room = Room(3)
    beacons = room.beacons
    assert ch.view_shift(room.mu, 0., beacons, room.mu, 0.) == 0
    assert ch.view_shift(room.mu, .38, beacons, room.mu, 0.) == pytest.approx(.38/FOV)
    assert set(inspect.signature(ch.view_shift).parameters) == {
        "mu", "pan", "beacons", "ref_mu", "ref_pan", "reach"}
    assert not decide("change", .5, room.plan()[0], shift=.4)
    assert decide("change", .5, room.plan()[0], shift=.6)


def test_pricing_observes_without_changing_the_run():
    plain = rollout(100, "fixed", 5)
    priced = rollout(100, "fixed", 5, price=True)
    assert {k: priced[k] for k in plain} == plain
    assert priced["compute_exact"] == pytest.approx(priced["requests"])
    assert 0 < priced["compute_motion"] <= priced["requests"]
    assert 0 < priced["compute"] <= priced["requests"]


def test_compute_budget_replaces_capture_credits():
    flat = rollout(100, "always", budget=("flat", BUDGET))
    assert flat["requests"] == BUDGET == rollout(100, "always")["requests"]
    assert flat["rmse"] == rollout(100, "always")["rmse"]
    moved = rollout(100, "always", budget=("motion", BUDGET))
    assert moved["requests"] > BUDGET
    # The budget can be passed by less than the one capture that crosses it.
    assert moved["compute_motion"] < BUDGET + 1
    small = rollout(100, "always", budget=("motion", 2))
    assert small["requests"] < moved["requests"] and small["compute_motion"] < 3


def test_schedule_sees_frames_of_compute_left():
    seen = []
    def record(room, request, hits):
        seen.append(room.left)
    out = rollout(100, "always", record=record, budget=("motion", 3))
    assert seen[0] <= 3 and min(seen) == 0
    # Once nothing is left, no further capture is taken.
    assert out["compute_motion"] < 4
