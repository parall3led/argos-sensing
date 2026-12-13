import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from argos_sensing.spatial.world import Room, BUDGET, LIMIT
from argos_sensing.spatial.experiment import rollout, decide


def test_occlusion_and_pan():
    room = Room(100)
    # Put the eye near the south wall. The south beacon in the next room
    # is behind the divider and the local beacon remains visible.
    room.data.qpos[:] = [3.1, .55]
    mj.mj_forward(room.model, room.data)
    assert room.ray(room.beacons[2]-room.eye)[0] != room.first+2
    local = room.beacons[0]-room.eye
    room.pan = np.arctan2(local[1], local[0])
    assert 0 in [i for i, _, _ in room.capture()]
    room.pan += np.pi
    assert not room.capture()
    assert room.left == BUDGET-2


def test_camera_budget_and_stationary_pan():
    room = Room(7)
    for _ in range(BUDGET+1):
        room.step(np.zeros(2), 1., True)
    np.testing.assert_allclose(room.data.qpos, [1, 3])
    assert room.pan == pytest.approx(.7*(BUDGET+1))
    assert room.left == 0
    with pytest.raises(ValueError):
        room.capture()


def test_physics_blocks_wall_and_limits_time():
    room = Room(12)
    for _ in range(LIMIT):
        room.step(np.array([-5., 0]), 0, False)
        assert room.data.qpos[0] > .2
    with pytest.raises(ValueError):
        room.step(np.zeros(2), 0, False)


def test_range_correction_and_noise_parity():
    a, b = Room(9), Room(9)
    for _ in range(10):
        a.step(np.zeros(2), 0, False)
        b.step(np.zeros(2), 0, True)
    np.testing.assert_allclose(a.last_v, b.last_v)
    np.testing.assert_allclose(a.accel_noise, b.accel_noise)
    np.testing.assert_allclose(a.depth_noise, b.depth_noise)
    a.mu += 2
    vector = a.beacons[0]-a.eye
    distance = np.linalg.norm(vector)
    before = np.linalg.norm(a.mu-a.data.qpos)
    assert a.correct([(0, vector/distance, distance)]) > 0
    assert np.linalg.norm(a.mu-a.data.qpos) < before


def test_schedule_inputs_and_rollout():
    obs, _ = Room(1).plan()
    assert set(vars(obs)) == {"step", "remaining", "sigma", "distance", "turn", "since"}
    assert not decide("never", None, obs)
    assert rollout(100, "always")["requests"] == BUDGET
    assert rollout(100, "never")["requests"] == 0
    assert rollout(100, "fixed", 5) == rollout(100, "fixed", 5)


def test_dense_depth_agrees_with_forward_ray():
    from argos_sensing.spatial.render import camera
    room = Room(100)
    depth = camera(room, width=80, height=48, depth=True)
    assert depth.shape == (48, 80)
    assert depth[24, 40] == pytest.approx(room.ray(np.array([1., 0., 0.]))[1])
    assert room.left == BUDGET
