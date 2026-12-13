import numpy as np
import pytest
pytest.importorskip("mujoco")

from argos_sensing.spatial.gaze import aim, run
from argos_sensing.spatial.world import Room


def test_gaze_uses_estimated_pose_and_wraps_angles():
    room = Room(2)
    before = room.plan()
    room.data.qpos[:] += 2
    after = room.plan()
    assert before[0] == after[0]
    np.testing.assert_allclose(before[1], after[1])
    angle = aim(np.zeros(2), np.pi-.01, np.array([[-1., -.01, 1.]]), [-1, 0, 0, 0])
    assert angle == pytest.approx(.02, abs=1e-5)


def test_range_only_score_reproduces_nearest_policy():
    assert run(201, [-1, 0, 0, 0]) == run(201, None)
