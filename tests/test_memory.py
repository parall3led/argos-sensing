import numpy as np
import pytest

pytest.importorskip("mujoco")
from argos_sensing.spatial.memory import SpatialMemory
from argos_sensing.spatial.world import Room


def test_memory_is_local_and_persistent(tmp_path):
    memory = SpatialMemory()
    memory.observe([1, 3], 0, 0)
    memory.observe([1, 3], np.pi / 4, 1)
    memory.save(tmp_path / "room.npz")
    restored = SpatialMemory.load(tmp_path / "room.npz")
    assert restored.turn([1, 3], 0, 0) == pytest.approx(np.pi / 4)
    assert restored.turn([2, 3], 0, 0) == 0
    assert restored.turn([1, 3], 0, .8) == .8


def test_only_paid_views_change_visibility_counts():
    memory = SpatialMemory()
    room = Room(5, memory=memory)
    room.step(np.zeros(2), 0, False)
    assert memory.visits.sum() == 1 and not memory.attempts.any()
    room.step(np.zeros(2), 0, True)
    assert memory.attempts.sum() == 1
    room.left = 0
    room.step(np.zeros(2), 0, True)
    assert memory.attempts.sum() == 1
    other = Room(5, noise_seed=23)
    np.testing.assert_array_equal(other.beacons, room.beacons)
    assert not np.array_equal(other.accel_noise, room.accel_noise)
