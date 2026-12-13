import numpy as np
from argos_sensing.env import BatchedNavEnv, EnvConfig


def test_odometry_measures_actual_motion_at_walls():
    env = BatchedNavEnv(EnvConfig(odom_noise_std=0), 2, np.random.default_rng(5))
    env.agent[:] = [[0.25, 1], [2, 0]]
    env.step(np.array([0, 3]), np.zeros(2))
    np.testing.assert_allclose(env.last_odom, [[-0.25, 0], [0, 0]])


def test_evaluation_includes_timeouts_and_respects_uneven_quota():
    from argos_sensing.evaluate import run_profile

    kwargs = dict(seed=42, batch=5, checkpoint=None)
    stats = run_profile("no_sensing", (0.75, 1.2, 3.), episodes=7, **kwargs)
    assert stats["episodes"] == 7
    assert stats["mean_senses"] == 0
    assert stats["success_rate"] < 1
