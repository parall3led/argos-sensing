"""Automatic resets must preserve the transition delivered to the learner."""
import numpy as np

from argos_sensing.env import BatchedNavEnv, EnvConfig


def test_terminal_reward_matches_logged_return_before_reset():
    env = BatchedNavEnv(EnvConfig(max_steps=1), 2, np.random.default_rng(4))
    events = []
    env.event_sink = lambda step, kind, **data: events.append(data)
    env.step(np.zeros(2, dtype=int), np.ones(2, dtype=int))
    returns = [event["episode_return"] for event in events]
    assert np.any(np.asarray(returns) != 0)
    np.testing.assert_allclose(env.last_reward, returns)
    assert (env.episode_return == 0).all()
    env.reset_all()
    assert (env.last_reward == 0).all()
