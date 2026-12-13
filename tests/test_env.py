"""Smoke tests for the batched nav env + belief + baselines.

These are intentionally lightweight — enough to catch shape / determinism
regressions without duplicating the headline run.
"""
from __future__ import annotations

import numpy as np

from argos_sensing.env import BatchedNavEnv, EnvConfig
from argos_sensing.belief import EKFBelief, BeliefConfig
from argos_sensing.policies import (
    FixedRateAgent, UncertaintyThresholdAgent, REINFORCEAgent,
)
from argos_sensing.train import FEATURE_DIM, _build_obs


def _make_env(batch=8, seed=0):
    rng = np.random.default_rng(seed)
    cfg = EnvConfig(max_steps=20)
    env = BatchedNavEnv(cfg, batch, rng)
    belief = EKFBelief(batch)
    belief.mu[:] = env.agent
    return env, belief


def test_env_step_shape_and_reward_sign():
    env, belief = _make_env()
    motion = np.zeros(env.B, dtype=np.int32)
    sense = np.zeros(env.B, dtype=np.int32)
    env.step(motion, sense)
    assert env.last_reward.shape == (env.B,)
    # Shaping should not produce absurd magnitudes on a single step.
    assert np.all(np.abs(env.last_reward) < 15.0)


def test_env_episodes_terminate_within_cap():
    env, belief = _make_env(batch=4)
    for _ in range(100):
        motion = np.random.randint(0, 4, env.B)
        sense = np.zeros(env.B, dtype=np.int32)
        env.step(motion, sense)
    # After 100 steps every world should have reset at least once.
    assert (env.episode_id > 1).all()


def test_env_is_deterministic_given_seed():
    rng = np.random.default_rng(7)
    e1 = BatchedNavEnv(EnvConfig(), 4, rng)
    rng2 = np.random.default_rng(7)
    e2 = BatchedNavEnv(EnvConfig(), 4, rng2)
    assert np.allclose(e1.agent, e2.agent)
    motion = np.array([0, 1, 2, 3], dtype=np.int32)
    sense = np.array([0, 1, 0, 1], dtype=np.int32)
    e1.step(motion, sense)
    e2.step(motion, sense)
    assert np.allclose(e1.agent, e2.agent)
    assert np.allclose(e1.last_reward, e2.last_reward)


def test_belief_shrinks_on_sense():
    env, belief = _make_env(batch=4)
    tr_before = belief.trace().copy()
    # Predict without sensing — trace should grow.
    belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
    assert (belief.trace() >= tr_before - 1e-5).all()
    # Now sense: pretend the reading matches landmark exactly.
    env.sensed_this_step[:] = True
    env.reading_landmark[:] = 0
    env.reading = env.landmarks[np.arange(env.B), 0].copy()
    tr_mid = belief.trace().copy()
    lm_pos = env.landmarks[np.arange(env.B), env.reading_landmark]
    belief.update_from_reading(env.sensed_this_step, lm_pos, env.reading,
                                obs_std=env.noise_profile[:, 1])
    assert (belief.trace() <= tr_mid + 1e-5).all()


def test_baselines_run_and_produce_valid_actions():
    env, belief = _make_env()
    obs = _build_obs(env, belief)
    for pol in (FixedRateAgent(env.B), UncertaintyThresholdAgent(env.B)):
        m, s = pol.act(obs)
        assert m.shape == (env.B,)
        assert s.shape == (env.B,)
        assert set(np.unique(m.tolist())).issubset({0, 1, 2, 3})
        assert set(np.unique(s.tolist())).issubset({0, 1})


def test_reinforce_act_and_update_do_not_crash():
    env, belief = _make_env()
    pol = REINFORCEAgent(FEATURE_DIM, env.B)
    for _ in range(3):
        obs = _build_obs(env, belief)
        m, s = pol.act(obs)
        env.step(m, s)
        belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
        pol.observe(obs, m, s, env.last_reward)
    pol.update()
    # Weights should no longer be exactly zero.
    assert np.abs(pol.W_m).sum() + np.abs(pol.W_s).sum() > 0.0


def test_noiseless_landmark_corrects_wrong_position():
    env, belief = _make_env()
    env.cfg.bias_prob = env.cfg.drop_prob = 0
    env.noise_profile[:, 1] = 0
    env.step(np.ones(env.B, int), np.ones(env.B, int))
    belief.mu[:] = -5
    lm = env.landmarks[np.arange(env.B), env.reading_landmark]
    belief.update_from_reading(env.sensed_this_step, lm, env.reading,
                               obs_std=env.noise_profile[:, 1])
    np.testing.assert_allclose(belief.mu, env.agent, atol=2e-5)


def test_step_returns_terminal_reward():
    env = BatchedNavEnv(EnvConfig(max_steps=1), 4, np.random.default_rng(2))
    logged = []
    env.event_sink = lambda step, kind, **e: logged.append(e["episode_return"])
    reward = env.step(np.ones(4, int), np.ones(4, int))
    np.testing.assert_allclose(reward, logged)


def test_covariance_modes():
    env, belief = _make_env()
    belief.cov[:] = [[2, .3], [.3, 1]]
    obs = _build_obs(env, belief, "logdet")["features"]
    np.testing.assert_allclose(obs[:, 6], .3)
    np.testing.assert_allclose(obs[:, 7], np.linalg.slogdet(belief.cov)[1] / 10)
    assert not _build_obs(env, belief, "masked")["features"][:, 6:8].any()


def test_terminal_blocks_future_rewards_and_empty_budget_blocks_sense_gradient():
    env, belief = _make_env()
    env.sense_remaining[:] = 0
    pol = REINFORCEAgent(FEATURE_DIM, env.B)
    pol.cfg.gamma = 1
    obs = _build_obs(env, belief)
    obs["finished"] = np.ones(env.B, bool)
    for r in (0., 2.):
        pol.observe(obs, *pol.act(obs), np.full(env.B, r))
    pol.update()
    assert np.isclose(pol.baseline, 1 - pol.cfg.baseline_decay)
    assert pol.b_s == -1 and not pol.W_s.any()


def test_kalman_gain_for_scalar_and_dense_covariance():
    _, b = _make_env(1)
    for cov in (np.eye(2), np.array([[2., .2], [.2, 1.]])):
        b.cov[:] = cov
        b.mu[:] = 0
        gain = cov @ np.linalg.inv(cov + np.eye(2) * .25)
        b.update_from_reading(np.array([True]), np.ones((1, 2)),
                              np.zeros((1, 2)), obs_std=np.array([.5]))
        np.testing.assert_allclose(b.mu[0], gain @ np.ones(2), atol=1e-6)
        np.testing.assert_allclose(b.cov[0], (np.eye(2) - gain) @ cov, atol=1e-6)
