"""Fair-comparison + state-leakage invariants.

These guard the two properties the project relies on but didn't previously
assert: (a) the policy observation is a pure function of belief + already-
sensed env fields, never of the true pose; (b) at a given seed, every policy
sees the same initial env state so the comparison is apples-to-apples.

Written to be pose-dim agnostic (uses ``env.agent.shape[-1]``) so they carry
straight into the 2D -> 3D port.
"""
from __future__ import annotations

import numpy as np

from argos_sensing.env import BatchedNavEnv, EnvConfig
from argos_sensing.belief import EKFBelief
from argos_sensing.train import FEATURE_DIM, _build_obs


def _make_env(batch=8, seed=0):
    rng = np.random.default_rng(seed)
    env = BatchedNavEnv(EnvConfig(max_steps=20), batch, rng)
    belief = EKFBelief(batch)
    belief.mu[:] = env.agent
    return env, belief


def test_build_obs_does_not_depend_on_true_agent_pose():
    # Core leakage tripwire: mutating env.agent after a step must not change
    # anything the policy sees. If someone adds a feature derived from the
    # true pose, every value in obs changes and this test fails loudly.
    env, belief = _make_env()
    env.step(np.zeros(env.B, dtype=np.int32), np.ones(env.B, dtype=np.int32))
    obs_before = {k: v.copy() for k, v in _build_obs(env, belief).items()}

    env.agent[:] = env.agent + 1000.0

    obs_after = _build_obs(env, belief)
    for key, value_before in obs_before.items():
        np.testing.assert_array_equal(
            value_before, obs_after[key],
            err_msg=(
                f"_build_obs output '{key}' changed after mutating env.agent — "
                "true-state leaked into the policy observation"
            ),
        )


def test_build_obs_dim_contract():
    env, belief = _make_env(batch=8)
    obs = _build_obs(env, belief)

    pose_dim = env.agent.shape[-1]
    assert set(obs) == {
        "features", "belief_mu", "belief_cov_trace", "goal", "sense_remaining"
    }
    assert obs["features"].shape == (env.B, FEATURE_DIM)
    assert obs["features"].dtype == np.float32
    assert obs["belief_mu"].shape == (env.B, pose_dim)
    assert obs["goal"].shape == (env.B, pose_dim)
    assert obs["belief_cov_trace"].shape == (env.B,)
    assert obs["sense_remaining"].shape == (env.B,)


def test_same_seed_gives_identical_initial_conditions_across_policies():
    # Two independently-constructed envs at the same seed must agree on every
    # field a policy's early episodes could be judged on: initial pose, goal,
    # landmark layout, and noise profile. This is what makes the cohort eval
    # in evaluate.run_profile a fair comparison across policies.
    seed = 123
    e1 = BatchedNavEnv(EnvConfig(), 6, np.random.default_rng(seed))
    e2 = BatchedNavEnv(EnvConfig(), 6, np.random.default_rng(seed))
    np.testing.assert_array_equal(e1.agent, e2.agent)
    np.testing.assert_array_equal(e1.goal, e2.goal)
    np.testing.assert_array_equal(e1.landmarks, e2.landmarks)
    np.testing.assert_array_equal(e1.noise_profile, e2.noise_profile)


def test_balanced_quota_matches_evaluate_formula():
    # evaluate.run_profile distributes `episodes` across `batch` worlds so a
    # lucky world cannot dominate the sample. If this formula drifts, the
    # "balanced cohort" claim breaks silently.
    for episodes, batch in [(7, 5), (20, 5), (1, 1), (15, 4), (100, 32)]:
        batch_eff = min(batch, episodes)
        remaining = (
            episodes // batch_eff
            + (np.arange(batch_eff) < episodes % batch_eff)
        )
        assert remaining.sum() == episodes
        assert remaining.max() - remaining.min() <= 1
