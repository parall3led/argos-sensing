# Argos Sensing Report — main

- Policy: `reinforce`
- Seed: `0`
- Steps: 6000 · Batch: 64
- Arena: 20.0×20.0  ·  landmarks: 4  ·  sense budget: 20

## Headline numbers

| Metric | Value |
|---|---|
| Episodes completed | 4800 |
| Mean episode return (rolling, final) | -8.376 |
| Mean episode return (all) | -8.783 |
| Success rate (rolling, final) | 0.008 |
| Success rate (all) | 0.005 |
| Mean senses per episode (all) | 19.06 / 20 |
| Mean sensing rate per step (final) | 0.235 |
| Mean true distance to goal (final) | 17.704 |
| Env steps/sec (final snapshot) | 294412 |

## Held-out evaluation (three-policy comparison)

Noise profiles are `(odom_std, landmark_std, bias_scale)` and are not encountered during training in this exact form.

| Policy | Profile | Mean return | Success | Senses/ep | Final dist |
|---|---|---:|---:|---:|---:|
| fixed_rate | (0.20, 0.30, 1.00) | 10.50 | 0.94 | 7.52 | 1.29 |
| fixed_rate | (0.35, 0.50, 2.00) | 8.25 | 0.79 | 10.31 | 2.06 |
| fixed_rate | (0.60, 0.80, 2.00) | 4.55 | 0.72 | 12.27 | 3.34 |
| fixed_rate | (0.35, 0.50, 4.00) | 5.48 | 0.70 | 12.01 | 2.80 |
| fixed_rate | (0.75, 1.20, 3.00) | -0.84 | 0.58 | 13.54 | 4.32 |
| uncertainty_threshold | (0.20, 0.30, 1.00) | 10.88 | 0.95 | 2.24 | 1.27 |
| uncertainty_threshold | (0.35, 0.50, 2.00) | 8.39 | 0.83 | 7.27 | 1.98 |
| uncertainty_threshold | (0.60, 0.80, 2.00) | 3.65 | 0.60 | 17.32 | 3.82 |
| uncertainty_threshold | (0.35, 0.50, 4.00) | 7.20 | 0.77 | 7.99 | 2.20 |
| uncertainty_threshold | (0.75, 1.20, 3.00) | 0.09 | 0.60 | 19.35 | 4.00 |
| reinforce | (0.20, 0.30, 1.00) | -8.01 | 0.02 | 18.73 | 14.54 |
| reinforce | (0.35, 0.50, 2.00) | -8.01 | 0.02 | 18.73 | 14.53 |
| reinforce | (0.60, 0.80, 2.00) | -8.06 | 0.01 | 18.75 | 14.45 |
| reinforce | (0.35, 0.50, 4.00) | -8.09 | 0.01 | 18.75 | 14.52 |
| reinforce | (0.75, 1.20, 3.00) | -8.02 | 0.01 | 18.76 | 14.45 |

## Figures

![learning curves](./curves.png)

![replay](./replay.gif)

## Auto-analyzer notes

_(no observations)_

## Interpreting these numbers

The `reinforce` policy did not learn a competent nav strategy (1% success). Likely causes: lr too small, entropy bonus pinning the sense prob high, or distance shaping too weak relative to crash penalty.

At the end of training the policy spends roughly 0.23 of its step budget on sensing — the sign of a nontrivial tradeoff between cost (per-sense) and information gain (EKF correction).

The three-policy evaluation table (above) shows whether learned sensing beats fixed-rate / uncertainty-threshold baselines on held-out sensor profiles. Expect REINFORCE to do best on profiles close to the training distribution and lose to the uncertainty-threshold baseline on extreme out-of-distribution noise, where a model-based rule generalizes better than a learned reflex.

