# Argos Sensing

A compact partially observed 2D navigation env built to study **when an agent
should spend its sensing budget**. Vectorized NumPy-only world, EKF belief
tracker, three interchangeable policies (two rule-based baselines + a
pure-NumPy REINFORCE), held-out evaluation across unseen noise profiles, and
a local matplotlib tuner for playing with the knobs live.

> Research direction and architecture are in [`PLAN.md`](./PLAN.md).
> The first working experiment and how to reproduce it are below.

![learning curves](results/runs/main/curves.png)

![replay](results/runs/main/replay.gif)

Full per-run findings with the three-policy comparison table:
**[`results/runs/main/REPORT.md`](results/runs/main/REPORT.md)**.

## What this is

- **Vectorized nav world** — B parallel worlds stepped in lockstep; agent,
  goal, K landmarks, per-world noise profile. True position is hidden; the
  policy only sees noisy odometry (+ optional landmark reads).
- **Compound action** — `(motion ∈ {N,E,S,W}, sense_bit)`. A finite sense
  budget caps how many times per episode the agent can spend a tick on a
  landmark observation.
- **EKF belief tracker** — small Kalman filter keeps a running estimate of
  position + covariance; its uncertainty is both an observation input and
  the trigger for the uncertainty-threshold baseline.
- **Three policies** share the same `act / observe / update` interface:
  - `fixed_rate` — senses every k steps (floor baseline).
  - `uncertainty_threshold` — senses when `trace(Σ)` exceeds a threshold
    (strong rule-based baseline using the EKF).
  - `reinforce` — pure-NumPy linear policy on `(motion, sense_bit)` with a
    moving-average baseline; updates every N steps.
- **Held-out evaluation** across five noise profiles the policy never trained
  on, with episode counts, success rate, mean senses used, and final
  distance — see `results/runs/main/eval.json` / the table in REPORT.md.
- **~300K env steps/sec on CPU** (batch 64, headline run). Every design
  choice is in service of the fast inner loop.

## Reinforcement-learning architecture

Even the two rule-based baselines use the same seam the learner plugs into:

```
env.observe()             →  obs (batch, obs_dim)
policy.act(obs)           →  (motion, sense_bit)  per world
env.step(motion, sense)   →  reward, auto-reset finished worlds
belief.predict / update   →  EKF correction when sense fired
policy.observe(..., r)    →  learner buffers reward
policy.update()           →  policy-gradient step (no-op for baselines)
```

- Reward is **progress toward goal** + terminal success bonus − per-sense cost
  − crash penalty. That's the simplest signal that trades information
  (sensing) against task cost (travel).
- Adding a new RL algorithm (actor-critic, PPO, etc.) is a new `BasePolicy`
  subclass; the env and belief tracker do not change.

## Reproducing the headline run

```bash
cd ~/argos-sensing

# Learned-sensing REINFORCE (headline above)
PYTHONPATH=src python3 -m argos_sensing.train \
    --policy reinforce --steps 6000 --batch 64 --run-id main

# Two rule-based baselines, same seed, for the eval table
PYTHONPATH=src python3 -m argos_sensing.train \
    --policy fixed_rate --steps 6000 --batch 64 --run-id baseline_fixed
PYTHONPATH=src python3 -m argos_sensing.train \
    --policy uncertainty_threshold --steps 6000 --batch 64 --run-id baseline_uncthresh

# Held-out evaluation across five unseen noise profiles
PYTHONPATH=src python3 -m argos_sensing.evaluate \
    --run-dir results/runs/main --episodes 100 --seed 42

# Figures + report
PYTHONPATH=src python3 -m argos_sensing.visualize results/runs/main
PYTHONPATH=src python3 -m argos_sensing.replay    results/runs/main
PYTHONPATH=src python3 -m argos_sensing.report    results/runs/main
PYTHONPATH=src python3 -m argos_sensing.learnings results/runs/main
```

## Interactive tuner (local GUI)

```bash
PYTHONPATH=src python3 -m argos_sensing.gui
```

Opens a matplotlib window with:

- Live world render: agent, goal, landmarks, belief ellipse, star when a
  sense fires.
- Rolling episode-return plot.
- Sliders for `odom std`, `landmark std`, `sense budget`, `sense cost`.
- Policy selector (fixed-rate / uncertainty-threshold / REINFORCE checkpoint).
- Pause / Resume / Reset.

Needs an interactive matplotlib backend (TkAgg or similar). GitHub only
renders the baked `replay.gif`; the tuner is for local play.

## Artifacts written per run

Written to `results/runs/<run_id>/`:

| File | Contents |
|---|---|
| `metrics.csv` | per-snapshot time series: mean error, belief error, sensing rate, success rate, return, steps/sec |
| `events.jsonl` | one line per episode end with success, final distance, senses used, return |
| `replay.npz` | sampled worlds + beliefs for the replay GIF |
| `policy.npz` | REINFORCE checkpoint (reusable in evaluate/GUI) |
| `curves.png` | 4-panel summary: return, success, sensing rate, belief error |
| `replay.gif` | animated world, path, belief ellipse, sense events |
| `eval.json` / `eval.csv` | held-out five-profile comparison table |
| `REPORT.md` | self-contained findings report (embeds figures) |
| `config.json` | full config dump for reproducibility |

Plus `results/learnings.md` is appended at every run — durable cross-run log
with the auto-analyzer's flagged events (divergence, high sensing without
success, etc.).

## What the headline run shows

A short 6000-step run is enough to show the three-way shape of the problem,
even though it is **not enough for REINFORCE to converge**:

- The two rule-based baselines solve 72–95% of episodes depending on noise
  profile, using 2–19 senses per episode — the `uncertainty_threshold`
  baseline uses roughly ⅓ the senses of `fixed_rate` on easy profiles and
  catches up on hard ones.
- REINFORCE at 6000 steps sits near a 1% success rate — the policy finds
  that sensing is "safe" and spends most of its budget rather than
  committing to directional motion. This is the standard
  reward-shaping-vs-exploration failure for tiny linear policies on this
  class of problem; see REPORT.md for the full honest breakdown.
- Longer training + a lower sense cost (so the entropy bonus does not pin
  sense-prob high) are the top two experiments the plan calls for next.

This is a legitimate result to publish: the baselines provide an honest
floor, and the comparison table makes it clear exactly where the learner
has to catch up.

## Design choices that matter

- `env.py` stores all B worlds as parallel NumPy arrays with an `alive`
  mask. No per-agent Python objects in the hot loop.
- `belief.py` implements a dense 2×2 EKF that updates in batch across all B
  worlds — the covariance trace is the single scalar feeding both the
  `uncertainty_threshold` baseline and the `reinforce` observation vector.
- The hot loop does one `einsum` for policy forward across all live worlds.
- Snapshots are sparse (every 200 steps). Events are dense (one per episode
  end) and written as JSONL so an analyzer can stream them.
- Rendering is strictly out of the training path — `replay.npz` is a
  downsampled trajectory recorded during the final slice, and `replay.gif`
  is built from it offline.

## Next experiments (from the plan)

1. **Longer runs, lower sense cost.** Give REINFORCE the budget to escape
   the sense-everything local optimum.
2. **Belief-aware observation.** Add `trace(Σ)` + `logdet(Σ)` as explicit
   policy inputs (currently indirect through position-error estimate).
3. **Correlated noise + drift.** Match the second milestone in PLAN.md;
   reintroduce recurrence only if memory tests show it is needed.
4. **Active calibration.** Let the agent spend sense budget on calibration
   actions and learn sensor health.
5. **Offline replay adapter.** Swap the simulated world for logged
   IMU/vision data; held-out profiles become held-out sessions.

## Layout

```
src/argos_sensing/
  env.py          vectorized 2D nav world; reward; auto-reset
  sensors.py      landmark observation model (noise + bias) + EKF update step
  belief.py       EKF belief tracker (batched)
  policies.py     BasePolicy + FixedRate + UncertaintyThreshold + REINFORCE
  events.py       JSONL event sink + summary
  learnings.py    analyzer + markdown log writers
  train.py        CLI: batched rollout, CSV/JSONL logging, checkpoint
  evaluate.py     CLI: held-out noise-profile comparison table
  visualize.py    CLI: curves PNG
  replay.py       CLI: animated world + belief ellipse GIF
  report.py       CLI: self-contained REPORT.md with embedded figures
  gui.py          CLI: live interactive tuner (matplotlib widgets)
configs/
  default.yaml    reference config (dataclass defaults are source of truth)
results/
  learnings.md    durable append-only cross-run log
  runs/<run_id>/  per-run artifacts
tests/
  test_env.py     smoke tests
```
