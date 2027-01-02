# 2D navigation

This is where Argos started: a fast NumPy world for asking when a sensor
reading is worth its cost. The [3D simulators](README.md) grew out of it.

A compact partially observed 2D navigation env built to study **when an agent
should spend its sensing budget**. Vectorized NumPy-only world, EKF belief
tracker, three interchangeable policies (two rule-based baselines + a
pure-NumPy REINFORCE), held-out evaluation across unseen noise profiles, and
a local matplotlib tuner for playing with the knobs live.

![Success and sensing requests across five noise profiles](results/runs/comparison/comparison.png)

## When does sensing help?

With the highest odometry and landmark noise, the fixed-rate controller
reached the goal **100 times in 100 trials**, averaging 7.04 requests.
The same motion rule with sensing disabled succeeded 56 times. On the
quietest profile, uncertainty-triggered sensing needed only 2.07 requests
on average to match fixed-rate success at 6.47 requests.

![Navigation replay showing the true path and estimated position](results/runs/comparison/replay.gif)

The replay shows a sample from the learned controller. Orange tracks the
agent and dashed blue tracks its belief. REINFORCE succeeded once in 100
episodes on each profile after 6,000 training steps. Each policy received
the same episode quota per world so fast successes cannot displace timeouts.

[Evaluation table](results/runs/comparison/eval.csv)

## Follow-up experiments

The [original headline run](results/runs/main/REPORT.md) and the comparison
above are historical results. The follow-ups use relative landmark readings,
corrected terminal credit and balanced evaluation cohorts.

- [REINFORCE repair](results/runs/reinforce_fix/REPORT.md) raised easy
  success from 1.30% to **97.01%** in matched trials. Both rules reached
  100%. The threshold rule requested 2.04 readings per episode versus 9.23
  for the learner.
- [Covariance inputs](results/runs/belief_inputs/REPORT.md) compared
  masked inputs, existing trace and square-root features, and trace with
  log-determinant. Logdet reached 96.74% with no consistent gain.

Reproduce both sweeps in a fresh directory with
`PYTHONPATH=src python3 -m argos_sensing.sprint --out /tmp/argos-sweep`.
See [HARDWARE.md](HARDWARE.md) for the proposed D455 replay and ground trials.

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
  distance — see `results/runs/comparison/eval.json`.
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

## Running the current defaults

From the repository root:

```bash
# New training run with tuned parameters
PYTHONPATH=src python3 -m argos_sensing.train \
    --policy reinforce --steps 6000 --batch 64 --run-id local_trial

# Evaluate all four conditions, then draw the figures and write the report
PYTHONPATH=src python3 -m argos_sensing.evaluate --run-dir results/runs/local_trial --episodes 100 --seed 42
PYTHONPATH=src python3 -m argos_sensing.comparison results/runs/local_trial
PYTHONPATH=src python3 -m argos_sensing.visualize results/runs/local_trial
PYTHONPATH=src python3 -m argos_sensing.replay results/runs/local_trial
PYTHONPATH=src python3 -m argos_sensing.report results/runs/local_trial
```

## Interactive tuner (local GUI)

```bash
PYTHONPATH=src python3 -m argos_sensing.gui
```

Opens a matplotlib window with:

- Live world render: agent, goal, landmarks, belief ellipse, star when a
  sense fires.
- Rolling success and sensing rates over the last 400 episodes.
- Sliders for odometry noise, sensor noise, bias and drop probability, sensing
  budget and the uncertainty threshold. Noise sliders apply from the next episode.
- Policy selector (fixed-rate / uncertainty-threshold).
- Pause / Resume / Reset, also on `space` and `r`.

Needs an interactive matplotlib backend (TkAgg or similar). GitHub only
renders the baked `replay.gif`; the tuner is for local play.

## Artifacts written per run

Written to `results/runs/<run_id>/`, each by the command named:

| File | Command | Contents |
|---|---|---|
| `metrics.csv` | `train` | per-snapshot time series: mean error, belief error, sensing rate, success rate, return, steps/sec |
| `events.jsonl` | `train` | one line per episode end with success, final distance, senses used, return |
| `replay.npz` | `train` | sampled worlds + beliefs for the replay GIF |
| `policy.npz` | `train` | REINFORCE checkpoint (reusable in `evaluate`) |
| `config.json` | `train` | full config dump for reproducibility |
| `eval.json` / `eval.csv` | `evaluate` | held-out five-profile comparison table |
| `comparison.png` | `comparison` | success and readings used, by policy and profile |
| `curves.png` | `visualize` | 4-panel summary: return, success, sensing rate, belief error |
| `replay.gif` | `replay` | animated world, path, belief ellipse, sense events |
| `observations.md` | `report` | events the auto-analyzer flagged (divergence, budget exhausted, etc.) |
| `REPORT.md` | `report` | self-contained findings report (embeds figures) |

`results/learnings.md` is the log across runs. It is written by hand.

## Design choices that matter

- `env.py` stores all B worlds as parallel NumPy arrays with an `alive`
  mask. No per-agent Python objects in the hot loop.
- `belief.py` implements a dense 2×2 EKF that updates in batch across all B
  worlds. Threshold uses trace. The default learner also sees its square-root
  transform. The sweep can substitute log-determinant or mask both slots.
- Snapshots are sparse (every 200 steps). Events are dense (one per episode
  end) and written as JSONL so an analyzer can stream them.
- Rendering is strictly out of the training path — `replay.npz` is a
  downsampled trajectory recorded during the final slice, and `replay.gif`
  is built from it offline.

## Next experiments (from the plan)

1. **Sensing efficiency.** Compare at matched request counts and varied goal directions.
2. **Anisotropic uncertainty.** Test whether logdet helps when trace alone cannot determine it.
3. **Correlated noise + drift.** Match the second milestone in PLAN.md;
   reintroduce recurrence only if memory tests show it is needed.
4. **Active calibration.** Let the agent spend sense budget on calibration
   actions and learn sensor health.
5. **Offline replay adapter.** Swap the simulated world for logged
   IMU/vision data; held-out profiles become held-out sessions.

## Layout

```
src/argos_sensing/
  env.py          vectorized 2D nav world; landmark readings; reward; auto-reset
  belief.py       EKF belief tracker (batched)
  policies.py     BasePolicy + FixedRate + UncertaintyThreshold + REINFORCE
  events.py       JSONL event sink + summary
  learnings.py    auto-analyzer, run by report.py
  train.py        CLI: batched rollout, CSV/JSONL logging, checkpoint
  evaluate.py     CLI: held-out noise-profile comparison table
  visualize.py    CLI: curves PNG
  replay.py       CLI: animated world + belief ellipse GIF
  report.py       CLI: self-contained REPORT.md with embedded figures
  gui.py          CLI: live interactive tuner (matplotlib widgets)
configs/
  default.yaml    reference config (dataclass defaults are source of truth)
results/
  learnings.md    cross-run log, written by hand
  runs/<run_id>/  per-run artifacts
tests/
  test_env.py, test_fairness.py, test_comparison.py, test_terminal_reward.py, test_windows.py
```
