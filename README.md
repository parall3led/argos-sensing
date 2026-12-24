# Argos Sensing

When is a camera image worth the cost? Argos compares sensing schedules in
**3D indoor MuJoCo simulators** and a [2D NumPy baseline](#2d-navigation).

![A robot crosses a twelve-room building with dark rooms, people and slippery floors, beside its camera view](results/building/building.gif)

### What happens when sensing goes wrong?

The three-room benchmark below stopped separating its best schedules: three of
them reach every goal. The [building stress test](BUILDING.md) is harder. The
robot must estimate its own heading across twelve furnished rooms while
lights fail, people block the view, floors slip, beacons are misidentified
and camera results arrive a second late.

![Arrival rates over 96 unseen buildings by fault, schedule and missing ability](results/building/stress.png)

**What the robot does with a result mattered more than when it asks for one.**
Without the outlier gate, wrong matches cut arrivals from 97% to 16%. Without
applying late results at the moment of capture, a one-second delay cut them
from 99% to 15%. Each fault alone cost the full system at most 18 points. All
five together left it at 42%.

### Can it find its way back?

![The same building before and after recovery, with every fault on](results/building/recovery.gif)

Most failed runs got lost with about 20 of 30 captures left, then spent them
learning almost nothing. [Recovery](RECOVERY.md) tracks many places the robot
might be and uses walls as a sensor: a bump rules out open floor, and driving
on freely rules out having crossed a wall. On 192 fresh buildings with every
fault on, **arrivals rose from 51% to 87%** (paired 95% interval +29 to +44
points).

With recovery on, capturing only when it should tell the robot enough reached
89% of goals with 15 captures. A fixed interval of 12 decisions reached 87%
with 26. Saving captures for when the robot is lost did not help.

Scrub through runs by opening `results/building/replay.html` in a browser.
[Stress test design and limits](BUILDING.md) ·
[Recovery, with what did not work](RECOVERY.md).

### The three-room benchmark

![Camera aiming comparison across 64 maps showing more detections and similar position error](results/gaze/comparison.png)

**Learned aiming found beacons on six more captures.** Tracking accuracy
was nearly identical. [See the paired trials](#does-learning-where-to-look-help).

![Map 100 with true and estimated paths alongside the simulated camera](results/spatial/indoor.gif)

The robot crosses three rooms on inertial estimates. A paid capture can
correct drift when a mapped beacon is visible. The white lines indicate the
camera's field of view. The preview is for observers only.

![Goal success, camera use and position error across 32 unseen layouts](results/spatial/comparison.png)

On these 32 layouts, fixed, uncertainty-triggered and learned sensing each
reached the goal 32 times. The learned schedule averaged **1.16 captures**
versus **2.13** for the uncertainty trigger. Its mean position RMSE was
**0.218 m** versus **0.128 m**. Choose the metric that matters for the task.
A perfect sample score has a 95% Wilson interval of roughly 89–100%.

### Does learning where to look help?

We held capture timing fixed at every 12 steps and changed only the camera
target. We searched 16 linear scoring rules on maps 0–7, then froze the
best rule and compared it with aiming at the nearest mapped beacon. The
rule uses estimated range, required rotation and predicted beacon coverage.
It cannot see the true pose or which beacons are behind walls.

| Camera target | Arrivals on maps 200–263 | Captures with detections | Mean position RMSE |
|---|---:|---:|---:|
| Nearest beacon | 64/64 | 200/256 | 13.39 cm |
| Learned score | 64/64 | 206/256 | 13.40 cm |

Six additional detections produced no clear tracking benefit. The paired
95% bootstrap interval for the change in mean error spans −1.19 to +1.22 cm.
This interval covers map variation for one fitted rule. Run
`PYTHONPATH=src python -m argos_sensing.spatial.gaze` after setup to reproduce
the [paired results](results/gaze/scores.json).

Regenerate the chart with `PYTHONPATH=src python -m argos_sensing.spatial.gaze_plot`.

### What should a capture cost?

Every result above charges one credit per capture. A pipeline that carries
change between frames does work in proportion to what moved, so a second
look at nearly the same view is cheap. We priced each capture by the share
of the image that has to be reprocessed and gave every schedule the same
14 frames of compute.

![Position error against compute for three capture prices](results/compute/frontier.png)

| Capture price | Best schedule in 14 frames | Captures | Mean position RMSE |
|---|---|---:|---:|
| One frame per capture | Uncertainty, 4 cm | 14.0 | 4.7 cm |
| Changed tiles only | Learned | 20.1 | 3.8 cm |
| Changed tiles, last view moved by the inertial estimate | Uncertainty, 2 cm | 37.2 | 2.9 cm |

**The same compute bought 2.7 times as many captures and 1.8 cm less error**
on maps 100–131 (paired 95% bootstrap interval −2.4 to −1.3 cm). All three
rows reached the goal on all 32 maps. Capturing every step cost 12.4 frames
for 41.3 captures. At 12 steps apart a capture costs nearly a full frame
under every price, because the view has moved on.

The gain holds under a stricter price. Charging a tile for a single moved
pixel leaves 28.7 captures and 3.2 cm, still 1.5 cm below the flat price
(−2.1 to −1.0 cm). There the learned schedule was the best of the four, at
3.2 cm against 3.8 cm for the best fixed interval. Under the default price
it matched capturing every step.

The reprojection that prices a capture can also correct the estimate.
Lining the last image up with the new one before the beacon update took the
best schedule from 2.9 cm to 2.4 cm in the same 14 frames (−0.6 to −0.4 cm).
It helps only when captures are close together: at every 5 steps the gain
is 0.5 cm, and at every 12 there is none, because the two views share too
little. The search itself is not charged to the budget.

Two things did not work. Exact reuse saves nothing: with sensor noise every
tile differs, so its cost equals the flat price. A schedule that captures
when the mapped beacons should have moved across the image was no better
than a fixed interval at equal compute, and worse under the flat price.

The price is a model. It counts 8 × 8 tiles of a 160 × 96 simulated image
that leave an 8-level deadband, with noise matched to a RealSense D455
infrared recording. No perception pipeline runs on the pixels, and the size
of the gain depends on how strictly a tile counts as changed
([strict run](results/compute/strict/compute.json)).
[How the price works](SPATIAL.md#pricing-a-capture-by-what-changed). Reproduce
with `PYTHONPATH=src python -m argos_sensing.spatial.compute` (about seven
minutes) and `python -m argos_sensing.spatial.compute_plot`.

### Try the 3D environment

From the repository root, using Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spatial.txt
PYTHONPATH=src python -m argos_sensing.spatial.viewer
```

Drive with **W/S**, strafe with **A/D**, pan with the **arrow keys** and
spend a capture with **Space**. **V** toggles the range image. **R** resets,
**N** changes maps and **Q** exits. The interactive viewer allows free
previews, so manual runs are excluded from the benchmark.

[Three-room design and reproduction](SPATIAL.md) · [All 160 trials](results/spatial/experiment.json) · [Building stress test](BUILDING.md)

## 2D navigation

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

[Evaluation table](results/runs/comparison/eval.csv) · [Research plan](PLAN.md)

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

```bash
cd ~/argos-sensing

# New training run with tuned parameters
PYTHONPATH=src python3 -m argos_sensing.train \
    --policy reinforce --steps 6000 --batch 64 --run-id local_trial

# Evaluate all four conditions and regenerate the figures
PYTHONPATH=src python3 -m argos_sensing.evaluate --run-dir results/runs/local_trial --episodes 100 --seed 42
PYTHONPATH=src python3 -m argos_sensing.comparison results/runs/local_trial
PYTHONPATH=src python3 -m argos_sensing.replay results/runs/local_trial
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
