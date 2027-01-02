# Argos Sensing

## Big question

Can an agent learn when to trust its sensors, when to gather another measurement, and when its uncertainty makes action too risky?

This project starts as a compact partially observed navigation problem. Its long-term direction is an adaptive perception and state-estimation system that can move from toy simulations to recorded sensor streams and, eventually, constrained robotics hardware.

## First experiment

Build a 2D world with a moving agent, landmarks, and a hidden true position. Give the agent noisy odometry and optional landmark observations. Let it choose both a movement action and whether to spend a limited sensing budget on an observation. Change sensor noise, drop observations, and introduce occasional bias.

Compare a learned sensing policy with fixed-rate sensing and a simple uncertainty-threshold policy. Record trajectory error, sensing cost, task completion, and calibration of confidence. The first milestone is a reproducible simulation and a plot showing when adaptive sensing helps and when it fails.

## Architecture

```text
World and sensor models
          ↓
Observation and belief state
          ↓
Policy chooses motion and sensing
          ↓
Transition, cost, and diagnostics
          ↓
Training loop ──→ evaluation suite ──→ replay and plots
```

Throughput is a primary design constraint because learning needs many repeated trials. Keep the environment API independent of the learning algorithm and implement the first 2D dynamics as batched NumPy arrays. Keep rendering and detailed logs out of the training path. Run many independent worlds per process, use small policies, and record compact metrics at intervals. Save seeds and checkpoints so a run can resume. Add a browser replay as a separate reader of saved episodes.

```text
Vectorized worlds → batched observations → policy inference
        ↑                                      ↓
        └──── batched transitions and rewards ← actions
                           ↓
                 rollout buffer / learner
                           ↓
             checkpoint + compact metrics
                           ↓
               held-out evaluation + replay
```

Start with a simple batched actor-critic and PPO as a practical baseline. Before tuning the algorithm, measure environment steps per second and policy updates per second. If actions are discrete and the state is compact, compare a contextual or tabular bandit for sensing decisions, or a model-based planner using the known simulator. These can establish whether deep RL is buying anything. Introduce recurrence only when tests show that observations need memory. Keep high-fidelity sensor models as optional slower evaluation tiers, not part of every early training episode.

## Growth path

1. **Controlled 2D trials** — noisy motion, landmarks, energy budget, fixed baselines, repeatable evaluation.
2. **Richer partial observability** — correlated noise, delayed readings, sensor dropout, changing conditions, and memory in the policy.
3. **Active calibration** — let the agent choose calibration actions and learn sensor health from consequences.
4. **Recorded data** — build an offline replay adapter for IMU and visual-inertial logs. Separate replay evaluation from live device control.
5. **Hardware experiments** — expose a narrow action interface for sensing cadence or safe motion choices on a robot, with a conventional estimator retained as a baseline and fallback.
6. **Generalization research** — train across many sensor profiles and environments, then test on held-out noise patterns and hardware.

**Where this stands (December 2026).** Stage 1 is done in 2D and in the
[three-room 3D map](SPATIAL.md). Stage 2 has delayed readings, missed
detections and changing conditions in the [building stress test](BUILDING.md).
Policies still have no learned memory. Stage 3 has started: the filter learns
gyro bias, wheel scale and when to distrust itself, and
[recovery](RECOVERY.md) uses walls as a sensor, and the robot
[corrects its own map](UNMAPPED.md) when it touches furniture that is not on it.
No calibration actions exist yet. Stages 4 to 6 have not started. The browser replay planned above is
`results/building/replay.html`.

At every stage preserve a fast inner loop. Use a cheap training model, periodic richer evaluation, and held-out scenarios. Profile before parallelizing further. Add vectorized native code or a compiled simulator only if profiling shows simulation dominates policy learning.

## Research questions

- Does the policy learn useful sensing schedules, or exploit quirks in the simulator?
- Which observations are valuable because they reduce uncertainty, and which because they change the next decision?
- How much memory is needed to detect a persistent sensor fault?
- Does training across varied sensor models transfer to an unseen physical sensor?
- Can the agent report uncertainty that predicts its own future error?

## Evaluation principles

Use fixed-rate and uncertainty-triggered policies as baselines. Measure error and resource use together, report distributions across seeds, and reserve sensor conditions for held-out tests. Keep simulation truth available to evaluation, never as a policy input. Treat real-world transfer as a separate milestone with explicit safety limits.

## Suggested repository shape

```text
src/argos_sensing/
  env.py
  sensors.py
  belief.py
  policies.py
  train.py
  evaluate.py
  replay.py
configs/
tests/
results/
```

Track environment steps per second, time to a target score, and evaluation score per unit wall time. Save periodic checkpoints and allow training to resume. Start with a simple baseline and batched PPO. Favor a simpler method when it reaches the same result faster. Keep algorithms replaceable so later work can compare model-based and model-free approaches.
