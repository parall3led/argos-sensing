# Curiosity Sensing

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

Keep the environment API independent of the training algorithm. A minimal Python implementation can use Gymnasium-style `reset` and `step` methods, NumPy for simulation, and a small PyTorch policy. Save experiment configuration, random seeds, checkpoints, and episode metrics so results can be reproduced. Add a browser replay later, with ground truth, estimate, uncertainty, and sensor events on a shared timeline.

## Growth path

1. **Controlled 2D trials** — noisy motion, landmarks, energy budget, fixed baselines, repeatable evaluation.
2. **Richer partial observability** — correlated noise, delayed readings, sensor dropout, changing conditions, and memory in the policy.
3. **Active calibration** — let the agent choose calibration actions and learn sensor health from consequences.
4. **Recorded data** — build an offline replay adapter for IMU and visual-inertial logs. Separate replay evaluation from live device control.
5. **Hardware experiments** — expose a narrow action interface for sensing cadence or safe motion choices on a robot, with a conventional estimator retained as a baseline and fallback.
6. **Generalization research** — train across many sensor profiles and environments, then test on held-out noise patterns and hardware.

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
src/curiosity_sensing/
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

Start with the environment and baselines before choosing a sophisticated RL method. A small PPO or recurrent PPO policy is enough to test the central idea. Keep algorithms replaceable so later work can compare model-based and model-free approaches.
