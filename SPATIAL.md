# Indoor sensing experiment

## Run the benchmark

Install [the optional simulator dependencies](README.md#try-the-3d-environment).
Run these commands from the repository root. The benchmark and rendering work
without a display. Choose a new output folder to preserve the published run.

```sh
export PYTHONPATH=src
python -m argos_sensing.spatial.experiment --out results/my-run
python -m argos_sensing.spatial.render --out results/my-run
python -m pip install pytest
python -m pytest -q
```

The JSON contains the selected parameters, per-policy summaries and individual
trials. Rendering replays map 100 using the saved learned weights. The
reference run used Python 3.12, MuJoCo 4.1.0 and NumPy 2.5.5.

## What the agent knows

A holonomic cylinder travels on a flat floor inside a 12 × 6 m enclosure.
Two dividers have randomized door locations. Six spherical beacons vary in
height and horizontal position. The map, start pose, heading and goal are
known. The shared navigator follows door waypoints using estimated position.
The camera pans toward the nearest mapped beacon from that estimate, up to
0.7 radians per decision. The schedule chooses only whether to capture.

Each decision spans 25 physics steps of 10 ms. The commanded speed is capped
at 1 m/s. The trial ends on arrival within 0.38 m of the goal, after 88
decisions or at 17 m of travel. The evaluator alone checks true arrival.
An explicit zero velocity in Room.step allows stationary scans.

Horizontal acceleration comes from differences in interval velocity with
Gaussian noise and an episode bias. A position and velocity Kalman filter
runs independently along each horizontal axis with shared covariance. A
capture costs one of 14 credits even on a miss. Beacon centers must lie
within a 76° cone and the nearest visible surface must be within 5 m.
MuJoCo rays check occlusion. A detection supplies a known ID, ideal bearing
and noisy center range (4.5 cm standard deviation). The filter treats
projected range error as isotropic. Bias and this approximation can make
estimated uncertainty disagree with actual error.

The viewer renders dense RGB-like shading and range from ray intersections.
The benchmark uses sparse detections. It assumes perfect association,
fixed camera height and known orientation. It does not estimate six-axis
pose, process real camera images or implement a hardware IMU interface.

## Fair comparisons

Each map has separate random streams for layout, inertial noise and range
noise. Measurements are indexed by step and beacon. Skipping a capture cannot
shift future noise. All five schedules receive the same six observable fields.
Only the evaluator and simulator access true pose. Ground-truth arrival
contributes to the training score through the episode outcome.

- **Every step** spends credits immediately until exhausted.
- **Inertial only** never captures.
- **Fixed** tests intervals of 3, 5, 8 and 12 decisions.
- **Uncertainty** tests position standard deviations of 4, 8, 12 and 20 cm.
- **Learned** uses population search over a linear request rule with a bias,
  estimated uncertainty, pan error, remaining budget, time since correction and
  waypoint distance. Each generation evaluates ten candidates on four layouts
  and refits a Gaussian to the top three. Training uses seeds 0–15.

The score is success minus 0.02 per capture and 0.003 per decision plus
0.004 times total information gain. Gain is the log ratio of prior to
posterior position variance. It measures modeled uncertainty reduction.
Four learned finalists and the fixed and uncertainty settings are selected
on seeds 40–47. Parameters are then frozen for seeds 100–131.

Position RMSE is computed per episode using Euclidean error and averaged
across episodes. Recovery counts a return below 0.15 m after the first
error above 0.35 m. The JSON retains unrecovered cases. Success intervals
describe variation across maps for one fitted policy. They omit variation
across training runs.
