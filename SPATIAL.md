# Three-room benchmark

This is the three-room map, with known heading and a still scene. The
[building stress test](BUILDING.md) removes both assumptions.

## Results

### Schedules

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

![Camera aiming comparison across 64 maps showing more detections and similar position error](results/gaze/comparison.png)

**Learned aiming found beacons on six more captures.** Tracking accuracy
was nearly identical.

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
[How the price works](#pricing-a-capture-by-what-changed). Reproduce
with `PYTHONPATH=src python -m argos_sensing.spatial.compute` (about seven
minutes) and `python -m argos_sensing.spatial.compute_plot`.

## Run the benchmark

Install [the optional simulator dependencies](README.md#try-it).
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
shift future noise. The original five schedules receive the same six observable fields.
The view-change schedule also receives the position estimate, pan and map.
Only the evaluator and simulator access true pose. Ground-truth arrival
contributes to the training score through the episode outcome.

- **Every step** spends credits immediately until exhausted.
- **Inertial only** never captures.
- **Fixed** tests intervals of 3, 5, 8 and 12 decisions.
- **Uncertainty** tests position standard deviations of 4, 8, 12 and 20 cm.
- **View change** captures once the mapped beacons within 5 m should have
  moved a set share of the field of view since the last capture, judged from
  the position estimate, the commanded pan and the map. It tests 0.1 to 2
  fields of view.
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

## Pricing a capture by what changed

`spatial/change.py` gives each capture a compute cost between 0 and 1: the
share of image tiles that must be reprocessed. The benchmark above records
these costs without using them. `spatial/compute.py` spends them.

**The image.** At each capture the simulator renders a 160 × 96 grey image
and a range image from the true pose. Noise is added per map and step, so
skipping a capture cannot shift it. Frame-to-frame differences are zero on 49%
of pixels and at most one level on 91%, with a 99.9th percentile of 26 levels.
A RealSense D455 infrared recording measured 47%, 85% and 28. Range noise is
4.5 cm.

**Three prices.**

- **Flat.** One frame per capture.
- **Deadband.** Each pixel keeps a reference that moves to the new value only
  when it differs by more than 8 grey levels. The reference therefore stays
  within 8 levels of the last frame. An 8 × 8 tile is charged when at least
  3 of its pixels moved. Requiring 3 keeps lone noise impulses from marking a
  third of the tiles in a still scene.
- **Motion.** The reference is first reprojected into the new view, using the
  range image from the last capture and the change in the **estimated**
  position and commanded pan. Tiles are charged where that prediction is
  missing or off by more than the deadband. A pixel agrees if it lies within
  the deadband of the predicted values in its 3 × 3 neighbourhood, which
  allows for one pixel of misalignment at edges. Estimate error, occlusion
  and shading that changes with range all show up as cost.

The first capture of a run always costs a full frame. Exact reuse (a deadband
of zero) is recorded as `compute_exact`. With noise it equals the capture count.

| Camera move between two captures | Exact | Deadband | Motion |
|---|---:|---:|---:|
| None | 1.00 | 0.01 | 0.00 |
| Pan 0.05 rad | 1.00 | 0.47 | 0.08 |
| Pan 0.7 rad | 1.00 | 0.92 | 0.58 |
| 0.25 m forward | 1.00 | 0.50 | 0.03 |
| 0.25 m forward, estimate off by 0.1 m | 1.00 | 0.50 | 0.11 |
| 0.25 m sideways | 1.00 | 0.33 | 0.07 |

**The compute budget.** `rollout(..., budget=(pricing, 14))` replaces the 14
capture credits with 14 full-frame equivalents. A capture is allowed while
the amount spent is below the budget, so a run can exceed it by less than one
frame. Under the flat price this is the original benchmark. Fixed, uncertainty
and view-change schedules are tuned on maps 40–47 for each price (every map
reached, then lowest mean RMSE) and frozen for maps 100–131. The learned
rule is searched again for each price with the benchmark's population
search (maps 0–15, finalists on 40–47), scored as success minus RMSE in
metres. Its "remaining budget" input becomes whole frames of compute left.

**Image alignment.** `rollout(..., align=temperature)` uses the same
reprojection to correct the position estimate at each capture, before the
beacon update. The drift since the last capture has variance q, the growth in
position variance since then. A 5 × 5 grid of position offsets out to two
standard deviations of that drift is scored by the mean absolute difference
(capped at 40 levels) between the reprojected last image and the new one.
Each offset is weighted by exp(−score ÷ temperature) times the drift prior.
The weighted mean and variance go into the filter as one position update.
A view with nothing to line up on leaves the estimate alone. Alignment is
skipped when under half of the new view was visible in the last one. It
measures motion since the last capture, so the variance never drops below
its value at that capture. The temperature (0.1) was chosen on maps 40–47.

| Schedule, 14-frame motion budget | RMSE | With alignment | Paired 95% interval |
|---|---:|---:|---:|
| Every step | 3.0 cm | 2.5 cm | −0.7 to −0.4 cm |
| Every 2 steps | 3.8 cm | 3.1 cm | −0.8 to −0.5 cm |
| Every 5 steps | 6.4 cm | 5.9 cm | −0.9 to −0.05 cm |
| Every 12 steps | 13.2 cm | 13.5 cm | −0.4 to +1.1 cm |
| Uncertainty, 2 cm | 2.9 cm | 2.4 cm | −0.6 to −0.4 cm |

Every row reached the goal on all 32 maps. Squared error stayed below the
filter's claimed variance on average (0.46 of it, against 0.53 without
alignment, on maps 100–107). The 25 reprojections per capture are not
charged to the compute budget. Without the overlap rule, alignment made
captures 12 steps apart worse (9.8 cm to 15–22 cm on maps 40–47). Reproduce
with `python -m argos_sensing.spatial.alignment`.

**Limits.** The cost is a count of changed tiles. No detector or tracker runs
on the image, and the benchmark's corrections still come from the sparse
beacon detections. The scene is flat-shaded geometry with no texture, motion
blur, exposure change or moving objects. Reprojection assumes a range image
with every capture, a known camera height and a known pan. The 3-pixel rule
and the one-pixel edge allowance are choices, and both lower the price.
Charging a tile for a single moved pixel (`--min-pixels 1`) raises the
motion price of capturing every step from 12.1 to 18.5 frames on maps
100–115, which no longer fits in 14 frames. The best schedule under that
price reaches 3.2 cm with 28.7 captures, against 2.9 cm with 37.2.
The interval reported covers variation across maps for one tuned setting.
