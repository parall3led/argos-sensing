# Building stress test

The [three-room benchmark](SPATIAL.md) gives the robot its heading, a still
scene and a camera that never lies. This one takes those away. It asks which
onboard abilities keep a robot on course as each kind of sensing fault is
switched on.

![A robot crosses a twelve-room building with every fault on, beside its camera view](results/building/building.gif)

**What the robot does with a result mattered more than when it asks for one.**
Without rejecting wrong matches, or without applying late results at the moment
of capture, arrivals fall from 97–99% to about 15%. Each fault alone costs the
full system at most 18 points. All five together leave it at 42%.

A follow-up, [Finding the way back](RECOVERY.md), explains most of those
failures and fixes many of them.

## The building

Each map has twelve rooms of 5 × 4.5 m. A random spanning tree of doors joins
them, plus two more doors so that some routes loop. Start and goal sit at
opposite ends of the door graph. Doors are 0.9 m wide and the robot is 0.4 m
across. Rooms hold up to three pieces of furniture, and cabinets are tall
enough to hide a beacon. Each room has between zero and three beacons on its
walls.

A run lasts at most 420 decisions of 0.25 s, with 30 captures. The robot stops
when it **believes** it is within 0.3 m of the goal. The evaluator counts an
arrival if the true distance is under 0.6 m. A run can therefore end in a
mistaken arrival, which the three-room benchmark cannot record.

## What the robot senses

| Sensor | Model |
|---|---|
| Wheels | 2% scale error (standard deviation, fixed per run) and 8 mm noise per decision. They count rotation, so slipping or pushing on a wall reads as distance |
| Gyro | 0.4°/s bias (standard deviation) that wanders by 0.01°/s per decision, plus 0.05° noise |
| Camera | 76° view, 6 m reach, 0.5° bearing noise. Range noise grows with the square of range, as stereo does: 7 cm at 5 m for a D455's 95 mm baseline and an assumed 0.1 px matching error |
| Blur | A beacon is missed more often when the camera turns during the exposure. Exposure is 8 ms in the light and up to 33 ms in the dark |
| Bumper and proximity | Contact, and the nearest person within 1.5 m |

The robot starts with the right pose and knows the floor plan, furniture and
beacon map. It is never told the lights, the floors, the people's routes or
its true pose. A test changes all of the truth mid-run and checks that its
next decision stays the same.

## The faults

| Condition | What changes |
|---|---|
| Dark rooms | Each room is dark with probability 0.5. Detections drop to under a third and ranges get noisier |
| People | Eight people walk between rooms, block the view and stand in doorways |
| Wrong matches | 20% of detections carry the ID of one of the three nearest other beacons |
| Late results | A capture's detections arrive one second later |
| Slippery floors | Each room is slippery with probability 0.5. The robot covers 80–95% of what its wheels report |
| All five at once | Everything above |

Every random stream is drawn before the run and belongs to one effect. A
different schedule, or another fault, cannot shift the noise.

## Onboard abilities

`spatial/tracker.py` is an extended Kalman filter over position, heading, gyro
bias and wheel scale. `spatial/pilot.py` decides where to drive, where to look
and when to capture. Seven abilities can be removed one at a time.

- **Outlier gate.** Drop a sighting that the claimed uncertainty cannot explain (99% chi-square).
- **Self-doubt.** When most of the last six sightings were dropped, blame the
  estimate and widen its uncertainty until the current image fits.
- **Rewinding.** Apply a late result at the moment of capture, then replay the odometry since.
- **Bias learning.** Estimate gyro bias and wheel scale. Without it both are assumed zero.
- **Wall-aware aim.** Point the camera where the floor plan says a capture
  should tell the most. Without it, point at the nearest mapped beacon.
- **Stop-and-look.** Before a doorway, stop if the chance of clipping it exceeds 10%.
- **Room memory.** Learn which rooms return detections and expect less from the others.

## Schedules and fair comparison

Fixed interval, uncertainty, expected information and learned schedules all
get every ability above. *Expected information* captures when the predicted
drop in log uncertainty passes a threshold. *Learned* is a linear rule over
seven onboard features, found by population search on maps 0–47. Settings are
chosen on maps 1000–1023 with all faults on, then frozen for maps 2000–2095.
The ablations use the schedule that tuned best.

## Results

![Arrival rates by fault, schedule and missing ability](results/building/stress.png)

Each cell is 96 held-out buildings. Intervals below are paired 95% bootstrap
intervals over maps. They are not corrected for the 77 comparisons in the
chart, and they do not cover variation from tuning again.

**Handling a result mattered more than timing the request.**

| Removed | Fault | Arrivals | Change, 95% interval |
|---|---|---:|---:|
| Outlier gate | Wrong matches | 97% → 16% | −89 to −73 points |
| Rewinding | Late results | 99% → 15% | −92 to −77 points |
| Bias learning | None | 99% → 68% | −41 to −22 points |
| Bias learning | Slippery floors | 81% → 26% | −66 to −44 points |
| Wall-aware aim | Slippery floors | 81% → 66% | −25 to −6 points |
| Wall-aware aim | People | 93% → 83% | −17 to −2 points |

The gate and rewinding showed no clear cost when their fault is absent. Fixed-interval
and expected-information schedules stayed within three points of each other
with no faults and under each fault alone.

The bias-learning rows were corrected in January 2027. Self-doubt used to widen
the wheel scale even when learning was off, which let the filter learn it
after all. The first version understated what bias learning is worth, most of all
on slippery floors (36% then, 26% now). No other number changed when the whole
benchmark ran again.

**Faults compound.** One at a time, the five faults cost the full system 0, 2,
5, 6 and 18 points. Those add up to 31. Together they cost 57, leaving 42%
arrivals. Of the 56 failures, 49 ran out of time and 7 stopped at the wrong
place.

**The filter knows when it is unsure, except on bad floors.** The truth lay
inside the claimed 95% ellipse on 97–99% of decisions without slipping, 84%
with slippery floors and 82% with everything on. Without bias learning it was
63% even with no faults.

**Three abilities showed no clear benefit.** Removing self-doubt,
stop-and-look or room memory gave intervals that include zero in every
column. The largest drops were 6 points for stop-and-look in dark rooms (−12
to 0) and 4 for self-doubt on slippery floors (−9 to 0).

**Tuning on 24 maps was not enough.** Fixed every 12 decisions reached
18 of 24 tuning buildings with everything on, the most of any schedule. On the
held-out buildings it reached 42%, behind the uncertainty schedule at 54% (+1
to +24 points) and expected information at 53% (0 to +23). The uncertainty
schedule was clearly worse than fixed with no faults, people, wrong matches or
slippery floors, by 6 to 20 points. More tuning maps are needed to rank
schedules this close.

## Does change-based pricing survive?

[Pricing a capture by what changed](SPATIAL.md#pricing-a-capture-by-what-changed)
assumed a known heading and a still scene. Here the last image is moved by an
estimated heading while people walk through the view. Frames are priced along
the path of a run without changing it, on 16 of the held-out buildings.

Share of a full frame to process per capture, motion price:

| Condition | Every decision | Every 2 | Every 4 | Every 8 |
|---|---:|---:|---:|---:|
| No faults | 0.32 | 0.47 | 0.64 | 0.85 |
| Dark rooms | 0.28 | 0.43 | 0.59 | 0.79 |
| People | 0.34 | 0.47 | 0.63 | 0.80 |
| Slippery floors | 0.31 | 0.45 | 0.63 | 0.84 |
| All five at once | 0.27 | 0.38 | 0.49 | 0.64 |

**The saving holds.** Capturing at every decision costs 0.32 of a frame here,
against 0.30 in the three-room map. People add 0.02 (paired 95% interval 0.01
to 0.03). Using the estimated pose instead of the true one added at most
0.022. The lower prices in the last row are not a benefit. A robot that is
stuck or waiting sees less change, and dim images have less contrast to
cross the deadband. Brightness in dark rooms follows the 33 ms exposure. The
image noise does not grow with it, which flatters the dark-room price.

## Limits

- The robot is a disc on a flat floor with an exact pan encoder and a perfect map.
  [When the map is out of date](UNMAPPED.md) takes the perfect map away.
- Beacons are spheres with known positions. No detector runs on the image. The
  chance of a detection is a formula of range, light and blur.
- Fault strengths are choices, not measurements. Only the stereo geometry
  comes from a real camera.
- People follow fixed routes, stop for the robot and never step aside.
- Navigation is one hand-written rule. With everything on, all 49 timeouts had
  spent every capture, and the robot was touching something in a quarter of
  their decisions. [Recovery](RECOVERY.md) addresses this.

## Run it

From the repository root, after [installing the simulator](README.md#try-it):

```sh
export PYTHONPATH=src
python -m argos_sensing.spatial.stress           # tune, then 96 held-out buildings
python -m argos_sensing.spatial.building_view    # price each capture
python -m argos_sensing.spatial.stress_plot      # chart and GIF
python -m argos_sensing.spatial.replay_web       # browser replay, with recovery
```

On two CPU cores the benchmark took 13 minutes and pricing about 10. Pass
`--out` to keep the published results.
