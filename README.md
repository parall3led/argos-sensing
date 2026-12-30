# Argos Sensing

![A small robot crosses a dark building seen from above, surrounded by a cloud of orange dots, and reaches a green ring](docs/lost-robot.webp)

*The second half of the recovery run below, drawn in 3D. Orange dots are the robot's 1,200 guesses at where it is,
the white light is where its camera points, and the green ring is the goal. Everything here is simulated.*

**When is a camera image worth its cost, and what should a robot do when its
sensors let it down?** Argos is a set of simulators for answering that with
measurements.

![The same building twice. Without recovery the robot gets stuck at a doorway. With recovery it reaches the goal.](results/building/recovery.gif)

*One building with every fault switched on: dark rooms, people, slippery
floors, wrong beacon matches and late camera results. Yellow dots are the
places the robot thinks it may be.*

## What we found

| Question | Answer |
|---|---|
| **What matters most when sensing goes wrong?** | Handling results well. Without rejecting wrong matches, or without applying late results at the moment of capture, arrivals fall from 97–99% to about 15%. [Stress test](BUILDING.md) |
| **Can a lost robot find its way back?** | Usually. Treating walls as a sensor lifts arrivals from 51% to 87% with every fault on. [Recovery](RECOVERY.md) |
| **When should it take a picture?** | When the picture should tell it enough. That reached 89% of goals with 15 captures, against 87% with 26 on a fixed interval. [Recovery](RECOVERY.md#which-schedule-now-that-the-robot-can-recover) |
| **What should a picture cost?** | Only what changed since the last one. The same compute then buys 2.7 times as many captures and cuts position error from 4.7 to 2.9 cm. [Three rooms](SPATIAL.md#what-should-a-capture-cost) |
| **Does learning where to look help?** | Not measurably. It found beacons on six more captures out of 256, with the same position error. [Three rooms](SPATIAL.md#does-learning-where-to-look-help) |
| **Does a learned policy beat simple rules in 2D?** | No. It reached 97% on easy maps, where both rules reached 100% and the threshold rule used fewer readings. [2D navigation](NAVIGATION_2D.md#follow-up-experiments) |

The 3D results come from maps held out from tuning. The linked pages give the
intervals, the limits and what did not work.

## Three simulators

![A robot crossing three rooms: its true and estimated paths on the map, beside the 3D view from its camera](results/spatial/indoor.gif)

*The [three-room map](SPATIAL.md). Left, the true path and the robot's own
estimate. Right, the 3D view from its camera, drawn for people watching. The
robot steers by inertial sensing, plus any beacons it detects when it spends a
capture.*

| | [2D navigation](NAVIGATION_2D.md) | [Three rooms](SPATIAL.md) | [Building](BUILDING.md) |
|---|---|---|---|
| World | Open square | Three rooms in a row | Twelve furnished rooms |
| Engine | NumPy, batched | MuJoCo | MuJoCo |
| Robot must estimate | Position | Position and velocity | Position, heading, gyro bias, wheel scale |
| Sensing | Landmark readings | Beacons in a camera view | The same, with stereo range noise and motion blur |
| What goes wrong | Noise, bias, dropouts | Noise, occlusion | Darkness, people, slipping, wrong matches, delay |
| Good for | Fast policy training | Capture timing and pricing | Fault handling and recovery |

The robot never sees its true position. In the building, tests check that
changing the truth without sensing it leaves the robot's next decision as it was.

```mermaid
flowchart LR
    W["Building<br/>true pose, lights, people, faults"] -->|sensor packet| P["Pilot<br/>filter, particles, floor plan"]
    P -->|drive, turn camera, capture?| W
    W -.->|true pose| E["Evaluator<br/>arrivals, error"]
```

## When sensing goes wrong

![Arrival rates over 96 unseen buildings, by fault, capture schedule and missing ability](results/building/stress.png)

Each fault alone costs the full system at most 18 points. All five together
leave it at 42%, because they compound. [Design, intervals and limits](BUILDING.md)

## Finding the way back

![Arrival rates over 192 fresh buildings for each part of recovery](results/building/recovery.png)

Most failed runs got lost with about 20 of 30 captures left, then spent them
learning almost nothing. Recovery keeps many guesses at the robot's position
and checks each one against the floor plan. A bump rules out open floor.
Driving on freely rules out having crossed a wall. Saving captures for later,
the first idea tried, did not help. [Diagnosis, design and what did not work](RECOVERY.md)

## Try it

Python 3.12, from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spatial.txt pytest
export PYTHONPATH=src
```

**Watch a run.** Download the repository and open
`results/building/replay.html` in a browser. It needs no server. Scrub through three buildings beside the live camera view, and
switch abilities off to see what breaks.

**Drive the robot yourself** in the three-room map:

```sh
python -m argos_sensing.spatial.viewer
```

| Key | Action |
|---|---|
| **W** / **S**, **A** / **D** | Drive, strafe |
| **← / →** | Pan the camera |
| **Space** | Spend a capture |
| **V** | Toggle the range image |
| **R**, **N**, **Q** | Reset, next map, quit |

The viewer previews images for free, so manual runs do not count in the
benchmark.

**Reproduce the results:**

```sh
python -m pytest -q                              # seconds
python -m argos_sensing.spatial.experiment       # three rooms
python -m argos_sensing.spatial.compute          # capture pricing, about 7 minutes
python -m argos_sensing.spatial.stress           # building stress test, about 30 minutes
python -m argos_sensing.spatial.recovery         # recovery, about an hour
```

Times are for two CPU cores. These commands overwrite the published results
unless you pass `--out`.

## Find your way around

| Page | What is in it |
|---|---|
| [BUILDING.md](BUILDING.md) | The twelve-room world, its sensor models and faults, the ablations |
| [RECOVERY.md](RECOVERY.md) | Why runs failed, how recovery works, the development record |
| [SPATIAL.md](SPATIAL.md) | The three-room benchmark, camera aiming, capture pricing, image alignment |
| [NAVIGATION_2D.md](NAVIGATION_2D.md) | The original 2D world, its policies, training and tuner |
| [HARDWARE.md](HARDWARE.md) | Proposed path from recorded RealSense D455 data to a ground robot |
| [PLAN.md](PLAN.md) | Research plan and where it stands |

```
src/argos_sensing/            2D world, policies, training and plots
src/argos_sensing/spatial/
  world.py                    three-room map and its robot
  experiment.py, gaze.py      capture schedules, camera aiming
  change.py, compute.py       what a capture costs, and what a budget buys
  alignment.py                lining up consecutive images
  building.py                 twelve-room building, people, lights, faults
  tracker.py, particles.py    Kalman filter, and the many-guesses filter
  pilot.py                    where to drive, where to look, when to capture
  stress.py, recovery.py      the two building benchmarks
  diagnose.py                 why runs fail
results/                      every published number, chart and animation
tests/                        77 tests
```

## Status

Everything here is simulation. The beacons are ideal markers with known
positions, the floor plan is exact, and the fault strengths are choices, not
measurements. The next open question is furniture that is not on the map.
