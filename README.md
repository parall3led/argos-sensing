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
| **What if someone moved the furniture?** | It has to correct its own map. Adding what it touches lifts arrivals from 50% to 75% with every fault on and twelve pieces missing from the map, and from 86% to 99% with no other fault. [Out-of-date maps](UNMAPPED.md) |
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

## When the map is wrong

![The same building twice. Without map repair the robot jams against a box that is not on its map. With it, the robot touches the box once and drives round.](results/building/unmapped.gif)

Recovery trusts the floor plan, so a box that someone has moved in stops it.
Now a touch that no wall explains goes onto the robot's own copy of the map
(white squares) and it plans a new route.
[How it works, results and limits](UNMAPPED.md)

## Try it

Python 3.12, from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spatial.txt pytest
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
python -m argos_sensing.spatial.stress           # building stress test, about 13 minutes
python -m argos_sensing.spatial.recovery         # recovery, under an hour
python -m argos_sensing.spatial.unmapped         # out-of-date maps, about 30 minutes
```

Times are for two CPU cores. Every command uses all the cores it finds, and the
results do not depend on how many. They overwrite the published results unless
you pass `--out`.

**Check everything** before a push with `scripts/check.sh`: the tests, the numbers
on these pages against the saved results, and a sample of published runs, which
have to repeat exactly. `scripts/install-hook.sh` makes `git push` do that for you.

## Find your way around

| Page | What is in it |
|---|---|
| [BUILDING.md](BUILDING.md) | The twelve-room world, its sensor models and faults, the ablations |
| [RECOVERY.md](RECOVERY.md) | Why runs failed, how recovery works, the development record |
| [UNMAPPED.md](UNMAPPED.md) | Furniture that is not on the map, and how the robot corrects it |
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
  stress.py, recovery.py      the first two building benchmarks
  unmapped.py                 the third: furniture the map lacks
  diagnose.py                 why runs fail
results/                      every published number, chart and animation
scripts/                      the checks to run before a push
tests/
```

## Status

Everything here is simulation. The beacons are ideal markers with known
positions, walls and doors are exactly where the floor plan says, and the fault
strengths are choices, not measurements. The robot finds unmapped furniture by
touching it. The next open question is whether its range camera can see it first.
