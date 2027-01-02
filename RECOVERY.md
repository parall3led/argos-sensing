# Finding the way back

In the [building stress test](BUILDING.md), the full system reached 42% of
goals with all five faults on. Most of the rest ran out of time with every
capture spent. This page records why, what was added, what it was worth and
what did not help.

**On 192 fresh buildings with all five faults on, arrivals rose from 51% to
87%** (paired 95% interval +29 to +44 points). The gain came from treating
walls as a sensor. Saving captures for later did not help.

![The same building before and after, with every fault on](results/building/recovery.gif)

## Why runs failed

The first guess was that captures ran out and the robot then got lost. Saving
some for later would fix that. Watching the 144 training maps with all faults
on showed the opposite order.

| On training maps 0–143 | Before | With recovery |
|---|---:|---:|
| Arrived | 79 | 125 |
| Runs that got lost (over 0.6 m of error) at some point | 81 | 78 |
| Of those, arrived anyway | 23 | 61 |
| Failed runs that got lost with captures left | 52 of 65 | 16 of 19 |
| Captures left at that moment, median | 20 | 20 |
| Captures spent after it, mean | 18.8 | 15.1 |
| Sightings the filter used after it, mean | 2.1 | 3.0 |

So a failing robot usually got lost with two thirds of its captures left, then
spent them and learned almost nothing. In a third of the decisions after that
point its estimate was in a different room from the robot, so it aimed at
beacons that a wall was hiding. In about half of them no beacon was in view at
all. It was touching something in 29% of them, pushing at the same spot beside
a door, backing off and pushing there again.

Reproduce with `python -m argos_sensing.spatial.diagnose`. It reads the true
pose, so it is a tool for explaining runs. No decision uses it.

## What was added

**Walls as a sensor.** `spatial/particles.py` keeps 1,200 guesses at the
robot's pose, gyro bias and wheel scale beside the Kalman filter. Each guess is
checked against the floor plan:

- The robot touched something, so guesses in open floor lose weight. A person
  within 0.6 m explains the contact instead.
- The robot drove on freely, so guesses that crossed a wall lose weight.
- A beacon was sighted. Each match is assumed wrong with probability 0.25, so
  one bad match cannot rule out the truth.
- A late sighting is applied to the pose each guess had at the capture.
- No guess explains a sighting. A tenth of them move to where it would be
  right, with a tenth of the usual weight. A second sighting has to agree
  before they win.

The Kalman filter still steers, because it is more precise when it is right.
It restarts from the most likely place when fewer than a tenth of the guesses
support it, or when the robot has bumped twice in a row. "Most likely" is the
heaviest patch of floor. The average of two guesses either side of a door
would be the door itself, which is the one place the robot is not.

**Trying to one side.** After two bumps in a row the robot backs off and aims
a little to one side of its route, then to the other, then further out. It
never goes further than two standard deviations of its own uncertainty. The
particle filter learns from each attempt.

Two more ideas were built and tested, and are off by default:

- **Look around.** When stuck, stand still and take up to four captures at the
  pans that should show the most beacons, averaged over the guesses.
- **Saved captures.** Keep six back for looking around.

Neither the particle filter nor the pilot can see the true pose. All four are
switches on `Policy` (`walls`, `feel`, `look`, `reserve`). With them off, the
stress test's published trials repeat exactly.

## Results

![Arrivals by fault for each part of recovery](results/building/recovery.png)

Maps 3000–3191 were used for nothing else. The schedule stays at every 12
decisions, as in the stress test. The filter settings and rules were frozen
first. Intervals are paired 95% bootstrap intervals over maps, not corrected
for the number of comparisons.

| All five faults on | Arrived | Change from before |
|---|---:|---:|
| Before | 97 of 192 | |
| Trying to one side only | 112 | +8 points (+3 to +13) |
| Walls as a sensor only | 161 | +33 (+26 to +41) |
| **Both** | **167** | **+36 (+29 to +44)** |

Recovery rescued 77 runs and lost 7 that had arrived without it. It also
raised arrivals with no faults (97% to 100%) and under each fault alone, most
of all on slippery floors (80% to 94%). Trying to one side adds 3 points to
the particle filter with every fault on, and that interval includes zero (−3
to +9).

**Of the 25 failures left, 13 ran out of time and 12 stopped in the wrong
place.** On the training maps the wrong stops were 0.62 to 0.95 m from the
goal, against a limit of 0.6 m.

**What did not help**

| Compared with both parts | All five faults | People |
|---|---:|---:|
| Plus look around | 0 points (−6 to +6) | −4 (−6 to −1) |
| Plus look around, 6 captures saved for it | −6 (−13 to +1) | −3 (−5 to −1) |

By the time the robot is stuck, contact has usually told it what a look would.
Standing still costs time and captures. Holding captures back also makes the
ordinary schedule run dry sooner.

## Which schedule, now that the robot can recover?

The stress test tuned on 24 maps and its pick did not hold up. This time each
schedule was tuned on 96 maps (1000–1095) with recovery and all faults on.

| Schedule | Tuned setting | Tuning maps | Fresh maps | Captures used |
|---|---|---:|---:|---:|
| Fixed interval | 8 decisions | 81 of 96 | 153 of 192 (80%) | 29.1 |
| Uncertainty | 0.2 m | 82 | 161 (84%) | 21.4 |
| **Expected information** | **4 nats** | **84** | **170 (89%)** | **15.1** |
| Learned rule | linear | 74 | 154 (80%) | 29.5 |

**Expected information gave the most arrivals for about half the captures.**
It beat the tuned fixed interval by 9 points (+3 to +16). Against a fixed
interval of 12, which reached 167 of 192 with 26.1 captures, arrivals are level
(+2 points, −5 to +8) and it used 42% fewer captures. Intervals of 8 and 12
tied on the tuning maps, so the choice between them was close to a coin toss.
This comparison was only run with all five faults on.

**Expect less than 89% on new buildings.** On the 192 maps of the
[out-of-date map test](UNMAPPED.md), with the map right, the same system reached 82%.

## Development record

All on training maps with every fault on, schedule fixed at every 12
decisions. These counts guided the design and are not evidence for it. The
final test used maps that none of this touched.

| Step | Maps | Arrived |
|---|---|---:|
| Starting point | 0–47 | 29 of 48 |
| Particle filter, takes over only when it disagrees | 0–47 | 34 |
| Particle filter, also takes over after repeated bumps | 0–47 | 38 |
| Trying to one side, no particle filter | 0–47 | 29 |
| Both | 0–47 | 40 |
| Starting point | 48–143 | 50 of 96 |
| Both | 48–143 | 82 |
| Both, 6 captures held back but no look around to spend them | 48–143 | 80 |
| Both, plus look around | 48–143 | 76 |
| Both, with 1,200 particles and the patch fix below | 48–143 | 84 |
| The same, plus look around | 48–143 | 78 |

Flaws found and fixed along the way:

- Look-around began while the robot was still pressed against the wall, and
  the same contact was counted at every decision. It now waits until the robot
  has backed off, and contact counts only while the wheels turn.
- After a good fix, the sideways search went on steering into the door frame.
  It now starts again after a look, and it is limited by the uncertainty.
- Guesses moved to match one wrong sighting could win at once and shift the
  estimate by several metres. They now start with a tenth of the weight.
- The most likely place could come back empty when the guesses sat close
  together at the corner of a patch. A test caught this. The final benchmark
  was stopped before it had printed anything and started again.
- The saved-captures row of the final benchmark first ran with look-around off,
  so nothing could spend what was saved. It reached 158 of 192 with every fault
  on. That row alone was corrected and run again (156). Nothing was retuned.

Settings tried on maps 0–95 before the patch fix: 300, 600 and 1,200 particles
reached 76, 80 and 86 of 96. An assumed wrong-match share of 0.1, 0.25 and 0.4 reached 79, 80 and
74 with 600 particles.

## Limits

- The floor plan and furniture are exact. An unmapped chair counts as evidence
  against the truth. [When the map is out of date](UNMAPPED.md) measures how much
  that costs and repairs most of it.
- Contact is a yes or no with no direction. A real bumper gives more.
- The filter assumes a wrong-match share close to the simulated one.
- An arrival still means the robot stopped within 0.6 m of the goal.
- The rest of the [building limits](BUILDING.md#limits) still apply.

## Run it

```sh
export PYTHONPATH=src
python -m argos_sensing.spatial.diagnose         # why runs fail, on training maps
python -m argos_sensing.spatial.recovery         # 192 fresh buildings, about an hour on two cores
python -m argos_sensing.spatial.recovery_plot    # chart and animation
python -m argos_sensing.spatial.replay_web       # browser replay
```

| File | Contents |
|---|---|
| `results/building/recovery.json` | Summaries, intervals and per-map arrivals for every row, and full trials for before and after |
| `results/building/diagnosis.json` | The training-map diagnosis, run by run |
| `results/building/replay.html` | Three of the fresh buildings, with and without recovery |
