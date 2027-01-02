# When the map is out of date

[Recovery](RECOVERY.md) treats walls as a sensor, so it trusts the floor plan
completely. This page asks what happens when someone has moved furniture in
since the plan was drawn, and what fixes it.

**With twelve pieces missing from its map and all five faults on, the robot's
arrivals fell from 82% to 50%. Letting it correct its own map brought them
back to 75%** (+25 points, paired 95% interval +18 to +32). With nothing else
wrong they went from 86% to 99%.

![The same building twice. With recovery alone the robot jams against a box that is not on its map. With map repair it touches the box once, adds a square to its own map and drives round.](results/building/unmapped.gif)

*Purple furniture is real but not on the robot's map. A white square is
something the robot touched and added to its own copy.*

## The furniture

Each building gets 0, 6, 12 or 18 extra pieces, 0.3 to 0.6 m a side: benches,
desks and cabinets tall enough to hide a beacon. They stand at least 0.7 m from
everything else and 1.2 m from any door, so there is always a way past. People
walk round them. The robot is not told. A test checks that its floor plan, every
other noise stream and its first decision stay the same.

## What was added

Three switches on `Policy`, all off by default so that earlier results repeat.

**Map repair (`mend`).** When the robot touches something while driving
forward, it asks its 1,200 guesses whether a wall or known furniture explains
it. If under a tenth of them say yes, and no person is close, it puts a 30 cm
square on its own map just ahead and plans a new route. Larger things are found
one touch at a time. It never does this beside a door, where the frame is the
likelier cause and a wrong square would close the way. When the particle
filter overrules the estimate, the squares are dropped, because they were placed
from a position it no longer believes.

**Checking the goal (`confirm`).** Before stopping, the robot needs 90% of its
guesses within 0.6 m of the goal. Otherwise it stands still and looks around,
up to three times.

**Backing up (`rear`).** A bug in the pilot. It took every bump for something in
front and backed away. When it backed into something, that was another bump, so
it backed up again. In 3 of 144 training runs this lasted more than 200
decisions. Now a bump while backing up means something is behind.

## Results

![Arrivals against pieces missing from the map, for three versions of the robot, with no other fault and with all five](results/building/unmapped.png)

Maps 4000–4191 were used for nothing else, and the code was committed before
any of them ran. The comparison that counts was fixed beforehand too: all three
repairs against recovery, with all five faults and twelve pieces. Recovery
here is its best published version, which captures when the expected information
passes 4 nats. Intervals are paired 95% bootstrap intervals over maps, not
corrected for the number of comparisons.

| Missing from the map | Recovery | All three repairs | Change |
|---|---:|---:|---:|
| *Nothing else wrong* | | | |
| 0 pieces | 192 of 192 | 192 | 0 points |
| 6 | 184 | 192 | +4 (+2 to +7) |
| 12 | 165 | 191 | +14 (+9 to +19) |
| 18 | 141 | 186 | +23 (+18 to +30) |
| *All five faults on* | | | |
| 0 pieces | 157 | 160 | +2 (−2 to +5) |
| 6 | 128 | 161 | +17 (+11 to +23) |
| **12** | **96** | **144** | **+25 (+18 to +32)** |
| 18 | 74 | 139 | +34 (+27 to +41) |

With twelve pieces and all five faults, the repairs rescued 53 runs and lost 5.

**Map repair does nearly all of it.** Each repair alone, twelve pieces, all five
faults on:

| Added to recovery | Arrived | Change |
|---|---:|---:|
| Map repair | 138 | +22 (+15 to +29) |
| Checking the goal | 99 | +2 (0 to +4) |
| Backing up | 97 | +1 (−2 to +3) |

The other two add 3 points to map repair (+1 to +6). Fixing the backing-up bug
on its own changed almost nothing. Of the three training runs stuck that way, two
still ran out of time once freed.

**The schedule does not matter much.** All three repairs, all five faults:

| Schedule | Map right | 12 pieces missing | Captures used, 12 missing |
|---|---:|---:|---:|
| Expected information, 4 nats | 160 | 144 | 17.8 |
| Fixed, every 12 decisions | 163 | 152 | 27.7 |
| Uncertainty, 0.2 m | 158 | 142 | 25.0 |

The fixed interval arrived 4 points more often than expected information with
pieces missing (−3 to +11) and used 10 more captures. Settings are those tuned for
recovery. They were not tuned again.

**A check on an earlier number.** Recovery with expected information reached
89% of goals on maps 3000–3191. On these 192 maps, with the map right, the same
code reached 82%. Both are single samples of 192 buildings. Pooled, it is 85%.

## Development record

On training maps, all five faults on, schedule fixed at 4 nats. These counts
guided the design and are not evidence for it.

| Step | Map right, maps 0–143 | 12 pieces missing, maps 0–143 |
|---|---:|---:|
| Recovery | 128 of 144 | |
| Backing up | 127 | |
| Wider sideways search, 5 or 10 cm a bump | 128, 124 | |
| Checking the goal at 90% or 97% | 133, 132 | |
| Backing up and checking the goal | 133 | 82 of 144 |
| The same, and map repair at 0.1, 0.3, 0.6 | 132, 128, 128 | 120, 118, 115 |
| Map repair at 0.1, guesses ignore what it added | 132 | 125 |
| The same, squares kept after a reset | 128 | 118 |

- **The wider search was dropped.** Four of the nine late runs sat beside a door
  with 0.35 to 0.6 m of error and a claimed 0.09 to 0.15 m, and the sideways
  search stops at twice the claimed error. Letting it grow with each bump did
  not help.
- **Believing in unseen things has a price.** A bump in open floor cuts a guess's
  weight to a tenth. Cutting it only to 0.6 made no difference with pieces
  missing (74 of 96 against 75) and cost 10 arrivals of 96 when the map was right.
- **The simpler version won.** At first a guess near something already added was
  also allowed to touch it. Taking that out removed code and lost nothing.
- The last row was measured before that change, against 120 and 132.

## Limits

- Pieces never block a doorway or close a route. Real clutter does both.
- Furniture is only ever missing from the map. Nothing on the map has been moved
  or taken away.
- The robot finds things by touch. It carries a range camera that could see most
  of them first, and nothing here uses it for that.
- Added squares do not update its sight lines, so a cabinet it has found can
  still hide a beacon that it expects to see.
- With everything on and twelve pieces missing, 48 of 192 runs still fail: 36 out
  of time and 12 stopped in the wrong place.
- The [recovery limits](RECOVERY.md#limits) and [building limits](BUILDING.md#limits)
  still apply.

## Run it

From the repository root, after [installing the simulator](README.md#try-it):

```sh
python -m argos_sensing.spatial.unmapped         # 192 fresh buildings, about 30 minutes on two cores
python -m argos_sensing.spatial.unmapped_plot    # chart and animation
```

| File | Contents |
|---|---|
| `results/building/unmapped.json` | Summaries, intervals and per-map arrivals for every cell, and full trials at twelve pieces |
