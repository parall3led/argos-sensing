# From D455 replay to a ground robot

**Thrun** proposes one decision at each optional image timestamp. Spend a
visual update or propagate on IMU until the next scheduled update. Keep a
mandatory fixed cadence. The learner has no steering, velocity, estimator
reset or camera configuration authority. This is a design for future trials.
Argos currently runs simulation only.

## Offline interface

The [D455 macOS pipeline](https://github.com/parall3led/openvins-d455-macos)
already separates the D455 producer from OpenVINS. Its producer writes an
OVSS v1 stream with IMU and camera data. Record that stdout to a .ovss
file and keep calibration, time domain, producer revision and OpenVINS
configuration alongside it. Run the original ov_msckf_replay on the full
stream as a reference. Visual features and pose estimates come from
processing those frames. Do not assume the capture includes either.

**Nagel** limits the policy to evidence available at decision time. A proposed
OvssReplayEnv.reset(path, calibration) validates the version and sensor
identities, then initializes from a mandatory warm-up. Use the upstream
reader as the format reference. Reject truncated records and segment clock
discontinuities. Preserve camera grouping, timestamps and IMU sample order.
At each step(request), integrate intervening IMU samples, reveal only the
scheduled or admitted image group to a separate OpenVINS instance, and
advance to the next candidate. Return elapsed time, time since last visual
correction, tracking health, remaining optional updates and a horizontal
position covariance block if exported in a documented frame. Missing
covariance disables that policy. Never substitute simulator noise labels.
Use OpenVINS for inertial propagation. Feeding raw acceleration into the
toy position-delta filter would mix units.

**Pearl** requires re-estimation under each frame mask. Subsampling a full
trajectory leaks skipped frames into future states. Log request, admission,
actual correction and processing time separately. Replay can test compute
savings on a fixed route. It cannot measure acquisition energy saved or
how a robot would have moved after a different estimate.

## Gates for progression

1. **Van Fraassen · replay.** Split by recording session and lighting.
   Verify all-frames replay against upstream timestamps and poses within
   a declared numerical tolerance. Compare fixed, covariance-triggered
   and learned schedules at matched image counts. Report tracking losses,
   longest gap, latency and drift against independent surveyed endpoints
   or motion capture. Label differences from full-rate VIO as disagreement.
   Without independent reference, withhold accuracy claims.
2. **Abbeel · closed loop on the bench.** Freeze weights. With motors
   disabled, first shadow the full-rate estimator, then allow only extra
   frames in a parallel instance. Enforce a mandatory update at least every
   100 ms and at most five extra groups per second as initial test bounds.
   Revert to full rate on stale timestamps, loss of tracking or watchdog
   timeout. Inject each fault and verify fallback before moving.
3. **Thrun · supervised ground trial.** Use a small ground robot on a
   level, enclosed, empty course. Keep conventional full-rate localization
   and an independent stop controller in charge. Start at or below 0.1 m/s
   with an operator-held stop, hard perimeter and verified stopping margin.
   Stop on stale localization, estimator disagreement beyond a pretested
   bound, boundary approach or operator release. Require manual restart.
   Validate limits on the actual platform before enabling motion. No flight
   or public-space trials.

The [MAVLink replay demo](https://github.com/parall3led/mavlink-wasm-demo)
can display exported trajectories for inspection. Keep playback separate
from robot commands.
