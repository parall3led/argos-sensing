# Motion learning rate explains most of the improvement

**97.01% success on easy, still 23 misses in 768 trials.** Both rules
finished all 768. The tuned policy requested 4.5 times as many measurements
as the threshold rule.

| Motion LR | Motion entropy weight | Success | Requests | Return |
|---|---|---:|---:|---:|
| 0.002 | 0.01 | 1.30% | 18.89 | −7.79 |
| 0.002 | 0 | 1.30% | 18.89 | −7.79 |
| 3 | 0.01 | 96.61% | 9.28 | 9.77 |
| 3 | 0 | 97.01% | 9.23 | 9.68 |
| Fixed rate | | 100% | 6.46 | 11.32 |
| Threshold | | 100% | 2.04 | 11.52 |

![Training success, gradient norm, entropy and action frequencies](curves.png)

**Abbeel** chose a large motion step because 6,000 steps give only 120
batch-averaged updates. The slow control still has a mean final motion
weight gradient norm of 0.127, yet its entropy is 1.386 nats, near log(4).
With LR 3 and zero bonus those values are 0.023 and 0.990. South and
east account for 85.4% of final actions versus 51.8% in the control.
Starts are always northwest of goals. A directional preference can solve
much of this task. Residual stochastic motion is consistent with misses,
but the histogram cannot identify their cause. Sensing and moving happen
together. Spending budget does not displace a move.

**Pearl** crossed both factors with sense LR 0.005 and cost 0.05 fixed.
Disabling entropy alone changed no aggregate easy success count. All arms
use terminal rewards, stop returns at resets, mask unavailable sensing,
differentiate softmax entropy through logits, and use displacement after
wall clipping. **Thrun** replaced noise-only corrections with an observation
of landmark minus agent position. These shared changes rule out attributing
the entire difference from [main](../main/REPORT.md) to LR alone.

**Nagel** flags known start pose and supplied per-world noise scales.
The policy has no direct access to subsequent true position. **Van Fraassen**
treats these as results for one easy profile. The zero-bonus setting is the
new default for success. Dissent — van Fraassen would retain both candidates
for future tests since the bonus arm earned slightly higher return.

## Speed check

Three 6,000-step training runs per revision at batch 64 with episode logging
gave median snapshot rates of 313K steps/s at 9051ae0 and 321K after tuning,
excluding step zero. The optimized loop reproduced the pre-optimization
episode logs byte for byte. Plotting and sweep diagnostics are separate.

## Reproduction

Run `PYTHONPATH=src python3 -m argos_sensing.sprint --out /tmp/argos-sweep`
from the repository root. Training uses seeds 0–2, 64 worlds, 6,000 steps
and the default randomized profiles. Evaluation uses seeds 42–44 with
256 first episodes each, an 80-step cap and fixed noise (0.2, 0.3, 1.0).
Policy sampling uses the environment seed plus 11. Each world contributes
one outcome even if others finish early. Requests include drops.

[Metrics](metrics.csv) summarize completed episodes in disjoint 200-step
windows. Gradient and entropy sample the last 50-step update in each
window. Shading spans seeds. The histogram pools the final window.
[Events](events.jsonl) group training episodes under arm and seed start
records. [Evaluation](eval.csv) gives each seed separately.
