# Does log-determinant improve learning?

**Trace plus log-determinant finished 0.26 percentage points below the
existing inputs on easy.** It led by 2.30 points in the training window
ending at step 1,000. These are different populations and the advantage
changed sign across evaluation seeds.

| Covariance features | Train at 1,000 | Train at 6,000 | Easy success | Requests | Easy return |
|---|---:|---:|---:|---:|---:|
| Both masked | 54.94% | 96.39% | 95.96% | 9.26 | 9.69 |
| Trace + square root | 55.23% | 95.83% | 97.01% | 9.23 | 9.68 |
| Trace + logdet | 57.53% | 95.58% | 96.74% | 9.12 | 9.77 |
| Fixed rate | — | — | 100% | 6.46 | 11.32 |
| Threshold | — | — | 100% | 2.04 | 11.52 |

![Training curves and final motion distribution](curves.png)

**Nagel** verified that the original policy already received trace/10 and
sqrt(trace/2)/5. Masking both slots leaves odometry, readings, budget,
elapsed time and goal-relative belief available. **Thrun** replaced the
second slot with log(max(det, 1e−12))/10. Under isotropic noise Σ = pI,
trace is 2p and logdet is 2 log p. The transformation changes what a linear
head can express without revealing a second independent quantity.

**Abbeel** held both heads and initialization fixed at motion LR 3,
sense LR 0.005 and zero bonus. **Pearl** compared the same three training
seeds and the same initial evaluation worlds. Action-dependent random
draws mean later noise realizations can differ. **Van Fraassen** recommends
keeping the original representation. The logdet arm won against it on
only one seed. Three seeds and one test profile do not establish an
advantage or equivalence. A useful next test would introduce axis-dependent
uncertainty and compare decisions at matched trace.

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
