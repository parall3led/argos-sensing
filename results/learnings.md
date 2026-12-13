
## [REINFORCE repair](runs/reinforce_fix/REPORT.md)

- **Nagel** observed a strong south/east preference in a world with northwest starts. General navigation remains untested.
- **Van Fraassen** counted 23 misses in 768 easy trials versus zero for either rule.
- **Pearl** found that removing entropy alone left success at 1.30%. Raising motion LR helped at both bonus levels.
- **Thrun** corrected a landmark update that previously reduced covariance using noise alone.
- **Abbeel** chose motion LR 3 and zero entropy bonus for 97.01% success. Requests still averaged 9.23 versus 2.04 for threshold.

## [Covariance inputs](runs/belief_inputs/REPORT.md)

- **Nagel** confirmed trace and a square-root transform were already visible.
- **Van Fraassen** found no consistent logdet gain across three seeds.
- **Pearl** held the architecture fixed by masking the two covariance slots. Easy success fell to 95.96% from 97.01%.
- **Thrun** identified isotropic covariance as the reason logdet carries redundant information here.
- **Abbeel** measured a 2.30-point early training lead for logdet and a 0.26-point final easy deficit. Keep the existing inputs by default.
