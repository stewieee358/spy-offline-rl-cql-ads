# Task A: Offline CQL Experiments on SPY

## 1. Objective and scope

Task A evaluates how the offline dataset design and the CQL conservative-penalty coefficient affect a discrete-action SPY portfolio policy. The experiment compares four configurations, A0–A3, using the same five target allocations, network, training schedule, random seeds, validation protocol, and 2023–2025 test window. A0 is the existing baseline; A1–A3 are Task A runs. This is a CQL experiment only; it does not implement or evaluate ADS.

The results are historical backtest results and should be interpreted as exploratory. Three seeds and one held-out test period are not enough to establish robust out-of-sample performance.

## 2. Dataset construction

Each transition contains the market state, target action, portfolio reward/return, next state, and terminal indicator. The portfolio simulator applies a 0.1% transaction cost when rebalancing. Target weights are 0%, 25%, 50%, 75%, and 100% SPY (action IDs 0–4). Holdings and rewards are simulated from each behavior trajectory.

### Original behavior set: A0 and A1

The original dataset combines four behavior trajectories:

| Trajectory | Action rule |
|---|---|
| Cash | Always target 0% SPY (ID 0). |
| Buy and hold | Always target 100% SPY (ID 4). |
| Positive 20-day momentum | Target 100% if trailing 20-day return is positive; otherwise target 0%. |
| Random | Draw uniformly from action IDs 0–4 using NumPy `default_rng(42)`. |

### Redesigned behavior set: A2 and A3

The redesigned dataset replaces the three fixed deterministic arms with three state-dependent fractional-allocation policies and retains the same seeded random arm. Thresholds below are applied to trailing returns/volatility; bin IDs are clipped by the number of thresholds, and the resulting target is one of the five discrete allocations.

| Trajectory | Action rule |
|---|---|
| Momentum | Bin trailing 20-day return at −4%, −1%, +1%, and +4%; use the resulting action ID from 0 to 4. |
| Mean reversion | Bin trailing 5-day return at −2%, −0.5%, +0.5%, and +2%; reverse the bin (ID = 4 − bin). |
| Volatility | Bin trailing 20-day volatility at 0.006, 0.010, 0.015, and 0.025; reverse the bin (ID = 4 − bin), so higher volatility maps to a lower target. |
| Random | Same seeded uniform action rule as in the original set. |

The redesigned dataset is saved at `artifacts/tasks/A/data/offline_five.npz`. Dataset construction and audit outputs are in the same `data/` directory (`audit.json`, `coverage.csv`, `behavior_coverage.csv`, and `transitions.csv`). The complete dataset contains 13,848 transitions across 3,462 dates and four behavior trajectories. The training sampler uses 173 complete 20-session blocks, omitting the final two dates from block sampling, for 13,840 available transitions.

In the sampled complete-block data, the original set contains 5,345 / 665 / 710 / 683 / 6,437 transitions for target weights 0% / 25% / 50% / 75% / 100%, respectively (14.87% fractional targets). The redesigned set contains 1,713 / 2,567 / 2,952 / 3,842 / 2,766 transitions (67.64% fractional targets). This confirms that the redesign substantially broadens action support toward intermediate exposure.

## 3. Experiment matrix and parameters

| Cell | Behavior dataset | CQL coefficient α | Interpretation |
|---|---|---:|---|
| A0 | Original | 1.0 | Existing baseline. |
| A1 | Original | 0.1 | Lower conservative penalty on the original data. |
| A2 | Redesigned | 1.0 | Redesigned data with baseline penalty. |
| A3 | Redesigned | 0.1 | Redesigned data with lower conservative penalty. |

All cells use the same five actions, Q-network architecture `[6, 64, 64, 5]` with ReLU hidden layers, 2,000 gradient updates, and seeds 0, 1, and 2. Each update samples five distinct 20-session blocks from each of the four trajectories, yielding 400 transitions per update. Shared settings are reward scale 100, transaction cost 0.001, Adam learning rate 0.0003, discount factor γ = 0.99, and target-network synchronization every 100 updates. The binary block draws are fixed by seed across cells.

The optimized objective is `TD_MSE + α × raw conservative penalty`. A0 and A2 use α = 1.0; A1 and A3 use α = 0.1. Thus A0/A1 and A2/A3 isolate the penalty change within each dataset, while A0/A2 and A1/A3 compare dataset design at a fixed α.

## 4. Training, validation, and test procedure

- **Training:** 2005–2018 transitions; 2,000 updates per seed.
- **Validation:** 2019–2022; checkpoint evaluation every 500 updates and at the final 2,000-update checkpoint.
- **Test:** 2023–2025; the final checkpoint is evaluated on this period. Test results are reported as means across seeds 0–2.
- **Evaluation references:** cash and buy-and-hold are included alongside the learned policies. Freeze files record the selected policy/checkpoint and evaluation setup; per-seed score files are saved within each Task A cell.

Validation final-checkpoint means are shown below. They provide context for model selection and do not replace the held-out test results.

| Cell | Annualized return | Sharpe | Max drawdown | Exposure | Total turnover |
|---|---:|---:|---:|---:|---:|
| A0 | 6.25% | 0.418 | 25.77% | 68.38% | 3.171 |
| A1 | 10.27% | 0.609 | 25.24% | 86.99% | 58.389 |
| A2 | 5.60% | 0.411 | 25.14% | 70.02% | 36.867 |
| A3 | 8.31% | 0.553 | 21.49% | 76.48% | 104.844 |

Validation and test behavior are not fully aligned: A2's validation annualized return and Sharpe are below A0, while its test means are above A0. This is one reason to treat the rankings as uncertain.

## 5. Test scores (2023–2025)

Scores below are means over three seeds. Annualized turnover is the total turnover normalized by the test horizon; cumulative return is over the full test period. Sharpe is undefined for the all-cash A0 seed 0, so A0's mean Sharpe is calculated from seeds 1 and 2 only.

| Policy | Annualized return | Sharpe | Max drawdown | Exposure | Annualized turnover | Cumulative return | Mean target changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 baseline (original, α=1.0) | 7.94% | 1.245* | 4.22% | 16.42% | 0.224 | 26.58% | 0.67 |
| A1 (original, α=0.1) | **22.70%** | **1.495** | 15.29% | 95.64% | 4.589 | 84.04% | 24.67 |
| A2 (redesigned, α=1.0) | 16.54% | 1.292 | **13.67%** | 77.31% | 5.200 | 57.86% | 53.33 |
| A3 (redesigned, α=0.1) | 16.63% | 1.252 | 14.16% | 82.16% | **15.891** | 58.35% | **154.67** |
| Buy and hold | 22.92% | 1.421 | 18.76% | 100.00% | 0.336 | 84.95% | 1.00 |
| Cash | 0.00% | — | 0.00% | 0.00% | 0.000 | 0.00% | 0.00 |

* A0 Sharpe excludes seed 0, which held cash throughout the test and therefore has undefined Sharpe. Its other metrics include all three seeds. A0's low average drawdown is also heavily affected by that cash-collapse seed.

For reference, per-seed annualized returns were A0: 0.00%, 12.08%, 11.75%; A1: 23.86%, 23.54%, 20.70%; A2: 14.96%, 17.72%, 16.94%; and A3: 15.45%, 19.89%, 14.56%.

### Paired changes versus A0

| Comparison | Mean annualized-return change | Mean Sharpe change (seeds 1–2 only) |
|---|---:|---:|
| A1 − A0 | +14.75 percentage points across all three seeds; +10.20 pp comparing seeds 1–2 only | +0.197 |
| A2 − A0 | +8.60 percentage points across all three seeds; +5.42 pp comparing seeds 1–2 only | +0.100 |
| A3 − A0 | +8.69 percentage points across all three seeds; +5.31 pp comparing seeds 1–2 only | +0.052 |

### Realized CQL target-weight paths

The following figures align the four Task A CQL policies on the same SPY test dates. The top panel shows adjusted SPY close with the regime assigned on each decision date. The four lower panels show the realized target weights for A0–A3. Magenta shading marks a date on which the four cells do not all select the same target. Triangles denote entries into or exits from cash, while diamonds denote other nonzero rebalances, including corrections for exposure drift. The plots show policy targets and activity, not portfolio value; financial performance is summarized in the score table above.

#### Seed 0

![Task A CQL target-weight paths for seed 0](./figures/task_a_cql_paths_s0.png)

Seed 0 provides the sharpest contrast. A0 remains in cash on all 751 test decisions, whereas A1 is fully invested on 690 dates and makes 37 target changes. The redesigned-data cells use the interior actions much more visibly: A2 makes 66 target changes, while A3 makes 161. The four cells disagree on 734 of 751 dates. Much of this disagreement is persistent rather than a new independent decision each day—for example, the long A0 cash path remains different from the high-exposure A1 path.

#### Seed 1

![Task A CQL target-weight paths for seed 1](./figures/task_a_cql_paths_s1.png)

A0 stays in cash for 565 dates before moving to full exposure, while A1 is at 100% on 720 dates. A2 uses a more varied path but changes target only 36 times. Lowering the penalty on the same redesigned data raises the number of target changes from 36 in A2 to 128 in A3. The four policies disagree on 658 dates, showing that the contrast is not solely caused by the all-cash A0 seed 0.

#### Seed 2

![Task A CQL target-weight paths for seed 2](./figures/task_a_cql_paths_s2.png)

Seed 2 has the same broad ordering: A0 spends 567 dates in cash and 184 at full exposure, A1 spends 719 dates fully invested, and the redesigned-data policies use intermediate targets. A3 makes 175 target changes versus 58 for A2, producing visibly greater activity after reducing α from 1.0 to 0.1. The cells disagree on 684 dates.

**Path-level insights.** First, the weak A0 mean performance is tied to low and seed-sensitive market participation rather than uniformly poor returns while invested. Second, lowering α on the original data moves A1 toward sustained high exposure in all three seeds. Third, redesigning the behavior mixture makes fractional targets operational at test time, unlike A0 and almost all of A1. Finally, lowering α within the redesigned dataset changes activity much more than performance: A3 averages 154.67 target changes and 15.89 annualized turnover, compared with 53.33 and 5.20 for A2, yet their mean annualized returns differ by only 0.09 percentage points. Therefore, more frequent action changes should not be interpreted as better financial performance.

## 6. Observations

1. **A1 has the strongest learned-policy test results.** Its mean annualized return (22.70%) is close to buy-and-hold (22.92%), and its Sharpe (1.495) is higher in this test. Its max drawdown (15.29%) is below buy-and-hold's (18.76%), while it rebalances more often and has much higher turnover.
2. **A2 and A3 improve mean returns over A0 but trail A1 and buy-and-hold.** They end near 16.5% annualized return. A2 has the lowest mean drawdown among A1–A3 (13.67%).
3. **Lowering α on redesigned data mainly increases trading activity.** A3's annualized return is only about 0.09 percentage points above A2, while annualized turnover rises from 5.20 to 15.89 and mean target changes rise from 53.33 to 154.67. In these runs, the lower penalty is associated with substantially less persistent actions.
4. **The original baseline is unstable across seeds.** A0 seed 0 collapses to cash, while seeds 1 and 2 have annualized returns of about 12%. This makes the all-seed A0 mean return and drawdown less representative of an active policy. Even excluding that collapsed seed, A1 exceeds A0 on mean annualized return by about 10.20 percentage points.
5. **Broader action coverage does not guarantee better financial results.** The redesigned dataset increases fractional-action coverage from 14.87% to 67.64%, but A2/A3 do not outperform A1 on this test. The effect of dataset design appears to interact with the conservative-penalty coefficient.
6. **Validation does not provide a stable ranking for every cell.** A2 is below A0 on validation annual return and Sharpe but above A0 on test. Selection based on this single split can be noisy.

These results support a narrow conclusion: in this experimental setup, A1 is the strongest test performer among learned policies, while A3 shows a large turnover cost without a meaningful return gain over A2. The experiment does not establish that either configuration will remain superior on other market periods. Only three seeds and one test window were evaluated; further rolling or repeated out-of-sample evaluation would be needed before making a robust performance claim.

## 7. Output locations

| Artifact | Location |
|---|---|
| Redesigned offline dataset and audits | `artifacts/tasks/A/data/` |
| A1 test scores | `artifacts/tasks/A/A1/test/scores.csv` |
| A2 test scores | `artifacts/tasks/A/A2/test/scores.csv` |
| A3 test scores | `artifacts/tasks/A/A3/test/scores.csv` |
| Per-cell freeze, training, and validation logs | `artifacts/tasks/A/A1/`, `A2/`, and `A3/` |
| CQL target-path figures and plotting CSVs | `artifacts/tasks/A/figures/` |
| Target-path plotting source | `artifacts/tasks/A/visualize_paths.py` |
| This report | `artifacts/tasks/A/TASK_A_RESULTS.md` |

A0 baseline outputs are reused from `artifacts/five/main/` rather than copied into a new A0 run directory.
