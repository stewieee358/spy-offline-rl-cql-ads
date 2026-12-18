# Task B | ADS inner learning rate on redesigned SPY data

**Stronger adaptation moved gradients and changed some actions. The three seeds give no consistent evidence of improved net returns or lower endpoint persistence.** This exploratory follow-up was requested after Task A's test outcomes were known. It does not provide a new independent test of the redesigned mixture.

## Controlled comparison

Use the saved [A2 data](../A/data/audit.json), CQL penalty 1, identical A2 block draws within seed and five weights from 0 to 1 in 0.25 increments. The training pool contains 13,840 transitions over 173 complete blocks. Training covers 2005–2018, external validation 2019–2022 and testing 2023–2025. The three rates apply only to temporary adaptation. The live Adam step is 0.0003. Train and adapted held-out losses contribute 80% and 20%. The two ADS methods differ only in the regime bonus (0 or 1). See [configuration](config.json) for the code, data hashes and other settings.

The original plan used the original behavior data. This revision uses momentum, mean reversion, volatility and random allocation for **every** method. Archived ADS runs cannot be controls here. Each of the three local CQL runs is shared across all rates.

### Environment check

[Local replay](replay.csv) used CPU Torch 2.14.1+cpu with one thread and deterministic algorithms. The group recorded 2.15.0 for A2. Matching input hashes, schedules and seeds did not reproduce their exact parameters. Final validation paths changed on 25, 26 and 3 of 1,007 dates across seeds 0, 1 and 2. Just 13 of those 54 disagreements had matching starting exposure within 1e-10. Differences propagated through subsequent holdings. This comparison does not isolate the library version from hardware or other environment differences. All comparisons below use local CQL.

### Training and freeze

All 21 runs completed 2,000 updates without nonfinite objectives or gradients. Mean objectives over the first 200 steps were about 2.008 and fell to 1.735–1.745 over the last 200. Validation mean annual return across runs at steps 500, 1000, 1500 and 2000 was 6.06%, 6.35%, 4.87% and 5.66%. This fluctuation leaves convergence uncertain. The protocol retained [every final checkpoint](freeze.json) without choosing the best validation or test result. All three rates were evaluated after validation checks.

## What changed during learning?

Means over 15 observations per ADS configuration (three seeds at steps 1, 500, 1000, 1500 and 2000). Each reference gradient uses the **same** live parameters, target values and minibatch as its ADS counterpart. The gradient gap is the norm of the difference divided by the CQL gradient norm. The relative step divides the temporary parameter displacement by the live parameter norm.

| Variant | Rate | Cosine | Gradient gap | Relative step | Shared-state agreement with CQL | Path agreement with CQL |
|---|---:|---:|---:|---:|---:|---:|
| Simplified | 0.001 | 0.999989 | 0.33% | 0.0060% | 98.53% | 95.43% |
| Simplified | 0.01 | 0.999393 | 2.84% | 0.0600% | 98.07% | 97.69% |
| Simplified | 0.05 | 0.987865 | 12.89% | 0.2959% | 96.29% | 90.41% |
| Regime-aware | 0.001 | 0.999996 | 0.25% | 0.0061% | 98.99% | 98.67% |
| Regime-aware | 0.01 | 0.999591 | 2.62% | 0.0604% | 98.22% | 97.96% |
| Regime-aware | 0.05 | 0.989846 | 12.01% | 0.3013% | 96.48% | 90.72% |

The typical within-draw normalized error range was about 1.55 versus 0.48 for normalized Jensen–Shannon divergence. The regime bonus changed the error-only winner on 13.18%, 13.07% and 13.08% of updates in ascending rate order. On changed selections, roughly 0.45 extra divergence compensated for about 0.23 lower normalized error. These comparisons use each run's own candidate set.

Across all five starting weights, the mean absolute Q difference from CQL increased from 0.0088 to 0.0303 for Simplified ADS and from 0.0067 to 0.0268 for Regime-aware ADS. Mean top-two gaps remained near 0.255–0.258. At 0.05, Simplified ADS differed from CQL on 216 realized seed-days, 28 with matching starting positions and 188 with different positions. Regime-aware ADS differed on 209, split 31 and 178. Different starting positions can amplify small changes. They do not prove the cause of every disagreement.

## Test results

Three-seed arithmetic means after 10 bp per unit of next-open turnover. Net PnL is relative to initial wealth 1. Turnover is annualized. Drawdown is a positive loss magnitude. Cash and Hold are single mechanical references. Sharpe uses a zero cash rate.

| Policy | Rate | Net PnL | Annual | Sharpe | Max DD | Exposure | Turnover | Both endpoints persist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CQL | — | 57.75% | 16.52% | 1.291 | 13.67% | 77.27% | 5.20 | 15.09% |
| Simplified | 0.001 | 57.10% | 16.35% | 1.288 | 13.67% | 76.30% | 5.32 | 14.91% |
| Regime-aware | 0.001 | 57.43% | 16.43% | 1.289 | 13.67% | 77.03% | 5.09 | 15.05% |
| Simplified | 0.01 | 57.55% | 16.47% | 1.289 | 13.64% | 77.23% | 4.98 | 15.58% |
| Regime-aware | 0.01 | 57.22% | 16.38% | 1.284 | 13.64% | 76.93% | 5.03 | 15.36% |
| Simplified | 0.05 | 57.69% | 16.49% | 1.280 | 13.40% | 78.15% | 5.30 | 16.33% |
| Regime-aware | 0.05 | 58.08% | 16.59% | 1.295 | 13.03% | 77.93% | 5.24 | 16.07% |
| Cash | — | 0% | 0% | undefined | 0% | 0% | 0 | — |
| Buy-and-Hold | — | 84.95% | 22.92% | 1.421 | 18.76% | 100% | 0.34 | — |

All 21 policies used every weight, entered at least three times and exited at least twice. Small trades to restore a fractional target after drift count as rebalances even when the target is unchanged. All 15,771 learned decisions matched replayed greedy actions and passed calendar, exposure, turnover, fee and NAV checks. Endpoint persistence requires both cash to stay cash and full investment to stay full for the same model and date. It increased slightly at 0.05. The old single-entry pattern did not return.

Regime-aware ADS at 0.05 exceeded CQL by about 0.08 percentage points in mean annual return. Paired changes were −0.15, +0.31 and +0.08 percentage points. There is no reliable winner. Hold had higher return and Sharpe with higher exposure and drawdown. Cash's zero drawdown reflects zero exposure.

The 400 bull dates covered 36 periods, 304 sideways dates covered 43 and 47 bear dates covered six. For CQL versus Regime-aware ADS at 0.05, mean next-period net returns in basis points were 4.03 vs 4.21 (bull), 8.60 vs 8.45 (sideways) and 11.80 vs 11.72 (bear). Bear endpoint persistence was 27.66% vs 30.50%. A trailing bear label can precede a rebound. Six bear episodes and overlapping rolling labels limit inference.

## Files and reproduction

See [Task B commands](../../../IMPROVEMENTS.md#task-b). Run `python -B task_b_plots.py` from the root for figures only. Keep the archive intact when retraining. Model weights, daily validation paths and per-update logs live under each case and seed directory. The [test manifest](test/manifest.json) records hashes.

| Figures (PDF siblings available) | Source data |
|---|---|
| [Training](figures/training.png) and [adaptation](figures/adaptation.png) | [Windows](windows.csv), [validation](validation.csv), [gradients](gradients.csv), [partition statistics](training_stats.csv) |
| [Net wealth and drawdown](figures/performance.png) and [trades](figures/trades.png) | [Daily ledgers](test/paths.csv.gz), [seed metrics](test/scores.csv), [means](test/means.csv), [paired changes](test/delta_CQL.csv) |
| [Policy comparisons](figures/policy.png) and [positions](figures/positions.png) | [Agreement](test/agreement.csv), [conditional counts](test/conditional.csv), [regimes](test/regimes.csv), [78,855 Q probes](test/probes.csv.gz) |

The conditional tables include zero counts, with missing probabilities for unsupported rows. Nearest-grid current positions agreed with previous targets within each trajectory. Use the raw paths for exact fractional exposure. Each gradient diagnostic is a single draw at the stated update. This small study does not estimate statistical significance.
