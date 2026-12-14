# SPY visualization guide

[Figure index with PNG, PDF and CSV links](visualizations/index.md) · [Combined figure PDF](visualizations/figures.pdf) · [Source](visualize.py)

Run from the project root in the existing Python environment. No network, data download, training, optimizer, checkpoint update or new backtest is involved. Keep the local SPY snapshot and both offline datasets available. The five-target comparison reuses the original test dates and is exploratory.

## Commands

```powershell
python -B visualize.py --config figures.example.json --out figures_baseline_review --window 100 --dpi 180
python -B visualize.py --help
python -B visualize.py --seeds 1 --window 200 --dpi 150 --out figures_seed1
python -B visualize.py --config figures.example.json --out figures_custom
```

The default output without `--out` is the archived `visualizations/` directory. Use a fresh destination instead. The first command renders both grids with every available main seed, 100-update windows and 180 dpi PNGs. The last two commands illustrate different output directories. Use a fresh directory for a different configuration. A repeat invocation can replace previous visualization outputs in a directory containing visualization.json. Old files from a different seed subset are not removed. Never use an experiment directory for figures.

The tested environment uses Python 3.13.5, CPU PyTorch 2.14.1, NumPy 2.1.3, pandas 2.2.3, Matplotlib 3.10.0 and PyMuPDF 1.26.7. For a clean environment install the corresponding packages, including PyMuPDF for the combined book. Use a Python build supported by your PyTorch version. Run without Python optimization because input integrity checks include assertions.

## Reading the outputs

Each figure has the same basename in three formats. PNG is convenient for slides. PDF keeps labels and linework scalable, with the Q heatmap layer rasterized. CSV contains raw plotting values or the series from which plotted means, bands and frequencies are computed. [visualization.json](visualizations/visualization.json) records source hashes, selected seeds, versions, configuration and verified decision count. The figure collection is a set of plots only.

| Basename | What to read |
|---|---|
| `{run}_performance` | Net wealth and drawdown in separate method panels. Both experiments use common limits. The dashed seed traces share colors with the mean. Exactly coincident paths overlap. The band spans minimum to maximum, with no statistical confidence interpretation. |
| `{run}_trades_s{seed}` | Adjusted SPY close and three aligned target-weight panels. Regime colors follow the decision date through the next session. Magenta highlights any pairwise difference. Event markers identify entries, exits and other nonzero rebalances. See decision, execution, event and disagree in the CSV for exact dates. |
| `binary_q_spreads` | Q(100%) minus Q(0%) for each seed, on observed holdings and two shared exposures. A tie resolves to cash. |
| `five_q_heatmap_s{seed}` | One row per method, with a shared Q color scale across seeds. The white trace marks the greedy action in each column. Columns with fixed exposure show hypothetical choices. |
| `{run}_agreement` | Pairwise exact match rate, counts and mean absolute target gap. The denominator is all matched decision dates per seed and input convention. |
| `{run}_margins` | Empirical fraction of dates at or below each top-two Q gap. CSV gives each dated observation. Sort the margins and plot ranks divided by sample size. |
| `action_distribution` | Training row shares versus pooled actual policy target shares. Counts include zero-use actions. |
| `{run}_action_shares` | Shares within regime for each method and seed. Each heading gives training rows and test dates per seed. The CSV also includes overall shares. |
| `training` | Loss used for optimization, full-batch TD mean squared error and conservative penalty. Each seed is averaged within consecutive windows first. Seed means and extrema are then plotted. |
| `validation` | Recorded annualized return, Sharpe and exposure at the actual external validation checkpoints. Lines connect recorded points only. Undefined Sharpe is missing. |
| `splits` | Selected block prediction error relative to the candidate mean, normalized JS divergence and share of choices changed by the regime bonus at identical weights. CSV also includes per-step score ranges and winner gaps. |
| `block_selection` | Per-block selections divided by opportunities across the saved draws. Sum selected and offered across seeds before dividing. Original block IDs are chronological and zero-based. |

## Data provenance and interpretation

- Wealth starts at 1 at the first decision close. Later NAV points are dated at execution-day closes. Drawdown equals NAV divided by its running high, including the initial 1, minus one. A seed mean of daily drawdowns can differ from the drawdown of mean equity. The starting row has zero turnover and return by convention. Buy-and-Hold is tagged with seed −1 and is shared across both runs.
- The script checks execution against the next market session, labels against historical adjusted returns, and NAV and turnover against the recorded exposure path. The existing fee is 10 bp on the gap between target and drifted pre-trade exposure. The same target can require a rebalance. There are no fractional rebalances in these saved test paths, so no diamond markers appear. Fees are already included.
- Q columns q0 through qN follow ascending target order in the run configuration. For binary these are 0 and 1. For five targets they are 0, 0.25, 0.50, 0.75 and 1. Inference uses the saved final online Q-network on CPU, in evaluation mode, with the training scaler. Inputs are four trailing returns, volatility and the current close exposure. Q-values are learned discounted scores with scaled log rewards and a conservative penalty. They are neither percentages nor calibrated forecasts. Compare within a grid, especially spreads and margins.
- The path input uses the recorded old weight. Cash and invested inputs fix it at 0 and 1 respectively on every date, keeping all five market features identical across methods. They are diagnostics, with no simulated rewards. A difference in one path decision can change subsequent model inputs. In the five-target ADS comparison, the two policies differ on 186 realized dates across seeds but only one date with exposure fixed to cash and none with exposure fixed to one.
- Action frequencies use the eligible offline pool of 173 complete blocks with four trajectories, not repeated minibatch draws. Test denominators count individual policy decisions. Interior weights were available in training but were never chosen in the 6,759 five-target test decisions. The 47 bear dates are sparse. No missing regime is imputed.
- The optimization loss for ADS combines training and adapted held-out losses. The other two panels use full pre-update batches. Penalty levels depend on the action count. The split charts concern internal training blocks, separate from 2019–2022 external validation. JS uses natural logs divided by ln 2. Winner changes compare the selected slot against the error-only winner recorded on the same candidate set. The simplified variant has zero bonus by construction.
- Only final model weights are saved. Earlier Q-surfaces, complete rejected-candidate scores and intermediate optimizer states cannot be recovered from the available logs. The module plots recorded validation metrics, selected scores, ranges and candidate IDs without inventing those missing histories.

## Reuse with compatible runs

[visualize.py](visualize.py) supports configurable paths, not arbitrary model or dataset schemas. Copy [figures.example.json](figures.example.json) into your case directory. Resolve paths from the project root. Use one configuration per date range and scaler. The original two-grid, three-seed collection contains 23 figures. See the [task instructions](IMPROVEMENTS.md) for a PowerShell helper for future B and C cases.

| Input | Required layout |
|---|---|
| Shared `prices`, `scaler`, `hold` | Local `data/SPY.csv`, training-only `data/scaler.json` and aligned `artifacts/spy/test/Hold_reference.csv` for the original experiments. Supply the matching scaler and Hold trajectory for a different split. |
| `runs` | Each entry needs a unique `name`, a `root` such as `artifacts/five` and the corresponding `offline` NPZ such as `data/offline_five.npz`. Keep the original feature order, block structure and hashes. |
| Under `root/main/SEED/` | Numeric seed folders with `config.json`, `validation.csv`, candidate draws (`draws.npy` or configured source), and `.pt` weights and `.csv` training logs for each of `CQL`, `ADS`, `Regime_ADS`. |
| Under `root/test/` | `scores.csv` and `METHOD_SEED.csv` daily ledgers. Preserve `root/freeze.json` for integrity checks. |

`Run` loads the experiment, `network` reconstructs the compatible ReLU network, `path_frame` checks the ledger and `infer` replays decisions. `infer` probes the realized position and two endpoints only. The full position grid requires the audit. The plots expect all three learners and ADS diagnostics. There is no independent Cash curve. For Task A, adapt the loader and plotting loops in a separate copy to compare CQL cells, omit ADS panels and add Cash alongside Hold. For B, the saved training logs cannot supply new gradient diagnostics. Record those during future runs. For C, verify all dates and captions against the new period. Never create dummy method files or disable integrity checks.

<a id="policy-audit-reuse"></a>
## Policy audit reuse

Read the [original audit](POLICY_AUDIT.md) before interpreting a flat curve. A realized path tests execution. A shared-state probe tests what the same checkpoint would choose with the same market features and a specified exposure. Neither establishes why the model learned that choice.

[policy_audit.py](policy_audit.py) has **no command-line options**, including no help mode. It writes directly into `artifacts/policy_audit/`. To reproduce the archive, use a **disposable complete copy** of the original project with the data, source files, frozen experiments and checkpoints above. It also reads `visualizations/{binary|five}_trades_s{seed}.csv` for seeds 0, 1 and 2. In that copy only, run the first command if these trade tables are missing. The second replays and checks the policies without training.

```powershell
python -B visualize.py
python -B policy_audit.py
```

The [audit output directory](artifacts/policy_audit/) contains the following files. Each chart also has a PDF with the same stem.

| Figure or check | Underlying CSV files and interpretation |
|---|---|
| [Position transitions](artifacts/policy_audit/positions.png) | `offline_matrices.csv`, `offline_persistence.csv` and `counterfactual_matrix.csv` compare training rows with greedy decisions at exact grid weights. The training exposure is rounded to the nearest target after drift. |
| [Endpoint Q spreads](artifacts/policy_audit/spreads.png) | `q2.csv`, `q5.csv` contain per-probe values. The lines average Q(full) minus Q(cash) across checkpoints. Always check intermediate competitors and the top-two gap separately. |
| [Persistence by regime](artifacts/policy_audit/regimes.png) | `daily_dependence.csv`, `dependence.csv` measure joint retention of both endpoints for the same date and model. The original color scale starts at 85%. |
| Execution and controls | `counts.csv`, `execution.csv`, `events.csv` cover actual paths. `forced_switches.csv`, `scripted2.csv` and `scripted5.csv` test switching mechanically and must stay separate from learned trades. |

### Adapting the audit in a future branch

1. In a private copy, route `OUT` to an unused case `audit/` directory. Update `GRIDS`, method lists, seeds and `run` to read the matching freeze, weights, test ledgers and `figures/RUNNAME_trades_sSEED.csv`. The original uses `artifacts/spy` and `artifacts/five`, three methods, three seeds and a 6–64–64–K network. Task A needs cell-specific CQL tables and corresponding trade exports.
2. Update `features` and the market loaders in `run` together. The originals use training through 2018 and tests in 2023–2025. For C, verify the new training scaler through 2016, align 2020–2025 execution dates and check the independent `ledger` against `replay`. Keep `forced` controls, the correct fees and every target pair.
3. Point `offline` at the correct NPZ. It assumes four trajectories and checks rounded exposure against the previous target. Verify this still holds before interpreting transitions. Add regime breakdowns using decision-date labels and row counts. Empty rows are undefined. Avoid counting the pooled rows twice.
4. Update `figures` for the actual grids, number of policies, ticks, color limits and captions. It also creates `counterfactual_matrix.csv`. Replace result-specific headlines. Check that each model has one matched execution per eligible date and one probe per date and grid weight before aggregation. Report mismatches before interpreting persistence.

These adaptations are future work. Changing only the visualization JSON does not redirect the audit.
