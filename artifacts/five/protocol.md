# Exploratory SPY action-grid sensitivity

The binary test outcomes were known before this comparison was proposed. This is a descriptive reuse of 2023–2025. Do not select budgets, seeds or hyperparameters on this period. All 2,000-step checkpoints enter the comparison. Never replace the original files under artifacts/spy.

## What changes

- Five Q outputs for target fractions 0, .25, .50, .75 and 1. The policy receives the actual current close weight and chooses a discrete ID. The existing Learner update, greedy target, CQL penalty, inner adaptation, split score and regime coefficient are inherited. The log-sum-exp penalty covers all five actions. Its absolute scale can change with the number of actions.
- Reuse the original adjusted snapshot, scaler, dates, initial cash, four trajectory types and training block schedules. Keep cash, hold and binary momentum exactly unchanged. Expand the seed-42 uniform random trajectory to five targets. This changes action support and the distribution of current holdings. Only the random behavior supplies interior targets, which limits interpretation as an isolated test of network output count.
- With close weight w and overnight price ratio n, open exposure is w n / (1 − w + w n). Turnover is absolute target minus this exposure in magnitude. Deduct 10 bp times turnover from pretrade wealth, allocate the remaining value at the target, then mark to close. With intraday price ratio d and target a, the new close weight is a d / (1 − a + a d). This uses the binary study's proportional fee approximation. There is no financing, leverage or terminal liquidation.
- Same training scale of 100 times log wealth growth, three seeds and shared optimizer settings. Underlying prices, original model files and draws remain unchanged. Forward execution uses each policy's own evolving holdings. Validation is monitored at steps 500, 1000, 1500 and 2000. No further search.

## Comparison units

Exact agreement compares target weights on matched decision dates within each seed, along each policy's realized path. Average absolute gap measures how much those target weights differ. Exposure is average execution target. Turnover sums absolute open exposure adjustments including initial entry, annualized by 252 / observation count. A target change and a trade are distinct because fractional holdings drift. Financial metrics are computed on each net daily return path before averaging across seeds. Returns and weights are stored in fractional units. Buy-and-Hold is reused after a NAV equivalence check.

## Commands for a fresh run

Run from the project root with the original frozen binary artifacts present. The current results are protected against overwrite by the training and evaluation scripts. The standalone comparison command only uses saved paths.

```powershell
python -B -m src.five
python -B -m pytest -q -p no:cacheprovider tests
python -B five_runs.py 0
python -B five_runs.py 1
python -B five_runs.py 2
python -B five_evaluate.py freeze
python -B five_evaluate.py score
python -B five_compare.py
```

Create binary_before.json before a fresh run by hashing all original files in artifacts/spy with SHA256, or retain the included manifest with this original snapshot. Main seed jobs were executed in separate processes. The input snapshot and generated data/offline_five.npz stay local.
