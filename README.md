# Simplified ADS for offline SPY trading

Stages 1–5, the exploratory five-action comparison, visualization and policy audit are complete. Stage 6 has not started. No new training is required to inspect saved results.

- [Task A](artifacts/tasks/A/TASK_A_RESULTS.md) compares behavior datasets and conservative penalties. [Task B](artifacts/tasks/B/TASK_B_RESULTS.md) studies ADS inner learning rates on the redesigned A2 data with a matched local CQL baseline. Task C remains a proposal.

- Start with [the policy audit](POLICY_AUDIT.md) for execution checks, per-policy trades and counterfactual evidence. All 13,518 simulated executions matched selections. The cause of the learned persistence remains open.
- Use [the group handover](IMPROVEMENTS.md) for the common five-action baseline, independent branches, settings, controls and required deliverables.
- Browse [saved figures and CSVs](visualizations/index.md) or follow [the visualization and audit guide](VISUALIZATION.md) to reproduce them safely. Keep original results intact.
- See [the course specification](agent.md), [implementation plan](reports/reproduction_plan.md) and [progress log](PROGRESS.md) for scope and history.

## Original synthetic checks

Only the synthetic checks below are independent of market data. For the learning tests, run from the project root in the tested CPU environment (Python 3.13.5, torch 2.14.1+cpu, matplotlib 3.10.0, pytest 8.3.4).

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_learning.py
```

In a disposable copy only, `python -B synthetic.py` regenerates [loss curves](artifacts/synthetic/losses.png) and per-update CSV files in artifacts/synthetic. It uses one CPU thread, synthetic data seed 42, and model and sampling seed 0. The pool contains ten blocks of 20 dates each, four rows per date and six features. Labels are synthetic block categories. Scores say nothing about SPY returns.

In [learning.py](src/learning.py), construct Learner with bonus=None for CQL, 0 for simplified ADS or 1 for regime-aware ADS. Pass five distinct complete blocks in the same order to each method. State and successor are float32, actions and regime IDs are int64, rewards are float32, and true terminal flags are boolean. Keep time-limit truncations separate.

CSV columns include the actual update objective, full pre-update batch CQL and TD MSE. ADS also records the zero-based winning slot within the draw, its adapted CQL loss, adapted prediction MSE and normalized JS divergence. Ranking uses prediction error and the optional bonus. Both train and adapted validation CQL gradients reach the optimizer. This first-order approximation omits derivatives through the inner gradient.
