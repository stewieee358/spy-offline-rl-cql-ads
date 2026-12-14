# Course project — Regime-aware adversarial data splitting for SPY

## 1. Goal and review rules

Explain Wang et al. (ICML 2024), identify a limitation, implement a small financial adaptation, and compare three methods fairly. The question is whether adding regime information to the choice of difficult training splits improves out-of-sample SPY performance. A negative or mixed result is valid.

This specification supersedes the original benchmark-first scope. Use Python and PyTorch, English documentation and plots, and keep [PROGRESS.md](PROGRESS.md) current. Work independently within an approved stage. Stop after each stage for explicit approval and report files, decisions, checks, uncertainties, deviations and next steps. Stop immediately if a fundamental issue threatens validity.

## 2. Paper and limitation

Use the [paper](https://proceedings.mlr.press/v235/wang24aj.html), [source audit](reports/paper_notes.md) and [official code](https://github.com/DkING-lv6/ADS/tree/a5ff6bad5b56795a1f230eb6f5764393cd9892ca) as references. Keep third_party/ADS unchanged. The paper trains a model to perform well on examples that remain difficult after learning from other examples. Its adversary changes which data are held out.

The released CQL+ADS trainer uses random minibatch slices after warm-up. Stratum initialization and the call to update_subsets are commented out. The active critic loss also differs from Eq. 10. Preserve this finding. Skip MuJoCo, D4RL and reconstruction of the published benchmark. Describe our work as **simplified ADS inspired by the paper**. Do not claim to have reproduced its algorithm or scores.

Financial observations are serially dependent. Nearby examples can be very similar, and high prediction error alone may miss a shift from a rising market to a falling one. Both variants group dates into blocks. Only the proposed variant rewards a difference in regime composition. Historical regime labels can be noisy and cannot represent unseen conditions.

## 3. Data and simple trading environment

- Use daily SPY data from Yahoo Finance via yfinance with auto_adjust=True, start 2005-01-01, end exclusive 2026-01-01. Record retrieval time, settings and file hash. Use consistently adjusted open and close. Check ordering, duplicate or missing sessions and invalid prices. Never fill missing returns or silently change sources.
- Use one chronological split. Train on 2005–2018, validate on 2019–2022, test on 2023–2025. Use prior history for rolling features, drop warm-up rows and keep each decision, execution and reward within one period. Fit any scaling on training data only. Freeze settings before test evaluation.
- At close t observe trailing 1-, 5-, 20- and 60-session returns, 20-session return volatility and current position. Label the date bull if the 60-session return exceeds 5%, bear if below −5%, otherwise sideways. Use labels only for split scoring and reporting. All policies see identical features.
- Choose cash (0) or fully invested (1) at close t. Execute at open t+1. The existing position earns the overnight return. Deduct 0.1% of portfolio value per switch at the open. The new position earns the open-to-close return. Reward is log portfolio growth from close t to close t+1. Next state uses that close and the new position. Cash earns zero. No borrowing, shorting, market impact or terminal liquidation. Start each trajectory and evaluation period in cash with NAV 1.
- Build one fixed training dataset from four simulated policies on the same dates, cash, buy-and-hold, positive 20-session momentum and seeded random binary actions. Store state, action, reward, successor, trajectory, date, regime, block and episode boundary. Never link separate trajectories or periods. Treat the period end as a time limit with a valid final observation. No new samples during learning.

## 4. Three trained methods

| Method | Training rule |
|---|---|
| Standard CQL | Ordinary discrete [Conservative Q-Learning](https://arxiv.org/abs/2006.04779) on all sampled rows. |
| CQL + simplified ADS | Choose the held-out block with highest prediction error after a temporary CQL update on the other blocks. Train on both the inner and held-out objectives. |
| CQL + regime-aware ADS | Same procedure, adding a regime-divergence bonus only when selecting the held-out block. |

Use one small two-action Q-network, a target network and the same discrete CQL loss for all methods. Add the conservative term, mean log-sum-exp over both action values minus the mean value of the logged actions, to squared TD error. Use a detached greedy target and deterministic greedy evaluation. Binary actions remove the need for a continuous actor and make both action values directly available.

Follow the [implementation plan](reports/reproduction_plan.md) for the candidate search and first-order update. The ADS variants must share all code, initialization, data, candidate draws, loss, optimizer, update count and evaluation rules. The sole configuration difference is the regime bonus coefficient. No regime input to the network. The internal held-out block always comes from training dates.

### Deliberate simplifications

Replace continuous exposure and actor-critic CQL with binary positions and discrete CQL. Use close-to-close accounting with next-open execution so each reward is available at the next decision. Replace GMM strata, persistent pools and iterative per-example gradient ranking with five temporary block candidates. Use a first-order update and fixed CQL penalty instead of full meta-gradients and the Eq. 10 blend. The project does not isolate the effect of blocks alone. Skip additional assets, methods, walk-forward folds, hyperparameter sweeps, statistical significance tests and benchmark replication.

## 5. Evaluation and deliverables

Use three paired seeds (0, 1, 2) and one small network. Save per-update training losses and plots for every run. Treat 2,000 updates as an initial budget. Assess convergence using training curves and external validation, adjusting the shared duration before opening the test results if needed. Never use test performance to select a seed, model or setting.

Include Buy-and-Hold as an untrained reference under identical dates, initial cash, next-open entry fee and final marking. Check regime counts and coverage on eligible 2023–2025 decisions before interpreting performance. Flag sparse groups, withhold unsupported conclusions and never move the test period based on results.

Report net annualized compounded return, annualized Sharpe (252 sessions, zero cash rate), maximum drawdown and mean net daily return by decision-date regime with counts. Show each seed and mean across seeds, one comparison table and an equity plot. Discuss transaction costs, sample size, shared price history and limitations. Do not imply independent markets or guaranteed outperformance.

Deliver a small runnable implementation, correctness tests, a short README with actual commands and dependencies, saved settings and returns, and a concise course report explaining the paper, limitation, adaptation, evidence and conclusion.

## 6. Approval checkpoints

1. Paper understanding and revised course plan.
2. Small synthetic checks of discrete CQL and both splitters, replacing benchmark reproduction.
3. SPY data, trading simulator and fixed offline dataset.
4. Integrate the three methods and run a short training and validation pilot.
5. Freeze settings, run the three-seed comparison and evaluate the test period once.
6. Final course report and documentation.

Do not begin the next checkpoint without explicit approval.
