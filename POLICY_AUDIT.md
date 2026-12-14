# Policy audit | Why SPY positions persist

**Finding.** The frozen networks themselves choose persistent positions. I found no forced holding, skipped decisions, action masking or execution mismatch in the tested paths. On the same date with identical market features, changing just the initial exposure from cash to fully invested flipped the greedy target from cash to fully invested in **99.23% of binary** and **99.93% of five-action** checkpoint–date pairs. All five-action checkpoints stayed fully invested in every fully invested probe. This explains how a late entry can persist through the end of the sample.

The result establishes strong dependence on the position input. It does **not** identify which part of training caused it or show that these policies are optimal. This is a retrospective audit of the existing 2023–2025 data, with no training, parameter changes, additional performance experiments or model selection.

## 1. Decision and execution audit

There are 752 observed sessions in this interval. Each path has 751 decisions from January 3, 2023 through December 30, 2025. December 31, 2025 supplies the final execution and close. There is no further eligible next open within the period. All paths start in cash. Open positions are marked to market at the end with no forced liquidation.

| Question | Evidence and result |
|---|---|
| Is there a fresh daily decision? | [Binary evaluation](experiment.py#L33) scores both possible current exposures for every date in one batch. [Binary simulation](src/market.py#L89) selects the relevant row each day. [Five-action evaluation](five_runs.py#L39) calls the network inside the [daily loop](src/five.py#L81). Forward hooks verified the input shapes and 751 five-action calls per policy. A batched binary call still gives a distinct score vector for every date and position. |
| Are inputs current and causal? | Independently recomputed 1/5/20/60-session returns and 20-session sample volatility from adjusted trailing closes, checked training-only scaling through 2018 and matched the five model features to within 0.000002. Exposure equals risky market value divided by wealth at the decision close. The next open never enters that decision's features. Decision-date regime labels matched all paths. |
| Does the policy choose freely? | [Greedy selection](src/learning.py#L116) uses maximum Q along the action dimension. Independent NumPy argmax matched every saved target and five-action ID. No exact top-two ties occurred on the grid probes. The prior position is a state variable, with no rule requiring it to be repeated. |
| Does the order reach the correct open? | Each recorded execution date is the next actual session. Reconstructed cash and share balances using adjusted open and close prices independently of the simulator. Verified the old exposure, absolute turnover, fees, returns and NAV. Inverted intraday drift using end exposure or the next observation to infer the target at the open. For the last binary row, used old position and turnover. All **13,518 / 13,518** selections matched simulated fills. Maximum absolute NAV discrepancy was below $3\times10^{-15}$ per initial unit. |
| Are trades and costs recorded? | Checked entry, exit and rebalance labels against the [chart code](visualize.py#L72) and all six saved trade CSVs. The trade records contain dates, targets and turnover. Event labels are derived from these fields. There is no independent broker fill feed. |
| Could the evaluator be preventing exits or fractional trades? | As a separate control, passed scripted score vectors through the original evaluation functions using the same prices. Every ordered pair of consecutive targets was honored, including all **4/4** binary and **25/25** five-action pairs. The five-action control produced 120 entries, 120 exits and 450 other rebalances. The independent ledger and event label checks passed. These are test cases only. |

At the next open the old position first earns the overnight return. If its drifted exposure is $u$ and the selected target is $a$, the simulator charges $0.001|a-u|$ of pre-trade wealth and allocates the remainder at $a$. The next close determines the next exposure. An entry goes from zero to positive, an exit from positive to zero, and any other nonzero adjustment is a rebalance. The threshold for charting a trade is $10^{-10}$ in turnover. A fractional target can require a rebalance even when repeated. See [five-action settlement](src/five.py#L22) and [binary growth](src/market.py#L63).

### Counts for every saved policy

All dates below are **execution dates in 2025**. Each row matched 751 of 751 decisions. “Long days” counts positive targets after opening trades. No policy held a positive target in 2023 or 2024.

| Targets | Method | Seed | Entry | Exit | Rebalance | Long days | Opening trades in order |
|---:|---|---:|---:|---:|---:|---:|---|
| 2 | CQL | 0 | 1 | 0 | 0 | 162 | May 12 in |
| 2 | CQL | 1 | 1 | 1 | 0 | 3 | Apr 7 in, Apr 10 out |
| 2 | CQL | 2 | 2 | 1 | 0 | 178 | Apr 4 in, Apr 29 out, May 12 in |
| 2 | Simplified ADS | 0 | 1 | 0 | 0 | 162 | May 12 in |
| 2 | Simplified ADS | 1 | 1 | 1 | 0 | 4 | Apr 4 in, Apr 10 out |
| 2 | Simplified ADS | 2 | 1 | 0 | 0 | 187 | Apr 4 in |
| 2 | Regime-aware ADS | 0 | 1 | 0 | 0 | 162 | May 12 in |
| 2 | Regime-aware ADS | 1 | 1 | 1 | 0 | 3 | Apr 7 in, Apr 10 out |
| 2 | Regime-aware ADS | 2 | 1 | 0 | 0 | 187 | Apr 4 in |
| 5 | CQL | 0 | 0 | 0 | 0 | 0 | None |
| 5 | CQL | 1 | 1 | 0 | 0 | 186 | Apr 7 in |
| 5 | CQL | 2 | 1 | 0 | 0 | 184 | Apr 9 in |
| 5 | Simplified ADS | 0 | 0 | 0 | 0 | 0 | None |
| 5 | Simplified ADS | 1 | 1 | 0 | 0 | 186 | Apr 7 in |
| 5 | Simplified ADS | 2 | 1 | 0 | 0 | 184 | Apr 9 in |
| 5 | Regime-aware ADS | 0 | 0 | 0 | 0 | 0 | None |
| 5 | Regime-aware ADS | 1 | 0 | 0 | 0 | 0 | None |
| 5 | Regime-aware ADS | 2 | 1 | 0 | 0 | 184 | Apr 9 in |

**Totals.** 15 entries, 4 exits and 0 other rebalances. Ten policies entered once and never exited. Four stayed in cash. Three entered and exited once. One exited and later re-entered. See [per-policy checks](artifacts/policy_audit/counts.csv), [19 trades](artifacts/policy_audit/events.csv), [daily selection and execution](artifacts/policy_audit/execution.csv) and [scripted controls](artifacts/policy_audit/forced_switches.csv).

## 2. Counterfactual position dependence

For each checkpoint and date, kept the five observed market features fixed. Scored current exposures 0 and 1 in binary models and 0, 0.25, 0.5, 0.75 and 1 in five-action models. This yields **47,313 Q vectors**. Each probe is independent of the preceding probe. They diagnose a policy function, without simulating a new market path or assigning hypothetical investment performance.

**Endpoint persistence** means that for the same model and day, cash maps to cash **and** fully invested maps to fully invested. Each grid has nine checkpoints × 751 dates. On these observations, the fraction of days where any change of starting weight changed the chosen target equaled the endpoint persistence rate. The two measures need not agree in general.

| Decision regime | Unique dates | Binary endpoint persistence | Five-action endpoint persistence |
|---|---:|---:|---:|
| Bull | 400 | 3,600 / 3,600 (100%) | 3,600 / 3,600 (100%) |
| Sideways | 304 | 2,724 / 2,736 (99.56%) | 2,736 / 2,736 (100%) |
| Bear | 47 | 383 / 423 (90.54%) | 418 / 423 (98.82%) |
| All | 751 | 6,707 / 6,759 (99.23%) | 6,754 / 6,759 (99.93%) |

The same dates recur across checkpoints. These counts are descriptive and do not represent thousands of independent market observations.

![Conditional policy choices compared with training behavior](artifacts/policy_audit/positions.png)

- From cash, binary policies entered on 30 of 6,759 probes. From full investment they exited on 22. Most opportunities never occurred on the actual path with the necessary starting position.
- From cash, five-action models entered on **5 of 6,759** probes, all on bear-labeled dates and all directly to 100%. From full exposure they stayed at 100% on **6,759 of 6,759**. Thus the two endpoints form a closed set on this sample. A strategy initialized at zero cannot reach a fractional holding here, even though the evaluator permits it.
- At 25% exposure, five-action models chose cash 97.81% of the time. At 75%, they chose full investment 98.03% of the time. At 50%, they chose cash 2,209 times, 25% on 97 occasions, 75% on 321 and full exposure on 4,132. They never chose 50%. This is attraction to the extremes rather than a general rule copying every input position. Exact grid probes are diagnostics, since real fractional positions drift.

![Q spread on identical market features with cash and fully invested inputs](artifacts/policy_audit/spreads.png)

The mean Q spread, invested minus cash, changes from **−0.620 to +1.007** for binary and **−1.175 to +1.522** for five actions. These are trained Q units. An individual five-action spread does not determine which of all five scores wins. The counts above use the full argmax.

![Position persistence by decision-date market regime](artifacts/policy_audit/regimes.png)

For example, on April 4, 2025, starting from cash, seed-1 five-action Simplified ADS favored full exposure by 0.00361 over cash. Regime-aware ADS favored cash by 0.00538. After the April 7 open their starting positions differed. This one disagreement persisted for 186 realized targets. The [shared-state agreement data](visualizations/five_agreement.csv) separate that initial difference from its consequences.

**Numerical evidence.** [Binary Q vectors](artifacts/policy_audit/q2.csv) · [five-action Q vectors](artifacts/policy_audit/q5.csv) · [conditional choices by policy and regime](artifacts/policy_audit/counterfactual_matrix.csv) · [daily dependence](artifacts/policy_audit/daily_dependence.csv) · [summary](artifacts/policy_audit/dependence.csv). Each Q column follows ascending target order. Vector versions of the [matrices](artifacts/policy_audit/positions.pdf), [Q spreads](artifacts/policy_audit/spreads.pdf) and [regime figure](artifacts/policy_audit/regimes.pdf) are available.

## 3. What the offline data encourages

I examined the actual eligible training pool, 3,460 decisions per behavior × 4 behaviors = 13,840 transitions per grid. This excludes the two trailing dates outside complete blocks. Treat each trajectory separately. Consecutive target comparisons exclude initial entry, leaving 3,459 pairs per behavior. The table below measures repeating the **target**, not executing zero trades.

| Behavior | Binary repeat rate | Five-action repeat rate |
|---|---:|---:|
| Cash | 100% | 100% |
| Buy-and-Hold | 100% | 100% |
| Momentum | 90.05% | 90.05% |
| Seeded random | 50.62% | 20.56% |
| Pooled | 85.17% | 77.65% |

For conditional distributions, assign the actual close exposure to the nearest grid weight. Each such label matched the preceding target in the saved pool, including an initial cash label. Fractional drift means that a repeated target can differ from actual current exposure. Exact exposure agreement within $10^{-8}$ was 74.55% for the five-action pool.

| Current position | Offline next target | Learned target with identical position input |
|---|---|---|
| Binary cash | 83.91% cash | 99.56% cash |
| Binary invested | 86.24% invested | 99.67% invested |
| Five-action cash | 86.05% cash | 99.93% cash |
| Five-action invested | 88.78% invested | 100% invested |

The table compares training behavior and test probes on different dates. It is evidence of a plausible mechanism, not a direct causal estimate. For all five-action intermediate position groups, the random behavior alone supplies observations. Each possible next target accounts for about 17–23% within those groups. Such states offer much weaker evidence for a preferred next action.

[Transition matrices](artifacts/policy_audit/offline_matrices.csv) include counts, denominators and conditional probabilities for close position → target, target → next target and close position → next close position, pooled and by behavior. Blank probabilities mean absent support. [Persistence statistics](artifacts/policy_audit/offline_persistence.csv) include exact holds and mean exposure gaps.

## 4. Diagnosis and recommendations

The strongest conclusion is **learned endpoint persistence**. The execution logic can switch, and the checkpoint scores reproduce the long holds. The offline behavior mixture makes current exposure a strong predictor of the logged action. The [CQL term](src/learning.py#L49) favors logged actions relative to alternatives, and transaction costs give a real incentive to avoid switches. Those are plausible contributors. This audit cannot isolate the effects of regularization, reward, coverage, optimization or market conditions. It cannot establish that persistence will continue on new dates.

If the proposed A–C tasks do not resolve the behavior:

1. **Report it explicitly.** Show cash-only seeds, entry counts, endpoint persistence, exposure and net performance together. Leave zero-volatility Sharpe undefined. A low drawdown from never investing does not demonstrate successful risk control.
2. **Localize what changed.** Compare identical-state Q margins and switch opportunities, then actual paths. If gradients or internal splits change but margins rarely cross a decision boundary, explain why realized policies still agree. If just one decision differs, show how many later differences come from changed holdings.
3. **Treat training support as a limitation.** Show the conditional matrices alongside the policy probes. If future work is separately approved, a controlled comparison with better coverage of exits and fractional positions could test the behavior-mixture explanation. Preserve the current results and use a new evaluation protocol.
4. **Avoid forcing activity.** Do not impose minimum exposure, arbitrary exits or test-driven penalty changes to make curves look active. An inconclusive course result is acceptable.

## Reproduction

Run `python -B policy_audit.py` from the project root in the existing environment. The [audit script](policy_audit.py) verifies both freeze manifests, loads the 18 final weights on CPU in inference mode and regenerates only [audit outputs](artifacts/policy_audit/). Files named `scripted2.csv` and `scripted5.csv` are evaluator controls, not trained results. The original experiment files, source algorithms, data and visualization outputs remain unchanged.
