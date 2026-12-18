# Research progress

## 2026-12-17 | Task B complete

[Results and reproducible figures](artifacts/tasks/B/TASK_B_RESULTS.md) cover 18 ADS runs and three local CQL controls. All 21 final models were frozen. The training checks covered 42,000 updates, 84 validation observations and 90 gradient probes. Mean training losses decreased, but validation performance fluctuated. No checkpoints were substituted. The test replay checked 15,771 learned decisions and 78,855 counterfactual inputs. The freeze and test hashes passed verification.

At 0.05, relative gradient differences reached 12.89% and 12.01% for Simplified and Regime-aware ADS. Shared-state action agreement with CQL still exceeded 96% on average for each variant. Every learned policy entered at least three times and exited at least twice. Regime-aware ADS at 0.05 averaged 16.59% net annual return versus 16.52% for CQL, with mixed paired changes. This gives no consistent performance gain. Stage 6 and Task C remain untouched.

## 2026-12-17 | Task B on the redesigned A2 behavior mixture

The group requested a change after reviewing Task A. B now uses the saved A2 mixture with unit CQL penalty. Task C stays independent. The comparison remains exploratory because 2023–2025 has already been examined. The local branch is `experiment/ads-inner-lr` from `32c4e14`.

- The A2 dataset, prices, scaler and three draw files matched the A2 configuration hashes. No new offline samples were generated. The original five-action test still called the API from before Task A. Updated it for the new pool return value and explicit bonus. All 19 tests passed, including zero-rate gradient equivalence, tiny and larger rates, and unchanged updates with logging enabled.
- Replayed CQL for all seeds under local Torch 2.14.1+cpu. A2 records 2.15.0. The final 2019–2022 paths differ on 25, 26 and 3 of 1,007 decisions respectively. Only 6, 5 and 2 disagreements occurred at matching starting exposures (absolute tolerance 1e-10). The environment comparison cannot isolate version effects. Use the three local CQL runs as controls. Preserve A2 separately.
- The [protocol](artifacts/tasks/B/config.json) fixes three inner rates for both ADS variants, three matched seeds and all final 2,000-step checkpoints. Check training and external validation before evaluating the full frozen set. No test-based ranking or retuning.

## 2026-12-14 | Policy audit complete and group handover ready

- The [unchanged audit record](POLICY_AUDIT.md) covers 18 checkpoints over 751 dates each. All 13,518 selected targets matched simulated executions. The audited paths showed no execution or evaluation bug. Across both grids there were 15 entries, four exits and no fractional rebalances.
- Joint endpoint persistence was 6,707/6,759 (99.23%) for binary and 6,754/6,759 (99.93%) for five actions. Every fully invested five-action probe stayed invested. Expanding the grid alone did not resolve persistence. The behavior mixture, conservative loss and fees are possible contributors. Their causal roles remain unresolved.
- [The handover](IMPROVEMENTS.md) assigns three independent proposals from the original five-action baseline. A crosses dataset redesign with CQL strength, B varies ADS inner adaptation and C broadens chronological coverage. The alternative calendar counts describe dates only. There are no new model results.
- [The tool guide](VISUALIZATION.md) separates compatible plotting configurations from the fixed audit paths and lists required adaptations. [README](README.md) links the relevant records. This documentation pass used existing evidence only. No algorithms, datasets, checkpoints or original results changed. No follow-up training or Stage 6 work began.

## 2026-12-14 | Exploratory five-weight sensitivity completed after Stage 5

This user-approved extension reuses the already observed 2023–2025 period. It is exploratory. No new tuning, no independent confirmation, no Stage 6. All 73 original artifacts matched [pre-run SHA256 hashes](artifacts/five/binary_before.json). The binary source, dataset and results remain unchanged.

- [Protocol and commands](artifacts/five/protocol.md) · [fractional accounting](src/five.py) · [five-output learner and runs](five_runs.py) · [evaluation](five_evaluate.py) · [comparison](five_compare.py).
- Actual close exposure enters the policy. Overnight drift determines open pretrade weight. Charge 10 bp per unit of absolute target adjustment, allocate remaining NAV at the target, and mark to close. Terminal marking, scaler, dates and block schedules remain fixed. All three deterministic behavior trajectories match binary states, successors and rewards. The random trajectory uses all five weights. Of 13,840 eligible rows, the [target counts](artifacts/five/coverage.csv) were 5,345 / 665 / 710 / 683 / 6,437. Every regime contains every target and [all 25 target pairs](artifacts/five/transitions.csv) occur at least 122 times. Interior actions are still underrepresented.
- [17 tests passed](artifacts/five/tests.txt). Three seeds × three methods × 2,000 updates. Replayed [validation](artifacts/five/validation.csv) from final checkpoints before [freezing](artifacts/five/freeze.json). Models, plots and logs live under artifacts/five/main/{0,1,2}. [Losses](artifacts/five/training.csv) stayed finite. Average CQL penalty rose from about 0.496 to 1.010 with the larger log-sum-exp action set. TD MSE was about 0.622 after unchanged reward scaling. Loss magnitudes across action sets are not directly comparable. The regime bonus changed 875/6,000 winners (14.58%). All final validation action counts matched within seeds. Only seed 0 used an intermediate weight, 75% for one validation day in each method.
- [All nine test runs](artifacts/five/test/scores.csv) selected only endpoints on all 6,759 decisions. Four never traded and five entered once. [Independent ledger checks](artifacts/five/comparison.log) passed for all 18 binary and five-action paths. Buy-and-Hold NAV matched the original benchmark. No seed was removed from mean returns, exposure or drawdown. Zero volatility leaves Sharpe undefined, so a full three-seed mean Sharpe is unavailable for each five-action method.
- [Comparison](artifacts/five/means.csv) · [individual paths and metrics](artifacts/five/comparison.csv) · [agreement](artifacts/five/agreement_summary.csv) · [figure](artifacts/five/comparison.png). CQL and simplified ADS were identical across the three seeds, annualized net return 7.94%, mean exposure 16.42%, annual turnover 0.224× NAV and mean maximum drawdown 4.22%. Regime-aware ADS returned 3.92%, with exposure 8.17%, turnover 0.112× and drawdown 2.11%.
- ADS agreement fell from 99.956% to 91.744%. The 186 differing dates trace to one seed-1 decision at the April 4, 2025 close. Simplified ADS entered on April 7 while regime-aware ADS stayed in cash through year-end. The two methods differed once in 2,068 observations with equal starting positions. Changing action count also changes behavior support and the conservative penalty. There is no evidence here that a finer grid produced meaningful fractional allocation. Stop for review.

## 2026-12-14 | Stage 5 completed | Stop for review

Stages 3–5 are complete. No Stage 6 work or final report. [Commands](artifacts/spy/commands.txt), [training summary](artifacts/spy/training.csv), [validation](artifacts/spy/validation.csv), [freeze](artifacts/spy/freeze.json), [per-seed scores](artifacts/spy/test/scores.csv), [averages](artifacts/spy/test/means.csv), [coverage](artifacts/spy/test/coverage.csv), [equity](artifacts/spy/test/equity.png) and [diagnostics](artifacts/spy/test/diagnostics.png). Raw logs, schedules, configs, weights and loss plots are in artifacts/spy/main/{0,1,2}. Daily decisions and net returns are in artifacts/spy/test. Raw prices and derived offline data stay local.

One frozen holdout pass, 751 eligible decisions. A separate [cash and shares ledger](artifacts/checks/ledger.txt) reconstructed all ten saved paths, costs, metrics and decision-date labels without re-running policies. Both ADS variants shared initialization, dates, budget, target schedule, normalized TD scoring and first-order update. Only the ranking bonus differed.

| Test method | Annual net | Sharpe | Max drawdown | Invested |
|---|---:|---:|---:|---:|
| Buy-and-Hold | 22.92% | 1.421 | 18.76% | 100% |
| CQL | 5.31% | 0.797 | 4.83% | 15.22% |
| Simplified ADS | 5.26% | 0.745 | 5.56% | 15.67% |
| Regime-aware ADS | 6.04% | 0.860 | 4.83% | 15.62% |

Three-seed arithmetic means except the single reference. The average across-candidate range was 1.793 for normalized prediction error and 0.482 for normalized JS in regime-aware training. Comparing the same weights and candidates with and without the bonus, it changed 648 of 6,000 winners (10.8%). Selected mean JS was 0.444 versus 0.396 in simplified ADS. Changes in training partitions translated into only [one different test action](artifacts/spy/test/differences.csv) across 2,253 matched ADS decisions. On seed 1 the April 3, 2025 decision delayed entry from April 4 to April 7. Both exited April 10. Seeds 0 and 2 were identical between ADS variants. This is too little evidence for a reliable advantage.

Bull, sideways and bear labels covered 400, 304 and 47 dates. Six bear runs included one of 26 dates. All three learned methods had the same mean daily returns on bull and sideways dates. The ADS difference is concentrated in the sparse bear group. All learned policies remained in cash throughout 2023–2024 and switched only 1–3 times per test path. Reduced drawdown coincides with low exposure. One historical path, sparse switches, correlated observations, adjusted execution prices, fixed costs and sensitivity to initialization limit interpretation. No further tuning or test-driven changes. Await review before Stage 6.

## 2026-12-14 | Stage 5 pre-test decision

All nine runs completed with finite losses. [Training windows](artifacts/spy/windows.csv) show noisy target cycles. From steps 1,001–1,500 to 1,501–2,000 the mean loss change per run was within 2.3% in magnitude. [Validation](artifacts/spy/validation.csv) Sharpe fluctuated without a consistent late improvement. Keep the initially planned 2,000 steps for every seed and use all nine final checkpoints. Do not select an earlier high score. Optimization is numerically stable but policy convergence is uncertain. No sweep or extension. Freeze model, data, code and evaluation hashes before the 2023–2025 pass.

## 2026-12-14 | Stage 4 validated

[Integration](experiment.py) and [pilot](artifacts/spy/pilot/0/validation.csv) used 100 real steps per method with seed 0. All three generated the same validation actions (91.76% invested, 23 switches, Sharpe 0.9934). The regime bonus changed the winner against an error-only comparison on the same parameters in 12/100 draws. Mean regime-aware TD MSE 0.6175 and penalty 0.6516 have comparable magnitudes after scaling. No adjustments made for performance. [14 tests passed](artifacts/checks/pilot.txt), including checkpoint replay and metric checks. Proceed to nine 2,000-step runs. Review training and validation stability before freezing checkpoints. Test returns remain unopened.

## 2026-12-14 | Stage 3 validated

Approval covers Stages 3–5 in sequence, with validation before each transition. Stage 6 remains on hold. [Snapshot manifest](data/snapshot.json) and [audit](data/audit.json) record the adjusted Yahoo Finance SPY download, 5,283 exact XNYS sessions, 84 dividend dates and no split events. One OHLC comparison differed by 1.42e-14 due to rounding. Audit tolerance is 1e-9, prices unchanged. Local calendar dependencies are in .deps. Network restrictions required approved external access.

[Simulator and data](src/market.py) use overnight drift on the prior position, a 10 bp switch fee and intraday growth on the new position. Train-only feature statistics, valid successors and time limits are saved. The four trajectories span 3,462 training decisions each. Use 173 complete blocks (13,840 rows) and exclude the last two dates from sampling. [Four tests passed](artifacts/checks/market.txt) including hand calculations, future perturbation, session audit, independent trajectory replay and boundary checks. No test performance inspected. Next is the 100-step validation pilot. Training log reward SD is 0.00795, so use percentage points (100 × log reward) to bring the target into a comparable numerical range with the unit conservative penalty. Portfolio returns stay unscaled.

## 2026-12-13 | Stage 2 complete | Awaiting Stage 3 approval

The course plan was approved. Only synthetic data was used. No SPY access, trading simulator or financial experiment occurred. The upstream checkout remains clean.

### Implementation and checks

- [Learning module](src/learning.py) implements discrete CQL and one shared first-order ADS path. Each candidate uses the same live weights and frozen target. Temporary weights are functional tensors. The winning loss combines 80% training CQL and 20% adapted held-out CQL. Detaching the temporary gradient preserves the direct weight path. Only one Adam step is applied. The optional JS bonus changes ranking only.
- [Tests](tests/test_learning.py) and [run instructions](README.md). First run had six passes and two test fixture errors from assigning to a frozen batch. Replacing the test batches fixed both without changing the learning rule. Final run passed all eight cases in 12.85 seconds on CPU.
- Verified hand-computed CQL and terminal masks, actual 320/80 partitions, date grouping, JS edge cases and a controlled change of winner, identical candidate starting weights, no optimizer or target contamination, order checks, greedy actions and target sync at step 100. Both variants matched an independent temporary SGD model's weighted gradients and differed from training-only and ordinary full-batch gradients. Setting the bonus to zero gave identical winners, gradients, Adam state and parameters for five updates even with altered labels.
- [Synthetic runner](synthetic.py) produced [CQL](artifacts/synthetic/CQL.csv), [simplified ADS](artifacts/synthetic/ADS.csv), [regime-aware ADS](artifacts/synthetic/Regime_ADS.csv) and [loss curves](artifacts/synthetic/losses.png). All 360 update records contained finite values. A second run reproduced all three CSV hashes exactly.

| Synthetic method | Mean full-batch CQL, first 20 steps | Last 20 of 120 |
|---|---:|---:|
| CQL | 0.706887 | 0.692471 |
| Simplified ADS | 0.706887 | 0.692468 |
| Regime-aware ADS | 0.706885 | 0.692462 |

The ADS runs selected different blocks on 87 of 120 draws. Their parameters evolve separately, so this count includes differences in model history. The curves nearly overlap. The largest absolute full-batch CQL gap from standard CQL was under 0.000026. With a small inner step, the weighted gradient can be close to ordinary CQL. Monitor the effect in the pilot. Loss decline alone does not establish convergence or financial value.

### Decisions and next gate

No algorithmic deviation from the approved simplification. Updated [agent.md](agent.md) and the [plan](reports/reproduction_plan.md) to include an untrained Buy-and-Hold reference, coverage checks on fixed 2023–2025 dates, saved losses and a provisional 2,000-update budget. Convergence and any common duration change must be assessed before test evaluation.

Stage 3 after approval will acquire and audit adjusted SPY data, build trailing features and labels, verify overnight and intraday accounting with fees, generate four fixed training trajectories and test causality, split boundaries, date alignment and reproducibility. No stage beyond Stage 2 is authorized yet.

## Archived revised course scope before coding

The revised [agent.md](agent.md) and [implementation plan](reports/reproduction_plan.md) govern future work. The instructor's requirements are paper explanation, a limitation, a financial adaptation and a fair comparison. The user explicitly removed full MuJoCo/D4RL reproduction. The inactive upstream splitter remains documented in the [paper notes](reports/paper_notes.md). It no longer blocks a clearly labeled simplified implementation.

| Stage | Current status |
|---|---|
| 1. Paper understanding and simplified plan | Revised for review |
| 2. Synthetic CQL and ADS correctness tests | Waiting for explicit approval |
| 3. SPY environment and offline dataset | Not started |
| 4. Integration and validation pilot | Not started |
| 5. Three-method comparison and test evaluation | Not started |
| 6. Course report and documentation | Not started |

Proposed choices include binary positions, next-open execution with close-to-close accounting, five candidate blocks and one shared first-order ADS update. The only difference between ADS variants is a regime-divergence coefficient of 0 or 1. Budget is three seeds and 2,000 main updates per run, subject to a short pilot. No code, market data, installations or experiments were added in this revision. Pending checks include action coverage, temporary update isolation, effect of the bonus, realistic cost accounting and causal date boundaries.

## Archived Stage 1 record before scope revision

The original stage names and proposed next steps below are historical only. The audit evidence remains applicable.

The governing specification is [agent.md](agent.md). Each stage requires explicit approval before the next begins.

| Stage | Status |
|---|---|
| 1. Paper understanding and reproduction plan | Review required. Method identity unresolved. |
| 2. Original paper reproduction and verification | Not started |
| 3. Financial data, trading environment and offline dataset | Not started |
| 4. Algorithm extension and preliminary experiments | Not started |
| 5. Full experiments, ablations and analysis | Not started |
| 6. Final research report and documentation | Not started |

### Work and evidence

- Reviewed the specification, [paper](reports/wang24aj.pdf), appendix and [official checkout](third_party/ADS/). PDF SHA256 `bf01a51c588aaf17fadbd87a3aab96aff4ceed71b8cdac25fb137dad8feb4a64`. Git HEAD `a5ff6bad5b56795a1f230eb6f5764393cd9892ca` on main, clean working tree. Sandbox network failures resolved by approved retrieval.
- Wrote [paper notes, diagram, code map and extension assessment](reports/paper_notes.md) and [Stage 2 decision and protocol](reports/reproduction_plan.md). Retained a [rendered Table 1 excerpt](reports/table1.png) for local verification.
- Checked 18 PDF pages by page count, visually verified Table 1 and matched Hopper entries from Tables 1 and 3 to notes programmatically. Checked local report links. Parsed all 41 Python sources without importing them. Found zero direct attribute calls to `update_subsets`. Git search confirmed a commented call in both main revisions. Trainer lines 87–125 show warm-up then random slicing. Policy lines 224–232 and 326–345 differ from Eq. 10.
- Published references only, normalized Hopper medium v2 scores of 59.1 ± 4.1 for CQL, 101.0 ± 6.0 for ADS and 91.3 ± 7.7 for the stochastic ablation. **No experimental results.** No dependency installation, smoke test, training, finance data access or source modifications.

### Decisions and unresolved issues

Raised the missing adversarial update immediately. Preserve the release for diagnostics. Do not call it verified ADS or assume Table 3 equivalence. Seek verified author code first. Independent reconstruction requires explicit review of Eq. 10, clustering, schedule and gradients. Other uncertainties include legacy environment support, forced GPU index, missing license text, evaluation dispersion, and whole-block feasibility under stratum quotas. No deviation from the specification in Stage 1. The suggested launcher alone cannot establish the required reproduction.

Next gate requires approval of Stage 2 and the handling of the discrepancy. Follow the linked protocol for provenance, branch and gradient checks, paired Hopper runs and reporting. Halt on a fundamental issue or unsuccessful reproduction. Do not proceed to Stage 3 without separate approval.
