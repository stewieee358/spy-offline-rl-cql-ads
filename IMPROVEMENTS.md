# SPY offline RL | Group experiment handover

**Choose one task.** Start from the completed five-action experiment in a separate working copy. Task A crosses two factors. B and C each change one setting independently. The tasks can run in parallel. No combined model is required. All three are **proposals**. The 18 original main runs and the completed [policy audit](POLICY_AUDIT.md) are the evidence base. No follow-up models have been trained.

| Member | Question | Change | Suggested branch | New output root |
|---|---|---|---|---|
| [A](#task-a) | Does persistence depend on the penalty, behavior mixture or both? | CQL-only 2 × 2 | `experiment/cql-data` | `artifacts/tasks/A/` |
| [B](#task-b) | Does a tiny inner step make ADS nearly equivalent to CQL? | ADS inner learning rate | `experiment/ads-inner-lr` | `artifacts/tasks/B/` |
| [C](#task-c) | Does a longer evaluation window give better regime coverage? | Chronological split | `experiment/regime-coverage` | `artifacts/tasks/C/` |

Read the [baseline](#baseline), [shared setup](#setup), your task, and the [run and visualization instructions](#run). The [figure index](visualizations/index.md) links to each chart and its numerical data. The test dates have already been studied. Treat every follow-up as exploratory, including the expanded dates in C.

<a id="baseline"></a>
## 1. What the project does

### Paper and course adaptation

Wang et al., [Improving Generalization in Offline Reinforcement Learning via Adversarial Data Splitting](https://proceedings.mlr.press/v235/wang24aj.html), ICML 2024, study learning from fixed data. A critic can overvalue actions rarely present in the data. Strong restrictions can also undervalue useful neighboring actions. The authors simulate shifts inside the dataset, train the model to generalize across difficult splits, and adversarially update membership. Contributions include a minimax formulation, an alternating optimization procedure, a generalization bound under assumptions including independent source samples, and experiments across offline RL methods. The bound does not guarantee better trading returns.

See the [paper](reports/wang24aj.pdf), Eqs. 5–10, Fig. 3 and Appendix A, and the [source audit](reports/paper_notes.md). The [released CQL trainer](third_party/ADS/offlinerlkit/policy_trainer/mf_policy_trainer_data_clip.py) at commit `a5ff6bad5b56795a1f230eb6f5764393cd9892ca` has its adversarial refresh call and stratum initialization commented out. The active path slices random batches after warm-up. The [released loss](third_party/ADS/offlinerlkit/policy/model_free/cqlbatasplit1.py) also differs from Eq. 10. Our **simplified adaptation** uses discrete CQL, temporary calendar blocks and first-order gradients. It omits the paper's GMM strata, persistent splits, iterative per-example gradient ranking, continuous actor and Eq. 10 blend. We did not reproduce D4RL.

Financial returns are serially dependent. Nearby observations share much of their lookback history. High prediction error may identify noise rather than a different market regime. Grouping the same dates across all behaviors prevents duplicate dates on opposite sides of a split. A regime bonus encourages different market compositions. Neither measure makes blocks independent.

### Data, decisions and costs

- **Prices.** Daily SPY from Yahoo Finance via yfinance, adjusted open and close, 2005–2025 inclusive. Use the saved [snapshot manifest](data/snapshot.json) and [audit](data/audit.json). No refetch for comparisons. [Feature and period code](src/market.py) uses 60 warm-up sessions, the training mean and sample standard deviation for five features, and slices each period before constructing successors.
- **State at close $t$.** Standardized trailing 1-, 5-, 20- and 60-session simple returns and 20-session daily return volatility, plus the current unscaled risky weight. Regime labels stay outside the network. With $R_{60,t}=C_t/C_{t-60}-1$, label bull above +5%, bear below −5%, sideways otherwise, including ties. Codes 0, 1, 2 mean bear, sideways, bull.
- **Actions.** Binary targets are 0 and 1. All follow-ups use [five targets](src/five.py) $a\in\{0,0.25,0.50,0.75,1\}$. The network outputs five Q-values. The dataset stores integer indices 0–4. A daily path stores the chosen fraction in `action` and the index in `id`.
- **Timing.** Decide at close $t$, execute at open $t+1$, mark at close $t+1$. With old close exposure $w$, overnight factor $n=O_{t+1}/C_t$ and intraday factor $d=C_{t+1}/O_{t+1}$, [`settle`](src/five.py) computes

$$
b=1-w+wn,\qquad u=wn/b,\qquad \tau=|a-u|,
$$
$$
G=b(1-0.001\tau)(1-a+ad),\qquad w'=\frac{ad}{1-a+ad}.
$$

The old holding earns the opening gap. Pay 10 bp per unit of exposure adjustment, including first entry. Allocate remaining wealth to the target. An unchanged fractional target may require a trade after drift. Start each path in cash with NAV 1. No borrowing, shorting, market impact, cash yield or final sale. Store $\log G$, train on $100\log G$, evaluate on unscaled $G-1$. Future prices enter settlement only.

- **Fixed data.** Four training trajectories use cash, buy-and-hold, positive trailing 20-session momentum (0 or 1) and uniform random targets (NumPy seed 42). They share one market history. The original 3,462 decisions yield 13,848 transitions. The sampled pool uses 173 complete 20-session blocks and excludes two trailing dates, leaving 13,840 rows. Time limits have valid successors and permit bootstrapping. Keep the market path, behaviors and preprocessing rules unchanged.

### How the three learners differ

[`src/learning.py`](src/learning.py) contains the update. [`FiveLearner`](five_runs.py) supplies the five-output network and inherits `Learner.step`. [`experiment.py`](experiment.py) supplies `METHODS`, `SCALE` and `metrics`.

1. **CQL** (`CQL`, bonus `None`) takes one discrete [Conservative Q-Learning](https://arxiv.org/abs/2006.04779) update on all 400 sampled rows.
2. **Simplified ADS** (`ADS`, bonus 0) considers each of the five drawn blocks as an internal validation set $V$ of 80 rows. Temporarily adapt on the other four blocks $T$ of 320 rows. Choose the candidate with largest post-adaptation validation TD mean squared error.
3. **Regime-aware ADS** (`Regime_ADS`, bonus 1) uses the same candidates and update. Only the ranking changes. For validation MSE $e_i$ and train/held-out regime histograms $p_i,q_i$, maximize

$$
s_i=\frac{e_i}{\mathrm{mean}_j(e_j)+10^{-8}}+\lambda\frac{\mathrm{JS}(p_i,q_i)}{\ln 2}.
$$

Count each date once, smooth counts by $10^{-8}$ per category and break ties by first candidate. The bonus does not enter the learning loss. Both ADS methods use the selected adapted validation gradient in the real update. These internal validation blocks always lie within training. The external validation years are reserved for model assessment.

### Reference settings before task-specific changes

| Item | Frozen five-action starting point |
|---|---|
| Dates | Train 2005–2018, validate 2019–2022, test 2023–2025. Only C changes dates. Only A changes behaviors or the penalty. |
| Model | 6 → 64 → 64 → 5, ReLU hidden layers, deterministic greedy evaluation |
| Optimization | Adam 0.0003, discount 0.99, detached greedy bootstrap, target copy every 100 real updates |
| Sampling | Five distinct 20-session blocks per update, all four behaviors per date, matched schedule within seed |
| Parameters | CQL coefficient 1.0, temporary step 0.001, fixed 0.8 training and 0.2 validation gradient weights, bonuses as above |
| Budget | Seeds 0, 1, 2, CPU, one thread, deterministic algorithms, 2,000 real updates per run, validation every 500. Use all final seeds. |

See a [saved configuration](artifacts/five/main/0/config.json), [example training log](artifacts/five/main/0/Regime_ADS.csv), [validation results](artifacts/five/validation.csv) and [freeze manifest](artifacts/five/freeze.json). The final budget was a course-wide comparison choice. Loss stabilization alone does not establish policy convergence.

### What happened in the 18 main runs

Two action grids × three methods × three separately trained seeds. The seeds are paired across methods and share prices. They are not independent market samples. The binary run used the original holdout. The five-action sensitivity study was designed after seeing those results. Buy-and-Hold is a single untrained reference.

| Grid and method | Cumulative net PnL on initial NAV 1 | Annual return | Sharpe | Max drawdown | Exposure | Annual turnover |
|---|---:|---:|---:|---:|---:|---:|
| Buy-and-Hold | 84.95% | 22.92% | 1.421 | 18.76% | 100.00% | 0.34× |
| Binary CQL | 16.79% | 5.31% | 0.797 | 4.83% | 15.22% | 0.67× |
| Binary Simplified ADS | 16.94% | 5.26% | 0.745 | 5.56% | 15.67% | 0.45× |
| Binary Regime-aware ADS | 19.32% | 6.04% | 0.860 | 4.83% | 15.62% | 0.45× |
| Five CQL | 26.58% | 7.94% | undefined | 4.22% | 16.42% | 0.22× |
| Five Simplified ADS | 26.58% | 7.94% | undefined | 4.22% | 16.42% | 0.22× |
| Five Regime-aware ADS | 13.09% | 3.92% | undefined | 2.11% | 8.17% | 0.11× |

Arithmetic seed means from [grid comparisons](artifacts/five/means.csv) and the [reference](artifacts/spy/test/means.csv). See [binary paths and scores](artifacts/spy/test/scores.csv), [five-action scores](artifacts/five/test/scores.csv), [binary equity](visualizations/binary_performance.png) and [five-action equity](visualizations/five_performance.png). Four five-action runs stayed entirely in cash. Only 2, 2 and 1 seeds respectively had defined Sharpe. Never silently drop cash-only seeds or treat their Sharpe as zero.

The binary ADS methods differed on one of 2,253 paired decisions. Five-action CQL and Simplified ADS agreed on all 2,253. The 186 differences between the five-action ADS variants followed one seed-1 entry on April 7, 2025. [Agreement counts](artifacts/five/agreement_summary.csv) and [fixed-state comparisons](visualizations/five_agreement.csv) distinguish a new decision from persistence of a previous position. Rare trades, concentrated exposure, adjusted execution prices, one price history and a small number of bear episodes limit interpretation. The three tasks address different possible explanations.

### What the audit established

The [original audit](POLICY_AUDIT.md) found no trading or evaluation bug in the audited paths. All **13,518 selected actions matched simulated executions**. Scripted controls exercised all four binary and all 25 five-action target pairs. The [18-policy ledger](artifacts/policy_audit/counts.csv) records 15 entries, four exits and zero fractional rebalances. Ten policies entered once and never exited. Four stayed in cash.

**Endpoint persistence** asks two questions about the same checkpoint and date, holding all five market features fixed. Would it stay in cash if given 0% exposure, **and** remain invested if given 100%? Both held on 6,707/6,759 binary probes (**99.23%**) and 6,754/6,759 five-action probes (**99.93%**). Every five-action network retained full investment in every fully invested probe (6,759/6,759). From cash, the only five departures went directly to full investment. Expanding the grid alone did not unlock fractional holdings along the observed paths.

[Position matrices](artifacts/policy_audit/positions.png) · [Q spreads](artifacts/policy_audit/spreads.png) · [Regime persistence](artifacts/policy_audit/regimes.png) · [Daily evidence](artifacts/policy_audit/daily_dependence.csv)

**Evidence about the data.** Consecutive targets repeated on 85.17% of binary and 77.65% of five-action training pairs. In the five-action pool, 86.05% of cash observations selected cash, and 88.78% of fully invested observations selected full investment. Only the random policy supplied intermediate targets, 2,058 of 13,840 rows. See [persistence by behavior](artifacts/policy_audit/offline_persistence.csv) and [conditional counts](artifacts/policy_audit/offline_matrices.csv).

**Hypothesis to test.** The position input predicts what the behavior policies logged. The conservative term may reinforce that association, while paying for turnover makes switching less attractive. Maximizing discounted log growth also gives no explicit diversification objective. These mechanisms could interact. The audit demonstrates dependence on current exposure but cannot apportion causes. Task A tests the first two factors at a fixed cost. None of the tasks isolates a causal fee effect.

<a id="setup"></a>
## 2. Set up parallel work safely

### Before editing

The supplied project root is a folder without its own Git history. The Git checkout under `third_party/ADS` is only the paper reference. Use three separate working copies of the **same** course snapshot. If the group has a project Git repository, branch from its common baseline commit with `git switch -c experiment/cql-data` or the corresponding branch in the opening table. Do not branch from another member's changes. Local ignored data, frozen weights, manifests and schedules must be present in each workspace or available read-only. Keep outputs separate.

Run from the project root in PowerShell. Use the tested Python 3.13.5 environment with CPU PyTorch 2.14.1, NumPy 2.1.3, pandas 2.2.3, Matplotlib 3.10.0, pytest 8.3.4 and PyMuPDF 1.26.7. The saved inputs avoid a fresh download.

```powershell
python -B -c "import json, pathlib, hashlib; p=pathlib.Path; d=json.loads(p('artifacts/five/freeze.json').read_text()); assert all(hashlib.sha256(p(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items()); print('Frozen five-action inputs verified')"
python -B -m pytest -q -p no:cacheprovider tests
python -B visualize.py --help
```

These are current commands. Check the original hashes **before** branch edits. The snapshot's manifests include Windows paths. Run from the Windows project root or normalize separators in a local reader. [Original execution record](artifacts/five/protocol.md) and [binary commands](artifacts/spy/commands.txt) explain provenance. Original run folders already exist. Do not rerun the original builders or training commands against them.

### Required isolation edits for each member

The following is a proposed small interface for future branch work. **The existing programs do not accept experiment overrides.** `five_runs.py` takes a seed, `five_evaluate.py` takes `freeze` or `score`, and paths, dates and several constants are embedded in code. Editing JSON alone cannot change the learner.

1. In your own copy, use a required environment variable `SPY_CASE` with the exact allowed folder names listed under your task. Reject unknown or missing cases in the task entry points before writes. Map the case name to its specified settings. Set the task output root **before importing or defining dependent paths** in `five_runs.py` and `five_evaluate.py`. Both must resolve the same `ROOT = Path("artifacts/tasks") / SPY_CASE` and task-local `LOCK` and `OUT`. Keep `BINARY` pointing at the original binary artifacts for read-only comparisons. Keep the original code and all baseline folders untouched in the common snapshot.
2. In `five_runs.train`, use the saved five-action seed config as a settings template. The current implementation loads the binary config, checks hashes of files including `src/learning.py`, then substitutes a five-action dataset. That startup check will reject intentional branch edits. Verify the unedited original first, retain the original manifest as provenance, verify unchanged data and draws separately, then construct **new** hashes for the actual branch scripts, price file, scaler, NPZ, local draws and any settings file. Remove assumptions about popping the binary dataset key when starting from a five-action template. Never overwrite original hashes or turn off checks.
3. For A1 and B, read `data/offline_five.npz` and verify it against [the original audit](artifacts/five/audit.json) in `pool()`. It currently reads `ROOT/audit.json`, so explicitly separate the read-only input location from the new output root. Save `schedule(173, 2000, seed)` as `main/SEED/draws.npy` under the case and verify exact equality with `artifacts/spy/main/SEED/draws.npy`. A2 and A3 share one redesigned file and audit with those same schedules. C creates its own data and draws. In both `pool()` and `five_evaluate.freeze()`, point to the correct input audit rather than assuming every output directory has its own `audit.json`. Save the effective config including case, actual coefficient and rate, dates, file hashes and `exploratory=true` before training.
4. In `five_evaluate.check_original`, keep reading [the original integrity record](artifacts/five/binary_before.json) from its fixed location. In `freeze()`, verify current case hashes, seed IDs, training lengths, saved validation actions and NAV. Save the selected checkpoints and hashes under the case. In `score()`, use this case's final models and test period once, checking cost-matched Buy-and-Hold. Keep the existing no-overwrite guards. `five_compare.py` assumes the original two grids and dates. Do not use its hardcoded paths for a new case.
5. A trains only `CQL` for each new cell. B and C use all three original method IDs. B can reuse the unchanged CQL files and validation rows if it verifies provenance and includes them in each case manifest. B and C never consume A's data, penalty or code edits. Do not count reused models as fresh evidence. Preserve the independent evaluation references and the input contract in section 6.

<a id="task-a"></a>
## 3. Task A — CQL regularization and offline behavior policy design

**Question.** How much of learned endpoint persistence is associated with the conservative penalty, the offline behavior mixture or their interaction? **Redesigning the data is required.** Start with five-action **standard CQL only**. ADS extensions are optional after this comparison.

| Cell | Offline behaviors | CQL coefficient $\alpha$ | Source or case | New runs |
|---|---|---:|---|---:|
| A0 | Original | 1.0 | Reuse [five-action CQL](artifacts/five/test/scores.csv) seeds 0, 1, 2 | 0 |
| A1 | Original | 0.1 | `A/A1` | 3 |
| A2 | Redesigned | 1.0 | `A/A2` | 3 |
| A3 | Redesigned | 0.1 | `A/A3` | 3 |

This gives 12 paired cell–seed observations with **nine additional runs** if A0's hashes and settings match. Use `artifacts/five/main/SEED/CQL.pt` and `artifacts/five/test/CQL_SEED.csv` directly for A0. Filter `CQL` in mixed-method tables. If the original control cannot be verified, document that before planning any replacement runs. The candidate 0.1 is an experimental contrast, not an optimum. Do not add a sweep.

### Why investigate this

For a logged transition $(s,a,r,s',d)$, $d$ denotes true termination, $r$ the scaled log reward, and $\bar\theta$ the detached target network. The implemented discrete loss is

$$
y=r+0.99(1-d)\max_b Q_{\bar\theta}(s',b),\qquad
L_D=\underbrace{\mathbb E_D[(Q_\theta(s,a)-y)^2]}_{\text{TD MSE}}+
\alpha\underbrace{\mathbb E_D\left[\log\sum_b e^{Q_\theta(s,b)}-Q_\theta(s,a)\right]}_{P_D}.
$$

For an individual observation the derivative of $P$ with respect to action score $Q_b$ is $\mathrm{softmax}(Q)_b-\mathbf{1}[b=a]$. Descent favors logged actions relative to alternatives. This can suppress rarely logged weights. The penalty does not intrinsically prefer cash. Lowering it may also let unsupported actions acquire inflated values.

The [training pool](artifacts/five/coverage.csv) contains 5,345 / 665 / 710 / 683 / 6,437 rows from 0% through 100%. Only random behavior supplied interior targets. No intermediate action was selected in 6,759 test decisions. See [target frequencies](visualizations/action_distribution.png), [regime breakdown](visualizations/five_action_shares.png) and [seed-1 Q heatmaps](visualizations/five_q_heatmap_s1.png). Mean raw penalty was about 1.010 against TD MSE 0.622 in the [five-action logs](artifacts/five/training.csv). Equal Q-values alone produce $\log K$ for $K$ actions. A higher five-action penalty than the [binary penalty](artifacts/spy/training.csv) does not prove excessive regularization.

### One fixed replacement mixture for A2 and A3

Keep the original four trajectories in A0 and A1. For the redesign generate exactly four new, separate trajectories starting from cash. Use the following proposed rules, fixed in advance. All inputs are **unscaled** trailing observations through the decision close from `src.market.features`. Returns and volatility below are decimal fractions. For four ascending thresholds, the action ID is the number of thresholds the signal equals or exceeds, with IDs 0–4 mapping to 0%, 25%, 50%, 75%, 100%. Use the reversed ID only where specified.

| Behavior | Causal signal and suggested allocation |
|---|---|
| Momentum | Bin `r20` at −0.04, −0.01, 0.01, 0.04. Increase exposure with trend strength. |
| Mean reversion | Bin `r5` at −0.02, −0.005, 0.005, 0.02. Use 4 minus the bin ID, buying more after recent losses. |
| Volatility | Bin `vol20`, the sample standard deviation of daily returns over 20 sessions, at 0.006, 0.010, 0.015, 0.025. Use 4 minus the bin ID, reducing exposure as volatility rises. |
| Random | Preserve the uniform integer draw from 0 through 4 with `np.random.default_rng(42).integers(5, size=n)`. |

For example, a 2% 20-session gain yields a 75% momentum target. A flat five-session return yields a 50% reversal target. Daily volatility of 1.8% yields a 25% target. These are transparent course defaults. Check coverage on training data before freezing the rules. Do not use test outcomes or choose thresholds to manufacture more favorable trades.

The goal is broader fractional, entry, exit and position-transition support. Verify this with counts, including empty cells. Fractional observations may increase even when coverage of an endpoint decreases. Do not presume the redesign improved the data. Keep Cash and Buy-and-Hold as **independent evaluation references** for all four cells, including A0. Neither is a learned arm. Use identical dates and initial NAV, with the usual next-open entry fee for Buy-and-Hold.

### Implementation and checks

1. In a task-local version of [`src/five.py`](src/five.py), keep `market`, `settle`, `close_weight`, the state construction and reward timing. Change only the behavior ID columns and trajectory names in `dataset` for the redesigned branch. Use the same training-only scaler, 3,462 decisions per trajectory, 13,848 transitions and 13,840 sampled rows. In `build` replace the assertion that the first three trajectories match the binary actions and rewards with checks on dates, exogenous features, regimes, blocks, timeout flags and unchanged random trajectory. Recompute holdings and rewards for each new behavior. Never copy endogenous fields from the original.
2. Build **once** into `artifacts/tasks/A/data/offline_five.npz` with its own `audit.json`, coverage and transition CSVs. A2 and A3 must reference this identical digest. A1 must match A0's original digest. Verify training boundaries, feature perturbation invariance, legal IDs, target drift and transaction costs with [tests/test_five.py](tests/test_five.py). Verify the 25 within-trajectory pairs, regime-by-position counts, entry/exit counts and total rows. Do not connect adjacent trajectories. Report sparse cells.
3. In [`src/learning.py`](src/learning.py), `losses` implicitly adds the penalty with weight 1. Add a default coefficient of 1.0 and multiply only $P_D$. Pass the effective value to the full-batch call in `Learner.step`. Initialize it in [`FiveLearner.__init__`](five_runs.py), which bypasses the parent constructor. Preserve defaults for existing callers. Keep `bonus=None`. Only if later extending to ADS, pass the same coefficient through both `candidates` loss calls and keep ranking MSE unweighted.
4. In `five_runs.train` and `five_evaluate.freeze/score`, use a task-local method mapping `{"CQL": None}` and record it in each new config. Adapt the inherited three-method config assertion before validation. Keep all seeds, block draws, target cadence, 2,000 updates, architecture, cost and reward units fixed. Record the actual `cql_weight`. Log raw $P_D$, the weighted `penalty = cql - td_mse` and TD MSE separately. A smaller weighted term alone is mechanical.
5. With zero Q-values and a zero target, check raw penalty $\log 5$ and total $\alpha\log 5$. At identical weights and targets, changing $\alpha$ must leave MSE unchanged. Compare the unit-weight first update against A0 on the same draw. Retain all checks on saved validation paths and costs. Preserve A0's files and place comparisons in the new task directory.

**Future commands after editing the branch.** Load the functions in [section 6](#run). Reserve `A/data` for the redesigned builder only. Keep its file distinct from the original when the case changes. The current unmodified builder writes to the baseline location and must not be used for this purpose.

```powershell
$env:SPY_CASE = 'A/data'
python -B -m src.five
if ($LASTEXITCODE) { throw 'Redesigned data checks failed' }
Start-StudyCase 'A/A1'
Start-StudyCase 'A/A2'
Start-StudyCase 'A/A3'
# Review training and validation for all cells and freeze the comparisons first.
Complete-StudyCase 'A/A1'
Complete-StudyCase 'A/A2'
Complete-StudyCase 'A/A3'
```

### Analysis and interpretation

For each metric $Y$, compute the following differences **within each seed**, then show the three paired values and their mean. Start with endpoint persistence. A negative change means less persistence, which is distinct from improving financial outcomes.

| Contrast | Calculation |
|---|---|
| Reduce the penalty | Original data $A1-A0$, redesigned data $A3-A2$. Average these for the penalty main effect. |
| Redesign the data | Unit penalty $A2-A0$, lower penalty $A3-A1$. Average these for the data main effect. |
| Interaction | $(A3-A2)-(A1-A0)$. A negative interaction on persistence means the penalty reduction decreased persistence more on redesigned data. |

Deliver a four-cell table, paired contrasts, training support and transition matrices, Q-margin and spread distributions by starting exposure, raw and weighted penalty curves, activity and the common scorecard. If lowering the penalty consistently reduces persistence on both datasets, the regularization hypothesis gains support. If both redesigned cells change similarly, the behavior mixture is implicated. A large interaction suggests the factors operate jointly. The redesign changes several behaviors at once, so it cannot identify a single responsible policy. If coverage broadens but persistence does not move, report that negative result. Sparse switches, unstable Q-values, divergent seeds or undefined metrics warrant an inconclusive finding. Do not infer financial improvement from greater turnover.

<a id="task-b"></a>
## 4. Task B — Does the inner learning rate make ADS resemble standard CQL?

**Design.** Compare the current $\eta=0.001$ with 0.01 and 0.05. Use the same rate in Simplified ADS and Regime-aware ADS. Standard CQL has no temporary step. Use the **original** five-action dataset and schedule in every case, independently of A. Hold $\alpha=1$, learning weights 0.8/0.2, regime bonuses 0/1, outer Adam rate 0.0003 and every other reference setting fixed.

### Why the gradients can be nearly identical

Let $g_S(\theta)=\nabla L_S(\theta)$ for the same CQL loss and fixed targets. For a selected partition, `candidates` constructs

$$
\theta'=\theta-\eta\,\mathrm{stopgrad}(g_T(\theta)).
$$

The code detaches the inner gradient but keeps the direct weight path. The derivative of the temporary weights with respect to the live weights is treated as the identity. `Learner.step` therefore applies the following pre-Adam gradient at the selected split, ignoring derivatives through selection:

$$
g_{\mathrm{ADS}}=0.8g_T(\theta)+0.2g_V(\theta').
$$

For a disjoint 320/80 partition of the same 400 rows, with subset **mean** losses,

$$
g_{\mathrm{CQL}}=0.8g_T(\theta)+0.2g_V(\theta).
$$

Subtracting cancels the training component. If the validation gradient is locally $L$-Lipschitz over the update segment,

$$
\|g_{\mathrm{ADS}}-g_{\mathrm{CQL}}\|
=0.2\|g_V(\theta')-g_V(\theta)\|
\le 0.2 L\eta\|g_T(\theta)\|.
$$

Thus the gap tends to zero for bounded training gradients. At zero it vanishes for **any** selected partition, up to floating-point reduction order. Continuity suffices for the limit. The linear bound needs local smoothness, which ReLU activation changes can break. If the winning split changes with $\eta$, the argument holds under common local bounds over the five candidates. Both gradients must use the same weights, rows, targets, penalty and reduction, with no batch-dependent stochastic behavior. Comparing independently evolved networks or Adam moments does not test this identity.

The [five-action agreement table](visualizations/five_agreement.png) shows exact CQL/Simplified ADS agreement along their observed paths. [Training losses](visualizations/training.png) nearly overlap. Close action choices can conceal different Q scores. For example, the [seed-1 Q data](visualizations/five_q_heatmap_s1.csv) at the April 4, 2025 close show invested-minus-cash spreads of +0.00361 and −0.00538 for the two ADS variants on the same cash state. Their opposite choices then persisted. See [margins](visualizations/five_margins.png), [split diagnostics](visualizations/splits.png) and [block frequencies](visualizations/block_selection.png).

### Edits and tests

1. In [`src/learning.py`](src/learning.py), `candidates(net, batch, target, inner_lr=0.001)` already accepts the rate. `Learner.step` omits it. Pass the case value explicitly from `FiveLearner` in [five_runs.py](five_runs.py) and save `inner_lr`. Keep `g.detach()`, the original temporary-weight construction, one real optimizer step, and the fixed validation contribution. Preserve existing unit-test defaults. Standard CQL must bypass this branch.
2. On a small fixed schedule, for example updates 1, 500, 1,000, 1,500 and 2,000, measure gradients **inside the same ADS step**. Before `objective.backward()`, calculate the full-batch reference gradient at the same live network using the detached targets. Recompute the full loss with gradients enabled because the logged ADS full loss is evaluated without autograd. Use `torch.autograd.grad` for diagnostic gradients and retain any graph needed for the real backward pass. Do not mutate Adam, targets, parameters, RNG or the candidate order.
3. Record seed, step, winning block, method, rate, cosine similarity, $\|g_{\mathrm{ADS}}-g_{\mathrm{CQL}}\|/(\|g_{\mathrm{CQL}}\|+10^{-12})$, and the selected adaptation magnitude $\eta\|g_T\|$ in absolute and relative units (divide by $\|\theta\|+10^{-12}$). Flag zero-norm cosines as undefined. Use the same draw indices per seed. Only saved final networks exist, so historical per-step gradient measurements require an instrumented 0.001 replay or a clearly labeled fixed-checkpoint probe across **all** rates.
4. Extend [tests/test_learning.py](tests/test_learning.py). Check zero-rate equivalence of raw gradients for both ADS variants against a same-state CQL update, then test a tiny nonzero rate on smooth toy inputs. Confirm candidate isolation, finite losses and adaptation norms, and identical updates with diagnostics on and off. Log failure at a high rate rather than silently reducing it or changing the outer optimizer.

**Run after branch edits.** Map `B/eta_001` → 0.001, `B/eta_01` → 0.01 and `B/eta_05` → 0.05. The first case obtains missing gradient logs. Verify it against the saved 0.001 run on training and validation only. Reuse the original test paths for this control.

```powershell
Start-StudyCase 'B/eta_001'
Start-StudyCase 'B/eta_01'
Start-StudyCase 'B/eta_05'
# Use the original control figures. Score only the two new rates after review.
Complete-StudyCase 'B/eta_01'
Complete-StudyCase 'B/eta_05'
```

**Separate initiation from persistence.** For each rate and matched seed, record both policies’ starting exposures, dates of first disagreement after matching positions, later dates with different starting positions, and the first return to agreement. For every date probe both networks at all five identical starting weights. Count greedy flips on identical inputs, distinguish them from diverging paths and measure endpoint persistence by regime. The original five-action variants disagreed on 186 realized dates but only once in 2,068 dates with matching starting exposure. A change in gradient cosine or margin need not change the winning action.

**Deliver.** Include a diagnostic CSV and a gradient similarity versus rate plot, relative adaptation sizes, held-out selection changes, normalized errors and JS, matched-state Q gaps and action agreement alongside the common financial table and net PnL curves. Compare methods at equal inputs separately from paths where prior exposure differs.

**Interpret.** A growing gradient gap, larger temporary displacement and more repeatable same-state action differences support the small-step explanation. If gradients separate but greedy actions and endpoint persistence remain unchanged, the training mechanism changed without a meaningful observed policy change. Report whether stronger adaptation reduces persistence consistently across seeds and regimes. If all changes are negligible, the tested rates offer little support. Instability or effects driven by one position change are inconclusive. Divergence from CQL is not itself an improvement.

<a id="task-c"></a>
## 5. Task C — Can broader regime coverage clarify robustness?

**Design.** Use exactly **2005–2016 training, 2017–2019 external validation and 2020–2025 testing**, inclusive. Keep the same five actions, CQL and ADS settings, original cash, buy-and-hold, binary momentum and uniform five-target random behaviors, feature definitions, 10 bp cost, seeds, 20-session blocks and budget. Keep the trailing 60-session ±5% rule. Do not select a different period after seeing returns.

### Verified calendar coverage

Counts below use the saved [SPY snapshot](data/snapshot.json) only. A period is a maximal contiguous run of the same label on eligible trading decisions. Count each date once, never once per seed. Preserve pre-window lookback and require the next session to lie inside the window. The proposed column is a read-only calendar tally. No new training, dataset build or policy evaluation was performed.

| Regime | 2023–2025 dates | Periods | Longest | 2020–2025 dates | Periods | Longest |
|---|---:|---:|---:|---:|---:|---:|
| Bull | 400 | 36 | 84 | 777 | 57 | 101 |
| Sideways | 304 | 43 | 30 | 527 | 79 | 33 |
| Bear | 47 | 6 | 26 | 203 | 22 | 51 |
| Total | 751 | 85 | — | 1,507 | 158 | — |

Reproduce this tally without a new dataset or model run. Execute in the original workspace before branch edits.

```powershell
@'
from itertools import groupby
from src.market import features, snapshot
frame = features(snapshot())
for start in ("2023", "2020"):
    labels = frame.loc[start:"2025", "regime"].iloc[:-1]
    runs = [(k, len(list(g))) for k, g in groupby(labels)]
    for k, name in enumerate(["bear", "sideways", "bull"]):
        lengths = [n for code, n in runs if code == k]
        print(start, name, sum(lengths), len(lengths), max(lengths, default=0))
'@ | python -B -
```

[Coverage data](artifacts/spy/test/coverage.csv) and [five-action seed-1 allocations](visualizations/five_trades_s1.png) show why the 751 decisions give little independent bear evidence. One run accounts for 26 of the 47 dates. A trailing decline can still label the start of a recovery as bear. A sharp initial drawdown may occur before the threshold is crossed. The labels measure recent history, not future returns. See [regime action shares](visualizations/five_action_shares.png) and [binary decisions](visualizations/binary_trades_s2.png).

### Edits and tests

1. Give `C/years_2020_2025` its own data, scaler, manifest and output root. In [`src/market.py`](src/market.py) follow the training aggregation in `build` using `features(snapshot())` and the five `FEATURES` through 2016 only. Save train means and standard deviations to the case's `scaler.json`. Reuse the original adjusted snapshot and preserve its hash. Do not run the original binary builder against shared data.
2. In [`src/five.py`](src/five.py), change `market` to read the case scaler. Route `FILE`, `ROOT` and `build` to the new case. Call `market("2005","2016")` before `dataset`. Compute rolling history before slicing, then use `period` separately for each interval so decisions and their next-open fills and next-close outcomes never cross a boundary. Keep the final valid time limit and start each separate trajectory in cash. Rebuild the same behavior rules, including seed 42, over the shortened dates. The original `build` comparison against full-length `data/offline.npz` cannot match the new scaling, lengths or timeouts. Replace it in this branch with date, state, accounting and trajectory checks for the new period.
3. In [`five_runs.train`](five_runs.py) call `market("2017","2019")` and update all date metadata and hashes. `pool` must verify the new dataset. Derive the number of complete blocks from its length and write `schedule(block_count,2000,seed)` locally. Replace the equality check against the 173-block schedule with checks of reproducibility, in-range indices, five unique blocks per draw and matching schedules across learners.
4. In [`five_evaluate.py`](five_evaluate.py) change `freeze` validation and scope text, and `score` to `market("2020","2025")`. Use `simulate(data,lambda obs:4)` to save `test/Hold_reference.csv` within this case. Replace the old 2023–2025 benchmark equality assertion with a full-window ledger check. With initial cash, reference NAV at each execution-day close equals $0.999\,C_{\mathrm{close}}/O_{\mathrm{first\ fill}}$. Keep the shared hash, freeze and checkpoint replay checks.
5. Before interpreting performance, count decision dates, proportions, contiguous runs and longest run for each regime as in [holdout.py](holdout.py). Confirm totals equal eligible dates. Refit no parameter outside training. Perturb prices after an earlier date and confirm its features and labels do not change. Check scaler statistics against the training slice, successor continuity, first and last fills, matching benchmark dates and flat-price fees. Branch-specific tests must use computed counts instead of the original assertions for 173 blocks, 3,460 sampled dates or 1,007 validation rows.

**Run after branch edits.** In this branch only, `src.five.build` should create the case inputs listed in section 6. Run data checks after building, before training.

```powershell
$env:SPY_CASE = 'C/years_2020_2025'
python -B -m src.five
Start-StudyCase 'C/years_2020_2025'
# Check validation and commit to the fixed window before scoring.
Complete-StudyCase 'C/years_2020_2025'
```

**Persistence question.** The [original audit](artifacts/policy_audit/regimes.png) found five-action endpoint persistence of 98.82% in bear observations and 100% in both other regimes. Compare that with new paired probes by seed, method, regime and contiguous episode. Count cash departures, invested exits, entry delays and exposure through the downturn and subsequent recovery. Contrast the earlier 2020–2022 segment with the overlapping 2023–2025 segment within the same scored path, without resetting positions. Check whether any effect spans multiple episodes or disappears outside April 2025. More bear samples can improve precision, but the episodes still share one market history.

**Deliver.** Include the new coverage table alongside the original counts, net daily mean and mean target by decision regime and seed, equity and drawdown, dated entries, exits and rebalances, and the full-period comparison against Buy-and-Hold. Mark possible stress and recovery windows in advance, for example February–June 2020 and calendar 2022 with the following six months. Show the same windows for every policy, with adjusted SPY, causal labels, decision dates and next-open trades. Keep the full period primary and report windows with no trades.

**Interpret.** More distinct episodes and consistent paired differences across them make the evidence more informative even if regime-aware ADS loses. If coverage rises but effects remain concentrated, report weak robustness. Sparse eligible runs, conflicting seeds or mostly cash paths leave the question unresolved. The split changes the training data as well as the evaluation window. The 2020–2022 dates were previously validation data, and the rest were the original test. This is a descriptive sensitivity check, not a fresh confirmation or clean estimate of the effect of coverage alone.

<a id="run"></a>
## 6. Reproduction and visualization workflow

### Future case commands

Use these PowerShell helpers **after implementing your own branch edits**. They are instructions for teammates, not scripts already installed in the project. Load both definitions before running your task's command block. Keep each path relative to the project root. The guard looks for explicit case handling in the edited trainer. Confirm that your evaluator imports the same case root. Do not run these helpers against the original fixed-path programs.

```powershell
function Start-StudyCase([string]$CaseName) {
    if (-not (Select-String -LiteralPath five_runs.py -SimpleMatch 'SPY_CASE' -Quiet)) {
        throw 'Implement the case-aware trainer and evaluator first.'
    }
    $env:SPY_CASE = $CaseName
    $root = "artifacts/tasks/$CaseName"
    if (Test-Path "$root/main") { throw 'Use a fresh case directory.' }
    python -B -m pytest -q -p no:cacheprovider tests
    if ($LASTEXITCODE) { throw 'Tests failed' }
    foreach ($seed in 0,1,2) {
        python -B five_runs.py $seed
        if ($LASTEXITCODE) { throw "Failed seed $seed" }
    }
    if (-not (Test-Path "$root/main/2/config.json")) { throw 'Check output routing' }
    python -B five_evaluate.py freeze
    if ($LASTEXITCODE) { throw 'Freeze failed' }
}

function Complete-StudyCase([string]$CaseName) {
    $env:SPY_CASE = $CaseName
    $root = "artifacts/tasks/$CaseName"
    if (-not (Test-Path "$root/freeze.json")) { throw 'Missing case freeze' }
    if (Test-Path "$root/test") { throw 'Test output already exists' }
    python -B five_evaluate.py score
    if ($LASTEXITCODE) { throw 'Scoring failed' }
}
```

The freeze records **all final checkpoints**, independently of model quality. Review every candidate's training and external validation diagnostics before calling any scoring command. Prespecify which comparisons to report. Report all four A cells, including any failures, to preserve the factorial contrasts. Keep B’s three planned rates and C’s fixed dates. If selecting a single setting, document the validation-only rule, handling of undefined Sharpe and the chosen value before opening test outputs. Never repeat a search to improve a test result. Log failed cases with their settings. Do not replace them with a favorable seed.

### Generate plots with the existing module

[`visualize.py`](visualize.py) already supports JSON configuration and seed subsets. [VISUALIZATION.md](VISUALIZATION.md) describes figure interpretation, versions and safety checks. [figures.example.json](figures.example.json) shows the current two-grid setup. To regenerate the original collection in a **new** folder, run

```powershell
python -B visualize.py --config figures.example.json --out figures_baseline_review --window 100 --dpi 180
```

For a complete **three-method B or C case**, use this helper. Do not use it for the initial CQL-only A cases. It writes a JSON file only within that new case. Run from the project root. Use separate figure folders for the different five-target settings so that identical panel titles cannot be confused. Use the case ID in presentation captions.

```powershell
function Export-StudyFigures([string]$CaseName) {
    $root = "artifacts/tasks/$CaseName"
    $period = $CaseName.StartsWith('C/')
    $scaler = if ($period) { "$root/scaler.json" } else { 'data/scaler.json' }
    $hold = if ($period) { "$root/test/Hold_reference.csv" } else { 'artifacts/spy/test/Hold_reference.csv' }
    $offline = if ($period) { "$root/offline_five.npz" } else { 'data/offline_five.npz' }
    $spec = @{
        prices = 'data/SPY.csv'
        scaler = $scaler
        hold = $hold
        runs = @(@{name = ($CaseName -replace '/', '_'); root = $root; offline = $offline})
    }
    $spec | ConvertTo-Json -Depth 5 | Set-Content -Encoding ascii "$root/figures.json"
    python -B visualize.py --config "$root/figures.json" --out "$root/figures" --window 100 --dpi 180
    if ($LASTEXITCODE) { throw 'Check the saved inputs and visualization manifest' }
}
```

Run only the examples corresponding to your scored cases.

```powershell
Export-StudyFigures 'B/eta_01'
Export-StudyFigures 'B/eta_05'
Export-StudyFigures 'C/years_2020_2025'
```

### Tool limits and Task A output

**Neither script accepts arbitrary experiments.** [`visualize.py`](visualize.py) can redirect paths and choose seeds for compatible three-method runs. Its `Run` loader, trade and agreement panels and `learning` assume all methods, including ADS logs and candidate draws. Cash as a separate portfolio is not built in. `infer` covers observed, cash and fully invested inputs only. [`policy_audit.py`](policy_audit.py) has no configuration CLI. It hardcodes the original two grids, folders, dates, scalers, networks, four-trajectory layout, methods, seeds and chart checks. Do not redirect its inputs by replacing original files.

For **Task A**, keep one CQL-only folder per cell, referring directly to A0's CQL files. In a branch-local plotting copy, compare cells as conditions, filter the reference tables to CQL, and use `network`, `path_frame` and `infer` with the real checkpoints, configs, scaler and offline inputs. Replace fixed method loops and pair labels with A0–A3. Skip ADS-only panels and compare cells on aligned dates and seeds. Plot Cash and Buy-and-Hold independently. Do not copy CQL into missing ADS slots. No existing one-command renderer supports this design.

For **every task**, use the [audit reuse guide](VISUALIZATION.md#policy-audit-reuse) to adapt `features`, `offline`, `run`, `forced` and `figures` in the member's own copy. Read the correct freeze, NPZ, period, scaler, paths and per-seed event CSVs, then write under the case's `audit/`. For C, remove fixed year ticks and 751-day captions. For A, restrict the learner to CQL, use the redesigned trajectory labels where applicable and aggregate by cell. A0 can reuse the five-action CQL rows of [the original probes](artifacts/policy_audit/q5.csv). Independently verify matched decisions before interpreting diagnostics. Use identical formatting across members.

### Input contract for new results

| Relative to each case root | Required contents |
|---|---|
| `main/SEED/config.json` | Architecture, steps, cost, sample dimensions, targets, actual parameters, exploratory flag and hashes of price, scaler, offline data, draws and code |
| `main/SEED/draws.npy` | Ordered candidate IDs at every step. A valid hashed `draw_source` is also supported. |
| `main/SEED/METHOD.pt` | Final sequential PyTorch state dictionary, same two ReLU layers and five outputs |
| `main/SEED/METHOD.csv` | Per-step `step`, `objective`, `td_mse`, `penalty`. ADS logs also need `norm_error`, `js`, `block`, `error_winner` and `held_block`. Preserve all current fields. |
| `main/SEED/validation.csv` | Recorded method, step, annual, Sharpe and exposure. Preserve validation daily files for freeze replay. |
| `test/METHOD_SEED.csv` | Decision and execution dates, regime, old exposure, target fraction in `action`, net return, NAV and turnover |
| `test/scores.csv` | One row per trained method and seed including `method`, `seed`, `total`, `drawdown`, `exposure` and other metrics |
| `freeze.json` | Hashes for actual configs and checkpoints. Keep the source manifests unchanged. |
| Task C only | `scaler.json`, `offline_five.npz`, `audit.json` and `test/Hold_reference.csv` for the new dates |

A uses only `CQL`. For B and C use method names `CQL`, `ADS`, `Regime_ADS` and numeric seed folders. Keep the NPZ date vector, regime codes and date-by-trajectory action IDs. The supplied scaler must match the five features and the price file must provide at least 60 warm-up sessions. Run one date convention per visualization invocation. The module verifies greedy choices, score consistency, dates, drift, fees and inputs. Investigate a failed check before interpreting results.

For compatible B/C runs, outputs include `figures/index.md`, a bookmarked `figures/figures.pdf`, `figures/visualization.json` and matched PNG, PDF and CSV files for each figure. For a subset add `--seeds 1` and a new `--out` folder. Share the same 100-update windows, 180 dpi, colors, target order and seed bands. See [training](visualizations/training.png), [validation](visualizations/validation.png) and [split plots](visualizations/splits.png). CSV files contain plotting inputs. In `*_q_heatmap_s*.csv`, `q0` through `q4` are ordered by target. `state` is `path`, `cash` or `invested`. Fixed positions are hypothetical diagnostic inputs. They carry no trading returns. Final weights cannot recover historical gradient trajectories or every rejected candidate score. Keep task-specific diagnostics in separate CSVs.

## 7. Common scorecard and handoff checklist

**Required for A, B and C.** Compare all methods within each B/C setting and all cells within A on matched seed–date pairs. Also compare B across rates for a fixed method. For C compare dates within one evaluation window at a time. Include Cash and Buy-and-Hold as independent references. On the same decision panel use `src.five.simulate(data, lambda obs: 0)` and `src.five.simulate(data, lambda obs: 4)`. Save separate reference CSVs. Cash has zero net return, exposure, turnover and drawdown and undefined Sharpe. Neither reference needs training.

For each run, let $r_i$ be daily simple net return, $N$ the number of days and $V_0=1$. Include fees once. Use [`experiment.metrics`](experiment.py) and [`five_runs.summary`](five_runs.py) for comparability.

| Quantity | Definition |
|---|---|
| Net PnL and annual return | $V_N-1$ and $V_N^{252/N}-1$ |
| Sharpe | $\sqrt{252}\,\bar r/s_r$ with sample standard deviation and zero cash rate. Leave undefined when volatility is zero. |
| Maximum drawdown | $\max_i(1-V_i/\max_{0\le j\le i}V_j)$, a positive loss magnitude |
| Exposure and turnover | Mean daily target and $(252/N)\sum_i \tau_i$. Report target changes separately from drift rebalancing. |
| Action utilization | Counts and shares by target, method, seed and regime. Include zero-use actions and training support. |
| Regime results | Count decision dates and episodes, mean next realized net return and mean target for each label. Missing labels are unavailable. |
| Policy similarity | Matched target agreement, mean absolute target gap, shared-state Q differences and top-two margin. Report both common-state and realized-path comparisons. |

### Required policy evidence

- **Execution and activity.** Verify every selected weight against the simulated next-open fill and independently reconcile NAV. Use pre-trade open exposure after overnight drift. Count zero to positive as entry, positive to zero as exit, other nonzero turnover above $10^{-10}$ as a rebalance. Record dates, time invested, target changes and cash-only seeds. Do not invent an exit at the end.
- **Conditional support.** Show both offline and policy action distributions by current exposure and regime, with counts and denominators. For fractional drift use nearest-grid buckets for descriptive counts and retain raw exposure. Check that each nearest-grid label corresponds to the previous target before treating those measures as interchangeable. Count within-trajectory transitions only. Report missing conditional rows explicitly.
- **Counterfactuals.** On each date, hold the five standardized market features fixed and evaluate every checkpoint at all five exact exposures. Record all Q-values, invested minus cash spreads, greedy targets and top-two margins. Report the fraction of dates where the same model chooses 0 from 0 **and** 1 from 1, by method or cell, seed, regime and overall. Also report each endpoint’s departure rate separately. A model always choosing cash is inactive but does not satisfy this two-sided persistence definition.
- **Agreement.** Report pairwise realized-path agreement, absolute target gaps, and agreement at each shared input position on every matched date. Separately count disagreements with equal realized starting positions versus those that follow diverging holdings. A long run of different holdings can originate from one decision. Shared-state probes are diagnostic and have no portfolio returns.

Save all seed rows and paired differences against the appropriate control. Average per-seed metrics rather than computing metrics from the mean curve. State how many Sharpes are defined. If any are undefined, leave the full-seed mean unavailable and explicitly identify any defined-only summary. Keep all cash paths in returns, turnover and drawdown. Distinguish lower risk from lower exposure and inspect the trades behind large apparent gains.

Each member hands over the following items in their own branch or working copy.

- Modified source, focused correctness tests, effective configuration files and the exact commands actually used.
- Data and code hashes, seed schedules, checkpoints, validation logs and the frozen comparison decision. Preserve original data locally according to source terms.
- Per-seed numerical results, a comparison table, the task-specific diagnostic CSV and the shared visualizations with source data.
- A concise Markdown note explaining the question, controlled comparisons, validation decision, findings, negative or inconclusive results, limitations and any execution failures.

If persistence remains, show where the conditional data support is thin and whether changed losses, gradients, split choices or Q margins led to actual greedy flips. Discuss the limits of the behavior mixture and discounted log-growth objective. Report negative or inconclusive results without forcing trades, imposing exits, or using test feedback. Keep the tasks independent. Redesign is mandatory in A and excluded from B and C. No combined model, validation-weight changes or exhaustive searches are required.
