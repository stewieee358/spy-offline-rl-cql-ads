# Simplified implementation plan

This file retains its original name for continuity. The [course specification](../agent.md) replaces MuJoCo/D4RL reproduction with a small SPY experiment. No benchmark setup, author-code recovery or full ADS reconstruction is required. The [source audit](paper_notes.md) explains why the published method and the released launcher must be distinguished.

## Stage 2 — Verify the learning rule on toy inputs

Use one discrete CQL implementation for all three methods. Proposed starting settings are two 64-unit ReLU layers, Adam at 0.0003, discount 0.99, conservative penalty weight 1, a target copy every 100 real updates and a temporary gradient step of 0.001. These are course defaults, not published ADS hyperparameters.

For each real update draw five distinct nonoverlapping blocks of 20 consecutive training decisions each. Include all four behavior trajectories for every date, giving 400 rows. Use complete blocks in the common sampling pool and record any trailing incomplete block excluded from training. Keep the same pre-generated block schedule for every method within a seed.

**Standard CQL** takes one optimizer step on all 400 rows. For the two ADS variants use the following shared routine.

1. Try each block once as internal validation V. The remaining four form T. This gives five 80/20 candidates without splitting copies of a date.
2. For each candidate start from the same current Q-network. Take one temporary gradient step on the mean CQL loss of T. Measure mean squared TD error on V using the adapted network. Keep the target network fixed. Temporary steps must never modify the real optimizer or weights.
3. Divide each candidate error by the mean of the five errors plus 1e−8 to make the scale comparable. Add λ times Jensen–Shannon divergence between the train and held-out regime frequencies divided by ln 2. Use counts of dates, small symmetric smoothing (1e−8 per category) and natural logs. Set λ to **0 for simplified ADS** and **1 for regime-aware ADS**. Choose the highest score, breaking ties by candidate order. Do not add the bonus to the learning loss.
4. For the winner, combine 0.8 times the CQL gradient on T at the original weights with 0.2 times the CQL gradient on V at the temporarily adapted weights. Apply this combined gradient once to the original network using Adam. Ignore derivatives through the temporary step. Each loss is a subset mean. Discard temporary parameters.

This approximates the paper's train-then-evaluate idea (Eqs. 6–8) by first-order gradients and replaces Eq. 9 ranking with direct candidate evaluation. A held-out block affects both the choice of split and the update. Merely recombining both subsets at unchanged weights would collapse the weighted loss back to standard CQL. The regime term belongs only to our extension. No GMM, learned splitter, continuous actor, second-order differentiation or Eq. 10 mixing is required.

**Small checks before integration**

- Hand-check two-action CQL loss and a terminal target. Confirm finite gradients and that only the real step changes model state.
- Verify five disjoint candidate partitions individually, with 320 training and 80 held-out rows per partition. No date or block spans both sides of a partition.
- Use a constructed example to verify selection of the hardest block and a second where the bonus changes the winner. Check JS symmetry, zero for identical frequencies and finite values for a missing regime.
- With λ reset to zero, both ADS paths must produce the same choice, gradients and updated weights. Confirm on a nontrivial toy example that adaptation can change the update versus ordinary CQL.

Stop for review with toy results and any deviations. Do not access SPY in Stage 2.

## Stage 3 — Build the SPY experiment

Follow the dates, features, costs and fixed behaviors in [agent.md](../agent.md). Cache one adjusted snapshot locally. Record date coverage, gaps, action counts, regime counts and boundary drops. Keep test performance closed until Stage 5.

For each day multiply NAV by the old position's overnight growth factor, then the cost factor, then the new position's intraday growth factor. For example, starting in cash with a prior close of 100, buying at 110 and closing at 121 gives NAV 0.999 × 1.10 = 1.0989. The buyer earns none of the opening gap. Selling at the following open earns the intervening overnight movement before the sale fee.

Check flat prices, cash, unchanged position, buying and selling through gaps, cost deductions, regime thresholds and no period or trajectory crossing. Perturb future prices and verify earlier observations and labels stay fixed. Repeat dataset generation with the same seed and compare rows. Shared lookback histories across internal blocks remain possible, so internal scores are training signals only.

## Stage 4 — Short pilot

Run 100 updates per method with seed 0 on training dates only. Evaluate on 2019–2022. Check learning stability, position changes, costs, split choices, runtime and whether the bonus changes rankings on shared candidate examples. Record if all policies collapse to cash or both splitters behave identically. Diagnose implementation errors before proceeding. Do not force a positive result. Freeze the configuration, seeds and reporting rules before Stage 5.

## Stage 5 — Small final comparison

Start with 2,000 real updates per method per seed (0, 1, 2), nine runs. Match draws, initialization, training steps and target cadence. Record elapsed time. Save objective, full-batch CQL and TD error curves for the pilot and each run. Review trends across target synchronizations and stability on 2019–2022 validation. If learning is still changing substantially, document and apply a common budget revision before testing. Report unresolved instability. Use the final checkpoint without selecting a best seed or epoch.

Freeze settings, then evaluate all policies on 2023–2025 in one planned pass. Include Buy-and-Hold once in the table and plot, with no training. Start in cash, enter at the first eligible next open, pay the same fee and hold to the final mark. Count eligible dates and distinct runs of each regime before interpretation. Flag sparse or isolated episodes and omit conclusions where coverage is inadequate. Keep the test dates fixed regardless of coverage or returns.

Use simple daily net returns for reporting, with initial NAV included in the running peak.

| Output | Calculation |
|---|---|
| Annualized return | (Final NAV / initial NAV)^(252 / number of daily returns) − 1 |
| Sharpe | √252 × daily mean / daily sample standard deviation. Report undefined for zero variance. |
| Maximum drawdown | Largest percentage decline from a running NAV peak, reported as a positive loss magnitude |
| Regime performance | Mean net daily return and count for bull, bear and sideways using the label at the decision close. Show absent regimes as unavailable. |

Save daily returns, positions, settings and scores per seed. Show a three-method table with seed means and individual results, and one equity chart using the mean of each method's three NAV paths. Compare regime-aware ADS directly with simplified ADS to assess the added bonus. Standard CQL provides the overall baseline. Avoid causal claims about individual components or significance from three seeds.

## Stage 6 — Course handoff

Provide concise run instructions, a dependency list and a short report covering the paper's idea, the source discrepancy, financial limitation, simplifications, results and caveats. Generate the table and plot from saved results. Update PROGRESS.md and stop at every approval checkpoint.
