# What the ADS paper proposes and what the release executes

**Stage 1 finding.** The released Hopper launcher does not perform adversarial reassignment. The missing operation is itself an experimental treatment in Table 3. A high score from this launcher cannot verify the treatment. See the [decision and reproduction plan](reproduction_plan.md).

Wang, Li, Wei, Yu, Hao & Liang (ICML 2024), [PMLR 235, 50822–50839](https://proceedings.mlr.press/v235/wang24aj.html). References below use the printed pages of the [18-page paper](wang24aj.pdf) from [PMLR's archive](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wang24aj/wang24aj.pdf). Source references use [ADS commit a5ff6ba](https://github.com/DkING-lv6/ADS/tree/a5ff6bad5b56795a1f230eb6f5764393cd9892ca).

## Why a split can teach generalization

An offline critic bootstraps from actions proposed by a learned policy. If the dataset rarely covers them, inflated values can reinforce themselves. Penalizing every nearby unsupported action can also bury useful actions. ADS uses known transitions as stand-ins for unfamiliar examples. It asks which examples the critic would still predict poorly after training on their complement, then trains the initialization to reduce that error. The adversary chooses data membership. There is a single control policy.

### From prediction to a hard partition

- **Eqs. 1–3, pp. 2–3.** The optimal Bellman operator uses the expected next maximum value. The population squared residual is approximated by an average squared sampled temporal difference. Next-state noise contributes variance (footnote 1). A large residual can reflect noise as well as extrapolation.
- **Eqs. 4–5, pp. 3–4.** For validation fraction ζ, choose V of size ζ|D| and T = D ∖ V. Start the inner learner at w. Replace the average over possible partitions by an upper bound using the worst partition. Retain the training regularizer R(w) = L_T(w).
- **Eqs. 6–8, p. 4.** Approximate the inner optimum by θ′ = w − α∇L_T(w). With membership fixed, descend in w on L_V(θ′) + R(w) at rate η. For smooth losses the validation gradient is (I − αH_T)ᵀ∇L_V(θ′), with H_T the training Hessian. Detaching the adapted critic loses that path. The next approximation concerns split selection.
- **Eq. 9, p. 4.** At fixed w, linearize the validation term. Score transition i by sᵢ = ℓᵢ(w) − α⟨∇ℓᵢ(w), A⟩. Positive alignment predicts that training will help, reducing priority. A conflicting gradient can make a modest current error harder than a larger aligned error. Seed A with one random gradient, take the highest scores for V, then replace A with the mean gradient of the remaining T. Repeat N times. The complement changes with V. This discrete search has no trainable assignment logits.
- **Eq. 10, p. 5.** The CQL version blends (1 − λ_paper)ℓ_ADS + λ_paper ℓ_CQL. The printed weight is ε/(ε_max − ε_min), with ε the absolute policy-versus-behavior Q discrepancy. The formula does not subtract ε_min in the numerator. The range, aggregation window and zero-denominator handling need clarification. Do not silently clip it or equate it with our JS coefficient.

### Published workflow

```mermaid
flowchart TD
  D[Fixed state-action pairs] --> G[Fit GMM once into K strata]
  G --> P[Persistent complementary T and V within strata]
  P --> B[Sample proportional minibatches from each side]
  B --> M[Adapt critics and update actor and model]
  M --> Q{Refresh due?}
  Q -->|No| B
  Q -->|Yes| X[Remove I examples per stratum from both sides combined]
  X --> S[Compute individual losses and gradients at fixed model]
  S --> R[Rank by Eq. 9 and update A from complement N times]
  R --> U[Return hardest fraction to V and remainder to T within each stratum]
  U --> P
```

Figure 3 (p. 5) and Appendix A, Algorithms 1–2 (p. 12) combine two pressures. Proportional sampling keeps the broad task mix similar. Ranking within each stratum makes transfer difficult locally. Each refresh draws (1 − ζ)I from T and ζI from V per stratum. Membership persists between refreshes. Actor updates matter because the actor supplies bootstrap actions.

## Evidence and limits

Theorem 3.1 (Eqs. 11–12, pp. 5–6, Appendix B) bounds the target probability of crossing a squared-error threshold by empirical validation exceedance minus the best attainable validation exceedance in the train-induced family, plus complexity/confidence and distribution-gap terms. It assumes i.i.d. source draws and target exceedance at least as large as source exceedance. The target gap is unobserved. Optimizing continuous losses is motivated by this bound. It does not establish a return improvement.

Theorem 3.2 (Eq. 13, Appendix C) gives vanishing expected squared gradient under smoothness, bounded gradients, divergent sum and square-summable outer step sizes, and decreasing inner steps. This does not establish global optimality or convergence of the discrete ranking loop. Figure 6 and p. 17 give empirical stabilization examples. Fixed-rate Adam and overlapping market histories do not automatically satisfy these assumptions.

| Published comparison on Hopper medium v2 | Normalized score |
|---|---:|
| CQL, Table 1 p. 6 | 59.1 ± 4.1 |
| CQL + ADS, Table 1 | 101.0 ± 6.0 |
| Stochastic replacement for adversarial refresh, Table 3 p. 9 and §5.4 | 91.3 ± 7.7 |

[Table 1 visual check](table1.png). The published mean gaps are 41.9 over CQL and 9.7 over stochastic splitting. These are paper comparisons only. Table 3 prints “COL” in its header, interpreted via §5.4. Table 2 repeats 101.0 and compares other methods. §5.1 reports one million steps and mixed baseline provenance. Captions specify five seeds and the final ten evaluations. Appendix D specifies v2 and OfflineRL-Kit, without a complete Hopper configuration. Figure 4 compares estimates against SAC on HalfCheetah, an imperfect proxy for true values. Figure 5 varies MCQ+ADS settings, so it cannot establish CQL defaults. Figure 7 concerns HalfCheetah runtime. Table 4 concerns AntMaze.

## Executed source map

Paths below are relative to [the local checkout](../third_party/ADS/). Lines refer to the pinned revision. This is static inspection only.

| Paper operation | Source and actual behavior |
|---|---|
| Select implementation | `run_example/run_cql_ads.py:14–20,128–161,183–197`, `offlinerlkit/policy/__init__.py:9`, `offlinerlkit/policy_trainer/__init__.py:2`. The active policy is `model_free/cqlbatasplit1.py` (P below), trainer `mf_policy_trainer_data_clip.py` (T below). Neither the similarly named policy nor the copy trainer is selected. |
| Fixed transitions | `offlinerlkit/utils/load_dataset.py:29–81` loops to N−2 inclusive, prefers provided successors, skips default timeout rows and skips terminal rows when successors are absent. `offlinerlkit/buffer/buffer.py:72–87,96–127` loads arrays and supports random or indexed reads. Verify counts against actual data. |
| CQL control | `run_example/run_cql.py` → `mf_policy_trainer.py:41–82` → `model_free/cql.py:90–212`. Actor minimizes mean entropy-weighted log probability minus minimum twin Q. Critics use squared bootstrap errors plus weighted temperature-scaled log-sum-exp over density-adjusted proposals minus data Q. Automatic entropy tuning and soft targets are enabled. |
| Algorithm 1 | T:58–69,82–125. Stratum initialization and proportional sampling are commented. Epochs 1–399 call P:558–700 `learnCopy` on 260 random rows. From epoch 400, draw indices with replacement and slice the first 80% for training and the rest for validation (208/52 by default). The same row can occur on both sides. No persistent partition. The launcher parses `--split-ratio` but does not forward it. |
| Eqs. 6–8 | P:74–78,114–232. Update actor and entropy on the entire batch, clone twin learn2learn MAML critics at 5e−5, form detached target-network backups, then adapt each clone on its training loss. P:236–278 updates a copied actor using copied critic weights via `.data` and uses detached validation targets. P:279–355 differentiates adapted critic predictions, steps original critic Adam optimizers, soft-updates targets, replaces the actor and resets its Adam. Verify actual higher-order gradients at runtime. |
| Eq. 10 discrepancy | P:224–232,326–345. A negative mean sampled-Q minus data-Q difference disables both inner conservative penalties. Although the code computes conservative validation losses, each optimized loss is the gated training loss plus **1e−5 times validation MSE**. No continuous Eq. 10 blend is evident. Both policy files discard the return of `reshape` (e.g. P:203,320,647 and CQL:161). Check the actual proposal reduction axis before interpreting results. |
| Eq. 9 and Algorithm 2 | T:193–233 contains a dormant loop over five groups with ten ranking iterations and α = 1e−6. P:400–470 computes single-example TD plus conservative loss and gradients of critic 1 despite the local name `critic2_loss`. T:125 comments out the call. Empty membership lists, absent cluster inputs and disabled sampling mean uncommenting one line cannot restore ADS. |
| Evaluation | T:131–190 and baseline trainer:78–82. Deterministic actions, raw episode sums, environment normalization ×100, rolling last ten evaluation means. T:144–145 checkpoint save is commented. Normalizing an episode standard deviation as a return applies a spurious offset when the reference minimum is nonzero. Recompute dispersion from individual scores. |

## Course adaptation and limitation

The [revised course plan](reproduction_plan.md) uses discrete long-or-cash CQL and five candidate blocks. Both simplified ADS methods score held-out prediction error after temporary adaptation. Only the regime-aware version adds a bonus for differences in the frequencies of bull, bear and sideways days. This retains the search for difficult partitions while omitting the published GMM, iterative gradient ranking and actor-critic blend. A large prediction error can reflect market noise. It need not identify the regime shift that matters for future returns. The three-method comparison tests whether the bonus helps on one historical SPY path.

## Archived initial feasibility assessment

The following discussion records the initial research proposal. Its B2–B4 controls, GMM constraints, sensitivity studies, open-to-open rewards and resampling are superseded. They are outside the course project.

**Conditional on a defensible B2 control.** With regime frequencies p and conditional mean rewards m_z for a fixed decision, changing frequencies to q shifts the mixture mean by Σ_z(q_z − p_z)m_z if conditional means stay fixed. A high TD error need not target this shift. Neighboring windows and many policies replaying one price path can make row-level validation misleading. Regime labels can be noisy, and maximizing separation can sacrifice useful coverage. Unseen regimes remain untested.

A feasible design keeps the verified model update fixed and uses the discrete Eq. 9 score. Aggregate over whole calendar blocks across every trajectory. For fixed A score a partition by mean validation score plus λ_JS times smoothed JS of train and validation regime proportions (natural logs, bounded by ln 2). Recompute A from the complement. JS couples assignments, so independent per-block sorting generally fails. Use matched feasible block swaps or candidate search, explicitly labeled as an extension. Test against exhaustive small cases. No gradient through hard membership is assumed.

A block can span several GMM strata. Exact stratum quotas, 80/20 row counts and indivisible blocks may conflict. Check feasibility before training, preserve block integrity, and report any approved quota relaxation identically for B3/B4. If stratification changes, B2 versus B3 also measures that change. Include a matched row control if needed. B3 must equal B4 at zero coefficient under identical seeds and budgets. Test symmetry, absent regimes, equal distributions and score scale before development-only selection over 0, 0.1, 0.5, 1.0.

Use trailing 60-session returns with ±5% thresholds at close t for the splitter only. Group 20 sessions (10/40 sensitivity), purge crossing reward windows through open t+2 and audit residual 60-day feature overlap. Distinguish close-t exposure from pre-fill drift at open t+1. The next decision precedes reward finalization, so the next state cannot contain that realized reward or future open. Verify delayed bookkeeping before relying on a Markov approximation. Keep all internal splits inside the training fold. Freeze before the 2023–2025 holdout. Compare net Sharpe, worst-regime return and drawdown with aligned paired block resampling, exposure and turnover diagnostics. Repeated seeds do not create independent market histories.
