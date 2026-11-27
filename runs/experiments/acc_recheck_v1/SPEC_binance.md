# SPEC: acc_recheck_v1 parts B, H1, H2: the default network on real Binance BTC/USDT, and three pre-registered fixes

Owner request 2026-11-27 (D-069). Written and committed **before any cell of parts B, H1 or H2 exists**; it does
not change after results. Template: `runs/experiments/capacity_v1/SPEC.md`; rules: OPERATING_MODEL "Sweeps and
pre-registered studies", D-025, D-044, D-046, D-048.

## Why (the lead's re-check, workflow wf_f92848a3-26d, 2026-11-27, CPU only)

- The long file `Bitcoin_BTCUSDT.csv` is not Binance BTC/USDT (whole-dollar closes from 2022-08-11, 15.6x less
  volume than Binance in 2025-06, a +4.4 bps price premium) and its clock is UTC+4/+5 before a splice on
  2024-09-13. Every MVP verdict so far (capacity_v1, loss_prune_v1) was judged on its pre-splice 2023 folds, which
  overstate today's predictability by about 0.02 AUC. Binance BTC/USDT, the market VISION names, has never been
  used to measure the networks except on the 30-day repo file (3 short folds).
- On the stored cells the default network loses to the project's own `logreg_lags` baseline on direction AUC
  (10 control folds, h1 -0.0168 [-0.0248, -0.0088]) and its variance head loses to a HAR forecast in all 30
  cells (h1 Spearman -0.067 [-0.103, -0.031]); its calibrated P(up) is worse than a constant.
- Code facts found by the audit, each a candidate cause: (a) the direction skip of every head already carries the
  trailing 15-bar return, which alone scores h1 AUC 0.554 against the network's 0.535 on capacity_v1's folds, so
  the deep path loses a linear signal the head already sees; (b) the indicator channels reach the recurrent trunk
  unnormalised (82 channels, standard deviation 0.06 to 229, absolute values up to 1,466); (c) the variance heads
  see only the 60-bar window, while a HAR forecast uses realised variance over up to 1,440 bars and the time of day.

## Part B: descriptive re-measure of the default network on Binance (no verdict)

- Scenario `configs/scenarios/acc_recheck_binance.yaml`: today's defaults (`gru_attention`, OHLCV + 14 families,
  `DIRECTION_SKIP` on, `LAMBDA_SOFT_ECE 0`, `LAMBDA_VOL 0`, calibration on, costs 0), data
  `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (Binance spot 1-minute, 2025-10-01..2026-10-12,
  542,880 bars, no holes), the timed layout with fixed blocks (train 43,200 bars = 30 days, val 30,000, cal
  30,000, out-of-sample 14,851, purge gap 80), 10 folds (training starts 30.9 days apart), seed 0: 10 cells.
- Folds -10..-2 (OOS blocks 2025-12-28..2026-09-12, disjoint, about 10.3 days each) are dev; fold -1 (OOS
  2026-10-02..10-12) is the engine's test fold: shown, never ranks, never used for any choice (D-020).
- Reported per cell and as the mean over folds -10..-2 with a t interval (8 df): direction AUC h0/h1/h2 as the
  scorer computes it (5 bps deadband mask) and unmasked; Brier minus the cal-block class-prior Brier; BCE; the
  variance head's Spearman with the realised |move| and squared move, QLIKE, CRPS, CRPSS against `const_var` and
  against a trailing 60-bar realised-volatility Gaussian scaled on the cal block (`rv_gauss`), 90% coverage and
  width; backtest net Sharpe at zero cost, buy-and-hold and the random null (from `result.json`).
- CPU baselines on the same OOS blocks, each fitted on the cell's training block only: `logreg_lags` (from the
  scorer), a 13-feature logistic regression on scale-free last-bar features (`lr13`), the one-feature contrarian
  score (minus the trailing 15-bar return, sign fixed on the training block), HAR (log realised variance over
  15/60/240/1,440 bars plus UTC hour, least squares in logs) for the variance metrics, `rv_gauss`. Paired
  differences "network minus baseline" over folds -10..-2 with t intervals: reported, not judged.

## Parts H1 and H2: pre-registered fixes, judged against part B's control cells

**Judgement folds: -10, -9, -8, -7, -6, -5, -4, -3, -2** (9 folds x seed 0; no choice has used any of them; part
B makes no choice). The control arm of every verdict is part B's `control` cells. Comparator NT-032 (mean of the
per-fold differences, paired t interval, alpha 0.05, no multiplicity correction). Decision rule as capacity_v1:
(1) **better**: the arm beats control on the primary metric (interval excludes 0 and the mean reaches the minimum
effect) and every paired guard-rail passes; (2) **not worse**: non-inferior on the primary metric and every
guard-rail passes; (3) **worse**: control beats the arm, or non-inferiority is breached; (4) **inconclusive**:
anything else. A negative or inconclusive result is a valid outcome. **No default changes from this SPEC**: an
arm judged better becomes a backlog item for a confirmation study and a default decision.

**Reproducibility gate (before each H part):** the H part's code, with its new switch off, must reproduce part B's
fold -2 control cell (one extra cell `control_repro`, fold -2, seed 0): `predictions_oos.npz` arrays equal to part
B's. If they differ, the H part's own control is trained on all 9 folds (within the cap) and the verdict uses it.

### H1: two direction fixes (2 arms + the gate cell) - AMENDED (A1, below) before any H1 cell

| arm | override | hypothesis |
|---|---|---|
| `no_skip` | `DIRECTION_SKIP: false` (existing switch) | the direction skip's kernel stays at its random initialisation and its logit is anti-predictive; without it the heads keep the deep path's direction signal |
| `chan_norm` | `TRUNK_INPUT_NORM: standardize` (new switch, see below) | standardised trunk inputs stop a few large channels from saturating the GRU gates, so the network learns the direction signal it now loses |

Primary: `h1/direction/auc`, minimum effect 0.01, non-inferiority margin 0.01. Guard-rails (paired): CRPSS h0, h1,
h2 (0.005), AUC h0 and h2 (0.01), h1 Brier (0.002, lower is better). Compare specs
`configs/compares/acc_recheck_h1_no_skip.yaml`, `configs/compares/acc_recheck_h1_chan_norm.yaml`.
Pre-registered secondaries (reported with paired t intervals over the 9 folds, not judged): the mean of the h0, h1
and h2 AUCs; each arm minus `lr13` and minus `logreg_lags` at h1 (does the arm reach the linear floor?); the arm's
within-fold P(up) correlation across horizons. Expected (lead's prior, not a criterion): `no_skip` +0.005 to +0.015 at
h1 and +0.02 to +0.06 at h0 and h2; `chan_norm` 0 to +0.015 and a lower BCE.

#### Amendment A1 (2026-11-27, committed before any H1 cell and before any part B result was read)

Reason: the lead's verification workflow (`wf_559abf2b-323`, completeness critic; scripts in
`cpu_recheck/` after export: `critic/skiplogit.py`, `initcmp.py`, `seedspread.py`) found, from the stored capacity_v1
weights and predictions (2023 long-file folds, not the Binance judgement folds):

- The `DIRECTION_SKIP` kernel (Dense(1), no bias, glorot init, L2 1e-4; its 8 features are scaled-dollar trailing
  changes with standard deviations 0.4-5.3 plus log volume) moves only about 0.1 from its random start in 150-800
  steps. Its logit has AUC 0.436-0.512 (below 0.5) at every horizon of every control fold and a standard deviation of
  2.3-4.9 logits at h0; the deep part alone scores h0 AUC 0.538-0.566 against a total of 0.471-0.533, and is
  anti-correlated with the skip (-0.4 to -0.87). The skip injects a random, seed-dependent, here momentum-signed logit.
- `DIRECTION_DEEP_ZERO_INIT` zeroes the tower kernel, so the `deep_zero` arm starts at that random skip, and it changes
  the initial skip kernel (seed 0: control and deep_zero kernels differ), so its verdict would compare two random
  draws. **The `deep_zero` arm is withdrawn** and replaced by `no_skip`.
- Within-fold seed noise is large: part S's first folds give a pooled within-fold standard deviation of h1 AUC of
  0.0315 over seeds 0-2 (fold -95: 0.559 / 0.476 / 0.552). With 9 folds x 1 seed the paired standard error is about
  0.011-0.015, so an `inconclusive` verdict at a minimum effect of 0.01 means "not shown", not "no effect". Every arm
  shares seed 0 with part B's control, and an arm that changes how many random numbers the model draws (`no_skip`)
  also changes the other initial weights: that confound is stated, not removable within the budget.
- H2 note: `VARIANCE_CONTEXT`'s inputs are HAR's, chosen after the re-check measured HAR on Binance months that overlap
  fold -10's blocks (2026-01..10 monthly tables). The verdict stands as registered and the overlap is stated in the
  REPORT. Added pre-registered H2 secondaries: the arm's CRPSS against `rv_gauss` (a cal-fitted trailing 60-bar
  realised-volatility Gaussian) and its Spearman with |move| against a HAR forecast fitted on the cal block, both
  paired over the 9 folds.

### H2: the variance-head context skip (1 arm + the gate cell)

| arm | override | hypothesis |
|---|---|---|
| `var_context` | `VARIANCE_CONTEXT: true` (new switch, see below) | the variance heads lack the information a HAR forecast uses; given it, they reach at least HAR-level ranking and a higher CRPSS |

Primary: `h1/variance/crpss`, minimum effect 0.005, non-inferiority margin 0.005. Guard-rails (paired): CRPSS h0 and
h2 (0.005), h1 AUC (0.01), h1 Brier (0.002). Secondary, reported: `h1/variance/corr_var_err2_spearman`, the
Spearman with |move|, QLIKE, 90% coverage and width, the gap to HAR. Compare spec
`configs/compares/acc_recheck_h2_var_context.yaml`. Expected: CRPSS +0.01 to +0.03, Spearman +0.03 to +0.07.

### The two new switches (pre-registered behaviour; an implementer item builds each, QA checks it, default off)

- `TRUNK_INPUT_NORM` (`none` default | `standardize`): per-channel standardisation of the tensor that enters the
  recurrent trunk of `gru_attention` (after the learnable indicators, before the first recurrent layer), with each
  channel's mean and standard deviation measured on training-block windows only, before the first training step
  (indicators at their initial periods), frozen, saved with the model's weights, identical at train and
  inference (no batch statistics). `none` reproduces today bit for bit.
- `VARIANCE_CONTEXT` (`false` default | `true`): per decision bar t, computed causally from bars up to t only:
  the log of the trailing mean squared 1-minute log return over 15, 60, 240 and 1,440 bars, the sine and cosine of
  the UTC time of day, and a UTC weekend flag; standardised with training-block anchor statistics; added as a
  zero-initialised linear term to each horizon's variance-head pre-activation (so the model starts exactly as
  today). `false` reproduces today bit for bit.

#### Amendment A2 (2026-11-27, committed before the gate cell and before any H1/H2 cell)

- H1 and H2 run from ONE pinned commit (431f2ad4: NT-305 and NT-306 merged, golden 455/455 equal with both switches
  off, the off-path graph identical per both QA reports), so one gate cell (`configs/scenarios/acc_recheck_hgate.yaml`,
  the SPEC's `control_repro`) serves both parts. It runs first.
- If the gate's `predictions_oos.npz` differs from part B's fold -2 control cell, the fallback above ("train the H
  parts' own control on all 9 folds within the cap") cannot fit H1's 3-hour cap (27 cells, about 3.6 h). Then: the
  verdicts still use part B's control cells, the gate cell's per-horizon AUC and CRPSS differences from part B's cell
  are reported as the run-to-run floor, and every verdict whose effect is smaller than twice that floor is reported as
  inconclusive whatever the comparator says. Part S's R1 (today's code differs from the stored 2023 cell) concerned a
  137-commit code difference, not run-to-run repeatability.

## GPU budget (counts toward D-069's night total, stated in STATUS before each launch)

Per cell about 8.1 minutes (capacity_v1 fold -94, same 43 steps per epoch: 488 s wall; an upper estimate, the
timed layout windows fewer sequences). Part B: 10 cells, about 1.4 h, cap 2 h. H1: 18 + 1 cells, about 2.6 h, cap
3 h. H2: 9 + 1 cells, about 1.4 h, cap 2 h. Order: part S, B, H1, H2; H1 and H2 run only after their code passes
QA. One cell at a time with the RUNBOOK GPU-free check before each; the first cell of part B is inspected before
the rest (the timed layout has never trained end to end).

## Errata (2026-11-28, appended after the results; the design and the verdicts are unchanged)

- A1's description of the skip inputs: "plus log volume" should read "plus the log of the window's 1-bar close-change
  volatility" (models/gru_attention.py:31-36).
- A2's sentence "Part S's R1 ... concerned a 137-commit code difference, not run-to-run repeatability" was wrong: R1
  is explained by run-to-run nondeterminism (`DETERMINISTIC_GRU` off), as the gate itself then showed (REPORT 6.1, 6.4).
- The "better" rule above ("interval excludes 0 and the mean reaches the minimum effect") is looser than the comparator's
  implementation (lower bound >= minimum effect, experiments/comparator.py:576-583); every verdict here is inconclusive
  under either.
