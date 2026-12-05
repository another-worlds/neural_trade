# nt408_arm_lr_s2: SPEC (funnel stage 2 for NT-408: each arm's learning rate before NT-107's stage 3; fixed before any GPU time)

A 1-seed GPU screen (D-072 stage 2). It chooses the main learning rate of NT-107's two arms, `control` and
`window_sigma`, on the layout that NT-107's stage 3 would use (OPERATING_MODEL "Each arm's learning rate", D-074). It
chooses one LR per arm and judges neither arm against the other: a choice is an input to the stage-3 SPEC, not a verdict
(D-084 reading 3). The numbers below come from `spec_inputs.py` (stored light files only, CPU; committed right after this
SPEC, before any GPU time), sections A-H of `spec_inputs.txt`.

## Why this screen

1. **Today's network is served at its first or second epoch on this layout** (A). Every stored cell trained at LR 1e-3,
   batch 1024, `EARLY` 6, 43 steps per epoch:

   | network | cells | served epoch | median |
   |---|---|---|---|
   | before D-073: `control` of funnel_night_v1's screen and confirmation, and of acc_recheck_binance | 34 | 2-7 | 5 |
   | the D-073 bundle without `TRUNK_INPUT_NORM` (`hyg_noTIN`, the funnel's attribution) | 9 | 3-6 | 3 |
   | today's default: funnel `hygiene`, monitor_oos_v1, nt107_nt395_s2 `control` | 49 | 2-3 | 2 |
   | `window_sigma` (nt107_nt395_s2) | 7 | 1 on 6 folds, 2 on 1 | 1 |

   D-073 changed the network and kept the LR, which was never tested for it (D-086). The best validation epoch moved from
   about 5 to 2, and the input standardisation alone moved it by about one epoch. `window_sigma` puts it at the first
   epoch, the earliest point the early stopping sees.
2. **After that epoch the network fits the training block's noise** (C: the 14 cells of nt107_nt395_s2 this screen
   reuses). From the served epoch to the stop at epoch 7-9, the training objective falls to 0.51-0.64 of its value while
   the validation objective rises to 1.39-1.69 of it. The training direction BCE (the sum over three horizons; 2.08 is
   chance) falls from 2.06-2.08 to 0.82-1.27, and the validation one rises from 2.07-2.09 to 2.84-4.08.
3. **A lower LR separates two readings.**
   - The LR overshoots a better point inside the first one or two epochs. A lower LR lets the early stopping find it,
     and the forecast improves.
   - The network overfits from its first steps. A lower LR reaches the same point later, with no better forecast.

   NT-107's stage 3 needs each arm's LR either way. At the shared LR, window_sigma's effect (+0.0102) gives a 5-fold x
   3-seed stage 3 a power of about 0.03; at +0.020 it would be 0.875 (H; nt107_nt395_s2 `stage3_power.json`).
4. **The LR range test does not fit this question** (NT-408's acceptance allows it if the SPEC argues that it fits):
   - its curve is the training block's objective, which keeps falling in this regime (point 2); the turn that sets the
     served epoch is the validation objective's;
   - on today's configuration its indicator test is censored above in 11 of 12 tests, and one test's main edge moved 9
     grid steps between the fast and the deterministic path (lr_range_v3 F3 and F5, its REPORT on `nt-404`);
   - a band applies only to its own identity, which includes the batch size (256 on the screen layout, 1024 here).

   Its main lower edge (`L*` 6.31e-4 by lr_range_v3's SPEC, 5.01e-4 by the package; the band file waits for NT-414)
   would call both new values below "too low". On the 6-hour screen layout that means a higher LR lowers the training
   objective faster. Here the training objective is not what limits the served model (point 2).

   The instrument is therefore OPERATING_MODEL's other option, a 3-value sweep per arm. It runs on the verdict layout,
   not on the 6-hour screen layout, whose 360 windows at batch 256 give 1-2 steps per epoch and cannot reproduce a 30-day
   block's served epoch. NT-408's acceptance names this layout.

## Arms and learning rates

| arm | main LR | indicator LR | cells | variant of `configs/scenarios/nt408_arm_lr_s2.yaml` |
|---|---|---|---|---|
| control | 1e-3 (today) | 5e-3 | stored: nt107_nt395_s2's `control` | none |
| control | 5e-4 | 2.5e-3 | new | `control_lr5e4`: `LR: 0.0005` |
| control | 2.5e-4 | 1.25e-3 | new | `control_lr2p5e4`: `LR: 0.00025` |
| window_sigma | 1e-3 (today) | 5e-3 | stored: nt107_nt395_s2's `window_sigma` | none |
| window_sigma | 5e-4 | 2.5e-3 | new | `window_sigma_lr5e4`: `WINDOW_NORMALIZER: window_sigma`, `LR: 0.0005` |
| window_sigma | 2.5e-4 | 1.25e-3 | new | `window_sigma_lr2p5e4`: `WINDOW_NORMALIZER: window_sigma`, `LR: 0.00025` |

Everything else is nt107_nt395_s2's: `configs/default.yaml` and the overrides of `configs/scenarios/nt107_nt395_s2.yaml`.

- **The main LR: 1e-3, 5e-4 and 2.5e-4.**
  - Lower values only. Above 1e-3 the best epoch would fall inside the first epoch, below the early stopping's
    resolution of one epoch (43 steps). window_sigma is already there.
  - Factors 2 and 4. Suppose the training path depends on the LR times the number of steps (Adam's step is about the LR
    times a normalised direction), or, more cautiously, on its square root (an estimate, E). Then the served epoch moves
    to about 3-4 (control) and 1-2 (window_sigma) at 5e-4, and to about 4-8 and 2-4 at 2.5e-4: inside `EPOCHS` 14 with
    `EARLY` 6. At 1e-4, control's would be about 6-20, past `EPOCHS` by the first scaling, and those cells would cost
    the most.
  - Halving steps, the factor of the plateau schedule (`ReduceLROnPlateau` 0.5).
  - If 1e-3 comes out best, the screen cannot say whether a higher LR is better still; the REPORT says so.
- **The indicator LR: `INDICATOR_LR_MULT` stays 5,** so the indicator LR is 5 x the main LR in every cell.
  - Nothing measured bounds it on its own: lr_range_v3's indicator test is censored above (F3).
  - Both groups use Adam. Scaling both LRs by one factor runs the same training in smaller steps, to first order, which
    is the question here. Holding the indicator LR at 5e-3 while the main LR falls would also multiply the ratio of the
    two groups' speeds by 2 and 4, and a change in the forecast could not be attributed.
  - 5 is the ratio of every stored run. NT-097 found that a growing ratio (10-40, when the plateau schedule cut only the
    main LR) let the periods drift instead of settling (`training/callbacks.py`, `ReduceLRBothOptimizers`).
  - The 54 indicator logits cannot memorise 43,200 windows: the fit of point 2 is the main network's.
- **The schedule stays as configured:** `PATIENCE` 3, `EARLY` 6 and `EPOCHS` 14. The plateau schedule halves the main LR
  only, as `LR_SCHEDULE_BOTH_OPTIMIZERS` is false. A stage 3 runs on the same layout and schedule, so a choice made here
  carries over.
- **Within an arm and fold, the three cells differ only in the LR.** They have:
  - the same seed (0), and so the same initial weights;
  - the same statistics fitted before the first step (the trunk standardisation, the direction skip's logistic fit);
  - the same loss weights (the calibration pass reads forward passes and gradients only; it never steps an optimizer);
  - the same batches (`SHUFFLE_BUFFER` 0: a full reshuffle every epoch, seeded by `SEED`).

  The fast path's run-to-run noise is the only other difference.
- **`ratio_floor` (NT-395) is not in this screen.**
  - At 1e-3 it changed almost nothing against `control` (F). Its 7 fold differences have sd 0.0019 in h1 CRPSS (largest
    0.0043) and 0.0028 in `dir` (largest 0.0073). Its served epoch equals control's on every fold.
  - It has control's architecture and initial weights, and the floor acts only on flat stretches. So its LR response is
    control's within this screen's noise.
  - Two more cells per fold would fit 4-5 folds in 150 minutes on a quiet machine and 2-3 under load (E).
  - A stage 3 that carries it takes control's chosen LR and states this screen as the source of that LR.

## Data, layout, code

- **Data:** Binance BTC/USDT 1-minute, `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (sha256 b2b28099...,
  2025-10-01..2026-10-12, no gaps); a 60-bar window, horizons 10/15/20 minutes.
- **Layout:** nt107_nt395_s2's, the timed layout of funnel_night_v1: train 43,200, validation 30,000, calibration 30,000
  and OOS 14,851 minutes; gap 80; `BATCH_SIZE` 1024; `EPOCHS` 14; `SHUFFLE_BUFFER` 0. Strategy `calibrated_quantile`
  (D-009); costs 0 (D-044).
- **Seed 0, the fast path:** `DETERMINISTIC_GRU` is not set (D-082: screens stay fast), so the cuDNN run-to-run noise is
  inside every difference.
- **Code:** the worktree `D:/Разобрать/nt/nt_exp_408`, branch `nt-408` from `origin/remediation/plan` 7e0b4030. `src/`
  is never edited. Every launch starts from this worktree with `PYTHONPATH` at its `src`. The scenario, the strategy
  study, the scripts and the CPU checks' outputs are committed after this SPEC and before the first GPU launch. If the
  lead moves `src/` before the first launch (a fast-forward), the code-identity check below runs on the new `src/`, and
  the REPORT names the commit.
- **Store:** `D:/Разобрать/nt/nt_exp_408/runs` (`runs/scenarios/nt408_arm_lr_s2/`, new). The light files are
  committed; the heavy files stay in the worktree (NT-010).

### The LR 1e-3 cells are reused

The 1e-3 cells are nt107_nt395_s2's 14 `control` and `window_sigma` cells (B; the run ids are in its `results.json`).
They are not run again:

- That would add 2 cells per fold. 5 folds would then fit in 150 minutes only on a quiet machine (137-150 minutes), and
  3 folds under the load of nt107_nt395_s2 (E).
- It would buy only fresh run-to-run noise, small at served epoch 2: an h1 CRPSS range of 0.0015 over 3 runs (F).

The reuse holds only if this code trains and scores them as theirs did:

- **The configuration.** `configs/default.yaml` and `src/neural_trade/core/config.py` are unchanged from 4d604034, the
  stored cells' `src/` (the worktree `nt_exp_s2` holds it exactly), and the overrides are the same.
- **The training.** Between 4d604034 and 7e0b4030 only NT-337 touched the training path (`losses/functions.py`,
  `training/custom_model.py`, `utils/seeding.py`).
  - For a multi-series (OHLCV) input, which both arms have, it builds the same ops: the arithmetic rewrite is off there,
    and the sums are the same chain.
  - NT-337's qa-deep found the default network's graph identical node for node and the golden run equal.
  - The other changes in `src/`: the LR range test, the screen, the harness, the preflight's handling of machine
    failures and its band identity, the CLI, and comments.
- **The scoring.** The scorer, the evaluation, the calibration and the strategies are unchanged.
- **Checked before the first launch, on the CPU, one run at a time** (the memory gate below):
  - `scripts/golden_run.py record --setup wide --repo D:/Разобрать/nt/nt_exp_s2`, then `verify --repo
    D:/Разобрать/nt/nt_exp_408 --atol 0 --rtol 0`;
  - for each arm (`--set WINDOW_NORMALIZER=window_sigma` for window_sigma), each process with `PYTHONPATH` at that
    repo's `src`, which the census subprocesses inherit;
  - every array must be equal bit for bit. A failure is run again once (NT-411's rare load flake). A second failure
    voids the reuse: the screen stops before any GPU time, and the lead decides.
- **Checked again by the analysis.** Each new cell's `config.yaml` must equal the stored 1e-3 cell's of its arm and fold
  in every key except `LR`, the engine's paths (`MODEL_PATH`, `SCALER_PATH`, `ARTIFACTS_DIR`), and `PREFLIGHT` where the
  exception below applies. A difference stops the analysis.

### Preflight and monitor

They run as configured: `PREFLIGHT: block`, and `MONITOR_MODE: on` with thresholds v2. Before the first launch the
preflight's census and maths run on the CPU for the four new configurations (`preflight_check.py`, as nt107_nt395_s2's;
it also warms the cache). A blocking finding stops the screen before any GPU time; a warning (the advisory share check)
is recorded. There is one exception, fixed here:

- **The one-batch overfit check** (`configs/preflight_thresholds_v4.yaml`: 10 `train_step`s on one batch at the
  configured LRs must lower the loss by at least 0.11).
  - Its statistic moves with the LR by construction, and its own message names the learning rate first.
  - Its threshold, 0.11, is half the smallest reduction over the v4 calibration's 45 configurations x 5 draws (0.2216,
    `runs/impl_logs/nt-326/calibration_v4/table.md`), all at LR 1e-3. The stored cells read 0.33-0.37.
  - If it is the only finding of a configuration at 5e-4 or 2.5e-4, that variant gets `PREFLIGHT: warn`, and the REPORT
    says so. Every check still runs and is written to `preflight.json`; nothing else changes.
  - Such an LR, if chosen, cannot run a stage 3 under `PREFLIGHT: block`, and the comparator refuses a verdict on a
    `warn` run (`core/config.py`, `PREFLIGHT`). The REPORT then files the check's LR dependence for the lead before any
    stage 3.

## Folds

nt107_nt395_s2's 7 complete folds of set A: acc_recheck_binance's starts shifted by 14,851 minutes. Earlier exploration
already used their OOS blocks, so the blocks that no choice has used stay free for a stage 3.

| fold | train start | OOS anchors |
|---|---|---|
| -10 | 2025-10-27T16:46 | 2026-01-07 12:43 .. 01-17 20:13 |
| -6 | 2026-02-28T10:58 | 2026-05-11 06:55 .. 05-21 14:25 |
| -2 | 2026-07-02T05:10 | 2026-09-12 01:07 .. 09-22 08:37 |
| -8 | 2025-12-28T13:52 | 2026-03-10 09:49 .. 03-20 17:19 |
| -4 | 2026-05-01T08:04 | 2026-07-12 04:01 .. 07-22 11:31 |
| -9 | 2025-11-27T15:19 | 2026-02-07 11:16 .. 02-17 18:46 |
| -5 | 2026-03-31T09:31 | 2026-06-11 05:28 .. 06-21 12:58 |

- **Order:** as listed, nt107_nt395_s2's order, so a stop by the budget rule still spans the year. The driver runs one
  fold at a time and its four new cells in the variants' order, one cell per launch, from per-fold copies of the
  scenario (`folds: [f]` and an absolute `base_config`, as nt107_nt395_s2's `make_fold_specs.py` makes them).
- **Number of folds:** at least 5 and at most 7, set by the budget rule and never by results.
- **Never run:**
  - set A's folds -3 and -7: they have no 1e-3 cells, so each would cost 6 cells, and the 7 folds above already fill
    the cap on a quiet machine (E);
  - fold -1, the lockbox;
  - the 5 never-scored OOS blocks that nt107_nt395_s2's fold audit keeps for a stage 3 (B'(-1) and B'(5)..B'(8), its
    REPORT "The folds left for a stage 3").

## Metrics

Per cell, on its OOS block (the scorer's role `dev`):

- **The primary, which chooses: `crpss`,** the h1 CRPSS against `const_var`, the scorer's stored `h1/variance/crpss`.
  It is NT-107's stage-3 metric, the one on which window_sigma's lead was found.
- **Guard-rails:** `dir`, the mean over h0-h2 of the stored direction AUC (5 bps mask); and no collapse (the choice
  rule).
- **Registered secondaries, which never decide:**
  - the served epoch (`status.json` `weights_epoch`), the epochs run, and whether a cell reached `EPOCHS` before its
    6-epoch patience ran out (served epoch above 8: censored by `EPOCHS`);
  - the best validation objective (the minimum `val_loss` over the epochs), and `val_crps_h1` at the served epoch;
  - CRPSS at h0 and h2;
  - size (the h1 Spearman of the predicted sigma with |y_h1|) and `ldisp` / `adisp`, computed as nt107_nt395_s2's
    `analyze.py` computes them;
  - `coverage90` and `sigma_dispersion` at h1; the direction-signal state per horizon (D-066);
  - the references' h1 CRPSS (`rv_gauss`, `har`);
  - `sec_per_step` and the wall time (descriptive; this is not a timing study).

For the 1e-3 cells, the values are nt107_nt395_s2's `results.json` values where it has them (the same definitions), and
are read from their run files otherwise.

## The choice rule (per arm)

For an arm, F is the set of folds on which its three cells are done: the stored 1e-3 cell and the new 5e-4 and 2.5e-4
cells. The arm chooses only if F has at least 5 folds. For each L in {5e-4, 2.5e-4} and each fold f in F:

- d_L(f) = crpss(L, f) - crpss(1e-3, f), and the same difference of `dir`;
- the mean, the sd, and the 95% two-sided t-interval over F (|F| - 1 degrees of freedom).

**L qualifies** when all three hold:

1. **Gain:** the mean of d_L is at least +0.005 and its lower bound is above 0. This is the funnel's stage-2 rule at a
   minimum gain of +0.005, half of NT-107's minimum effect (+0.010). A smaller gain moves a stage 3's power little (H).
2. **Direction guard:** the upper bound of the `dir` difference is not below -0.005 (nt107_nt395_s2's guard).
3. **No collapse:** on no fold did a cell of (arm, L) fail for a reason other than the machine (a preflight block, a
   hard monitor alarm, a non-finite loss), and no cell of it has an h1 `sigma_dispersion` (the sd over the mean of the
   predicted sigma on the OOS block) below 0.05, a variance head that no longer varies. The 14 stored 1e-3 cells read
   0.154-0.559 (B).

**The choice:**

- no candidate qualifies: the arm keeps 1e-3;
- one qualifies: that one;
- both qualify: 2.5e-4 if the 95% t lower bound of d_2.5e-4 - d_5e-4 over F is above 0, otherwise 5e-4. Within the
  noise the larger LR is preferred: it is closer to the LR of every stored result, and its cells run fewer epochs in a
  stage 3, which costs +47.5% per step in the deterministic mode (lr_range_v3 F4).

The indicator LR is 5 x the chosen main LR. The rule reads set A's dev blocks only, never fold -1 or a block kept for a
stage 3. The analysis runs once, after the driver's last fold.

## Noise, and how the rule behaves (F, G)

| noise input | h1 CRPSS | dir |
|---|---|---|
| fast path, 3 runs of one cell at served epoch 2 (nt312_determinism): range | 0.0015 | 0.0003 |
| nt107_nt395_s2, `ratio_floor` - `control` (same initial weights, a tiny change): sd of the 7 fold differences | 0.0019 | 0.0028 |
| nt107_nt395_s2, `window_sigma` - `control` (a structural change): sd of the 7 fold differences | 0.0082 | 0.0089 |
| within-fold seed sd, today's network (funnel set B, 3 seeds x 5 folds) | 0.0054 | 0.0041 |

- The fold-to-fold spread of the level is far larger (control's h1 CRPSS is 0.0085-0.1354 over the 7 folds, B). The
  paired design removes it.
- acc_recheck_v1 part S measured a within-fold seed sd of 0.025 in h1 AUC, as large as the fold sd of 0.023 (D-070), but
  on capacity_v1's long-file folds and the network before D-073. On this layout today's network varies far less with the
  seed (0.0041 in `dir`).
- Within an arm, the LR cells share their initial weights and batches. So the sd of d_L should lie between the near-null
  pair's (0.0019) and the structural one's (0.0082). The planning values are 0.002, 0.004 and 0.0082.

G simulates the whole rule with independent noise per cell (40,000 draws per row). Each cell gives P(keep 1e-3) /
P(5e-4) / P(2.5e-4):

| true gains of 5e-4, 2.5e-4 | sd 0.002, 5 folds | sd 0.004, 5 folds | sd 0.0082, 5 folds | sd 0.0082, 7 folds |
|---|---|---|---|---|
| 0, 0 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.96 / 0.02 / 0.02 | 0.97 / 0.02 / 0.02 |
| +0.0025, +0.005 | 0.50 / 0.00 / 0.50 | 0.58 / 0.06 / 0.37 | 0.79 / 0.06 / 0.15 | 0.70 / 0.09 / 0.21 |
| +0.005, +0.010 | 0.00 / 0.02 / 0.98 | 0.02 / 0.22 / 0.77 | 0.42 / 0.15 / 0.43 | 0.21 / 0.22 / 0.56 |
| +0.010, +0.005 | 0.00 / 1.00 / 0.00 | 0.02 / 0.98 / 0.00 | 0.42 / 0.54 / 0.04 | 0.21 / 0.76 / 0.02 |
| +0.010, +0.010 | 0.00 / 0.97 / 0.03 | 0.00 / 0.96 / 0.04 | 0.27 / 0.53 / 0.20 | 0.10 / 0.75 / 0.15 |
| +0.010, +0.020 | 0.00 / 0.00 / 1.00 | 0.00 / 0.02 / 0.98 | 0.02 / 0.27 / 0.72 | 0.00 / 0.20 / 0.80 |
| -0.005, -0.010 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |

- With no true gain, an arm changes its LR with probability at most 0.04.
- A gain of +0.010 at both LRs is found every time at the two smaller sds. At sd 0.0082 an arm keeps 1e-3 in 27% of the
  draws on 5 folds and 10% on 7.
- The model leaves out a fold-level LR effect shared by both lower LRs, which would raise the correlation of d_5e-4 and
  d_2.5e-4 above 0.5. The REPORT gives the screen's own measured sds.

## What the screen can claim

Per arm, one of three outcomes:

- **L chosen** (5e-4 or 2.5e-4): L qualified. This is a lead that L suits the arm better than 1e-3 on this layout: a
  selection on 5-7 dev folds with one seed, not a verdict. With the served epoch, it reads as "the shared LR overshot for
  this arm".
- **1e-3 kept: the LR is not a lever here.** No candidate qualifies, and both candidates' upper bounds are below +0.005,
  so a gain of +0.005 or more is excluded at 95% for both. If the served epoch is later at the lower LRs, this reads as
  "the network overfits from its first steps, and a lower LR only delays it".
- **1e-3 kept: undecided.** No candidate qualifies, and a gain of +0.005 is not excluded.

Reported beside the outcome: **a lower LR hurts**, for a candidate whose upper bound is below 0.

The screen cannot claim:

- a verdict about either arm;
- anything about LRs above 1e-3;
- anything about the indicator LR apart from the main one;
- anything about another layout or the deterministic path. nt312_determinism put the two paths' h1 CRPSS 0.001-0.003
  apart at served epoch 2 on one cell, so the choice is assumed to carry over to a deterministic stage 3 (D-082). That is
  not tested here.

## The output for NT-107's stage 3

Per arm:

- the chosen main LR and indicator LR (5 x main), and the outcome above;
- the served epoch and the epochs run at each LR, per fold and as medians;
- h1 CRPSS and `dir` at each LR, and their paired differences against 1e-3 with their intervals;
- the material line at each LR (below).

For the pair:

- **E_naive:** the window_sigma - control difference in h1 CRPSS at the chosen LRs, over the folds both arms completed,
  with its 95% t-interval. The LRs were chosen on the same folds, so it is optimistic.
- **E_cv:** the same difference with each fold's LRs chosen by the rule on the other folds, averaged over the folds:
  leave one fold out, with the rule's thresholds and the t-quantile of the remaining folds (the 5-fold minimum does not
  apply to these inner choices). It is the screen's estimate, free of its own LR selection, of the effect a stage 3
  would meet.
- Both are measured on the folds on which window_sigma's lead was found, so both inherit that selection (nt107_nt395_s2
  REPORT: the estimate "is more likely too high than too low").
- **A stage 3's power** at E_cv and at E_naive: 5 folds x 3 seeds, the comparator's rule (confirmed when the 95% lower
  bound is at least +0.010), and the model of nt107_nt395_s2's `stage3_power.py`. The model takes this screen's
  interaction sd, from the 1-seed fold differences at the chosen LRs, and the within-fold seed sd 0.0054. At
  nt107_nt395_s2's noise, H gives 0.13 at +0.0125, 0.36 at +0.015, 0.66 at +0.0175 and 0.875 at +0.020.
- **The arm difference at the matched lower LRs** (window_sigma - control at 5e-4 and at 2.5e-4): descriptive, the LR x
  arm interaction.
- **The epochs per cell at the chosen LRs,** for the stage-3 SPEC's GPU estimate. Its deterministic pilot is its own
  (D-082).

The stage-3 SPEC uses the chosen LRs as they are (OPERATING_MODEL "Each arm's learning rate"). If the screen ends with
fewer than 5 folds for an arm, that arm has no choice, and a stage 3 states its LR as untested.

## The material line (D-084 reading 2)

- **How it is scored:** from the stored predictions through `neural-trade scenario rescore` (NT-076, with NT-367's
  checks), on the CPU. The study `configs/strategy_studies/nt408_arm_lr_s2_cost.yaml` has nt107_nt395_s2_cost's two
  entries: `calibrated_quantile` at fee 0 and at 10 bps per side. The 1e-3 rows come from nt107_nt395_s2's rescore
  `nt107_nt395_s2_cost-20261205T080047Z`, which has the same entries.
- **What it shows per arm and LR:**
  - the default strategy's net Sharpe, P&L per block (total return), gross edge per trade and trades per block, at both
    costs;
  - buy-and-hold on the same blocks;
  - the scorer's random entry at the same frequency (100 seeds).
- **Statistic:** the mean over the arm's complete folds, with a 95% t-interval over folds.
- **One figure** (`nt408_arm_lr_s2.png`, `figure.py`, `visualization/theme.py`):
  - per arm, the paired h1 CRPSS difference against 1e-3 at each lower LR, with its interval and the +0.005 line;
  - the served epoch per fold and LR;
  - the material line at both costs.
- The material line never decides. There is no hub card of its own: NT-107's card stays the experiment's card until a
  stage 3, and the REPORT gives the lead one line for it.

## GPU budget and stop rule

- **Cap: 150 GPU-minutes (2.5 GPU-hours, NT-408)** for the new cells. GPU time is the sum of the launches' wall times,
  failed launches included. The CPU steps before the first launch are not GPU time; their walls are recorded.
- **The cost model** (D: stored cells on this layout, 43 steps per epoch). A launch costs 16 s of process start, plus
  the cell's overhead (data, preflight, calibration pass, scoring), plus its epochs times the epoch time.

  | machine (stored cells) | epoch | overhead | sec_per_step |
  |---|---|---|---|
  | quiet (funnel_night_v1, 84 cells) | 18.5 s | 102 s | 0.430 |
  | loaded (nt107_nt395_s2 and monitor_oos_v1, 39 cells) | 33.4 s | 133 s | 0.797 |
- **The epochs.** A cell runs min(14, served epoch + 6) epochs. With the served epoch scaled from the 1e-3 cells (E), the
  four new cells of a fold run 35 (served epoch x k^0.5) to 43 (served epoch x k) epochs, 56 at most, where k = 2 or 4.

  | machine | minutes per fold | 5 folds | folds within 150 minutes |
  |---|---|---|---|
  | quiet | 18.7-21.2 (25.2 at most) | 94-106 (126 at most) | 7 (5 at most) |
  | loaded, as during nt107_nt395_s2 | 29.4-33.9 (41.1 at most) | 147-170 (205 at most) | 4-5 (3 at most) |

  So 5 or more folds need a machine quieter than during nt107_nt395_s2, with no full test suite during the screen.
- **The rule:**
  - Before each fold, with m the median GPU time of the screen's complete folds (34 minutes before the first): the fold
    starts only if the time used plus m is at most 150 minutes.
  - A started fold runs to its end. No launch starts, though, if the time used plus that cell's projection would pass
    180 minutes, the item's 3-hour cap (OPERATING_MODEL). The projection is the median wall of the screen's done cells
    of that variant, or 10 minutes before the first.
  - If the rule stops the screen with fewer than 5 complete folds, it is incomplete: the driver stops, and nothing is
    analysed. The lead may then allow a 5th fold within the item's 180 minutes, on the GPU-time record alone. No fold
    after the 5th runs past 150 minutes. Without that, the REPORT gives the folds as they are, with no choice.
- **Before every launch:**
  - the GPU is free (`nvidia-smi dmon -s um -c 10`: median sm at most 30%, fb at most 2000 MB);
  - the Windows commit charge is under 45 GB, and C: has at least 10 GB free;
  - no `pytest` run with `-n` is on the machine (RUNBOOK "Traps on this machine");
  - otherwise the driver waits 60 s and checks again. A failed check counts as busy, and the waits are not GPU time.
  - The CPU load before each launch is recorded. While the driver runs, it keeps a lock file (`logs/GPU_JOB.lock`) that
    other agents' quiet-window gates can see.
- **Failures:**
  - A cell that fails in the machine (MemoryError and the other infrastructure signatures) is re-run once, and both
    launches count.
  - A preflight block or a hard alarm is a finding. It is reported and not re-run, and that (arm, LR) cannot be chosen
    (the collapse guard).
  - Two unexplained failures in a row stop the driver for the experimenter.
- One GPU job at a time; no test suite runs from this worktree; the owner's other project is never touched.

## Expected outcome (an estimate, not a rule)

- The served epoch: control about 3-4 at 5e-4 and 4-8 at 2.5e-4; window_sigma about 1-2 and 2-4 (E).
- No expectation for the forecast. Each of the three outcomes is a result.

## Tries

- **This screen:** 2 arms x 2 candidate LRs: 4 qualify decisions, 4 direction guards, 4 collapse checks, and 1 primary
  metric.
- **Set A's blocks have carried earlier tries:**
  - nt107_nt395_s2's 2 arms, 4 decided hypotheses and 2 guard-rail checks;
  - the funnel's 4 screened hypotheses, 6 attribution tries and 2 NT-311 measures;
  - the D-084 stage-1 trading screens on stored predictions.

## Known before this SPEC was written

- nt107_nt395_s2's 21 cells and its REPORT, including every number of the 14 reused cells.
- The served epochs of 133 stored cells on this layout and file, and the training curves of nt107_nt395_s2's cells (A,
  C).
- lr_range_v3's REPORT on `nt-404` (F3-F5 and the candidate band), and nt312_determinism's run-to-run spread.
- No cell at an LR other than 1e-3 exists on this file. None was run or looked at.

## Deliverables

- REPORT.md, or its text if the harness refuses the write.
- `results.json` and the analysis script; the figure.
- The scenario and study files; `make_fold_specs.py`, `fold_specs/`, `driver.py`, `cells_wall.tsv` and
  `driver_log.txt`.
- The CPU checks' scripts and outputs (the code identity, the preflight).
- Every new cell's light files, and the rescore's.

Nothing in this SPEC changes after the first GPU cell. A deviation goes in the REPORT with its reason.
