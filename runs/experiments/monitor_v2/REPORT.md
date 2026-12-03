# monitor_v2: REPORT (2026-12-03, against SPEC.md of 36ec1f48)

NT-333, criteria 1 to 3.

- **Who wrote this file.** The lead, from the findings that `experimenter-maths` returned as text. The harness did not
  let the subagent write this file itself ("subagents return findings as text").
- **Evidence.** Every run id and number below is in the files this study committed on `nt-333-exp`.

**Setup:**
- data: Binance BTCUSDT 1-minute bars, 2025-10-01..2026-10-12;
- layout: acc_recheck_binance's timed layout (train 30 days; val and cal 30,000 bars each; OOS 14,851 bars), 60-bar
  window, horizons 10/15/20, batch 1024, at most 14 epochs;
- network: the default since NT-323 (D-073's bundle);
- code: `src/` of 130e449b. The run ids carry 31e4106a.

## Outcome

- **v2 is frozen and committed alone.** `configs/monitor_thresholds_v2.yaml` (7a6a8a85), sha256
  `325fb15963c7640ce57274ca0bb65d0b1fea2d8332893e561d81a8662e73b078` (LF bytes; also in `thresholds_v2.sha256`). v1 is
  unchanged (98abc364...).
- **Calibration set.** v1's rules, applied by `scripts/calibrate_monitor.py`'s own functions (driven by
  `calibrate_v2.py`, 1ceede4e), on 18 healthy cells: 9 dev folds × 2 seeds. All are `done` and none is excluded. The
  script's own command line wrote a byte-identical file.
- **The gradient probe failed on the GPU** (next section). The SPEC's pre-registered fallback ran: all 18 cells trained
  with the probe off.
  - Criterion 1's probe-on runs do not exist.
  - `grad_share_low/high` keep v1's structural values (1e-4, 0.95).
- **Changes from v1.** Six thresholds change. The other ten keep v1's value because a structural bound or a floor binds.
- **GPU time:** 5,124 s, which is 1.42 h of the 3.0 h cap.
- **The two overfitting detectors.** `gap_growth` and `val_far_below_baseline` fire on 3 of 42 runs out of sample: 7.1%,
  with a Clopper-Pearson 95% interval of 1.5-19.5%. v1 fires on the same 3. 5% is not shown, and the SPEC's 10% flag is
  not raised. The true uncertainty is wider than this interval: the held-out cells' training blocks overlap the
  calibration folds by 10.3 or 20.6 days of 30, and fires cluster by fold, so the 42 runs are not independent (qa-deep,
  erratum below).

## The probe defect

- **The failure.** The pilot cell `runs/scenarios/monitor_v2/20261203T153258Z-31e4106a-865fd87e-probe__f-10__s0-c0b84c`
  failed on its first training step. The error was `UnknownError: JIT compilation failed` at `FloorMod_1`. It comes from
  `src/neural_trade/training/custom_model.py:816`:
  `do_probe = tf.equal(tf.math.floormod(self.optimizer.iterations, probe_every), 0)`.
- **The cause.** An int64 FloorMod needs XLA JIT on this GPU, and that compiler is not installed. RUNBOOK "Traps on this
  machine" says to pin such ops to `/CPU:0`. Lines 486-488 do this for `TRAIN_METRICS_EVERY`; line 816 does not.
- **What it blocks.**
  - Probe-on training on the GPU, including NT-051's `reference` profile and NT-098.
  - The probe's GPU cost is unmeasured; every probe run so far was on the CPU.
- **The fix** is an implementer's item: NT-354.

## The cells

The cells are in `runs/scenarios/monitor_v2_noprobe/` (`configs/scenarios/monitor_v2_noprobe.yaml`). Wall time is the
process from launch to exit (`cells_wall.tsv`). `gap_growth` and `val_far` are each cell's worst epoch value.

| run id | fold | seed | epochs | best epoch | train s | s/step | wall s | gap_growth | val_far | v1 live alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37 | -10 | 0 | 8 | 2 | 192 | 0.448 | 273 | 1.054 | 0.254 | - |
| 20261203T154130Z-31e4106a-bfba2ee2-noprobe__f-10__s1-97af37 | -10 | 1 | 8 | 2 | 215 | 0.506 | 307 | 0.833 | 0.199 | - |
| 20261203T162216Z-31e4106a-558990a2-noprobe__f-9__s0-97af37 | -9 | 0 | 8 | 2 | 194 | 0.472 | 273 | 0.938 | 0.291 | - |
| 20261203T162707Z-31e4106a-c061878f-noprobe__f-9__s1-97af37 | -9 | 1 | 9 | 3 | 229 | 0.468 | 307 | 1.039 | 0.247 | - |
| 20261203T160407Z-31e4106a-5250c572-noprobe__f-8__s0-97af37 | -8 | 0 | 8 | 2 | 180 | 0.441 | 244 | 1.868 | 0.540 | gap_growth, val_far (soft) |
| 20261203T160824Z-31e4106a-400017b4-noprobe__f-8__s1-97af37 | -8 | 1 | 8 | 2 | 214 | 0.439 | 285 | 0.774 | 0.114 | - |
| 20261203T165245Z-31e4106a-44385b2a-noprobe__f-7__s0-97af37 | -7 | 0 | 8 | 2 | 210 | 0.474 | 295 | 1.079 | 0.291 | - |
| 20261203T165754Z-31e4106a-13c074ce-noprobe__f-7__s1-97af37 | -7 | 1 | 9 | 3 | 209 | 0.443 | 289 | 0.737 | 0.117 | - |
| 20261203T154649Z-31e4106a-8484763a-noprobe__f-6__s0-97af37 | -6 | 0 | 8 | 2 | 183 | 0.429 | 249 | 1.198 | 0.336 | - |
| 20261203T155105Z-31e4106a-dd291e17-noprobe__f-6__s1-97af37 | -6 | 1 | 9 | 3 | 198 | 0.428 | 254 | 0.807 | 0.153 | - |
| 20261203T163218Z-31e4106a-840c6dc1-noprobe__f-5__s0-97af37 | -5 | 0 | 8 | 2 | 175 | 0.426 | 228 | 1.552 | 0.478 | - |
| 20261203T163618Z-31e4106a-9ba20c65-noprobe__f-5__s1-97af37 | -5 | 1 | 9 | 3 | 223 | 0.492 | 310 | 1.379 | 0.360 | - |
| 20261203T161318Z-31e4106a-7a34af50-noprobe__f-4__s0-97af37 | -4 | 0 | 8 | 2 | 181 | 0.431 | 239 | 1.176 | 0.236 | - |
| 20261203T161726Z-31e4106a-ae7dfa82-noprobe__f-4__s1-97af37 | -4 | 1 | 9 | 3 | 210 | 0.458 | 278 | 1.369 | 0.296 | - |
| 20261203T164148Z-31e4106a-4bcf8a8a-noprobe__f-3__s0-97af37 | -3 | 0 | 8 | 2 | 243 | 0.487 | 354 | 1.309 | 0.416 | - |
| 20261203T164749Z-31e4106a-35208446-noprobe__f-3__s1-97af37 | -3 | 1 | 9 | 3 | 215 | 0.440 | 286 | 0.903 | 0.182 | - |
| 20261203T155530Z-31e4106a-0a39d67e-noprobe__f-2__s0-97af37 | -2 | 0 | 9 | 3 | 195 | 0.423 | 248 | 1.407 | 0.429 | - |
| 20261203T155948Z-31e4106a-f2645811-noprobe__f-2__s1-97af37 | -2 | 1 | 9 | 3 | 192 | 0.425 | 247 | 1.073 | 0.331 | - |

All 18 cells are healthy by the SPEC's three rules (`calibration/healthy.json`).

## v1 against v2, with the healthy-run rates

How to read the columns:
- **healthy range:** each cell's worst value over the 18 cells. For the `tiny_rule` detectors it is the pooled epoch or
  window values.
- **v1 live:** the alarms v1 raised during training.
- **held out:** the 24 funnel_night_v1 hygiene cells, epoch detectors only.
- **LOFO:** leave one fold out.

| detector | sev, op | v1 | v2 | v2 from | healthy range | v2 in sample | v1 live | held out v2 / v1 | LOFO v2 |
|---|---|---|---|---|---|---|---|---|---|
| `loss_spike` | soft, gt | 15.01 | **9.949** | 10 × the largest window ratio | 0.616-0.995 (464 ratios) | 0/18 | 0/18 | n/a | 0/18 |
| `divergence` | hard, gt | 20 | 20 | the floor 20 binds | 0.453-0.995 (518 ratios) | 0/18 | 0/18 | n/a | 0/18 |
| `loss_flat` | soft, lt | 0.01 | 0.01 | structural bound | 0.057-0.102 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `loss_growth` | hard, gt | 2 | 2 | structural bound | 0.957-0.987 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `oscillation_clipped` | soft, gt | 0.25 | 0.25 | structural bound | 0 on every cell | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `grad_share_low` | soft, lt | 1e-4 | 1e-4 | v1 fallback: no probe-on cell | - | n/a | skipped | n/a | n/a |
| `grad_share_high` | soft, gt | 0.95 | 0.95 | v1 fallback: no probe-on cell | - | n/a | skipped | n/a | n/a |
| `value_share_low` | soft, lt | 0.01 | 0.01 | structural bound | 0.159-0.177 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `value_share_high` | soft, gt | 0.8 | 0.8 | structural bound | 0.307-0.366 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `p_up_collapsed` | soft, lt | 0.02 | 0.02 | structural bound | 0.115-0.402 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `p_up_constant` | soft, lt | 0.002982 | **0.0008957** | a tenth of the smallest | 0.00896-0.370 (456 values) | 0/18 | 0/18 | n/a | 0/18 |
| `sigma_collapse` | soft, lt | 0.05161 | **0.03744** | a tenth of the smallest | 0.374-3.669 (456 values) | 0/18 | 0/18 | n/a | 0/18 |
| `sigma_explode` | soft, gt | 27.32 | **36.69** | 10 × the largest | 0.374-3.669 (456 values) | 0/18 | 0/18 | n/a | 0/18 |
| `gru_saturation` | soft, gt | 0.9 | 0.9 | the floor 0.9 binds | 5.1e-7 to 0.0050 (152 values) | 0/18 | 0/18 | n/a | 0/18 |
| `periods_at_bounds` | soft, gt | 0.25 | 0.25 | structural bound | 0-0.019 | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `lambda_at_clamp` | soft, gt | 0.5 | 0.5 | structural bound | 0 on every cell | 0/18 | 0/18 | 0/24, 0/24 | 0/18 |
| `gap_growth` | soft, gt | 1.572 | **1.868** | order statistic, k = 0 | 0.737-1.868 (median 1.076) | 0/18 | 1/18 | 2/24, 2/24 | 1/18 |
| `val_far_below_baseline` | soft, gt | 0.5266 | **0.5401** | order statistic, k = 0 | 0.114-0.540 (median 0.291) | 0/18 | 1/18 | 2/24, 2/24 | 1/18 |

Sources: `calibration/summary.md`, `calibration_thresholds.json`, `calibration_tiny_thresholds.json`,
`replay_in_sample.json`, `v1_live_vs_replay.json`, `held_out.json` and `lofo.json`.

**`gap_growth` and `val_far_below_baseline`.**
- Each threshold is the largest value of the 18 cells (k = 0). One cell sets both: fold -8, seed 0, the only cell on
  which v1 fired live.
- Out of sample they fire on 1 of 18 (LOFO) and 2 of 24 (held out): 3 of 42, 7.1% (95% interval 1.5-19.5%).
- v1 also fires on 3 of those 42 runs, so v2 changes nothing measurable there. It only removes v1's one in-sample fire.
- The fires concentrate on runs trained on the fold -8 data (December 2025 to February 2026) and on funnel set A's fold
  -4. All are seed 0, and all overfit hard.
- Seeds move these statistics as much as folds do: on fold -8 the two seeds gave 1.868 and 0.774.

**The other changes.**
- `loss_spike` becomes more sensitive. The largest healthy 10-batch window ratio was 0.995 (no window rose above the
  median of the previous 20), so ten times it is 9.949.
- `p_up_constant` becomes less sensitive. The smallest healthy P(up) spread on the probe batch was 0.009 here, against
  0.030 in v1's tiny CPU runs.
- `sigma_collapse` and `sigma_explode` widen. The healthy sigma ratio spans 0.37-3.67 on real runs, against 0.52-2.73 on
  the tiny runs.

## Replay against the file

1. **In sample: pass.** No detector fires on any cell, with the step windows and the merged epoch rows replayed. The
   script's `verify_file` gives 0/18 (`calibration/verify_v2/`).
2. **Held out.** All 24 held-out cells are healthy. v2 and v1 each fire `gap_growth` and `val_far_below_baseline` on 2 of
   them (95% interval 1.0-27%): `funnel_night_v1_screen` f-8 s0 (`...414b0390...`) and f-4 s0 (`...d99ca4ae...`). No other
   detector fires.
3. **Stored runs (information only).** 209 healthy stored runs: 123 control-like and 86 hygiene, which includes partial
   bundles.

   | detector | control-like v1 | control-like v2 | hygiene v1 | hygiene v2 |
   |---|---|---|---|---|
   | `gap_growth` | 0/106 | 0/106 | 9/86 (10.5%) | 6/86 (7.0%) |
   | `val_far_below_baseline` | 1/113 | 1/113 | 6/86 (7.0%) | 5/86 (5.8%) |
   | `p_up_collapsed` | 6/113 | 6/113 | 0/86 | 0/86 |

   - Where v2's six hygiene `gap_growth` fires fall: the two held-out cells above, two attribution cells at fold -8
     (`hyg_noVC`, `hyg_noLET`), and NT-328's two tiny CPU live runs.
   - `p_up_collapsed` fires only on old-code NT-336 bisection runs (P14 a/c/g, P58 g, P29 h, P43 h).

## Diagnostics

- **The expected rate on a new run** is (k + 1)/(n + 1) = 1/19 = 5.3%, if runs are exchangeable.
- **Leave one fold out:** `gap_growth` and `val_far_below_baseline` fire on 1 of 18, the f-8 s0 cell. The other folds'
  thresholds for them are 1.553 and 0.478. Nothing exceeds 10%.
- **v1 live alarms:**
  - the replay reproduces them on 18 of 18 cells;
  - v1 raised 3 soft alarm records from 2 detectors, all on f-8 s0 (erratum below);
  - no hard alarm fired.
- **The bare order statistic for the output-probe detectors** (information only):

  | detector | order statistic | v2 |
  |---|---|---|
  | `p_up_constant` | 0.008957 | 0.0008957 |
  | `sigma_collapse` | 0.3744 | 0.03744 |
  | `sigma_explode` | 3.669 | 36.69 |
  | `gru_saturation` | 0.00497 | 0.9 |

  The bare statistic would fire at the healthy extremes, so v2 keeps v1's margins (SPEC).

## GPU time

| part | cells | GPU s |
|---|---|---|
| probe pilot (failed) | 1 | 158 |
| fallback cells (228-354 s, mean 276 s) | 18 | 4,966 |
| **total** | 19 | **5,124 (1.42 h of 3.0 h)** |

- The budget rule never bound.
- The cells took 3.8-5.9 minutes each.
- CPU load was 4-84% before the cells, from other agents' suites.
- One GPU job ran at a time. The GPU check passed before each cell (median sm 0-4%, fb at most 769 MB; erratum below).

## What could not be calibrated, and why

- **`grad_share_low/high`.** No probe-on run exists, because of the defect. Calibrating them needs:
  - NT-354's fix;
  - about 19 probe-on GPU cells (k = 0 at 5%), at an unmeasured cost;
  - a v3 file;
  - a decision on a structural bound first.
- **Hard-detector sensitivity.** That is NT-327's injected-fault tests.
- **Degenerate statistics** keep their structural bounds: `oscillation_clipped` and `lambda_at_clamp` are 0 on every
  cell, and `periods_at_bounds` is at most 0.019.
- **5% for `gap_growth` and `val_far_below_baseline`** is not shown out of sample. More folds, or a structural bound for
  overfitting, would settle it.

## Criterion 3

As the SPEC says, the screen should not carry the monitor, with v1 or v2:
- most detectors cannot evaluate a 2-epoch trial of 4-12 steps;
- the thresholds do not transfer to 6-hour blocks;
- the screen's rules already cover what the monitor could judge there;
- the probe model would be recompiled for every reused-graph trial.

Proposed item: the screen's row records the output-probe statistics at each trial's end, and a screen campaign calibrates
rules for them.

## Deviations from the SPEC

1. The probe failed in the first cell, so the fallback ran as written.
2. The cost estimate did not apply.

Nothing else changed after the first GPU cell.

## Found, not done

1. **P1:** the probe's FloorMod at `custom_model.py:816` is not pinned to the CPU (NT-354).
2. **`calibrate_monitor.py` gaps:**
   - (a) it reads only `metrics.jsonl`;
   - (b) `main()` includes failed cells;
   - (c) `build_yaml` writes "v1" into every file;
   - (d) `grad_share` has no structural bound once runs carry the probe.
3. No test pins v2's sha256.
4. The trainer loads v1. Switching to v2 is the lead's decision, then an implementer's change.
5. The screen item above.
6. The heavy files of these 19 cells exist only in `D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2*/`.

## Files

- `SPEC.md` (36ec1f48).
- `run_cells.sh` and the two scenario files (31e4106a).
- `calibrate_v2.py` (1ceede4e).
- The v2 file (7a6a8a85).
- The cells' light files, `cells_wall.tsv`, `thresholds_v2.sha256`, `calibration/` and `calibration_stdout.txt`
  (4fe5e5a9).
- RUNBOOK "Training monitor" (bf72388b).
- This REPORT.

## Erratum (the lead, 2026-12-03 night, from qa-deep's check of 663ee8dc)

qa-deep recomputed about 20 of this REPORT's numbers with its own code (`D:/Разобрать/nt/nt_qa/nt333/`). All matched
except the following, which are corrected above:
- **GPU check.** It read "median sm 0%, fb at most 684 MB". The driver logs give a median sm of 0-4% and a maximum fb
  of 769 MB; 684 MB was the pilot's check. Every value is within the 30% / 2,000 MB rule.
- **v1's live alarms.** It read "2 soft alarms". There are 3 alarm records from 2 detectors: `gap_growth` at epochs 7
  and 8, and `val_far_below_baseline` at epoch 8.
- **Line numbers.** The pinned `TRAIN_METRICS_EVERY` FloorMod sits at lines 486-488, not 487-489.
- **Out-of-sample interval.** The text beside "3 of 42" now says why the true uncertainty is wider than the
  Clopper-Pearson interval.
- **The SPEC's header** says "fixed ~20:45 local". Its commit time is 20:30:59 (36ec1f48), still before any GPU time.

