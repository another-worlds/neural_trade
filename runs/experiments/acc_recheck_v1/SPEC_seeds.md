# SPEC: acc_recheck_v1 part S: reproducibility, seed noise and a 3-seed ensemble of the default network

Owner request 2026-11-27 (D-069): re-check the accuracy of the project's networks. This part re-checks the MVP's
headline number for today's default network, `gru_attention` on the micro layout: capacity_v1's control arm,
h1 direction AUC 0.5347 (fold SD 0.023) over judgement folds -96..-92, one seed (seed 0); `logreg_lags` 0.5523
on the same blocks (`runs/experiments/capacity_v1/REPORT.md`). Written and committed before any GPU time of
this part. **Descriptive: no verdict, no choice and no default change follows from it** (D-025 verdicts need
fresh judgement folds; these folds were already used by capacity_v1's verdict).

## Questions

- **R1 reproducibility.** Does today's code (the commit that adds this SPEC) reproduce the stored capacity_v1
  control cell of fold -92, seed 0 (`20261006T082900Z-61014d0-5eb30e65-control__f-92__s0`, code 61014d0,
  `src/` 590829b)? GRU training is deterministic on this GPU since NT-114/NT-074, and the golden record has
  stayed equal on every merge that could move it, so the expectation is bit-identical stored arrays
  (`predictions_oos.npz`) and scores. Any difference is reported with its cause (the commits since 590829b that
  touch the path, e.g. NT-124's "no direction signal" state changes calibrated P(up) only when the
  temperature fit hits its bound).
- **R2 seed noise.** Per fold, the SD over seeds {0 (stored), 1, 2} of h0/h1/h2 direction AUC (raw and
  calibrated P(up)), h1 Brier, h0-h2 CRPSS; the pooled within-fold seed SD next to the fold-to-fold SD.
- **R3 3-seed ensemble.** Per anchor, the mean of the three seeds' raw direction logits (and, separately, of
  their raw P(up)); the served delta and the variance averaged likewise. Per fold: ensemble AUC per horizon,
  Brier, Gaussian CRPS; paired difference "ensemble minus the mean of the three single seeds" over the 5 folds
  with a t interval (4 df). Reported, not judged: adopting ensembles needs its own backlog item and study.
- **R4 against the baselines (secondary).** The single seeds and the ensemble beside `logreg_lags` (0.5523, from
  capacity_v1's scores) and beside the CPU baselines recomputed on the same blocks by the lead's re-check
  (13-feature logistic regression, HAR for the variance head), when those exist.

## Conditions

- Scenario `configs/scenarios/acc_recheck_seeds.yaml`: capacity_v1's control arm (today's defaults: OHLCV + 14
  families, `DIRECTION_SKIP` on, `LAMBDA_SOFT_ECE 0`, `LAMBDA_VOL 0`), the same overrides (N_FOLDS 100,
  MAX_SEQUENCE_COUNT 1,500,000, VAL_FRACTION = CAL_FRACTION = 0.02, SHUFFLE_BUFFER 0, BATCH_SIZE 1024,
  EPOCHS 14), folds -96, -95, -94, -93, -92 (OOS 2023-01-13 .. 2023-03-15), seeds 1 and 2: 10 cells.
- Scenario `configs/scenarios/acc_recheck_repro.yaml`: the same, fold -92, seed 0: 1 cell, run FIRST.
- Data: `D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv` (absolute path; the file moved with the checkout,
  its sha256 is compared with the stored cell's meta.json `dataset`). Note: the lead's re-check is testing the
  claim (tactical H91) that this file is Bitstamp BTC/USD with a shifted clock before 2024-09-13; these folds
  lie in that regime. The numbers are reported as "long file, 2023-01..03", whatever its source turns out to be.
- Code pinned: a detached worktree at the commit that adds this SPEC, `PYTHONPATH` set to its `src`.

## Metrics and computation

Scores from each cell's `result.json` / `eval_report_dev.json`, and recomputed independently from
`predictions_oos.npz` (numpy/sklearn) for R2-R4; the two must agree, or the difference is explained.
Noise (D-012): per-fold AUC standard error from n_eff = N // horizon; fold-level intervals by t over 5 folds.

## GPU budget

11 cells. capacity_v1's control cells took train 392 s + score 211 s = about 10.1 minutes each (stored
`result.json` of fold -96); estimate 1.85 GPU-hours, **cap 2.5 GPU-hours** (stop at the cap and report what
finished). RUNBOOK GPU-free check before every cell; one cell at a time.

## Process note

The SPEC is lead-verified, not QA-checked: it draws no verdict and changes nothing (D-060 "QA by risk"); the
REPORT's numbers are checked by QA with the rest of acc_recheck_v1.

## Erratum (2026-11-28, appended after the results; the design above is unchanged)

R1's expectation of bit-identical arrays ("GRU training is deterministic on this GPU since NT-114/NT-074") was wrong
for the default mode: `DETERMINISTIC_GRU` is off and the runner does not call `seed_everything(deterministic=True)`,
so the attention model's cuDNN GRU trains non-deterministically (NT-074's own check). The H parts' gate measured the
run-to-run floor (AUC 0.035 / 0.011 / 0.020 at h0 / h1 / h2 on one fold); R1's differences lie inside it (qa-deep of
2026-11-28, cpu_recheck is in REPORT.md section 6.1).
