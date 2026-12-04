# NT-354 criterion 5 after repair round 2: PASS on the GPU

_Written by the lead from the experimenter's returned text (2026-12-04 morning); the harness kept the experimenter
from writing this file. Evidence: the light files in this folder (branch `nt-354c-gpu2` 607057f8), `summary.json`,
`run.sh`, `analyse.py`, the console logs and the nvidia-smi samples._

**Verdict: PASS.**
- The probe-on cell trains all 4 epochs on the GPU and passes three probed steps: 50, 100 and 150.
- Every `probe_grad_share_*` value is finite, and every term that carries weight has a non-zero share in each probed
  epoch.
- The logs have no memory error, no Grappler failure and no deterministic-kernel error.

## Setup

- **Code:** the pinned worktree at nt-354c e5a3b8ff (code fa8473e1). The row loop of the probe's Jacobian runs with
  `parallel_iterations=1`. `TF_DETERMINISTIC_OPS=1`, the package default, was on.
- **Cells:** copies of `configs/scenarios/monitor_v2.yaml` (arm `probe`: `PROBE_GRADIENTS` true, `PROBE_EVERY` 50) and
  `monitor_v2_noprobe.yaml` (arm `noprobe`), in `specs/`. `EPOCHS` was cut to 4 in both.
- **Layout:** fold -10, seed 0, on the Binance timed layout (a 30-day training block, batch 1024, 43 steps per epoch).
  A fresh store; the two cells ran one after the other at one sha.
- **Machine:** the GPU was idle before the start. CPU load was 91%, so every time below is indicative only.

## Runs

| cell | run id | status | wall |
|---|---|---|---|
| probe on, f-10 s0 | 20261204T015547Z-e5a3b8ff-7c4ce3e6-probe__f-10__s0-c0b84c | done, 4 epochs | 6.8 min (preflight included) |
| probe off, f-10 s0 | 20261204T020241Z-e5a3b8ff-874942ce-noprobe__f-10__s0-97af37 | done, 4 epochs | 6.3 min |

## (a) Probed steps and shares

The 51 `probe_grad_share_*` columns of `training_log.csv` cover 17 terms, each on the head, the trunk and the indicator
layer.

| epoch | probed step | finite | non-zero | non-finite |
|---|---|---|---|---|
| 1 | none (steps 1-43) | 51 | 0 | 0 |
| 2 | 50 | 51 | 28 | 0 |
| 3 | 100 | 51 | 28 | 0 |
| 4 | 150 | 51 | 31 | 0 |

- **Non-zero on all three groups:** casimir, coherence, crps, dir, hd, nll, point, t_perp and vol; inter_reg on the
  head. Some shares at step 50:
  - nll: head 0.241, indicator 0.385, trunk 0.245;
  - point: head 0.152, indicator 0.325, trunk 0.196.
- **Zero in every probed epoch:** soft_ece, pnl, trend, vac and dir_align, whose weights are 0 in the default config.
- **vac_overflow is zero** although its weight is 0.1. It likely depends on the vacuum term, which is off; that is not
  checked.
- **ife becomes non-zero at step 150,** as a hinge term that activates later.
- **The monitor** raised no alarms in the probe-on cell.

## (b) Log counts

| string | probe on | probe off |
|---|---|---|
| `function_optimizer failed` | 0 | 0 |
| `UnsortedSegmentSum` | 0 | 0 |
| `Deterministic GPU` | 0 | 0 |
| `ran out of memory` | 0 | 0 |
| `ResourceExhaustedError` | 0 | 0 |

## (c) Times (indicative: CPU at 91%, cells not interleaved)

| quantity | probe on | probe off |
|---|---|---|
| median s/batch, epochs 1-4 | 0.595, 0.448, 0.556, 0.608 | 0.529, 0.560, 0.480, 0.469 |
| `sec_per_step` (status.json) | 0.983 | 0.655 |
| `elapsed_seconds` (training) | 247.4 | 169.7 |

- **Unprobed steps** are within the noise of probe-off.
- **A probed step takes about 8 to 10 seconds**, read from tqdm's whole-second clock: step 50 about 8 s (the probe
  branch's graph build included), step 100 about 10 s and step 150 about 9 s.
- At `PROBE_EVERY` 50 the probe adds roughly 0.15-0.2 s to the average step. A D-018 number needs a quiet machine and
  interleaved cells.

## (d) GPU memory peak (nvidia-smi, 1 s samples)

Both cells peaked at 9,970 MiB, TF's reserved pool. In round 1 the probe-on cell peaked at 11,120 MiB, at its
out-of-memory error.

## GPU time

About 13.1 minutes against the cap of 25: probe on 6.8 min, probe off 6.3 min.

## Follow-up (P3)

Add a per-step `dt` to `steps.jsonl`, so a probed step's cost can be read exactly rather than from tqdm.
