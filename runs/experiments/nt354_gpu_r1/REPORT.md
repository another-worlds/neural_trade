# NT-354 criterion 5 after repair round 1: FAIL, with a new cause

_Written by the lead from the experimenter's returned text (2026-12-04 morning); the harness kept the experimenter
from writing this file. Evidence: the light files in this folder (branch `nt-354c-gpu` 635e128d), `summary.json`,
`run.sh`, `analyse.py`, the console logs and the nvidia-smi samples._

**Verdict: FAIL.** The probe-on cell still does not pass a probed step on the GPU, but the cause has changed.

- **Repair round 1 removed both earlier errors.** The logs hold no deterministic-kernel error and no Grappler warning.
- **The first probed step (step 50) now runs out of GPU memory** inside the per-row loop of the Jacobian:

```
ResourceExhaustedError: failed to allocate memory
  [[{{node gradient_tape/cond_4/while/custom_train_model/model/learnable_indicators/mul_232/Mul_1}}]]
  at custom_model.py:939  grads = tape.gradient(targets, all_vars, output_gradients=tf.one_hot(i, n_t, ...))
  (from custom_model.py:943  rows_out = _for_loop(_row, ..., n_t))
bfc_allocator: Allocator (GPU_0_bfc) ran out of memory trying to allocate 801.56MiB
```

## Setup

- **Code:** the pinned worktree at nt-354c a5771e4e (code ccf39836), with `TF_DETERMINISTIC_OPS=1` (the package
  default).
- **Cells:** copies of `configs/scenarios/monitor_v2.yaml` (arm `probe`: `PROBE_GRADIENTS` true, `PROBE_EVERY` 50) and
  `monitor_v2_noprobe.yaml` (arm `noprobe`), in `specs/`. `EPOCHS` was cut from 14 to 4 in both.
- **Layout:** fold -10, seed 0, on the Binance timed layout (a 30-day training block, batch 1024, 43 steps per epoch).
- **Store:** a fresh store, `store/`. The two cells ran one after the other at the same sha.
- **Machine:** the GPU was idle before the start (546 MiB used by the desktop, 0% utilisation). CPU load was 30% at
  the start. Timings are indicative.

## Runs

| cell | run id | status | wall |
|---|---|---|---|
| probe on, f-10 s0 | 20261204T013036Z-a5771e4e-7c4ce3e6-probe__f-10__s0-c0b84c | failed at step 50 (GPU OOM); epochs_completed 1, val_loss 6.706 | 2.5 min |
| probe off, f-10 s0 | 20261204T013307Z-a5771e4e-874942ce-noprobe__f-10__s0-97af37 | done, 4 epochs | 4.5 min |

## (a) Past steps 50 and 100?

**No.**
- The cell trained steps 1-49 and failed at step 50.
- `probe.jsonl` holds only the epoch-0 health statistics.
- The 51 `probe_grad_share_*` columns are all 0.0, because no probed step ran.

## (b) Log counts

| string | probe on | probe off |
|---|---|---|
| `function_optimizer failed` | 0 | 0 |
| `UnsortedSegmentSum` | 0 | 0 |
| `Deterministic GPU` | 0 | 0 |
| `ran out of memory` | 1 | 0 |
| `ResourceExhaustedError` | 1 | 0 |

## (c) Step times (indicative; CPU at about 30%)

| quantity | probe on | probe off |
|---|---|---|
| epoch 1 wall (43 steps, build included) | 66 s | 50 s |
| median s/batch, epoch 1 (unprobed) | 0.512 | 0.422 |
| median s/batch, epoch 2 (unprobed; probe on: steps 44-49 only) | 0.417 | 0.541 |
| median s/batch, epochs 3-4 | - | 0.412, 0.402 |

- **Unprobed steps, probe on against probe off, at one sha:** about 0.42-0.51 s against 0.40-0.54 s. The first
  attempt's 1.0 against 0.45 s does not come back. A D-018 number still needs a quiet machine with interleaved cells.
- **Build cost:** the probe branch's graph build adds about 16 s to epoch 1.

## (d) GPU memory peak (nvidia-smi, 1 s samples)

The probe-on cell peaked at 11,120 MiB, at the OOM; the probe-off cell at 9,970 MiB. The card has 12,282 MiB, and TF's
allocator reserves most of it in both cells.

## Why it runs out of memory

- **Checked in the TF source:** the row loop is `parallel_for.control_flow_ops.for_loop`, called without
  `parallel_iterations`. In TF 2.10 it then calls `while_loop` with TF's default of 10 parallel iterations.
- **Hypothesis, not tested:** with 18 rows and up to 10 in flight, each a full forward and backward pass at batch 1024,
  many rows' activations are live at once. The failing request is 801.56 MiB for one learnable-indicator tensor in the
  loop body.
- **Candidate fixes**, each to be shown on the GPU:
  - `parallel_iterations=1`;
  - the probe on a sub-batch, for example 256 windows;
  - the row loop on `/CPU:0`.

## GPU time

About 7.0 minutes against the cap of 25: probe on 2.5 min, probe off 4.5 min.
