# NT-354 criterion 5: one probe-on GPU cell against the probe-off cell (FAIL)

_Written by the lead from the experimenter's returned text (2026-12-04 night). The harness kept the experimenter
from writing this file. Evidence: the light files in this folder and in `store/`, branch `nt-354-gpu` 80da524a._

**Verdict: FAIL.** The probe-on cell does not train on the GPU.
- NT-354's fix works for the error it targeted. The cadence predicate no longer fails with
  `JIT compilation failed [[{{node FloorMod_1}}]]`, and the cell trains its first 50 steps.
- The first probed step, step 50, then fails with a new error inside the probe's Jacobian:

    UnimplementedError: Deterministic GPU implementation of unsorted segment reduction op not available.
      [[{{node gradient_tape/cond_4/UnsortedSegmentSum}}]]
      at custom_model.py:928  jac = tape.jacobian(stacked_targets, all_vars, experimental_use_pfor=False)

**The cause.**
- `import neural_trade` sets `TF_DETERMINISTIC_OPS=1` by default (`src/neural_trade/__init__.py:26`, D-025).
- Under that flag, TF 2.10 has no deterministic GPU kernel for `UnsortedSegmentSum`.
- The backward pass of a gather inside the probe's while-loop Jacobian needs that op.
- The stock training step does not hit this, because the probe-off cells train. The CPU tests did not see it either,
  because the CPU kernel exists.

Grappler also logged a warning at the first trace of the probe branch:
`function_optimizer failed: INVALID_ARGUMENT: Input 0 of node cond_4/then/_509/cond_4/while/enter/_4277 was passed
float ... incompatible with expected variant`. The step did not fail on it.

## Setup

- **Code:** pinned worktree `D:/Разобрать/nt/nt_exp_354`, detached at 7bb657d0 (the NT-354 merge),
  `PYTHONPATH=<worktree>/src`.
- **Probe-on cell:** `configs/scenarios/monitor_v2.yaml`, arm `probe` (`PROBE_GRADIENTS` true, `PROBE_EVERY` 50),
  fold -10, seed 0.
- **Probe-off cell:** `configs/scenarios/monitor_v2_noprobe.yaml`, arm `noprobe`, the same overrides without the probe.
- **Data and layout:** the Binance timed layout.
  - Training: 30 days, batch 1024, 43 steps per epoch, at most 14 epochs. Epochs were not cut.
  - Data file: `nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`.
- **Store:** `runs/experiments/nt354_gpu/store/`, a fresh store (see "Attempts").
- **Machine:** CPU load was 88-90% from other agents' test suites, and Windows commit headroom was 12 GB free of 85 GB.
  Every timing below is indicative only; none of it is a D-018 number.

## Attempts

1. **Attempt 1** (`attempt1/`): the store was the worktree's own `runs/`. That store already holds NT-333's tracked
   pilot cells, so the engine ran the wrong cell in one spec and nothing in the other.
   - In `monitor_v2`, `probe__f-10__s0` counted as failed and was skipped, so `--max-cells 1` ran `probe__f-10__s1`
     instead.
   - That cell failed in the preflight. Its knob census subprocess could not import TensorFlow ("DLL load failed ...
     the paging file is too small"), which is host memory pressure.
   - In `monitor_v2_noprobe`, every cell was already done, so nothing trained.
   - The failed cell: `runs/scenarios/monitor_v2/20261203T200543Z-7bb657d0-78a86a9d-probe__f-10__s1-c0b84c`.
2. **Attempt 2**, with a fresh store:
   - **Probe, f-10, s0:** run `20261203T200836Z-7bb657d0-47581946-probe__f-10__s0-c0b84c`. It failed at step 50, the
     first probed step, with the error above. `status.json` shows `epochs_completed` 1 and `val_loss` 6.708.
   - **Noprobe, f-10, s0:** run `20261203T201533Z-7bb657d0-89aca59e-noprobe__f-10__s0-97af37`. It failed in the
     preflight (`PREFLIGHT: block`): the knob census got `ResourceExhaustedError()` on 4 knobs. This was memory
     pressure from the concurrent suites. The stored pilot of the same cell (31e4106a) passed its census.
   - Neither cell was retried. A cost comparison has no probe-on side to compare against. A probe-on retry with
     determinism switched off would change the configuration and overrun the cap.

## Cost (indicative; the CPU was loaded at about 90%)

The probe-off reference is NT-333's stored pilot of the same fold and seed:
`runs/scenarios/monitor_v2_noprobe/20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37`. It ran at code
31e4106a, at another time and under another load, so this comparison is weak.

| quantity | probe on (7bb657d0, f-10 s0) | probe off (pilot 31e4106a, f-10 s0) |
|---|---|---|
| status | failed at step 50 (the first probed step) | done, 8 epochs (early stop) |
| first epoch, wall | 226 s for 43 steps; the first batch alone 183 s (graph build) | 23.7 s |
| unprobed steps after the build | about 1.0 s per step | about 0.45 s per step |
| `sec_per_step` in result.json | 5.90 (one epoch, build included) | 0.448 |
| a probed step | not measured: the first one fails | n/a |
| GPU memory peak (nvidia-smi, 1 s samples) | 10,133 MiB | not sampled; this session's probe-off attempt peaked at 10,134 MiB in its census before it failed |

- The memory peaks cannot tell the arms apart: they include the preflight census subprocess on the same GPU.
- The doubled unprobed step time is suggestive only. It needs both cells at one sha, interleaved, on a quiet machine
  before anyone reads it as a cost of the probe's `tf.cond` in the step.

## GPU time

About 12 minutes of wall time against the item's cap of 20:

| attempt | cell | minutes |
|---|---|---|
| 1 | probe | 2.3 |
| 1 | noprobe | 0.4 |
| 2 | probe | 7.2 |
| 2 | noprobe | 2.1 |

## What it means for the backlog

- **NT-354 criterion 5 fails.** The probe cannot train on the GPU with the default `TF_DETERMINISTIC_OPS=1`.
- **The fix is an implementer-maths item** (the training step). Candidate fixes:
  - run the Jacobian on `/CPU:0`;
  - avoid the gather whose gradient becomes `UnsortedSegmentSum` in the non-pfor Jacobian;
  - switch determinism off only around the probe.

  Its acceptance needs a GPU run, because the failure does not reproduce on the CPU.
- **NT-333's probe-on calibration (NT-356) stays blocked** until that fix lands.
- **The preflight census fails under host memory pressure** (the paging-file DLL error, `ResourceExhaustedError`).
  With `PREFLIGHT: block`, that kills the run.
- **A pinned worktree whose tracked `runs/` holds earlier cells of the same scenario** makes `--max-cells 1` run a
  different cell than intended. Use a fresh `--store` for a re-run.
