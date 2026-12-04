# NT-357 GPU follow-up: `val_far_below_baseline` fires on a full-block overfit of the reference layout

_Written by the lead from the experimenter's returned text (2026-12-04 morning); the harness kept the experimenter
from writing this file. Evidence: this folder (`analyse.py`, `summary.json`, `run_full40.py`, the logs and both run
directories; branch `nt-357-gpu` 6519a40d). qa-deep replayed the run with its own code, independent of the repo's:
`D:/Разобрать/nt/nt_qa/nt357/gpu/replay_gpu.log`. The results agree._

**Yes, it fires.**
- **The run:** the default network on the reference layout, trained on the full training block (30,213 windows) for
  40 epochs. Early stopping and the LR schedule were turned off (EARLY = PATIENCE = 40), and the LR stayed at 1e-3.
- **It overfits hard:** val_loss goes from 4.28 at epoch 3 to 15.4 at epoch 40.
- **Under v3:**

| detector | v3 threshold | first firing epoch | value then | peak (epoch) | v2 threshold | first v2 firing |
|---|---|---|---|---|---|---|
| val_far_below_baseline | 0.25 | **11** | 0.258 | 1.595 (39) | 0.5401 | 16 (0.566) |
| gap_growth | 0.5 | **12** | 0.624 | 2.596 (34) | 1.868 | 34 (2.596) |

- **Live alarms agree with the replay.** `alarms.jsonl` (soft mode) has both detectors firing at the same first epochs.
- **The default early stopping hides it.** With EARLY 6 the run stops after epoch 9 (best epoch 3). By then neither
  detector had fired: val_far peaked at 0.080 and gap_growth at 0.079.
- **Once val_far fires, it stays on** through epochs 11-40. gap_growth fires on and off, because its statistic reads 0
  on epochs where the 3-epoch gap did not grow.
- **Why the two CPU injections missed it.** With the full block, the direction head becomes confidently wrong on
  validation. On the 2,048-window blocks only the variance and point heads overfit (val_far peaked at 0.014 and 0.039).
- **The evidence is post hoc:** one seed and one fold, after the two pre-registered injections.

## Settings and checks

- **Arguments:** `inject_overfit.py --n-train 1000000 --epochs 40 --patience 40 --name full40`. `injection.json` shows
  n_train_used 30213 (the full block), and `--patience` set the LR schedule's patience.
- **The wrapper** `run_full40.py` sets `MONITOR_MODE = "soft"` and `MONITOR_THRESHOLDS v3`. These are confirmed by
  config.yaml, by monitor.json (mode soft, v3 sha256 4c9987b3..., layout reference) and by status.json.
- **Code:** the pinned worktree at nt-357 62c32ca7.
- **Preflight:** it passed, with the census done and 0 findings.

## Runs and GPU time

- **The run:** `20261203T232547Z-62c32ca7-c309b1e6-full40r`, 40 epochs, status done, 1,237 s wall. Its sec_per_step was
  0.2417; that is not a timing figure, because the CPU was busy.
- **A first attempt** (`20261203T232131Z-62c32ca7-c309b1e6-full40`) hit a segmentation fault (exit 139) in epoch 1.
  It was treated as the machine's memory trap and re-run once. Its light files are committed.
- **GPU time:** about 23 of the 30-minute cap.
