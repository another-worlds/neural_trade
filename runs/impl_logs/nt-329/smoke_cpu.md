# NT-329: CPU smoke run of `neural-trade lr-range` (implementer, 2026-12-04)

Not a measurement of the band: a check that the command runs end to end and what its parts cost on the CPU.

- Code: a36abe1b plus the uncommitted implementation of eb584539 (the run id says `dirty`); the census skipped
  (`NT_PREFLIGHT_CENSUS=skip`), so `preflight_s` is the effective-config check alone.
- Config: `smoke_cpu_tiny.yaml` (close-only, one instance per indicator family, the pre-D-073 network, batch 64) on
  the bundled CSV, slice `2025-10-20T00:00:00` (`DATA_END_PROTECTED_DAYS 2.0`, as `configs/screens/example_6h.yaml`).
- Command (Git Bash, `CUDA_VISIBLE_DEVICES=-1`):
  `python -m neural_trade.cli --log-level WARNING lr-range smoke_cpu_tiny.yaml --data-end 2025-10-20T00:00:00 --seeds 0
  --steps-per-decade 4 --lr-min 1e-4 --runs-dir <scratch>`
- Result (`smoke_cpu_lr_range.json`, `smoke_cpu_lr_range_curve.csv`): 39 s wall (`time`), 31.8 s inside the command.
  The first step 17.8 s (the trace 17.6 s), then 0.26 s per step. The training block held 360 windows (the screen
  layout's 6 hours).
  - main: `ok`, 16 steps, `lr_at_min` 0.0316, `lr_diverge` 0.562, band [0.00316, 0.187].
  - indicator: `min_at_end`, 17 steps, no divergence up to 1.0. The main group trains at its configured LR during
    this sweep, so the loss keeps falling (SPEC section 4, "The indicator band's meaning").
