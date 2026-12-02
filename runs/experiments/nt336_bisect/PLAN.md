# NT-336 bisection plan (written before the first run), 2026-12-02 night

Timing only, no verdict. Reference setup, bundled data, `--epochs 4 --no-baselines`, each commit's own defaults (no `--set`),
same command as nt323_speed round 2 (`python -m neural_trade.cli train --epochs 4 --no-baselines --runs-dir <OUT> --name <label>`).
A run's value is the median `sec_per_step` of epochs 2-4 (metrics.jsonl). One pinned worktree `D:/Разобрать/nt/nt_exp_bisect336`
(detached, moved between probes); `PYTHONPATH=<worktree>/src`. Driver: `driver.py` (job list in, `results.jsonl`, `driver.log` out).

- FAST = d1f6fa9 (code of 2026-10-04). SLOW = 63c72541 (today's code before NT-323/327). The 72 first-parent commits touching
  `src/` or `configs/default.yaml` (list in `commits.txt`); #72 has the same src as 63c72541.
- **1 Anchors:** FAST, SLOW, FAST, SLOW interleaved. If SLOW/FAST (medians of the two runs) < 1.025: stop, effect not reproduced.
- **2 Coarse scan:** probes at list positions #14, #29, #43, #58, 2 runs each, interleaved in two passes; one FAST anchor run after
  every 4 probe runs. A probe is slow when its median is >= 2% above the mean of the FAST anchors of the same block.
- **3 Bisect:** every interval whose end medians differ by >= 1.5% of FAST is bisected (middle first-parent commit, 2 runs each,
  FAST anchor after every 4 probe runs) until adjacent commits are isolated. Ramp of steps < 1.5%: report the curve and stop.
- **4 Validity:** each training process is started at HIGH priority class. Every 15 s the driver samples system CPU %, the number of
  running pytest/xdist/execnet processes and GPU sm/fb into `samples/<label>.jsonl`. A run is flagged when pytest processes are
  present in more than half of the samples taken after epoch 1 ended, or when its epoch 2-4 values spread more than 2% ((max-min)/median).
  A flagged run is repeated once; both are reported; the repeat replaces it only if clean. GPU-free check (RUNBOOK: fb > 2000 MB or
  median sm > 30% = busy, wait 30 s) before every run.
- **5 Cause:** for each slowing commit, name the item and read the diff; no code is changed.
- **6 Notebook gap:** at 2fa04183 (code 0af53830), 2 x notebook 01 via `scripts/notebooks/execute.py` and 2 x CLI at notebook 01's
  epoch count with `--no-baselines`, interleaved, in a second detached worktree `nt_exp_nb336`; explained from epoch count, the live
  plotting callback, the monitor.
- **Budget:** about 2.1 GPU-h expected (about 4 min per 4-epoch run), cap 3.0, stop and report at 2.75. Every start/end in `driver.log`.
