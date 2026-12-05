# NT-415: why the timed layout's epoch got slower (timing run; no SPEC, no verdict)

_Written by the lead from the text the `experimenter` agent returned; the harness refused the subagent's write of this
file. The lead spot-checked the epoch times below from the cells' `metrics.jsonl` (2026-12-06)._

**Setup.** Binance BTC/USDT 1-minute forward file (`nt_fwd_data`), Binance timed layout (train 43,200 / val 30,000 / cal
30,000 / test 14,851 minutes), batch 1024, 43 training steps per epoch, nt107_nt395_s2's `control` cell (the D-073
default) on fold -4 (set A), seed 0, fast path (no `DETERMINISTIC_GRU`), 6 epochs (EARLY 99). Run on 2026-12-05,
23:20-23:56 local, on a quiet machine (system CPU 0.7-3.6% before each launch, 5.8-9.5% on average during it; commit
27.5 GB; C: 12.9 GB free; no other python process on the GPU).

## In brief

- **The cause is the machine, not the code.** 006d0d20 (the 2026-12-01 code) is as slow today as today's code: arm C
  30.5 s per epoch against arm A 30.6 s and arm B 28.5 s (medians over runs of the per-run medians of epochs 1-5). On
  2026-12-01 the same 006d0d20 code on the **same fold -4 of set A** trained at 18.4-19.3 s per epoch
  (`funnel_night_v1_screen` hygiene f-4 18.4 s, control f-4 19.3 s; `funnel_night_v1_attrib` f-4 18.4 s).
- **The monitor is not it.** Its own clock: 0.18 s per epoch at the epoch end plus 0.002 s per epoch in the batch hook,
  about 0.6% of an epoch. A minus B in the timer's epoch-end split: 0.25 - 0.06 = 0.19 s, the same.
- **The slowdown is a regime of the machine.** Every stored timed-layout, batch-1024, fast-path cell on this machine
  (`history.tsv`, `history_grouped.txt`):
  - 2026-11-27, codes 1cb46ac2 and e3f02624: 27-35 s per epoch;
  - reboot on 2026-11-30 10:24 (Kernel-Power 41: the shutdown before it was unexpected);
  - 2026-12-01, 16:00-24:00, 006d0d20: 18.4-19.4 s in 7 of 8 hours (the 20:00 hour 24.7 s);
  - 2026-12-03, 15:00-17:00, 31e4106a: 18.6-19.0 s; 20:00-21:00, 1211d6bd: 20-21 s;
  - from 2026-12-04 01:00, on every code since (a5771e4e ... c72b368d) and on 006d0d20 today: 28-34 s.

  So the machine has two regimes about 1.6x apart, and the slow one also existed before the 2026-11-30 reboot.
- **A likely mechanism, not verified:** under 95% GPU load the GPU's PCIe link runs at **gen 1 x8** (max gen 4 x16):
  host-to-device copies reach 0.81 GB/s, and a tiny synced GPU call costs 336 us (`pcie_probe.py`, `pcie_probe_raw.txt`,
  `pcie_probe_smi.csv`). The training step is launch-bound (GPU utilisation 45-52% at full clocks), so the host-GPU
  round trip sets its pace. The link state on 2026-12-01 was never recorded, so this is a candidate, not a measured
  cause. (The lead read the link at idle on 2026-12-06: gen 1, width x8, max gen 4 x16.)

## Per arm (2 runs each, interleaved A B C A B C, each a fresh process)

Seconds, the median over the 2 runs of each run's median over epochs 1-5 (epoch 0 holds the graph build). The split
comes from a light timing callback added to every arm alike (`timed_cli.py`; host clock).

| arm | code | epoch (metrics.jsonl) | all 10 epochs (min-max) | train batches | per step (batches 2-43) | validation | epoch-end callbacks |
|---|---|---|---|---|---|---|---|
| A, monitor on | c72b368d | 30.57 | 25.84-33.20 | 22.87 | 0.531 | 8.01 | 0.253 |
| B, monitor off | c72b368d | 28.51 | 26.03-33.04 | 21.13 | 0.489 | 7.55 | 0.062 |
| C, old code | 006d0d20 | 30.55 | 26.53-33.58 | 22.66 | 0.527 | 7.68 | 0.065 |

- **Per run** (epoch median, s): A1 28.92, A2 32.22; B1 28.75, B2 28.28; C1 27.86, C2 33.23.
  - Within an arm, two runs differ by up to 5.4 s: that is the noise. A, B and C overlap.
- **The monitor's own seconds** (A1, A2): epoch end 0.18 and 0.18; batch hook 0.002 and 0.001.
- **The first batch of an epoch** (iterator start) takes 0.55-0.62 s in every arm; the gap between epochs is 0.04 s.
- **GPU** (every 2 s, samples with utilisation at least 20%), the same in every run:
  - SM clock median 2850 MHz, memory clock 10,251 MHz;
  - 96-101 W of a 285 W limit, pstate P2;
  - utilisation median 45-52%;
  - throttle reasons 0x0 (idle 0x1 in 2-3 samples per run).

  There is no thermal or power throttle, and the GPU waits on the host about half the time.
- **Host:**
  - the Ultimate Performance power plan, with PCIe link-state power management off on AC;
  - the CPU (i9-13900F) boosting: processor performance 219-230% of 2.0 GHz at idle;
  - no hotfix since 2026-11-25, no WHEA (hardware error) event since 2026-11-20, no display-driver event since the boot;
  - the GPU driver unchanged (596.49, dated 2026-05-05);
  - the PTV Visum python process (since 2026-12-04) and WSL (`wslrelay` since 2026-12-04 18:13) idle during the runs.

## Attribution

- **Machine, not code.** 006d0d20 went from 18.4-19.3 s per epoch (2026-12-01, fold -4) to 27.9 and 33.2 s today: +10 s
  per epoch, about +55%, with the configuration identical apart from SEED, EPOCHS and EARLY. Today's code costs the same
  as the old code within noise (A - C = +0.03 s; B - C = -2.0 s, each inside the 5 s run-to-run spread).
- **Monitor:** 0.18-0.19 s per epoch, 0.004 s per step: about 0.6%, not the cause.
- **Per step:** today 0.49-0.53 s on the training batches, plus about 7.5-8 s of validation per epoch. The 2026-12-01
  cells did not record the split; at their 18.4 s per epoch the whole epoch averaged 0.43 s per training step,
  validation included.
- **The lead's estimate was low.** The lead's 30-40% understated it: the clean comparison (same code, same fold, the
  night against today) is +50-55%. The 2026-12-05 cells with `sec_per_step` 0.65-0.78 in `status.json` are in the
  slow regime.

## What it means

- Every timing taken since 2026-12-04 01:00 on this machine, and on 2026-11-27, is in the slow regime: about 1.5x the
  2026-12-01 epoch. GPU budgets estimated from those cells overstate a fast-regime run by about that factor, and a
  D-018 comparison across days is not valid unless both sides are in the same regime. Interleaved comparisons within
  one session (this one; NT-312's) stay valid.
- NT-336's 4.7% (reference layout) is a separate, smaller question. A bisection now would measure inside the slow
  regime with a 5 s run-to-run spread on a 30 s epoch, so it cannot resolve 4.7% here. Today's code adds nothing
  measurable over 006d0d20 on this layout.

## Next steps

1. **Owner (machine settings are the owner's):** a reboot in a quiet window. The slow regime of 2026-11-27 was gone
   after the 2026-11-30 reboot.
   - Then, before any other GPU job: `pcie_probe.py` (about 30 s of GPU) and one cell of arm C (`driver.py C`, about
     5 GPU-minutes).
   - If the link reads gen 3 or higher and C's epoch is about 18-19 s, the cause is confirmed.
   - If the link stays at gen 1 x8 after a reboot, check the GPU seating, the slot and the BIOS PCIe setting (x8 may
     also be the board's lane sharing).
2. **Implementer item (P2):** record the machine regime with every GPU run, in `env.json` (or the preflight's record):
   the PCIe link generation and width under load, and a tiny synced-call latency, so a run's timing can be read
   against its regime. Today `env.json` holds no hardware state.
3. **No code fix is indicated.** No bisection between 006d0d20 and today is needed for this slowdown. NT-336 stays with
   question G, and should run only in the fast regime, with the link state recorded.

## Not verified

- That the PCIe link state causes the slow regime: the link was never recorded in a fast regime. The mechanism (the
  launch-bound step paced by host-GPU round trips) is plausible but not shown.
- What started the slow regime between 2026-12-03 21:00 and 2026-12-04 01:00. No event in the System log marks it.
- The 2026-12-01 per-step split: those cells have no `steps.jsonl` and no timing callback.
- Two runs per arm; differences under about 3 s per epoch between arms are not resolved.

## Files and runs

- `make_specs.py`, `specs/{A,B,C}.yaml` (`specs/dropped.json`: the 5 fields 006d0d20 lacks, dropped in C:
  INDICATOR_RATIO_FLOOR, MONITOR_MODE, MONITOR_THRESHOLDS, PREFLIGHT, WINDOW_SIGMA_FLOOR), `driver.py`, `timed_cli.py`,
  `analyze.py`, `history_scan.py`, `group_history.py`, `pcie_probe.py`.
- `runs.tsv`, `driver_log.txt`, `timing_<run>.json`, `gpu_<run>.csv`, `summary.json`, `summary.txt`, `history.tsv`,
  `history_grouped.txt`, `pcie_probe_raw.txt`, `pcie_probe_smi.csv`.
- Cells (light files committed, weights ignored), under `stores/<run>/scenarios/nt415_<arm>/`:
  - A1 `20261205T182033Z-c72b368d-d09ddca7-control__f-4__s0-faf2cd`;
  - A2 `20261205T183946Z-c72b368d-d09ddca7-control__f-4__s0-faf2cd`;
  - B1 `20261205T182715Z-c72b368d-f325c381-control__f-4__s0-12c749`;
  - B2 `20261205T184544Z-c72b368d-f325c381-control__f-4__s0-12c749`;
  - C1 `20261205T183358Z-006d0d20-127dc0a3-control__f-4__s0-25bccd`;
  - C2 `20261205T185122Z-006d0d20-127dc0a3-control__f-4__s0-25bccd`.
- **Code:** A and B on `nt-415` at c72b368d (worktree `D:/Разобрать/nt/nt_exp_415`); C on 006d0d20 (worktree
  `D:/Разобрать/nt/nt_exp_415_old`, detached). The evidence commit is cc55e457 on nt-415.
- **GPU time:** 1,779 s of cell walls (29.7 min) plus about 0.5 min for the probe: about 30 of the 60 budgeted
  GPU-minutes.
