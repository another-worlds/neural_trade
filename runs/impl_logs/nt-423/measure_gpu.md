# NT-423 criterion 1: what the screen's output checks cost per trial on the GPU (2026-12-23)

Measured by `experimenter-maths` with the implementer's `measure_output_checks.py`, on branch `nt-434` (worktree
`D:/Разобрать/nt/nt_434`, code at `remediation/plan` 88bf4ddc). Every number below is in `measure_gpu.json`, or is
computed from its per-trial lists as the text shows. `summarise_measure_gpu.py` built that file from the screen rows;
`--rows-dir measure_gpu_logs/rows --scratch measure_gpu_logs` rebuilds it from the committed copies with the same
numbers. `measure_gpu_logs/` also holds the console output (`measure_console.log`), the GPU samples
(`smi_during.csv`) and the CPU samples (`cpu_during_wmi.csv`), with the wrapper that held the lock (`run_measure.sh`).

## Result

| path | the checks' own seconds per trial (`checks_s`) | trial wall without the checks (mean) | share |
|---|---|---|---|
| fresh (`run.reuse_graph: false`) | 5.95 mean (5.57, 5.76, 5.99, 6.49) | 72.0 s (68.7-75.5) | **8.3%** (5.95 / 72.0) |
| grouped, the group's first trial | 6.31 (it builds and traces the probe) | 72.9 s | 8.7% (6.31 / 72.9) |
| grouped, each later trial | 3.16-3.21 (mean 3.19) | 37.4 s (35.6-39.4) | **8.5%** (3.19 / 37.4) |

**Reading against the criterion's line** (reworded after QA, 2026-12-23). The checks take about 8-9% of a trial: fresh
8.3% (6.6-9.6% per trial), grouped 8.5-9.4% depending on the denominator. That is 4 trials and one repeat, the arms not
interleaved, in the slow GPU regime, on CPU-bound trials of 72 s. The criterion's 10% is not reached there, so it does
not call for the follow-up now. It is not settled for trials shorter than about 60 s, where the same seconds would
exceed 10%:

- **The cost does not shrink with the GPU.** The checks' seconds are CPU work: building the probe, tracing it and the
  forward pass's dispatch. The GPU stays nearly idle during a trial (median utilisation 1% at P0-P2, 19 loaded
  samples). A machine on which trials take less time spends the same 3-6 s, so the share rises. The criterion's own
  figure of about 21 s per trial (not measured here, and from another day) would put the fresh share near 28%.
- **Later grouped trials are slow for a reused probe.** They still pay 3.2 s. On those same trials the direction AUC's
  prediction takes about 4 s (`score_s` of the off arm, 3.86-5.01 s). For 256 and 450 windows, that is too much for
  a forward pass that is not retraced. Sharing one forward pass between `_direction_auc` and the checks, as the
  criterion suggests, would remove one of the two either way. Why a reused probe still costs 3.2 s was not
  investigated; it is a candidate for the implementer.

**Cross-check.** The arms' wall difference cannot resolve a 6 s effect. Training time alone varies by ±10 s between
trials (fresh `train_s` 47-65 s, most of it epoch 1's trace). The four paired differences are +20.5, -4.9, +4.0 and
+0.6 s, and the mean without the process's first trial is -0.1 s. Two other readings agree with `checks_s`:

- the mean scoring seconds of the two arms, which exclude training: 12.92 against 7.13 s on the fresh path (+5.79 s);
  6.81-7.02 against 3.86-5.01 s on later grouped trials (+2.0 to +3.2 s);
- the grouped first trial's checks (6.31 s) against the later trials' (3.2 s): building and tracing the probe costs
  about 3.1 s.

## Setup

- `configs/screens/example_6h.yaml` as committed: the bundled 30-day CSV, `MAX_SEQUENCE_COUNT` 4500, 2 folds,
  `FOLD_INDEX` -2 (360 training windows), 2 epochs, `run.calibrate: false`, today's default network.
- The first 4 trials of the spec: LR 1e-4, batch 64, both slices, both seeds. Each arm ran the same 4 trials, in the
  script's order: fresh_on, fresh_off, grouped_on, grouped_off. Checks on/off is `MONITOR_MODE` (the script's
  arms).
- `NT_PREFLIGHT_CENSUS=skip`. The knob census is paid once per structural group, cached and outside the checks. With
  it on, an arm's first trial would carry about 20 s of census. Its key depends on `MONITOR_MODE`, so that 20 s would
  land unevenly across the arms.
- **The machine.** RTX 4070 Ti in the slow regime (NT-415): every loaded sample (P2) read the PCIe link at gen 1 x8 of
  gen 4 x16. The quiet window was `D:/Разобрать/nt/GPU_TIMING.lock`, from 01:27:08 to 01:43:45. While it was held, no
  other process of ours ran: three other agents' gates waited on it.
- **CPU load.** 8% system CPU before the start. During the run it was 4-96% (median 26%) over 65 samples, all of it
  the measurement's own process; `typeperf` was refused (no permission), so the samples are WMI `LoadPercentage`.
- GPU time: 16.6 minutes.

## How the size was chosen, and the deviation

The brief suggested 4 trials x 2 repeats, about 10 minutes at about 21 s per trial. The fresh trials took 64-93 s
here, mostly epoch 1's trace (43-59 s), and the grouped trials 36-78 s. Repeat 0 alone took 16.6 minutes, so
2 repeats would have taken about 33. That is over the 25 GPU-minute window for both items, with three agents
blocked on the lock. The run was stopped after repeat 0, so the script wrote no JSON of its own and
`summarise_measure_gpu.py` rebuilt the same summary from the rows.

One repeat is enough for the decision:

- the decision reads `checks_s`, which the screen times inside each trial (sd 0.40 s over 4 fresh trials, 0.03 s over
  3 later grouped trials);
- two independent readings agree with it (above).

What one repeat cannot show is a drift of the machine between arms, which interleaved repeats would.

## Not checked

- The fast regime: no D-018 or other-day comparison is drawn.
- Trials of the other three grid cells (LR 1e-3, batch 256). Their checks run the same probe on the same 256 windows;
  their trial walls differ.
- Why a reused probe and `_direction_auc` each cost about 3-4 s per later grouped trial.
