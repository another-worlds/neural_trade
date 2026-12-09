# NT-424 criterion 3 and NT-419 criterion 2: today's reference cell memory (2026-12-09)

Experimenter notes (D-087 night; the machine's slow regime, NT-415 / question N: no D-018 speed verdict is drawn).

## Setup

- Code: `c2aeef06` (`origin/remediation/plan`), worktree `D:/Разобрать/nt/nt_exp_424m`, branch `nt-424m`,
  `PYTHONPATH=<worktree>/src`.
- Cell: `neural-trade train --config configs/default.yaml --epochs 4 --no-baselines`. This is today's default reference
  setup: BTC/USDT 1-minute `binance_btcusdt_1min_ccxt.csv`, the tscv layout (MAX_SEQUENCE_COUNT 53,280, N_FOLDS 5),
  LOOKBACK 60, horizons 10/15/20, BATCH_SIZE 256, OHLCV input with 14 families (D-047), and the hygiene bundle (D-073).
  119 steps per epoch.
- Driver: `nt424m/driver.py`. Before each launch it runs the machine gate (`nt424m/machine.py`, a copy of
  nt417_overfit_s2's `nt417_machine.py`). It samples `nvidia-smi` memory.used, pstate, util and link every 500 ms
  (`smi_lone.csv`, `smi_pair.csv`). Per-cell need = (peak - memory in use before) / N, which is NT-356's method.
- Machine at launch: commit 25.1 / 25.3 GB, C: 16.6 GB free, GPU at P8 with 433 / 429 MiB in use, CPU 2.7% / 3.7%, and
  no pytest -n.

## Results

| phase | run id | MiB before | peak MiB | per cell MiB | sec/step, epochs 1-3 | epoch s, epochs 1-3 | epoch 0 s | wall s |
|---|---|---|---|---|---|---|---|---|
| lone | 20261209T003311Z-c2aeef06-95df26da-nt424m_lone | 433 | 3,712 | 3,279 | 0.3649 / 0.3958 / 0.3675 (mean 0.3761) | 43.4 / 47.1 / 43.7 | 96.5 | 417.9 |
| pair | 20261209T004111Z-c2aeef06-95df26da-nt424m_pair1 | 429 | 6,992 (card total, both) | 3,281.5 | 0.7432 / 0.6829 / 0.7026 (mean 0.7096, 1.89x) | 88.4 / 81.3 / 83.6 | 146.9 | 548.7 |
| pair | 20261209T004111Z-c2aeef06-95df26da-nt424m_pair2 | (same) | (same) | 3,281.5 | 0.7566 / 0.6979 / 0.6943 (mean 0.7163, 1.90x) | 90.0 / 83.0 / 82.6 | 147.0 | (same) |

- TensorFlow created each process's device with a 9,404 MB limit. Under allow-growth the pool grew to about 3.3 GB per
  cell, so the pair did not over-fill the card: 6,992 of 12,282 MiB, unlike NT-356's timed-layout pair.
- **The pair gives no throughput.** Each cell ran 1.89-1.90x slower than the lone cell, which makes 1.06x the
  throughput of one cell. That is above the collapse line (1.5x), so `--parallel 2` would trip the watch. NT-035 measured
  0.95x per process at N = 2 (a 1.24x gain) in the fast regime, with close-only input.
- PCIe link under load (util >= 30%): gen 1 x8 in every sample, against gen 4 x16 max. This is the slow regime.
- Commit charge: one lone cell took it from 25.1 to a peak of 51.8 GB. The pair took it from 25.3 to a peak of 52.4 GB
  (`commit_pair.tsv`: +21.6 GB within the first 30 s, a plateau of 49-51 GB, the peak at 476 s). So two cells did not
  cost twice one cell's commit. The cause of the +26 GB per launch is not found; a lone reference cell's commit charge is
  not measured per process.

## The record (`parallel_by_layout.json`, layout `reference`)

- `per_cell_gpu_mib` 2731 -> **3282** (the larger of 3,279 and 3,281.5, rounded up), at `per_cell_batch_size` 256.
- Memory rule: 3 x 3282 + 1100 = 10,946 <= 12,282, so the rule allows N = 3 (`memory_max_n` 3, new field).
- `allowed_n` 3 -> **1** (experimenter's choice; the lead may reverse it). The memory allows 3, but a pair gains 1.06x and
  trips the collapse line (`allowed_n_note`). Re-measure after question N.
- History: NT-035's entry is kept with `current: false`; NT-424's entry is appended with `current: true`, the run ids,
  the commit and the link.

**Tests that pin the old values** (not run; the brief forbids test runs, and src/tests are not the experimenter's):
`tests/test_parallel_gpu_nt422.py:47` (`allowed_n == 3`), `:74` (`3 * 2731 + 1100`, `max_n == 4`), and
`tests/test_parallel_gpu_nt424.py:212` (`per_cell_gpu_mib == 2731`, "NT-424 leaves it as is"). These are expected to
fail with this record; an implementer updates them before the record merges.

## NT-419 criterion 2: `env.json["gpu_regime"]` of real GPU runs

| run id | status | pstate (readings) | link | util | synced call median | init_s | pcie s | total s |
|---|---|---|---|---|---|---|---|---|
| ..._lone | ok | P2 (1 reading) | gen 1 x8 (max 4 x16) | 9% | 276.1 us (775 calls) | 0.682 | 0.041 | 1.028 |
| ..._pair1 | ok | P2 (1 reading) | gen 1 x8 | 41% | 577.9 us (405 calls) | 1.503 | 0.051 | 1.861 |
| ..._pair2 | ok | P2 (1 reading) | gen 1 x8 | 41% | 597.1 us (389 calls) | 1.494 | 0.049 | 1.849 |

- The 0.3 s warm-up lifted the card from P8 to P2 at the first sample in all three runs, so no second reading was needed.
  The card was not idle (P5 or deeper) at the final sample.
- The cost is 1.03 s alone. With two processes starting together it is 1.85-1.86 s, mostly the first synced call's
  TensorFlow init (1.5 s against 0.68 s alone).
- The gen 1 x8 reading here is a loaded reading (P2), so it is the slow regime and not an idle artefact.

## GPU time

lone 417.9 s + pair 548.7 s = 966.6 s, **16.1 GPU-minutes** of the 30 allowed.
