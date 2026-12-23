# REPORT: ind_skip_s2, the direction skip reads indicators (NT-450; funnel stage 2)

2026-12-23, 13:50. 16 GPU cells from 05:45 to 13:47. **Not yet checked by somebody else.** SPEC: 03:59, before any cell. Scores were read once, at 13:47, when all cells were there.
`python report.py <checkout>` -> `out/report.json`; `python beside.py <checkout>` -> `out/beside.txt` (written after the verdict, decides nothing).

## Answer

**The study passes, as a lead.** With 19 indicators in the place of 8 trailing returns the default network calls the direction better: +0.0083 AUC, on 13 of 14 blocks, and the size of the move as well as before.

**The gain to expect on new days is about a third of that, +0.003.** The indicators had been chosen on these same 14 blocks. On days that took no part in the choice the same change of inputs gives +0.0031 (nine Binance
blocks, not distinguishable from zero) and +0.0030 (261 Bitstamp blocks since 2018, above zero). These two numbers are for the logistic that the network starts from. They speak for the network too, because **training adds
nothing to that start:** -0.0004 [-0.0031, +0.0024].

| | rule | measured | |
|---|---|---|---|
| S1 | AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes: at least +0.005, lower bound above 0 | **+0.0083 [+0.0014, +0.0153]**, up on 13 of 14 | passes |
| S2, guard-rail | CRPSS at 15 minutes, as served: at least -0.005 | -0.0007 [-0.0029, +0.0016] | passes |
| controls trained again | within 0.01 of the stored ones on average | 0.0006 apart (A-6 0.5154 and 0.5156, B-8 0.5608 and 0.5598) | holds |

**S1 is fragile** by D-090: its lower bound stays above zero only up to a correlation of 0.03 between the blocks, and the pairs of blocks share 5% of their training minutes on average.

## Beside the rules

| | difference | up |
|---|---|---|
| AUC at 10 minutes | +0.0082 [+0.0024, +0.0140] | 13 of 14 |
| AUC at 15 minutes | +0.0081 [+0.0005, +0.0157] | 12 of 14 |
| AUC at 20 minutes | +0.0087 [+0.0003, +0.0170] | 11 of 14 |
| set A, nine blocks, one control seed | +0.0067 [-0.0028, +0.0163] | 8 of 9 |
| set B, five blocks, three control seeds | +0.0112 [-0.0039, +0.0262] | 5 of 5 |
| the network minus its own start | -0.0004 [-0.0031, +0.0024] | 5 of 14 |
| CRPSS at 15 minutes, both with one scale per horizon | -0.0001 [-0.0006, +0.0005] | 7 of 14 |

One block goes the other way by much: A-7, 0.5155 against 0.5371. The indicators were already worse there at the start (0.5178).

## The same change on days outside the choice (logistic on 30 days of training, the project's layout; stored scores)

| days | 19 indicators minus 8 returns |
|---|---|
| nine Binance blocks of `unseen_days_s2` | +0.0031 [-0.0105, +0.0167], up on 5 of 9 |
| 261 Bitstamp blocks, 2018-03 to 2025-07 | +0.0030 [+0.0013, +0.0053], up on 166 |
| of them since 2021 | +0.0027 [-0.0003, +0.0058], up on 94 of 160 |

By year on Bitstamp: 2018 +0.0007, 2019 +0.0038, 2020 +0.0053, 2021 +0.0004, 2022 +0.0089, 2023 +0.0053, 2024 -0.0010, 2025 -0.0028. The gain is not steady: the last two years there show none.

## Money (D-084; default strategy, 14 blocks, costs 0)

| | control | `ind_skip` |
|---|---|---|
| round trips a day | 46 | 49 |
| earned per round trip before costs | 0.41 bps | 0.75 bps |
| cost per side at which nothing is left | 0.20 bps | 0.38 bps |
| growth of the account per block; buy and hold +1.7% | +1.9% | +3.8% |

The differences are within the noise (growth +1.9% [-1.1%, +4.9%]). At Binance's 10 bps per side a round trip costs 20 bps, so neither network can be traded.

## What follows

- **No change of a default.** A stage 3 with the usual minimum effect of +0.005 would very likely fail, because the effect to expect is +0.003. It is not worth 3 GPU hours.
- **The direction of the network can be studied on the CPU.** The network equals its logistic start with 8 returns (-0.0006 [-0.0022, +0.0010], stage 1) and with 19 indicators (above). So the next input for the skip is found and
  tested with logistics, on many years in minutes; the GPU is needed only at the end. `other_years_s3` checks this equality on other years.
- **For NT-520:** if the skip is changed at all, then for better inputs than these 19, chosen on the long history and not on the 14 blocks.

## Cost and deviations

- 173.8 GPU minutes for the 16 finished cells (cap 180), and 23.5 minutes in five starts that the memory guard stopped (A-9 twice, A-4 three times). A cell took 8 to 22 minutes, not the planned 7: the machine was shared, and
  A-4 trained beside 24 processes of `timing_null_s1`.
- `report.py` was changed once, at 11:13, before any score was read (stopped starts are no problem when their cell has finished later).
- Set A has one seed per block in both arms, set B compares one seed with the mean of three.

## Files

`SPEC.md`, `plugin/ind_skip.py`, `check_plugin.py` and `check_weights.py` (their output in `out/`), `cell_specs/`, `report.py`, `beside.py`, `out/`. The cells: `runs/scenarios/ind_skip_s2/` (light files in git).
