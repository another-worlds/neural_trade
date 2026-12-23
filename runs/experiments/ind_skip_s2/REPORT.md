# REPORT: ind_skip_s2, the direction skip reads indicators (NT-450; funnel stage 2)

2026-12-23, 13:50, corrected at 14:36. 16 GPU cells from 05:45 to 13:47. SPEC: 03:59, before any cell. Scores were read once, at 13:47, when all cells were there. **Checked independently (`qa-deep`, 14:12): every number
reproduced from the stored predictions; three sentences went further than the numbers. A recomputation after it showed that the comparison with other days had used other indicators.** See "Corrections".
`python report.py <checkout>` -> `out/report.json`; `python beside.py <checkout>` -> `out/beside.txt` (written after the verdict, decides nothing).

## Answer

**The study passes, as a lead.** With 19 indicators in the place of 8 trailing returns the default network calls the direction better: +0.0083 AUC, on 13 of 14 blocks, and the size of the move as well as before.

**A gain is shown only on the 14 blocks that chose the indicators.** The same change of the same inputs, in the formula that the network starts from, gives -0.0004 [-0.0029, +0.0018] on 160 Bitstamp blocks since 2021, which excludes a gain of this size there, and
+0.0014 [-0.0004, +0.0035] on all 261 since 2018. Nine other Binance blocks are too few to tell: -0.0043 [-0.0196, +0.0109] (table below).

On the 14 blocks of this study training adds nothing to that start: -0.0004 [-0.0031, +0.0024]. On other days no network with this input was trained, so there the statement rests on the formula alone.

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

## The same change on days outside the choice (`later.py`: the network's own features and starting formula, 30 days of training, the project's layout)

| days | 19 indicators minus 8 returns | the same, the move counted from one minute later |
|---|---|---|
| nine Binance blocks that did not choose them | -0.0043 [-0.0196, +0.0109], up on 4 of 9 | -0.0042 [-0.0186, +0.0102] |
| 261 Bitstamp blocks, 2018-03 to 2025-07 | +0.0014 [-0.0004, +0.0035], up on 156 | +0.0019 [+0.0000, +0.0040] |
| of them since 2021 | -0.0004 [-0.0029, +0.0018], up on 82 of 160 | -0.0002 [-0.0027, +0.0021] |
| of them since June 2023 | -0.0031 [-0.0068, -0.0007], up on 31 of 74 | -0.0030 [-0.0067, -0.0009] |

**Why the first version of this report said +0.003.** It took stored scores of other studies for "the same inputs". Those 19 indicators smooth over the whole past; the network's stop at the edge of its 60-minute window. At the same
periods the first way calls the direction better by +0.0024 [+0.0014, +0.0037] since 2021 and by +0.0040 [+0.0012, +0.0067] on 23 Binance blocks (`memory_s1`). Cutting large values, a stronger penalty and taking every second minute,
the other differences between the two comparisons, change either set of inputs by less than 0.0015 (`clip.py`).

## Money (D-084; default strategy, 14 blocks, costs 0)

| | control | `ind_skip` |
|---|---|---|
| round trips a day | 46 | 49 |
| earned per round trip before costs | 0.41 bps | 0.75 bps |
| cost per side at which nothing is left | 0.20 bps | 0.38 bps |
| growth of the account per block; buy and hold +1.7% | +1.9% | +3.8% |

The differences are within the noise (growth +1.9% [-1.1%, +4.9%]). At Binance's 10 bps per side a round trip costs 20 bps, so neither network can be traded.

## What follows

- **No change of a default.** On other days nothing is shown that a stage 3 could confirm.
- **Inputs for the direction can be screened on the CPU first.** On all 23 Binance blocks that may be scored today's default network (one seed) equals the logistic it starts from: +0.0001 [-0.0014, +0.0015]; with the 19 indicators the
  same holds on the 14 blocks above. So a new input is found and tested with logistics on many years in minutes. The check on the GPU stays for what survives. `other_years_s3` looks at the equality on other years.
- **For NT-520:** if the skip is changed at all, then for inputs chosen on the long history and not on these 14 blocks. `memory_s1` says which look-back is worth trying.

## Cost and deviations

- 197 GPU minutes in all, over the limit of three hours by 17: 173.8 for the 16 finished cells (the queue's cap of 180 counted only those) and 23.5 in five starts that the memory guard stopped (A-9 twice, A-4 three times). A cell took 8 to 22 minutes, not the planned 7: the machine was shared, and
  A-4 trained beside 24 processes of `timing_null_s1`.
- `report.py` was changed once, at 11:13, before any score was read (stopped starts are no problem when their cell has finished later).
- Set A has one seed per block in both arms, set B compares one seed with the mean of three.

## Corrections (14:36)

- **The gain on other days was wrong: no gain is shown, not "about a third, +0.003".** The first version compared with stored scores of `unseen_days_s2` (+0.0031 on nine Binance blocks) and `freshness_s1` (+0.0030 on 261 Bitstamp blocks).
  Those are 19 indicators of the same families, but built in another way: with averages over the whole past, not over the network's 60 minutes, and with other periods. Found by recomputing the comparison with this study's own features
  after the independent check had asked for more care with that sentence.
- "They speak for the network too, because training adds nothing" is limited to the 14 blocks where a network was trained.
- "The GPU is needed only at the end" was too strong: the equality of network and formula is measured with one seed on one year of Binance.
- The cost counts the stopped starts.

- **15:30, after a second check (`qa-deep`, 15:12):** "no gain on other days" held for Bitstamp since 2021 only; the interval of the nine other Binance blocks contains the +0.0083. The answer says so now.

## Files

`SPEC.md`, `plugin/ind_skip.py`, `check_plugin.py` and `check_weights.py` (their output in `out/`), `cell_specs/`, `report.py`, `beside.py`, `later.py` and `clip.py` (after the check: other days, and why the first comparison differed), `out/`. The cells: `runs/scenarios/ind_skip_s2/` (light files in git).
