# REPORT: other_years_s3, does a simple formula predict the size of moves better than the network in other years too?

Funnel stage 3, NT-438 criterion 6. Registered 2026-12-23 at 13:57 (c4592b4c); three gaps of the report script closed at 14:15 (b9bd468e) and the mode of training decided at 14:20 (92029f15), all before any score.
All 15 cells finished, `report.py check` found every setting, every training minute and the code as planned, and the rules were applied once, at 17:55.

**Checked independently** at 18:25 (`qa-deep`, the thirteenth check): every CRPSS of the 15 blocks (to 1.7e-7), V1, V2, the guard-rail, D1 and the money recomputed with own code and equal; the order of the registrations confirmed. Four sentences said more than the numbers and are corrected here.

## Answer

HAR is a plain regression on past variance. It stood in the place of the network's own forecast of the size of a move, on 15 stretches of 2021 to 2025 that share no minute.

| rule | CRPSS at 15 minutes, 97.5% | blocks | asked for | on Binance, 23 blocks | verdict |
|---|---|---|---|---|---|
| **V1**: HAR - the head as served | +0.0202 [+0.0032, +0.0372] | 14 of 15 | lower bound +0.005 | +0.0152 | **not confirmed** |
| **V2**: HAR - the head with its scale repaired | +0.0074 [+0.0036, +0.0112] | 15 of 15 | lower bound +0.002 | +0.0073 | **confirmed** |
| guard-rail: HAR - the head at 10 and 20 minutes, 95% | +0.0198 [+0.0010, +0.0386]; +0.0199 [+0.0048, +0.0351] | 14; 14 | above -0.002 | | holds |
| **D1**: training adds nothing to the direction, AUC, 95% | today +0.0004 [-0.0038, +0.0046]; later move +0.0005 [-0.0035, +0.0045] | 8; 7 | both within ±0.004 | +0.0006 | **not shown equal** |

- **The sign holds in other years, the size of the gain over the head as served is not pinned down.** The mean of V1 is four times the minimum effect, and even the lower bound is above zero. It misses the rule because the gain differs so much from block to block (sd 0.0262, on
  Binance 0.0102): two blocks hold half of the sum.
- **Once the head's scale is repaired, HAR is better by the same amount as on Binance, on every block.** So if the project changes the variance it serves, HAR is the better of the two repairs, not the scale alone.
- **D1 is open by a hair.** Nothing says that training helps the direction. A gain of up to +0.0046 is not excluded, the limit was +0.004.

**By the words written before the run the default stays** ("V1 not confirmed: ... the default stays, and question B decides"). The decision is the lead's (NT-438 (6)). What the run adds to it: V2 is confirmed, and HAR has now been better than the head as served on 37 of 38 blocks.
Settling V1 itself would take 25 to 31 new blocks in the same design (four cases of five), if the effect is as measured; the spread behind that count rests on two blocks. Either is more graphics-card time than one study may use.

## Block by block

| block, first scored day | spread of 15-minute moves, bps: training / scored days | the head's scale k | HAR - as served | scale - as served | HAR - scale |
|---|---|---|---|---|---|
| b108 2021-03-18 | 75.5 / 39.2 | 1.10 | -0.0020 | -0.0022 | +0.0002 |
| **b119 2021-07-10** | 77.2 / 28.6 | 0.68 | **+0.1010** | +0.0794 | +0.0216 |
| b129 2021-10-21 | 34.2 / 34.4 | 0.99 | +0.0023 | -0.0004 | +0.0028 |
| b140 2022-02-11 | 39.4 / 32.4 | 0.76 | +0.0318 | +0.0294 | +0.0024 |
| b151 2022-06-05 | 25.2 / 52.9 | 0.82 | +0.0071 | -0.0041 | +0.0112 |
| b161 2022-09-16 | 36.2 / 34.3 | 0.81 | +0.0102 | +0.0064 | +0.0037 |
| **b171 2022-12-28** | 36.6 / 8.8 | 0.62 | **+0.0503** | +0.0446 | +0.0057 |
| b182 2023-04-21 | 24.3 / 29.6 | 0.90 | +0.0086 | -0.0009 | +0.0094 |
| b193 2023-08-12 | 22.1 / 20.9 | 0.77 | +0.0143 | +0.0065 | +0.0078 |
| b203 2023-11-23 | 16.0 / 16.0 | 1.33 | +0.0135 | +0.0043 | +0.0092 |
| b214 2024-03-16 | 26.6 / 37.8 | 1.42 | +0.0261 | +0.0228 | +0.0033 |
| b225 2024-07-07 | 24.8 / 29.2 | 0.89 | +0.0022 | -0.0005 | +0.0026 |
| b236 2024-10-28 | 25.4 / 26.3 | 0.96 | +0.0107 | -0.0022 | +0.0130 |
| b246 2025-02-09 | 28.4 / 19.6 | 0.93 | +0.0239 | +0.0092 | +0.0147 |
| b257 2025-06-02 | 27.2 / 15.8 | 1.01 | +0.0028 | -0.0001 | +0.0029 |

k is the factor that the calibration days ask for: below one the head's sigma is too wide.

## After the result (no rule; `after.py`, written at 17:58)

- The two large gains (b119, b171) come from days that were 2.7 and 4.2 times calmer than the training days, where the head's sigma was about half again too wide. Over all blocks such a link is suggestive, not shown: rank correlation of HAR's gain with the change of the market 0.24 (p 0.39), of k with the change from
  training to calibration days 0.49 (p 0.07).
- A typical block gains less than the mean says: the median is +0.0107 for HAR over the head as served, +0.0043 for the scale alone, +0.0057 for HAR over the scaled head. Without the two blocks V1 would read +0.0116 [+0.0044, +0.0189].
- **The scale alone helps on average,** +0.0128 [+0.0001, +0.0256] (95%, all 15 blocks), mostly on the blocks where the head was far too wide. On 7 of 15 it costs a little, at most 0.0041. Without b119 and b171 its gain is not shown: +0.0052 [-0.0009, +0.0114].
- **Direction, all blocks that have cells, counted after the rule and not under it:** the network minus the logistic it starts from is +0.0001 AUC [-0.0015, +0.0018] over the 38 blocks of both sets, 19 up (95%, blocks counted as independent; one training per block here, one to three on Binance).

## Beside, no rule

- **Levels** (CRPSS at 15 minutes): as served 0.1079, scaled 0.1208, HAR 0.1281. Centred on the network's own forecast of the move, as it would be served, the differences are the same to the fourth digit.
- **Intervals:** the central 90 and 99% hold 89.7 and 96.6% for the head as served, 88.7 and 96.4% scaled, 88.0 and 96.4% for HAR. None of the three holds 99%; that needs another shape (`shape_s1`, NT-457).
- **Direction:** the network's AUC is 0.5318, on Binance 0.5304. The 19 indicators of `ind_skip_s2` in a logistic are not better than it: -0.0045 [-0.0105, +0.0016], as NT-450 found on 160 blocks. What is better, a formula with the state of the market, is in `formula_net_s1`.
- **The default strategy at zero cost:** +2.1% per ten-day block [-1.1, +5.4], up on 12 of 15. Holding made -3.2% [-9.1, +2.6]; the difference, +5.4% [-1.0, +11.8], up on 9 of 15, is not shown. 50 round trips a day at 0.43 bps gross each, on Binance 0.48. A round trip costs 20.
- **The pilot** (b182 in the reproducible mode) against the study's cell of the same block and seed: CRPSS 0.0002 and AUC 0.0003 apart, both served epoch 3. The strategy's block differs by more, -10.7% against -13.3%.
- **D-090:** nothing is shared between the blocks. V2 would stand at its minimum effect up to a common correlation of 0.06, V1 above zero up to 0.03.

## Cost and deviations

- 131.7 GPU minutes for the 15 cells, 146.0 with the pilot; cap 180. One start per cell, no stop, no hard alarm. Served epochs 2 to 4.
- No deviation from the SPEC. The result it did not foresee is V2 without V1.
- One training per block in the fast mode: a cell trained again will not repeat bit for bit. The evidence is the stored predictions (local) and `out/scores.json`.

## What follows

- **NT-438 (6), for the lead:** the default stays by the rule, or the lead decides on V2 and the 37 of 38 blocks and says so. The scale alone is the weaker repair of the two (V2).
- **Question B:** Binance minutes of 2017 to 2025 would give the blocks that V1 lacks, on the exchange that counts. (They are here since the evening: `binance_history_v1`, 30 folds that share nothing with each other or with these.)
- **The variance head itself:** a head that is told the present level of the market would not need the repair. HAR's forecast as an input or an anchor of the head is the cheap form (`har_anchor_s1`; the head knows almost nothing beyond HAR).
- Not claimed: a better direction, or money.
