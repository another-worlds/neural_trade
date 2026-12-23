# REPORT: auc_fair_s1, the usual AUC flatters a bet on a reversal; the night's claims stand, short blocks are misled

Stage 1, CPU, 5 minutes. SPEC, `run.py` and `out/coin.json` were committed before any real block was scored with the new measure (02f7ef90, 18:40). `python run.py memory`, `formula`, `horizon`, then `report` -> `out/report.{json,txt}`; `python short.py` -> `out/short.{json,txt}` (written after the rules had been read, decides nothing).
**Checked independently (`qa-deep`, 19:12):** the bias, the measure and all claims recomputed with own code. The first sentence of the answer was too general and is corrected.

## Answer

1. **All six claims stand.** The usual measure had added -0.0003 to +0.0005 AUC to every comparison of C1 to C5 but one, less than the 0.001 to 0.004 that the SPEC expected. The one is C2 on Binance, +0.0016, which was not shown before either. The levels of C6 lose 0.0013 and 0.0017.
2. **The measure costs only slow indicators something here.** An RSI with a period of 12 hours falls from 0.529 to 0.520: a third of its lead over chance was the measure. One of 30 minutes loses 0.001.
3. **On short blocks the usual AUC cannot be trusted.** On a market without any signal a bet against the last hour has 0.556 on a block of 450 minutes, 0.518 on a day, 0.503 on five days and 0.501 on the ten days used tonight. The project's six-hour screens score on 450 minutes. The fair measure gives 0.506, 0.501, 0.500 and 0.499 there.

## The claims

| | claim | as used so far | fair, today's move | fair, the later move | |
|---|---|---|---|---|---|
| **C1** | whole past - 60-minute window, since 2021 (98.3%) | +0.0024 [+0.0011, +0.0040] | **+0.0023 [+0.0010, +0.0038]** | +0.0023 [+0.0010, +0.0038] | **stands** |
| | on Binance | +0.0040 [+0.0012, +0.0067] | +0.0041 [+0.0013, +0.0069] | +0.0039 [+0.0011, +0.0068] | **stands** |
| **C2** | periods up to a day - today's eight inputs, since 2021 | +0.0043 [+0.0017, +0.0071] | **+0.0038 [+0.0010, +0.0068]** | +0.0042 [+0.0014, +0.0074] | **stands** |
| | on Binance | +0.0055 [-0.0033, +0.0143] | +0.0039 [-0.0059, +0.0136] | +0.0033 [-0.0062, +0.0129] | not shown before, not now |
| **C3** | the formula - RSI 30, since 2021 | +0.0075 [+0.0059, +0.0092] | **+0.0078 [+0.0062, +0.0095]** | +0.0074 [+0.0058, +0.0093] | **stands** |
| | on Binance | +0.0080 [+0.0040, +0.0121] | +0.0078 [+0.0037, +0.0119] | +0.0071 [+0.0029, +0.0114] | **stands** |
| **C4** | the formula - the network, 23 Binance blocks | +0.0180 [+0.0102, +0.0257] | **+0.0175 [+0.0092, +0.0258]** | +0.0168 [+0.0085, +0.0250] | **stands** |
| | 15 blocks of 2021 to 2025 (97.5%) | +0.0187 [+0.0090, +0.0284] | +0.0185 [+0.0083, +0.0287] | +0.0177 [+0.0080, +0.0274] | **stands** |
| **C5** | RSI 30 - the network, 23 Binance blocks | +0.0099 [+0.0040, +0.0159] | **+0.0097 [+0.0031, +0.0163]** | +0.0096 [+0.0031, +0.0162] | **stands** |
| | 15 blocks of 2021 to 2025 (97.5%) | +0.0119 [+0.0041, +0.0196] | +0.0115 [+0.0034, +0.0196] | +0.0111 [+0.0030, +0.0193] | **stands** |
| **C6** | the formula at two and at four hours, AUC | 0.5463, 0.5462 | 0.5450 [0.5391, 0.5509], 0.5445 [0.5382, 0.5507] | | **stands**: 0.5443 at 15 minutes |

- The formula here is the one of `direction_formula_s1`, the version that `forward_v1` tests; `length_s1`'s own differs from it by at most 0.0027 on a block, for a reason that is known.
- **One reading becomes weaker:** periods up to a day against up to an hour, both over the whole past (L1440 - M), +0.0023 before and +0.0015 [-0.0013, +0.0042] now. That longer periods add something by themselves is not shown.

## Levels, today's move

| | since 2021, as used so far | fair | 23 Binance blocks, as used so far | fair |
|---|---|---|---|---|
| the formula | 0.5524 | 0.5515 | 0.5484 | 0.5472 |
| today's network (since 2021: 15 blocks) | 0.5318 | 0.5301 | 0.5304 | 0.5297 |
| its start, eight price changes | 0.5365 | 0.5355 | 0.5304 | 0.5298 |
| RSI 7 | 0.5340 | 0.5338 | 0.5309 | 0.5311 |
| RSI 14 | 0.5406 | 0.5400 | 0.5370 | 0.5367 |
| RSI 30 | 0.5449 | 0.5437 | 0.5403 | 0.5394 |
| RSI 60 | 0.5459 | 0.5440 | 0.5414 | 0.5399 |
| RSI 120 | 0.5433 | 0.5404 | 0.5403 | 0.5380 |
| RSI 240 | 0.5378 | 0.5333 | 0.5370 | 0.5334 |
| RSI 720 | 0.5289 | 0.5199 | 0.5293 | 0.5212 |

The untrained indicators lose about what markets without a signal say (0.001 for an hour of memory, 0.004 for four hours, 0.010 for a day). The formula loses about as much as an indicator with an hour of memory, although some of its inputs reach back a day: it leans on the short ones. That is why the SPEC's expectation was too large.

## Short blocks (after the rules)

Markets without a signal, 48 draws of 206 days. AUC minus 0.5 of the last b minutes read against their direction: the usual measure, then the fair one; standard errors 0.0003 to 0.0010.

| block | b = 5 | 15 | 30 | 60 | 240 | the project's logistic on eight price changes, trained just before |
|---|---|---|---|---|---|---|
| 450 minutes (trained on 360) | +0.014, +0.006 | +0.024, +0.006 | +0.037, +0.006 | +0.056, +0.006 | +0.107, +0.058 | +0.016, +0.001 |
| one day | +0.004, +0.001 | +0.007, +0.001 | +0.011, +0.001 | +0.018, +0.001 | +0.039, +0.001 |  |
| 1,800 minutes (trained on 1,440) | +0.003, +0.001 | +0.005, +0.000 | +0.009, +0.000 | +0.014, +0.000 | +0.032, +0.001 | +0.002, -0.000 |
| 7,200 minutes, five days | +0.000, -0.000 | +0.001, -0.001 | +0.002, -0.001 | +0.003, -0.000 | +0.008, -0.000 |  |
| 12,600 minutes (trained on 10,080) |  |  |  |  |  | +0.001, +0.001 |
| 14,851 minutes, tonight's blocks | -0.000, -0.001 | -0.000, -0.001 | +0.000, -0.001 | +0.001, -0.001 | +0.004, -0.000 |  |

- **Even a logistic that learns from a market without a signal has 0.516 on the screen layout.** It learns a small reversal from its own 360 minutes for the same reason, and the scored block then rewards it.
- **What this puts in doubt.** The tactical session (branch `nt-tactical`, `runs/tactical/LOG.md`) compared variants by AUC on 450 minutes. Its base had 0.530 there (H6), its logistic 0.554 (H5). "A window of 20 minutes is worse, -0.025" (H6) is as large as the difference that the measure alone makes between a pure bet that looks back 20 minutes and one that looks back 60.
  That does not show that the finding is wrong: a network is no pure bet, and its predictions were not scored again here. It shows that such a comparison cannot tell.
- Comparisons on such blocks between variants that look back equally far and lean on the reversal equally strongly are not touched.

## What follows

- **`memory_s1`, `length_s1`, `formula_net_s1`, `one_indicator_s1` and `horizon_s1` keep their conclusions.** So does the sentence that the 60-minute window costs a linear reader 0.002 to 0.004 AUC.
- **`forward_v1` uses the fair measure** from its amendment on (18:54, before any new minute was loaded). On 160 invented markets the usual AUC gave the formula +0.0029 over the network's start for nothing, the fair one +0.0006 (standard error 0.0004).
- **More days are needed to confirm the formula:** twelve new blocks instead of ten for 4 cases of 5 against the network (`hyp_night_v1/power.py`), because the fair measure is a little noisier.
- **For the project** (a backlog item): the scorer gives the fair AUC beside the usual one, and the fair one decides wherever a block is shorter than about ten days or an input reaches back further than an hour. It works when two of the ten parts are longer than the look-back and the horizon together and the block lasts a day or more: there it leaves at most 0.001.
  On 450 minutes it leaves +0.006, and the noise there is far larger than any skill, so D-048's rule stands: a six-hour screen judges mathematics, not quality.

## Limits

- **The fair measure has a price:** it uses 56% of the pairs and is blind to skill that only tells apart minutes of the same day or two. Its intervals here are up to 11% wider (C1's are 2% narrower).
- Equal scores are taken in the order of time, not counted half. That changes no AUC of the RSIs by more than 3e-7 on the 254 blocks, because equal scores stand close together and near pairs do not count.
- It removes the pairs whose pasts and futures overlap, up to 2,971 minutes of look-back and horizon together. An input with a longer memory would need parts further apart.
- One control was written against the wrong file: the script compared the formula with `length_s1`, stopped at 0.0027 and printed nothing. It now compares with `direction_formula_s1` (equal to the last digit) and with `memory_s1` (2e-7). No new number had been seen by then.

## Files

`SPEC.md`, `run.py`, `short.py`, `out/{coin,memory,formula,horizon,report,short}.json`, `out/{report,short}.txt`.
