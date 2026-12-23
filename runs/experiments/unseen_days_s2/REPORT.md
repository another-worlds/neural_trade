# unseen_days_s2: REPORT (stage 2, confirmation on other days, 2026-12-23)

**Answer.** On days that no direction or size model of this night had been scored on, **the gain in direction did not repeat and the gain in size
did.** Four sentences were corrected after an independent check (07:30), which reproduced every number with its own code.

- **Direction: not confirmed.** The night's best model has an AUC of 0.5359 against 0.5299 for the project's default network: +0.0060 [-0.0085, +0.0205],
  better on 6 of 9 blocks. On the 14 blocks looked at all night the same difference was +0.0179. U1, U2 and U3 fail.
- **Size: confirmed as a lead for these three networks.** Trained on eight years of Bitstamp and never tuned on Binance, they predict the size of the
  next 15 minutes better than the default network on 9 of 9 unseen blocks: CRPSS +0.0077 [+0.0051, +0.0104]. With the seen blocks it is 23 of 23.
  Against the required +0.005 the pass holds only up to a correlation of 0.01 between the blocks, and every block uses the same networks: under D-090
  (rule 2) it is **fragile**. That the gain is above zero holds up to 0.46. A simple regression on past variance (HAR) does nearly as well: the
  networks are +0.0013 [-0.0001, +0.0027] above it.
- **Money:** the most confident 1% to 5% of the direction calls earn 0.4 to 1.6 bps a trade before costs, and none of the six numbers is distinguishable
  from zero (t 0.3 to 1.9). They would pay for costs of at most 0.8 bps per side; the exchange takes 10.

| test | difference | result | break-even correlation against 0 / against the effect | passes |
|---|---|---|---|---|
| U1 | `both` - `net`, AUC, 9 blocks, at least +0.010 | +0.0060 [-0.0085, +0.0205], 6 of 9 | | **no** |
| U2 | `refit` - `net`, AUC, 9 blocks, at least +0.005 | +0.0021 [-0.0118, +0.0161], 6 of 9 | | **no** |
| U3 | `both` - `refit`, AUC, 13 blocks, above 0 | +0.0032 [-0.0003, +0.0068], 10 of 13 | | **no** |
| U4 | `size` - `net`, CRPSS at 15 minutes, 9 blocks, at least +0.005 | **+0.0077 [+0.0051, +0.0104]**, 9 of 9 | 0.46 / 0.01 | **yes** |

SPEC, plan and `report.py`: commit 3dd249f3, 05:55, before the GPU job (06:00 to 06:06). First scores: 07:05 (`out/report.txt`). Nothing was changed
after them.

## Levels (`out/report.txt`)

| AUC on moves beyond 5 bps, mean of 10, 15, 20 minutes | 9 blocks G | 4 blocks E | 14 seen blocks |
|---|---|---|---|
| default network, 2 seeds | 0.5299 | | 0.5307 |
| today's skip alone (8 returns, the project's layout) | 0.5280 | | |
| 19 indicators, the block's own 30 days, the project's layout | 0.5311 | | 0.5433 |
| `refit`: the same, 72 days up to the block | 0.5320 | 0.5372 | 0.5453 |
| the linear model trained on the years | 0.5349 | 0.5326 | 0.5435 |
| `deep`: 3 seeds trained on the years | 0.5349 | 0.5335 | 0.5453 (seed 0) |
| `both`: deep and refit | 0.5359 | 0.5391 | 0.5486 |

| CRPSS at 15 minutes | 9 blocks G | 14 seen blocks |
|---|---|---|
| default network as served | 0.0820 | 0.0794 |
| the same with one scale per horizon from the calibration days | 0.0898 | 0.0873 |
| `size`: 3 networks trained on the years, the same scale | **0.0976** | 0.0954 |

## How to read the failure

- **The test was weaker than planned.** The SPEC expected a half-width of 0.008 for U1; it came out at 0.0145, because single blocks differ a lot
  (`G-6` +0.040, `G-3` -0.028). The interval contains both zero and the +0.0179 of the seen blocks, so this neither confirms nor refutes the
  gain. It does say that +0.0179 should not be quoted as the size of the effect.
- **Why the seen blocks look better.** The 19 indicators and the arms of the night were compared on them, so some of their lead is selection. Part may be
  chance: the two sets have one common mean with p = 0.11 (`out/pool.txt`).
- **All 23 blocks together, exploratory:** `both` - `net` +0.0132 [+0.0067, +0.0198], 20 of 23; `refit` - `net` +0.0097 [+0.0031, +0.0162], 19 of 23;
  `both` - `refit` +0.0033 [+0.0013, +0.0052] over all 27 blocks, 21 of 27. Fourteen of the blocks had been looked at before, so these are not tests.
- **The default network was at home on the G blocks.** The changes that became its defaults were first tried there (`acc_recheck_v1`, H1 and H2). How much
  that helps it is not known.
- **For `ind_skip_s2`:** its 14 folds are the seen blocks. If it passes there, the G folds are its next step before any default changes.

## What holds for the size of the move

- One number per horizon, fitted on the calibration days, adds +0.0078 [-0.0007, +0.0163] to the default network here (7 of 9 blocks, not
  distinguishable from zero on its own) and +0.0079 [+0.0031, +0.0126] on the seen blocks. The networks trained on the years add +0.0077 on top of it.
- **Most of it is what a simple formula already gives** (`har.py`, written after the results, exploratory). HAR, a linear regression on the variance of the
  past 15 minutes to 24 hours, fitted on the block's 30,000 calibration minutes, reaches 0.0963 on the same nine blocks:
  - the size networks are not shown to beat it: +0.0013 [-0.0001, +0.0027], 7 of 9; over all 23 blocks +0.0007 [-0.0003, +0.0016], 16 of 23;
  - it beats the default network with its scale by +0.0064 [+0.0041, +0.0088], 9 of 9; over all 23 blocks +0.0073 [+0.0054, +0.0092], 23 of 23.
  The default variance head loses to simple means of past volatility, and it need not.
- The same three networks serve every block, so U4 is a statement about these networks. The effect of +0.005 holds only up to a correlation of 0.01
  between the blocks; that it is above zero holds up to 0.46.

## What the blocks share (D-090)

`deep` and `size` are the same networks everywhere. The training days of `refit` overlap by 57% between neighbouring G blocks, by 14% two blocks apart,
and not at all beyond that. The default network's training blocks do not overlap; its two seeds are the same in every block.

One of the three direction networks (seed 1) kept an early step, 64 of 800, by its stop rule; its AUC is level with the others (0.5339, 0.5339, 0.5328).

**Two facts about the comparison with the seen blocks.**
- The +0.0179 there used one direction network (`deep`, seed 0); `both` here averages three.
- The crash rule of `tail_reversal_s1` had traded 7 times on E2, G-9 and G-5 before this SPEC. It is another model and chose nothing here; no direction or
  size model had been scored on these days.

## Files

`plan.py` and `plan.json` (the days, asserted against the closed blocks to the minute), `report.py`, `pool.py`, `har.py`, `out/`. GPU: 6.5 minutes. Predictions stay
in `D:/Разобрать/nt/nt_hyp_data/deep/runs/unseen`.
