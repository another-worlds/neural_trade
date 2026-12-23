# REPORT: memory_s1, averages that do not stop at the edge of the last hour call the direction a little better

Stage 1, CPU, linear models, 5 minutes. SPEC and `run.py` were committed before any number (b4a4371f, 14:28); the only later change adds nine Binance blocks as a line of the table. The lead of the other session recomputed the means and the intervals from the stored scores (14:51, all agree). How the inputs are built was checked independently (`qa-deep`, 15:12):
own loops at six minutes agree to 1e-13 and nothing looks ahead; one sentence about the inputs was wrong and is corrected below.
`python run.py` -> `out/blocks.json`; `python run.py report` -> `out/report.{json,txt}`.

**Judged again with a fair AUC ([`auc_fair_s1`](../auc_fair_s1/REPORT.md), 18:43):** H1 stands, +0.0023 [+0.0010, +0.0038] since 2021 and +0.0041 [+0.0013, +0.0069] on Binance. Periods up to a day against the network's eight inputs: +0.0038 [+0.0010, +0.0068] since 2021.
Those longer periods against the same averages with periods up to an hour are not shown to add anything: +0.0015 [-0.0013, +0.0042].

## Answer

1. **Yes, but little.** With the same 19 indicators and the same periods, averages over the whole past instead of the network's 60 minutes give +0.0024 AUC since 2021 (H1 holds), the same when the move is counted from one minute
   later. That is half of the +0.005 the project asks for before it calls an effect worth having.
2. **It shows on Binance too:** +0.0040 [+0.0012, +0.0067], better on 18 of 23 blocks.
3. **Longer periods do not help by the rule.** Up to four hours: -0.0001 (H2 fails). Four longer price changes, up to a day, beside the network's present eight inputs: +0.0002 (H3 fails).

| | difference, 160 Bitstamp blocks since 2021 | today's move, 98.3% interval | the later move | |
|---|---|---|---|---|
| H1 | whole past - 60-minute window, same periods | **+0.0024 [+0.0011, +0.0040]**, up on 104 | +0.0024 [+0.0011, +0.0040] | **holds**, below +0.005 |
| H2 | periods up to 240 minutes - up to 60, both over the whole past | -0.0001 [-0.0028, +0.0018], up on 79 | -0.0001 [-0.0025, +0.0018] | fails |
| H3 | four longer price changes added to today's eight inputs | +0.0002 [-0.0019, +0.0022], up on 80 | +0.0003 [-0.0018, +0.0023] | fails |

## Where the difference sits

| difference | since 2021 | all 261 Bitstamp blocks | since June 2023 | 23 Binance blocks |
|---|---|---|---|---|
| whole past - window, same periods (M - W) | +0.0024 [+0.0014, +0.0037] | +0.0017 [+0.0010, +0.0028] | +0.0019 [+0.0003, +0.0034] | +0.0040 [+0.0012, +0.0067] |
| textbook periods - the ladder 4, 10, 24, 60, both inside the window (T - W) | +0.0001 [-0.0005, +0.0008] | -0.0002 [-0.0007, +0.0005] | -0.0001 [-0.0004, +0.0004] | -0.0002 [-0.0013, +0.0009] |
| ratios of volatility that reach back a day, textbook periods (D - M) | -0.0002 [-0.0010, +0.0006] | -0.0004 [-0.0010, +0.0005] | -0.0005 [-0.0014, +0.0004] | +0.0000 [-0.0027, +0.0027] |

(95% intervals, today's move.) So neither the choice of the periods nor the day-long ratios matter; what matters is that the average breaks off at the edge of the window. Between the two ways the two
ratios of volatility differ most (correlation 0.73 and 0.84), then the averages with a period of 60 minutes (0.96 to 0.99), which give 14% of their weight to bars older than an hour; every other input correlates by at least 0.999. Which of them carries the +0.0024 was not measured.

## Against the eight inputs of today's network

| inputs | since 2021 | since June 2023 | 23 Binance blocks |
|---|---|---|---|
| 19 indicators inside the window (W, the input tried in `ind_skip_s2`) | -0.0004 [-0.0029, +0.0019] | -0.0031 [-0.0067, -0.0007] | +0.0032 [-0.0036, +0.0101] |
| the same over the whole past (M) | +0.0020 [-0.0010, +0.0051] | -0.0013 [-0.0049, +0.0012] | +0.0072 [+0.0006, +0.0138] |
| periods up to a day over the whole past (L1440) | **+0.0043 [+0.0017, +0.0071]** | **+0.0038 [+0.0018, +0.0053]** | +0.0055 [-0.0033, +0.0143] |

The last row is exploratory: the best of eight sets, looked at after the rules. Fourteen of the 23 Binance blocks chose the indicators of the first two rows, so those two numbers look better there than they are; on the nine others
they are -0.0043 and +0.0012, neither far from zero.

## What follows

- **For the window-free track (R6):** for a linear reader the window costs 0.002 to 0.004 AUC of direction. That is shown on two markets, and it is small. By itself it does not pay for a rebuild of the input path. A cheap half-measure would
  be to give an indicator of period P the last 3 P bars, or a state that is carried on, instead of the last 60.
- **For NT-520:** the set to try next is indicators with periods up to a day whose averages run over the whole past. It is the only one that beats the eight returns since 2021 and since June 2023, by about +0.004. All
  Bitstamp blocks have now been looked at with it, so its test needs other days (question B) or a rule that is fixed now for new ones.
- **For `ind_skip_s2`:** this is why the stored comparison on other days showed a gain that the network's own inputs do not have.

## Limits

- H1 explains a difference that was known in sum on the same Bitstamp blocks, and in part on nine Binance blocks. Its size on Binance is new for the other fourteen.
- A linear reader. What the network's trunk makes of the same inputs was not measured.
- Bitstamp until July 2025 and one year of Binance. No block after 2025-07-20 on Bitstamp and none of the five closed Binance blocks was read.
- W and R8 repeat the numbers of `ind_skip_s2/later.py` to 0.00004.

## Files

`SPEC.md`, `run.py`, `out/blocks.json` (284 blocks, nine sets of inputs, three horizons, two moves), `out/report.{json,txt}`.
