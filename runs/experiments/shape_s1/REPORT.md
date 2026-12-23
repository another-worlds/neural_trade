# shape_s1: REPORT (stage 1, CPU, 2026-12-23)

**Checked independently at 10:03** (`qa-deep`: S1 to S3 and the t formula recomputed, PASS) **at 10:36** (the Binance half of `extra.py`, 42 cells, reproduced exactly) **and at
11:28** (the table by calm and wild minutes: all 42 Binance cells and 29 of the 87 Bitstamp blocks recomputed, PASS; one sentence was too strong and is corrected). The Bitstamp half of `extra.py` was
checked by nobody but its author.

**Answer.** The shape taken from the calibration block predicts better than a Gaussian on 260 of 261 Bitstamp blocks and on 23 of 23 Binance blocks, but the gain in CRPSS
is below what the SPEC asked for: +0.0013 and +0.0016 against +0.002. **All three tests fail.** What the study does show is where the Gaussian is wrong: in the
tails, and in what the "one scale" repair of tonight really does.

| test | difference, 15 minutes | result | blocks up | passes |
|---|---|---|---|---|
| S1 | `emp` - `gauss`, 261 Bitstamp blocks, at least +0.002 | +0.0013 [+0.0011, +0.0015] | 260 of 261 | **no** |
| S2 | `t` - `gauss`, 261 Bitstamp blocks, at least +0.002 | +0.0013 [+0.0011, +0.0014] | 256 of 261 | **no** |
| S3 | `emp` - `gauss`, the network's sigma, 23 Binance blocks, at least +0.002 | +0.0016 [+0.0013, +0.0018] | 23 of 23 | **no** |

That the gain of S3 is above zero holds up to a correlation of 0.67 between the blocks. They share 0.68 of their training bars, so it is fragile by the rule of D-090. SPEC, code and report script: commit
5801b2b3, 08:30, before any score. Runs: 08:30 to 08:32. Tables: `out/report.txt`.

## The tails

| the central 99% interval held in | Bitstamp | Binance, the network's sigma |
|---|---|---|
| Gaussian with the CRPS scale (tonight's repair) | 96.2% | 96.2% |
| Student's t | 98.6% | 99.0% |
| the calibration block's own moves | 98.9% | 99.0% |

- A move that the Gaussian promises once in 100 minutes comes about four times in 100.
- The fitted t has 3.9 degrees of freedom on Binance and 4.7 on Bitstamp (medians), after the division by the predicted size.
- The log score of the t is better by 0.10 (Binance) and 0.14 (Bitstamp) a minute, each distribution with its own best scale.
- At 50% and 90% the three differ by 2 to 4 points; all of them miss by 2 to 5 points in a single block.

## What the one scale really does (`extra.py`, after the results, exploratory)

`seriesnet_s1` said that the network's sigma is "too wide". **As a standard deviation it is right.** On the calibration days the moves divided by the network's sigma have a
root mean square of 1.01. The scale that is best for CRPS is 0.84, because for a heavy-tailed move the best Gaussian by CRPS is narrower than the true standard deviation: for a t with 4.5
degrees of freedom by a factor of 0.86.

| Binance, 42 cells, 15 minutes | CRPSS | the 99% interval holds |
|---|---|---|
| Gaussian, sigma as the network serves it | 0.0528 | 97.7% |
| Gaussian, sigma as a standard deviation (scale by root mean square) | 0.0533 | 97.8% |
| Gaussian, one scale by CRPS | 0.0618 | 96.2% |
| t with 4.5 degrees of freedom for everybody, one scale by CRPS | 0.0633 | 98.7% |
| the calibration block's own moves | 0.0634 | |

(CRPSS here is against the calibration block's spread, so its level differs from the other reports.)

So the one-scale repair buys CRPS and pays with the tails. At 15 minutes one fixed t shape with one scale gives the whole gain in CRPS and keeps the tails nearly right.

## Does one shape hold in calm and wild minutes alike? (`conditional.py`, rules registered at 10:37, e9dabb62, before it ran)

**On average over the blocks, yes: both rules pass in all nine groups on both markets. In a single block, often not.** 15 minutes; t with 4.5 degrees of freedom, one scale from the calibration block.

| minutes | Binance, the network's sigma, 42 cells: 99% interval holds | the 90% interval | Bitstamp, HAR's sigma, 87 blocks: 99% | 90% |
|---|---|---|---|---|
| calmest fifth by predicted size | 99.0% | 92.6% | 98.6% | 90.5% |
| wildest fifth | 98.7% | 88.5% | 98.4% | 89.3% |
| the three fifths between | 98.6 to 98.8% | 89.6 to 90.6% | 98.7 to 98.8% | 90.9% |
| 12 to 17 UTC, the worst hours | 98.3% | **87.4%** | 98.6% | 89.9% |
| the other three sessions | 98.8 to 99.0% | 89.9 to 91.4% | 98.6 to 98.8% | 90.6 to 90.9% |

- V1 asked for 98.0 to 99.5% and V2 for 87 to 93% in every group. The nearest miss is 87.4% on Binance between 12 and 17 UTC: in the American morning the network's sigma is a little too small.
- The pass is thin. With each of the 23 Binance blocks counted once, some of the 42 cells being seeds of the same block, the 90% interval holds 87.1% between 12 and 17 UTC and 93.0% in the
  calmest fifth: a tenth of a point inside the lines.
- **A single ten-day block misses often.** One group leaves the 87 to 93% band in 14 to 62% of the Binance cells and in 16 to 32% of the Bitstamp blocks, and the 98.0 to 99.5% band in
  17 to 43% (up to 45% by the independent check's count). The worst single values are 73% for the 90% interval and 93% for the 99% interval.
- What was known before the rules were written (10:37): that this t holds 98.7% over all Binance minutes together. New in this test is only the split into groups. The 4.5 degrees of freedom were set
  at 08:51, after the tails of the scored blocks had been seen; 3.9 and 4.7 pass as well (the checker's run).
- The Gaussian with one scale holds its "99%" in 94.8 to 97.1% of the minutes, the sigma as it comes, without a scale, in 96.8 to 98.2%. At
  99% both promise too much in every group.
- These are means over blocks that were all scored before.

## What it means for the project

- **NT-438:** a sigma scaled by CRPS is about 16% below the standard deviation. It must not be read as one: not for position sizes, not for stops, not for the probability of a large
  move. The switch should say so, or keep the unscaled sigma beside it.
- **A better form of the same repair:** serve a t with 4.5 degrees of freedom, one scale per horizon. No training, one more constant. Averaged over blocks it holds its 99% interval
  within 98 to 99.5% and its 90% interval within 87 to 93% in every fifth from calm to wild and in every six hours of the day, the 90% interval between 12 and 17 UTC only just. Proposed as NT-457.
- **The existing switch `NLL_KIND: student_t`** (NT-100, never compared) is a different thing: it changes what the variance head learns. `seriesnet_s1` found only +0.0007 in the choice of
  the target, so no gain of that kind is expected from it here.

## Limits

- A Gaussian CRPS is the project's metric; a t or an empirical shape needs its own formula in the scorer (`run.py` has both, checked against numerical integration to about 1e-12).
- Blocks and calibration days as everywhere this night: no closed Binance block was scored, days of some lie in calibration blocks.
- 10 and 20 minutes were not looked at by group, only 15.
