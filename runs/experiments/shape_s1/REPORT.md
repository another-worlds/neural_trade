# shape_s1: REPORT (stage 1, CPU, 2026-12-23)

**Checked independently at 10:03** (`qa-deep`: S1 to S3 and the t formula recomputed, PASS). The tables of the tails and of `extra.py` were not part of that check.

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

So the one-scale repair buys CRPS and pays with the tails. One fixed t shape with one scale per horizon gives the whole gain in CRPS and keeps the tails nearly right.

## What it means for the project

- **NT-438:** a sigma scaled by CRPS is about 16% below the standard deviation. It must not be read as one: not for position sizes, not for stops, not for the probability of a large
  move. The switch should say so, or keep the unscaled sigma beside it.
- **A better form of the same repair:** serve a t with 4.5 degrees of freedom, one scale per horizon. No training, one more constant. Proposed as NT-457.
- **The existing switch `NLL_KIND: student_t`** (NT-100, never compared) is a different thing: it changes what the variance head learns. `seriesnet_s1` found only +0.0007 in the choice of
  the target, so no gain of that kind is expected from it here.

## Limits

- A Gaussian CRPS is the project's metric; a t or an empirical shape needs its own formula in the scorer (`run.py` has both, checked against numerical integration to about 1e-12).
- Blocks and calibration days as everywhere this night: no closed Binance block was scored, days of some lie in calibration blocks.
- The shape is taken as the same at every minute. Whether it changes with the hour or with the level of sigma was not looked at.
