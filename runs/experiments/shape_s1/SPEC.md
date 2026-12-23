# SPEC: shape_s1, is a Gaussian the right shape around the predicted size of a move? (stage 1, CPU)

Written 2026-12-23, 08:31, before any score of this study.

## Question

The project predicts a Gaussian for every horizon and scores it by CRPS. Tonight only the size of moves could be predicted better, and there the repair needs no
training: one scale per horizon returns 55% of the network's gap to HAR (`unseen_days_s2`). The next thing that needs no training is the shape. Moves of 10 to 20
minutes have heavy tails even after they are divided by their predicted size. **Does a shape taken from the calibration block predict better than a Gaussian with
the same sigma?** If yes, it is one more step after training, like the temperature of the direction head.

## Arms

All three use the same sigma at every minute, and everything is fitted on the block's 30,000 calibration minutes only, which end 79 minutes before the scored block.

| arm | the predicted distribution of the move | fitted |
|---|---|---|
| `gauss` | Gaussian | one scale per horizon, by CRPS (tonight's repair, the control) |
| `t` | Student's t | scale and degrees of freedom per horizon, by CRPS |
| `emp` | sigma times the calibration block's own standardised moves, mirrored so that up and down are equally likely | nothing else |

## Data and sigma

- **Bitstamp, the 261 blocks of `freshness_s1`** (14,851 minutes each, 2018-03 to 2025-07-20). Sigma: least squares of the log of the realised variance to come on the
  log of past variance over 15, 60, 240 and 1440 minutes and the clock, fitted on the calibration minutes (a HAR regression).
- **Binance, 23 blocks:** the 14 seen ones and the 9 of `unseen_days_s2`. Sigma: the project's default network, stored predictions; the mean over its seeds of
  the score. HAR beside it. The five closed blocks are not scored; days of them lie in calibration blocks, as in the project's own cells.

These blocks were scored tonight for the size of sigma, never for the shape.

## Tests

CRPSS: how much smaller the CRPS is than that of a Gaussian with one constant spread (of the calibration block on Bitstamp, of the training days on Binance). Main
horizon: 15 minutes.

| | difference | data | passes when |
|---|---|---|---|
| S1 | `emp` - `gauss` | 261 Bitstamp blocks | mean at least +0.002, lower bound above 0 |
| S2 | `t` - `gauss` | 261 Bitstamp blocks | the same |
| S3 | the arm with the larger mean on Bitstamp - `gauss`, on the network's sigma | 23 Binance blocks | the same |

+0.002 is about a third of what HAR has over the network (+0.0064). 95% intervals: on Bitstamp runs of 6 neighbouring blocks are resampled 10,000 times; on
Binance a paired t interval, with the break-even correlation of D-090. The Binance folds share 0.68 of their training bars and the network's seeds.

**Shown beside:** 10 and 20 minutes; every year; how often the central 50%, 90% and 99% intervals hold; the log score of `t` against a Gaussian, each with its scale
fitted by log score; HAR's sigma on Binance.

**Not claimed:** the shape says nothing about direction and earns nothing by itself. A pass is a proposal for the calibration step (`VARIANCE_CALIBRATION`, NT-438), which
then needs its own item.

## Addendum of 10:37, 2026-12-23: does one fixed shape hold in calm and wild minutes alike?

Written before `conditional.py` ran. The REPORT names this as not looked at. `extra.py` showed that a t with 4.5 degrees of freedom and one scale per horizon holds its 99% interval in 98.7% of
the minutes on average. If that average hides 97% in the calm hours and 100% in the wild ones, the shape is not ready to be served (proposal NT-457).

- **Data:** the 42 stored Binance cells and every third Bitstamp block, as in `extra.py`; 15 minutes; the scale fitted on the calibration block.
- **Groups:** five by the predicted sigma (edges: the fifths of the calibration block's sigma) and four by the UTC hour (0 to 5, 6 to 11, 12 to 17, 18 to 23). A block counts in a group when it has at
  least 300 minutes there; each group's figure is the mean over the blocks.
- **V1:** in all nine groups, on Binance and on Bitstamp, the 99% interval of the t holds between 98.0% and 99.5%.
- **V2:** in all nine groups, on both, its 90% interval holds between 87% and 93%.
- **Shown beside:** the same for the Gaussian with one scale by CRPS, and for the network's own sigma as served.

The blocks were all scored before; nothing is chosen from this.
