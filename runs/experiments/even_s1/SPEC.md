# SPEC: even_s1, does the direction have a part that does not turn over with the price?

Funnel stage 1 (CPU, minutes). The commit that adds this file and `run.py` is the registration.

## Why

Two studies of this afternoon do not fit together. `planted_indicator_v1` says that the default network does not find a product of two RSIs and advises to give the direction part its products. `length_s1` recommends a formula for that part. **But that formula could not find the planted
rule either, by construction.** Turn the whole market over (every rise becomes a fall): each of its columns changes sign, so its call turns over too. The product of two RSIs does not change. A rule of that kind is *even*, the formula is *odd*.

So two things are open: whether the real market has an even part at all (nobody looked tonight: the trees of `beyond_rsi_s1` were made odd as well), and whether a formula with both parts finds what was planted. There is a hint for an even part at longer horizons: the calls of
`horizon_s1` earned in purchases and hardly in sales.

## The measurement

- **The odd part** is the formula of `length_s1` as it stands against the network: 435 columns, all past minutes with weights that halve every 365 days, penalty 1, trained afresh for every block of ten days. Its AUC must come out as stored there.
- **The even part** is fitted the same way, on the same minutes, answers and weights, by ridge with a free constant, on 554 columns that do not change when the market is turned over: the 14 inputs of the state, the 435 products of the 29 signed inputs with each other (squares included) and the 105 products of the
  state inputs with each other. Columns are centred and scaled by the first year (2017-01 to 2018-02).
- **The call is the sum of the two.** The penalty of the even part (0.1 to 10,000) is chosen on the blocks of 2019 and 2020 by the AUC of the sum (later move).
- Measure and blocks as in `length_s1`: AUC on moves beyond 5 bps, mean of 10, 15 and 20 minutes, today's and the later move; 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), 23 Binance blocks (t).
- **On the planted markets** both parts are trained on the thirty days on which the network was trained, every minute, scaled by those days; the two penalties are chosen on the network's validation block (today's move), the AUC is read on the cells' test bars. R = (AUC - 0.5) / (AUC of the planted score - 0.5), on the means over the folds.

## Rules (98.3% intervals for V1 and V2; three rules)

- **V1: the real market has an even part.** Sum - odd part, Bitstamp since 2021, lower bound above zero on both moves. "Worth having" from +0.005 on, as elsewhere tonight.
- **V2: it shows on Binance.** The same on the 23 blocks.
- **V3: the formula with both parts finds what was planted.** R of at least 0.70 on X20, on X35 and on R10, and an AUC within 0.02 of 0.5 on N0 (the lines of `planted_indicator_v1`).

## Known before, expected

- On X20 and X35 a logistic on textbook indicators with the products of four RSIs has 0.5779 and 0.6466 (R 0.93 and 0.98), so V3 should hold unless 554 columns are too many for thirty days.
- On the real market no even formula was scored at these horizons. All these blocks have been scored many times by odd ones. Expected: V1 does not hold or stays below +0.001; the choice may take the largest penalty, which is a zero even part.
- `tail_reversal_s1` and `horizon_s1` know that purchases after falls earned more than sales after rises, at horizons of hours, on these same days.

## What it would mean

- **V1 fails:** the odd form is the right one for these horizons, and not finding products of two signed indicators costs the network nothing on the real market. Then X20 and X35 are the wrong test for the candidate formula; the test it needs is a planted rule that turns over with the price (an RSI times a state of the market).
- **V1 holds:** the candidate for the direction part gets a second half.
- **V3 holds:** a formula that trains in seconds finds what the network does not, on the same days.
- Nothing here is about money.
