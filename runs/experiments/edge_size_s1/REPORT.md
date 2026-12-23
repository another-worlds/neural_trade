# edge_size_s1: do the forecasts of direction and of size together find trades that pay? (2026-12-23)

Stage 1, CPU, under a minute. SPEC and scripts were committed (dde0e58e, 12:55) before any score. `python run.py`, `python report.py` (`out/report.txt`). `extra.py` was written after the results were
read; what comes from it is marked *later*.

## Answer

1. **No.** Minutes whose expected move (size x direction) is larger than a round trip of 20 bps are rare, and the trades in them are not shown to pay. E1, E2 and E3 fail. *Later:*
   at 15 minutes there were 111 such minutes on 13 days, which made 30 trades; since 2022 two minutes and one trade.
2. **At what cost would the direction signal pay? Next to none.** At no cost the 15-minute rule makes +0.46 bps a trade 90 times a day, which adds up to +151% of the account a year. At 1 bp per
   side the same rule loses 4% a year, since 2022 33%. *Later*, on a finer scale: over all years a gain is shown up to 0.25 bps per side, since 2022 at zero only. The Binance spot taker cost is 10.
3. **The expected move picks trades better than confidence does, on Bitstamp** (E4 passes): the strictest 1% of the minutes earned +8.5 bps before costs against +3.8. *Later:* on the 23 Binance
   blocks this is not shown, neither for this model (+0.6 [-2.0, +3.4]) nor for the default network (-0.5 [-1.9, +0.8]).
4. *Later:* **in the wildest minutes the forecast is too humble.** Where it promised 12 bps, 39 came, where it promised 20, 150. That is the lead of `tail_reversal_s1` seen from another side:
   purchases after falls, more than half of the trades on the days of that rule, and nothing left at the worst prices of the minutes.

## Tests (Bitstamp, 2019-01 to 2025-07-20; months resampled)

| | trades | net per trade at 20 bps | p | since 2022 | |
|---|---|---|---|---|---|
| E1, 15 minutes | 30, on 13 days | +126 bps [-33, +348] | 0.048 | 1 trade | **fails** |
| E2, 60 minutes | 130 | +23 [-37, +59] | 0.20 | none | **fails** |
| E3, 240 minutes | 75 | -3 [-65, +54] | 0.57 | none | **fails** |
| E4, strictest 1% at 15 minutes, expected move - confidence | 34,400 minutes each | +4.7 bps [+2.9, +6.4] | | | **passes** |

- At the worst prices of the entry and the exit minute all three lose: -87, -58 and -53 bps.
- The whole account in every trade of E1 made +40% in 6.5 years, holding bitcoin +3,098%.
- What I expected before: E4 to pass, E1 and E2 to find few minutes, E3 not to pass. That is what happened.

## The cost at which the signal pays (15 minutes, no rule)

The same rule with its own cost as the threshold. "% a year" adds up the trades without compounding.

| cost per side, bps | 0 | 1 | 2 | 3 | 5 | 7.5 | 10 |
|---|---|---|---|---|---|---|---|
| trades a year | 32,834 | 4,010 | 862 | 265 | 46 | 11 | 5 |
| net per trade, bps | +0.46 [+0.30, +0.63] | -0.10 [-1.00, +0.74] | +1.3 [-1.1, +3.4] | +4.9 [-0.4, +10.0] | +33 [+13, +54] | +99 [+36, +169] | +126 [-33, +348] |
| **net, % a year** | **+151** | **-4** | +11 | +13 | +15 | +11 | +6 |
| since 2022, % a year | +51 | -33 | -1 | -1 | +4 | 0 | 0 |
| Binance, 23 blocks, % a year | +82 | -7 | -11 | +6 (4 trades) | none | none | none |

- **At 60 and 240 minutes** nothing is shown at any cost, zero included (`out/report.txt`).
- **Between 0 and 1 bp** (*later*, `out/extra.txt`): net per trade +0.28 [+0.11, +0.45] at 0.1 bps per side, +0.40 [+0.13, +0.67] at 0.25, +0.30 [-0.16, +0.78] at 0.5, -0.07 at 0.75. Since 2022 +0.03
  [-0.16, +0.21] at 0.1 and -0.59 [-1.02, -0.19] at 0.5. On Binance +1.48 [+0.02, +3.02] at 0.5, the only cell of eight there whose interval leaves zero out on the good side.
- The positive cells from 2 bps on were earned mostly before 2022 (*later*: 78 of 75 points of the account at 2 bps, 88 of 85 at 3, 82 of 98 at 5, 69 of 69 at 7.5 and 38 of 38 at 10), from 5 bps on
  by a few dozen trades a year or fewer in the wildest hours.
- **For question L:** a leaderboard at cost 0 rewards the first column. One basis point per side turns it into a loss. Whatever the decision, the **break-even cost per side** beside each row
  (gross per round trip divided by two) would show this at once and needs no choice between the options.

## What was promised and what came (*later*; 15 minutes, gross bps)

| promised | 0 to 0.5 | 0.5 to 1 | 1 to 2 | 2 to 3 | 3 to 5 | 5 to 7.5 | 7.5 to 10 | 10 to 15 | above 15 |
|---|---|---|---|---|---|---|---|---|---|
| on average | 0.2 | 0.7 | 1.4 | 2.4 | 3.7 | 5.9 | 8.5 | 11.7 | 19.8 |
| came | +0.1 | +0.6 | +1.1 | +0.8 | +3.1 | +9.7 | +12.7 | +39 [+9, +67] | +150 [+112, +256] |
| minutes | 2.1 million | 797,000 | 406,000 | 93,700 | 46,400 | 10,300 | 2,300 | 920 | 311 |

Below 5 bps the forecast is close to honest. Trades that promise at least 10 bps, net of 20 bps:

| | trades | net per trade |
|---|---|---|
| all, in 88 episodes | 301 | +22 bps [+2, +44] |
| purchases | 154 | +55 [+25, +87] |
| sales | 147 | -12 [-34, +11] |
| on the days of the crash rule | 164 | +34 [+5, +67] |
| on other days | 137 | +8 [-14, +35] |
| since 2022 | 35 | +35 [-28, +76] |
| all, at the worst prices of both minutes | 301 | -79 [-106, -48] |

The threshold of 10 bps was read off the table above, so this is no test. It adds nothing new to the crash rule except that a model without any crash in its description finds the same minutes.

## What it means

- **Direction at 10 to 60 minutes does not pay at any cost the project could get,** also when the best size forecast of the night chooses the trades. More work on picking trades from this signal
  will not change that; a stronger signal or longer holding would have to.
- **For the project's strategies:** choosing by P(up) x size instead of P(up) is right on eight years of one exchange and not shown on the last year of another. No default should change.
- **For the forward count of the crash rule (NT-455):** nothing to add.

## Limits and deviations

- The days of 2019 to 2025 were scored many times this night. E4 is a lead.
- The strictest 1% is taken over the whole test span, so it says which minutes were best, not what one could have picked in advance. The trades of E1 to E3 use the cost as their threshold and have no
  such gift.
- A fill at the close of the next minute is not a quote.
- One cell without a rule (240 minutes, strictest 5% by confidence) was empty at first, because the last minute of the file has no later four-hour move. It was repaired after the results were read;
  no other number changed.
