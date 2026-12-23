# REPORT: horizon_s1, holding a trade longer does not cover its costs: shown up to two hours, open from four hours to a day

Stage 1, CPU, minutes. SPEC, `run.py` and `check.py` were committed before any number on real prices (e9b526ed, 15:47), the rules of the second look before its numbers (b499f49e, 15:55). **Checked independently (`qa-deep`, 16:42):** the calls, Z1 at 60 and 240 minutes and the account were computed again with own code and agree; one month of the account was followed by hand.
The second look was read, not computed again. Four sentences said more than the numbers and are corrected here (the call at two to four hours, the purchases, the trades one at a time, the years a proof would take).
`python run.py` -> `out/report.{json,txt}`; `beside.py` -> `out/beside.{json,txt}`; `second.py` -> `out/second.{json,txt}`.

## Answer

The direction signal of 15 minutes earns 2 bps where a round trip costs 20. A move grows with the root of the time and the cost does not, so the same skill would pay if it lasted long enough. **It does not last, as far as four and a half years of minutes can tell.**

1. **Up to two hours: no, and that is shown.** The strictest tenth of the calls earns +1.7 bps at 15 and 30 minutes, +2.2 at an hour, +4.9 at two; the upper ends of the intervals are 2.7, 3.1, 5.2 and 10.9 bps.
2. **From four hours to a day it cannot be said.** The calls earn +9 to +11 bps at 4 to 12 hours and +3 at a day, with an interval from -43 to +46 at the day.
3. **The algorithm that knows its costs loses.** One account, eight horizons, a trade only when the promise exceeds the round trip: -124% a year [-191, -66] at 10 bps a side (the days added up, not compounded; 1,075 round trips a year). Without costs the same forecasts make +143% a year [+69, +207]; 1 bp a side already takes all of it (-11%).
4. **The promises were 2 to 7 times too large.** Since 2021 the market paid 0.15 to 0.44 of what the formula promised, although it had been set to promise the right size on 2019 and 2020.
5. **A better formula changes the size of the numbers, not the answer.** One that learns only the sign has a gain of +12 to +43 bps a call from four hours to a day since 2021, seen after the fact. On fresh days (2019 and 2020) its calls hold too (S1), but not enough to say that they pay (S2). The gains are purchases,
   and one trade at a time after costs makes -12 to +8 bps since 2021, depending on the horizon.

| Z1: the strictest tenth of the calls since 2021 | gross bps a call, 99.4% | |
|---|---|---|
| 15 minutes | +1.7 [+0.5, +2.7] | does not pay |
| 30 | +1.7 [-0.3, +3.1] | does not pay |
| 60 | +2.2 [-1.1, +5.2] | does not pay |
| 120 | +4.9 [-1.5, +10.9] | does not pay |
| 240 | +8.8 [-4.5, +23.3] | cannot be said |
| 480 | +10.6 [-8.3, +28.4] | cannot be said |
| 720 | +8.6 [-15.5, +29.8] | cannot be said |
| 1440 | +3.0 [-43.3, +45.9] | cannot be said |

| the account | a year, sum of days | Sharpe | against holding (Sharpe 0.86) | |
|---|---|---|---|---|
| Z2, long and short, 10 bps a side | -124% [-191, -66] | -2.10 | -2.96 [-4.25, -1.61] | **does not hold** |
| Z3, coins or cash, 10 bps a side | -35% [-84, +5] | -0.88 | -1.74 [-2.56, -0.96] | **does not hold** |
| long and short, no costs | +143% [+69, +207] | +2.37 | +1.51 [+0.10, +2.90] | beside |
| the same, 1 bp a side | -11% [-89, +55] | -0.19 | -1.05 [-2.70, +0.44] | beside |

The gain without costs fades: +381% in 2021, -3% in the first half of 2025. On the 23 Binance blocks the account loses 15.6% in all at 10 bps a side.

## The registered check failed, and why

The SPEC asked for an AUC of about 0.545 at 15 minutes, the value of nearly the same formula in `beyond_rsi_s1`. It was 0.532. The reason is what is learned (`beside.py`, C): least squares on the **size** of the move spends the weights on the few largest moves. The same inputs, penalty and days with the **sign** as the answer give 0.5445. So the
first look used a formula that calls the direction worse than it could, and a second look had to follow.

| learns the sign (penalty 1) | 15 min | 60 | 120 | 240 | 480 | 720 | 1440 |
|---|---|---|---|---|---|---|---|
| AUC since 2021 | 0.5445 | 0.5452 | 0.5463 | 0.5462 | 0.5314 | 0.5221 | 0.5070 |
| RSI 30, reversed | 0.5412 | 0.5339 | 0.5296 | 0.5265 | 0.5220 | 0.5144 | 0.5144 |

**By the mean AUC within months this formula calls two to four hours about as well as a quarter of an hour** (0.546 against 0.5445; with a fair AUC, [`auc_fair_s1`](../auc_fair_s1/REPORT.md), 0.545 [0.538, 0.551] against 0.544 [0.541, 0.548]). By the correlation of the call with the move since 2021 the call at four hours is not shown to be above zero (+0.014 [-0.004, +0.030], at 15 minutes +0.025 [+0.020, +0.029]).
In any case it is not enough for money.

## The second look: the sign, on days where these horizons had not been scored

| 2019 and 2020 on Bitstamp, 98.75% | S1: correlation of call and move | S2: strictest tenth, gross bps | |
|---|---|---|---|
| 240 minutes | +0.060 [+0.033, +0.087] | +20.8 [+1.9, +36.2] | S1 holds, S2 cannot be said |
| 480 | +0.091 [+0.056, +0.124] | +47.1 [+18.2, +71.9] | S1 holds, S2 cannot be said |
| 720 | +0.090 [+0.051, +0.127] | +57.2 [+13.9, +101.0] | S1 holds, S2 cannot be said |
| 1440 | +0.084 [+0.024, +0.136] | +54.5 [+4.5, +110.0] | S1 holds, S2 cannot be said |

What stands beside it speaks against a strategy:
- **Since 2021 the correlation is not shown to be above zero** at these four horizons (+0.002 to +0.014), and on the Binance blocks it is about -0.02 from eight hours on (each interval about +-0.05).
- **The gain sits in purchases:** at a day +76 bps a call for purchases and +6 for sales since 2021, +90 and +9 in 2019 and 2020. It is not the drift of a rising market (without it +42 and +50). Whether these are the purchases after sharp falls that `tail_reversal_s1` knows was not measured here.
- **Calls come in clusters.** Whoever holds one position at a time and pays 20 bps a round trip makes, since 2021, -12.3 bps a trade at four hours, -5.7 at eight, +7.7 [-6.6, +20.6] at twelve, -4.1 [-23.8, +14.1] at a day.
- **The account with this formula** loses 119% a year [-160, -75] at 10 bps a side; without costs it makes +121% [+64, +178].

To show +8 bps a trade with this spread would take about 14 years of one coin for an even chance and about 27 for 4 cases of 5 (estimates from the numbers above), and +7.7 was the best of four horizons.

## What the study can and cannot see

On three markets without direction (the real candles, each turned over or not by a coin) the whole script finds correlations between -0.025 and +0.001, nothing that pays, and makes no trade or few. Beyond eight hours the registered intervals can only find a gain of 40 to 56 bps a call; so "cannot be said" is the honest answer there and no
sign of a hidden gain.

## What follows

- **The direction of the project's horizons cannot be turned into money by holding longer,** up to two hours. What is left is a cheaper trade: without fees the forecasts are worth a lot, with 1 bp a side nothing. Resting orders instead of market orders would be the question, and minute bars cannot answer it (whether an order fills is not in the data).
- **For the target of the network:** whether a longer horizon is as easy to call is open (see above). If the project ever moves to longer horizons, the cost weighs less there; a proof needs more than one coin.
- **For any formula that promises a size:** the promise has to be corrected by what earlier promises were worth. Even then the account loses (-46 to -54% a year with penalties up to 10).
- **Learn the sign for the direction, not the size of the move.** With the same inputs it is worth +0.012 of AUC at 15 minutes and +0.039 at four hours.

## Limits

- One coin, one exchange for the training. Costs are a flat rate; no funding, no borrowing cost for short sales, no slippage beyond the rate, and each trade is done at the close one minute after the call.
- The second look was written after the first had been read; its years are fresh only for these horizons and this answer. The formula that learns the size had its penalty chosen there and did well there, so S1 was likely to hold. The SPEC says so.
- The years 2019 and 2020 carry most of the gain; the market has become harder since.

## Files

`SPEC.md`, `run.py`, `check.py`, `beside.py`, `second.py`, `out/` (`out/calls.npz`, the stored calls, is not in git; `run.py` writes it again).
