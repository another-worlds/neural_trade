# SPEC: one_indicator_s1, is the network's direction worth more than one textbook indicator that nobody trained?

Funnel stage 1 (CPU, seconds, nothing is trained). The commit that adds this file and `run.py` is the registration; no number of this study existed before it.

## Why

- VISION asks whether learned indicators beat a manual search. The simplest manual search is none: one textbook indicator with its textbook period, read against its direction. No study of the project has set the network beside it.
- `luck_line_s1` found today that the default strategy on today's network trades much like RSI 14 with lines at 30 and 70 (their profits per minute correlate by 0.6). That says they are alike, not which one knows more.
- A profit cannot answer it: on 23 blocks two traders that much alike must differ by a Sharpe ratio of more than 2 to be told apart. The direction AUC can: its noise from block to block is about 0.01.

## Who is compared

| | what it is | trained on |
|---|---|---|
| network | today's default network, its stored forecasts (the mean AUC of its seeds on a block) | 30 days, the block's own cells |
| start | the logistic on 8 past returns that the network starts from (`memory_s1`, arm R8) | the same 30 days |
| **RSI** | RSI 14 of the project's own rule `ta_rsi`, read against its direction: a high RSI calls a fall | nothing |
| best single | of 13 textbook indicators (below) the one with the largest distance from 0.5 on the 30 training days, with its sign from there | one choice of 13 and a sign |

The 13, one per family that points somewhere, periods as in the textbooks: RSI 14, stochastic 14, CCI 20, Bollinger z 20, Donchian position 20, distance to EMA 20, SMA 9 minus SMA 30, MACD histogram 12/26/9, rate of change 10, DMI 14, MFI 14, volume flow 20, distance
to VWAP 60.

**Score:** AUC of the direction on moves beyond 5 bps, mean of 10, 15 and 20 minutes, per block of 14,851 minutes, on today's move (from the close of the decision minute) and on the later one (one minute later). **Blocks:** the 23 Binance blocks that may be
scored (`har_plus_s1`; the five never-scored ones and the lockbox stay closed) and 160 Bitstamp blocks since 2021 (no network was trained there, so its start stands in for it: on Binance the two are level within 0.0015).

## Rules

A rule holds when the 95% interval lies above zero on **both** moves (Binance: t over blocks; Bitstamp: runs of twelve blocks drawn with replacement).

- **O1:** network - RSI > 0 on Binance.
- **O2:** start - RSI > 0 on Bitstamp since 2021.
- Either **matters** when its mean is at least +0.005, the project's usual minimum effect. "RSI is as good" may be said only when an interval lies within +-0.005 on both moves.

Beside the rules: best single - RSI, network - best single, each of the 13 with the sign of the training days, all 261 Bitstamp blocks, the rank correlation of RSI with the network's forecast.

**Known before:** the network's and the start's AUC on all these blocks (0.531 on 14 of the Binance ones), and that indicators of this kind carry direction in one formula together. RSI alone has never been scored on them.

## What it would mean

- O1 fails: thirty days of training buy nothing that a reversed RSI does not give for free; the product of the project (VISION: the discovered indicators) has no evidence on this market and horizon, and every comparison of the network with rules needs this line.
- O1 holds but does not matter: the same, a little milder.
- Not claimed in any case: money. A gain of this size pays a tenth of a trade (`edge_size_s1`).
