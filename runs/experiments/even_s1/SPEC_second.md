# SPEC: even_s1, the second look (written at 17:35, after the thirteenth check)

Stage 1, CPU, a few minutes. The commit that adds this file and `second.py` is the registration.

## Why

The first look said that real prices hold no part of the direction that stays the same when the market is turned over. The independent check of 17:29 refused the word "no", with a simulation: **the first design could not have seen a weak rule.**

- It added the two parts with fixed weights. The penalty that keeps 554 columns quiet also makes the even part ten times too small in the sum.
- 554 columns make so much noise that a single product of two RSIs worth +0.005 AUC would have shown up as +0.0005 to +0.0007.
- Alone the even part has 0.5081 since 2021, which is not a coin. The first look reported this without an interval.

So what was said to the owner at 17:00 and 17:04 ("the network loses nothing by it") was not shown.

## What changes

- **The weights of the two parts are fitted,** by least squares on the two parts' own forecasts for all earlier blocks (up to one day before the block): a weak but true even part gets the weight it deserves.
- **A small set beside the large one:** the 28 products of the seven RSIs with each other (squares included), which is the very kind of rule that `planted_indicator_v1` planted.
- **What the design can see is measured in the same run.** Answers are drawn from the formula and a made-up rule (RSI 14 times RSI 60) that would be worth +0.002 or +0.005 AUC if it were known exactly, two draws each, neighbours correlated as real answers are. They go through the same fits on the same minutes.
- Everything else as in `SPEC.md`: minutes, fading, blocks, measure, intervals. Penalties (all: 1 to 100; RSIs: 0.01 to 10) are chosen on 2019 and 2020 by the sum; for the even part alone by itself.

## Rules (98.3%, both moves)

- **W1:** odd part and all 554 even columns with fitted weights - odd part, since 2021, lower bound above zero.
- **W2:** the same with the 28 products of RSIs.
- **W3:** the even part alone is better than a coin since 2021, lower bound of AUC - 0.5 above zero.
- Beside, 95%: the same on the 23 Binance blocks.

## How it will be read

- W1 or W2 holds: real prices do hold such a part, and a network that cannot find products leaves it; its size says how much.
- W1 and W2 fail: "not found", together with the smallest made-up rule that this design does find. Never "there is none".

## Expected

W3 holds. W1 between 0 and +0.001: if the two parts are independent, 0.5081 beside 0.5522 is worth +0.0006. W2 not shown. Known: everything in `REPORT.md`.
