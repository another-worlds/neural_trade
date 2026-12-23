# SPEC: forward_v1, the direction formula and the crash rule on days that nobody has seen

Funnel stage 3 for the direction formula of the night (NT-520), and the forward count of the crash rule (NT-455). CPU, about two minutes a run. **The commit that adds this file and `forward.py` is the registration.** The project's Binance file ends on 2026-10-12 at
23:59 UTC. No later minute has been loaded by the session that wrote this, and none was needed to write it.

## Why now

Every block of both price files has been scored many times in the night of 2026-12-23, so nothing on them can confirm the night's leads. Only days that come after the file can. The rules have to stand before those days are downloaded. The download itself is the owner's decision (question B, D-050); after a yes it takes one command:
`python forward.py verdict NEW.csv`.

## The candidates, frozen

- **The formula** (`direction_formula_s1/direction_formula.py`, not changed since): 29 signed inputs and their products with 14 inputs of the state, ridge, on the sign of the move over 15 minutes that starts one minute after the call. It learns from every tenth minute of both files and of the new days, up to one day before the block; a minute's weight halves every 365 days;
  trained again for every block.
- **The network's start:** the logistic on eight numbers (price changes over 1 to 59 minutes and the volatility) from which the default network's direction starts, trained on the network's own thirty days before each block. It stands in for the network, whose direction differs from it by +0.0001 AUC [-0.0015, +0.0018] on the 38 blocks where both were measured.
- **RSI 30** read against its direction. No training.
- **The crash rule** (`tail_reversal_s1`, the rule chosen on all data to 2025-07-20): when the fall of the last four hours is among the largest 0.1% of all four-hour moves of the 180 days before, buy at the next minute's open and sell four hours later at the open. Purchases only, one position at a time.

`forward.py` checks that the formula's file, its scales and the old prices are the ones of today (sha256).

## Data and measure

- **New days:** Binance BTC/USDT minutes from 2026-10-13 00:00 UTC. The file must also hold the whole of 2026-10-12 with the prices of the old file; that proves the source and the clock. The old file was made from Binance's public archives by `nt_tactical/runs/tactical/fwdtest/download.py`. Missing minutes are filled with the last price, as everywhere in the project, and counted.
- **Blocks:** 14,851 minutes (10.3 days) each, one after the other from the first new minute. The tenth ends on 2027-01-24, the twentieth on 2027-05-07.
- **AUC** on moves beyond 5 bps, mean of 10, 15 and 20 minutes, for today's move (from the last price of the minute) and for the move that starts one minute later. Intervals: t over the blocks.

## Rules

| | when | holds when | chance to hold if the lead is what the night measured |
|---|---|---|---|
| **D1** the formula is better than the network's start | once, on the first 10 blocks | 95% interval above zero, both moves | 0.83 (half as large: 0.30) |
| **D2** by an amount worth having | once, on the first 20 blocks, only if D1 held | 97.5% interval from +0.005 up, both moves | 0.73 |
| **D3** the formula is better than RSI 30 | the same | 97.5% interval above zero, both moves | 0.72 |
| **C1** the crash rule pays | once, at 78 purchases | mean gain after 10 bps a side, 95% interval above zero | 0.8, but see below |

- **Nobody looks before.** Below ten blocks the script says how many there are and when the tenth is due, and computes no score. The looks always use the first ten and the first twenty blocks, so running it again changes nothing.
- **C1 is a count, not a plan.** 78 purchases took 6.5 years. Since 2022 there have been about six a year, so the answer may take thirteen. It is here because counting is free once the days are loaded.

## Known before

- On the 23 Binance blocks: formula - start +0.0179 [+0.0107, +0.0251], 21 of 23; formula - RSI 30 +0.0080 [+0.0040, +0.0121], 18 of 23. On the 160 Bitstamp blocks since 2021: +0.0159 and +0.0075. The formula's form was chosen partly on these blocks, so the true lead is probably smaller.
- The crash rule made +0.3 bps on its 7 purchases of the Binance year.
- **What the blocks share** (D-090): neighbouring blocks train the start on thirty days of which about twenty are common, and the formula on nearly the same history. `fold_corr_s1` found that common days add little, but that effects drift: an interval over nine neighbours holds the mean of all years in 79% of the cases. So a verdict here speaks for these
  103 or 206 days; its sign is safer than its size.

## What it would mean

- **D1 holds:** the first confirmation on unseen days that the direction part should be given this formula or its inputs (NT-520). Changing the default still needs the network with the formula in it on the same days, by D-070 (three trainings per block, or fifteen blocks with one).
- **D1 does not hold:** the formula stays a lead and these ten blocks are spent for it. If the interval lies below zero, it is refuted.
- **D1 holds and D3 does not:** take RSI 30, which needs no training.
- **Nothing here is about money.** The surest 5% of the formula's calls earn 1.2 to 2.4 bps, a round trip costs 20.
- **Not in this file:** HAR in the place of the variance head. It needs the network's own cells on the new days and about 31 blocks for the rule that `other_years_s3` missed.

## Tested before the registration

- `python forward.py rehearse`: the same code on the 23 known blocks and, for the crash rule, on Bitstamp. It has to give the stored AUCs within 0.00005 and the same purchases (`out/rehearsal.json`).
- `python forward.py fake`: 75 and 210 days of invented prices with a coin for every direction and half an hour missing, from the file to the verdict.
