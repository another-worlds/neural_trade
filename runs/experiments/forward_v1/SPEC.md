# SPEC: forward_v1, the direction formula and the crash rule on days that nobody has seen

Funnel stage 3 for the direction formula of the night (NT-520), and the forward count of the crash rule (NT-455). CPU, about two minutes a run. **The commit that adds this file and `forward.py` is the registration.** The project's Binance file ends on 2026-10-12 at
23:59 UTC. No later minute has been loaded by the session that wrote this, and none was needed to write it.

**Amended on 2026-12-23 at 18:54, before any new minute was loaded or existed in this project:** the rules read the AUC over far pairs instead of the usual one. The candidates, the blocks, the looks and the levels are unchanged. The reason: on 160 invented markets without any signal the usual AUC gave the formula a lead of +0.0029 over the network's start
(standard error 0.0004) and of +0.0009 (0.0002) over RSI 30, because pairs of near minutes flatter a score that bets on a reversal, the more the further it looks back ([`auc_fair_s1`](../auc_fair_s1/REPORT.md)). With the far pairs the two leads are +0.0006 (0.0004) and -0.0003 (0.0002) there. The usual AUC is printed beside them and decides nothing.

**Amended again on 2026-12-23 at 19:31, after the independent check (`qa-deep`, 19:12: rules, chances and controls recomputed) and still before any new minute. No rule, candidate, block, look or level changes.** The script now refuses more, before any score is computed:

- a file that is not whole: a hole of more than ten hours, or more than 5% of the minutes missing in a block or in the thirty days its start learns from. If the exchange itself stood still for longer, the refusal stays until an amendment says how the hole is treated; no score has been shown by then;
- a minute given twice with different numbers;
- a later file that changes the minutes of an earlier look, or no longer reaches it. The script keeps a fingerprint (sha256) of the minutes that each look was given, and of itself.

Beside a rule that holds it prints the break-even correlation of D-090, and beside D1 whether the lead is larger than what training ever added to the network's start. Four sentences below are corrected and marked.

## Why now

Every block of both price files has been scored many times in the night of 2026-12-23, so nothing on them can confirm the night's leads. Only days that come after the file can. The rules have to stand before those days are downloaded. The download itself is the owner's decision (question B, D-050); after a yes it takes one command:
`python forward.py verdict NEW.csv`.

## The candidates, frozen

- **The formula** (`direction_formula_s1/direction_formula.py`, not changed since): 29 signed inputs and their products with 14 inputs of the state, ridge, on the sign of the move over 15 minutes that starts one minute after the call. It learns from every tenth minute of both files and of the new days, up to one day before the block; a minute's weight halves every 365 days;
  trained again for every block.
- **The network's start:** the logistic on eight numbers (price changes over 1 to 59 minutes and the volatility) from which the default network's direction starts, trained on the network's own thirty days before each block. It stands in for the network, whose direction differs from it by +0.0001 AUC [-0.0015, +0.0018] on the 38 blocks where both were measured. *Corrected:* so D1 says "better than the network itself" only where its lower bounds lie above +0.0018; the script says whether they do.
- **RSI 30** read against its direction. No training.
- **The crash rule** (`tail_reversal_s1`, the rule chosen on all data to 2025-07-20): when the fall of the last four hours is among the largest 0.1% of all four-hour moves of the 180 days before, buy at the next minute's open and sell four hours later at the open. Purchases only, one position at a time.

`forward.py` checks that the formula's file, its scales and the old prices are the ones of today (sha256).

## Data and measure

- **New days:** Binance BTC/USDT minutes from 2026-10-13 00:00 UTC. The file must also hold the whole of 2026-10-12 with the prices of the old file; that proves the source and the clock. The old file was made from Binance's public archives by `nt_tactical/runs/tactical/fwdtest/download.py`. Missing minutes are filled with the last price, as everywhere in the project, and counted.
- **Blocks:** 14,851 minutes (10.3 days) each, one after the other from the first new minute. The tenth ends on 2027-01-24, the twentieth on 2027-05-07.
- **AUC over far pairs,** on moves beyond 5 bps, mean of 10, 15 and 20 minutes, for today's move (from the last price of the minute) and for the move that starts one minute later. A block is cut into ten equal parts; a rise is compared only with the falls that have at least two whole parts (2,971 minutes) between them and it. Intervals: t over the blocks.

## Rules

| | when | holds when | chance to hold if the lead is what the night measured |
|---|---|---|---|
| **D1** the formula is better than the network's start | once, on the first 10 blocks | 95% interval above zero, both moves | 0.76 (half as large: 0.26) |
| **D2** by an amount worth having | once, on the first 20 blocks, only if D1 held | 97.5% interval from +0.005 up, both moves | 0.63 |
| **D3** the formula is better than RSI 30 | the same | 97.5% interval above zero, both moves | 0.64 |
| **C1** the crash rule pays | once, at 78 purchases | mean gain after 10 bps a side, 95% interval above zero | 0.8 if a purchase earns +141 bps, see below |

- **Nobody looks before.** Below ten blocks the script says how many there are and when the tenth is due, and computes no score. The looks always use the first ten and the first twenty blocks, so running it again changes nothing.
- **C1 is a count, not a plan.** *Corrected:* the frozen rule made 76 purchases from 2017 to July 2025, by year 12, 8, 7, 10, 19, 6, 2, 8 and 4. At the pace since 2022, about six a year, 78 take some thirteen years. It is here because counting is free once the days are loaded.

## Known before

- On the 23 Binance blocks, far pairs: formula - start +0.0174 [+0.0098, +0.0249], 21 of 23; formula - RSI 30 +0.0078 [+0.0037, +0.0119], 18 of 23 (all pairs: +0.0179 and +0.0080). On the 160 Bitstamp blocks since 2021: +0.0160 and +0.0078. The formula's form was chosen partly on these blocks, so the true lead is probably smaller.
- The chances in the table take the mean and the spread of these 23 blocks. With those of the 160 blocks since 2021 they are 0.82, 0.70 and 0.73.
- **Fresher days are part of the lead** (*added*, `fresh.py`): the start learns from thirty days that end 42 days before the block, the formula from all minutes up to one day before it. With 30 days that end one day before, the start loses by +0.0163 [+0.0092, +0.0234] instead of +0.0174, with 85 such days by +0.0143 [+0.0071, +0.0215]. So about a fifth of the lead is the training days, not the formula.
- **The crash rule** (*corrected:* this list had the number of another rule). The frozen one, chosen with hindsight, made +262 bps after costs on its 76 purchases (standard deviation 407). The version that chose its settings afresh every year made +141 bps [+44, +250] on 78 purchases in 6.5 years, and the chance 0.8 belongs to that mean. Fills are counted at the next open; at the worst prices of both minutes that version, short sales included, earned about half (+66 bps of +124).
  The +0.3 bps on 7 trades of the Binance year are that version's too, with limits from 60 days. The frozen rule bought once on the days of that year that may be scored, which says nothing.
- **What the blocks share** (D-090): neighbouring blocks train the start on thirty days of which about twenty are common, and the formula on nearly the same history. `fold_corr_s1` found that common days add little, but that effects drift: an interval over nine neighbours holds the mean of all years in 79% of the cases. So a verdict here speaks for these
  103 or 206 days; its sign is safer than its size.

## What it would mean

- **D1 holds:** the first confirmation on unseen days that the direction part should be given this formula or its inputs (NT-520). Changing the default still needs the network with the formula in it on the same days, by D-070 (three trainings per block, or fifteen blocks with one).
- **D1 does not hold:** the formula stays a lead and these ten blocks are spent for it. If the interval lies below zero, it is refuted.
- **D1 holds and D3 does not:** take RSI 30, which needs no training.
- **Nothing here is about money.** The surest 5% of the formula's calls earn 1.2 to 2.4 bps, a round trip costs 20.
- **Not in this file:** HAR in the place of the variance head. It needs the network's own cells on the new days and about 31 blocks for the rule that `other_years_s3` missed.

## Tested before the registration

- `python forward.py rehearse`: the same code on the 23 known blocks and, for the crash rule, on Bitstamp. It has to give the stored AUCs, both kinds, within 0.00005 and the same purchases (`out/rehearsal.json`). Run again after both amendments; the second one changed no digit.
- `python forward.py fake`: invented prices with a coin for every direction and half an hour missing, from the file to the verdict; since the second amendment one file that grows from 75 to 105 and 210 days, so that both looks and the comparison between them are run. Run again after both amendments.
- `python forward.py guards` (second amendment): files that are wrong in one thing each: the clock an hour off, prices of another market, the last old day or a whole day not loaded, half of the minutes missing, a minute given twice with another price, a changed price between two looks, a shorter file. All are refused, a whole file is read. The looks are tried on made-up blocks with a true lead and agree with scipy's intervals.
- The chances in the table again, by an own simulation (`chances.py`, 60,000 draws, D2 and D3 only where D1 held): 0.76, 0.63 and 0.64 with the 23 blocks, 0.82, 0.70 and 0.73 with the 160; with the blocks themselves drawn again 0.76, 0.65 and 0.68, and 0.83, 0.72 and 0.74.
- **160 invented markets of 206 days** (real sizes of the minutes, a coin for every direction; the formula trained once, at the first new minute). Mean AUC minus 0.5 over far pairs, standard error 0.0003: the formula -0.0002, RSI 30 +0.0001, the network's start -0.0008; over all pairs +0.0025, +0.0016 and -0.0004.
  By luck D1's interval lay above zero in 3 of the 160 (4 are expected), D3's in 1 (2 are expected; over all pairs it was 6).
