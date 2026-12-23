# har_plus_s1: can the simple formula for the size of moves be made better? (2026-12-23)

Stage 1, CPU. SPEC and scripts were committed (fec56c75, 12:10) before any score. `python report.py` (its output: `out/report.txt`); `why.py` and `no_weekend.py` were written after the
tests were read and are marked so below. The served formula reproduces the stored HAR scores of the 23 Binance blocks to 4e-14.

## Answer

1. **Yes, by a little, on the long history.** The high and the low, the volume and the sign of the last moves, fitted on the same three weeks, give +0.0021 CRPSS [+0.0018, +0.0025] at 15
   minutes over 261 Bitstamp blocks, above zero in 229 of them and in every year. H1 passes, just over the +0.002 it asked for.
2. **On Binance it is not shown:** +0.0006 [-0.0007, +0.0020] on 23 blocks. H4 fails. Two blocks undo the gain of eighteen others, and one column is to blame (below).
3. **More days help less than asked:** a year in the place of three weeks +0.0007 [+0.0004, +0.0011], trees in the place of a straight line +0.0004 [+0.0001, +0.0007]. H2 and H3 fail their
   +0.002, though both gains are above zero.
4. **A lead, shown without a rule:** the trees that learned on **Bitstamp's** last year, with nothing but one scale from Binance, forecast the size on **Binance** better than everything else this
   night: +0.0019 [+0.0011, +0.0027] over HAR (21 of 23 blocks), +0.0014 [+0.0009, +0.0019] over the deep size networks (22 of 23), +0.0094 [+0.0075, +0.0113] over the default network
   with one scale (23 of 23). They train in 4 seconds on one slow processor core. They are the best of nine arms, picked after all were seen: corrected for nine tries, the interval over HAR is
   [+0.0007, +0.0031]. And one fit serves all 23 blocks.

All of this is small beside the first step: HAR alone is +0.0075 over the default network.

## Tests

| | difference at 15 minutes | data | result | asked | |
|---|---|---|---|---|---|
| H1 | `all` - `har` | 261 Bitstamp blocks | +0.0021 [+0.0018, +0.0025], up in 229 | +0.002, above 0 | **passes** |
| H2 | `all_year` - `all` | the same | +0.0007 [+0.0004, +0.0011], up in 148 | the same | fails |
| H3 | `trees_year` - `all_year` | the same | +0.0004 [+0.0001, +0.0007], up in 197 | the same | fails |
| H4 | `all` - `har` | 23 Binance blocks | +0.0006 [-0.0007, +0.0020], up in 18 | the same | fails |

| arm | Bitstamp CRPSS | against `har` | Binance CRPSS | against `har` |
|---|---|---|---|---|
| `served` (the project's) | 0.0772 | -0.0002 [-0.0004, +0.0000] | 0.0956 | -0.0002 [-0.0004, +0.0001] |
| `har` | 0.0774 | | 0.0958 | |
| `short` | 0.0777 | +0.0002 [+0.0001, +0.0003] | 0.0956 | -0.0002 [-0.0014, +0.0010] |
| `range` | 0.0784 | +0.0009 [+0.0008, +0.0011] | 0.0966 | +0.0009 [-0.0001, +0.0018] |
| `volume` | 0.0780 | +0.0005 [+0.0004, +0.0007] | 0.0950 | -0.0007 [-0.0030, +0.0015] |
| `sign` | 0.0793 | +0.0018 [+0.0015, +0.0022] | 0.0958 | +0.0001 [-0.0010, +0.0012] |
| `all` | 0.0796 | +0.0021 [+0.0018, +0.0025] | 0.0964 | +0.0006 [-0.0007, +0.0020] |
| `har_year` | 0.0783 | +0.0008 [+0.0005, +0.0012] | 0.0958 | +0.0000 [-0.0005, +0.0006] |
| `all_year` | 0.0803 | +0.0028 [+0.0023, +0.0034] | 0.0970 | +0.0012 [+0.0005, +0.0019] |
| `trees_year` | 0.0807 | +0.0033 [+0.0028, +0.0039] | 0.0977 | +0.0019 [+0.0011, +0.0027] |

- **The gain gets smaller:** `all` - `har` was +0.003 in 2018 to 2020 and +0.001 to +0.002 since 2021 (2025: +0.0008).
- **10 and 20 minutes** look the same (`out/report.txt`).
- **No column mends the tails:** a Gaussian "99%" interval holds 96.1 to 96.5% under every arm. That is a matter of the shape (`shape_s1`, NT-457).
- The floors of the served formula cost nothing worth a change (-0.0002).

## One column undid the gain on Binance (written after the tests were read)

`why.py`: the losses sit in two blocks, `G-9` (2026-01-28 to 02-07, a fall of 14% in a day) and `G-5` (2026-05-31 to 06-11), each after three calm weeks. Taking away the **weekend** column alone
turns `short` from -0.0114 and -0.0055 to +0.0002 in both. Three weeks hold three weekends: the column learns "calm because weekend" and takes the weight that belongs to the last day's variance
(on average 0.05 with it, 0.10 without; in `G-9` even -0.06). When the market wakes up, the forecast stays asleep, on weekdays too.

`no_weekend.py`, every three-week arm again without that column:

| | Binance, against `har` | Bitstamp, against `har` |
|---|---|---|
| `range` | +0.0013 [+0.0009, +0.0017], up in 21 of 23 | +0.0010 [+0.0008, +0.0011] |
| `volume` | -0.0001 [-0.0011, +0.0008], 19 | +0.0006 [+0.0004, +0.0007] |
| `sign` | +0.0006 [+0.0003, +0.0010], 18 | +0.0019 [+0.0016, +0.0022] |
| `all` | +0.0011 [+0.0006, +0.0016], 20 | +0.0021 [+0.0018, +0.0025] |

So on Binance the gain is there and is about +0.001. This arm was built after seeing the failure on the same blocks, so it is a lead and changes no verdict.

## What it means for the project

- **Keep the served HAR** (`VARIANCE_CALIBRATION: har`, NT-438). No Gaussian forecast built tonight from the same bars is more than about 0.002 ahead of it.
- **If the last 0.002 is wanted,** take the high-low variances and the signed moves, no volume, no weekend, for a formula fitted on the calibration block; or the trees fitted on a year of old
  minutes from another exchange and scaled on the calibration block. Either one needs a test on blocks nobody has used (question B). The shape of the tails comes first: it decides whether a "99%"
  interval is one, and no column here touches it.
- **A rule worth keeping:** a yes-or-no column that is on for three stretches of the calibration block (a weekend, a holiday, a listing) is not an input for a three-week fit.

## Limits

- Every block here has been scored before for HAR and for networks. The four tests were fixed in advance, the choice of the columns and the settings of the trees were not tuned, but nothing here is
  a confirmation.
- The interval on Bitstamp allows for dependence between neighbouring blocks (runs of 6), not for the four tests.
- **What the Binance blocks share (D-090):** no scored minute; 37 of their 253 pairs share calibration minutes (4% on average, 51% at most). The `_year` arms rest on one fit each (Bitstamp's last
  365 days), the same for all 23 blocks. The trees' lead over HAR holds up to a common correlation of 0.17, their lead over the default network up to 0.50; `all` without the weekend column over HAR
  up to 0.16.
- The size says nothing about direction, and `size_money_s1` found no profit in it.

## Independent check

`qa-deep`, sixth round of the night, 12:41 to 12:46: in the code, the scale comes from the calibration moves only, the training year ends before every scored block, and no block touches the
protected days. H1 to H4 were not fitted again, and `why.py` and `no_weekend.py` were not checked. The correction of the trees' interval for nine tries is the check's.
