# REPORT: fold_corr_s1, neighbouring folds do correlate, and from three blocks apart common training days are not why

Stage 1, CPU, 2 seconds, stored scores of 261 consecutive Bitstamp blocks (2018-03 to 2025-07-20). SPEC and `run.py` were committed (04352244, 13:35) before any correlation was computed; `extra.py` was
written after the verdicts and decides nothing. **Checked twice, every number agrees:** by the lead of the other session (13:43, own code from the stored scores) and by an independent check (`qa-deep`, 14:12).
Both found sentences that went further than the numbers. They are corrected here and listed under "Corrections".

## Answer

1. **Three to eight blocks apart, common training minutes add no more than about +0.08 to the correlation:** +0.010 [-0.057, +0.075] for models that share 77 to 92% of their training minutes, against the same models on
   the same days that share none. D-090's proxy would say +0.85. **Next to each other this is open:** there every pair of models shares minutes, and the 365-day windows (97% common) correlate more than the short
   ones (50 to 66%) by +0.093 [+0.012, +0.219]. The lead found this contrast after the numbers were known, so it is a hint. It would explain about 0.1 of the neighbours' correlation of those windows.
2. **The t interval over neighbouring folds is too narrow.** Over five neighbouring blocks the 95% interval contains the mean of all 7.4 years in 84% of the cases, over nine in 79%, over fourteen in 74%. More
   neighbouring folds make it worse. **One reason is certain: the effects themselves change over months and years.** Windows of at most 30 days share no training minute three blocks apart, and they correlate there
   all the same (+0.044 [+0.008, +0.072]); their intervals over folds a month apart cover 88, 85 and 83%.
3. **Folds spread over the years keep the promise:** 93% with a year between them, 90% with four months.
4. **The sign is safe when the effect is large against its spread; the size is not.** A clear result over five neighbouring folds (interval without zero) has the sign of all the other blocks in 91 to 100% of the cases
   for ten of the eleven pairs, and in 23 of 30 (77%) for the pair with the weakest effect (`size: har, 365 - 20.8 days`). Folds a year apart do not repair a weak effect: the two weakest pairs gave only 8 and 2 clear results
   there, 5 and 1 of them with the right sign.

## The rules

| | rule | measured | verdict |
|---|---|---|---|
| R1 | 365-day minus short windows, distances 3 to 8, upper bound below +0.30 | +0.010 [-0.057, +0.075] | **holds** |
| R2 | correlation of neighbours with 66 % common minutes, four pairs, upper bound below +0.33 | +0.315 [+0.166, +0.401] | **fails** |
| R3 | coverage of five neighbours at least 90 %, twelve pairs | 82 % [79, 86] | **fails** |

**R2 fails because of one of its four pairs,** which is no difference between two models but the direction skill itself (AUC - 0.5): it correlates 0.74 with its neighbour and still 0.29 with the block a year away,
because the skill faded from 0.59 to 0.52 over the years. The other three give +0.17 [+0.03, +0.24]. R3 fails with that pair (82%) and without it (85% on the SPEC's 52 separate groups, 84% on all 257).

## Correlation between blocks (mean of the eleven differences between two models)

| places apart (10.3 days each) | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 18 | 24 | 36 |
|---|---|---|---|---|---|---|---|---|---|---|
| correlation | +0.22 | +0.14 | +0.08 | +0.09 | +0.06 | +0.07 | +0.07 | +0.00 | +0.04 | +0.01 |

Neighbours: +0.220 [+0.136, +0.268]. Distances 3 to 8: +0.067 [+0.031, +0.100]. Single pairs lie between +0.02 and +0.37 for neighbours (`out/report.txt`).

## How far apart must folds lie? (`extra.py`; coverage of the mean of all years, eleven pairs; in brackets the common correlation that would give the same coverage)

| blocks between folds | 5 folds | 9 folds | 14 folds |
|---|---|---|---|
| neighbours | 84 % (0.24) | 79 % (0.17) | 74 % (0.15) |
| 3, a month (funnel_night_v1's stage 3) | 88 % (0.16) | 84 % (0.12) | 81 % (0.09) |
| 6, two months | 89 % (0.15) | 86 % (0.10) | 86 % (0.06) |
| 12, four months | 90 % (0.12) | 90 % (0.06) | 91 % (0.03) |
| 36, a year | 93 % (0.04) | | |

Against the mean of the year around them, neighbouring folds hold 90 to 95% (five, nine and fourteen). So such an interval speaks for its own year. One pair (`refit` - `layout` in size) holds only 68 to 82% everywhere: a
few wild blocks carry its effect, and no spacing repairs that.

## What follows

- **For the lead, D-090's label (NT-524).** The share of common training bars is the wrong yardstick: at distances 3 to 8 it says +0.85 where the measured share of the training days is at most about +0.08. **This study gives
  no ready line to put in its place.** The first version proposed one (0.25 for neighbouring folds, 0.15 for folds one to six months apart) and a table of old verdicts judged by it. Both are withdrawn, for three reasons:
  - the correlation that would give the same coverage depends on the number of folds (0.24, 0.17 and 0.15 for 5, 9 and 14 neighbours), so a verdict must be compared with the value at its own number of folds and its own
    spacing;
  - it depends on what the interval should hold. The numbers in brackets are for the mean of all 7.4 years. Against the year around the folds the interval is nearly as good as it says;
  - the pairs here are linear models without a seed. The networks of `loss_prune_v1` and `capacity_v1` had a spread between seeds as large as the one between blocks (0.025 and 0.023, D-070) and shared one seed over all
    folds. That second source of correlation is not in this study, so "`ece0` is not fragile" cannot rest on it.
- **For every new SPEC:** folds spread over the years, at least four months apart where the history allows it. A verdict over one stretch should name that stretch and claim no size for other years.
- **For question B:** the Binance file covers one year, so every size measured on it holds for that year. Binance minutes from 2017 on would allow folds a year apart. That is one more reason for option (c).
- **For tonight's own results:** on the 261 Bitstamp blocks the intervals resampled runs of 6 blocks. With runs of 36 (a year) every one of them still excludes zero (`all` - `har` +0.0021 [+0.0015, +0.0027], `refit` - `layout`
  +0.0056 [+0.0043, +0.0061]). The Binance results (9 to 23 blocks of one year) speak for that year.

## Limits

- R1 compares windows at distances 3 to 8 only. What shared minutes do between direct neighbours is not settled (answer 1). The table of distances does not depend on it: coverage counts every source of
  correlation at once.
- Linear models and trees on Bitstamp. They have no seed; for networks a reused seed is a second source of correlation (D-090), which this study cannot see.
- "The truth" is the mean over 7.4 years. A project that only wants to know about the next months needs less than that; against the year around them, neighbouring folds do well.
- The eleven pairs are related (they share models and days), so their average has less information than eleven independent pairs. `extra.py` counts overlapping groups.
- The +0.85 of the share is the mean share of common minutes at distances 3 to 8 for the 365-day windows.

## Corrections

- 13:55, after the lead's recomputation: answer 1 said that common training days are not the reason. That holds from three blocks apart; for direct neighbours it is open.
- 14:30, after the independent check: answer 1 gives the upper limit instead of "nothing"; answer 4 gives the sign pair by pair instead of the mean of 96%, which hid the weakest pair; the proposed line for D-090's label and
  its table of old verdicts are withdrawn.

## Expectation and result

The SPEC expected R1 (so it is) and R2 at about +0.10 (it came out at +0.32, +0.17 without the skill itself). It left R3 open.

## Files

`SPEC.md`, `run.py`, `extra.py`, `out/report.{json,txt}`, `out/extra.{json,txt}`. Input: `freshness_s1/out/blocks.json`, `har_plus_s1/out/bitstamp.json`.
