# REPORT: stored_audit_s1, the project's own direction findings on Bitstamp stand without the jump of the last price

Stage 1, CPU, 5 seconds, no training. **Checked independently at 13:26** (`qa-deep`), one sentence corrected, see the end. SPEC and scripts were committed (37cae44f, 13:16) before any score on the later move. `python run.py`, then
`python report.py` (its output: `out/report.txt`). "Without the jump": the move is counted from the close one minute later (`delay_s1`), not from the last trade of the minute, at which nobody can buy.

## Answer

1. **All three findings stand, almost unchanged.** Counting from one minute later costs 3 to 5% of the direction skill on these folds (January to March 2023, December 2023 to March 2024). That is no more than a
   minute's wait costs on Binance (5%, `delay_s1`), where there is no jump, so the jump itself is at most that. In 2018 to 2020 it was 38%. The yearly table of `delay_s1` had said so already (2023: 0.549 today,
   0.547 one minute later).
2. **Two of the three are fragile** in the sense of D-090: they hold only if the folds' differences are nearly independent, and the folds share training days and seeds.
3. **On these ten folds the simple logistic of trailing returns is better than the project's network of that time,** by +0.019 AUC at 15 minutes and +0.025 as the mean of the three horizons. That
   network still had the untrained random direction skip (NT-307); today's default does not (D-073).

## The rules (15 minutes, AUC, t interval over folds)

| | finding | folds | today's move | later move | left | verdict | holds up to a correlation of | mean share of common training bars |
|---|---|---|---|---|---|---|---|---|
| C1 | three seeds averaged in logits beat the mean seed (NT-315) | 5 | +0.0161 [+0.0063, +0.0259] | +0.0150 [+0.0047, +0.0252] | 93% | **stands** (asked: +0.008) | 0.18 | 0.69: fragile |
| C2 | the logistic beats the network | 10 | +0.0204 [+0.0091, +0.0317] | +0.0192 [+0.0082, +0.0302] | 94% | **stands** | 0.17 | 0.28: fragile |
| C3 | the network has direction skill (AUC - 0.5) | 10 | +0.0217 [+0.0157, +0.0277] | +0.0210 [+0.0151, +0.0269] | 97% | **stands** | 0.54 | 0.28 |

"The network" is the mean of a fold's three trainings: three seeds on folds -96 to -92, and on -39 to -35 one seed with three settings of two loss terms.

## Shown beside, no rule

| later move | 10 min | 15 min | 20 min | mean of the three |
|---|---|---|---|---|
| three seeds averaged - the mean seed | -0.0000 [-0.0082, +0.0082] | +0.0150 [+0.0047, +0.0252] | +0.0129 [+0.0048, +0.0210] | +0.0093 [+0.0032, +0.0154] |
| the logistic - the network | +0.0340 [+0.0176, +0.0503] | +0.0192 [+0.0082, +0.0302] | +0.0224 [+0.0128, +0.0319] | +0.0252 [+0.0139, +0.0364] |
| the network - 0.5 | +0.0028 [-0.0110, +0.0166] | +0.0210 [+0.0151, +0.0269] | +0.0169 [+0.0056, +0.0283] | +0.0136 [+0.0055, +0.0217] |
| the logistic - 0.5 | +0.0368 [+0.0246, +0.0489] | +0.0402 [+0.0253, +0.0552] | +0.0393 [+0.0233, +0.0553] | +0.0388 [+0.0246, +0.0529] |

- **At 10 minutes the network of that time shows no skill,** and averaging seeds does not help there either.
- **Three seeds averaged do not show a lead over the logistic, nor the reverse at 15 and 20 minutes:** the logistic is ahead by +0.0125 [-0.0048, +0.0297] at 15 minutes and +0.0399 [+0.0028, +0.0770]
  at 10.
- **The two groups of folds agree in sign.** Logistic - network at 15 minutes: +0.0274 [+0.0076, +0.0473] in early 2023, +0.0110 [-0.0019, +0.0238] in the winter of 2023/24.
- **The comparisons of `capacity_v1` do not move:** control - `gru_small` +0.0137 [-0.0004, +0.0278] (today's move +0.0121 [+0.0001, +0.0241]), control - `linear_indicators` +0.0249
  [-0.0036, +0.0534] (+0.0262 [-0.0027, +0.0551]). Its verdicts ("inconclusive" both) stay.
- **A logistic fitted on the later move** gains nothing here: 0.5400 against 0.5402.

## What follows

- **NT-514 keeps its reason.** Its SPEC may score either move on days after 2021; the difference is small. It should count on a fragile lead of about +0.015 at 15 minutes and none at 10.
- **NT-519 matters for 2017 to 2020, hardly for 2023 and later.** Counting from one minute later costs nothing, so the advice stays the same for every new study on that file.
- No verdict and no default changes. On Binance there is no such jump at all (`delay_s1`).

## My expectation was wrong

The SPEC expected C2 to lose most, because the logistic's first feature is the last minute's return, and C3 perhaps to fall. Neither happened. The jump was large in 2018 to 2020 and small in 2023.

## Deviations from the SPEC, all before a score on the later move was printed

1. The SPEC names the arrays of `delay_s1`. They keep UTC, while the stored runs count the rows of the original file, whose clock is five hours ahead of UTC in winter and four in summer (NT-308). One
   training block starts the day before the clocks change, so its rows did not match. `run.py` now reads the original file (rows of 2022-11-22 to 2024-03-02 only) and builds both moves from it.
2. The first run stopped at a wrong key in the stored files, and two more runs failed the checks for the reason above. `run.py` prints no score, only the differences from the stored files.
3. The stored AUC reads the calibrated P(up), this study the raw one, as NT-315 did. They differ by at most 0.000008.

## Checks

- After the repair: closes and moves equal to the stored ones, every network AUC and every AUC of the refitted logistic equal to the one in `result.json` to 1e-15 (40 forecasts, 10 baselines, three horizons).
- C1 on today's move is NT-315's number: +0.0161, its interval [+0.0064, +0.0258], here [+0.0063, +0.0259]. The last digit comes from the cut of extreme probabilities before the logit
  (NT-315 at 1e-7, here 1e-12): with 1e-7 the stored interval comes out to the digit. Any cut between 1e-3 and 1e-12 leaves the verdict (later move: +0.0147 to +0.0150, lower bound +0.0047 to +0.0050).
- `gru_small` on fold -93 has two directories; the one with a finished result is used. `ece0` on fold -39 is the re-run named in D-057.

## The independent check (13:26)

- **Reproduced** from the stored predictions with its own code: C1 to C3 on both moves, their intervals, the break-even correlations and the shares of common training bars. The SPEC was not changed after the scores.
- **Not refitted:** the logistic of C2. `run.py` refits it and hits every stored AUC to 1e-15.
- **Corrected:** the first version said "the jump is 3 to 5% of the skill". That is what one minute of waiting costs, with or without a jump.

## Files

`SPEC.md`, `run.py`, `report.py`, `out/scores.json`, `out/report.{json,txt}`.
