# SPEC: stored_audit_s1, do the project's own direction findings on the Bitstamp file stand without the jump of the last price? (stage 1, CPU)

Written 2026-12-23, 13:17, before any score of this study on the later move.

## Why

`delay_s1` and `bounce_audit_s1` found that on old Bitstamp minutes a part of every direction score is the jump from the last trade of the minute to the next one. Nobody can take it. The night's own
findings have been checked for it. The project's older ones on the same file have not, and one of them (NT-315, the gain of three seeds) is the reason for the study NT-514.

## What is computed

Stored forecasts only; no network is trained.

| cells | folds | days scored | forecasts per fold |
|---|---|---|---|
| `capacity_v1` control seed 0, `acc_recheck_seeds` control seeds 1 and 2 | -96 to -92 | 2023-01-13 to 2023-03-15 | three seeds of the default network of that time |
| `capacity_v1` `gru_small`, `linear_indicators`, seed 0 | -96 to -92 | the same | one each |
| `loss_prune_v1` `control`, `ece0` (fold -39: the re-run of D-057), `ece0_vol0`, seed 0 | -39 to -35 | 2023-12-08 to 2024-03-02 | three trainings of one network, two of them with a loss term off |

Each forecast is scored twice with the project's rule (a move counts when it is beyond 5 bps; AUC of the raw P(up)): on today's move, close[t] to close[t+h], and on the later one, close[t+1] to
close[t+1+h] (`delay_s1`). The baseline `logreg_lags` (seven trailing returns and the window's volatility) is fitted again on each fold's training block, on today's move and on the later one.

`tt` = trained and scored on today's move, `tl` = trained on today's, scored on the later one, `ll` = both on the later one (only the baseline can be refitted).

## Rules (h1, 15 minutes; the unit is the fold; t interval at 95 %)

| | finding | folds | on the later move it stands when |
|---|---|---|---|
| C1 | three seeds averaged in logits beat the mean seed: +0.0161 [+0.0064, +0.0258] (NT-315, `REPORT_seeds.txt` R3) | 5 | lower bound above 0 and mean at least +0.008; "shrinks" when only the bound holds |
| C2 | the simple logistic beats the network (0.5523 against 0.5231 on five folds, no test then): `logreg_lags` minus the mean of the fold's three trainings, both `tl` | 10 | lower bound above 0 |
| C3 | the network has direction skill: the mean of the fold's three trainings minus 0.5, `tl` | 10 | lower bound above 0 |

Otherwise the finding is "no longer shown". That is not "shown to be false": five or ten folds cannot show that.

**Shown beside, no rule:** the same at 10 and 20 minutes and as the mean of the three; control against `gru_small` (+0.0121 [+0.0001, +0.0241]) and `linear_indicators` (+0.0262 [-0.0027, +0.0551]);
the logistic `ll`; the ensemble against the logistic; C1's break-even correlation (D-090).

**What the folds share (D-090):** the training blocks of folds -96 to -92 are nested (mean share of common bars 0.69), those of -39 to -35 too (0.59). The two groups share nothing. The seeds are shared
within a group.

**Expected (written before the scores):** C2 loses most, because the baseline's first feature is the last minute's return. C1 stands and gets smaller. C3 gets smaller; it may no longer be shown.

## Checks before the scores are read

- the close and the move at every anchor equal the stored ones;
- `tt` of every network cell and of the refitted baseline against the AUC in the cell's `result.json`: equal to 1e-9 (the baseline: 1e-6, a refit);
- C1's stored interval comes out again.

## What follows

- C1 stands: NT-514 keeps its reason; its SPEC scores the later move, or runs on Binance data. C1 no longer shown: NT-514 loses its evidence, and the peer session hears of it.
- C2 and C3 change the sentence "the network is level with the simple models" only for Bitstamp. On Binance there is no such jump (`delay_s1`).
- No verdict of `capacity_v1` or `loss_prune_v1` changes: they were judged by their own rules.
