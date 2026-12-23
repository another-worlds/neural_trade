# SPEC: bounce_audit_s1, do the night's findings about direction on Bitstamp stand without the bounce? (stage 1, CPU)

Written 2026-12-23, 12:43, before any score of this study.

## Why

`delay_s1` found that on Bitstamp in 2018 to 2020 more than a third of the direction skill is the jump of the last price to the next trade, which nobody can take. Its metric, the AUC of the move from
close[t], is the metric of all my studies of tonight on that file. Three of their findings passed their rule, and one of them does not show on Binance, where there is no such jump:

| study | finding, today's metric | on Binance |
|---|---|---|
| `freshness_s1`, F1 | a refit on the days up to the block gains +0.0055 AUC [+0.0042, +0.0070] | not visible |
| `learned_fair_s1`, P2 | learned periods gain +0.0024 [+0.0005, +0.0042] over the textbook ones | not studied |
| `deep_history_s1`, S3 | the deep networks gain from a stop rule that lets them train longer | not studied |

**Hypothesis for F1:** the gain is, at least in part, a better forecast of the jump, whose size changes from month to month. Then it shrinks when the jump is out.

## What is computed

The **later move** runs from close[t+1] to close[t+1+h] (`delay_s1`, start `+1`; the arrays of `later_move_s2`). Three ways to pair a model with a score: `tt` trained and scored on today's move (must give
back the stored numbers), `tl` trained on today's and scored on the later one, `ll` trained and scored on the later one.

| part | models | pairs |
|---|---|---|
| `fresh` | the logistic of 19 indicators on the 261 blocks, arms `layout`, `refit`, `fresh` and the gaps of 10 to 365 days | tt, tl, ll |
| `periods` | the final logistic of every stored period set, 26 quarters; the periods stay those chosen on today's move | tt, tl, ll |
| `deep` | the stored forecasts of the walk-forward years 2020 to 2025-07, old and new stop rule | tt, tl |

## Rules (each with the interval of the study it comes from)

| | finding | stands when |
|---|---|---|
| A1 | F1: `refit` - `layout`, `ll` | mean at least +0.003, lower bound above 0 |
| A2 | P2: `multi` - `textbook`, `ll` | mean at least +0.002, lower bound above 0 |
| A3 | S3: deep networks, new stop rule - old one, `tl` | lower bound above 0 |

"Shrinks": the lower bound is above 0 and the mean below the rule's effect. "Falls": the interval holds zero.

**Shown beside, no rule:** the tests that failed (W1, W2, S1, S2, L1, L2, P1, P3) on the later move, in case one of them turns; the age curve; every result apart for 2018 to 2020 and from 2021 on; the
share of each effect that is left.

## Checks before the scores are read

`tt` against the stored AUC of every block, quarter and month: equal to 1e-9. The script prints only the largest difference.

## What follows

- A finding that stands keeps its sentence, with the honest number beside the old one in its REPORT and on the page.
- One that shrinks or falls gets a correction in its REPORT, in the JOURNAL and on the page, and the peer session hears of it, because D-092 cites `learned_fair_s1`.
- If A2 falls, a new search on the later move is a new study, not a repair of this one.
