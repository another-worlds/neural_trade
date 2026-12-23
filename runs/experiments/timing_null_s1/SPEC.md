# SPEC: timing_null_s1, do the slow strategies choose their moments better than chance? (stage 1, CPU)

Written 2026-12-23, 08:55, before any score of this study.

## Why

D-084 asks every trading result for a comparison with random entries at the same frequency. `tail_reversal_s1` has one. `slow_money_s1` and `policynet_s1` compare with buying and
holding and with rules drawn at random from the same list, but never with random **moments**. A strategy that holds bitcoin 39% of the time earns something in a rising market
whatever its moments are. This study asks what the choice of moments adds.

## Method

- **Positions as stored:** 15-minute bars, 2019-01-01 to 2025-07-20, shares of the capital between 0 and 1. The manual search from `slow_money_s1/out_rules_pos.npz`, the networks from
  `policynet_s1/followup.py`. Every position was chosen or trained on earlier years only.
- **The null:** the whole series of positions is moved against the market by a number of days, round the end of the period. That keeps the exposure, the turnover, the holding times
  and the costs, and breaks only the link between the position and the next price move. Every shift from 90 days to the length of the period minus 90 days is used, about 2,200.
- **The account:** `engine.pnl`, 10 bps per side. The score is the Sharpe ratio of daily net returns, as in both studies.
- **p** = (1 + shifts at least as good as the real series) / (1 + shifts).

## Tests

| | series | passes when |
|---|---|---|
| N1 | the manual search, best 5 rules a year | p < 0.025 |
| N2 | the network trained on its own profit with products and textbook periods (`prodf`, the best of five networks) | p < 0.025 |

Two tests, 0.025 each.

**Shown beside:** the other arms of both studies; the largest drawdown against the same shifts; the part of the return a year that comes from the moments (the covariance of position and
return); the same since 2022.

## How to read it

- A pass says that the moments are better than random moments with the same habits. It does not say that the strategy beats buying and holding (`slow_money_s1`: not shown).
- A fail says that the profit can be explained by being in a rising market part of the time.
- Neighbouring shifts give similar series, because positions last for days to weeks. The p value stays right on average, but it is coarser than 1 in 2,200.
- `prodf` was called the best of five after the same years were seen, so N2 is a check of a lead, not a confirmation.
