# policynet_s1: a network that learns its indicators on money (stage 1, CPU)

Written 02:46 on 2026-12-23, before any result on 2019-2025.

**Question.** Does a network trained directly on its own net profit, with indicator periods it learns, beat the manual search
under the yardstick of VISION: (a) the same network with the periods frozen at textbook values, and (b) classic rules whose
parameters a search picks?

**The network** (`policy.py`). Every hour it reads 17 indicators (distance to 5 moving averages, 3 RSI, 3 places in the range,
3 returns, 2 volatility ratios, the volatility level), and answers with a position between 0 and 1 (spot, no leverage, no
shorts). Training maximises the annual Sharpe ratio of its own net returns at 10 bps per side. Nothing is forecast in between.

**Arms**
- `learned`: all periods are trained (2.5 hours to 190 days).
- `frozen`: the same network with the starting periods, 1 to 100 days.
- `prod`: `learned` plus 4 learned products of indicators (combinations).

**Walk-forward.** Test years 2019 to 2025-07-20. A year's network sees only earlier hours (after 200 days of warm-up). For each
of three penalties (0.01, 0.05, 0.2), 8 networks, each on its own bootstrap of 60-day blocks, stopped by the Sharpe ratio on the
blocks it did not see; the penalty with the best mean unseen-block Sharpe ratio is used; the position is the mean of its 8
networks. The position moves only when the target is more than 0.15 away. Everything here was fixed before the run.

**Tests** (difference of annual Sharpe ratios of daily net returns, 95% block bootstrap, blocks of 20 days). A lead needs the
mean at the effect and the lower bound above 0.
- P1: `learned` - manual search, best 5 of 188 rules (`slow_money_s1`), effect +0.2.
- P2: `learned` - `frozen`, effect +0.1.
- P3: `prod` - `learned`, effect +0.1.
- Guard-rail: the largest drawdown at most 5 points deeper than the manual search's.

**Power.** Six and a half years give the difference of two related Sharpe ratios a standard error of about 0.2 to 0.3, so only
large differences can pass. An interval over zero is "not shown", not "no difference".

**Shown beside it:** yearly results, drawdowns, buy-and-hold, cost 0, the periods it learned, the crash overlay of
`tail_reversal_s1` on top.
