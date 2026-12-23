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

## Addendum of 09:00: the test above raises false alarms, and a replacement (written after N1 and N2, before N3 and N4)

- **What came out:** N1 p 0.014 and N2 p 0.0005, so both pass as written.
- **Why that is not enough** (`size_check.py`): on 4,000 markets without any trend, a trend strategy with a volatility target passes this test at 0.025 in 7.8% of them, three times too
  often. A position that shrinks when the market is wild raises the Sharpe ratio of the real series against its shifts, and it needs no forecast of the direction for that. With the
  mean return in the place of the Sharpe ratio the same test passes in 1.6% of those markets at 0.025, and in 3.6% at 0.05: a little too rarely, which is the safe side.

| | series | null and score | passes when |
|---|---|---|---|
| N3 | the manual search, best 5 rules a year | the whole search, 188 rules and the yearly choice included, on 1,000 markets without a trend (`search_null.py`). Score: the return from the moments, i.e. the covariance of position and next return, a year | p < 0.025 |
| N4 | `prodf` | it cannot be trained again on other markets in the time left: the shifts of N2 with the mean return as the score (`run_mean.py`) | p < 0.025 |

**A market without a trend:** every day of the Bitstamp bars from 2017 on keeps its moves inside the day and its volatility; its direction is drawn at random around the mean return of
its period (2017 to 2018, and 2019 to 2025-07-20). So the market still rises on average and still has calm and wild months, but yesterday says nothing about today's direction.

**Shown beside:** the best 1 and 20 rules; the Sharpe ratio, and its difference to buying and holding, on the same markets; the shift test by mean return for the other arms.

N3 and N4 decide what this study says. N1 and N2 are reported with their false-alarm rate.

## Second addendum, 09:36: the network's test repeated with the training included (written after N1 to N4, before N5)

- **What came out:** N3 fails: the manual search earns +16.9% a year from its moments, and the same search on markets without a trend earns at least that much in 17% of them
  (median +7.2%, 90% between -10% and +25%). N4 passes: `prodf` p 0.0014 against shifts of its own positions.
- **Why N4 is not the last word:** the shift test (N1) had also passed the manual search, which then failed when the search itself was repeated. The network was trained and its penalty
  chosen on data, too. The first addendum said that it cannot be trained again on other markets in the time left; with its inputs computed once, one market takes minutes, so it can.

| | series | null and score | passes when |
|---|---|---|---|
| N5 | `prodf` | the whole procedure, 7 years x 3 penalties x 8 networks, on the markets without a trend of N3 (the same numbers, `net_null.py`). Score: the return from the moments, a year | p < 0.025 |

- **How many markets:** up to 400, in the order of their number, none started after 11:30. At least 200 are needed for a verdict; below that the p value is shown without one.
- **The code** (`net_batch.py`) trains the 24 networks of a year side by side, about ten times faster than `policy.fit`. The arithmetic is the same but numbers are added in another
  order, so a single network can end elsewhere: rounding moves the step at which it is stopped.
- **The check before the run:** on the real market it must choose the same penalty in all seven years, and its return from the moments must be within 2 points a year of the stored
  positions' (20.7%). Otherwise N5 is not run. The real market is scored with this same code.
- (These three lines were changed at 09:53, before any score on a market without a trend, and committed at 09:55 together with the check's result.)
- **What the check gave (09:55), and a deviation from the line above:** the return from the moments is 21.6%, within 2 points. The penalties differ in two of seven years (2022 and
  2023), so by the letter N5 would not be run. It is run all the same, because that half of the check asked for something the original code cannot do either: the slow form with
  the unchanged arithmetic, repeated on the same data, also chose another penalty in 2023 and gives 19.0% (`out/net_null_slow.txt`). In those years two penalties are nearly tied (in 2023 their Sharpe ratios on
  the unseen blocks are 1.81 and 1.83, with a standard error of 0.2), and rounding decides. In six of seven years the median network lands on its stored positions to four decimals.
- **A second group of processes (10:06, after seeing only the count and the seconds of the first 16 markets, no score):** a market takes 465 seconds, so the first group would end just
  below 200. A second group computes the markets from number 200 up, in order, with the same clock. The verdict uses every market that either group finished.
- **A third group (10:57, after seeing only the count of 88 markets and their seconds, no score):** the machine is fuller than at 10:06, a market takes 10 to 13 minutes, and the two groups would end
  near 184, below the 200 that a verdict needs. A third group of eight or more processes computes the markets from number 300 up, in order, as soon as the running cell on the graphics card has
  ended. None of its markets starts after 11:45. The verdict uses every market that any group finished; the score is looked at once, when all three are done.
- **The third group in two halves (11:24, after seeing only the count of 153 markets and their seconds, no score):** its first eight processes (markets from 300, started at 11:11) get a quarter
  of a processor each beside the other session's work, and the count would end at about 199. As soon as the first two groups free their processors at 11:30, twelve more compute the markets from
  number 320 up, with the same clock: none starts after 11:45. Every market that was started is finished and counted, whatever it takes.
- **Decision rule for the study:** N3 speaks for the manual search and N5 for the network. If N5 fails, N4's pass is withdrawn as a statement about skill.
