# luck_line_s1: how good does the best of many settings look when none of them can do anything?

Stage 1 (CPU, no training). Written before any number of this study was computed; the commit that adds this file is the
registration. For NT-050 (the first big sweep), NT-523 and question L.

## Why

- The sweep that NT-050 plans (`configs/scenarios/nt033_*.yaml`) tries 17 settings per arm: the learned network, its twin
  with frozen periods, and each of three classic rules. It ranks them by the mean of the net Sharpe ratios of two
  development blocks of the reference file, 7,236 minutes (5.0 days) each; the project's own plan places them at the
  decision minutes 21,772 to 29,007 and 29,008 to 36,243.
- The Sharpe ratio of a strategy without any skill, measured over ten days, scatters by about sqrt(365.25 / 10.05) = 6.0
  round zero. The best of 17 is then far above zero by luck alone. The leaderboard shows no such line.
- D-020 (owner) keeps the ranking simple for the MVP: no correction for the number of trials. This study changes no rule.
  It measures the line that could stand beside the winner.

## The check that is tested

`luck.py: best_by_luck(positions, returns, blocks)`. It takes the positions of every trial on the development blocks and
the returns of the same minutes. It draws the direction of every minute at random, 2,000 times, with the positions as they
were, and takes the best trial's mean Sharpe each time. So the trials keep their likeness to one another. It returns the
line that luck passes in 5% of the draws, the average best, and the p value of the real best trial.

## Markets without memory

The real minutes with the direction of every minute drawn at random (`null_size_s1/run.py` `flip` with `hour=1`): the size
of the moves, their clustering and the ranges stay. No rule can earn on them at cost 0. A rule computes its positions anew
on each such market. A network's positions were made from other prices and stay, so on such a market they are blind too.

## What is computed

1. **The planned sweep on 2,000 such markets,** for each of the three rules: the project's own sampler (Optuna's TPE, 17
   trials, the ranges of the scenario files), the mean Sharpe of the two blocks at cost 0, the best trial, and the check's
   p value for it.
2. **The network arm.** It cannot be trained 17 times on 2,000 markets. Its luck follows from how alike the trials'
   positions are. Two position series p and q on a market without memory have profits that correlate by
   sum(p q r^2) / sqrt(sum(p^2 r^2) sum(q^2 r^2)). Measured on 16 stored networks that share five Binance blocks (the
   default strategy; the old network, today's, three without one part each, three settings of the learning rate, two input
   scales, the compact one, repeated trainings), then 17 trials are drawn with that likeness. First reading: the ten
   networks that differ from today's default only in the training, the seed or the input scale; second reading: all 16.
3. **The re-run of the top five with three seeds:** the likeness of the positions of one setting trained from different
   seeds (five blocks with three seeds each, nine blocks with two) gives the share of the winner's luck that the mean of
   three seeds keeps. For the rules it keeps all: they are not random, and the engine re-runs them once.
4. **Other designs:** 5, 9, 14 and 23 blocks of 14,851 minutes with 17, 50 and 100 random settings of the rules on 200
   markets, and the line as a formula.
5. **Real days.** Each of the 23 Binance blocks that may be scored, and each Bitstamp block from 2021-01-01 to
   2025-07-20, is cut into two halves of 7,236 minutes and serves as the development days of one planned sweep per rule.
   The winner is then scored on all other blocks of the same market, beside the average of 200 random settings of the same
   rule on the same blocks. Cost 0.
6. **Which measure can rank networks.** Nine stored networks on nine Binance blocks: how much of the differences between
   their means is real, for the Sharpe ratio at cost 0, the Sharpe ratio after 10 bps per side, the direction AUC and the
   CRPS skill (means of the three horizons). F = mean square between networks / mean square of the rest; the number of
   blocks at which four fifths of the differences between two means are real is 4 x (rest) / (between). Second reading
   without the two networks from before D-073.
7. **The boards that exist:** the check on the rows of `yardstick_s1` (nine blocks and five blocks).

## Rules, fixed now

- **L1, the check is honest:** over the 2,000 markets it calls the best trial better than luck at the 5% level in at most
  6.0% of the sweeps, for each rule.
- **L2, the planned sweep is blind:** the 5% line of a single arm is above a Sharpe ratio of 6.2, the highest mean that any
  row of the project's boards has shown at cost 0.
- **L3, equal trials are not equal luck:** the average best without skill differs by more than 1.0 between a rule's arm and
  the network arm (first reading) at 17 trials each, and the 95% interval of the difference (over the markets and over the
  pairs of networks) leaves out zero.
- **L4, three seeds do not remove it:** the network arm's winner keeps at least half of its luck after the re-run.
- **L5, ten days choose nothing:** on real days the winner's mean Sharpe on the other blocks minus the average setting's has
  a 95% interval (over the sweeps' blocks, Bitstamp in runs of six neighbours) that contains zero, for the three rules
  together, on each of the two markets.
- **L6, a steadier measure:** a measure ranks networks if the 95% interval of its F lies above 1. If AUC or CRPS skill does
  and the Sharpe ratio at cost 0 does not, a sweep of networks should search with that measure and show the Sharpe ratio.

Each rule can fail, and the REPORT says which did. L5 speaks for these three rules only. Stage 1: whatever comes out is a
finding about the design of a sweep, not about a strategy.

## Limits known now

- The network arm's trials are not a sweep's trials: the stored networks stand in for them.
- Real minutes have a little memory; that is what 5 is for.
- Bitstamp prices jump between buyers' and sellers' orders at the end of a minute. Since 2021 the jump is small, but a rule
  that buys dips can live on it at cost 0. Binance is the first reading.
- Nothing after 2025-07-20 of the Bitstamp file, the five closed Binance blocks and the lockbox are not read.
