# SPEC: delay_s1, is the direction signal still there when a trade can start? (stage 1, CPU)

Written 2026-12-23, 12:15, before any score of this study.

## Question

Every direction number of this project, tonight's included, compares the forecast made at the end of minute t with the move from the **last traded price of minute t** to the close h minutes
later. Nobody can buy at that price. In a thin market the last trade sits at the bid or at the ask, so the next price jumps back without any news: a forecast that reads the last minute sees the
jump coming, and the AUC counts it. `long_linear_s1` said that a part of the AUC of 2018 to 2020 may be this bounce and did not test it. The project's backtest already fills at the next open;
its AUC, and the target that the networks learn, do not.

**How much of the direction skill is left when the move is counted from the next open, and from one minute later? And does a model that never sees the bounce travel better from Bitstamp to
Binance?**

## Where the move starts

| start | move |
|---|---|
| `close` | close[t] to close[t+h], today's metric |
| `open` | open[t+1] to close[t+h], the backtest's fill |
| `+1`, `+2`, `+5` | close[t+d] to close[t+d+h]: as long as today's, d minutes later |

AUC of the moves beyond 5 bps (each counted on its own move), mean of 10, 15 and 20 minutes. **Skill** = AUC - 0.5. **Share kept** = the skill with another start over the skill from `close`,
a ratio of means over the same blocks and rows.

## Models

- **Binance, the 23 blocks that may be scored** (14 seen, 9 of `unseen_days_s2`): the default network (stored cells, the mean of its seeds), the 19 indicators in a logistic refitted up to the
  block, the deep networks trained on eight Bitstamp years (three seeds). Nothing is trained again but the logistic. The last ten minutes of a block are dropped, so no price is read that today's
  metric does not read.
- **Bitstamp, 91 months** (2018-01 to 2025-07-20), each forecast by a logistic trained on the 90 days before it (`long_linear_s1`'s best setting): 14 price indicators; the trailing returns that
  the default network's skip reads; the 14 indicators trained on the move from `+1`.
- **For the transfer:** the 19 indicators in one logistic trained on Bitstamp from 2017 to 2025-07-20 (every fifth minute), once on today's move and once on the move from `+1`, scored on the 23
  Binance blocks.

## Tests

| | statement | data | holds when |
|---|---|---|---|
| K1 | the default network keeps its skill from the next open | 23 Binance blocks | share kept at least 0.8, lower bound at least 0.5 |
| K2 | the same one minute later (`+1`) | the same | the same |
| K3 | the bounce is in the early numbers: the first minute of waiting costs more skill than the second | Bitstamp 2018 to 2020, price indicators | (skill at `close` - at `+1`) - (at `+1` - at `+2`) is at least a tenth of the skill at `close`, lower bound above 0 |
| K4 | trained on the later move, the linear model travels better | 23 Binance blocks, today's metric | `+1` target - today's target at least +0.002 AUC, lower bound above 0 |

95% intervals from 10,000 draws: single blocks on Binance, runs of three neighbouring months on Bitstamp. Four statements, no correction for their number: a first stage, a pass is a lead.

**Shown beside, no rule:** every start for every model and year; where the edge sits, in bps, minute by minute after the forecast (the jump to the next open, the first minute, each minute to 30),
for all calls and for the most confident 5%; for each year the lag-1 correlation of one-minute returns, the spread that it implies (Roll) and the share of minutes without a trade.

**Before any score** the script must reproduce with the start `close` the stored AUC of the network and of the deep networks on the 23 blocks to 1e-6, and `long_linear_s1`'s yearly AUC of the
price indicators to 0.002 (another solver and a slightly different penalty).

**Result of that check (12:21, no other score printed):** the deep networks and the network's nine newer blocks to the last digit, eight of its 14 older blocks too. On the other six the difference is at
most 0.00006: the project's scorer divides rounded prices, so in each of them one minute with a move of exactly 5 bps falls on the other side of the line. `long_linear_s1`, every seventh month: at
most 0.0020, on average +0.0003.

## What follows

- K1 or K2 fails: the direction AUC counts what no trade can get. Proposal: the scorer shows the AUC from the next open beside today's, and the direction target starts there.
- Both hold: tonight's direction numbers on Binance are not made of the bounce, and a strategy has a minute to act.
- K3 holds: the fall of the signal from 0.59 in 2019 to 0.52 in 2025 (`long_linear_s1`) is partly the end of the bounce, and models trained on old Bitstamp minutes learned it.
- K4 holds: pretraining on Bitstamp should use the later move, and the deep networks deserve one run with it.

**Expected** (written down to be honest later): on Binance the price step is a cent, so nearly all is kept; on early Bitstamp a third or more is lost; K4 is a coin toss.
