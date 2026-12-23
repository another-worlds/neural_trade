# SPEC: many_coins_s1, does it help to look at many coins, or to trade many of them with a model on top?

**The owner's words,** passed on by another session of the owner's (2026-12-23):
- 19:44: «для трейдинга минимизируй проверки до минимум в пределах адекватной точности».
- 19:47: «Я думаю есть смысл включить разные активы или агрегации активов. Либо сделать предсказатель для многих активов в паралелли и основанную сверху на них метамодель. попробуй.»

Funnel stage 1: formulas on the CPU, no network. The network follows only if a formula shows a gain. The commit that adds this file is the registration: no number of this study existed before it. This is an exception to "one instrument" (VISION, D-050) by
the owner's words, for a trial.

**What is kept of the checks, and what is left out** (the first message): forecasts are scored on days the model has not seen; costs of 10 bps a side; nothing reads the future (one test by cutting the data off); a correction for the number of rules.
Left out: an independent checker, a second run, markets with planted signals, checksums of the small daily files (the archive's own CRC is read).

## Data

The open archives of Binance, as in `binance_history_v1`. Days before 2025-07-21 only. The open blocks of 2025-10 to 2026-10 stay untouched: they are the second look for whatever passes here. The closed days stay closed for every coin.
- **Daily bars** of every coin that ever traded against USDT, the removed ones included. Leveraged tokens, dollars, other money, gold and wrapped copies are left out.
- **Minute bars** from 2018-11 on of the eight coins with the largest turnover in the 90 days before each year (2019 to 2025), so the list of a year knows nothing of the future.

## Part 1, slow: days (`slow.py`), 2020-01-01 to 2025-07-20

Decided at the close of a day, filled at the next open, coins or cash (no short sales, no debt), 10 bps a side. **The market** of a month is the 20 coins with the largest median turnover of the last 90 days among those listed for 120 days. A coin whose trading stopped for two days or more
starts anew, because its unit may have changed; what was held is sold at the last price. A position is changed only when it is off by a fifth of a full one, or must go; what prices moved is brought back every day, and paid for. The learned formulas have no constant, so they have no opinion about up or down as such; the penalty is 1, as in the
direction formula, and a full position needs a forecast as large as the largest tenth of the training days.

| name | what it does |
|---|---|
| hold bitcoin; hold the market | bitcoin; all coins of the month in equal parts |
| trend, bitcoin | the mean of the price changes over 10, 20, 40, 80 and 160 days (as far as the coin is old enough), each over its usual size and cut at 1.5; long in proportion when it is above zero, less when the coin is wild (yearly spread above 60%) |
| trend, the market as one | the same rule on the index of all coins, trading the whole basket |
| trend, each coin | the same rule on each coin with a twentieth of the money |
| bitcoin by the crowd | bitcoin, held by the mean trend of all coins |
| learned, bitcoin | a ridge on six price changes (5 to 160 days) that learns the next five days of bitcoin, trained again every year on all earlier days |
| learned, bitcoin and the others | the same with the changes of the market and the share of rising coins beside |
| learned, each coin | one ridge for all coins, each coin traded by its own forecast |
| **learned, each coin, a model on top** | a second ridge reads the forecasts of the first for the coin, for bitcoin and for the whole market, and learns only on forecasts for days the first had not seen |

**Rules,** on the difference of the yearly Sharpe ratios after costs, runs of 30 days drawn with replacement:
- **D1** trend, each coin, against trend, bitcoin.
- **D2** learned, bitcoin and the others, against learned, bitcoin.
- **D3** learned, each coin, against learned, bitcoin.
- **D4** the model on top against learned, each coin.
- **D5** the model on top against holding the market.

## Part 2, fast: minutes (`fast.py`), 2021-01-01 to 2025-07-20

The direction formula of the night (`direction_formula_s1`: 29 signed inputs, here with the changes over 3, 7 and 30 days, and their products with 14 inputs of the state; learns the sign of the move; a minute's weight halves in a year), trained again every quarter on 2019 and later, for moves over 15 minutes, 1, 4 and
24 hours that begin one minute after the call. Every tenth minute. All coins share one scale, taken from the leaders of 2019. A coin that stops trading for more than two days ends there.

| name | what the formula reads |
|---|---|
| alone | the coin itself, trained on the coin itself |
| with the others | the coin itself, and the mean of the same inputs over the other coins that led in the year of that minute (and its products with the coin's own state) |
| one for all | the coin itself, trained on the eight coins of the year together |
| **a model on top** | a second ridge on the forecasts of "alone" (the coin's own, bitcoin's, the mean of the others) and of "one for all", at all four horizons; one for all coins; learns only on forecasts for days the first had not seen, from 2020 on |

**Rules,** on the AUC of moves beyond 5 bps by calendar month (55 months, t interval over them). Only minutes at least six days apart are compared (`auc_fair_s1`: neighbouring minutes share their past, and that flatters the usual AUC of a short run):
- **F1** bitcoin, 15 minutes: with the others against alone. **F2** bitcoin, 15 minutes: the model on top against alone.
- **F3** all eight coins, mean of the four horizons: one for all against alone. **F4** the same: the model on top against alone.
- **F5, money:** the account that knows its costs (`horizon_s1`: buy when some horizon promises more than a round trip of 20 bps, sell when none promises a further gain), an eighth of the money for each coin, with the model on top: its Sharpe ratio against holding the eight coins. The promise is the
  score times the slope of the outcome on the score in earlier quarters.

**The ten rules are one family** (Holm, 5%). A rule holds when its corrected interval lies above zero.

Beside the rules: what the strictest tenth of the calls earns before costs at each horizon (a call is strict when its promise is above the largest tenth of the year before), and the same account for bitcoin alone.

## What it can see

- Part 1: 5.5 years. The difference of two Sharpe ratios has a standard error of about 0.3 to 0.4, so only a gain of about 1 is certain to be seen. A smaller one stays a lead, whatever its size.
- Part 2: 55 months. The formula gained +0.0185 AUC over the network on 15 blocks; between two formulas of this kind differences of 0.001 to 0.002 can be seen on bitcoin.

## Expected

Forecasts: a small gain from the other coins at 15 minutes, a larger one for the smaller coins. Money: minutes do not cover 20 bps. On days, many coins give a steadier account than bitcoin alone, not shown with 95%.
