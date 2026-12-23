# many_coins_s1: does it help to look at many coins, or to trade many of them with a model on top?

Stage 1, formulas on the CPU, 2026-12-23 evening, after the owner's words of 19:44 and 19:47 (quoted in `SPEC.md`). The rules were committed before any number (dbf95d24, 44a28b1e), those of the second look before its prices were loaded (bcc9c3e5).

## Answer

**No variant makes money after the commission, and a network for many coins is not worth training now.** The model on top forecast a little better than the formula of one coin from 2021 to July 2025. On 320 days that nobody had scored with it (October 2025 to September 2026) that gain is not confirmed, and the one promising trade, 24 hours on its surest calls, lost money.

| variant | forecast, 2021 to July 2025 | forecast, the new days | money after 10 bps a side, to July 2025 |
|---|---|---|---|
| the other coins as a hint (the mean of their inputs beside the coin's own) | bitcoin, 15 min: +0.0002 AUC [-0.0005, +0.0010] (F1) | -0.0003 [-0.0025, +0.0019] | days: Sharpe 1.15 against 1.18 without the hint (D2) |
| many coins in parallel | one formula for all against one for each: +0.0010 [-0.0004, +0.0023] (F3) | -0.0003 [-0.0050, +0.0045] | days: the trend on 20 coins 0.94, on bitcoin alone 1.26 (D1); the learned formula 1.05 and 1.18 (D3) |
| the basket as one asset | not tried | not tried | days, beside the rules and not corrected for the number of tries: the trend of the basket 0.68, against the trend on bitcoin -0.57 [-1.51, +0.27]; bitcoin held by the trend of the crowd 0.36, -0.90 [-1.56, -0.20] |
| **a model on top of the formulas** | **+0.0041 [+0.0022, +0.0059]**, 0.5408 against 0.5368 (F4, the only one of ten rules that holds); bitcoin, 15 min: +0.0014 [+0.0002, +0.0025], not shown after the correction (F2) | -0.0022 [-0.0086, +0.0042] (S1) | minutes: 0.83 against 0.85 for holding the same eight coins (F5); days: 0.41 against 1.05 without it (D4) and 0.67 for holding (D5) |

F3, F4 and S1 are means over eight coins and four horizons. None of the six tested differences between two Sharpe ratios (D1 to D5, F5) is outside its noise.

## What the calls earn before costs

The strictest tenth of the calls, eight coins, bps a call. A round trip costs 20.

| | 15 min | 1 h | 4 h | 24 h |
|---|---|---|---|---|
| one coin's formula, 2021 to July 2025 | +2.5 | +4.0 | +15.7 [+8.7, +22.3] | +27 [-14, +68] |
| the model on top, 2021 to July 2025 | +2.7 | +4.4 | +17.5 [+8.5, +25.9] | **+77 [+37, +116]** |
| one coin's formula, the new days | +1.2 | +2.5 | -10.2 [-30.5, +4.5] | -85 [-225, +14] |
| the model on top, the new days | +1.8 | +2.7 | -13.0 [-42.3, +9.3] | **-134 [-315, +25]** |

- Up to an hour no variant paid more than a quarter of the costs. At four hours the four variants stood at 16 to 20 in the first look (bitcoin alone at 9 to 11), and below zero on the new days.
- At 24 hours the model on top would have paid. This cell was picked after the fact, out of 32, so it needed other days. `after.py` looked behind it first: it was not the rising market (without each coin's own drift of the year +75 [+36, +112]), but it was purchases only (+150, sales -3), and it shrank: +174 in 2021, +74, +46, +23,
  then +98 in 2025. An account that follows these calls had a Sharpe ratio of 1.07 against 0.85 for holding, a difference of +0.21 [-0.35, +0.82].

## The second look: 320 open days, 2025-10-01 to 2026-09-22

The formulas are those of the first look without any change, trained again every quarter. The coins of 2026 are BTC, ETH, SOL, BNB, XRP, ZEC, DOGE and SUI.

- **S1 does not hold,** and the test was weaker than planned: the months were so uneven that a gain of the old size would have been shown in one case out of four, not in half of them as the SPEC expected. So the gain is neither confirmed nor excluded. All formulas were weaker than before: that of one coin 0.5196 instead of 0.5368, at
  24 hours 0.4956.
- **S2 is not shown, and the lead is dropped** by the rule written before: -134 bps a call [-315, +25], from 22,438 calls on 247 days. The +77 of the first look lies outside this interval. Purchases lost 82 bps, sales 185.
- **S3:** an account that follows these calls lost 23% in all, with a deepest fall of 41%. Holding the same coins lost 12%, with 62%. The difference of the Sharpe ratios is -0.80 [-2.24, +0.52].
- Beside the rules: on the new days no formula, coin list or horizon reaches the costs. Up to an hour the calls earn +0.6 to +3.0 bps, from four hours on they lose. Bitcoin's own formula at 15 minutes still earns +2.1 [+1.0, +3.0], a tenth of the costs.

## Limits

- The eight coins move together, and the calls for 24 hours overlap. The intervals draw runs of 30 days, so they count that; the number of independent bets is small.
- 10 bps a side is the price of a market order in a liquid coin. Smaller coins of the list (YFI, SAND) cost more.
- The coins of a year are the leaders of the 90 days before it, the removed ones included, so no list of survivors is used.
- Formulas only. No network was trained on many coins: the SPEC made it wait for a gain of the formulas, and the one that came is not confirmed.
- The new days are used up for this question. The next ones come after 2026-10-12.

**Left out, by the owner's rule of 19:44:** an independent checker, a second run, markets with planted signals, checksums of the small daily files. The test for looking ahead ran on two coins, not on all.

## Again

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python; D=D:/Разобрать/nt/nt_binance_coins; cd runs/experiments/many_coins_s1
$PY -I coins.py daily $D; $PY -I coins.py minutes $D; $PY -I coins.py second $D     # 13, 9 and 4 minutes
$PY slow.py $D                       # out/slow.*
$PY fast.py $D && $PY fast.py $D report && $PY after.py $D     # 9 minutes, then out/fast.*, out/after.*
$PY second.py $D/second              # 11 minutes, out/second.*
```
