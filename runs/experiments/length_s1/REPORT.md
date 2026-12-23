# REPORT: length_s1, thirty days are too few for the direction formula; all minutes with a fading memory did best

Stage 1, CPU, 4 minutes. SPEC and `run.py` were committed before any number (d993a294, 16:02). **Checked independently (`qa-deep`, 16:42):** no input and no training row sees the future; the sums, the penalties, the three rules, the AUCs of two blocks and the comparison with the network were
computed again and agree to 1e-6 or to the noise of the draws. Four sentences said more than the numbers and are corrected here ("half a year is enough", "best", how many new days confirm it, and what it says about the network's training block). `python run.py` -> `out/blocks.json`, `out/report.{json,txt}`; `beside.py` -> `out/beside.{json,txt}` (a second reading, and the comparison with the network;
written after the rules had been read, decides nothing).

This corrects `beyond_rsi_s1`, which said that the formula with the state of the market "needs years".

## Answer

1. **Thirty days do not find it.** With its own penalty, trained afresh for every block of ten days, the formula that reads the state of the market is no better than an untrained RSI 30, rather worse: -0.0040 of AUC since 2021. L1 fails, on both moves.
2. **More history is worth +0.008.** L2 and L3 hold.
3. **On Bitstamp since 2021 half a year already passes the RSI, not "years".** The last 180 days give +0.0049 [+0.0023, +0.0078]; 90 days do not show it. **On Binance no fixed length under three years shows it** (180 days: +0.0031 [-0.0033, +0.0095]).
4. **The best of what was tried is all history with a memory that fades** (weights that halve every 90 or 365 days): +0.0075 and +0.0073 over RSI 30 since 2021, +0.0069 and +0.0081 on Binance. It is shown to be better than all history alike, not than the last 1095 days. These arms stand beside the rules.
5. **Over today's network: +0.0180 [+0.0103, +0.0258] on the 23 Binance blocks** (with a fair AUC +0.0175 [+0.0092, +0.0258], [`auc_fair_s1`](../auc_fair_s1/REPORT.md))**,** better on 21 of them. That is the largest lead in direction of the night, on blocks that have been scored many times today. **More than half of it is the network's weakness:** on these blocks it stands 0.0099 below
   the untrained RSI 30, and the formula 0.0081 [+0.0040, +0.0122] above it.
6. **No money:** the surest 5% of the calls earn 2.4 bps in 15 minutes since 2021 and 1.2 on Binance. A round trip costs 20.

| rule (formula with the state, 160 Bitstamp blocks since 2021, 98.3%) | today's move | the later move | |
|---|---|---|---|
| L1, last 30 days - RSI 30 | -0.0040 [-0.0082, -0.0001], up on 62 | -0.0040 [-0.0085, +0.0001] | **does not hold** |
| L2, all days - last 30 days | **+0.0085 [+0.0045, +0.0127]**, up on 116 | +0.0081 [+0.0040, +0.0125] | **holds** |
| L3, last 365 days - last 30 days | **+0.0079 [+0.0043, +0.0116]**, up on 112 | +0.0079 [+0.0044, +0.0117] | **holds** |

## How much history (difference to RSI 30, today's move, 95%)

| trained on | with the state, since 2021 | with the state, 23 Binance blocks | the 29 inputs alone, since 2021 | alone, Binance |
|---|---|---|---|---|
| last 30 days | -0.0040 [-0.0074, -0.0007] | -0.0047 [-0.0097, +0.0002] | +0.0005 [-0.0007, +0.0018] | +0.0004 |
| last 90 | +0.0015 [-0.0009, +0.0051] | +0.0023 [-0.0039, +0.0086] | +0.0013 [-0.0001, +0.0027] | +0.0017 |
| last 180 | **+0.0049 [+0.0023, +0.0078]** | +0.0031 [-0.0033, +0.0095] | +0.0019 [-0.0001, +0.0032] | +0.0018 |
| last 365 | +0.0040 [+0.0014, +0.0065] | +0.0015 [-0.0045, +0.0075] | +0.0015 [-0.0004, +0.0029] | +0.0013 |
| last 730 | +0.0038 [+0.0015, +0.0060] | +0.0023 [-0.0033, +0.0079] | +0.0005 [-0.0005, +0.0013] | +0.0026 |
| last 1095 | +0.0057 [+0.0042, +0.0072] | +0.0061 [+0.0014, +0.0108] | +0.0004 [-0.0003, +0.0013] | +0.0023 |
| all, alike | +0.0046 [+0.0034, +0.0059] | +0.0069 [+0.0036, +0.0101] | -0.0000 [-0.0007, +0.0008] | +0.0019 |
| all, weights halve every 90 days | **+0.0075 [+0.0054, +0.0100]** | +0.0069 [+0.0014, +0.0124] | +0.0019 [+0.0007, +0.0029] | +0.0031 |
| ... every 365 days | **+0.0073 [+0.0058, +0.0090]** | **+0.0081 [+0.0040, +0.0122]** | +0.0005 [-0.0002, +0.0014] | +0.0022 |
| ... every 1095 days | +0.0058 [+0.0046, +0.0072] | +0.0076 [+0.0042, +0.0110] | +0.0002 [-0.0005, +0.0010] | +0.0021 |

- **Fading beats "all alike"** by +0.0027 [+0.0018, +0.0036] since 2021 (half-life 365), up on 120 of 160. It fits what `freshness_s1` and `fold_corr_s1` measured: the market's habits change over months and years, so old days help against noise and hurt by being old.
- **In every year:** half-life 365 against RSI 30 +0.0064 (2021), +0.0099, +0.0056, +0.0087, +0.0045 (2025, 18 blocks).
- **The memory fades in steps of ten days,** with the blocks, and the minutes of 2017 and 2018 enter together, so the oldest of them weigh up to four times what a true half-life gives. With each minute's own age three blocks change by 0.0001 to 0.0005 (the check).
- **On Binance "the last 180 or 365 days" are not that many days:** our files have no minutes between 2025-07-20 and 2025-10-01, and what lies before is Bitstamp.

## Against the network (23 Binance blocks, today's move; `out/beside.txt`)

| formula minus today's network | | above zero up to a common correlation of |
|---|---|---|
| with the state, half-life 365 days | **+0.0180 [+0.0103, +0.0258]**, up on 21 | 0.16 |
| half-life 1095 days | +0.0175 [+0.0100, +0.0250], 21 | 0.16 |
| half-life 90 days | +0.0168 [+0.0089, +0.0248], 21 | 0.13 |
| all days alike | +0.0168 [+0.0093, +0.0242], 21 | 0.15 |
| last 30 days | +0.0052 [-0.0029, +0.0134], 17 | |
| the 29 inputs alone, last 30 days | +0.0103 [+0.0031, +0.0175], 19 | 0.04 |

- By set of blocks (half-life 365): +0.0216 [+0.0116, +0.0316] on the nine of set A, +0.0203 [+0.0004, +0.0402] on the five of B, +0.0132 [-0.0048, +0.0311] on the nine neighbouring ones of G.
- Over the night's deep networks trained on eight years: +0.0070 [+0.0039, +0.0100] over one of them, +0.0046 [+0.0012, +0.0080] over the sum of five and a linear model, the best until now.
- Levels: 0.5522 since 2021 and 0.5484 on Binance; RSI 30 0.5449 and 0.5403; today's network 0.5304.

## How firm it is

- **The code was read a second time:** without the running sums, with its own ridge and AUC, five blocks agree to 5e-7. Coins in the place of the answers give an AUC of 0.50.
- **The penalty was chosen on 2019 and 2020** for each length. With other penalties the picture is the same: since 2021 thirty days are below the RSI with all five, fading memories above it with 0.1, 1, 10 and 100.
- **Which half-life is best is not settled:** 90 and 365 days are level since 2021. The half-life of 365 that stands against the network has the highest value of the ten on Binance, but the neighbours differ by at most 0.0012.
- **The inputs were listed after a night of looking at such inputs,** and all these blocks have been scored many times today. The weights and the penalty never saw them.
- **What would confirm it,** if the lead over the network stays as large as here (+0.0175 with the fair AUC, and the same between the blocks): twelve new blocks of ten days (124 days) show it above zero in 4 cases of 5, twenty-one (217 days) above +0.005. Seven blocks (72 days) are an even chance (`hyp_night_v1/power.py`; until 18:54 this said ten, seventeen and six, by the usual AUC), and 71 days have
  passed since our Binance file ends (2026-10-12). Fetching those minutes is the owner's decision (question B).
- **Days of the five closed Binance blocks** are part of the training history of the blocks that come after them, as in the project's own cells. Nothing on them was scored or chosen.

## What follows

- **For the direction part of the network (NT-520):** the candidate is this formula, trained on all minutes with weights that halve every 90 to 365 days, trained again every ten days. It takes seconds on a CPU. RSI 30 is the simple fallback. Its call turns over with the market, so it cannot find a product of two RSIs; on real prices none worth +0.002 AUC is there (`even_s1`). The network then keeps the skill of its start (tonight training added +0.0001), or loses it if
  training disturbs it; that has not been tried.
- **For the length of the training block (NT-417, NT-452):** this holds for a linear direction formula: more than thirty days, best a fading memory. Nothing here is measured for the network's own block, neither for its direction nor for the size of the move. A direction part with its own history needs no longer blocks for the rest.
- **For `beyond_rsi_s1`:** its sentence "it needs years" was an effect of one penalty for all lengths and of models up to a year old. Corrected there.

## Limits

One formula family (linear with products), direction only, 10 to 20 minutes, one coin. Trained on Bitstamp minutes, used on Binance. Since 2021 the later blocks have more history behind them than the earlier ones ("all" grows from 168,000 to 348,000 trained minutes).

## Files

`SPEC.md`, `run.py`, `beside.py`, `out/`.
