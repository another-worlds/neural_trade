# REPORT: beyond_rsi_s1, beyond one RSI the direction holds a little more, and it takes years of minutes to learn it

Stage 1, CPU, 4 minutes. SPEC and `run.py` were committed before any number (9ed30c5e, 15:25). Not yet checked by somebody else.
`python run.py` -> `out/blocks.json`, `out/state.json`; `python run.py report` -> `out/report.{json,txt}`; `beside.py` and `which.py` (written after the rules had been read, they decide nothing) -> `out/beside.txt`, `out/which.{json,txt}`.

## Answer

1. **Yes, a little.** A linear formula that also reads the state of the market (29 signed inputs and their products with 14 state inputs, trained on all Bitstamp minutes before the year it is tested in) calls the direction better than the untrained RSI 30: +0.0032 of AUC since 2021
   [+0.0018, +0.0047]. B3 holds, and it stays below the +0.005 that counts as worth having.
2. **Trees on the same inputs show the same size of gain but not the proof:** +0.0026 and, one minute later, +0.0021 with a lower bound of just under zero. B1 and B2 fail by a hair.
3. **On Binance, where neither model has seen a minute,** the linear formula is the best single direction model of the night: +0.0062 over RSI 30 and **+0.0162 [+0.0086, +0.0237] over today's network**, better on 21 of 23 blocks. No rule asked for these two numbers.
4. **It needs years.** Trained on the last 90 days the same formula is worse than the untrained RSI; one year gives a little on Bitstamp and nothing on Binance; three years or more gain on both. The project's network trains on 7 or 30 days.
5. **There is no short version.** RSI 30 weighted by the state gains nothing worth naming; the gain is spread over hundreds of small corrections.

| rule (98.3% intervals) | today's move | the later move | |
|---|---|---|---|
| B1, trees - RSI 30, 160 Bitstamp blocks since 2021 | +0.0026 [+0.0004, +0.0053], up on 95 | +0.0021 [-0.0000, +0.0050] | **fails**, barely |
| B2, trees - RSI 30, 23 Binance blocks | +0.0050 [+0.0008, +0.0092], up on 17 | +0.0042 [-0.0000, +0.0085] | **fails**, barely |
| B3, linear with the state - RSI 30, since 2021 | **+0.0032 [+0.0018, +0.0047]**, up on 109 | +0.0028 [+0.0014, +0.0043] | **holds**, below +0.005 |
| "nothing worth having is left" | B1's upper bound is +0.0053 | | may not be said |

## Levels (AUC today's / later move) and what the calls earn in 15 minutes

| | trained on | since 2021 | 23 Binance blocks | outer 5% of the calls, bps, Binance |
|---|---|---|---|---|
| today's network | 30 days | | 0.5304 / 0.5290 | |
| RSI 30 | nothing | 0.5449 / 0.5426 | 0.5403 / 0.5389 | +1.1 [-0.4, +2.7] |
| linear, 29 signed inputs | years | 0.5446 / 0.5422 | 0.5420 / 0.5403 | +1.3 [-0.3, +2.8] |
| trees | years | 0.5475 / 0.5447 | 0.5453 / 0.5431 | +1.7 [+0.7, +2.6] |
| **linear with the state** | years | **0.5481 / 0.5454** | **0.5466 / 0.5446** | +1.8 [+1.0, +2.7] |
| RSI 30 and trees, added | years | 0.5490 / 0.5463 | 0.5451 / 0.5431 | +1.9 [+0.7, +3.1] |

A round trip costs 20 bps, so nothing here can be traded at these horizons.

**On Binance against the night's other models** (`beside.py`, 95%, today's move): over one deep network trained on the same years +0.0051 [+0.0030, +0.0072], 19 of 23; over the sum of five of them and a linear model, the best until now, +0.0027 [+0.0004, +0.0051], 17 of 23.
By set: over the network +0.0198 (A, 9 of 9), +0.0200 (B, 5 of 5), +0.0103 [-0.0078, +0.0284] (G, 7 of 9). The lead over the network stays above zero up to a common correlation of 0.14 between the blocks (D-090).

## How much history (`which.py`, later move, difference to the untrained RSI 30)

| the linear formula with the state, trained on the last | 160 Bitstamp blocks since 2021 | 23 Binance blocks |
|---|---|---|
| 90 days | -0.0023 [-0.0046, +0.0001] | **-0.0077 [-0.0147, -0.0007]** |
| 365 days | +0.0023 [+0.0001, +0.0040] | -0.0003 [-0.0053, +0.0046] |
| 1095 days | **+0.0039 [+0.0026, +0.0053]** | **+0.0058 [+0.0024, +0.0092]** |
| all years | +0.0028 [+0.0017, +0.0040] | +0.0057 [+0.0027, +0.0088] |

The model is trained once a year, so its days are up to twelve months old in the tested blocks (`freshness_s1`: fresh days are worth something of their own).

## What it depends on

- **No part of the state carries the gain alone.** Signed inputs with the volume, the hour, or the straightness alone keep a third to a half of it since 2021 (+0.0014, +0.0012, +0.0009 later move), with the size of recent moves nothing (+0.0000). Without the size inputs the formula is as good as with
  them (+0.0033); without the clock it loses most (+0.0013 is left).
- **Without the state the 29 inputs are worth no more than RSI 30** (-0.0007 [-0.0014, +0.0001]). So it is the products that help, not more ways to measure the last move.
- **RSI 30 times the 14 state inputs** (15 columns) gives +0.0002 since 2021 and +0.0010 on Binance. A formula grown column by column on 2019 and 2020 stays level with RSI 30 for all seven steps.
- **Where RSI 30 itself is right more often** (later move, thirds of a block): after ten wild minutes 0.548 against 0.538 after ten calm ones since 2021, on Binance 0.552 against 0.529; after ten busy minutes 0.547 against 0.539 and 0.551 against 0.528. After a straight move it is much better than after a ragged one (0.561 against 0.520), which is
  mostly the size of the signal itself: a price that went nowhere has an RSI near 50.
- **The hour of the day does not travel:** the best four hours on Bitstamp (8 to 12 UTC, 0.556) are the worst on Binance (0.525).

## What follows

- **For the direction part of the network (NT-520).** Two candidates are fixed now: RSI 30 (one number, no training), and this formula with weights learned on years of minutes. Both start the direction better than a logistic on 30 days. The network's own training block cannot find the second one.
- **For the length of the training block (NT-417, NT-452):** for direction the useful scale is years, not 30 or 90 days. More inputs or a deeper network on 30 days cannot help; they add noise.
- **For the search for indicators:** products of indicators with the state of the market are where something is left. `seriesnet_s1` and `policynet_s1` had pointed there too.
- **A stage 3** needs days nobody has used (question B): 23 blocks had a spread of 0.0175 between blocks for the lead over the network.

## Limits

- The same blocks have been scored many times today, though neither the settings nor the weights saw them. The list of inputs is mine, made after a night of looking at such inputs.
- The best settings of the trees lie at the edge of the list (16 leaves, 600 rounds); larger ones were not tried. The linear formula's penalty (1) lies inside it.
- One exchange to train on. B1 and B2 fail by less than 0.0001; a coin's toss either way.
- Direction only, 10 to 20 minutes.

## Files

`SPEC.md`, `run.py`, `beside.py`, `which.py`, `out/`.
