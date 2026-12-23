# REPORT: even_s1, on real prices the direction turns over with the price; a product of two RSIs adds nothing

Stage 1, CPU: 6 minutes for the real markets, one for the planted ones. SPEC and `run.py` were committed before any real number (b3c62efa, 16:42); the code had been tried on answers drawn by a coin, where it finds nothing (`out/coin.json`). `python run.py` -> `out/blocks.json`; `python run.py planted` ->
`out/planted.json`; `python run.py report` -> `out/report.{json,txt}`. Not checked independently yet.

## Answer

1. **There is no even part worth speaking of at 10 to 20 minutes.** 554 columns that stay the same when the market is turned over (the state, every product of two signed inputs, every product of two state inputs) add +0.0001 AUC [-0.0006, +0.0004] to the odd formula since 2021. V1 fails.
2. **Nor on Binance:** +0.0001 [-0.0013, +0.0014], better on 11 of 23 blocks. V2 fails.
3. **So the network loses nothing on the real market by not finding a product of two RSIs** (`planted_indicator_v1`, X20 and X35). Those two markets test an ability that these prices do not ask for at these horizons.
4. **A formula finds that product at once where it exists.** Trained on the network's own thirty days, the even part has 94 and 96% of the edge on X20 and X35, where the network has 42 and 60%.
5. **But both parts together are a bad idea on thirty days.** On R10, where one plain indicator is planted, the sum keeps 15% of the edge and the odd part alone 77%: 554 columns without a signal are 554 columns of noise. V3 fails because of it.

| rule | | |
|---|---|---|
| V1, sum - odd part, 160 Bitstamp blocks since 2021 (98.3%) | today +0.0001 [-0.0006, +0.0004], up on 83; later +0.0001 [-0.0006, +0.0004] | **does not hold** |
| V2, the same on 23 Binance blocks (98.3%) | today +0.0001 [-0.0013, +0.0014], up on 11; later +0.0000 [-0.0013, +0.0013] | **does not hold** |
| V3, both parts find what was planted | X20 0.93, X35 0.98, **R10 0.15**, N0 0.4887 | **does not hold** |

## Beside the rules

| planted market (network's thirty days) | planted score | both parts | odd part | even part | default network |
|---|---|---|---|---|---|
| X20, a weak product of two RSIs (4 folds) | 0.5833 | 0.5777 | 0.5090 | **0.5780** | 0.5352 |
| X35, the same, stronger (2) | 0.6503 | 0.6471 | 0.5569 | **0.6444** | 0.5905 |
| R10, one plain RSI (3) | 0.5398 | 0.5058 | **0.5305** | 0.4852 | 0.5311 |
| N0, nothing (2) | 0.5025 | 0.4887 | 0.4948 | 0.4945 | 0.4953 |

- **Alone the even part is a little better than a coin:** 0.5081 since 2021, 0.5039 on Binance (no interval was registered for it). Independent of the odd part it could add at most about +0.0006 to 0.5522, which the interval of V1 excludes.
- **No group does better:** the state alone -0.0002, products of signed inputs +0.0000, products of state inputs -0.0001 since 2021. No penalty changes that: from the weakest to the strongest the difference since 2021 runs from -0.0028 to +0.0001.
- The odd part is that of `length_s1` to the last stored digit.

## What follows

- **For the direction part of the network (NT-520):** products of a signed indicator with the state of the market, yes (`beyond_rsi_s1`, `length_s1`). Products of two signed indicators, no: they can only hurt on short training blocks.
- **X20 and X35 are no test for a direction formula that is meant for real prices.** `planted_indicator_v1` proposed them as one this afternoon; that was wrong. They remain a test of what a network is able to represent.
- **For the default network:** its indicators, its GRU and its attention can represent even rules. On these prices nothing is there for them to find.

## Limits

Linear in 554 fixed columns: an even rule of another form would not be seen. 10 to 20 minutes only; `tail_reversal_s1` and `horizon_s1` saw purchases after falls earn more than sales after rises at horizons of hours, which is an even part. All these blocks have been scored many times today.

## Files

`SPEC.md`, `run.py`, `out/`.
