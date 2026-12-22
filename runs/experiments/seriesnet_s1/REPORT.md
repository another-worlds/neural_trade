# seriesnet_s1: a small network with separate parts for direction and size (2026-12-23)

Stage 2 of the funnel. SPEC committed before set B and the planted markets were read (4bf86a71). Every number: `python
report.py` from `out/*.json`. CPU only; one fold trains in about a minute. No protected block was read.

## Answer

1. **It finds a combination of indicators that is really there.** On planted markets whose signal is RSI 15 x RSI 45, the arm
   with learnable periods and learned products keeps 0.92 (X20) and 1.02 (X35) of the oracle's edge; a linear layer on the same
   indicators keeps 0.42 and 0.48. It keeps a plain indicator (R10: 0.86) and invents nothing on noise (AUC 0.496).
2. **On the real market it needs neither.** Nine design folds: learned periods add +0.0009 [-0.0069, +0.0086] AUC to textbook
   periods, learned products +0.0010 [-0.0064, +0.0083] to those. A learner that can find a combination finds none here at
   10 to 20 minutes.
3. **Size (H1): a lead by the SPEC's rule, but two thirds of it is a scale.** V120 - default network as served: +0.0133 [+0.0095,
   +0.0172] in h1 CRPSS, 5 of 5 folds; the bar for "beats" was a lower bound of +0.010. V120 got one sigma scale per horizon
   from the calibration block and the network did not (see the correction below). With the same scale for both: **+0.0045
   [+0.0013, +0.0077]**, 5 of 5. V120 is at HAR's level (0.1034 against 0.1037), not above it.
4. **Direction (H2, H3): undecided on set B.** L60 - default network +0.0128 [-0.0088, +0.0343], 3 of 5 folds; L60 - logistic on
   trailing returns +0.0147 [-0.0058, +0.0352], 5 of 5.

## Set B (5 folds; the default network with 3 seeds)

| | difference | mean | 95% | folds up | verdict | above zero up to a common correlation of |
|---|---|---|---|---|---|---|
| H1 | V120 - network, h1 CRPSS | +0.0133 | [+0.0095, +0.0172] | 5/5 | lead | 0.69 |
| H2 | L60 - network, mean AUC | +0.0128 | [-0.0088, +0.0343] | 3/5 | undecided | - |
| H3 | L60 - logistic, mean AUC | +0.0147 | [-0.0058, +0.0352] | 5/5 | undecided | - |

Pooled with set A (14 folds; nine of them designed the arms, so this is not a test): H1 +0.0159 [+0.0109, +0.0209], 14 of 14;
H2 +0.0128 [+0.0053, +0.0203], 11 of 14; H3 +0.0119 [+0.0047, +0.0191], 12 of 14. H2 and H3 stay above zero only up to a
correlation of about 0.12 between folds.

## Correction (2026-12-23, 03:33): the same scale for the network (`net_scale.py`)

The SPEC gave every arm of this study one sigma scale per horizon, fitted on the calibration block, and compared it with the default
network as the project serves and scores it, with no scale. That is not like for like. The same cells with the same scale:

| h1 CRPSS | V120 | network as served | network, scaled | V120 - as served | V120 - scaled |
|---|---|---|---|---|---|
| set B, 5 folds (H1) | 0.1034 | 0.0901 | 0.0990 | +0.0133 [+0.0095, +0.0172] | **+0.0045 [+0.0013, +0.0077]**, 5/5 |
| set A, 9 folds | 0.0909 | 0.0735 | 0.0808 | +0.0174 [+0.0093, +0.0254] | +0.0100 [+0.0061, +0.0140], 9/9 |
| pooled, 14 folds | 0.0953 | 0.0794 | 0.0873 | +0.0159 [+0.0109, +0.0209] | **+0.0080 [+0.0051, +0.0110]**, 14/14 |

- HAR - network, 14 folds: +0.0158 as served, +0.0079 [+0.0049, +0.0109] with the scale, 14 of 14.
- **The scale alone is worth +0.0079 [+0.0031, +0.0126], 13 of 14 folds.** The network's sigma is too wide in 12 of 14 folds; the mean
  factor is 0.87. One number per horizon from the calibration block repairs it, with no training.
- What stays: the network ranks and shapes the size of moves a little worse than a linear model of past volatility. The gap is
  half of what this report said first.

## The 60-minute window is not the limit at these horizons (set A, 9 folds, exploratory)

| longest memory, bars | 15 | 30 | 60 | 120 | 240 | 480 | 960 | 1920 |
|---|---|---|---|---|---|---|---|---|
| direction, mean AUC | 0.5341 | 0.5364 | 0.5377 | 0.5366 | 0.5397 | 0.5379 | 0.5400 | 0.5380 |
| size, h1 CRPSS | 0.0892 | 0.0902 | 0.0907 | 0.0909 | 0.0907 | 0.0908 | 0.0907 | 0.0906 |

Longer memory than about an hour adds nothing that nine folds can see (for the window-free track, D-032 and R6).

## Planted markets (3 seeds, the folds of planted_indicator_v1)

| market | oracle | linear, textbook | boosting | L60's layer | with learned products | retention |
|---|---|---|---|---|---|---|
| X20 (4 folds) | 0.5832 | 0.5189 | 0.5669 | 0.5348 | **0.5765** | **0.92** |
| X35 (2 folds) | 0.6503 | 0.5599 | 0.6475 | 0.5717 | **0.6529** | **1.02** |
| R10 (3 folds) | 0.5399 | 0.5390 | 0.5319 | 0.5356 | 0.5344 | 0.86 |
| N0 (2 folds) | 0.5025 | 0.4897 | 0.5049 | 0.5000 | 0.4959 | - |

## What this suggests for the default network

- Its direction head behaves like its own 13-feature skip and misses what one linear layer on 19 indicators finds. Cheapest
  test: give the direction skip the indicator read-outs at the last bar.
- Its served sigma should get one scale per horizon from the calibration block (the correction above): half of the gap to HAR.
- Its variance should be trained on (or anchored to) realised variance for the other half: NT-438, `har_anchor_s1/encompass.json`.
- Whether the default network can find a planted combination at all is `planted_indicator_v1`.

## Limits

- One market (Binance BTC/USDT, 2025-10 to 2026-09), one seed of L60 and V120; the folds lie in the same twelve months.
- Direction of this size does not pay: an AUC of 0.54 to 0.55 at 10 to 20 minutes is 2 to 3 bps gross on the most confident 5% of
  bars (`long_linear_s1`), against 20 bps of round-trip cost.
