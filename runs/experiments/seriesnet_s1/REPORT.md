# seriesnet_s1: a small network with separate parts for direction and size (2026-12-23)

Stage 2 of the funnel. SPEC committed before set B and the planted markets were read (4bf86a71). Every number: `python
report.py` from `out/*.json`. CPU only; one fold trains in about a minute. No protected block was scored; parts of some of them lie in
the training, validation and calibration blocks of other folds, as in the project's own cells. An independent check (qa-deep on 6eb49556 and
fa7339af) reproduced every number, a full fold bit for bit, and found no look-ahead. It rejected several sentences of the first
version; they are listed under "Corrections".

## Answer

1. **It finds a combination of indicators that was planted.** On markets whose signal is RSI 15 x RSI 45, the arm with learned
   products keeps 0.92 (X20) and 1.02 (X35) of the edge of the one-bar oracle; a linear layer on the same indicators keeps 0.42
   and 0.48. It keeps a plain planted indicator too (R10: 0.86).
2. **On the real market no gain from learned periods or products is shown.** Nine design folds, exploratory: learned periods +0.0009 [-0.0069,
   +0.0086] AUC over textbook periods, products +0.0010 [-0.0064, +0.0083] over those. That does not exclude a gain below about 0.008; the
   planted combination was worth ten times that.
3. **Size (H1): a lead by the SPEC's rule, corrected after the results.** Against the default network with the same sigma scale: **+0.0045
   [+0.0013, +0.0077]** in h1 CRPSS, 5 of 5 folds, above zero only up to a common correlation of 0.16, and far from the bar for "beats"
   (+0.010). Against the network as served it is +0.0133, and about two thirds of that is one calibration scale.
4. **Direction (H2, H3): both fail by the SPEC's rule on set B.** L60 - default network +0.0128 [-0.0088, +0.0343], 3 of 5 folds; L60 -
   logistic on trailing returns +0.0147 [-0.0058, +0.0352], 5 of 5.

## Set B (5 folds; the default network with 3 seeds)

| | difference | mean | 95% | folds up | verdict | break-even correlation against 0 | against +0.010 |
|---|---|---|---|---|---|---|---|
| H1 | V120 - network as served, h1 CRPSS | +0.0133 | [+0.0095, +0.0172] | 5/5 | lead | 0.69 | none |
| H1, same scale | V120 - network with the scale | +0.0045 | [+0.0013, +0.0077] | 5/5 | lead (after the results) | 0.16 | none |
| H2 | L60 - network, mean AUC | +0.0128 | [-0.0088, +0.0343] | 3/5 | fails | - | - |
| H3 | L60 - logistic, mean AUC | +0.0147 | [-0.0058, +0.0352] | 5/5 | fails | - | - |

Pooled with set A (14 folds; nine of them designed the arms, so this is not a test): H1 with the same scale +0.0080 [+0.0051, +0.0110], 14 of
14, up to a correlation of 0.32; H2 +0.0128 [+0.0053, +0.0203], 11 of 14; H3 +0.0119 [+0.0047, +0.0191], 12 of 14. H2 and H3 stay above zero
only up to a correlation of about 0.12.

## The same scale for the network (`net_scale.py`, 03:33)

The SPEC gave every arm of this study one sigma scale per horizon, fitted on the calibration block, and compared it with the default
network as the project serves and scores it, with no scale. That is not like for like. The same cells with the same scale:

| h1 CRPSS | V120 | network as served | network, scaled | V120 - as served | V120 - scaled |
|---|---|---|---|---|---|
| set B, 5 folds (H1) | 0.1034 | 0.0901 | 0.0990 | +0.0133 [+0.0095, +0.0172] | **+0.0045 [+0.0013, +0.0077]**, 5/5 |
| set A, 9 folds | 0.0909 | 0.0735 | 0.0808 | +0.0174 [+0.0093, +0.0254] | +0.0100 [+0.0061, +0.0140], 9/9 |
| pooled, 14 folds | 0.0953 | 0.0794 | 0.0873 | +0.0159 [+0.0109, +0.0209] | **+0.0080 [+0.0051, +0.0110]**, 14/14 |

- HAR - network, 14 folds: +0.0158 as served, +0.0079 [+0.0049, +0.0109] with the scale, 14 of 14. V120 is at HAR's level (set B: 0.1034
  against 0.1037), not above it.
- **The scale alone is worth +0.0079 [+0.0031, +0.0126], 13 of 14 folds.** The scale that is best for CRPS is below 1 in 12 of 14 folds; the
  mean factor is 0.87. One number per horizon from the calibration block gives the gain, with no training. **It does not mean that the sigma is too
  wide** (corrected after `shape_s1`): as a standard deviation it is right (the moves divided by it have a root mean square of 1.01). For a
  heavy-tailed move a narrower Gaussian has the better CRPS, and its 99% interval then holds 96%.
- What stays: the network ranks and shapes the size of moves a little worse than a linear model of past volatility.

**What the other half is not.** SeriesNet's size part trained on squared price changes, as the default network is, reaches 0.0900 on set A;
trained on realised variance, 0.0908 (HAR 0.0904). So the training target explains 0.0007. What is left is the form of the head and its
inputs (`ind_skip_s2/stage1_size.py`, 14 folds, all with the scale: the network's seven context features with its softplus head 0.0915, with
an exponential head 0.0934, eighteen features and the exponential head 0.0952, HAR 0.0952, the network itself 0.0873).

## The 60-minute window (set A, exploratory): not resolved

| longest memory, bars | 15 | 30 | 60 | 120 | 240 | 480 | 960 | 1920 |
|---|---|---|---|---|---|---|---|---|
| direction, mean AUC, 9 folds | 0.5341 | 0.5364 | 0.5377 | 0.5366 | 0.5397 | 0.5379 | 0.5400 | 0.5380 |
| the same minus 60 bars, the 7 folds where every arm trained | -0.0065 | -0.0024 | | +0.0031 | +0.0077 | +0.0025 | +0.0024 | +0.0013 |
| size, h1 CRPSS, 9 folds | 0.0892 | 0.0902 | 0.0907 | 0.0909 | 0.0907 | 0.0908 | 0.0907 | 0.0906 |

- Direction: the arms of 120 bars and longer kept their starting weights on fold -2, and 240 on fold -3 (the early stop never saw a better
  epoch). On the seven other folds no length differs from 60 bars; the largest difference is 240 bars, +0.0077 [-0.0024, +0.0179].
- Size: from 60 bars on, the levels stay within 0.0003 of each other.
- For the window-free track (D-032, R6): nine folds cannot show a gain in direction below about 0.01.

## Planted markets (3 seeds, the folds of planted_indicator_v1)

| market | one-bar oracle | linear, textbook | boosting | SeriesNet, textbook periods | SeriesNet, learned periods and products | retention |
|---|---|---|---|---|---|---|
| X20 (4 folds) | 0.5832 | 0.5189 | 0.5669 | 0.5348 | **0.5765** | **0.92** |
| X35 (2 folds) | 0.6503 | 0.5599 | 0.6475 | 0.5717 | **0.6529** | **1.02** |
| R10 (3 folds) | 0.5399 | 0.5390 | 0.5319 | 0.5356 | 0.5344 | 0.86 |
| N0 (2 folds) | 0.5025 | 0.4897 | 0.5049 | 0.5000 | 0.4959 | - |

- Products - linear is positive on every fold: +0.037 to +0.075 on X20, +0.081 and +0.105 on X35.
  On X20 the mean difference is +0.058 [+0.028, +0.087], a t interval over its four folds; with folds and blocks of bars resampled it is [+0.037, +0.081]
  (`planted_boot.py`). X35 has two folds, too few for an interval.
- The oracle scores the next bar; it is not a ceiling at 10 to 20 minutes, so a retention of 1.02 is possible.
- On the market without a signal (N0) every arm kept its starting weights: the early stop refused to learn. That is a sound outcome of
  the training rule, not evidence about a trained model.

## What this suggests for the default network

- Its direction head behaves like its own 13-feature skip (0.5249 against 0.5273 on set A). A linear layer on 19 indicators reached 0.5382
  there, but on set B the same comparison fails (H2). The direct test inside the default network is NT-450 (`ind_skip_s2`).
- Its forecast of size should get one scale per horizon from the calibration block: about half of the gap to HAR (NT-438). The scaled number is good
  for CRPS only. It is about 15% below the standard deviation, so sizes, stops and probabilities of large moves need the unscaled one (`shape_s1`).
- Whether the default network can find a planted combination at all is `planted_indicator_v1`.

## Corrections (after the independent check)

1. **H1 was not like for like** (found here at 03:33, and by the check): the table above has both versions.
2. **"Undecided" became "fails"** for H2 and H3: the SPEC's rule knows no third word.
3. **Withdrawn sentences:**
   - "a learner that can find a combination finds none here": a gain below 0.008 is not excluded, and on fold -2 three arms kept their
     starting weights;
   - "longer memory than about an hour adds nothing": unresolved, and two folds had untrained arms;
   - "the network's variance should be trained on realised variance for the other half": this study's own arms contradict it;
   - "invents nothing on noise": nothing was trained there;
   - "no protected block was read": none was scored.
4. **A wrong column name:** the planted table's "L60's layer" is the linear layer with textbook periods of 7 to 55 bars.
5. **Added:** the break-even correlation against the verdict's own bar.

## Limits

- One market (Binance BTC/USDT, 2025-10 to 2026-09), one seed of L60 and V120; the folds lie in the same twelve months.
- Direction of this size does not pay: on Bitstamp's 2022 to 2025 the most confident 5% of a linear model's minutes earned -0.9 to +1.4 bps
  gross (`long_linear_s1`), against 20 bps of round-trip cost.
