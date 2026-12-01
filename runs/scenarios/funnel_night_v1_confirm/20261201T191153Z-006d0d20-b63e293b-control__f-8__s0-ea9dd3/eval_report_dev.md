# Evaluation report - dev split - run `20261201T191153Z-006d0d20-b63e293b-control__f-8__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.4181 | 0.2869 | 0.4355 |
| accuracy | 0.4976 | 0.5411 | 0.5325 |
| balanced accuracy | 0.4957 | 0.5368 | 0.5316 |
| precision (up) | 0.4832 | 0.5539 | 0.5285 |
| recall / sensitivity (up) | 0.4137 | 0.3245 | 0.4675 |
| specificity (down) | 0.5777 | 0.7491 | 0.5956 |
| F1 (up) | 0.4457 | 0.4093 | 0.4961 |
| MCC | -0.0087 | 0.0813 | 0.0636 |
| AUC | 0.4902 | 0.5557 | 0.5366 |
| Brier | 0.2500 | 0.2485 | 0.2496 |
| ECE (positive class) | 0.0116 | 0.0232 | 0.0217 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 2056 / 2199 / 3008 / 2914 | 1751 / 1410 / 4210 / 3645 | 2662 / 2375 / 3498 / 3032 |
| Gaussian readout: calls up | 0.5667 | 0.1864 | 0.3272 |
| Gaussian readout: MCC | 0.0407 | 0.0645 | 0.0722 |
| Gaussian readout: AUC | 0.5242 | 0.5382 | 0.5493 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2494 |
| Gaussian readout: ECE | 0.0148 | 0.0301 | 0.0299 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.83 | 178.59 | 203.11 |
| RMSE ($), raw heads | 147.05 | 178.65 | 203.66 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.05 | 111.80 | 128.76 |
| MAE ($), raw heads | 91.16 | 111.72 | 128.75 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0002 | 0.0017 |
| skill vs zero, raw heads | -0.0026 | -0.0004 | -0.0038 |
| EV, served | 0.0004 | 0.0002 | 0.0016 |
| EV, raw heads | -0.0023 | 0.0005 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0265 | 0.0365 | 0.0577 |
| corr, Spearman, raw heads | 0.0398 | 0.0599 | 0.0887 |
| mean predicted ($), served | 0.19 | -0.32 | -0.65 |
| mean predicted ($), raw heads | 1.45 | -8.45 | -5.97 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.5703 | 0.1825 | 0.3165 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.1309 | 0.0380 | 0.1094 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.18 | 86.73 | 99.84 |
| CRPSS vs constant variance | 0.0755 | 0.0791 | 0.0769 |
| NLL | 6.4160 | 6.6978 | 6.8802 |
| PIT KS | 0.1090 | 0.0778 | 0.0701 |
| var / err^2 Spearman | 0.2163 | 0.2205 | 0.2020 |
| coverage of the 90% interval | 0.8984 | 0.8979 | 0.8960 |
| width of the 90% interval ($) | 398.73 | 494.95 | 570.73 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0052 | [-0.0335, 0.0231] | NOISE |
| h1 | 0.0295 | [-0.0044, 0.0675] | NOISE |
| h2 | 0.0097 | [-0.0274, 0.0403] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.131 / h1 0.038 / h2 0.109) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6181 | 0.2008 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.8124 | 0.9587 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.4839 | 0.1920 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4151 | 0.7319 | 0.7137 | 0.2265 |
| expected if the two signs were independent | 0.4842 | 0.6437 | 0.5289 | 0.1912 |

- P(up) unanimity (all three horizons call the same side): 0.5091

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0087 vs 0.0858 (-0.0945): does not beat, significantly worse (boot z -4.08) | 0.0813 vs 0.0813 (+0.0001): beats, noise (boot z +0.00) | 0.0636 vs 0.0696 (-0.0060): does not beat, noise (boot z -0.28) |
| logreg_lags | direction/auc | 0.4902 vs 0.5660 (-0.0758): does not beat, significantly worse (boot z -4.69) | 0.5557 vs 0.5574 (-0.0016): does not beat, noise (boot z -0.14) | 0.5366 vs 0.5612 (-0.0245): does not beat, noise (boot z -1.88) |
| logreg_lags | direction/brier | 0.2500 vs 0.2481 (-0.0019): does not beat, significantly worse (DM z -3.95) | 0.2485 vs 0.2481 (-0.0004): does not beat, noise (DM z -1.03) | 0.2496 vs 0.2483 (-0.0013): does not beat, significantly worse (DM z -2.36) |
| logreg_lags | direction/ece_pos | 0.0116 vs 0.0234 (+0.0118): beats, noise (boot z +1.40) | 0.0232 vs 0.0198 (-0.0034): does not beat, noise (boot z -0.40) | 0.0217 vs 0.0159 (-0.0059): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/acc | 0.4976 vs 0.5401 (-0.0425): does not beat, significantly worse (DM z -3.47) | 0.5411 vs 0.5389 (+0.0022): beats, noise (DM z +0.25) | 0.5325 vs 0.5330 (-0.0004): does not beat, noise (DM z -0.03) |
| logreg_lags | direction/bal_acc | 0.4957 vs 0.5326 (-0.0369): does not beat, significantly worse (boot z -3.55) | 0.5368 vs 0.5330 (+0.0038): beats, noise (boot z +0.43) | 0.5316 vs 0.5286 (+0.0030): beats, noise (boot z +0.29) |
| class_prior | direction/mcc | -0.0087 vs 0.0000 (-0.0087): does not beat, noise (boot z -0.42) | 0.0813 vs 0.0000 (+0.0813): beats (boot z +3.35) | 0.0636 vs 0.0000 (+0.0636): beats (boot z +2.61) |
| class_prior | direction/auc | 0.4902 vs 0.5000 (-0.0098): does not beat, noise (boot z -0.73) | 0.5557 vs 0.5000 (+0.0557): beats (boot z +3.63) | 0.5366 vs 0.5000 (+0.0366): beats (boot z +2.32) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.56) | 0.2485 vs 0.2499 (+0.0014): beats (DM z +2.79) | 0.2496 vs 0.2499 (+0.0004): beats, noise (DM z +0.79) |
| class_prior | direction/ece_pos | 0.0116 vs 0.0013 (-0.0104): does not beat, noise (boot z -1.58) | 0.0232 vs 0.0006 (-0.0225): does not beat, noise (boot z -1.90) | 0.0217 vs 0.0003 (-0.0215): does not beat, noise (boot z -1.86) |
| class_prior | direction/acc | 0.4976 vs 0.5116 (-0.0141): does not beat, noise (DM z -1.02) | 0.5411 vs 0.5102 (+0.0310): beats (DM z +2.46) | 0.5325 vs 0.5077 (+0.0248): beats, noise (DM z +1.40) |
| class_prior | direction/bal_acc | 0.4957 vs 0.5000 (-0.0043): does not beat, noise (boot z -0.42) | 0.5368 vs 0.5000 (+0.0368): beats (boot z +3.36) | 0.5316 vs 0.5000 (+0.0316): beats (boot z +2.61) |
| zero_delta | delta/rmse | 146.83 vs 146.86 (+0.03, +0.02%): beats, noise (DM z +0.80) | 178.59 vs 178.61 (+0.02, +0.01%): beats, noise (DM z +1.60) | 203.11 vs 203.27 (+0.17, +0.08%): beats, noise (DM z +1.79) |
| zero_delta | delta/mae | 91.05 vs 91.11 (+0.06, +0.06%): beats (DM z +2.06) | 111.80 vs 111.83 (+0.03, +0.03%): beats (DM z +2.73) | 128.76 vs 129.04 (+0.27, +0.21%): beats (DM z +3.74) |
| mean_delta | delta/rmse | 146.83 vs 146.88 (+0.05, +0.04%): beats, noise (DM z +0.43) | 178.59 vs 178.66 (+0.06, +0.04%): beats, noise (DM z +0.33) | 203.11 vs 203.34 (+0.24, +0.12%): beats, noise (DM z +0.79) |
| mean_delta | delta/mae | 91.05 vs 91.16 (+0.11, +0.12%): beats, noise (DM z +1.13) | 111.80 vs 111.89 (+0.09, +0.08%): beats, noise (DM z +0.56) | 128.76 vs 129.17 (+0.40, +0.31%): beats, noise (DM z +1.63) |
| const_var | variance/crps | 71.18 vs 76.99 (+5.82, +7.55%): beats (DM z +16.18) | 86.73 vs 94.18 (+7.45, +7.91%): beats (DM z +10.56) | 99.84 vs 108.15 (+8.32, +7.69%): beats (DM z +8.80) |
| const_var | variance/nll | 6.4160 vs 6.4903 (+0.0743): beats, noise (DM z +1.17) | 6.6978 vs 6.6867 (-0.0111): does not beat, noise (DM z -0.10) | 6.8802 vs 6.8194 (-0.0608): does not beat, noise (DM z -0.43) |
| const_var | variance/pit_ks | 0.1090 vs 0.1575 (+0.0486): beats (boot z +6.79) | 0.0778 vs 0.1581 (+0.0803): beats (boot z +8.35) | 0.0701 vs 0.1590 (+0.0889): beats (boot z +8.67) |
| const_var | variance/corr_var_err2_spearman | 0.2163 vs 0.0000 (+0.2163): beats (boot z +8.85) | 0.2205 vs 0.0000 (+0.2205): beats (boot z +8.41) | 0.2020 vs 0.0000 (+0.2020): beats (boot z +7.05) |

## Backtest (costs included)

- n_trades: 365
- total_return: 0.0836
- sharpe_net: 10.1507
- sharpe_gross: 10.1507
- sortino: 14.7390
- max_drawdown: 0.0489
- hit_rate: 0.6027
- hit_rate_gross: 0.6027
- profit_factor: 1.2918
- avg_hold_bars: 11.6137
- exposure: 0.2854
- turnover: 750.2283
- fees_paid: 0.0000
- traded_notional: 7501508.8387
- breakeven_cost_bps: 2.2280
- gross_edge_per_trade_bps: 2.2286
- costs_paid: 0.0000
- gross_pnl: 835.6599
- net_pnl: 835.6599

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 79.7347, indicator 140.0966 (clip 20).
Clipped steps over the run: main 7.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.8124 / 19.4887 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3398.0000 / 3649.0000 / 3879.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 20.4474 / 107.0685 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3382.0000 / 3632.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 11.8486 / 79.8315 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3359.0000 / 3696.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.2104 / 16.6759 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4043.0000 / 4389.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.3231 / 36.9100 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3382.0000 / 3620.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.2241 / 140.0966 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3324.0000 / 3640.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 29.8501 / 31.5520 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3544.0000 / 3802.0000 / 3966.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 79.7347 / 130.5940 | 3.0000 / 9.0000 | 7.0% / 20.9% | 0.0000 | 3377.0000 / 3634.0000 / 3780.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.306 (corr skip/tower=-0.883), h1=0.548 (corr skip/tower=-0.019), h2=0.229 (corr skip/tower=-0.670).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4716, long_above 0.5231, short_below 0.4766, median 0.4942. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.36% | +10.15 | +4.89% | 365 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.48% .. +7.58%) | +0.87% | +1.19 | | |

The random null enters at the strategy's rate (0.0344 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 94% on net Sharpe and 96% on gross return.
