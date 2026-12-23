# Evaluation report - dev split - run `20261223T095402Z-921d78c6-dirty-03c956f5-default_R10__f-6__s8-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9411 | 10422 | 10996 |
| n_eff of the scored moves (n scored // bars ahead) | 941 | 694 | 549 |
| true up-rate | 0.5139 | 0.5220 | 0.5184 |
| calls up (predicted up-rate) | 0.5245 | 0.4251 | 0.3711 |
| accuracy | 0.5093 | 0.5110 | 0.5139 |
| balanced accuracy | 0.5086 | 0.5144 | 0.5187 |
| precision (up) | 0.5221 | 0.5388 | 0.5435 |
| recall / sensitivity (up) | 0.5329 | 0.4388 | 0.3891 |
| specificity (down) | 0.4844 | 0.5899 | 0.6482 |
| F1 (up) | 0.5274 | 0.4837 | 0.4535 |
| MCC | 0.0173 | 0.0290 | 0.0386 |
| AUC | 0.5200 | 0.5178 | 0.5248 |
| AUC unmasked (every bar that moved, no deadband) | 0.5149 | 0.5161 | 0.5157 |
| Brier | 0.2507 | 0.2507 | 0.2504 |
| ECE (positive class) | 0.0245 | 0.0329 | 0.0313 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0220 | 0.0184 |
| TP / FP / TN / FN | 2577 / 2359 / 2216 / 2259 | 2387 / 2043 / 2939 / 3053 | 2218 / 1863 / 3433 / 3482 |
| Gaussian readout: calls up | 0.5364 | 0.6139 | 0.6844 |
| Gaussian readout: MCC | 0.0388 | 0.0286 | 0.0250 |
| Gaussian readout: AUC | 0.5193 | 0.5228 | 0.5174 |
| Gaussian readout: Brier | 0.2499 | 0.2494 | 0.2496 |
| Gaussian readout: ECE | 0.0148 | 0.0155 | 0.0085 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 77.84 | 96.06 | 111.45 |
| RMSE ($), raw heads | 78.45 | 97.68 | 115.00 |
| RMSE ($), zero prediction | 77.75 | 96.16 | 111.56 |
| MAE ($), served | 54.30 | 67.76 | 78.91 |
| MAE ($), raw heads | 54.73 | 69.36 | 82.54 |
| MAE ($), zero prediction | 54.31 | 67.87 | 78.96 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0024 | 0.0023 | 0.0019 |
| skill vs zero, raw heads | -0.0181 | -0.0318 | -0.0626 |
| EV, served | -0.0025 | 0.0015 | 0.0006 |
| EV, raw heads | -0.0184 | -0.0321 | -0.0573 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0029 | 0.0413 | 0.0350 |
| corr, Spearman, raw heads | 0.0387 | 0.0465 | 0.0415 |
| mean predicted ($), served | 0.18 | 1.41 | 2.87 |
| mean predicted ($), raw heads | 0.46 | 5.82 | 13.29 |
| mean realised ($) | 2.09 | 3.12 | 4.13 |
| share predicted up, raw heads | 0.5228 | 0.6140 | 0.6842 |
| share realised up | 0.5044 | 0.5132 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.3843 | 0.2428 | 0.2157 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 39.72 | 49.65 | 58.06 |
| CRPSS vs constant variance | 0.1548 | 0.1539 | 0.1546 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1603 | 0.1602 | 0.1635 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1561 | 0.1554 | 0.1583 |
| NLL | 5.6863 | 5.9112 | 6.0732 |
| PIT KS | 0.0501 | 0.0534 | 0.0583 |
| var / err^2 Spearman | 0.2742 | 0.2717 | 0.2393 |
| coverage of the 90% interval | 0.9188 | 0.9191 | 0.9139 |
| width of the 90% interval ($) | 257.28 | 323.24 | 380.84 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0362 | [-0.0032, 0.0732] | NOISE |
| h1 | 0.0066 | [-0.0343, 0.0509] | NOISE |
| h2 | -0.0067 | [-0.0545, 0.0386] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.384 / h1 0.243 / h2 0.216) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8523 | 0.6983 | 0.6128 |
| abs(d h1) <= abs(d h2) | 0.7824 | 0.7288 | 0.5892 |
| full chain h0 <= h1 <= h2 | 0.6589 | 0.4953 | 0.3349 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7714 | 0.7136 | 0.6675 | 0.5460 |
| expected if the two signs were independent | 0.5016 | 0.4807 | 0.4489 | 0.2838 |

- P(up) unanimity (all three horizons call the same side): 0.7719

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0173 vs 0.0076 (+0.0097): beats, noise (boot z +0.82) | 0.0290 vs 0.0223 (+0.0067): beats, noise (boot z +0.66) | 0.0386 vs 0.0173 (+0.0213): beats, noise (boot z +1.31) |
| logreg_lags | direction/auc | 0.5200 vs 0.5138 (+0.0062): beats, noise (boot z +1.06) | 0.5178 vs 0.5123 (+0.0055): beats, noise (boot z +1.12) | 0.5248 vs 0.5119 (+0.0129): beats, noise (boot z +1.85) |
| logreg_lags | direction/brier | 0.2507 vs 0.2498 (-0.0009): does not beat, noise (DM z -1.49) | 0.2507 vs 0.2500 (-0.0007): does not beat, noise (DM z -1.39) | 0.2504 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/ece_pos | 0.0245 vs 0.0147 (-0.0098): does not beat, noise (boot z -1.83) | 0.0329 vs 0.0238 (-0.0091): does not beat, significantly worse (boot z -2.65) | 0.0313 vs 0.0189 (-0.0124): does not beat, noise (boot z -1.95) |
| logreg_lags | direction/acc | 0.5093 vs 0.5042 (+0.0051): beats, noise (DM z +0.86) | 0.5110 vs 0.5087 (+0.0023): beats, noise (DM z +0.46) | 0.5139 vs 0.5078 (+0.0061): beats, noise (DM z +0.70) |
| logreg_lags | direction/bal_acc | 0.5086 vs 0.5038 (+0.0048): beats, noise (boot z +0.82) | 0.5144 vs 0.5111 (+0.0033): beats, noise (boot z +0.65) | 0.5187 vs 0.5087 (+0.0100): beats, noise (boot z +1.25) |
| contrarian | direction/mcc | 0.0173 vs 0.0235 (-0.0062): does not beat, noise (boot z -0.31) | 0.0290 vs 0.0015 (+0.0275): beats, noise (boot z +1.20) | 0.0386 vs 0.0141 (+0.0246): beats, noise (boot z +1.07) |
| contrarian | direction/auc | 0.5200 vs 0.5143 (+0.0057): beats, noise (boot z +0.51) | 0.5178 vs 0.5068 (+0.0110): beats, noise (boot z +0.92) | 0.5248 vs 0.5114 (+0.0134): beats, noise (boot z +1.24) |
| contrarian | direction/brier | 0.2507 vs 0.2498 (-0.0009): does not beat, noise (DM z -1.12) | 0.2507 vs 0.2500 (-0.0007): does not beat, noise (DM z -0.88) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.43) |
| contrarian | direction/ece_pos | 0.0245 vs 0.0149 (-0.0095): does not beat, noise (boot z -1.04) | 0.0329 vs 0.0238 (-0.0091): does not beat, noise (boot z -1.38) | 0.0313 vs 0.0186 (-0.0127): does not beat, noise (boot z -1.77) |
| contrarian | direction/acc | 0.5093 vs 0.5112 (-0.0019): does not beat, noise (DM z -0.19) | 0.5110 vs 0.5002 (+0.0108): beats, noise (DM z +1.01) | 0.5139 vs 0.5075 (+0.0065): beats, noise (DM z +0.55) |
| contrarian | direction/bal_acc | 0.5086 vs 0.5117 (-0.0031): does not beat, noise (boot z -0.31) | 0.5144 vs 0.5007 (+0.0136): beats, noise (boot z +1.19) | 0.5187 vs 0.5070 (+0.0116): beats, noise (boot z +1.03) |
| class_prior | direction/mcc | 0.0173 vs 0.0000 (+0.0173): beats, noise (boot z +0.71) | 0.0290 vs 0.0000 (+0.0290): beats, noise (boot z +1.08) | 0.0386 vs 0.0000 (+0.0386): beats, noise (boot z +1.29) |
| class_prior | direction/auc | 0.5200 vs 0.5000 (+0.0200): beats, noise (boot z +1.27) | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.03) | 0.5248 vs 0.5000 (+0.0248): beats, noise (boot z +1.32) |
| class_prior | direction/brier | 0.2507 vs 0.2500 (-0.0006): does not beat, noise (DM z -0.56) | 0.2507 vs 0.2501 (-0.0007): does not beat, noise (DM z -0.59) | 0.2504 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.27) |
| class_prior | direction/ece_pos | 0.0245 vs 0.0153 (-0.0092): does not beat, noise (boot z -0.78) | 0.0329 vs 0.0234 (-0.0095): does not beat, noise (boot z -1.34) | 0.0313 vs 0.0190 (-0.0123): does not beat, noise (boot z -1.87) |
| class_prior | direction/acc | 0.5093 vs 0.4861 (+0.0232): beats, noise (DM z +1.20) | 0.5110 vs 0.4780 (+0.0330): beats, noise (DM z +1.69) | 0.5139 vs 0.4816 (+0.0323): beats, noise (DM z +1.61) |
| class_prior | direction/bal_acc | 0.5086 vs 0.5000 (+0.0086): beats, noise (boot z +0.71) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.07) | 0.5187 vs 0.5000 (+0.0187): beats, noise (boot z +1.29) |
| zero_delta | delta/rmse | 77.84 vs 77.75 (-0.09, -0.12%): does not beat, noise (DM z -0.80) | 96.06 vs 96.16 (+0.11, +0.11%): beats, noise (DM z +0.73) | 111.45 vs 111.56 (+0.10, +0.09%): beats, noise (DM z +0.44) |
| zero_delta | delta/mae | 54.30 vs 54.31 (+0.01, +0.02%): beats, noise (DM z +0.16) | 67.76 vs 67.87 (+0.10, +0.15%): beats, noise (DM z +0.82) | 78.91 vs 78.96 (+0.05, +0.06%): beats, noise (DM z +0.26) |
| mean_delta | delta/rmse | 77.84 vs 77.77 (-0.07, -0.09%): does not beat, noise (DM z -0.60) | 96.06 vs 96.20 (+0.15, +0.15%): beats, noise (DM z +0.91) | 111.45 vs 111.61 (+0.16, +0.14%): beats, noise (DM z +0.62) |
| mean_delta | delta/mae | 54.30 vs 54.32 (+0.02, +0.04%): beats, noise (DM z +0.27) | 67.76 vs 67.90 (+0.14, +0.20%): beats, noise (DM z +1.00) | 78.91 vs 79.00 (+0.09, +0.12%): beats, noise (DM z +0.45) |
| const_var | variance/crps | 39.72 vs 47.00 (+7.27, +15.48%): beats (DM z +27.82) | 49.65 vs 58.68 (+9.03, +15.39%): beats (DM z +24.55) | 58.06 vs 68.68 (+10.62, +15.46%): beats (DM z +21.19) |
| const_var | variance/nll | 5.6863 vs 6.0012 (+0.3149): beats (DM z +14.19) | 5.9112 vs 6.2231 (+0.3119): beats (DM z +14.03) | 6.0732 vs 6.3819 (+0.3087): beats (DM z +12.03) |
| const_var | variance/pit_ks | 0.0501 vs 0.1848 (+0.1347): beats (boot z +26.38) | 0.0534 vs 0.1850 (+0.1315): beats (boot z +22.39) | 0.0583 vs 0.1869 (+0.1285): beats (boot z +18.51) |
| const_var | variance/corr_var_err2_spearman | 0.2742 vs 0.0000 (+0.2742): beats (boot z +11.44) | 0.2717 vs 0.0000 (+0.2717): beats (boot z +10.12) | 0.2393 vs 0.0000 (+0.2393): beats (boot z +7.99) |
| rv_gauss | variance/crps | 39.72 vs 39.66 (-0.06, -0.15%): does not beat, noise (DM z -0.66) | 49.65 vs 49.56 (-0.09, -0.18%): does not beat, noise (DM z -0.55) | 58.06 vs 57.81 (-0.26, -0.44%): does not beat, noise (DM z -1.11) |
| rv_gauss | variance/nll | 5.6863 vs 5.7088 (+0.0225): beats, noise (DM z +1.62) | 5.9112 vs 5.9303 (+0.0191): beats, noise (DM z +1.11) | 6.0732 vs 6.0828 (+0.0096): beats, noise (DM z +0.51) |
| rv_gauss | variance/pit_ks | 0.0501 vs 0.0181 (-0.0320): does not beat, significantly worse (boot z -5.84) | 0.0534 vs 0.0221 (-0.0313): does not beat, significantly worse (boot z -4.28) | 0.0583 vs 0.0267 (-0.0316): does not beat, significantly worse (boot z -4.26) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2742 vs 0.2885 (-0.0144): does not beat, noise (boot z -1.66) | 0.2717 vs 0.2788 (-0.0072): does not beat, noise (boot z -0.68) | 0.2393 vs 0.2711 (-0.0318): does not beat, noise (boot z -1.87) |
| har | variance/crps | 39.72 vs 39.46 (-0.26, -0.66%): does not beat, significantly worse (DM z -3.50) | 49.65 vs 49.28 (-0.37, -0.75%): does not beat, significantly worse (DM z -2.86) | 58.06 vs 57.45 (-0.61, -1.07%): does not beat, significantly worse (DM z -3.36) |
| har | variance/nll | 5.6863 vs 5.6852 (-0.0011): does not beat, noise (DM z -0.11) | 5.9112 vs 5.9043 (-0.0069): does not beat, noise (DM z -0.55) | 6.0732 vs 6.0544 (-0.0188): does not beat, noise (DM z -1.43) |
| har | variance/pit_ks | 0.0501 vs 0.0226 (-0.0275): does not beat, significantly worse (boot z -8.25) | 0.0534 vs 0.0261 (-0.0273): does not beat, significantly worse (boot z -4.50) | 0.0583 vs 0.0347 (-0.0236): does not beat, significantly worse (boot z -3.58) |
| har | variance/corr_var_err2_spearman | 0.2742 vs 0.3008 (-0.0266): does not beat, significantly worse (boot z -3.28) | 0.2717 vs 0.2959 (-0.0242): does not beat, significantly worse (boot z -2.56) | 0.2393 vs 0.2938 (-0.0544): does not beat, significantly worse (boot z -3.60) |

## Backtest (costs included)

- n_trades: 398
- total_return: 0.0961
- sharpe_net: 14.8245
- sharpe_gross: 14.8245
- sortino: 22.3207
- max_drawdown: 0.0174
- hit_rate: 0.5251
- hit_rate_gross: 0.5251
- profit_factor: 1.3755
- avg_hold_bars: 12.8492
- exposure: 0.3444
- turnover: 843.0556
- fees_paid: 0.0000
- traded_notional: 8430798.8551
- breakeven_cost_bps: 2.2803
- gross_edge_per_trade_bps: 2.3246
- costs_paid: 0.0000
- gross_pnl: 961.2290
- net_pnl: 961.2290

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 29.4577, indicator 129.9747 (clip 20).
Clipped steps over the run: main 7.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 29.4577 / 4.2799 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3914.0000 / 4214.0000 / 4333.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4835 / 2.3949 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3927.0000 / 4217.0000 / 4334.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8012 / 1.5954 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3865.0000 / 4179.0000 / 4265.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.7817 / 17.9805 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 5019.0000 / 5177.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.0072 / 49.0774 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3961.0000 / 4202.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 28.2068 / 129.9747 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3926.0000 / 4170.0000 / 4308.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.5343 / 64.0200 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4083.0000 / 4314.0000 / 4451.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 13.4107 / 59.3836 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3942.0000 / 4165.0000 / 4278.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 25.5012 / 48.5345 | 5.0000 / 4.0000 | 11.6% / 9.3% | 0.0000 | 3917.0000 / 4200.0000 / 4344.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.663 (corr skip/tower=0.459), h1=0.793 (corr skip/tower=0.429), h2=0.662 (corr skip/tower=0.450).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2798, long_above 0.5385, short_below 0.4463, median 0.4992. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +9.61% | +14.82 | +1.74% | 398 |
| buy and hold | +6.02% | +6.78 | +5.09% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.72% .. +4.62%) | -0.34% | -0.66 | | |

The random null enters at the strategy's rate (0.0409 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 99% on net Sharpe and 100% on gross return.
