# Evaluation report - dev split - run `20261223T130508Z-9983130b-dirty-4f6612e5-default_S20__f-7__s13-990c2c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9903 | 10685 | 11358 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 712 | 567 |
| true up-rate | 0.4902 | 0.4794 | 0.4790 |
| calls up (predicted up-rate) | 0.7806 | 0.6589 | 0.8761 |
| accuracy | 0.5032 | 0.5040 | 0.4856 |
| balanced accuracy | 0.5087 | 0.5106 | 0.5014 |
| precision (up) | 0.4957 | 0.4874 | 0.4799 |
| recall / sensitivity (up) | 0.7895 | 0.6699 | 0.8776 |
| specificity (down) | 0.2280 | 0.3512 | 0.1252 |
| F1 (up) | 0.6090 | 0.5642 | 0.6205 |
| MCC | 0.0210 | 0.0222 | 0.0043 |
| AUC | 0.5169 | 0.5180 | 0.5180 |
| AUC unmasked (every bar that moved, no deadband) | 0.5113 | 0.5174 | 0.5138 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0189 | 0.0239 | 0.0227 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0098 | 0.0206 | 0.0210 |
| TP / FP / TN / FN | 3832 / 3898 / 1151 / 1022 | 3431 / 3609 / 1954 / 1691 | 4775 / 5176 / 741 / 666 |
| Gaussian readout: calls up | 0.7168 | 0.4129 | 0.5836 |
| Gaussian readout: MCC | -0.0014 | 0.0236 | -0.0104 |
| Gaussian readout: AUC | 0.5125 | 0.5092 | 0.4963 |
| Gaussian readout: Brier | 0.2503 | 0.2498 | 0.2501 |
| Gaussian readout: ECE | 0.0309 | 0.0194 | 0.0226 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 306.86 | 390.04 | 457.24 |
| RMSE ($), raw heads | 307.17 | 394.33 | 467.38 |
| RMSE ($), zero prediction | 307.79 | 390.37 | 457.39 |
| MAE ($), served | 196.11 | 245.59 | 290.22 |
| MAE ($), raw heads | 197.40 | 251.88 | 301.80 |
| MAE ($), zero prediction | 196.10 | 245.74 | 290.18 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0060 | 0.0017 | 0.0006 |
| skill vs zero, raw heads | 0.0040 | -0.0204 | -0.0442 |
| EV, served | 0.0065 | 0.0017 | 0.0007 |
| EV, raw heads | 0.0061 | -0.0203 | -0.0409 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0849 | 0.0592 | 0.0270 |
| corr, Spearman, raw heads | 0.0147 | 0.0193 | -0.0133 |
| mean predicted ($), served | 6.69 | -0.29 | 2.11 |
| mean predicted ($), raw heads | 13.72 | -3.77 | 25.73 |
| mean realised ($) | -0.10 | -0.19 | -0.26 |
| share predicted up, raw heads | 0.7315 | 0.4056 | 0.5801 |
| share realised up | 0.4939 | 0.4857 | 0.4822 |
| shrink beta (served = beta x raw, fit on cal) | 0.4875 | 0.0782 | 0.0819 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 148.97 | 189.48 | 222.83 |
| CRPSS vs constant variance | 0.1207 | 0.1135 | 0.1094 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1270 | 0.1260 | 0.1209 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1169 | 0.1155 | 0.1099 |
| NLL | 7.1131 | 7.3781 | 7.6141 |
| PIT KS | 0.0710 | 0.0842 | 0.0761 |
| var / err^2 Spearman | 0.2898 | 0.2597 | 0.2417 |
| coverage of the 90% interval | 0.8881 | 0.8956 | 0.8982 |
| width of the 90% interval ($) | 889.58 | 1156.65 | 1365.29 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0030 | [-0.0272, 0.0384] | NOISE |
| h1 | -0.0048 | [-0.0341, 0.0326] | NOISE |
| h2 | 0.0002 | [-0.0408, 0.0464] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.487 / h1 0.078 / h2 0.082) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7182 | 0.2001 | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.5590 | 0.5748 | 0.5820 |
| full chain h0 <= h1 <= h2 | 0.3321 | 0.0601 | 0.3139 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7090 | 0.5842 | 0.6372 | 0.3583 |
| expected if the two signs were independent | 0.6304 | 0.4739 | 0.5598 | 0.2691 |

- P(up) unanimity (all three horizons call the same side): 0.7140

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0210 vs 0.0308 (-0.0098): does not beat, noise (boot z -0.64) | 0.0222 vs 0.0059 (+0.0163): beats, noise (boot z +0.59) | 0.0043 vs 0.0178 (-0.0135): does not beat, noise (boot z -0.69) |
| logreg_lags | direction/auc | 0.5169 vs 0.5187 (-0.0018): does not beat, noise (boot z -0.22) | 0.5180 vs 0.5242 (-0.0062): does not beat, noise (boot z -0.49) | 0.5180 vs 0.5203 (-0.0023): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/brier | 0.2499 vs 0.2498 (-0.0001): does not beat, noise (DM z -0.41) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.29) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.05) |
| logreg_lags | direction/ece_pos | 0.0189 vs 0.0194 (+0.0005): beats, noise (boot z +0.17) | 0.0239 vs 0.0325 (+0.0086): beats, noise (boot z +1.46) | 0.0227 vs 0.0332 (+0.0105): beats (boot z +2.30) |
| logreg_lags | direction/acc | 0.5032 vs 0.5071 (-0.0039): does not beat, noise (DM z -0.63) | 0.5040 vs 0.4869 (+0.0171): beats, noise (DM z +1.37) | 0.4856 vs 0.4915 (-0.0059): does not beat, noise (DM z -0.90) |
| logreg_lags | direction/bal_acc | 0.5087 vs 0.5127 (-0.0040): does not beat, noise (boot z -0.63) | 0.5106 vs 0.5020 (+0.0085): beats, noise (boot z +0.75) | 0.5014 vs 0.5063 (-0.0049): does not beat, noise (boot z -0.72) |
| contrarian | direction/mcc | 0.0210 vs 0.0049 (+0.0161): beats, noise (boot z +0.61) | 0.0222 vs -0.0444 (+0.0667): beats (boot z +2.08) | 0.0043 vs -0.0353 (+0.0395): beats, noise (boot z +1.46) |
| contrarian | direction/auc | 0.5169 vs 0.4863 (+0.0306): beats, noise (boot z +1.95) | 0.5180 vs 0.5226 (-0.0046): does not beat, noise (boot z -0.25) | 0.5180 vs 0.5158 (+0.0022): beats, noise (boot z +0.11) |
| contrarian | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.69) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.91) | 0.2500 vs 0.2507 (+0.0006): beats, noise (DM z +1.76) |
| contrarian | direction/ece_pos | 0.0189 vs 0.0176 (-0.0013): does not beat, noise (boot z -0.41) | 0.0239 vs 0.0368 (+0.0129): beats, noise (boot z +1.93) | 0.0227 vs 0.0379 (+0.0152): beats (boot z +2.00) |
| contrarian | direction/acc | 0.5032 vs 0.4924 (+0.0108): beats, noise (DM z +1.14) | 0.5040 vs 0.4733 (+0.0307): beats (DM z +2.11) | 0.4856 vs 0.4735 (+0.0122): beats, noise (DM z +1.71) |
| contrarian | direction/bal_acc | 0.5087 vs 0.5011 (+0.0076): beats, noise (boot z +0.85) | 0.5106 vs 0.4928 (+0.0178): beats, noise (boot z +1.57) | 0.5014 vs 0.4924 (+0.0090): beats, noise (boot z +1.32) |
| class_prior | direction/mcc | 0.0210 vs 0.0000 (+0.0210): beats, noise (boot z +1.06) | 0.0222 vs 0.0000 (+0.0222): beats, noise (boot z +0.98) | 0.0043 vs 0.0000 (+0.0043): beats, noise (boot z +0.20) |
| class_prior | direction/auc | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.27) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.19) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.13) |
| class_prior | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +0.99) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +1.83) | 0.2500 vs 0.2506 (+0.0005): beats, noise (DM z +1.70) |
| class_prior | direction/ece_pos | 0.0189 vs 0.0176 (-0.0013): does not beat, noise (boot z -0.47) | 0.0239 vs 0.0303 (+0.0064): beats, noise (boot z +1.22) | 0.0227 vs 0.0315 (+0.0087): beats, noise (boot z +1.75) |
| class_prior | direction/acc | 0.5032 vs 0.4902 (+0.0130): beats, noise (DM z +1.37) | 0.5040 vs 0.4794 (+0.0246): beats, noise (DM z +1.65) | 0.4856 vs 0.4790 (+0.0066): beats, noise (DM z +0.80) |
| class_prior | direction/bal_acc | 0.5087 vs 0.5000 (+0.0087): beats, noise (boot z +1.06) | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +0.98) | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.20) |
| zero_delta | delta/rmse | 306.86 vs 307.79 (+0.93, +0.30%): beats, noise (DM z +1.07) | 390.04 vs 390.37 (+0.33, +0.08%): beats, noise (DM z +1.41) | 457.24 vs 457.39 (+0.15, +0.03%): beats, noise (DM z +0.45) |
| zero_delta | delta/mae | 196.11 vs 196.10 (-0.01, -0.01%): does not beat, noise (DM z -0.04) | 245.59 vs 245.74 (+0.15, +0.06%): beats, noise (DM z +1.12) | 290.22 vs 290.18 (-0.04, -0.01%): does not beat, noise (DM z -0.20) |
| mean_delta | delta/rmse | 306.86 vs 307.85 (+0.99, +0.32%): beats, noise (DM z +1.24) | 390.04 vs 390.48 (+0.44, +0.11%): beats, noise (DM z +1.58) | 457.24 vs 457.55 (+0.31, +0.07%): beats, noise (DM z +0.85) |
| mean_delta | delta/mae | 196.11 vs 196.25 (+0.13, +0.07%): beats, noise (DM z +0.44) | 245.59 vs 246.16 (+0.57, +0.23%): beats (DM z +2.29) | 290.22 vs 290.82 (+0.61, +0.21%): beats, noise (DM z +1.91) |
| const_var | variance/crps | 148.97 vs 169.41 (+20.44, +12.07%): beats (DM z +19.64) | 189.48 vs 213.74 (+24.25, +11.35%): beats (DM z +16.88) | 222.83 vs 250.19 (+27.36, +10.94%): beats (DM z +13.36) |
| const_var | variance/nll | 7.1131 vs 7.2590 (+0.1459): beats (DM z +2.42) | 7.3781 vs 7.4928 (+0.1147): beats, noise (DM z +1.41) | 7.6141 vs 7.6468 (+0.0327): beats, noise (DM z +0.26) |
| const_var | variance/pit_ks | 0.0710 vs 0.1783 (+0.1073): beats (boot z +18.66) | 0.0842 vs 0.1801 (+0.0958): beats (boot z +16.32) | 0.0761 vs 0.1794 (+0.1033): beats (boot z +14.41) |
| const_var | variance/corr_var_err2_spearman | 0.2898 vs 0.0000 (+0.2898): beats (boot z +13.88) | 0.2597 vs 0.0000 (+0.2597): beats (boot z +10.71) | 0.2417 vs 0.0000 (+0.2417): beats (boot z +8.64) |
| rv_gauss | variance/crps | 148.97 vs 149.60 (+0.63, +0.42%): beats, noise (DM z +1.26) | 189.48 vs 189.04 (-0.44, -0.23%): does not beat, noise (DM z -0.55) | 222.83 vs 222.70 (-0.13, -0.06%): does not beat, noise (DM z -0.13) |
| rv_gauss | variance/nll | 7.1131 vs 7.3907 (+0.2776): beats (DM z +4.45) | 7.3781 vs 7.7946 (+0.4165): beats (DM z +3.41) | 7.6141 vs 8.0180 (+0.4040): beats (DM z +3.34) |
| rv_gauss | variance/pit_ks | 0.0710 vs 0.0390 (-0.0319): does not beat, significantly worse (boot z -3.06) | 0.0842 vs 0.0430 (-0.0412): does not beat, significantly worse (boot z -4.07) | 0.0761 vs 0.0433 (-0.0328): does not beat, significantly worse (boot z -2.77) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2898 vs 0.2495 (+0.0403): beats (boot z +3.21) | 0.2597 vs 0.2169 (+0.0428): beats (boot z +3.10) | 0.2417 vs 0.2076 (+0.0341): beats (boot z +2.25) |
| har | variance/crps | 148.97 vs 147.89 (-1.08, -0.73%): does not beat, significantly worse (DM z -2.46) | 189.48 vs 186.80 (-2.68, -1.44%): does not beat, significantly worse (DM z -3.86) | 222.83 vs 219.93 (-2.90, -1.32%): does not beat, significantly worse (DM z -3.22) |
| har | variance/nll | 7.1131 vs 7.2131 (+0.1000): beats (DM z +2.48) | 7.3781 vs 7.5612 (+0.1831): beats (DM z +2.25) | 7.6141 vs 7.7592 (+0.1452): beats (DM z +2.15) |
| har | variance/pit_ks | 0.0710 vs 0.0309 (-0.0400): does not beat, significantly worse (boot z -4.78) | 0.0842 vs 0.0350 (-0.0493): does not beat, significantly worse (boot z -6.69) | 0.0761 vs 0.0348 (-0.0413): does not beat, significantly worse (boot z -5.18) |
| har | variance/corr_var_err2_spearman | 0.2898 vs 0.2979 (-0.0081): does not beat, noise (boot z -0.79) | 0.2597 vs 0.2649 (-0.0051): does not beat, noise (boot z -0.42) | 0.2417 vs 0.2535 (-0.0118): does not beat, noise (boot z -0.84) |

## Backtest (costs included)

- n_trades: 600
- total_return: 0.1960
- sharpe_net: 22.0934
- sharpe_gross: 22.0934
- sortino: 32.8373
- max_drawdown: 0.0226
- hit_rate: 0.4767
- hit_rate_gross: 0.4767
- profit_factor: 1.4493
- avg_hold_bars: 8.8650
- exposure: 0.3582
- turnover: 1320.8843
- fees_paid: 0.0000
- traded_notional: 13208632.1747
- breakeven_cost_bps: 2.9672
- gross_edge_per_trade_bps: 3.0130
- costs_paid: 0.0000
- gross_pnl: 1959.6560
- net_pnl: 1959.6560

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 39.7837, indicator 160.0813 (clip 20).
Clipped steps over the run: main 5.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 17.1981 / 26.8114 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3937.0000 / 4086.0000 / 4247.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9751 / 4.3081 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3947.0000 / 4173.0000 / 4320.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1704 / 4.3048 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3947.0000 / 4178.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 39.7837 / 160.0813 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4749.0000 / 4958.0000 / 5100.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 35.5971 / 52.2235 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3969.0000 / 4143.0000 / 4293.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.1644 / 6.3552 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3946.0000 / 4127.0000 / 4318.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3221 / 21.8021 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4121.0000 / 4299.0000 / 4520.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.5912 / 88.0584 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3971.0000 / 4162.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 13.1172 / 21.3776 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3967.0000 / 4174.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.740 (corr skip/tower=0.021), h1=0.681 (corr skip/tower=0.216), h2=0.524 (corr skip/tower=0.249).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3377, long_above 0.5198, short_below 0.4964, median 0.5049. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +19.60% | +22.09 | +2.26% | 600 |
| buy and hold | -0.04% | +0.16 | +12.65% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.84% .. +4.75%) | -0.63% | -0.88 | | |

The random null enters at the strategy's rate (0.0630 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
