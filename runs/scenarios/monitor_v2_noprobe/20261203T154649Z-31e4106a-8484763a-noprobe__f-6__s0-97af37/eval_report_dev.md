# Evaluation report - dev split - run `20261203T154649Z-31e4106a-8484763a-noprobe__f-6__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.3137 | 0.2704 | 0.2142 |
| accuracy | 0.4865 | 0.4828 | 0.4845 |
| balanced accuracy | 0.4922 | 0.4894 | 0.4925 |
| precision (up) | 0.5030 | 0.4948 | 0.4964 |
| recall / sensitivity (up) | 0.3062 | 0.2601 | 0.2069 |
| specificity (down) | 0.6783 | 0.7187 | 0.7781 |
| F1 (up) | 0.3807 | 0.3409 | 0.2920 |
| MCC | -0.0167 | -0.0239 | -0.0183 |
| AUC | 0.4935 | 0.4956 | 0.4828 |
| AUC unmasked (every bar that moved, no deadband) | 0.5059 | 0.4983 | 0.4866 |
| Brier | 0.2509 | 0.2510 | 0.2516 |
| ECE (positive class) | 0.0402 | 0.0447 | 0.0434 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1342 / 1326 / 2796 / 3041 | 1280 / 1307 / 3340 / 3642 | 1089 / 1105 / 3874 / 4175 |
| Gaussian readout: calls up | 0.4916 | 0.5839 | 0.4122 |
| Gaussian readout: MCC | -0.0271 | 0.0111 | 0.0287 |
| Gaussian readout: AUC | 0.4857 | 0.5021 | 0.5022 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2502 |
| Gaussian readout: ECE | 0.0191 | 0.0120 | 0.0153 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.31 | 131.31 | 151.63 |
| RMSE ($), raw heads | 109.07 | 132.38 | 154.47 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.28 | 88.13 | 101.74 |
| MAE ($), raw heads | 73.27 | 89.56 | 104.92 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | 0.0007 | 0.0003 |
| skill vs zero, raw heads | -0.0140 | -0.0157 | -0.0375 |
| EV, served | 0.0000 | 0.0004 | 0.0004 |
| EV, raw heads | -0.0144 | -0.0169 | -0.0353 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0088 | 0.0194 | 0.0208 |
| corr, Spearman, raw heads | -0.0111 | 0.0061 | 0.0105 |
| mean predicted ($), served | 0.08 | 0.79 | -0.33 |
| mean predicted ($), raw heads | 0.75 | 5.04 | -3.46 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.4782 | 0.5841 | 0.3931 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.1103 | 0.1571 | 0.0969 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.91 | 65.94 | 77.30 |
| CRPSS vs constant variance | 0.1170 | 0.1140 | 0.0985 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1363 | 0.1361 | 0.1352 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1323 | 0.1332 | 0.1328 |
| NLL | 5.9911 | 6.1990 | 6.3783 |
| PIT KS | 0.0844 | 0.0911 | 0.1139 |
| var / err^2 Spearman | 0.3687 | 0.3655 | 0.3763 |
| coverage of the 90% interval | 0.8968 | 0.9052 | 0.9073 |
| width of the 90% interval ($) | 313.42 | 391.86 | 454.46 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0055 | [-0.0390, 0.0520] | NOISE |
| h1 | 0.0100 | [-0.0399, 0.0573] | NOISE |
| h2 | -0.0173 | [-0.0640, 0.0310] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.110 / h1 0.157 / h2 0.097) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6941 | 0.8045 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.7427 | 0.5130 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.4669 | 0.3400 | 0.3087 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5717 | 0.5027 | 0.6782 | 0.4140 |
| expected if the two signs were independent | 0.5108 | 0.4545 | 0.5675 | 0.3403 |

- P(up) unanimity (all three horizons call the same side): 0.9136

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0167 vs 0.0076 (-0.0243): does not beat, noise (boot z -1.48) | -0.0239 vs 0.0065 (-0.0303): does not beat, significantly worse (boot z -2.17) | -0.0183 vs 0.0105 (-0.0289): does not beat, significantly worse (boot z -2.33) |
| logreg_lags | direction/auc | 0.4935 vs 0.5037 (-0.0103): does not beat, significantly worse (boot z -2.51) | 0.4956 vs 0.5056 (-0.0100): does not beat, significantly worse (boot z -2.39) | 0.4828 vs 0.4938 (-0.0110): does not beat, noise (boot z -1.87) |
| logreg_lags | direction/brier | 0.2509 vs 0.2505 (-0.0004): does not beat, noise (DM z -1.10) | 0.2510 vs 0.2506 (-0.0005): does not beat, noise (DM z -1.55) | 0.2516 vs 0.2510 (-0.0006): does not beat, significantly worse (DM z -2.17) |
| logreg_lags | direction/ece_pos | 0.0402 vs 0.0307 (-0.0094): does not beat, noise (boot z -0.95) | 0.0447 vs 0.0311 (-0.0136): does not beat, noise (boot z -1.46) | 0.0434 vs 0.0333 (-0.0100): does not beat, noise (boot z -1.34) |
| logreg_lags | direction/acc | 0.4865 vs 0.4930 (-0.0065): does not beat, noise (DM z -0.78) | 0.4828 vs 0.4933 (-0.0105): does not beat, noise (DM z -1.53) | 0.4845 vs 0.4941 (-0.0096): does not beat, noise (DM z -1.74) |
| logreg_lags | direction/bal_acc | 0.4922 vs 0.5029 (-0.0106): does not beat, noise (boot z -1.44) | 0.4894 vs 0.5025 (-0.0131): does not beat, significantly worse (boot z -2.13) | 0.4925 vs 0.5038 (-0.0113): does not beat, significantly worse (boot z -2.22) |
| contrarian | direction/mcc | -0.0167 vs 0.0399 (-0.0566): does not beat, significantly worse (boot z -2.02) | -0.0239 vs 0.0405 (-0.0644): does not beat, significantly worse (boot z -2.31) | -0.0183 vs 0.0286 (-0.0469): does not beat, noise (boot z -1.51) |
| contrarian | direction/auc | 0.4935 vs 0.5264 (-0.0330): does not beat, significantly worse (boot z -2.21) | 0.4956 vs 0.5237 (-0.0281): does not beat, noise (boot z -1.85) | 0.4828 vs 0.5202 (-0.0374): does not beat, significantly worse (boot z -2.13) |
| contrarian | direction/brier | 0.2509 vs 0.2497 (-0.0012): does not beat, noise (DM z -1.72) | 0.2510 vs 0.2498 (-0.0012): does not beat, noise (DM z -1.51) | 0.2516 vs 0.2495 (-0.0021): does not beat, significantly worse (DM z -2.34) |
| contrarian | direction/ece_pos | 0.0402 vs 0.0164 (-0.0238): does not beat, noise (boot z -1.86) | 0.0447 vs 0.0164 (-0.0283): does not beat, noise (boot z -1.95) | 0.0434 vs 0.0155 (-0.0278): does not beat, significantly worse (boot z -1.97) |
| contrarian | direction/acc | 0.4865 vs 0.5185 (-0.0320): does not beat, significantly worse (DM z -2.47) | 0.4828 vs 0.5196 (-0.0368): does not beat, significantly worse (DM z -2.53) | 0.4845 vs 0.5129 (-0.0284): does not beat, noise (DM z -1.76) |
| contrarian | direction/bal_acc | 0.4922 vs 0.5199 (-0.0276): does not beat, significantly worse (boot z -2.06) | 0.4894 vs 0.5202 (-0.0308): does not beat, significantly worse (boot z -2.36) | 0.4925 vs 0.5142 (-0.0218): does not beat, noise (boot z -1.55) |
| class_prior | direction/mcc | -0.0167 vs 0.0000 (-0.0167): does not beat, noise (boot z -0.68) | -0.0239 vs 0.0000 (-0.0239): does not beat, noise (boot z -0.87) | -0.0183 vs 0.0000 (-0.0183): does not beat, noise (boot z -0.59) |
| class_prior | direction/auc | 0.4935 vs 0.5000 (-0.0065): does not beat, noise (boot z -0.48) | 0.4956 vs 0.5000 (-0.0044): does not beat, noise (boot z -0.26) | 0.4828 vs 0.5000 (-0.0172): does not beat, noise (boot z -0.88) |
| class_prior | direction/brier | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.08) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.05) | 0.2516 vs 0.2500 (-0.0016): does not beat, noise (DM z -1.51) |
| class_prior | direction/ece_pos | 0.0402 vs 0.0160 (-0.0242): does not beat, significantly worse (boot z -2.09) | 0.0447 vs 0.0148 (-0.0299): does not beat, significantly worse (boot z -2.36) | 0.0434 vs 0.0152 (-0.0282): does not beat, significantly worse (boot z -2.21) |
| class_prior | direction/acc | 0.4865 vs 0.4847 (+0.0019): beats, noise (DM z +0.13) | 0.4828 vs 0.4856 (-0.0028): does not beat, noise (DM z -0.18) | 0.4845 vs 0.4861 (-0.0016): does not beat, noise (DM z -0.11) |
| class_prior | direction/bal_acc | 0.4922 vs 0.5000 (-0.0078): does not beat, noise (boot z -0.68) | 0.4894 vs 0.5000 (-0.0106): does not beat, noise (boot z -0.87) | 0.4925 vs 0.5000 (-0.0075): does not beat, noise (boot z -0.59) |
| zero_delta | delta/rmse | 108.31 vs 108.31 (+0.00, +0.00%): beats, noise (DM z +0.13) | 131.31 vs 131.35 (+0.05, +0.04%): beats, noise (DM z +0.44) | 151.63 vs 151.65 (+0.02, +0.01%): beats, noise (DM z +0.15) |
| zero_delta | delta/mae | 72.28 vs 72.26 (-0.02, -0.03%): does not beat, noise (DM z -0.72) | 88.13 vs 88.11 (-0.02, -0.02%): does not beat, noise (DM z -0.30) | 101.74 vs 101.70 (-0.04, -0.04%): does not beat, noise (DM z -0.56) |
| mean_delta | delta/rmse | 108.31 vs 108.29 (-0.01, -0.01%): does not beat, noise (DM z -0.31) | 131.31 vs 131.32 (+0.02, +0.01%): beats, noise (DM z +0.15) | 151.63 vs 151.60 (-0.03, -0.02%): does not beat, noise (DM z -0.23) |
| mean_delta | delta/mae | 72.28 vs 72.25 (-0.02, -0.03%): does not beat, noise (DM z -0.70) | 88.13 vs 88.10 (-0.03, -0.04%): does not beat, noise (DM z -0.47) | 101.74 vs 101.68 (-0.06, -0.06%): does not beat, noise (DM z -0.65) |
| const_var | variance/crps | 53.91 vs 61.06 (+7.14, +11.70%): beats (DM z +27.27) | 65.94 vs 74.42 (+8.48, +11.40%): beats (DM z +21.90) | 77.30 vs 85.74 (+8.44, +9.85%): beats (DM z +19.51) |
| const_var | variance/nll | 5.9911 vs 6.2348 (+0.2437): beats (DM z +12.37) | 6.1990 vs 6.4328 (+0.2337): beats (DM z +10.05) | 6.3783 vs 6.5739 (+0.1955): beats (DM z +10.26) |
| const_var | variance/pit_ks | 0.0844 vs 0.1607 (+0.0763): beats (boot z +17.56) | 0.0911 vs 0.1645 (+0.0734): beats (boot z +16.57) | 0.1139 vs 0.1673 (+0.0534): beats (boot z +12.57) |
| const_var | variance/corr_var_err2_spearman | 0.3687 vs 0.0000 (+0.3687): beats (boot z +15.88) | 0.3655 vs 0.0000 (+0.3655): beats (boot z +13.91) | 0.3763 vs 0.0000 (+0.3763): beats (boot z +13.22) |
| rv_gauss | variance/crps | 53.91 vs 52.98 (-0.93, -1.76%): does not beat, significantly worse (DM z -5.63) | 65.94 vs 64.51 (-1.43, -2.21%): does not beat, significantly worse (DM z -5.71) | 77.30 vs 74.36 (-2.94, -3.96%): does not beat, significantly worse (DM z -7.67) |
| rv_gauss | variance/nll | 5.9911 vs 6.0849 (+0.0938): beats, noise (DM z +1.65) | 6.1990 vs 6.2702 (+0.0711): beats, noise (DM z +1.22) | 6.3783 vs 6.4115 (+0.0331): beats, noise (DM z +0.48) |
| rv_gauss | variance/pit_ks | 0.0844 vs 0.0349 (-0.0495): does not beat, significantly worse (boot z -5.64) | 0.0911 vs 0.0347 (-0.0563): does not beat, significantly worse (boot z -5.63) | 0.1139 vs 0.0352 (-0.0786): does not beat, significantly worse (boot z -7.17) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3687 vs 0.3731 (-0.0043): does not beat, noise (boot z -0.68) | 0.3655 vs 0.3778 (-0.0123): does not beat, noise (boot z -1.60) | 0.3763 vs 0.3873 (-0.0110): does not beat, noise (boot z -1.29) |
| har | variance/crps | 53.91 vs 52.74 (-1.18, -2.23%): does not beat, significantly worse (DM z -7.85) | 65.94 vs 64.29 (-1.65, -2.56%): does not beat, significantly worse (DM z -7.35) | 77.30 vs 74.15 (-3.15, -4.25%): does not beat, significantly worse (DM z -9.34) |
| har | variance/nll | 5.9911 vs 6.0412 (+0.0501): beats, noise (DM z +1.05) | 6.1990 vs 6.2291 (+0.0300): beats, noise (DM z +0.66) | 6.3783 vs 6.3689 (-0.0095): does not beat, noise (DM z -0.17) |
| har | variance/pit_ks | 0.0844 vs 0.0252 (-0.0592): does not beat, significantly worse (boot z -7.08) | 0.0911 vs 0.0232 (-0.0679): does not beat, significantly worse (boot z -8.02) | 0.1139 vs 0.0228 (-0.0911): does not beat, significantly worse (boot z -11.02) |
| har | variance/corr_var_err2_spearman | 0.3687 vs 0.3785 (-0.0097): does not beat, noise (boot z -1.50) | 0.3655 vs 0.3760 (-0.0105): does not beat, noise (boot z -1.13) | 0.3763 vs 0.3805 (-0.0042): does not beat, noise (boot z -0.40) |

## Backtest (costs included)

- n_trades: 429
- total_return: -0.0145
- sharpe_net: -2.2364
- sharpe_gross: -2.2364
- sortino: -3.0708
- max_drawdown: 0.0274
- hit_rate: 0.5128
- hit_rate_gross: 0.5128
- profit_factor: 0.9466
- avg_hold_bars: 13.9394
- exposure: 0.4027
- turnover: 856.0916
- fees_paid: 0.0000
- traded_notional: 8561540.8440
- breakeven_cost_bps: -0.3394
- gross_edge_per_trade_bps: -0.3246
- costs_paid: 0.0000
- gross_pnl: -145.2781
- net_pnl: -145.2781

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 51.7908, indicator 148.5885 (clip 20).
Clipped steps over the run: main 12.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9747 / 6.3965 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.4347 / 5.6002 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.9362 / 10.5889 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.8734 / 55.8777 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.8433 / 27.4861 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 51.7908 / 148.5885 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.9766 / 39.1326 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.2531 / 92.9156 | 9.0000 / 7.0000 | 20.9% / 16.3% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=0.394), h1=0.973 (corr skip/tower=0.274), h2=0.955 (corr skip/tower=0.222).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5541, long_above 0.5254, short_below 0.4610, median 0.4865. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.45% | -2.24 | +2.74% | 429 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.27% .. +4.78%) | -0.52% | -0.97 | | |

The random null enters at the strategy's rate (0.0484 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 40% of its seeds on net return, 42% on net Sharpe and 40% on gross return.
