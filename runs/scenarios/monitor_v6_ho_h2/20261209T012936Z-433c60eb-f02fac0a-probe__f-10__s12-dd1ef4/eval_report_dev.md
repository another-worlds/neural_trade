# Evaluation report - dev split - run `20261209T012936Z-433c60eb-f02fac0a-probe__f-10__s12-dd1ef4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9115 | 10071 | 10681 |
| n_eff of the scored moves (n scored // bars ahead) | 911 | 671 | 534 |
| true up-rate | 0.5015 | 0.5047 | 0.5078 |
| calls up (predicted up-rate) | 0.1327 | 0.1625 | 0.0800 |
| accuracy | 0.5053 | 0.5000 | 0.4942 |
| balanced accuracy | 0.5064 | 0.5031 | 0.5008 |
| precision (up) | 0.5256 | 0.5144 | 0.5129 |
| recall / sensitivity (up) | 0.1391 | 0.1657 | 0.0808 |
| specificity (down) | 0.8737 | 0.8406 | 0.9209 |
| F1 (up) | 0.2200 | 0.2506 | 0.1395 |
| MCC | 0.0189 | 0.0085 | 0.0030 |
| AUC | 0.5291 | 0.5176 | 0.5421 |
| AUC unmasked (every bar that moved, no deadband) | 0.5190 | 0.5151 | 0.5324 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0145 | 0.0112 | 0.0139 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0015 | 0.0047 | 0.0078 |
| TP / FP / TN / FN | 636 / 574 / 3970 / 3935 | 842 / 795 / 4193 / 4241 | 438 / 416 / 4841 / 4986 |
| Gaussian readout: calls up | 0.5666 | 0.5977 | 0.5527 |
| Gaussian readout: MCC | 0.0575 | 0.0438 | 0.0299 |
| Gaussian readout: AUC | 0.5262 | 0.5212 | 0.5173 |
| Gaussian readout: Brier | 0.2498 | 0.2498 | 0.2499 |
| Gaussian readout: ECE | 0.0215 | 0.0163 | 0.0106 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 154.23 | 187.33 | 216.70 |
| RMSE ($), raw heads | 155.37 | 188.63 | 219.80 |
| RMSE ($), zero prediction | 154.12 | 187.26 | 216.51 |
| MAE ($), served | 99.02 | 121.56 | 139.62 |
| MAE ($), raw heads | 99.56 | 122.38 | 141.23 |
| MAE ($), zero prediction | 99.04 | 121.58 | 139.61 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0014 | -0.0008 | -0.0018 |
| skill vs zero, raw heads | -0.0164 | -0.0147 | -0.0306 |
| EV, served | -0.0013 | -0.0007 | -0.0017 |
| EV, raw heads | -0.0156 | -0.0139 | -0.0303 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0212 | -0.0145 | -0.0519 |
| corr, Spearman, raw heads | 0.0403 | 0.0296 | 0.0324 |
| mean predicted ($), served | 0.58 | 0.51 | 0.22 |
| mean predicted ($), raw heads | 2.91 | 3.49 | 1.93 |
| mean realised ($) | -1.79 | -2.65 | -3.51 |
| share predicted up, raw heads | 0.5813 | 0.5829 | 0.5305 |
| share realised up | 0.5001 | 0.5019 | 0.5048 |
| shrink beta (served = beta x raw, fit on cal) | 0.1978 | 0.1473 | 0.1127 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.64 | 90.11 | 104.01 |
| CRPSS vs constant variance | 0.1204 | 0.1194 | 0.1202 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1323 | 0.1321 | 0.1341 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1269 | 0.1250 | 0.1260 |
| NLL | 6.2662 | 6.4743 | 6.6191 |
| PIT KS | 0.0815 | 0.0773 | 0.0815 |
| var / err^2 Spearman | 0.4402 | 0.4466 | 0.4279 |
| coverage of the 90% interval | 0.8954 | 0.8964 | 0.8988 |
| width of the 90% interval ($) | 441.52 | 544.26 | 624.87 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0274 | [-0.0016, 0.0576] | NOISE |
| h1 | 0.0191 | [-0.0115, 0.0500] | NOISE |
| h2 | 0.0531 | [0.0139, 0.0966] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.198 / h1 0.147 / h2 0.113) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6334 | 0.5297 | 0.6026 |
| abs(d h1) <= abs(d h2) | 0.6473 | 0.4993 | 0.5748 |
| full chain h0 <= h1 <= h2 | 0.3697 | 0.2079 | 0.3160 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4705 | 0.5066 | 0.5242 | 0.2355 |
| expected if the two signs were independent | 0.4368 | 0.4431 | 0.4736 | 0.1980 |

- P(up) unanimity (all three horizons call the same side): 0.8239

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0189 vs 0.0100 (+0.0089): beats, noise (boot z +0.78) | 0.0085 vs -0.0274 (+0.0359): beats (boot z +2.26) | 0.0030 vs -0.0004 (+0.0034): beats, noise (boot z +0.29) |
| logreg_lags | direction/auc | 0.5291 vs 0.5096 (+0.0195): beats (boot z +3.32) | 0.5176 vs 0.5104 (+0.0072): beats, noise (boot z +1.31) | 0.5421 vs 0.5298 (+0.0123): beats, noise (boot z +1.82) |
| logreg_lags | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.48) | 0.2500 vs 0.2504 (+0.0003): beats, noise (DM z +1.66) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.83) |
| logreg_lags | direction/ece_pos | 0.0145 vs 0.0130 (-0.0015): does not beat, noise (boot z -0.68) | 0.0112 vs 0.0246 (+0.0134): beats, noise (boot z +1.94) | 0.0139 vs 0.0197 (+0.0058): beats, noise (boot z +1.29) |
| logreg_lags | direction/acc | 0.5053 vs 0.5021 (+0.0032): beats, noise (DM z +0.83) | 0.5000 vs 0.4889 (+0.0110): beats, noise (DM z +1.92) | 0.4942 vs 0.4933 (+0.0009): beats, noise (DM z +0.30) |
| logreg_lags | direction/bal_acc | 0.5064 vs 0.5033 (+0.0031): beats, noise (boot z +0.82) | 0.5031 vs 0.4930 (+0.0102): beats (boot z +1.99) | 0.5008 vs 0.4999 (+0.0009): beats, noise (boot z +0.29) |
| contrarian | direction/mcc | 0.0189 vs 0.0104 (+0.0085): beats, noise (boot z +0.41) | 0.0085 vs -0.0334 (+0.0419): beats, noise (boot z +1.53) | 0.0030 vs 0.0075 (-0.0045): does not beat, noise (boot z -0.24) |
| contrarian | direction/auc | 0.5291 vs 0.5339 (-0.0048): does not beat, noise (boot z -0.29) | 0.5176 vs 0.5405 (-0.0228): does not beat, significantly worse (boot z -1.99) | 0.5421 vs 0.5578 (-0.0157): does not beat, noise (boot z -1.34) |
| contrarian | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.72) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.37) | 0.2500 vs 0.2500 (+0.0001): beats, noise (DM z +0.19) |
| contrarian | direction/ece_pos | 0.0145 vs 0.0148 (+0.0003): beats, noise (boot z +0.09) | 0.0112 vs 0.0234 (+0.0122): beats, noise (boot z +1.77) | 0.0139 vs 0.0202 (+0.0063): beats, noise (boot z +1.31) |
| contrarian | direction/acc | 0.5053 vs 0.4988 (+0.0065): beats, noise (DM z +0.88) | 0.5000 vs 0.4909 (+0.0090): beats, noise (DM z +1.17) | 0.4942 vs 0.4946 (-0.0004): does not beat, noise (DM z -0.08) |
| contrarian | direction/bal_acc | 0.5064 vs 0.5003 (+0.0061): beats, noise (boot z +0.92) | 0.5031 vs 0.4955 (+0.0077): beats, noise (boot z +1.20) | 0.5008 vs 0.5016 (-0.0008): does not beat, noise (boot z -0.18) |
| class_prior | direction/mcc | 0.0189 vs 0.0000 (+0.0189): beats, noise (boot z +0.96) | 0.0085 vs 0.0000 (+0.0085): beats, noise (boot z +0.46) | 0.0030 vs 0.0000 (+0.0030): beats, noise (boot z +0.11) |
| class_prior | direction/auc | 0.5291 vs 0.5000 (+0.0291): beats (boot z +2.61) | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.33) | 0.5421 vs 0.5000 (+0.0421): beats (boot z +2.70) |
| class_prior | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +0.96) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.88) | 0.2500 vs 0.2503 (+0.0004): beats, noise (DM z +1.48) |
| class_prior | direction/ece_pos | 0.0145 vs 0.0147 (+0.0003): beats, noise (boot z +0.08) | 0.0112 vs 0.0187 (+0.0074): beats, noise (boot z +1.26) | 0.0139 vs 0.0200 (+0.0061): beats, noise (boot z +1.01) |
| class_prior | direction/acc | 0.5053 vs 0.4985 (+0.0068): beats, noise (DM z +0.92) | 0.5000 vs 0.4953 (+0.0047): beats, noise (DM z +0.55) | 0.4942 vs 0.4922 (+0.0021): beats, noise (DM z +0.27) |
| class_prior | direction/bal_acc | 0.5064 vs 0.5000 (+0.0064): beats, noise (boot z +0.97) | 0.5031 vs 0.5000 (+0.0031): beats, noise (boot z +0.45) | 0.5008 vs 0.5000 (+0.0008): beats, noise (boot z +0.11) |
| zero_delta | delta/rmse | 154.23 vs 154.12 (-0.11, -0.07%): does not beat, noise (DM z -0.99) | 187.33 vs 187.26 (-0.07, -0.04%): does not beat, noise (DM z -0.76) | 216.70 vs 216.51 (-0.19, -0.09%): does not beat, noise (DM z -1.23) |
| zero_delta | delta/mae | 99.02 vs 99.04 (+0.02, +0.02%): beats, noise (DM z +0.38) | 121.56 vs 121.58 (+0.02, +0.02%): beats, noise (DM z +0.37) | 139.62 vs 139.61 (-0.01, -0.01%): does not beat, noise (DM z -0.12) |
| mean_delta | delta/rmse | 154.23 vs 154.16 (-0.07, -0.04%): does not beat, noise (DM z -0.35) | 187.33 vs 187.33 (+0.01, +0.00%): beats, noise (DM z +0.03) | 216.70 vs 216.63 (-0.07, -0.03%): does not beat, noise (DM z -0.15) |
| mean_delta | delta/mae | 99.02 vs 99.22 (+0.20, +0.20%): beats, noise (DM z +1.41) | 121.56 vs 121.89 (+0.33, +0.27%): beats, noise (DM z +1.43) | 139.62 vs 140.18 (+0.56, +0.40%): beats, noise (DM z +1.71) |
| const_var | variance/crps | 73.64 vs 83.72 (+10.08, +12.04%): beats (DM z +24.38) | 90.11 vs 102.32 (+12.21, +11.94%): beats (DM z +19.83) | 104.01 vs 118.22 (+14.21, +12.02%): beats (DM z +16.96) |
| const_var | variance/nll | 6.2662 vs 6.5480 (+0.2818): beats (DM z +12.57) | 6.4743 vs 6.7442 (+0.2699): beats (DM z +11.10) | 6.6191 vs 6.8901 (+0.2710): beats (DM z +9.41) |
| const_var | variance/pit_ks | 0.0815 vs 0.1607 (+0.0792): beats (boot z +8.19) | 0.0773 vs 0.1604 (+0.0831): beats (boot z +7.86) | 0.0815 vs 0.1680 (+0.0864): beats (boot z +6.75) |
| const_var | variance/corr_var_err2_spearman | 0.4402 vs 0.0000 (+0.4402): beats (boot z +19.17) | 0.4466 vs 0.0000 (+0.4466): beats (boot z +18.37) | 0.4279 vs 0.0000 (+0.4279): beats (boot z +16.09) |
| rv_gauss | variance/crps | 73.64 vs 73.10 (-0.54, -0.75%): does not beat, significantly worse (DM z -2.43) | 90.11 vs 89.54 (-0.57, -0.64%): does not beat, noise (DM z -1.73) | 104.01 vs 103.33 (-0.68, -0.66%): does not beat, noise (DM z -1.55) |
| rv_gauss | variance/nll | 6.2662 vs 6.3773 (+0.1111): beats (DM z +2.10) | 6.4743 vs 6.5799 (+0.1056): beats, noise (DM z +1.89) | 6.6191 vs 6.7277 (+0.1086): beats, noise (DM z +1.90) |
| rv_gauss | variance/pit_ks | 0.0815 vs 0.0247 (-0.0568): does not beat, significantly worse (boot z -7.34) | 0.0773 vs 0.0280 (-0.0493): does not beat, significantly worse (boot z -5.32) | 0.0815 vs 0.0262 (-0.0553): does not beat, significantly worse (boot z -5.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4402 vs 0.4341 (+0.0062): beats, noise (boot z +1.22) | 0.4466 vs 0.4331 (+0.0135): beats (boot z +2.27) | 0.4279 vs 0.4176 (+0.0103): beats, noise (boot z +1.47) |
| har | variance/crps | 73.64 vs 72.64 (-1.00, -1.38%): does not beat, significantly worse (DM z -4.85) | 90.11 vs 88.81 (-1.30, -1.46%): does not beat, significantly worse (DM z -4.47) | 104.01 vs 102.37 (-1.64, -1.60%): does not beat, significantly worse (DM z -4.18) |
| har | variance/nll | 6.2662 vs 6.2864 (+0.0202): beats, noise (DM z +0.71) | 6.4743 vs 6.4856 (+0.0113): beats, noise (DM z +0.31) | 6.6191 vs 6.6321 (+0.0130): beats, noise (DM z +0.33) |
| har | variance/pit_ks | 0.0815 vs 0.0186 (-0.0629): does not beat, significantly worse (boot z -9.37) | 0.0773 vs 0.0182 (-0.0591): does not beat, significantly worse (boot z -7.81) | 0.0815 vs 0.0182 (-0.0633): does not beat, significantly worse (boot z -7.83) |
| har | variance/corr_var_err2_spearman | 0.4402 vs 0.4514 (-0.0112): does not beat, noise (boot z -1.80) | 0.4466 vs 0.4507 (-0.0041): does not beat, noise (boot z -0.67) | 0.4279 vs 0.4380 (-0.0101): does not beat, noise (boot z -1.40) |

## Backtest (costs included)

- n_trades: 963
- total_return: 0.0325
- sharpe_net: 3.7258
- sharpe_gross: 3.7258
- sortino: 5.1620
- max_drawdown: 0.0454
- hit_rate: 0.5877
- hit_rate_gross: 0.5877
- profit_factor: 1.0617
- avg_hold_bars: 6.7508
- exposure: 0.4377
- turnover: 1943.8941
- fees_paid: 0.0000
- traded_notional: 19438548.0385
- breakeven_cost_bps: 0.3345
- gross_edge_per_trade_bps: 0.3456
- costs_paid: 0.0000
- gross_pnl: 325.0826
- net_pnl: 325.0826

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 130.6770, indicator 472.5381 (clip 20).
Clipped steps over the run: main 9.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 89.9261 / 24.4889 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3852.0000 / 4098.0000 / 4253.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.9254 / 4.9020 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4096.0000 / 4207.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.8180 / 9.9308 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3834.0000 / 4018.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.5056 / 9.4354 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4663.0000 / 4897.0000 / 5052.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 52.9140 / 63.8483 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3939.0000 / 4045.0000 / 4198.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 130.6770 / 472.5381 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3851.0000 / 4099.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.9277 / 37.0058 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3986.0000 / 4230.0000 / 4390.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.5683 / 34.0109 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3856.0000 / 4077.0000 / 4184.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.948 (corr skip/tower=-0.219), h1=0.831 (corr skip/tower=0.039), h2=0.891 (corr skip/tower=0.110).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-12T16:29:00 .. 2026-01-22T23:59:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3058, long_above 0.4989, short_below 0.4827, median 0.4919. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.25% | +3.73 | +4.54% | 963 |
| buy and hold | -2.88% | -2.38 | +10.76% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.99% .. +6.90%) | -0.08% | -0.12 | | |

The random null enters at the strategy's rate (0.1153 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 75% of its seeds on net return, 71% on net Sharpe and 75% on gross return.
