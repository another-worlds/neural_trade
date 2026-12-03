# Evaluation report - dev split - run `20261203T162707Z-31e4106a-c061878f-noprobe__f-9__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.5725 | 0.7589 | 0.6846 |
| accuracy | 0.5052 | 0.4981 | 0.5081 |
| balanced accuracy | 0.5087 | 0.5138 | 0.5180 |
| precision (up) | 0.4834 | 0.4789 | 0.4863 |
| recall / sensitivity (up) | 0.5816 | 0.7735 | 0.7037 |
| specificity (down) | 0.4357 | 0.2540 | 0.3324 |
| F1 (up) | 0.5280 | 0.5916 | 0.5752 |
| MCC | 0.0175 | 0.0322 | 0.0388 |
| AUC | 0.5158 | 0.5173 | 0.5202 |
| AUC unmasked (every bar that moved, no deadband) | 0.5136 | 0.5137 | 0.5169 |
| Brier | 0.2509 | 0.2539 | 0.2532 |
| ECE (positive class) | 0.0346 | 0.0626 | 0.0552 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 3356 / 3587 / 2770 / 2414 | 4580 / 4983 / 1697 / 1341 | 4255 / 4494 / 2238 / 1792 |
| Gaussian readout: calls up | 0.6731 | 0.5866 | 0.6097 |
| Gaussian readout: MCC | 0.0152 | 0.0128 | 0.0142 |
| Gaussian readout: AUC | 0.5062 | 0.5103 | 0.5121 |
| Gaussian readout: Brier | 0.2501 | 0.2502 | 0.2503 |
| Gaussian readout: ECE | 0.0278 | 0.0342 | 0.0304 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.70 | 348.52 | 399.25 |
| RMSE ($), raw heads | 289.33 | 363.84 | 422.11 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 194.94 | 238.53 | 271.68 |
| MAE ($), raw heads | 197.80 | 248.74 | 288.59 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | -0.0013 | -0.0022 |
| skill vs zero, raw heads | -0.0259 | -0.0913 | -0.1203 |
| EV, served | 0.0002 | -0.0005 | -0.0013 |
| EV, raw heads | -0.0181 | -0.0819 | -0.1108 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0132 | 0.0102 | 0.0064 |
| corr, Spearman, raw heads | 0.0130 | 0.0113 | 0.0166 |
| mean predicted ($), served | 1.56 | 2.25 | 2.58 |
| mean predicted ($), raw heads | 14.81 | 19.05 | 20.62 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.6844 | 0.5847 | 0.6122 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.1056 | 0.1180 | 0.1249 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 141.99 | 174.46 | 198.36 |
| CRPSS vs constant variance | 0.0424 | 0.0376 | 0.0416 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0450 | 0.0425 | 0.0389 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0386 | 0.0364 | 0.0336 |
| NLL | 6.9159 | 7.1519 | 7.2540 |
| PIT KS | 0.0307 | 0.0445 | 0.0362 |
| var / err^2 Spearman | 0.4425 | 0.4335 | 0.4320 |
| coverage of the 90% interval | 0.8925 | 0.8936 | 0.8865 |
| width of the 90% interval ($) | 847.29 | 1037.29 | 1180.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0087 | [-0.0168, 0.0354] | NOISE |
| h1 | -0.0236 | [-0.0521, 0.0106] | NOISE |
| h2 | -0.0171 | [-0.0492, 0.0205] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.106 / h1 0.118 / h2 0.125) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7325 | 0.7689 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7127 | 0.7432 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.5121 | 0.5637 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6237 | 0.7694 | 0.8117 | 0.5022 |
| expected if the two signs were independent | 0.5157 | 0.5419 | 0.5397 | 0.3085 |

- P(up) unanimity (all three horizons call the same side): 0.6977

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0175 vs 0.0109 (+0.0066): beats, noise (boot z +0.53) | 0.0322 vs 0.0253 (+0.0069): beats, noise (boot z +0.27) | 0.0388 vs 0.0397 (-0.0010): does not beat, noise (boot z -0.04) |
| logreg_lags | direction/auc | 0.5158 vs 0.5098 (+0.0060): beats, noise (boot z +0.83) | 0.5173 vs 0.5194 (-0.0021): does not beat, noise (boot z -0.16) | 0.5202 vs 0.5262 (-0.0060): does not beat, noise (boot z -0.41) |
| logreg_lags | direction/brier | 0.2509 vs 0.2507 (-0.0002): does not beat, noise (DM z -0.51) | 0.2539 vs 0.2505 (-0.0033): does not beat, significantly worse (DM z -2.98) | 0.2532 vs 0.2504 (-0.0028): does not beat, significantly worse (DM z -2.37) |
| logreg_lags | direction/ece_pos | 0.0346 vs 0.0273 (-0.0073): does not beat, significantly worse (boot z -2.87) | 0.0626 vs 0.0390 (-0.0236): does not beat, significantly worse (boot z -9.23) | 0.0552 vs 0.0401 (-0.0151): does not beat, significantly worse (boot z -5.17) |
| logreg_lags | direction/acc | 0.5052 vs 0.5080 (-0.0029): does not beat, noise (DM z -0.42) | 0.4981 vs 0.5115 (-0.0133): does not beat, noise (DM z -1.06) | 0.5081 vs 0.5173 (-0.0092): does not beat, noise (DM z -0.76) |
| logreg_lags | direction/bal_acc | 0.5087 vs 0.5054 (+0.0032): beats, noise (boot z +0.53) | 0.5138 vs 0.5126 (+0.0011): beats, noise (boot z +0.10) | 0.5180 vs 0.5198 (-0.0018): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0175 vs 0.0133 (+0.0043): beats, noise (boot z +0.19) | 0.0322 vs 0.0696 (-0.0375): does not beat, noise (boot z -1.53) | 0.0388 vs 0.0597 (-0.0209): does not beat, noise (boot z -0.83) |
| contrarian | direction/auc | 0.5158 vs 0.5257 (-0.0099): does not beat, noise (boot z -0.74) | 0.5173 vs 0.5475 (-0.0302): does not beat, significantly worse (boot z -2.30) | 0.5202 vs 0.5367 (-0.0165): does not beat, noise (boot z -1.20) |
| contrarian | direction/brier | 0.2509 vs 0.2496 (-0.0013): does not beat, noise (DM z -1.82) | 0.2539 vs 0.2493 (-0.0046): does not beat, significantly worse (DM z -3.33) | 0.2532 vs 0.2496 (-0.0036): does not beat, significantly worse (DM z -2.37) |
| contrarian | direction/ece_pos | 0.0346 vs 0.0187 (-0.0159): does not beat, significantly worse (boot z -5.45) | 0.0626 vs 0.0353 (-0.0273): does not beat, significantly worse (boot z -2.67) | 0.0552 vs 0.0282 (-0.0270): does not beat, significantly worse (boot z -2.66) |
| contrarian | direction/acc | 0.5052 vs 0.5250 (-0.0199): does not beat, noise (DM z -1.31) | 0.4981 vs 0.5432 (-0.0451): does not beat, significantly worse (DM z -2.85) | 0.5081 vs 0.5360 (-0.0279): does not beat, noise (DM z -1.84) |
| contrarian | direction/bal_acc | 0.5087 vs 0.5022 (+0.0065): beats, noise (boot z +0.85) | 0.5138 vs 0.5326 (-0.0188): does not beat, noise (boot z -1.71) | 0.5180 vs 0.5288 (-0.0107): does not beat, noise (boot z -0.90) |
| class_prior | direction/mcc | 0.0175 vs 0.0000 (+0.0175): beats, noise (boot z +1.20) | 0.0322 vs 0.0000 (+0.0322): beats, noise (boot z +1.66) | 0.0388 vs 0.0000 (+0.0388): beats, noise (boot z +1.88) |
| class_prior | direction/auc | 0.5158 vs 0.5000 (+0.0158): beats, noise (boot z +1.74) | 0.5173 vs 0.5000 (+0.0173): beats, noise (boot z +1.42) | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.53) |
| class_prior | direction/brier | 0.2509 vs 0.2497 (-0.0012): does not beat, noise (DM z -1.65) | 0.2539 vs 0.2498 (-0.0041): does not beat, significantly worse (DM z -2.77) | 0.2532 vs 0.2499 (-0.0034): does not beat, significantly worse (DM z -2.04) |
| class_prior | direction/ece_pos | 0.0346 vs 0.0179 (-0.0167): does not beat, significantly worse (boot z -6.56) | 0.0626 vs 0.0266 (-0.0360): does not beat, significantly worse (boot z -14.26) | 0.0552 vs 0.0242 (-0.0310): does not beat, significantly worse (boot z -8.40) |
| class_prior | direction/acc | 0.5052 vs 0.5242 (-0.0190): does not beat, noise (DM z -1.23) | 0.4981 vs 0.5301 (-0.0320): does not beat, noise (DM z -1.45) | 0.5081 vs 0.5268 (-0.0187): does not beat, noise (DM z -0.81) |
| class_prior | direction/bal_acc | 0.5087 vs 0.5000 (+0.0087): beats, noise (boot z +1.20) | 0.5138 vs 0.5000 (+0.0138): beats, noise (boot z +1.67) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.88) |
| zero_delta | delta/rmse | 285.70 vs 285.65 (-0.06, -0.02%): does not beat, noise (DM z -0.47) | 348.52 vs 348.29 (-0.23, -0.07%): does not beat, noise (DM z -0.57) | 399.25 vs 398.81 (-0.44, -0.11%): does not beat, noise (DM z -0.73) |
| zero_delta | delta/mae | 194.94 vs 194.91 (-0.03, -0.02%): does not beat, noise (DM z -0.34) | 238.53 vs 238.44 (-0.09, -0.04%): does not beat, noise (DM z -0.34) | 271.68 vs 271.41 (-0.27, -0.10%): does not beat, noise (DM z -0.65) |
| mean_delta | delta/rmse | 285.70 vs 285.55 (-0.15, -0.05%): does not beat, noise (DM z -1.06) | 348.52 vs 348.12 (-0.41, -0.12%): does not beat, noise (DM z -0.93) | 399.25 vs 398.54 (-0.71, -0.18%): does not beat, noise (DM z -1.12) |
| mean_delta | delta/mae | 194.94 vs 194.84 (-0.10, -0.05%): does not beat, noise (DM z -0.97) | 238.53 vs 238.31 (-0.22, -0.09%): does not beat, noise (DM z -0.76) | 271.68 vs 271.26 (-0.42, -0.15%): does not beat, noise (DM z -0.94) |
| const_var | variance/crps | 141.99 vs 148.28 (+6.29, +4.24%): beats (DM z +11.83) | 174.46 vs 181.27 (+6.82, +3.76%): beats (DM z +10.05) | 198.36 vs 206.96 (+8.60, +4.16%): beats (DM z +7.62) |
| const_var | variance/nll | 6.9159 vs 7.2674 (+0.3514): beats (DM z +8.54) | 7.1519 vs 7.4558 (+0.3040): beats (DM z +6.74) | 7.2540 vs 7.5738 (+0.3198): beats (DM z +5.50) |
| const_var | variance/pit_ks | 0.0307 vs 0.0504 (+0.0197): beats (boot z +3.24) | 0.0445 vs 0.0508 (+0.0063): beats, noise (boot z +1.08) | 0.0362 vs 0.0507 (+0.0145): beats (boot z +1.99) |
| const_var | variance/corr_var_err2_spearman | 0.4425 vs 0.0000 (+0.4425): beats (boot z +20.72) | 0.4335 vs 0.0000 (+0.4335): beats (boot z +19.38) | 0.4320 vs 0.0000 (+0.4320): beats (boot z +16.98) |
| rv_gauss | variance/crps | 141.99 vs 142.56 (+0.56, +0.39%): beats, noise (DM z +1.37) | 174.46 vs 174.67 (+0.21, +0.12%): beats, noise (DM z +0.34) | 198.36 vs 200.01 (+1.65, +0.83%): beats (DM z +2.20) |
| rv_gauss | variance/nll | 6.9159 vs 6.9673 (+0.0514): beats (DM z +2.36) | 7.1519 vs 7.1852 (+0.0333): beats, noise (DM z +1.27) | 7.2540 vs 7.3438 (+0.0899): beats (DM z +2.61) |
| rv_gauss | variance/pit_ks | 0.0307 vs 0.0365 (+0.0058): beats, noise (boot z +1.51) | 0.0445 vs 0.0407 (-0.0037): does not beat, noise (boot z -0.90) | 0.0362 vs 0.0422 (+0.0060): beats, noise (boot z +1.07) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4425 vs 0.4325 (+0.0100): beats, noise (boot z +1.30) | 0.4335 vs 0.4212 (+0.0124): beats, noise (boot z +1.34) | 0.4320 vs 0.4077 (+0.0243): beats (boot z +2.35) |
| har | variance/crps | 141.99 vs 141.62 (-0.38, -0.27%): does not beat, noise (DM z -0.98) | 174.46 vs 173.56 (-0.89, -0.51%): does not beat, noise (DM z -1.69) | 198.36 vs 198.90 (+0.54, +0.27%): beats, noise (DM z +0.90) |
| har | variance/nll | 6.9159 vs 6.9169 (+0.0010): beats, noise (DM z +0.05) | 7.1519 vs 7.1429 (-0.0089): does not beat, noise (DM z -0.36) | 7.2540 vs 7.3001 (+0.0461): beats, noise (DM z +1.50) |
| har | variance/pit_ks | 0.0307 vs 0.0254 (-0.0053): does not beat, noise (boot z -1.64) | 0.0445 vs 0.0353 (-0.0092): does not beat, significantly worse (boot z -2.46) | 0.0362 vs 0.0419 (+0.0057): beats, noise (boot z +1.00) |
| har | variance/corr_var_err2_spearman | 0.4425 vs 0.4451 (-0.0027): does not beat, noise (boot z -0.35) | 0.4335 vs 0.4348 (-0.0013): does not beat, noise (boot z -0.13) | 0.4320 vs 0.4220 (+0.0100): beats, noise (boot z +0.91) |

## Backtest (costs included)

- n_trades: 953
- total_return: 0.0085
- sharpe_net: 0.7730
- sharpe_gross: 0.7730
- sortino: 1.1337
- max_drawdown: 0.1136
- hit_rate: 0.5792
- hit_rate_gross: 0.5792
- profit_factor: 1.0060
- avg_hold_bars: 8.2340
- exposure: 0.5284
- turnover: 1906.9822
- fees_paid: 0.0000
- traded_notional: 19068815.0181
- breakeven_cost_bps: 0.0889
- gross_edge_per_trade_bps: 0.1783
- costs_paid: 0.0000
- gross_pnl: 84.7669
- net_pnl: 84.7669

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 38.0450, indicator 181.7242 (clip 20).
Clipped steps over the run: main 1.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 13.1838 / 15.5770 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3653.0000 / 3900.0000 / 4067.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.2646 / 1.4246 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3703.0000 / 3883.0000 / 4050.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8963 / 2.7395 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3694.0000 / 3930.0000 / 4125.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.4372 / 12.6316 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4406.0000 / 4688.0000 / 4906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.3141 / 16.3847 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3679.0000 / 3949.0000 / 4101.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.8625 / 27.4721 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3626.0000 / 3915.0000 / 4047.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.5538 / 55.5080 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3809.0000 / 4067.0000 / 4232.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 38.0450 / 181.7242 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3681.0000 / 3923.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 16.8537 / 101.7346 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3669.0000 / 3874.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.566 (corr skip/tower=0.466), h1=0.471 (corr skip/tower=0.250), h2=0.530 (corr skip/tower=0.207).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2545, long_above 0.5256, short_below 0.4695, median 0.4921. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.85% | +0.77 | +11.36% | 953 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -19.76% .. +18.48%) | +0.02% | +0.01 | | |

The random null enters at the strategy's rate (0.1361 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 56% of its seeds on net return, 56% on net Sharpe and 56% on gross return.
