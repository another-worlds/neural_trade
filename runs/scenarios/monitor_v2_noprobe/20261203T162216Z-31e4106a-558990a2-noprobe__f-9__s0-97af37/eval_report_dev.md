# Evaluation report - dev split - run `20261203T162216Z-31e4106a-558990a2-noprobe__f-9__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.3585 | 0.4635 | 0.4032 |
| accuracy | 0.5181 | 0.5131 | 0.5231 |
| balanced accuracy | 0.5113 | 0.5109 | 0.5180 |
| precision (up) | 0.4915 | 0.4816 | 0.4954 |
| recall / sensitivity (up) | 0.3704 | 0.4751 | 0.4222 |
| specificity (down) | 0.6522 | 0.5467 | 0.6138 |
| F1 (up) | 0.4224 | 0.4783 | 0.4559 |
| MCC | 0.0235 | 0.0218 | 0.0366 |
| AUC | 0.5123 | 0.5170 | 0.5247 |
| AUC unmasked (every bar that moved, no deadband) | 0.5131 | 0.5156 | 0.5213 |
| Brier | 0.2499 | 0.2500 | 0.2493 |
| ECE (positive class) | 0.0202 | 0.0308 | 0.0251 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 2137 / 2211 / 4146 / 3633 | 2813 / 3028 / 3652 / 3108 | 2553 / 2600 / 4132 / 3494 |
| Gaussian readout: calls up | 0.5695 | 0.4338 | 0.5164 |
| Gaussian readout: MCC | -0.0020 | 0.0002 | -0.0024 |
| Gaussian readout: AUC | 0.4926 | 0.4964 | 0.4964 |
| Gaussian readout: Brier | 0.2503 | 0.2503 | 0.2501 |
| Gaussian readout: ECE | 0.0249 | 0.0263 | 0.0253 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.77 | 348.65 | 398.83 |
| RMSE ($), raw heads | 290.20 | 357.45 | 414.15 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 195.03 | 238.81 | 271.54 |
| MAE ($), raw heads | 198.62 | 245.09 | 282.77 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0009 | -0.0020 | -0.0001 |
| skill vs zero, raw heads | -0.0321 | -0.0533 | -0.0784 |
| EV, served | -0.0009 | -0.0032 | -0.0009 |
| EV, raw heads | -0.0319 | -0.0573 | -0.0839 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0181 | -0.0209 | -0.0065 |
| corr, Spearman, raw heads | -0.0143 | -0.0162 | -0.0101 |
| mean predicted ($), served | 0.10 | -3.52 | -2.43 |
| mean predicted ($), raw heads | 1.03 | -19.57 | -27.66 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.5884 | 0.4346 | 0.5272 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.1014 | 0.1797 | 0.0879 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 142.79 | 173.89 | 198.45 |
| CRPSS vs constant variance | 0.0371 | 0.0407 | 0.0411 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0450 | 0.0425 | 0.0389 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0386 | 0.0364 | 0.0336 |
| NLL | 6.9428 | 7.1212 | 7.2575 |
| PIT KS | 0.0291 | 0.0291 | 0.0393 |
| var / err^2 Spearman | 0.4299 | 0.4442 | 0.4336 |
| coverage of the 90% interval | 0.8926 | 0.8921 | 0.8866 |
| width of the 90% interval ($) | 846.92 | 1032.96 | 1180.84 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0113 | [-0.0105, 0.0306] | NOISE |
| h1 | 0.0172 | [-0.0113, 0.0517] | NOISE |
| h2 | 0.0174 | [-0.0150, 0.0524] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.101 / h1 0.180 / h2 0.088) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6641 | 0.8333 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7509 | 0.3009 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.4631 | 0.1679 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4918 | 0.6385 | 0.5934 | 0.3384 |
| expected if the two signs were independent | 0.4717 | 0.5069 | 0.4942 | 0.2689 |

- P(up) unanimity (all three horizons call the same side): 0.7215

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0235 vs 0.0109 (+0.0126): beats, noise (boot z +1.30) | 0.0218 vs 0.0253 (-0.0034): does not beat, noise (boot z -0.18) | 0.0366 vs 0.0397 (-0.0031): does not beat, noise (boot z -0.16) |
| logreg_lags | direction/auc | 0.5123 vs 0.5098 (+0.0026): beats, noise (boot z +0.40) | 0.5170 vs 0.5194 (-0.0024): does not beat, noise (boot z -0.20) | 0.5247 vs 0.5262 (-0.0015): does not beat, noise (boot z -0.11) |
| logreg_lags | direction/brier | 0.2499 vs 0.2507 (+0.0008): beats (DM z +2.03) | 0.2500 vs 0.2505 (+0.0006): beats, noise (DM z +0.95) | 0.2493 vs 0.2504 (+0.0011): beats, noise (DM z +1.25) |
| logreg_lags | direction/ece_pos | 0.0202 vs 0.0273 (+0.0071): beats (boot z +2.58) | 0.0308 vs 0.0390 (+0.0082): beats (boot z +2.61) | 0.0251 vs 0.0401 (+0.0150): beats (boot z +3.82) |
| logreg_lags | direction/acc | 0.5181 vs 0.5080 (+0.0101): beats (DM z +1.97) | 0.5131 vs 0.5115 (+0.0016): beats, noise (DM z +0.18) | 0.5231 vs 0.5173 (+0.0059): beats, noise (DM z +0.58) |
| logreg_lags | direction/bal_acc | 0.5113 vs 0.5054 (+0.0058): beats, noise (boot z +1.22) | 0.5109 vs 0.5126 (-0.0017): does not beat, noise (boot z -0.18) | 0.5180 vs 0.5198 (-0.0018): does not beat, noise (boot z -0.19) |
| contrarian | direction/mcc | 0.0235 vs 0.0133 (+0.0102): beats, noise (boot z +0.46) | 0.0218 vs 0.0696 (-0.0478): does not beat, noise (boot z -1.79) | 0.0366 vs 0.0597 (-0.0231): does not beat, noise (boot z -0.81) |
| contrarian | direction/auc | 0.5123 vs 0.5257 (-0.0134): does not beat, noise (boot z -0.96) | 0.5170 vs 0.5475 (-0.0305): does not beat, noise (boot z -1.78) | 0.5247 vs 0.5367 (-0.0120): does not beat, noise (boot z -0.65) |
| contrarian | direction/brier | 0.2499 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.92) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -1.09) | 0.2493 vs 0.2496 (+0.0003): beats, noise (DM z +0.43) |
| contrarian | direction/ece_pos | 0.0202 vs 0.0187 (-0.0015): does not beat, noise (boot z -0.72) | 0.0308 vs 0.0353 (+0.0045): beats, noise (boot z +0.47) | 0.0251 vs 0.0282 (+0.0032): beats, noise (boot z +0.36) |
| contrarian | direction/acc | 0.5181 vs 0.5250 (-0.0069): does not beat, noise (DM z -0.67) | 0.5131 vs 0.5432 (-0.0302): does not beat, significantly worse (DM z -2.38) | 0.5231 vs 0.5360 (-0.0128): does not beat, noise (DM z -0.91) |
| contrarian | direction/bal_acc | 0.5113 vs 0.5022 (+0.0091): beats, noise (boot z +1.34) | 0.5109 vs 0.5326 (-0.0217): does not beat, noise (boot z -1.69) | 0.5180 vs 0.5288 (-0.0108): does not beat, noise (boot z -0.78) |
| class_prior | direction/mcc | 0.0235 vs 0.0000 (+0.0235): beats, noise (boot z +1.84) | 0.0218 vs 0.0000 (+0.0218): beats, noise (boot z +1.14) | 0.0366 vs 0.0000 (+0.0366): beats, noise (boot z +1.95) |
| class_prior | direction/auc | 0.5123 vs 0.5000 (+0.0123): beats, noise (boot z +1.50) | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.37) | 0.5247 vs 0.5000 (+0.0247): beats, noise (boot z +1.92) |
| class_prior | direction/brier | 0.2499 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.55) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.28) | 0.2493 vs 0.2499 (+0.0005): beats, noise (DM z +0.92) |
| class_prior | direction/ece_pos | 0.0202 vs 0.0179 (-0.0023): does not beat, noise (boot z -1.83) | 0.0308 vs 0.0266 (-0.0042): does not beat, noise (boot z -1.33) | 0.0251 vs 0.0242 (-0.0009): does not beat, noise (boot z -0.32) |
| class_prior | direction/acc | 0.5181 vs 0.5242 (-0.0061): does not beat, noise (DM z -0.58) | 0.5131 vs 0.5301 (-0.0171): does not beat, noise (DM z -1.10) | 0.5231 vs 0.5268 (-0.0037): does not beat, noise (DM z -0.23) |
| class_prior | direction/bal_acc | 0.5113 vs 0.5000 (+0.0113): beats, noise (boot z +1.84) | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +1.14) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.95) |
| zero_delta | delta/rmse | 285.77 vs 285.65 (-0.13, -0.04%): does not beat, noise (DM z -0.94) | 348.65 vs 348.29 (-0.36, -0.10%): does not beat, noise (DM z -0.63) | 398.83 vs 398.81 (-0.02, -0.01%): does not beat, noise (DM z -0.04) |
| zero_delta | delta/mae | 195.03 vs 194.91 (-0.11, -0.06%): does not beat, noise (DM z -1.30) | 238.81 vs 238.44 (-0.38, -0.16%): does not beat, noise (DM z -1.14) | 271.54 vs 271.41 (-0.14, -0.05%): does not beat, noise (DM z -0.47) |
| mean_delta | delta/rmse | 285.77 vs 285.55 (-0.22, -0.08%): does not beat, noise (DM z -1.73) | 348.65 vs 348.12 (-0.53, -0.15%): does not beat, noise (DM z -1.02) | 398.83 vs 398.54 (-0.29, -0.07%): does not beat, noise (DM z -0.66) |
| mean_delta | delta/mae | 195.03 vs 194.84 (-0.19, -0.10%): does not beat, significantly worse (DM z -1.98) | 238.81 vs 238.31 (-0.50, -0.21%): does not beat, noise (DM z -1.59) | 271.54 vs 271.26 (-0.28, -0.10%): does not beat, noise (DM z -1.04) |
| const_var | variance/crps | 142.79 vs 148.28 (+5.49, +3.71%): beats (DM z +12.65) | 173.89 vs 181.27 (+7.39, +4.07%): beats (DM z +8.72) | 198.45 vs 206.96 (+8.51, +4.11%): beats (DM z +7.49) |
| const_var | variance/nll | 6.9428 vs 7.2674 (+0.3245): beats (DM z +9.21) | 7.1212 vs 7.4558 (+0.3346): beats (DM z +6.71) | 7.2575 vs 7.5738 (+0.3163): beats (DM z +5.41) |
| const_var | variance/pit_ks | 0.0291 vs 0.0504 (+0.0213): beats (boot z +3.26) | 0.0291 vs 0.0508 (+0.0217): beats (boot z +3.14) | 0.0393 vs 0.0507 (+0.0114): beats, noise (boot z +1.17) |
| const_var | variance/corr_var_err2_spearman | 0.4299 vs 0.0000 (+0.4299): beats (boot z +19.06) | 0.4442 vs 0.0000 (+0.4442): beats (boot z +19.63) | 0.4336 vs 0.0000 (+0.4336): beats (boot z +16.94) |
| rv_gauss | variance/crps | 142.79 vs 142.56 (-0.23, -0.16%): does not beat, noise (DM z -0.51) | 173.89 vs 174.67 (+0.78, +0.45%): beats, noise (DM z +1.33) | 198.45 vs 200.01 (+1.56, +0.78%): beats (DM z +2.18) |
| rv_gauss | variance/nll | 6.9428 vs 6.9673 (+0.0245): beats, noise (DM z +1.22) | 7.1212 vs 7.1852 (+0.0640): beats (DM z +2.91) | 7.2575 vs 7.3438 (+0.0864): beats (DM z +3.07) |
| rv_gauss | variance/pit_ks | 0.0291 vs 0.0365 (+0.0074): beats, noise (boot z +1.71) | 0.0291 vs 0.0407 (+0.0117): beats (boot z +2.38) | 0.0393 vs 0.0422 (+0.0028): beats, noise (boot z +0.34) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4299 vs 0.4325 (-0.0026): does not beat, noise (boot z -0.31) | 0.4442 vs 0.4212 (+0.0230): beats (boot z +2.98) | 0.4336 vs 0.4077 (+0.0259): beats (boot z +3.09) |
| har | variance/crps | 142.79 vs 141.62 (-1.17, -0.83%): does not beat, significantly worse (DM z -2.69) | 173.89 vs 173.56 (-0.32, -0.19%): does not beat, noise (DM z -0.68) | 198.45 vs 198.90 (+0.45, +0.23%): beats, noise (DM z +0.80) |
| har | variance/nll | 6.9428 vs 6.9169 (-0.0259): does not beat, noise (DM z -1.44) | 7.1212 vs 7.1429 (+0.0217): beats, noise (DM z +1.03) | 7.2575 vs 7.3001 (+0.0426): beats, noise (DM z +1.63) |
| har | variance/pit_ks | 0.0291 vs 0.0254 (-0.0037): does not beat, noise (boot z -1.22) | 0.0291 vs 0.0353 (+0.0062): beats, noise (boot z +1.51) | 0.0393 vs 0.0419 (+0.0025): beats, noise (boot z +0.29) |
| har | variance/corr_var_err2_spearman | 0.4299 vs 0.4451 (-0.0152): does not beat, noise (boot z -1.77) | 0.4442 vs 0.4348 (+0.0094): beats, noise (boot z +1.04) | 0.4336 vs 0.4220 (+0.0116): beats, noise (boot z +1.19) |

## Backtest (costs included)

- n_trades: 982
- total_return: -0.0667
- sharpe_net: -3.1271
- sharpe_gross: -3.1271
- sortino: -4.4772
- max_drawdown: 0.1072
- hit_rate: 0.5642
- hit_rate_gross: 0.5642
- profit_factor: 0.9505
- avg_hold_bars: 7.1680
- exposure: 0.4740
- turnover: 1926.4955
- fees_paid: 0.0000
- traded_notional: 19263662.2581
- breakeven_cost_bps: -0.6928
- gross_edge_per_trade_bps: -0.6274
- costs_paid: 0.0000
- gross_pnl: -667.3168
- net_pnl: -667.3168

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.8954, indicator 77.4675 (clip 20).
Clipped steps over the run: main 1.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8954 / 3.3233 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9299 / 3.3024 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 14.4026 / 39.6749 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.8629 / 12.0855 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.4814 / 13.2771 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.8444 / 71.2761 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.0306 / 77.4675 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.8875 / 32.2941 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.989 (corr skip/tower=-0.246), h1=0.889 (corr skip/tower=-0.168), h2=1.037 (corr skip/tower=-0.475).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2959, long_above 0.5066, short_below 0.4633, median 0.4851. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -6.67% | -3.13 | +10.72% | 982 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -17.68% .. +20.22%) | -0.16% | -0.11 | | |

The random null enters at the strategy's rate (0.1257 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 28% of its seeds on net return, 30% on net Sharpe and 28% on gross return.
