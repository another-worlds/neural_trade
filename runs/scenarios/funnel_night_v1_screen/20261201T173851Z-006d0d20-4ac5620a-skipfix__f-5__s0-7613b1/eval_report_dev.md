# Evaluation report - dev split - run `20261201T173851Z-006d0d20-4ac5620a-skipfix__f-5__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7760 | 0.7707 | 0.6779 |
| accuracy | 0.5190 | 0.5159 | 0.5129 |
| balanced accuracy | 0.5145 | 0.5116 | 0.5101 |
| precision (up) | 0.5175 | 0.5154 | 0.5153 |
| recall / sensitivity (up) | 0.7903 | 0.7821 | 0.6878 |
| specificity (down) | 0.2387 | 0.2411 | 0.3324 |
| F1 (up) | 0.6255 | 0.6213 | 0.5892 |
| MCC | 0.0349 | 0.0275 | 0.0216 |
| AUC | 0.5233 | 0.5221 | 0.5182 |
| Brier | 0.2498 | 0.2499 | 0.2498 |
| ECE (positive class) | 0.0152 | 0.0125 | 0.0084 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3841 / 3581 / 1123 / 1019 | 4195 / 3944 / 1253 / 1169 | 3880 / 3650 / 1817 / 1761 |
| Gaussian readout: calls up | 0.1990 | 0.0869 | 0.1415 |
| Gaussian readout: MCC | 0.0367 | 0.0187 | 0.0107 |
| Gaussian readout: AUC | 0.5245 | 0.5298 | 0.5143 |
| Gaussian readout: Brier | 0.2500 | 0.2505 | 0.2520 |
| Gaussian readout: ECE | 0.0203 | 0.0319 | 0.0413 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.04 | 124.27 | 143.93 |
| RMSE ($), raw heads | 102.11 | 124.93 | 144.10 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.26 | 85.29 | 99.10 |
| MAE ($), raw heads | 69.32 | 85.90 | 99.25 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0012 | -0.0043 | -0.0126 |
| skill vs zero, raw heads | -0.0026 | -0.0150 | -0.0150 |
| EV, served | 0.0000 | -0.0001 | -0.0066 |
| EV, raw heads | -0.0006 | -0.0027 | -0.0079 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0182 | 0.0201 | -0.0192 |
| corr, Spearman, raw heads | 0.0295 | 0.0342 | 0.0253 |
| mean predicted ($), served | -2.66 | -6.73 | -9.20 |
| mean predicted ($), raw heads | -3.63 | -12.32 | -10.22 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.2145 | 0.0926 | 0.1382 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.7320 | 0.5466 | 0.9000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.87 | 63.80 | 73.62 |
| CRPSS vs constant variance | 0.0416 | 0.0377 | 0.0394 |
| NLL | 5.9971 | 6.1949 | 6.3302 |
| PIT KS | 0.0819 | 0.0890 | 0.0833 |
| var / err^2 Spearman | 0.2137 | 0.1946 | 0.1774 |
| coverage of the 90% interval | 0.9049 | 0.9041 | 0.9008 |
| width of the 90% interval ($) | 320.65 | 396.43 | 458.42 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0320 | [-0.0089, 0.0778] | NOISE |
| h1 | 0.0295 | [-0.0113, 0.0736] | NOISE |
| h2 | 0.0349 | [-0.0055, 0.0781] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.732 / h1 0.547 / h2 0.900) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.9064 | 0.8692 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.4855 | 0.7688 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.4081 | 0.6620 | 0.3134 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3694 | 0.3029 | 0.3930 | 0.2103 |
| expected if the two signs were independent | 0.3415 | 0.2748 | 0.3738 | 0.1837 |

- P(up) unanimity (all three horizons call the same side): 0.8618

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0349 vs 0.0412 (-0.0064): does not beat, noise (boot z -0.65) | 0.0275 vs 0.0409 (-0.0134): does not beat, noise (boot z -1.40) | 0.0216 vs 0.0257 (-0.0042): does not beat, noise (boot z -0.46) |
| logreg_lags | direction/auc | 0.5233 vs 0.5243 (-0.0010): does not beat, noise (boot z -0.53) | 0.5221 vs 0.5249 (-0.0028): does not beat, noise (boot z -1.20) | 0.5182 vs 0.5219 (-0.0036): does not beat, noise (boot z -1.62) |
| logreg_lags | direction/brier | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.11) | 0.2499 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.03) | 0.2498 vs 0.2497 (-0.0000): does not beat, noise (DM z -0.05) |
| logreg_lags | direction/ece_pos | 0.0152 vs 0.0063 (-0.0088): does not beat, noise (boot z -0.98) | 0.0125 vs 0.0070 (-0.0054): does not beat, noise (boot z -0.59) | 0.0084 vs 0.0098 (+0.0014): beats, noise (boot z +0.12) |
| logreg_lags | direction/acc | 0.5190 vs 0.5222 (-0.0031): does not beat, noise (DM z -0.61) | 0.5159 vs 0.5219 (-0.0061): does not beat, noise (DM z -1.20) | 0.5129 vs 0.5149 (-0.0021): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/bal_acc | 0.5145 vs 0.5190 (-0.0045): does not beat, noise (boot z -1.00) | 0.5116 vs 0.5188 (-0.0073): does not beat, noise (boot z -1.66) | 0.5101 vs 0.5118 (-0.0017): does not beat, noise (boot z -0.39) |
| class_prior | direction/mcc | 0.0349 vs 0.0000 (+0.0349): beats, noise (boot z +1.55) | 0.0275 vs 0.0000 (+0.0275): beats, noise (boot z +1.18) | 0.0216 vs 0.0000 (+0.0216): beats, noise (boot z +0.86) |
| class_prior | direction/auc | 0.5233 vs 0.5000 (+0.0233): beats, noise (boot z +1.67) | 0.5221 vs 0.5000 (+0.0221): beats, noise (boot z +1.47) | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.11) |
| class_prior | direction/brier | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.36) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.30) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.42) |
| class_prior | direction/ece_pos | 0.0152 vs 0.0031 (-0.0120): does not beat, noise (boot z -1.05) | 0.0125 vs 0.0036 (-0.0089): does not beat, noise (boot z -0.79) | 0.0084 vs 0.0059 (-0.0025): does not beat, noise (boot z -0.21) |
| class_prior | direction/acc | 0.5190 vs 0.5082 (+0.0109): beats, noise (DM z +0.96) | 0.5159 vs 0.5079 (+0.0080): beats, noise (DM z +0.65) | 0.5129 vs 0.5078 (+0.0050): beats, noise (DM z +0.31) |
| class_prior | direction/bal_acc | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.56) | 0.5116 vs 0.5000 (+0.0116): beats, noise (boot z +1.18) | 0.5101 vs 0.5000 (+0.0101): beats, noise (boot z +0.86) |
| zero_delta | delta/rmse | 102.04 vs 101.98 (-0.06, -0.06%): does not beat, noise (DM z -0.54) | 124.27 vs 124.00 (-0.27, -0.22%): does not beat, noise (DM z -1.18) | 143.93 vs 143.03 (-0.90, -0.63%): does not beat, noise (DM z -1.89) |
| zero_delta | delta/mae | 69.26 vs 69.23 (-0.04, -0.05%): does not beat, noise (DM z -0.45) | 85.29 vs 85.06 (-0.23, -0.27%): does not beat, noise (DM z -1.22) | 99.10 vs 98.48 (-0.62, -0.63%): does not beat, noise (DM z -1.81) |
| mean_delta | delta/rmse | 102.04 vs 101.98 (-0.06, -0.06%): does not beat, noise (DM z -0.38) | 124.27 vs 124.01 (-0.26, -0.21%): does not beat, noise (DM z -0.84) | 143.93 vs 143.04 (-0.89, -0.62%): does not beat, noise (DM z -1.63) |
| mean_delta | delta/mae | 69.26 vs 69.24 (-0.02, -0.03%): does not beat, noise (DM z -0.20) | 85.29 vs 85.09 (-0.20, -0.24%): does not beat, noise (DM z -0.80) | 99.10 vs 98.52 (-0.58, -0.59%): does not beat, noise (DM z -1.33) |
| const_var | variance/crps | 51.87 vs 54.13 (+2.25, +4.16%): beats (DM z +14.82) | 63.80 vs 66.30 (+2.50, +3.77%): beats (DM z +9.04) | 73.62 vs 76.64 (+3.02, +3.94%): beats (DM z +7.81) |
| const_var | variance/nll | 5.9971 vs 6.0733 (+0.0762): beats (DM z +4.44) | 6.1949 vs 6.2715 (+0.0766): beats (DM z +3.96) | 6.3302 vs 6.4138 (+0.0836): beats (DM z +3.72) |
| const_var | variance/pit_ks | 0.0819 vs 0.1130 (+0.0310): beats (boot z +3.05) | 0.0890 vs 0.1103 (+0.0213): beats, noise (boot z +1.71) | 0.0833 vs 0.1107 (+0.0274): beats, noise (boot z +1.94) |
| const_var | variance/corr_var_err2_spearman | 0.2137 vs 0.0000 (+0.2137): beats (boot z +8.47) | 0.1946 vs 0.0000 (+0.1946): beats (boot z +6.99) | 0.1774 vs 0.0000 (+0.1774): beats (boot z +5.92) |

## Backtest (costs included)

- n_trades: 256
- total_return: 0.0193
- sharpe_net: 2.7853
- sharpe_gross: 2.7853
- sortino: 3.9647
- max_drawdown: 0.0280
- hit_rate: 0.5391
- hit_rate_gross: 0.5391
- profit_factor: 1.0862
- avg_hold_bars: 12.3516
- exposure: 0.2130
- turnover: 517.5652
- fees_paid: 0.0000
- traded_notional: 5175931.1354
- breakeven_cost_bps: 0.7445
- gross_edge_per_trade_bps: 0.7755
- costs_paid: 0.0000
- gross_pnl: 192.6771
- net_pnl: 192.6771

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 136.9659, indicator 416.3070 (clip 20).
Clipped steps over the run: main 17.0000, indicator 33.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.9005 / 15.8517 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7225 / 3.1073 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8379 / 12.4628 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.0428 / 13.2811 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.4755 / 17.6203 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.3585 / 86.3062 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 136.9659 / 416.3070 | 4.0000 / 12.0000 | 9.3% / 27.9% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.9788 / 57.9778 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 41.4529 / 294.0529 | 11.0000 / 13.0000 | 25.6% / 30.2% | 0.0000 | 3316.0000 / 3644.0000 / 3792.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.009 (corr skip/tower=-0.199), h1=0.999 (corr skip/tower=-0.137), h2=0.993 (corr skip/tower=0.021).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.727, long_above 0.5101, short_below 0.4973, median 0.5026. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.93% | +2.79 | +2.80% | 256 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.94% .. +3.75%) | -0.26% | -0.46 | | |

The random null enters at the strategy's rate (0.0219 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 76% of its seeds on net return, 70% on net Sharpe and 76% on gross return.
