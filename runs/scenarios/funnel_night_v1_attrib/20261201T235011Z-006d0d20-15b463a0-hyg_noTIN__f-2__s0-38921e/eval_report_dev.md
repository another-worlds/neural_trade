# Evaluation report - dev split - run `20261201T235011Z-006d0d20-15b463a0-hyg_noTIN__f-2__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4647 | 0.4972 | 0.4129 |
| accuracy | 0.5166 | 0.5091 | 0.4973 |
| balanced accuracy | 0.5172 | 0.5092 | 0.4999 |
| precision (up) | 0.5267 | 0.5245 | 0.5151 |
| recall / sensitivity (up) | 0.4816 | 0.5061 | 0.4128 |
| specificity (down) | 0.5527 | 0.5123 | 0.5870 |
| F1 (up) | 0.5032 | 0.5151 | 0.4583 |
| MCC | 0.0344 | 0.0184 | -0.0002 |
| AUC | 0.5251 | 0.5137 | 0.5109 |
| Brier | 0.2500 | 0.2509 | 0.2508 |
| ECE (positive class) | 0.0142 | 0.0200 | 0.0237 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2186 / 1964 / 2427 / 2353 | 2559 / 2320 / 2437 / 2497 | 2188 / 2060 / 2928 / 3112 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3316 | 0.4065 | 0.4478 |
| Gaussian readout of the raw heads: MCC | 0.0314 | 0.0206 | 0.0030 |
| Gaussian readout of the raw heads: AUC | 0.5170 | 0.5159 | 0.5029 |
| Gaussian readout of the raw heads: Brier | 0.2529 | 0.2543 | 0.2574 |
| Gaussian readout of the raw heads: ECE | 0.0442 | 0.0557 | 0.0679 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.57 |
| RMSE ($), raw heads | 129.03 | 157.80 | 183.46 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.19 |
| MAE ($), raw heads | 81.97 | 99.21 | 115.44 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0128 | -0.0169 | -0.0209 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0093 | -0.0136 | -0.0170 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0087 | -0.0127 | -0.0147 |
| corr, Spearman, raw heads | 0.0137 | 0.0183 | 0.0052 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -3.76 | -3.76 | -4.64 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.3445 | 0.4018 | 0.4683 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.37 | 73.21 | 84.99 |
| CRPSS vs constant variance | 0.0333 | 0.0309 | 0.0299 |
| NLL | 6.1609 | 6.4295 | 6.6123 |
| PIT KS | 0.0306 | 0.0352 | 0.0363 |
| var / err^2 Spearman | 0.3991 | 0.3930 | 0.3917 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8968 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.52 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0214 | [-0.0136, 0.0578] | NOISE |
| h1 | 0.0107 | [-0.0303, 0.0572] | NOISE |
| h2 | 0.0251 | [-0.0132, 0.0653] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7415 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.7044 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4886 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5833 | 0.5845 | 0.7028 | 0.4627 |
| expected if the two signs were independent | 0.4878 | 0.4886 | 0.5017 | 0.3299 |

- P(up) unanimity (all three horizons call the same side): 0.8222

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0344 vs 0.0716 (-0.0372): does not beat, significantly worse (boot z -2.60) | 0.0184 vs 0.0301 (-0.0116): does not beat, noise (boot z -1.04) | -0.0002 vs 0.0353 (-0.0354): does not beat, significantly worse (boot z -2.56) |
| logreg_lags | direction/auc | 0.5251 vs 0.5394 (-0.0143): does not beat, significantly worse (boot z -2.24) | 0.5137 vs 0.5258 (-0.0121): does not beat, noise (boot z -1.90) | 0.5109 vs 0.5259 (-0.0150): does not beat, significantly worse (boot z -1.98) |
| logreg_lags | direction/brier | 0.2500 vs 0.2496 (-0.0003): does not beat, noise (DM z -1.10) | 0.2509 vs 0.2506 (-0.0003): does not beat, noise (DM z -1.04) | 0.2508 vs 0.2503 (-0.0005): does not beat, noise (DM z -1.27) |
| logreg_lags | direction/ece_pos | 0.0142 vs 0.0195 (+0.0053): beats, noise (boot z +0.62) | 0.0200 vs 0.0182 (-0.0018): does not beat, noise (boot z -0.43) | 0.0237 vs 0.0182 (-0.0055): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/acc | 0.5166 vs 0.5352 (-0.0186): does not beat, significantly worse (DM z -2.74) | 0.5091 vs 0.5161 (-0.0069): does not beat, noise (DM z -1.21) | 0.4973 vs 0.5183 (-0.0210): does not beat, significantly worse (DM z -2.70) |
| logreg_lags | direction/bal_acc | 0.5172 vs 0.5357 (-0.0185): does not beat, significantly worse (boot z -2.60) | 0.5092 vs 0.5150 (-0.0058): does not beat, noise (boot z -1.03) | 0.4999 vs 0.5176 (-0.0177): does not beat, significantly worse (boot z -2.59) |
| class_prior | direction/mcc | 0.0344 vs 0.0000 (+0.0344): beats, noise (boot z +1.43) | 0.0184 vs 0.0000 (+0.0184): beats, noise (boot z +0.65) | -0.0002 vs 0.0000 (-0.0002): does not beat, noise (boot z -0.01) |
| class_prior | direction/auc | 0.5251 vs 0.5000 (+0.0251): beats, noise (boot z +1.58) | 0.5137 vs 0.5000 (+0.0137): beats, noise (boot z +0.72) | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +0.54) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0001): beats, noise (DM z +0.09) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -0.89) | 0.2508 vs 0.2500 (-0.0008): does not beat, noise (DM z -0.80) |
| class_prior | direction/ece_pos | 0.0142 vs 0.0100 (-0.0042): does not beat, noise (boot z -0.79) | 0.0200 vs 0.0146 (-0.0054): does not beat, noise (boot z -0.78) | 0.0237 vs 0.0152 (-0.0085): does not beat, noise (boot z -0.96) |
| class_prior | direction/acc | 0.5166 vs 0.4917 (+0.0249): beats, noise (DM z +1.48) | 0.5091 vs 0.5152 (-0.0061): does not beat, noise (DM z -0.29) | 0.4973 vs 0.4848 (+0.0124): beats, noise (DM z +0.63) |
| class_prior | direction/bal_acc | 0.5172 vs 0.5000 (+0.0172): beats, noise (boot z +1.43) | 0.5092 vs 0.5000 (+0.0092): beats, noise (boot z +0.65) | 0.4999 vs 0.5000 (-0.0001): does not beat, noise (boot z -0.01) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.57 vs 181.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.19 vs 114.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.57 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.19 vs 114.18 (-0.01, -0.00%): does not beat, noise (DM z -0.19) |
| const_var | variance/crps | 60.37 vs 62.45 (+2.08, +3.33%): beats (DM z +10.83) | 73.21 vs 75.54 (+2.33, +3.09%): beats (DM z +8.63) | 84.99 vs 87.60 (+2.62, +2.99%): beats (DM z +7.64) |
| const_var | variance/nll | 6.1609 vs 6.4307 (+0.2699): beats (DM z +4.55) | 6.4295 vs 6.6279 (+0.1985): beats (DM z +3.04) | 6.6123 vs 6.7843 (+0.1720): beats (DM z +2.44) |
| const_var | variance/pit_ks | 0.0306 vs 0.0348 (+0.0042): beats, noise (boot z +0.52) | 0.0352 vs 0.0428 (+0.0077): beats, noise (boot z +0.72) | 0.0363 vs 0.0450 (+0.0087): beats, noise (boot z +0.82) |
| const_var | variance/corr_var_err2_spearman | 0.3991 vs 0.0000 (+0.3991): beats (boot z +13.55) | 0.3930 vs 0.0000 (+0.3930): beats (boot z +12.60) | 0.3917 vs 0.0000 (+0.3917): beats (boot z +12.08) |

## Backtest (costs included)

- n_trades: 581
- total_return: -0.0376
- sharpe_net: -4.7004
- sharpe_gross: -4.7004
- sortino: -6.3770
- max_drawdown: 0.0497
- hit_rate: 0.5353
- hit_rate_gross: 0.5353
- profit_factor: 0.9125
- avg_hold_bars: 10.3425
- exposure: 0.4047
- turnover: 1142.9500
- fees_paid: 0.0000
- traded_notional: 11429877.5618
- breakeven_cost_bps: -0.6574
- gross_edge_per_trade_bps: -0.6405
- costs_paid: 0.0000
- gross_pnl: -375.6754
- net_pnl: -375.6754

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 307.2457, indicator 1155.0522 (clip 20).
Clipped steps over the run: main 41.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.6686 / 10.2532 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6162 / 11.1669 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 76.0172 / 335.2535 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.0472 / 18.3014 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.9710 / 36.2385 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 70.4190 / 242.3694 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 36.8238 / 65.4873 | 5.0000 / 8.0000 | 11.6% / 18.6% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 64.9515 / 119.5992 | 5.0000 / 8.0000 | 11.6% / 18.6% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 221.2990 / 1155.0522 | 13.0000 / 10.0000 | 30.2% / 23.3% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 307.2457 / 786.2165 | 14.0000 / 11.0000 | 32.6% / 25.6% | 0.0000 | 3069.0000 / 3395.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.861 (corr skip/tower=0.540), h1=0.862 (corr skip/tower=0.565), h2=0.846 (corr skip/tower=0.578).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9157, long_above 0.5196, short_below 0.4692, median 0.5000. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.76% | -4.70 | +4.97% | 581 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.41% .. +7.22%) | -0.32% | -0.51 | | |

The random null enters at the strategy's rate (0.0657 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 21% of its seeds on net return, 31% on net Sharpe and 21% on gross return.
