# Evaluation report - dev split - run `20261201T175345Z-006d0d20-e66287e6-skipfix__f-2__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.5437 | 0.5253 | 0.4971 |
| accuracy | 0.5028 | 0.5061 | 0.5043 |
| balanced accuracy | 0.5021 | 0.5053 | 0.5044 |
| precision (up) | 0.5102 | 0.5203 | 0.5196 |
| recall / sensitivity (up) | 0.5457 | 0.5305 | 0.5013 |
| specificity (down) | 0.4584 | 0.4801 | 0.5074 |
| F1 (up) | 0.5274 | 0.5253 | 0.5103 |
| MCC | 0.0042 | 0.0106 | 0.0087 |
| AUC | 0.5141 | 0.5136 | 0.5104 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0079 | 0.0151 | 0.0168 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2477 / 2378 / 2013 / 2062 | 2682 / 2473 / 2284 / 2374 | 2657 / 2457 / 2531 / 2643 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.7327 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0054 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5051 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0122 |
| Gaussian readout of the raw heads: calls up | 0.6782 | 0.7191 | 0.7327 |
| Gaussian readout of the raw heads: MCC | -0.0010 | 0.0027 | -0.0054 |
| Gaussian readout of the raw heads: AUC | 0.5015 | 0.5114 | 0.5052 |
| Gaussian readout of the raw heads: Brier | 0.2680 | 0.2748 | 0.2734 |
| Gaussian readout of the raw heads: ECE | 0.1062 | 0.1346 | 0.1362 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.44 |
| RMSE ($), raw heads | 130.62 | 159.75 | 184.65 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.14 |
| MAE ($), raw heads | 84.37 | 102.97 | 119.58 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0015 |
| skill vs zero, raw heads | -0.0379 | -0.0423 | -0.0342 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0009 |
| EV, raw heads | -0.0366 | -0.0419 | -0.0341 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0180 | 0.0468 | 0.0576 |
| corr, Spearman, raw heads | 0.0094 | 0.0278 | 0.0368 |
| mean predicted ($), served | 0.00 | 0.00 | 0.82 |
| mean predicted ($), raw heads | 13.35 | 18.32 | 24.05 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.6868 | 0.7367 | 0.7451 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0341 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.72 | 73.51 | 85.02 |
| CRPSS vs constant variance | 0.0277 | 0.0269 | 0.0295 |
| NLL | 6.1792 | 6.4312 | 6.5953 |
| PIT KS | 0.0255 | 0.0294 | 0.0294 |
| var / err^2 Spearman | 0.3721 | 0.3657 | 0.3824 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8972 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.66 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0280 | [-0.0101, 0.0600] | NOISE |
| h1 | 0.0288 | [-0.0058, 0.0658] | NOISE |
| h2 | 0.0126 | [-0.0287, 0.0527] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.034) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8723 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.8095 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.6932 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7942 | 0.7764 | 0.7680 | 0.6721 |
| expected if the two signs were independent | 0.5333 | 0.5286 | 0.5134 | 0.4112 |

- P(up) unanimity (all three horizons call the same side): 0.8551

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0042 vs 0.0716 (-0.0674): does not beat, significantly worse (boot z -2.84) | 0.0106 vs 0.0301 (-0.0195): does not beat, noise (boot z -0.71) | 0.0087 vs 0.0353 (-0.0265): does not beat, noise (boot z -0.90) |
| logreg_lags | direction/auc | 0.5141 vs 0.5394 (-0.0253): does not beat, noise (boot z -1.83) | 0.5136 vs 0.5258 (-0.0122): does not beat, noise (boot z -0.75) | 0.5104 vs 0.5259 (-0.0155): does not beat, noise (boot z -0.87) |
| logreg_lags | direction/brier | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.24) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +0.66) | 0.2500 vs 0.2503 (+0.0002): beats, noise (DM z +0.25) |
| logreg_lags | direction/ece_pos | 0.0079 vs 0.0195 (+0.0116): beats, noise (boot z +1.08) | 0.0151 vs 0.0182 (+0.0030): beats, noise (boot z +0.41) | 0.0168 vs 0.0182 (+0.0014): beats, noise (boot z +0.17) |
| logreg_lags | direction/acc | 0.5028 vs 0.5352 (-0.0324): does not beat, significantly worse (DM z -2.63) | 0.5061 vs 0.5161 (-0.0100): does not beat, noise (DM z -0.74) | 0.5043 vs 0.5183 (-0.0140): does not beat, noise (DM z -0.96) |
| logreg_lags | direction/bal_acc | 0.5021 vs 0.5357 (-0.0336): does not beat, significantly worse (boot z -2.84) | 0.5053 vs 0.5150 (-0.0097): does not beat, noise (boot z -0.71) | 0.5044 vs 0.5176 (-0.0133): does not beat, noise (boot z -0.89) |
| class_prior | direction/mcc | 0.0042 vs 0.0000 (+0.0042): beats, noise (boot z +0.19) | 0.0106 vs 0.0000 (+0.0106): beats, noise (boot z +0.43) | 0.0087 vs 0.0000 (+0.0087): beats, noise (boot z +0.35) |
| class_prior | direction/auc | 0.5141 vs 0.5000 (+0.0141): beats, noise (boot z +1.02) | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +0.87) | 0.5104 vs 0.5000 (+0.0104): beats, noise (boot z +0.63) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.67) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.02) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.10) |
| class_prior | direction/ece_pos | 0.0079 vs 0.0100 (+0.0021): beats, noise (boot z +0.32) | 0.0151 vs 0.0146 (-0.0006): does not beat, noise (boot z -0.07) | 0.0168 vs 0.0152 (-0.0016): does not beat, noise (boot z -0.25) |
| class_prior | direction/acc | 0.5028 vs 0.4917 (+0.0111): beats, noise (DM z +0.62) | 0.5061 vs 0.5152 (-0.0092): does not beat, noise (DM z -0.46) | 0.5043 vs 0.4848 (+0.0194): beats, noise (DM z +0.91) |
| class_prior | direction/bal_acc | 0.5021 vs 0.5000 (+0.0021): beats, noise (boot z +0.19) | 0.5053 vs 0.5000 (+0.0053): beats, noise (boot z +0.43) | 0.5044 vs 0.5000 (+0.0044): beats, noise (boot z +0.35) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.44 vs 181.57 (+0.13, +0.07%): beats (DM z +2.04) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.14 vs 114.19 (+0.04, +0.04%): beats, noise (DM z +1.06) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.44 vs 181.51 (+0.07, +0.04%): beats, noise (DM z +1.45) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.14 vs 114.18 (+0.04, +0.03%): beats, noise (DM z +1.10) |
| const_var | variance/crps | 60.72 vs 62.45 (+1.73, +2.77%): beats (DM z +10.50) | 73.51 vs 75.54 (+2.03, +2.69%): beats (DM z +8.99) | 85.02 vs 87.60 (+2.58, +2.95%): beats (DM z +7.63) |
| const_var | variance/nll | 6.1792 vs 6.4307 (+0.2515): beats (DM z +4.76) | 6.4312 vs 6.6279 (+0.1967): beats (DM z +3.54) | 6.5953 vs 6.7843 (+0.1890): beats (DM z +2.46) |
| const_var | variance/pit_ks | 0.0255 vs 0.0348 (+0.0093): beats, noise (boot z +1.90) | 0.0294 vs 0.0428 (+0.0134): beats, noise (boot z +1.95) | 0.0294 vs 0.0450 (+0.0156): beats (boot z +3.45) |
| const_var | variance/corr_var_err2_spearman | 0.3721 vs 0.0000 (+0.3721): beats (boot z +13.01) | 0.3657 vs 0.0000 (+0.3657): beats (boot z +12.10) | 0.3824 vs 0.0000 (+0.3824): beats (boot z +12.13) |

## Backtest (costs included)

- n_trades: 512
- total_return: 0.0296
- sharpe_net: 4.1473
- sharpe_gross: 4.1473
- sortino: 5.8579
- max_drawdown: 0.0504
- hit_rate: 0.5762
- hit_rate_gross: 0.5762
- profit_factor: 1.0815
- avg_hold_bars: 9.0938
- exposure: 0.3135
- turnover: 1043.8932
- fees_paid: 0.0000
- traded_notional: 10439572.8806
- breakeven_cost_bps: 0.5675
- gross_edge_per_trade_bps: 0.5897
- costs_paid: 0.0000
- gross_pnl: 296.2318
- net_pnl: 296.2318

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 445.5167, indicator 793.4033 (clip 20).
Clipped steps over the run: main 68.0000, indicator 80.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.6382 / 13.5928 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0440 / 4.3857 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5005 / 55.9313 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.1127 / 15.2727 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 59.7051 / 265.8173 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.5956 / 75.7641 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 328.9149 / 791.5784 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 50.6885 / 167.1127 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 141.1343 / 793.4033 | 10.0000 / 12.0000 | 23.3% / 27.9% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 445.5167 / 474.8357 | 13.0000 / 11.0000 | 30.2% / 25.6% | 0.0000 | 3069.0000 / 3395.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 228.5377 / 348.6426 | 17.0000 / 18.0000 | 39.5% / 41.9% | 0.0000 | 3015.0000 / 3403.0000 / 3611.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 190.6160 / 247.9710 | 21.0000 / 19.0000 | 48.8% / 44.2% | 0.0000 | 3103.0000 / 3387.0000 / 3544.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.473 (corr skip/tower=-0.165), h1=0.543 (corr skip/tower=-0.161), h2=0.397 (corr skip/tower=-0.078).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.132, long_above 0.5211, short_below 0.4789, median 0.5021. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.96% | +4.15 | +5.04% | 512 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.48% .. +6.10%) | -0.53% | -0.88 | | |

The random null enters at the strategy's rate (0.0502 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 77% on net Sharpe and 83% on gross return.
