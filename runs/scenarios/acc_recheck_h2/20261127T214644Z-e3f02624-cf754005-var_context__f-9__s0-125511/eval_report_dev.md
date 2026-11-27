# Evaluation report - dev split - run `20261127T214644Z-e3f02624-cf754005-var_context__f-9__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.6189 | 0.5846 | 0.6171 |
| accuracy | 0.5064 | 0.5085 | 0.4960 |
| balanced accuracy | 0.5122 | 0.5136 | 0.5023 |
| precision (up) | 0.4856 | 0.4815 | 0.4750 |
| recall / sensitivity (up) | 0.6317 | 0.5991 | 0.6195 |
| specificity (down) | 0.3926 | 0.4281 | 0.3850 |
| F1 (up) | 0.5491 | 0.5339 | 0.5377 |
| MCC | 0.0250 | 0.0275 | 0.0046 |
| AUC | 0.5118 | 0.5119 | 0.4995 |
| Brier | 0.2524 | 0.2539 | 0.2572 |
| ECE (positive class) | 0.0377 | 0.0506 | 0.0557 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 3645 / 3861 / 2496 / 2125 | 3547 / 3820 / 2860 / 2374 | 3746 / 4140 / 2592 / 2301 |
| Gaussian readout: calls up | 0.6420 | 0.6180 | 0.6016 |
| Gaussian readout: MCC | 0.0048 | 0.0129 | 0.0135 |
| Gaussian readout: AUC | 0.4988 | 0.5046 | 0.5069 |
| Gaussian readout: Brier | 0.2500 | 0.2501 | 0.2501 |
| Gaussian readout: ECE | 0.0249 | 0.0326 | 0.0284 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.67 | 348.45 | 398.94 |
| RMSE ($), raw heads | 290.04 | 353.16 | 410.80 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 194.94 | 238.62 | 271.55 |
| MAE ($), raw heads | 198.03 | 242.57 | 280.69 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | -0.0009 | -0.0007 |
| skill vs zero, raw heads | -0.0310 | -0.0282 | -0.0610 |
| EV, served | -0.0001 | -0.0000 | -0.0002 |
| EV, raw heads | -0.0234 | -0.0214 | -0.0503 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0042 | 0.0130 | 0.0016 |
| corr, Spearman, raw heads | -0.0215 | -0.0126 | -0.0061 |
| mean predicted ($), served | 0.41 | 2.37 | 1.41 |
| mean predicted ($), raw heads | 14.52 | 14.51 | 22.07 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.6251 | 0.5942 | 0.5819 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.0280 | 0.1635 | 0.0637 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 141.38 | 173.30 | 198.60 |
| CRPSS vs constant variance | 0.0465 | 0.0440 | 0.0404 |
| NLL | 6.8885 | 7.0916 | 7.2561 |
| PIT KS | 0.0308 | 0.0346 | 0.0361 |
| var / err^2 Spearman | 0.4508 | 0.4416 | 0.4242 |
| coverage of the 90% interval | 0.8926 | 0.8931 | 0.8871 |
| width of the 90% interval ($) | 846.82 | 1035.63 | 1181.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0014 | [-0.0293, 0.0263] | NOISE |
| h1 | -0.0030 | [-0.0358, 0.0276] | NOISE |
| h2 | 0.0016 | [-0.0275, 0.0290] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.028 / h1 0.164 / h2 0.064) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7486 | 0.9752 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7736 | 0.1494 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.5608 | 0.1270 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7075 | 0.7274 | 0.6593 | 0.4118 |
| expected if the two signs were independent | 0.5272 | 0.5151 | 0.5185 | 0.2393 |

- P(up) unanimity (all three horizons call the same side): 0.5142

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0250 vs 0.0109 (+0.0141): beats, noise (boot z +0.64) | 0.0275 vs 0.0253 (+0.0023): beats, noise (boot z +0.08) | 0.0046 vs 0.0397 (-0.0351): does not beat, noise (boot z -1.27) |
| logreg_lags | direction/auc | 0.5118 vs 0.5098 (+0.0021): beats, noise (boot z +0.16) | 0.5119 vs 0.5194 (-0.0075): does not beat, noise (boot z -0.39) | 0.4995 vs 0.5262 (-0.0267): does not beat, noise (boot z -1.51) |
| logreg_lags | direction/brier | 0.2524 vs 0.2507 (-0.0018): does not beat, noise (DM z -1.76) | 0.2539 vs 0.2505 (-0.0033): does not beat, noise (DM z -1.95) | 0.2572 vs 0.2504 (-0.0067): does not beat, significantly worse (DM z -3.88) |
| logreg_lags | direction/ece_pos | 0.0377 vs 0.0273 (-0.0104): does not beat, significantly worse (boot z -2.63) | 0.0506 vs 0.0390 (-0.0116): does not beat, noise (boot z -1.82) | 0.0557 vs 0.0401 (-0.0156): does not beat, significantly worse (boot z -2.15) |
| logreg_lags | direction/acc | 0.5064 vs 0.5080 (-0.0016): does not beat, noise (DM z -0.15) | 0.5085 vs 0.5115 (-0.0030): does not beat, noise (DM z -0.22) | 0.4960 vs 0.5173 (-0.0213): does not beat, noise (DM z -1.53) |
| logreg_lags | direction/bal_acc | 0.5122 vs 0.5054 (+0.0067): beats, noise (boot z +0.62) | 0.5136 vs 0.5126 (+0.0010): beats, noise (boot z +0.07) | 0.5023 vs 0.5198 (-0.0176): does not beat, noise (boot z -1.29) |
| class_prior | direction/mcc | 0.0250 vs 0.0000 (+0.0250): beats, noise (boot z +1.30) | 0.0275 vs 0.0000 (+0.0275): beats, noise (boot z +1.31) | 0.0046 vs 0.0000 (+0.0046): beats, noise (boot z +0.25) |
| class_prior | direction/auc | 0.5118 vs 0.5000 (+0.0118): beats, noise (boot z +1.00) | 0.5119 vs 0.5000 (+0.0119): beats, noise (boot z +0.87) | 0.4995 vs 0.5000 (-0.0005): does not beat, noise (boot z -0.04) |
| class_prior | direction/brier | 0.2524 vs 0.2497 (-0.0027): does not beat, significantly worse (DM z -2.77) | 0.2539 vs 0.2498 (-0.0041): does not beat, significantly worse (DM z -2.79) | 0.2572 vs 0.2499 (-0.0073): does not beat, significantly worse (DM z -4.51) |
| class_prior | direction/ece_pos | 0.0377 vs 0.0179 (-0.0198): does not beat, significantly worse (boot z -4.93) | 0.0506 vs 0.0266 (-0.0240): does not beat, significantly worse (boot z -3.66) | 0.0557 vs 0.0242 (-0.0314): does not beat, significantly worse (boot z -4.30) |
| class_prior | direction/acc | 0.5064 vs 0.5242 (-0.0178): does not beat, noise (DM z -1.07) | 0.5085 vs 0.5301 (-0.0217): does not beat, noise (DM z -1.19) | 0.4960 vs 0.5268 (-0.0308): does not beat, noise (DM z -1.48) |
| class_prior | direction/bal_acc | 0.5122 vs 0.5000 (+0.0122): beats, noise (boot z +1.30) | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.31) | 0.5023 vs 0.5000 (+0.0023): beats, noise (boot z +0.25) |
| zero_delta | delta/rmse | 285.67 vs 285.65 (-0.03, -0.01%): does not beat, noise (DM z -0.81) | 348.45 vs 348.29 (-0.15, -0.04%): does not beat, noise (DM z -0.47) | 398.94 vs 398.81 (-0.14, -0.03%): does not beat, noise (DM z -0.60) |
| zero_delta | delta/mae | 194.94 vs 194.91 (-0.02, -0.01%): does not beat, noise (DM z -1.07) | 238.62 vs 238.44 (-0.19, -0.08%): does not beat, noise (DM z -0.92) | 271.55 vs 271.41 (-0.14, -0.05%): does not beat, noise (DM z -0.98) |
| mean_delta | delta/rmse | 285.67 vs 285.55 (-0.12, -0.04%): does not beat, noise (DM z -1.84) | 348.45 vs 348.12 (-0.33, -0.09%): does not beat, noise (DM z -0.94) | 398.94 vs 398.54 (-0.40, -0.10%): does not beat, noise (DM z -1.45) |
| mean_delta | delta/mae | 194.94 vs 194.84 (-0.10, -0.05%): does not beat, noise (DM z -1.90) | 238.62 vs 238.31 (-0.31, -0.13%): does not beat, noise (DM z -1.36) | 271.55 vs 271.26 (-0.29, -0.11%): does not beat, noise (DM z -1.44) |
| const_var | variance/crps | 141.38 vs 148.28 (+6.90, +4.65%): beats (DM z +10.73) | 173.30 vs 181.27 (+7.97, +4.40%): beats (DM z +8.70) | 198.60 vs 206.96 (+8.36, +4.04%): beats (DM z +7.81) |
| const_var | variance/nll | 6.8885 vs 7.2674 (+0.3789): beats (DM z +8.21) | 7.0916 vs 7.4558 (+0.3642): beats (DM z +6.75) | 7.2561 vs 7.5738 (+0.3176): beats (DM z +5.36) |
| const_var | variance/pit_ks | 0.0308 vs 0.0504 (+0.0196): beats (boot z +2.11) | 0.0346 vs 0.0508 (+0.0162): beats, noise (boot z +1.72) | 0.0361 vs 0.0507 (+0.0146): beats (boot z +2.19) |
| const_var | variance/corr_var_err2_spearman | 0.4508 vs 0.0000 (+0.4508): beats (boot z +20.62) | 0.4416 vs 0.0000 (+0.4416): beats (boot z +18.64) | 0.4242 vs 0.0000 (+0.4242): beats (boot z +15.53) |

## Backtest (costs included)

- n_trades: 674
- total_return: -0.0606
- sharpe_net: -2.6929
- sharpe_gross: -2.6929
- sortino: -3.8169
- max_drawdown: 0.1395
- hit_rate: 0.5015
- hit_rate_gross: 0.5015
- profit_factor: 0.9422
- avg_hold_bars: 10.1335
- exposure: 0.4599
- turnover: 1323.5529
- fees_paid: 0.0000
- traded_notional: 13233877.3029
- breakeven_cost_bps: -0.9159
- gross_edge_per_trade_bps: -0.8332
- costs_paid: 0.0000
- gross_pnl: -606.0253
- net_pnl: -606.0253

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 352.7628, indicator 1702.9025 (clip 20).
Clipped steps over the run: main 17.0000, indicator 36.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.1234 / 18.5882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.8056 / 10.7436 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 12.4257 / 29.1868 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.5726 / 11.7517 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.2738 / 72.8241 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.5613 / 52.5635 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.1420 / 78.6855 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 68.0263 / 146.7994 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 352.7628 / 805.9016 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3659.0000 / 3913.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 30.8202 / 96.3254 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3684.0000 / 3904.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 334.7110 / 1702.9025 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3618.0000 / 3898.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 109.0288 / 708.8195 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3711.0000 / 3901.0000 / 4039.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
Learned periods sitting at their configured bound: period/donchian_period_2=60.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.658 (corr skip/tower=-0.861), h1=0.041 (corr skip/tower=-0.402), h2=0.553 (corr skip/tower=-0.651).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2925, long_above 0.5321, short_below 0.4512, median 0.4964. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -6.06% | -2.69 | +13.95% | 674 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -17.24% .. +16.97%) | +0.31% | +0.22 | | |

The random null enters at the strategy's rate (0.0840 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 30% of its seeds on net return, 32% on net Sharpe and 30% on gross return.
