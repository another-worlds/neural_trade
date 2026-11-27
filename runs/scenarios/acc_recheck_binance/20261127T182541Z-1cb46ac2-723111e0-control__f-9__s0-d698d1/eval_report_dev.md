# Evaluation report - dev split - run `20261127T182541Z-1cb46ac2-723111e0-control__f-9__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.6345 | 0.4973 | 0.5738 |
| accuracy | 0.5081 | 0.5150 | 0.5088 |
| balanced accuracy | 0.5147 | 0.5149 | 0.5128 |
| precision (up) | 0.4873 | 0.4848 | 0.4843 |
| recall / sensitivity (up) | 0.6499 | 0.5131 | 0.5872 |
| specificity (down) | 0.3794 | 0.5166 | 0.4384 |
| F1 (up) | 0.5570 | 0.4985 | 0.5308 |
| MCC | 0.0304 | 0.0297 | 0.0258 |
| AUC | 0.5123 | 0.5170 | 0.5075 |
| Brier | 0.2519 | 0.2510 | 0.2540 |
| ECE (positive class) | 0.0350 | 0.0326 | 0.0464 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 3750 / 3945 / 2412 / 2020 | 3038 / 3229 / 3451 / 2883 | 3551 / 3781 / 2951 / 2496 |
| Gaussian readout: calls up | 0.5726 | 0.5189 | 0.6351 |
| Gaussian readout: MCC | 0.0207 | 0.0100 | 0.0285 |
| Gaussian readout: AUC | 0.5117 | 0.5076 | 0.5181 |
| Gaussian readout: Brier | 0.2499 | 0.2498 | 0.2500 |
| Gaussian readout: ECE | 0.0246 | 0.0283 | 0.0329 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.71 | 348.57 | 399.54 |
| RMSE ($), raw heads | 286.73 | 349.51 | 401.35 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 194.94 | 238.57 | 271.72 |
| MAE ($), raw heads | 195.61 | 239.38 | 273.11 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | -0.0016 | -0.0037 |
| skill vs zero, raw heads | -0.0076 | -0.0070 | -0.0128 |
| EV, served | -0.0004 | -0.0015 | -0.0018 |
| EV, raw heads | -0.0075 | -0.0067 | -0.0088 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0187 | -0.0064 | 0.0087 |
| corr, Spearman, raw heads | -0.0056 | -0.0103 | 0.0050 |
| mean predicted ($), served | 0.03 | 0.34 | 4.88 |
| mean predicted ($), raw heads | 0.25 | 0.80 | 9.66 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.5804 | 0.5031 | 0.6201 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.1298 | 0.4321 | 0.5051 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 142.23 | 174.05 | 199.36 |
| CRPSS vs constant variance | 0.0408 | 0.0398 | 0.0367 |
| NLL | 6.9347 | 7.1342 | 7.3010 |
| PIT KS | 0.0324 | 0.0381 | 0.0480 |
| var / err^2 Spearman | 0.4367 | 0.4371 | 0.4208 |
| coverage of the 90% interval | 0.8931 | 0.8946 | 0.8862 |
| width of the 90% interval ($) | 847.13 | 1041.87 | 1180.81 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0028 | [-0.0288, 0.0223] | NOISE |
| h1 | 0.0096 | [-0.0171, 0.0333] | NOISE |
| h2 | -0.0126 | [-0.0392, 0.0114] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.130 / h1 0.432 / h2 0.505) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6806 | 0.9241 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7762 | 0.8283 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.4947 | 0.7550 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6023 | 0.7131 | 0.6031 | 0.2963 |
| expected if the two signs were independent | 0.5207 | 0.4999 | 0.5164 | 0.1763 |

- P(up) unanimity (all three horizons call the same side): 0.4017

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0304 vs 0.0109 (+0.0195): beats, noise (boot z +0.90) | 0.0297 vs 0.0253 (+0.0044): beats, noise (boot z +0.15) | 0.0258 vs 0.0397 (-0.0139): does not beat, noise (boot z -0.54) |
| logreg_lags | direction/auc | 0.5123 vs 0.5098 (+0.0026): beats, noise (boot z +0.21) | 0.5170 vs 0.5194 (-0.0024): does not beat, noise (boot z -0.12) | 0.5075 vs 0.5262 (-0.0187): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/brier | 0.2519 vs 0.2507 (-0.0012): does not beat, noise (DM z -1.29) | 0.2510 vs 0.2505 (-0.0005): does not beat, noise (DM z -0.34) | 0.2540 vs 0.2504 (-0.0036): does not beat, significantly worse (DM z -2.53) |
| logreg_lags | direction/ece_pos | 0.0350 vs 0.0273 (-0.0077): does not beat, noise (boot z -1.92) | 0.0326 vs 0.0390 (+0.0064): beats, noise (boot z +1.06) | 0.0464 vs 0.0401 (-0.0063): does not beat, noise (boot z -1.83) |
| logreg_lags | direction/acc | 0.5081 vs 0.5080 (+0.0001): beats, noise (DM z +0.01) | 0.5150 vs 0.5115 (+0.0035): beats, noise (DM z +0.24) | 0.5088 vs 0.5173 (-0.0085): does not beat, noise (DM z -0.62) |
| logreg_lags | direction/bal_acc | 0.5147 vs 0.5054 (+0.0092): beats, noise (boot z +0.87) | 0.5149 vs 0.5126 (+0.0022): beats, noise (boot z +0.15) | 0.5128 vs 0.5198 (-0.0070): does not beat, noise (boot z -0.55) |
| class_prior | direction/mcc | 0.0304 vs 0.0000 (+0.0304): beats, noise (boot z +1.70) | 0.0297 vs 0.0000 (+0.0297): beats, noise (boot z +1.57) | 0.0258 vs 0.0000 (+0.0258): beats, noise (boot z +1.52) |
| class_prior | direction/auc | 0.5123 vs 0.5000 (+0.0123): beats, noise (boot z +1.09) | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.46) | 0.5075 vs 0.5000 (+0.0075): beats, noise (boot z +0.67) |
| class_prior | direction/brier | 0.2519 vs 0.2497 (-0.0022): does not beat, significantly worse (DM z -2.41) | 0.2510 vs 0.2498 (-0.0012): does not beat, noise (DM z -1.27) | 0.2540 vs 0.2499 (-0.0041): does not beat, significantly worse (DM z -3.42) |
| class_prior | direction/ece_pos | 0.0350 vs 0.0179 (-0.0171): does not beat, significantly worse (boot z -4.80) | 0.0326 vs 0.0266 (-0.0061): does not beat, noise (boot z -1.04) | 0.0464 vs 0.0242 (-0.0221): does not beat, significantly worse (boot z -5.69) |
| class_prior | direction/acc | 0.5081 vs 0.5242 (-0.0161): does not beat, noise (DM z -0.97) | 0.5150 vs 0.5301 (-0.0152): does not beat, noise (DM z -0.92) | 0.5088 vs 0.5268 (-0.0180): does not beat, noise (DM z -0.91) |
| class_prior | direction/bal_acc | 0.5147 vs 0.5000 (+0.0147): beats, noise (boot z +1.70) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.57) | 0.5128 vs 0.5000 (+0.0128): beats, noise (boot z +1.52) |
| zero_delta | delta/rmse | 285.71 vs 285.65 (-0.06, -0.02%): does not beat, noise (DM z -0.86) | 348.57 vs 348.29 (-0.28, -0.08%): does not beat, noise (DM z -0.82) | 399.54 vs 398.81 (-0.73, -0.18%): does not beat, noise (DM z -1.12) |
| zero_delta | delta/mae | 194.94 vs 194.91 (-0.03, -0.01%): does not beat, noise (DM z -0.64) | 238.57 vs 238.44 (-0.13, -0.06%): does not beat, noise (DM z -0.56) | 271.72 vs 271.41 (-0.31, -0.11%): does not beat, noise (DM z -0.63) |
| mean_delta | delta/rmse | 285.71 vs 285.55 (-0.16, -0.05%): does not beat, significantly worse (DM z -2.10) | 348.57 vs 348.12 (-0.45, -0.13%): does not beat, noise (DM z -1.31) | 399.54 vs 398.54 (-1.00, -0.25%): does not beat, noise (DM z -1.46) |
| mean_delta | delta/mae | 194.94 vs 194.84 (-0.10, -0.05%): does not beat, noise (DM z -1.69) | 238.57 vs 238.31 (-0.26, -0.11%): does not beat, noise (DM z -1.03) | 271.72 vs 271.26 (-0.46, -0.17%): does not beat, noise (DM z -0.85) |
| const_var | variance/crps | 142.23 vs 148.28 (+6.05, +4.08%): beats (DM z +11.54) | 174.05 vs 181.27 (+7.22, +3.98%): beats (DM z +8.88) | 199.36 vs 206.96 (+7.60, +3.67%): beats (DM z +6.52) |
| const_var | variance/nll | 6.9347 vs 7.2674 (+0.3326): beats (DM z +8.10) | 7.1342 vs 7.4558 (+0.3216): beats (DM z +6.27) | 7.3010 vs 7.5738 (+0.2728): beats (DM z +4.52) |
| const_var | variance/pit_ks | 0.0324 vs 0.0504 (+0.0180): beats (boot z +3.39) | 0.0381 vs 0.0508 (+0.0126): beats (boot z +2.17) | 0.0480 vs 0.0507 (+0.0027): beats, noise (boot z +0.37) |
| const_var | variance/corr_var_err2_spearman | 0.4367 vs 0.0000 (+0.4367): beats (boot z +20.74) | 0.4371 vs 0.0000 (+0.4371): beats (boot z +19.24) | 0.4208 vs 0.0000 (+0.4208): beats (boot z +16.11) |

## Backtest (costs included)

- n_trades: 751
- total_return: -0.1260
- sharpe_net: -5.8912
- sharpe_gross: -5.8912
- sortino: -8.3470
- max_drawdown: 0.1508
- hit_rate: 0.4967
- hit_rate_gross: 0.4967
- profit_factor: 0.8916
- avg_hold_bars: 10.5100
- exposure: 0.5315
- turnover: 1424.0922
- fees_paid: 0.0000
- traded_notional: 14238826.9624
- breakeven_cost_bps: -1.7696
- gross_edge_per_trade_bps: -1.6952
- costs_paid: 0.0000
- gross_pnl: -1259.8757
- net_pnl: -1259.8757

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 40.1196, indicator 222.2281 (clip 20).
Clipped steps over the run: main 7.0000, indicator 24.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.1196 / 13.2447 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.4492 / 9.4746 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5316 / 6.6536 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2588 / 4.5126 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.5724 / 34.9442 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.2875 / 18.7324 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.9026 / 222.2281 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.2077 / 34.3827 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 18.5630 / 74.4265 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3659.0000 / 3913.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 17.4204 / 50.3735 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3684.0000 / 3904.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 37.9999 / 71.4362 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3618.0000 / 3898.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.774 (corr skip/tower=-0.868), h1=0.038 (corr skip/tower=-0.342), h2=0.754 (corr skip/tower=-0.707).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2295, long_above 0.5186, short_below 0.4509, median 0.4874. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -12.60% | -5.89 | +15.08% | 751 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -13.74% .. +19.70%) | +0.51% | +0.31 | | |

The random null enters at the strategy's rate (0.1079 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 8% of its seeds on net return, 11% on net Sharpe and 8% on gross return.
