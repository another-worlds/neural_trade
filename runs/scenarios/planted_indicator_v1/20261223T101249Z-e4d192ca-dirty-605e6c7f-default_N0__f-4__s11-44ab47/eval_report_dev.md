# Evaluation report - dev split - run `20261223T101249Z-e4d192ca-dirty-605e6c7f-default_N0__f-4__s11-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9180 | 10161 | 10680 |
| n_eff of the scored moves (n scored // bars ahead) | 918 | 677 | 534 |
| true up-rate | 0.4791 | 0.4752 | 0.4752 |
| calls up (predicted up-rate) | 0.4259 | 0.5307 | 0.5950 |
| accuracy | 0.5063 | 0.4918 | 0.4852 |
| balanced accuracy | 0.5032 | 0.4933 | 0.4899 |
| precision (up) | 0.4829 | 0.4688 | 0.4667 |
| recall / sensitivity (up) | 0.4293 | 0.5236 | 0.5844 |
| specificity (down) | 0.5772 | 0.4630 | 0.3954 |
| F1 (up) | 0.4545 | 0.4947 | 0.5190 |
| MCC | 0.0065 | -0.0134 | -0.0206 |
| AUC | 0.5018 | 0.4885 | 0.4787 |
| AUC unmasked (every bar that moved, no deadband) | 0.5012 | 0.4948 | 0.4858 |
| Brier | 0.2502 | 0.2505 | 0.2504 |
| ECE (positive class) | 0.0208 | 0.0268 | 0.0269 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0209 | 0.0248 | 0.0248 |
| TP / FP / TN / FN | 1888 / 2022 / 2760 / 2510 | 2528 / 2864 / 2469 / 2300 | 2966 / 3389 / 2216 / 2109 |
| Gaussian readout: calls up | 0.4532 | 0.2805 | 0.3237 |
| Gaussian readout: MCC | -0.0219 | -0.0005 | -0.0163 |
| Gaussian readout: AUC | 0.4951 | 0.5076 | 0.5174 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2494 |
| Gaussian readout: ECE | 0.0268 | 0.0173 | 0.0182 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 164.07 | 201.23 | 232.27 |
| RMSE ($), raw heads | 164.23 | 201.74 | 233.48 |
| RMSE ($), zero prediction | 163.84 | 201.10 | 232.20 |
| MAE ($), served | 114.44 | 141.97 | 163.75 |
| MAE ($), raw heads | 114.57 | 142.48 | 164.72 |
| MAE ($), zero prediction | 114.30 | 141.85 | 163.78 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0028 | -0.0012 | -0.0006 |
| skill vs zero, raw heads | -0.0047 | -0.0063 | -0.0110 |
| EV, served | -0.0029 | -0.0017 | -0.0010 |
| EV, raw heads | -0.0049 | -0.0069 | -0.0118 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0157 | -0.0131 | -0.0046 |
| corr, Spearman, raw heads | -0.0085 | 0.0046 | 0.0069 |
| mean predicted ($), served | -0.56 | -2.46 | -2.24 |
| mean predicted ($), raw heads | -0.77 | -5.84 | -8.41 |
| mean realised ($) | -3.36 | -5.08 | -6.70 |
| share predicted up, raw heads | 0.4344 | 0.2633 | 0.3075 |
| share realised up | 0.4853 | 0.4808 | 0.4796 |
| shrink beta (served = beta x raw, fit on cal) | 0.7250 | 0.4220 | 0.2661 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 83.81 | 104.04 | 120.62 |
| CRPSS vs constant variance | 0.0299 | 0.0281 | 0.0279 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0373 | 0.0343 | 0.0327 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0320 | 0.0273 | 0.0248 |
| NLL | 6.4122 | 6.6289 | 6.7739 |
| PIT KS | 0.0438 | 0.0426 | 0.0542 |
| var / err^2 Spearman | 0.3304 | 0.3193 | 0.2887 |
| coverage of the 90% interval | 0.8898 | 0.8824 | 0.8784 |
| width of the 90% interval ($) | 488.28 | 607.33 | 714.77 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0104 | [-0.0404, 0.0214] | NOISE |
| h1 | -0.0194 | [-0.0618, 0.0243] | NOISE |
| h2 | -0.0411 | [-0.0869, 0.0054] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.725 / h1 0.422 / h2 0.266) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7523 | 0.5505 | 0.6130 |
| abs(d h1) <= abs(d h2) | 0.7298 | 0.5202 | 0.5888 |
| full chain h0 <= h1 <= h2 | 0.5179 | 0.2347 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5838 | 0.5825 | 0.5678 | 0.2951 |
| expected if the two signs were independent | 0.5142 | 0.5029 | 0.4721 | 0.2248 |

- P(up) unanimity (all three horizons call the same side): 0.6609

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0065 vs -0.0054 (+0.0119): beats, noise (boot z +1.62) | -0.0134 vs -0.0100 (-0.0034): does not beat, noise (boot z -0.22) | -0.0206 vs -0.0262 (+0.0057): beats, noise (boot z +0.45) |
| logreg_lags | direction/auc | 0.5018 vs 0.5020 (-0.0002): does not beat, noise (boot z -0.07) | 0.4885 vs 0.4885 (+0.0000): beats, noise (boot z +0.00) | 0.4787 vs 0.4796 (-0.0009): does not beat, noise (boot z -0.26) |
| logreg_lags | direction/brier | 0.2502 vs 0.2506 (+0.0004): beats, noise (DM z +1.69) | 0.2505 vs 0.2515 (+0.0009): beats (DM z +2.98) | 0.2504 vs 0.2520 (+0.0015): beats (DM z +3.03) |
| logreg_lags | direction/ece_pos | 0.0208 vs 0.0227 (+0.0018): beats, noise (boot z +0.32) | 0.0268 vs 0.0340 (+0.0072): beats, noise (boot z +1.45) | 0.0269 vs 0.0379 (+0.0109): beats, noise (boot z +1.91) |
| logreg_lags | direction/acc | 0.5063 vs 0.4980 (+0.0083): beats (DM z +2.17) | 0.4918 vs 0.4852 (+0.0066): beats, noise (DM z +0.70) | 0.4852 vs 0.4779 (+0.0073): beats, noise (DM z +1.01) |
| logreg_lags | direction/bal_acc | 0.5032 vs 0.4973 (+0.0059): beats, noise (boot z +1.61) | 0.4933 vs 0.4954 (-0.0021): does not beat, noise (boot z -0.29) | 0.4899 vs 0.4880 (+0.0019): beats, noise (boot z +0.32) |
| contrarian | direction/mcc | 0.0065 vs -0.0048 (+0.0113): beats, noise (boot z +0.64) | -0.0134 vs -0.0032 (-0.0102): does not beat, noise (boot z -0.35) | -0.0206 vs -0.0194 (-0.0012): does not beat, noise (boot z -0.04) |
| contrarian | direction/auc | 0.5018 vs 0.4974 (+0.0044): beats, noise (boot z +0.51) | 0.4885 vs 0.4941 (-0.0056): does not beat, noise (boot z -0.41) | 0.4787 vs 0.4853 (-0.0066): does not beat, noise (boot z -0.47) |
| contrarian | direction/brier | 0.2502 vs 0.2503 (+0.0002): beats, noise (DM z +0.86) | 0.2505 vs 0.2508 (+0.0003): beats, noise (DM z +0.93) | 0.2504 vs 0.2511 (+0.0007): beats, noise (DM z +1.93) |
| contrarian | direction/ece_pos | 0.0208 vs 0.0224 (+0.0016): beats, noise (boot z +0.30) | 0.0268 vs 0.0331 (+0.0063): beats, noise (boot z +0.92) | 0.0269 vs 0.0357 (+0.0088): beats, noise (boot z +1.06) |
| contrarian | direction/acc | 0.5063 vs 0.4959 (+0.0105): beats, noise (DM z +1.10) | 0.4918 vs 0.4819 (+0.0098): beats, noise (DM z +0.57) | 0.4852 vs 0.4762 (+0.0090): beats, noise (DM z +0.54) |
| contrarian | direction/bal_acc | 0.5032 vs 0.4976 (+0.0056): beats, noise (boot z +0.64) | 0.4933 vs 0.4988 (-0.0055): does not beat, noise (boot z -0.42) | 0.4899 vs 0.4928 (-0.0029): does not beat, noise (boot z -0.22) |
| class_prior | direction/mcc | 0.0065 vs 0.0000 (+0.0065): beats, noise (boot z +0.29) | -0.0134 vs 0.0000 (-0.0134): does not beat, noise (boot z -0.54) | -0.0206 vs 0.0000 (-0.0206): does not beat, noise (boot z -0.75) |
| class_prior | direction/auc | 0.5018 vs 0.5000 (+0.0018): beats, noise (boot z +0.13) | 0.4885 vs 0.5000 (-0.0115): does not beat, noise (boot z -0.73) | 0.4787 vs 0.5000 (-0.0213): does not beat, noise (boot z -1.25) |
| class_prior | direction/brier | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.28) | 0.2505 vs 0.2505 (-0.0000): does not beat, noise (DM z -0.03) | 0.2504 vs 0.2506 (+0.0001): beats, noise (DM z +0.40) |
| class_prior | direction/ece_pos | 0.0208 vs 0.0231 (+0.0022): beats, noise (boot z +0.45) | 0.0268 vs 0.0336 (+0.0068): beats, noise (boot z +0.94) | 0.0269 vs 0.0347 (+0.0078): beats, noise (boot z +0.89) |
| class_prior | direction/acc | 0.5063 vs 0.4791 (+0.0272): beats, noise (DM z +1.36) | 0.4918 vs 0.4752 (+0.0166): beats, noise (DM z +0.83) | 0.4852 vs 0.4752 (+0.0100): beats, noise (DM z +0.50) |
| class_prior | direction/bal_acc | 0.5032 vs 0.5000 (+0.0032): beats, noise (boot z +0.29) | 0.4933 vs 0.5000 (-0.0067): does not beat, noise (boot z -0.54) | 0.4899 vs 0.5000 (-0.0101): does not beat, noise (boot z -0.75) |
| zero_delta | delta/rmse | 164.07 vs 163.84 (-0.23, -0.14%): does not beat, noise (DM z -1.43) | 201.23 vs 201.10 (-0.12, -0.06%): does not beat, noise (DM z -0.65) | 232.27 vs 232.20 (-0.06, -0.03%): does not beat, noise (DM z -0.29) |
| zero_delta | delta/mae | 114.44 vs 114.30 (-0.14, -0.12%): does not beat, noise (DM z -1.15) | 141.97 vs 141.85 (-0.12, -0.08%): does not beat, noise (DM z -0.77) | 163.75 vs 163.78 (+0.03, +0.02%): beats, noise (DM z +0.19) |
| mean_delta | delta/rmse | 164.07 vs 163.92 (-0.15, -0.09%): does not beat, noise (DM z -0.96) | 201.23 vs 201.24 (+0.02, +0.01%): beats, noise (DM z +0.08) | 232.27 vs 232.42 (+0.15, +0.06%): beats, noise (DM z +0.51) |
| mean_delta | delta/mae | 114.44 vs 114.40 (-0.04, -0.03%): does not beat, noise (DM z -0.27) | 141.97 vs 142.05 (+0.08, +0.06%): beats, noise (DM z +0.38) | 163.75 vs 164.08 (+0.33, +0.20%): beats, noise (DM z +1.19) |
| const_var | variance/crps | 83.81 vs 86.39 (+2.59, +2.99%): beats (DM z +9.10) | 104.04 vs 107.05 (+3.00, +2.81%): beats (DM z +9.31) | 120.62 vs 124.09 (+3.46, +2.79%): beats (DM z +7.22) |
| const_var | variance/nll | 6.4122 vs 6.5183 (+0.1061): beats (DM z +6.98) | 6.6289 vs 6.7235 (+0.0946): beats (DM z +7.69) | 6.7739 vs 6.8676 (+0.0937): beats (DM z +6.18) |
| const_var | variance/pit_ks | 0.0438 vs 0.0761 (+0.0323): beats (boot z +5.87) | 0.0426 vs 0.0820 (+0.0394): beats (boot z +5.84) | 0.0542 vs 0.0888 (+0.0346): beats (boot z +5.11) |
| const_var | variance/corr_var_err2_spearman | 0.3304 vs 0.0000 (+0.3304): beats (boot z +12.56) | 0.3193 vs 0.0000 (+0.3193): beats (boot z +11.33) | 0.2887 vs 0.0000 (+0.2887): beats (boot z +9.47) |
| rv_gauss | variance/crps | 83.81 vs 83.63 (-0.18, -0.21%): does not beat, noise (DM z -0.88) | 104.04 vs 104.12 (+0.08, +0.08%): beats, noise (DM z +0.26) | 120.62 vs 121.00 (+0.38, +0.31%): beats, noise (DM z +0.94) |
| rv_gauss | variance/nll | 6.4122 vs 6.4810 (+0.0688): beats (DM z +2.94) | 6.6289 vs 6.7024 (+0.0736): beats (DM z +2.94) | 6.7739 vs 6.8578 (+0.0839): beats (DM z +3.19) |
| rv_gauss | variance/pit_ks | 0.0438 vs 0.0269 (-0.0169): does not beat, significantly worse (boot z -2.35) | 0.0426 vs 0.0327 (-0.0099): does not beat, noise (boot z -1.05) | 0.0542 vs 0.0339 (-0.0202): does not beat, significantly worse (boot z -2.01) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3304 vs 0.3404 (-0.0100): does not beat, noise (boot z -1.32) | 0.3193 vs 0.3195 (-0.0003): does not beat, noise (boot z -0.03) | 0.2887 vs 0.2877 (+0.0010): beats, noise (boot z +0.10) |
| har | variance/crps | 83.81 vs 83.17 (-0.64, -0.77%): does not beat, significantly worse (DM z -3.84) | 104.04 vs 103.37 (-0.67, -0.65%): does not beat, significantly worse (DM z -2.78) | 120.62 vs 120.02 (-0.60, -0.50%): does not beat, significantly worse (DM z -2.00) |
| har | variance/nll | 6.4122 vs 6.4096 (-0.0027): does not beat, noise (DM z -0.22) | 6.6289 vs 6.6241 (-0.0048): does not beat, noise (DM z -0.34) | 6.7739 vs 6.7733 (-0.0006): does not beat, noise (DM z -0.04) |
| har | variance/pit_ks | 0.0438 vs 0.0266 (-0.0173): does not beat, significantly worse (boot z -4.08) | 0.0426 vs 0.0286 (-0.0140): does not beat, significantly worse (boot z -2.26) | 0.0542 vs 0.0337 (-0.0204): does not beat, significantly worse (boot z -3.59) |
| har | variance/corr_var_err2_spearman | 0.3304 vs 0.3535 (-0.0230): does not beat, significantly worse (boot z -2.52) | 0.3193 vs 0.3349 (-0.0156): does not beat, noise (boot z -1.59) | 0.2887 vs 0.3041 (-0.0154): does not beat, noise (boot z -1.35) |

## Backtest (costs included)

- n_trades: 397
- total_return: 0.0252
- sharpe_net: 4.4772
- sharpe_gross: 4.4772
- sortino: 6.5351
- max_drawdown: 0.0293
- hit_rate: 0.4584
- hit_rate_gross: 0.4584
- profit_factor: 1.0986
- avg_hold_bars: 12.1612
- exposure: 0.3251
- turnover: 806.8444
- fees_paid: 0.0000
- traded_notional: 8067829.1411
- breakeven_cost_bps: 0.6242
- gross_edge_per_trade_bps: 0.6438
- costs_paid: 0.0000
- gross_pnl: 251.8053
- net_pnl: 251.8053

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 66.4366, indicator 152.9754 (clip 20).
Clipped steps over the run: main 5.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 20.2964 / 6.6264 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3074.0000 / 3442.0000 / 3684.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1327 / 1.7408 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3452.0000 / 3625.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.4361 / 1.4632 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3464.0000 / 3669.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 37.5125 / 55.2540 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3768.0000 / 4183.0000 / 4476.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.5839 / 9.7522 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3113.0000 / 3485.0000 / 3658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 66.4366 / 152.9754 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3103.0000 / 3457.0000 / 3683.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 33.0677 / 35.1979 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3181.0000 / 3549.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 42.0721 / 55.8817 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3113.0000 / 3468.0000 / 3684.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.942 (corr skip/tower=0.136), h1=0.906 (corr skip/tower=0.164), h2=0.917 (corr skip/tower=0.133).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.109, long_above 0.5147, short_below 0.4936, median 0.5012. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.52% | +4.48 | +2.93% | 397 |
| buy and hold | -4.18% | -4.53 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.94% .. +4.69%) | -0.23% | -0.42 | | |

The random null enters at the strategy's rate (0.0396 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 76% on net Sharpe and 78% on gross return.
