# Evaluation report - dev split - run `20261223T124350Z-718e04a2-dirty-20b332b3-b193__f-2__s8-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 6848 | 7737 | 8489 |
| n_eff of the scored moves (n scored // bars ahead) | 684 | 515 | 424 |
| true up-rate | 0.4639 | 0.4531 | 0.4538 |
| calls up (predicted up-rate) | 0.4366 | 0.5104 | 0.5581 |
| accuracy | 0.5331 | 0.5343 | 0.5250 |
| balanced accuracy | 0.5287 | 0.5356 | 0.5307 |
| precision (up) | 0.4967 | 0.4877 | 0.4810 |
| recall / sensitivity (up) | 0.4674 | 0.5493 | 0.5916 |
| specificity (down) | 0.5900 | 0.5219 | 0.4697 |
| F1 (up) | 0.4816 | 0.5167 | 0.5306 |
| MCC | 0.0578 | 0.0709 | 0.0615 |
| AUC | 0.5424 | 0.5536 | 0.5429 |
| AUC unmasked (every bar that moved, no deadband) | 0.5298 | 0.5325 | 0.5245 |
| Brier | 0.2491 | 0.2482 | 0.2487 |
| ECE (positive class) | 0.0367 | 0.0481 | 0.0496 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0361 | 0.0469 | 0.0462 |
| TP / FP / TN / FN | 1485 / 1505 / 2166 / 1692 | 1926 / 2023 / 2208 / 1580 | 2279 / 2459 / 2178 / 1573 |
| Gaussian readout: calls up | 0.5594 | 0.6192 | 0.4602 |
| Gaussian readout: MCC | 0.0352 | 0.0353 | 0.0238 |
| Gaussian readout: AUC | 0.5287 | 0.5234 | 0.5186 |
| Gaussian readout: Brier | 0.2497 | 0.2500 | 0.2498 |
| Gaussian readout: ECE | 0.0358 | 0.0490 | 0.0456 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 45.16 | 56.60 | 65.60 |
| RMSE ($), raw heads | 45.70 | 57.91 | 67.05 |
| RMSE ($), zero prediction | 45.11 | 56.53 | 65.59 |
| MAE ($), served | 21.22 | 26.17 | 30.46 |
| MAE ($), raw heads | 21.42 | 26.84 | 31.36 |
| MAE ($), zero prediction | 21.23 | 26.16 | 30.46 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0025 | -0.0025 | -0.0004 |
| skill vs zero, raw heads | -0.0265 | -0.0494 | -0.0451 |
| EV, served | -0.0023 | -0.0021 | -0.0004 |
| EV, raw heads | -0.0253 | -0.0449 | -0.0459 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0657 | -0.0542 | -0.0229 |
| corr, Spearman, raw heads | 0.0234 | 0.0219 | 0.0168 |
| mean predicted ($), served | 0.07 | 0.17 | -0.01 |
| mean predicted ($), raw heads | 0.46 | 1.69 | -0.23 |
| mean realised ($) | -2.41 | -3.61 | -4.80 |
| share predicted up, raw heads | 0.5193 | 0.6304 | 0.4320 |
| share realised up | 0.4602 | 0.4544 | 0.4544 |
| shrink beta (served = beta x raw, fit on cal) | 0.1472 | 0.1035 | 0.0402 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 15.91 | 19.80 | 23.01 |
| CRPSS vs constant variance | 0.1819 | 0.1797 | 0.1822 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1927 | 0.1943 | 0.1956 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1884 | 0.1901 | 0.1909 |
| NLL | 4.6958 | 4.9726 | 5.0810 |
| PIT KS | 0.0849 | 0.0926 | 0.0927 |
| var / err^2 Spearman | 0.4984 | 0.4838 | 0.4871 |
| coverage of the 90% interval | 0.9036 | 0.9060 | 0.9106 |
| width of the 90% interval ($) | 97.93 | 122.61 | 144.28 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0396 | [0.0024, 0.0798] | WORKS |
| h1 | 0.0284 | [-0.0129, 0.0709] | NOISE |
| h2 | 0.0217 | [-0.0181, 0.0626] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.147 / h1 0.103 / h2 0.040) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7022 | 0.5788 | 0.6387 |
| abs(d h1) <= abs(d h2) | 0.6476 | 0.2340 | 0.6227 |
| full chain h0 <= h1 <= h2 | 0.3943 | 0.0382 | 0.3672 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7163 | 0.7407 | 0.7713 | 0.4860 |
| expected if the two signs were independent | 0.4932 | 0.5022 | 0.4929 | 0.2380 |

- P(up) unanimity (all three horizons call the same side): 0.6945

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0578 vs 0.0547 (+0.0031): beats, noise (boot z +0.13) | 0.0709 vs 0.0698 (+0.0011): beats, noise (boot z +0.05) | 0.0615 vs 0.0740 (-0.0125): does not beat, noise (boot z -0.48) |
| logreg_lags | direction/auc | 0.5424 vs 0.5457 (-0.0032): does not beat, noise (boot z -0.36) | 0.5536 vs 0.5549 (-0.0013): does not beat, noise (boot z -0.14) | 0.5429 vs 0.5573 (-0.0144): does not beat, noise (boot z -1.43) |
| logreg_lags | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats, noise (DM z +1.44) | 0.2482 vs 0.2493 (+0.0011): beats, noise (DM z +1.54) | 0.2487 vs 0.2495 (+0.0008): beats, noise (DM z +1.07) |
| logreg_lags | direction/ece_pos | 0.0367 vs 0.0506 (+0.0139): beats (boot z +2.32) | 0.0481 vs 0.0609 (+0.0127): beats (boot z +2.94) | 0.0496 vs 0.0633 (+0.0137): beats (boot z +4.04) |
| logreg_lags | direction/acc | 0.5331 vs 0.5028 (+0.0304): beats, noise (DM z +1.94) | 0.5343 vs 0.5043 (+0.0300): beats (DM z +2.14) | 0.5250 vs 0.4977 (+0.0273): beats, noise (DM z +1.74) |
| logreg_lags | direction/bal_acc | 0.5287 vs 0.5228 (+0.0059): beats, noise (boot z +0.51) | 0.5356 vs 0.5296 (+0.0060): beats, noise (boot z +0.54) | 0.5307 vs 0.5281 (+0.0025): beats, noise (boot z +0.21) |
| contrarian | direction/mcc | 0.0578 vs -0.0020 (+0.0598): beats, noise (boot z +1.76) | 0.0709 vs 0.0542 (+0.0167): beats, noise (boot z +0.50) | 0.0615 vs 0.0825 (-0.0210): does not beat, noise (boot z -0.63) |
| contrarian | direction/auc | 0.5424 vs 0.5432 (-0.0008): does not beat, noise (boot z -0.04) | 0.5536 vs 0.5628 (-0.0092): does not beat, noise (boot z -0.55) | 0.5429 vs 0.5701 (-0.0272): does not beat, noise (boot z -1.78) |
| contrarian | direction/brier | 0.2491 vs 0.2508 (+0.0017): beats (DM z +2.90) | 0.2482 vs 0.2503 (+0.0022): beats (DM z +2.71) | 0.2487 vs 0.2498 (+0.0011): beats, noise (DM z +1.43) |
| contrarian | direction/ece_pos | 0.0367 vs 0.0489 (+0.0122): beats (boot z +2.10) | 0.0481 vs 0.0616 (+0.0135): beats (boot z +2.93) | 0.0496 vs 0.0643 (+0.0146): beats (boot z +4.50) |
| contrarian | direction/acc | 0.5331 vs 0.4669 (+0.0663): beats (DM z +3.14) | 0.5343 vs 0.4747 (+0.0596): beats (DM z +2.87) | 0.5250 vs 0.4888 (+0.0363): beats, noise (DM z +1.86) |
| contrarian | direction/bal_acc | 0.5287 vs 0.4996 (+0.0292): beats (boot z +2.15) | 0.5356 vs 0.5145 (+0.0211): beats, noise (boot z +1.45) | 0.5307 vs 0.5255 (+0.0052): beats, noise (boot z +0.36) |
| class_prior | direction/mcc | 0.0578 vs 0.0000 (+0.0578): beats (boot z +2.35) | 0.0709 vs 0.0000 (+0.0709): beats (boot z +2.56) | 0.0615 vs 0.0000 (+0.0615): beats (boot z +2.11) |
| class_prior | direction/auc | 0.5424 vs 0.5000 (+0.0424): beats (boot z +2.78) | 0.5536 vs 0.5000 (+0.0536): beats (boot z +3.07) | 0.5429 vs 0.5000 (+0.0429): beats (boot z +2.35) |
| class_prior | direction/brier | 0.2491 vs 0.2510 (+0.0019): beats (DM z +3.55) | 0.2482 vs 0.2513 (+0.0031): beats (DM z +3.83) | 0.2487 vs 0.2517 (+0.0030): beats (DM z +3.57) |
| class_prior | direction/ece_pos | 0.0367 vs 0.0477 (+0.0110): beats, noise (boot z +1.85) | 0.0481 vs 0.0593 (+0.0111): beats (boot z +2.39) | 0.0496 vs 0.0616 (+0.0120): beats (boot z +3.49) |
| class_prior | direction/acc | 0.5331 vs 0.4639 (+0.0692): beats (DM z +3.26) | 0.5343 vs 0.4531 (+0.0812): beats (DM z +3.72) | 0.5250 vs 0.4538 (+0.0713): beats (DM z +3.28) |
| class_prior | direction/bal_acc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.35) | 0.5356 vs 0.5000 (+0.0356): beats (boot z +2.56) | 0.5307 vs 0.5000 (+0.0307): beats (boot z +2.11) |
| zero_delta | delta/rmse | 45.16 vs 45.11 (-0.06, -0.12%): does not beat, noise (DM z -1.40) | 56.60 vs 56.53 (-0.07, -0.13%): does not beat, noise (DM z -1.36) | 65.60 vs 65.59 (-0.01, -0.02%): does not beat, noise (DM z -0.46) |
| zero_delta | delta/mae | 21.22 vs 21.23 (+0.01, +0.03%): beats, noise (DM z +0.47) | 26.17 vs 26.16 (-0.00, -0.02%): does not beat, noise (DM z -0.24) | 30.46 vs 30.46 (+0.01, +0.02%): beats, noise (DM z +0.65) |
| mean_delta | delta/rmse | 45.16 vs 45.16 (-0.00, -0.00%): does not beat, noise (DM z -0.05) | 56.60 vs 56.62 (+0.03, +0.04%): beats, noise (DM z +0.57) | 65.60 vs 65.74 (+0.14, +0.21%): beats (DM z +2.86) |
| mean_delta | delta/mae | 21.22 vs 21.30 (+0.07, +0.35%): beats (DM z +3.65) | 26.17 vs 26.29 (+0.12, +0.47%): beats (DM z +3.70) | 30.46 vs 30.65 (+0.19, +0.62%): beats (DM z +3.92) |
| const_var | variance/crps | 15.91 vs 19.44 (+3.54, +18.19%): beats (DM z +28.77) | 19.80 vs 24.14 (+4.34, +17.97%): beats (DM z +23.79) | 23.01 vs 28.14 (+5.13, +18.22%): beats (DM z +21.25) |
| const_var | variance/nll | 4.6958 vs 5.2416 (+0.5458): beats (DM z +7.57) | 4.9726 vs 5.4640 (+0.4914): beats (DM z +13.09) | 5.0810 vs 5.6131 (+0.5321): beats (DM z +10.46) |
| const_var | variance/pit_ks | 0.0849 vs 0.2090 (+0.1241): beats (boot z +16.66) | 0.0926 vs 0.2159 (+0.1234): beats (boot z +15.30) | 0.0927 vs 0.2211 (+0.1285): beats (boot z +15.57) |
| const_var | variance/corr_var_err2_spearman | 0.4984 vs 0.0000 (+0.4984): beats (boot z +16.34) | 0.4838 vs 0.0000 (+0.4838): beats (boot z +14.65) | 0.4871 vs 0.0000 (+0.4871): beats (boot z +14.72) |
| rv_gauss | variance/crps | 15.91 vs 15.78 (-0.13, -0.80%): does not beat, significantly worse (DM z -2.46) | 19.80 vs 19.55 (-0.25, -1.28%): does not beat, significantly worse (DM z -3.00) | 23.01 vs 22.76 (-0.25, -1.08%): does not beat, significantly worse (DM z -2.39) |
| rv_gauss | variance/nll | 4.6958 vs 4.8283 (+0.1325): beats, noise (DM z +1.07) | 4.9726 vs 5.0424 (+0.0698): beats, noise (DM z +0.46) | 5.0810 vs 5.2002 (+0.1192): beats, noise (DM z +0.80) |
| rv_gauss | variance/pit_ks | 0.0849 vs 0.0431 (-0.0418): does not beat, significantly worse (boot z -5.04) | 0.0926 vs 0.0456 (-0.0470): does not beat, significantly worse (boot z -5.62) | 0.0927 vs 0.0456 (-0.0471): does not beat, significantly worse (boot z -5.13) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4984 vs 0.4957 (+0.0028): beats, noise (boot z +0.47) | 0.4838 vs 0.4835 (+0.0003): beats, noise (boot z +0.05) | 0.4871 vs 0.4838 (+0.0032): beats, noise (boot z +0.47) |
| har | variance/crps | 15.91 vs 15.70 (-0.21, -1.34%): does not beat, significantly worse (DM z -5.10) | 19.80 vs 19.45 (-0.35, -1.81%): does not beat, significantly worse (DM z -6.41) | 23.01 vs 22.63 (-0.38, -1.67%): does not beat, significantly worse (DM z -5.50) |
| har | variance/nll | 4.6958 vs 4.7589 (+0.0632): beats, noise (DM z +1.00) | 4.9726 vs 4.9869 (+0.0143): beats, noise (DM z +0.26) | 5.0810 vs 5.1349 (+0.0539): beats, noise (DM z +0.90) |
| har | variance/pit_ks | 0.0849 vs 0.0398 (-0.0452): does not beat, significantly worse (boot z -6.06) | 0.0926 vs 0.0456 (-0.0470): does not beat, significantly worse (boot z -5.85) | 0.0927 vs 0.0456 (-0.0471): does not beat, significantly worse (boot z -5.30) |
| har | variance/corr_var_err2_spearman | 0.4984 vs 0.5055 (-0.0070): does not beat, noise (boot z -1.26) | 0.4838 vs 0.4994 (-0.0156): does not beat, significantly worse (boot z -2.48) | 0.4871 vs 0.5058 (-0.0187): does not beat, significantly worse (boot z -2.82) |

## Backtest (costs included)

- n_trades: 484
- total_return: 0.0129
- sharpe_net: 2.0542
- sharpe_gross: 2.0542
- sortino: 2.8725
- max_drawdown: 0.0468
- hit_rate: 0.5372
- hit_rate_gross: 0.5372
- profit_factor: 1.0469
- avg_hold_bars: 10.7934
- exposure: 0.3518
- turnover: 965.3498
- fees_paid: 0.0000
- traded_notional: 9652857.8519
- breakeven_cost_bps: 0.2679
- gross_edge_per_trade_bps: 0.2825
- costs_paid: 0.0000
- gross_pnl: 129.2838
- net_pnl: 129.2838

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 29.2076, indicator 86.3585 (clip 20).
Clipped steps over the run: main 2.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 29.2076 / 21.9401 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3138.0000 / 3522.0000 / 3715.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3823 / 2.4134 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3090.0000 / 3467.0000 / 3680.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0494 / 3.7054 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3153.0000 / 3490.0000 / 3665.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.4698 / 12.8567 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3784.0000 / 4166.0000 / 4468.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 6.1464 / 5.6313 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3148.0000 / 3554.0000 / 3727.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.4587 / 8.0955 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3083.0000 / 3415.0000 / 3682.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.9330 / 86.3585 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3258.0000 / 3570.0000 / 3849.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.5738 / 49.1039 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3139.0000 / 3477.0000 / 3724.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.7975 / 25.0387 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3122.0000 / 3422.0000 / 3709.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.691 (corr skip/tower=0.253), h1=0.518 (corr skip/tower=0.351), h2=0.518 (corr skip/tower=0.308).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-08-12T10:43:00 .. 2023-08-22T18:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.1993, long_above 0.5135, short_below 0.4829, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.29% | +2.05 | +4.68% | 484 |
| buy and hold | -12.20% | -13.86 | +13.51% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.70% .. +6.84%) | -0.37% | -0.70 | | |

The random null enters at the strategy's rate (0.0503 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 65% of its seeds on net return, 64% on net Sharpe and 65% on gross return.
