# Evaluation report - dev split - run `20261127T173951Z-034e70ee-02b97f48-control__f-92__s1-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9392 | 10127 | 10722 |
| n_eff of the scored moves (n scored // bars ahead) | 939 | 675 | 536 |
| true up-rate | 0.4856 | 0.4794 | 0.4808 |
| calls up (predicted up-rate) | 0.4722 | 0.6025 | 0.6434 |
| accuracy | 0.5207 | 0.5153 | 0.5296 |
| balanced accuracy | 0.5199 | 0.5195 | 0.5351 |
| precision (up) | 0.5067 | 0.4956 | 0.5080 |
| recall / sensitivity (up) | 0.4927 | 0.6229 | 0.6799 |
| specificity (down) | 0.5471 | 0.4162 | 0.3903 |
| F1 (up) | 0.4996 | 0.5520 | 0.5815 |
| MCC | 0.0398 | 0.0398 | 0.0733 |
| AUC | 0.5175 | 0.5313 | 0.5597 |
| Brier | 0.2499 | 0.2498 | 0.2491 |
| ECE (positive class) | 0.0180 | 0.0207 | 0.0239 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0206 | 0.0192 |
| TP / FP / TN / FN | 2247 / 2188 / 2643 / 2314 | 3024 / 3078 / 2194 / 1831 | 3505 / 3394 / 2173 / 1650 |
| Gaussian readout: calls up | 0.6732 | 0.7884 | 0.8114 |
| Gaussian readout: MCC | 0.0283 | 0.0360 | 0.0397 |
| Gaussian readout: AUC | 0.5199 | 0.5370 | 0.5358 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2499 |
| Gaussian readout: ECE | 0.0202 | 0.0277 | 0.0310 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 43.34 | 54.33 | 63.49 |
| RMSE ($), raw heads | 43.41 | 54.58 | 64.12 |
| RMSE ($), zero prediction | 43.32 | 54.31 | 63.40 |
| MAE ($), served | 26.27 | 31.98 | 36.82 |
| MAE ($), raw heads | 26.30 | 32.11 | 37.25 |
| MAE ($), zero prediction | 26.28 | 31.98 | 36.80 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0008 | -0.0009 | -0.0028 |
| skill vs zero, raw heads | -0.0039 | -0.0099 | -0.0229 |
| EV, served | -0.0004 | -0.0003 | -0.0012 |
| EV, raw heads | -0.0027 | -0.0049 | -0.0116 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0047 | -0.0053 | -0.0203 |
| corr, Spearman, raw heads | 0.0272 | 0.0515 | 0.0387 |
| mean predicted ($), served | 0.23 | 0.40 | 1.00 |
| mean predicted ($), raw heads | 0.66 | 2.27 | 4.52 |
| mean realised ($) | -1.39 | -2.08 | -2.78 |
| share predicted up, raw heads | 0.6786 | 0.7844 | 0.7983 |
| share realised up | 0.4734 | 0.4754 | 0.4770 |
| shrink beta (served = beta x raw, fit on cal) | 0.3544 | 0.1768 | 0.2203 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 20.02 | 24.40 | 28.04 |
| CRPSS vs constant variance | 0.0264 | 0.0275 | 0.0281 |
| NLL | 5.3214 | 5.6150 | 5.7258 |
| PIT KS | 0.0347 | 0.0379 | 0.0443 |
| var / err^2 Spearman | 0.2889 | 0.2724 | 0.2901 |
| coverage of the 90% interval | 0.9026 | 0.8994 | 0.8978 |
| width of the 90% interval ($) | 120.12 | 145.53 | 167.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0054 | [-0.0378, 0.0240] | NOISE |
| h1 | 0.0298 | [-0.0004, 0.0523] | NOISE |
| h2 | 0.0506 | [0.0226, 0.0790] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.354 / h1 0.177 / h2 0.220) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8756 | 0.5577 | 0.5983 |
| abs(d h1) <= abs(d h2) | 0.8123 | 0.8712 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.7084 | 0.4993 | 0.3054 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6346 | 0.6975 | 0.5982 | 0.3391 |
| expected if the two signs were independent | 0.4883 | 0.5616 | 0.5904 | 0.2509 |

- P(up) unanimity (all three horizons call the same side): 0.4854

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0398 vs 0.0646 (-0.0248): does not beat, noise (boot z -1.24) | 0.0398 vs 0.0750 (-0.0352): does not beat, noise (boot z -1.63) | 0.0733 vs 0.0755 (-0.0022): does not beat, noise (boot z -0.10) |
| logreg_lags | direction/auc | 0.5175 vs 0.5596 (-0.0421): does not beat, significantly worse (boot z -2.98) | 0.5313 vs 0.5695 (-0.0382): does not beat, significantly worse (boot z -2.63) | 0.5597 vs 0.5730 (-0.0132): does not beat, noise (boot z -1.10) |
| logreg_lags | direction/brier | 0.2499 vs 0.2488 (-0.0012): does not beat, noise (DM z -0.85) | 0.2498 vs 0.2491 (-0.0007): does not beat, noise (DM z -0.40) | 0.2491 vs 0.2489 (-0.0002): does not beat, noise (DM z -0.15) |
| logreg_lags | direction/ece_pos | 0.0180 vs 0.0315 (+0.0134): beats, noise (boot z +1.27) | 0.0207 vs 0.0409 (+0.0201): beats (boot z +2.35) | 0.0239 vs 0.0445 (+0.0207): beats (boot z +2.01) |
| logreg_lags | direction/acc | 0.5207 vs 0.5244 (-0.0037): does not beat, noise (DM z -0.30) | 0.5153 vs 0.5260 (-0.0108): does not beat, noise (DM z -0.93) | 0.5296 vs 0.5237 (+0.0059): beats, noise (DM z +0.57) |
| logreg_lags | direction/bal_acc | 0.5199 vs 0.5299 (-0.0100): does not beat, noise (boot z -1.04) | 0.5195 vs 0.5344 (-0.0149): does not beat, noise (boot z -1.45) | 0.5351 vs 0.5330 (+0.0021): beats, noise (boot z +0.21) |
| class_prior | direction/mcc | 0.0398 vs 0.0000 (+0.0398): beats (boot z +2.06) | 0.0398 vs 0.0000 (+0.0398): beats, noise (boot z +1.89) | 0.0733 vs 0.0000 (+0.0733): beats (boot z +4.02) |
| class_prior | direction/auc | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +1.44) | 0.5313 vs 0.5000 (+0.0313): beats (boot z +2.42) | 0.5597 vs 0.5000 (+0.0597): beats (boot z +4.87) |
| class_prior | direction/brier | 0.2499 vs 0.2505 (+0.0005): beats, noise (DM z +1.58) | 0.2498 vs 0.2506 (+0.0008): beats (DM z +2.13) | 0.2491 vs 0.2507 (+0.0016): beats (DM z +3.24) |
| class_prior | direction/ece_pos | 0.0180 vs 0.0260 (+0.0080): beats, noise (boot z +0.80) | 0.0207 vs 0.0322 (+0.0115): beats, noise (boot z +1.46) | 0.0239 vs 0.0332 (+0.0093): beats, noise (boot z +0.96) |
| class_prior | direction/acc | 0.5207 vs 0.4856 (+0.0350): beats (DM z +2.16) | 0.5153 vs 0.4794 (+0.0358): beats (DM z +2.33) | 0.5296 vs 0.4808 (+0.0488): beats (DM z +3.27) |
| class_prior | direction/bal_acc | 0.5199 vs 0.5000 (+0.0199): beats (boot z +2.07) | 0.5195 vs 0.5000 (+0.0195): beats, noise (boot z +1.89) | 0.5351 vs 0.5000 (+0.0351): beats (boot z +4.02) |
| zero_delta | delta/rmse | 43.34 vs 43.32 (-0.02, -0.04%): does not beat, noise (DM z -1.06) | 54.33 vs 54.31 (-0.02, -0.04%): does not beat, noise (DM z -1.05) | 63.49 vs 63.40 (-0.09, -0.14%): does not beat, noise (DM z -1.56) |
| zero_delta | delta/mae | 26.27 vs 26.28 (+0.00, +0.01%): beats, noise (DM z +0.22) | 31.98 vs 31.98 (+0.01, +0.02%): beats, noise (DM z +0.35) | 36.82 vs 36.80 (-0.02, -0.06%): does not beat, noise (DM z -0.62) |
| mean_delta | delta/rmse | 43.34 vs 43.34 (-0.01, -0.01%): does not beat, noise (DM z -0.39) | 54.33 vs 54.33 (-0.00, -0.00%): does not beat, noise (DM z -0.17) | 63.49 vs 63.43 (-0.06, -0.09%): does not beat, noise (DM z -1.48) |
| mean_delta | delta/mae | 26.27 vs 26.29 (+0.02, +0.08%): beats, noise (DM z +1.69) | 31.98 vs 32.01 (+0.03, +0.09%): beats (DM z +2.38) | 36.82 vs 36.83 (+0.01, +0.02%): beats, noise (DM z +0.26) |
| const_var | variance/crps | 20.02 vs 20.56 (+0.54, +2.64%): beats (DM z +5.91) | 24.40 vs 25.09 (+0.69, +2.75%): beats (DM z +6.23) | 28.04 vs 28.85 (+0.81, +2.81%): beats (DM z +5.76) |
| const_var | variance/nll | 5.3214 vs 6.2346 (+0.9133): beats (DM z +4.86) | 5.6150 vs 6.5179 (+0.9029): beats (DM z +3.99) | 5.7258 vs 6.6968 (+0.9710): beats (DM z +3.25) |
| const_var | variance/pit_ks | 0.0347 vs 0.0828 (+0.0481): beats (boot z +4.53) | 0.0379 vs 0.0747 (+0.0368): beats (boot z +2.96) | 0.0443 vs 0.0725 (+0.0282): beats, noise (boot z +1.88) |
| const_var | variance/corr_var_err2_spearman | 0.2889 vs 0.0000 (+0.2889): beats (boot z +10.24) | 0.2724 vs 0.0000 (+0.2724): beats (boot z +9.20) | 0.2901 vs 0.0000 (+0.2901): beats (boot z +9.10) |

## Backtest (costs included)

- n_trades: 690
- total_return: 0.0553
- sharpe_net: 6.1399
- sharpe_gross: 6.1399
- sortino: 8.9570
- max_drawdown: 0.0374
- hit_rate: 0.6058
- hit_rate_gross: 0.6058
- profit_factor: 1.1255
- avg_hold_bars: 7.8159
- exposure: 0.3631
- turnover: 1394.3025
- fees_paid: 0.0000
- traded_notional: 13942484.0495
- breakeven_cost_bps: 0.7929
- gross_edge_per_trade_bps: 0.7999
- costs_paid: 0.0000
- gross_pnl: 552.7488
- net_pnl: 552.7488

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 113.4171, indicator 350.0909 (clip 20).
Clipped steps over the run: main 17.0000, indicator 55.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 113.4171 / 168.9726 | 2.0000 / 1.0000 | 2.8% / 1.4% | 0.0000 | 3472.0000 / 4111.0000 / 4475.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.1194 / 26.6680 | 0.0000 / 1.0000 | 0.0% / 1.4% | 0.0000 | 3489.0000 / 4093.0000 / 4568.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 76.1292 / 289.9000 | 1.0000 / 2.0000 | 1.4% / 2.8% | 0.0000 | 3519.0000 / 4095.0000 / 4448.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.9423 / 41.0611 | 0.0000 / 1.0000 | 0.0% / 1.4% | 0.0000 | 3393.0000 / 3989.0000 / 4424.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 31.8313 / 32.3740 | 1.0000 / 6.0000 | 1.4% / 8.3% | 0.0000 | 3465.0000 / 4087.0000 / 4446.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.1982 / 311.5222 | 0.0000 / 5.0000 | 0.0% / 6.9% | 0.0000 | 3467.0000 / 4109.0000 / 4518.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 40.8780 / 104.7652 | 3.0000 / 7.0000 | 4.2% / 9.7% | 0.0000 | 3425.0000 / 4048.0000 / 4484.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 69.6088 / 157.4889 | 2.0000 / 8.0000 | 2.8% / 11.1% | 0.0000 | 3550.0000 / 4170.0000 / 4509.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 73.2358 / 350.0909 | 3.0000 / 8.0000 | 4.2% / 11.1% | 0.0000 | 3458.0000 / 3983.0000 / 4469.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 38.5244 / 115.8136 | 5.0000 / 16.0000 | 6.9% / 22.2% | 0.0000 | 3500.0000 / 4092.0000 / 4493.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.010 (corr skip/tower=-0.748), h1=0.944 (corr skip/tower=-0.709), h2=1.035 (corr skip/tower=-0.362).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -92 (TimeSeriesSplit fold 9, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-23T08:46:00 .. 2023-03-05T16:16:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.798, long_above 0.5062, short_below 0.4952, median 0.5010. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.53% | +6.14 | +3.74% | 690 |
| buy and hold | -8.52% | -7.39 | +9.73% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.02% .. +7.68%) | +0.01% | +0.01 | | |

The random null enters at the strategy's rate (0.0730 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 83% on net Sharpe and 87% on gross return.
