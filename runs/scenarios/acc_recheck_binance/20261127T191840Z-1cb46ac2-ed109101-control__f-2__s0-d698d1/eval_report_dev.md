# Evaluation report - dev split - run `20261127T191840Z-1cb46ac2-ed109101-control__f-2__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.5778 | 0.6190 | 0.5759 |
| accuracy | 0.4778 | 0.5075 | 0.4984 |
| balanced accuracy | 0.4783 | 0.5067 | 0.4978 |
| precision (up) | 0.4777 | 0.5086 | 0.5026 |
| recall / sensitivity (up) | 0.5560 | 0.6256 | 0.5737 |
| specificity (down) | 0.4007 | 0.3878 | 0.4218 |
| F1 (up) | 0.5138 | 0.5611 | 0.5358 |
| MCC | -0.0439 | 0.0138 | -0.0045 |
| AUC | 0.4683 | 0.5149 | 0.4991 |
| Brier | 0.2500 | 0.2499 | 0.2502 |
| ECE (positive class) | 0.0224 | 0.0081 | 0.0142 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 2469 / 2700 / 1805 / 1972 | 3123 / 3017 / 1911 / 1869 | 3053 / 3022 / 2205 / 2269 |
| Gaussian readout: calls up | 0.5061 | 0.5255 | 0.3305 |
| Gaussian readout: MCC | -0.0205 | 0.0096 | 0.0062 |
| Gaussian readout: AUC | 0.4861 | 0.5092 | 0.5007 |
| Gaussian readout: Brier | 0.2502 | 0.2504 | 0.2503 |
| Gaussian readout: ECE | 0.0165 | 0.0167 | 0.0140 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.15 | 147.58 | 170.52 |
| RMSE ($), raw heads | 121.58 | 148.56 | 172.51 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.48 | 95.89 | 110.44 |
| MAE ($), raw heads | 79.25 | 96.73 | 112.40 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | -0.0002 | -0.0003 |
| skill vs zero, raw heads | -0.0064 | -0.0134 | -0.0238 |
| EV, served | 0.0009 | -0.0001 | -0.0003 |
| EV, raw heads | -0.0059 | -0.0131 | -0.0233 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0331 | 0.0219 | 0.0138 |
| corr, Spearman, raw heads | -0.0248 | 0.0087 | -0.0150 |
| mean predicted ($), served | 0.39 | 0.90 | -0.85 |
| mean predicted ($), raw heads | 2.56 | 2.67 | -3.96 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.5298 | 0.5249 | 0.3285 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.1512 | 0.3367 | 0.2157 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.04 | 71.04 | 81.96 |
| CRPSS vs constant variance | 0.0314 | 0.0295 | 0.0264 |
| NLL | 6.1933 | 6.3756 | 6.5723 |
| PIT KS | 0.0221 | 0.0262 | 0.0313 |
| var / err^2 Spearman | 0.3135 | 0.3130 | 0.2899 |
| coverage of the 90% interval | 0.9117 | 0.9087 | 0.9097 |
| width of the 90% interval ($) | 363.59 | 443.12 | 515.83 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0239 | [-0.0585, 0.0092] | NOISE |
| h1 | 0.0224 | [-0.0113, 0.0551] | NOISE |
| h2 | 0.0005 | [-0.0254, 0.0337] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.151 / h1 0.337 / h2 0.216) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7709 | 0.9005 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.6428 | 0.4049 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.4689 | 0.3264 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6305 | 0.6887 | 0.6065 | 0.3108 |
| expected if the two signs were independent | 0.5043 | 0.5074 | 0.4718 | 0.1690 |

- P(up) unanimity (all three horizons call the same side): 0.4671

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0439 vs 0.0456 (-0.0895): does not beat, significantly worse (boot z -2.74) | 0.0138 vs 0.0441 (-0.0304): does not beat, noise (boot z -1.01) | -0.0045 vs 0.0532 (-0.0578): does not beat, noise (boot z -1.66) |
| logreg_lags | direction/auc | 0.4683 vs 0.5289 (-0.0606): does not beat, significantly worse (boot z -2.74) | 0.5149 vs 0.5338 (-0.0190): does not beat, noise (boot z -1.09) | 0.4991 vs 0.5344 (-0.0352): does not beat, noise (boot z -1.66) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.00) | 0.2499 vs 0.2493 (-0.0006): does not beat, noise (DM z -0.78) | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -0.81) |
| logreg_lags | direction/ece_pos | 0.0224 vs 0.0068 (-0.0156): does not beat, noise (boot z -1.47) | 0.0081 vs 0.0100 (+0.0019): beats, noise (boot z +0.18) | 0.0142 vs 0.0117 (-0.0025): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/acc | 0.4778 vs 0.5225 (-0.0447): does not beat, significantly worse (DM z -2.62) | 0.5075 vs 0.5201 (-0.0126): does not beat, noise (DM z -0.78) | 0.4984 vs 0.5240 (-0.0256): does not beat, noise (DM z -1.41) |
| logreg_lags | direction/bal_acc | 0.4783 vs 0.5211 (-0.0428): does not beat, significantly worse (boot z -2.75) | 0.5067 vs 0.5210 (-0.0143): does not beat, noise (boot z -1.00) | 0.4978 vs 0.5254 (-0.0276): does not beat, noise (boot z -1.64) |
| class_prior | direction/mcc | -0.0439 vs 0.0000 (-0.0439): does not beat, significantly worse (boot z -2.11) | 0.0138 vs 0.0000 (+0.0138): beats, noise (boot z +0.62) | -0.0045 vs 0.0000 (-0.0045): does not beat, noise (boot z -0.22) |
| class_prior | direction/auc | 0.4683 vs 0.5000 (-0.0317): does not beat, significantly worse (boot z -2.33) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.06) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.06) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.11) | 0.2499 vs 0.2500 (+0.0002): beats, noise (DM z +0.31) | 0.2502 vs 0.2501 (-0.0001): does not beat, noise (DM z -0.24) |
| class_prior | direction/ece_pos | 0.0224 vs 0.0024 (-0.0201): does not beat, noise (boot z -1.75) | 0.0081 vs 0.0075 (-0.0006): does not beat, noise (boot z -0.05) | 0.0142 vs 0.0086 (-0.0056): does not beat, noise (boot z -0.55) |
| class_prior | direction/acc | 0.4778 vs 0.5036 (-0.0258): does not beat, noise (DM z -1.39) | 0.5075 vs 0.4968 (+0.0107): beats, noise (DM z +0.48) | 0.4984 vs 0.4955 (+0.0029): beats, noise (DM z +0.13) |
| class_prior | direction/bal_acc | 0.4783 vs 0.5000 (-0.0217): does not beat, significantly worse (boot z -2.11) | 0.5067 vs 0.5000 (+0.0067): beats, noise (boot z +0.62) | 0.4978 vs 0.5000 (-0.0022): does not beat, noise (boot z -0.22) |
| zero_delta | delta/rmse | 121.15 vs 121.20 (+0.05, +0.04%): beats, noise (DM z +0.56) | 147.58 vs 147.57 (-0.01, -0.01%): does not beat, noise (DM z -0.05) | 170.52 vs 170.49 (-0.03, -0.02%): does not beat, noise (DM z -0.15) |
| zero_delta | delta/mae | 78.48 vs 78.43 (-0.05, -0.06%): does not beat, noise (DM z -1.21) | 95.89 vs 95.85 (-0.04, -0.04%): does not beat, noise (DM z -0.25) | 110.44 vs 110.32 (-0.12, -0.11%): does not beat, noise (DM z -0.90) |
| mean_delta | delta/rmse | 121.15 vs 121.20 (+0.05, +0.04%): beats, noise (DM z +0.61) | 147.58 vs 147.57 (-0.01, -0.01%): does not beat, noise (DM z -0.04) | 170.52 vs 170.50 (-0.02, -0.01%): does not beat, noise (DM z -0.12) |
| mean_delta | delta/mae | 78.48 vs 78.44 (-0.04, -0.05%): does not beat, noise (DM z -1.03) | 95.89 vs 95.85 (-0.03, -0.03%): does not beat, noise (DM z -0.22) | 110.44 vs 110.33 (-0.12, -0.11%): does not beat, noise (DM z -0.80) |
| const_var | variance/crps | 58.04 vs 59.92 (+1.88, +3.14%): beats (DM z +8.24) | 71.04 vs 73.20 (+2.16, +2.95%): beats (DM z +6.59) | 81.96 vs 84.18 (+2.22, +2.64%): beats (DM z +5.48) |
| const_var | variance/nll | 6.1933 vs 6.2286 (+0.0353): beats, noise (DM z +0.69) | 6.3756 vs 6.4227 (+0.0471): beats, noise (DM z +0.98) | 6.5723 vs 6.5670 (-0.0054): does not beat, noise (DM z -0.09) |
| const_var | variance/pit_ks | 0.0221 vs 0.0694 (+0.0474): beats (boot z +5.20) | 0.0262 vs 0.0696 (+0.0435): beats (boot z +4.40) | 0.0313 vs 0.0689 (+0.0377): beats (boot z +3.15) |
| const_var | variance/corr_var_err2_spearman | 0.3135 vs 0.0000 (+0.3135): beats (boot z +11.66) | 0.3130 vs 0.0000 (+0.3130): beats (boot z +10.93) | 0.2899 vs 0.0000 (+0.2899): beats (boot z +9.74) |

## Backtest (costs included)

- n_trades: 515
- total_return: -0.0040
- sharpe_net: -0.5026
- sharpe_gross: -0.5026
- sortino: -0.7257
- max_drawdown: 0.0500
- hit_rate: 0.4854
- hit_rate_gross: 0.4854
- profit_factor: 0.9871
- avg_hold_bars: 9.7515
- exposure: 0.3382
- turnover: 1008.8754
- fees_paid: 0.0000
- traded_notional: 10089661.7568
- breakeven_cost_bps: -0.0784
- gross_edge_per_trade_bps: -0.0606
- costs_paid: 0.0000
- gross_pnl: -39.5708
- net_pnl: -39.5708

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 166.3361, indicator 485.6140 (clip 20).
Clipped steps over the run: main 37.0000, indicator 49.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.4132 / 19.5975 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.9100 / 9.7960 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3057 / 45.9336 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5308 / 13.7793 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.2710 / 179.9364 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.9131 / 62.5411 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.1106 / 27.4951 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.2593 / 36.8933 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 166.3361 / 485.6140 | 4.0000 / 7.0000 | 9.3% / 16.3% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 46.9242 / 75.8376 | 3.0000 / 9.0000 | 7.0% / 20.9% | 0.0000 | 3377.0000 / 3709.0000 / 3825.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 51.3843 / 157.5463 | 17.0000 / 14.0000 | 39.5% / 32.6% | 0.0000 | 3386.0000 / 3749.0000 / 3864.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 68.7729 / 341.9951 | 10.0000 / 8.0000 | 23.3% / 18.6% | 0.0000 | 3343.0000 / 3684.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
Learned periods sitting at their configured bound: period/donchian_period_2=60, period/vwap_period_2=60.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=-0.905), h1=0.182 (corr skip/tower=0.075), h2=0.248 (corr skip/tower=-0.669).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4695, long_above 0.5259, short_below 0.4853, median 0.5061. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.40% | -0.50 | +5.00% | 515 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.93% .. +5.02%) | -0.58% | -0.96 | | |

The random null enters at the strategy's rate (0.0524 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 55% of its seeds on net return, 56% on net Sharpe and 55% on gross return.
