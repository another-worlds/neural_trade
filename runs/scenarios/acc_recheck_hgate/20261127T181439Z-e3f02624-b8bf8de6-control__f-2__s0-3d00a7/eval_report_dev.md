# Evaluation report - dev split - run `20261127T181439Z-e3f02624-b8bf8de6-control__f-2__s0-3d00a7`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.7900 | 0.7912 | 0.7840 |
| accuracy | 0.4907 | 0.5100 | 0.5110 |
| balanced accuracy | 0.4928 | 0.5081 | 0.5085 |
| precision (up) | 0.4919 | 0.5083 | 0.5099 |
| recall / sensitivity (up) | 0.7827 | 0.7993 | 0.7924 |
| specificity (down) | 0.2029 | 0.2169 | 0.2246 |
| F1 (up) | 0.6041 | 0.6214 | 0.6205 |
| MCC | -0.0177 | 0.0199 | 0.0206 |
| AUC | 0.5035 | 0.5262 | 0.5195 |
| Brier | 0.2500 | 0.2496 | 0.2497 |
| ECE (positive class) | 0.0095 | 0.0111 | 0.0076 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 3476 / 3591 / 914 / 965 | 3990 / 3859 / 1069 / 1002 | 4217 / 4053 / 1174 / 1105 |
| Gaussian readout: calls up | 0.7070 | 0.8055 | 0.7974 |
| Gaussian readout: MCC | -0.0014 | 0.0100 | 0.0048 |
| Gaussian readout: AUC | 0.4966 | 0.5034 | 0.5110 |
| Gaussian readout: Brier | 0.2503 | 0.2504 | 0.2509 |
| Gaussian readout: ECE | 0.0129 | 0.0154 | 0.0268 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.07 | 147.40 | 170.41 |
| RMSE ($), raw heads | 122.10 | 148.88 | 174.72 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.44 | 95.83 | 110.38 |
| MAE ($), raw heads | 79.77 | 97.37 | 114.52 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0021 | 0.0022 | 0.0010 |
| skill vs zero, raw heads | -0.0150 | -0.0179 | -0.0502 |
| EV, served | 0.0022 | 0.0029 | 0.0022 |
| EV, raw heads | -0.0091 | -0.0075 | -0.0297 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0555 | 0.0567 | 0.0473 |
| corr, Spearman, raw heads | 0.0044 | 0.0219 | 0.0214 |
| mean predicted ($), served | 1.46 | 3.68 | 5.75 |
| mean predicted ($), raw heads | 9.15 | 14.86 | 24.18 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.7230 | 0.8049 | 0.7991 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.1598 | 0.2474 | 0.2376 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.08 | 71.05 | 81.92 |
| CRPSS vs constant variance | 0.0308 | 0.0294 | 0.0269 |
| NLL | 6.1877 | 6.3765 | 6.5933 |
| PIT KS | 0.0237 | 0.0275 | 0.0390 |
| var / err^2 Spearman | 0.3043 | 0.3163 | 0.2974 |
| coverage of the 90% interval | 0.9121 | 0.9097 | 0.9105 |
| width of the 90% interval ($) | 363.72 | 442.96 | 513.67 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0246 | [-0.0112, 0.0575] | NOISE |
| h1 | 0.0356 | [0.0005, 0.0682] | WORKS |
| h2 | 0.0199 | [-0.0145, 0.0493] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.160 / h1 0.247 / h2 0.238) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7496 | 0.8723 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.8250 | 0.8064 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.6064 | 0.6928 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7317 | 0.7963 | 0.7886 | 0.5402 |
| expected if the two signs were independent | 0.6312 | 0.6895 | 0.6757 | 0.4269 |

- P(up) unanimity (all three horizons call the same side): 0.6733

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0177 vs 0.0456 (-0.0632): does not beat, noise (boot z -1.94) | 0.0199 vs 0.0441 (-0.0242): does not beat, noise (boot z -0.90) | 0.0206 vs 0.0532 (-0.0326): does not beat, noise (boot z -0.99) |
| logreg_lags | direction/auc | 0.5035 vs 0.5289 (-0.0254): does not beat, noise (boot z -1.20) | 0.5262 vs 0.5338 (-0.0076): does not beat, noise (boot z -0.45) | 0.5195 vs 0.5344 (-0.0149): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.98) | 0.2496 vs 0.2493 (-0.0003): does not beat, noise (DM z -0.37) | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.24) |
| logreg_lags | direction/ece_pos | 0.0095 vs 0.0068 (-0.0027): does not beat, noise (boot z -0.33) | 0.0111 vs 0.0100 (-0.0011): does not beat, noise (boot z -0.08) | 0.0076 vs 0.0117 (+0.0041): beats, noise (boot z +0.33) |
| logreg_lags | direction/acc | 0.4907 vs 0.5225 (-0.0317): does not beat, noise (DM z -1.69) | 0.5100 vs 0.5201 (-0.0101): does not beat, noise (DM z -0.53) | 0.5110 vs 0.5240 (-0.0130): does not beat, noise (DM z -0.60) |
| logreg_lags | direction/bal_acc | 0.4928 vs 0.5211 (-0.0283): does not beat, significantly worse (boot z -2.01) | 0.5081 vs 0.5210 (-0.0129): does not beat, noise (boot z -1.08) | 0.5085 vs 0.5254 (-0.0169): does not beat, noise (boot z -1.13) |
| class_prior | direction/mcc | -0.0177 vs 0.0000 (-0.0177): does not beat, noise (boot z -0.89) | 0.0199 vs 0.0000 (+0.0199): beats, noise (boot z +0.95) | 0.0206 vs 0.0000 (+0.0206): beats, noise (boot z +0.99) |
| class_prior | direction/auc | 0.5035 vs 0.5000 (+0.0035): beats, noise (boot z +0.25) | 0.5262 vs 0.5000 (+0.0262): beats (boot z +2.01) | 0.5195 vs 0.5000 (+0.0195): beats, noise (boot z +1.49) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.05) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.60) | 0.2497 vs 0.2501 (+0.0003): beats, noise (DM z +0.49) |
| class_prior | direction/ece_pos | 0.0095 vs 0.0024 (-0.0071): does not beat, noise (boot z -0.83) | 0.0111 vs 0.0075 (-0.0035): does not beat, noise (boot z -0.24) | 0.0076 vs 0.0086 (+0.0010): beats, noise (boot z +0.08) |
| class_prior | direction/acc | 0.4907 vs 0.5036 (-0.0129): does not beat, noise (DM z -0.56) | 0.5100 vs 0.4968 (+0.0132): beats, noise (DM z +0.50) | 0.5110 vs 0.4955 (+0.0155): beats, noise (DM z +0.54) |
| class_prior | direction/bal_acc | 0.4928 vs 0.5000 (-0.0072): does not beat, noise (boot z -0.89) | 0.5081 vs 0.5000 (+0.0081): beats, noise (boot z +0.95) | 0.5085 vs 0.5000 (+0.0085): beats, noise (boot z +0.99) |
| zero_delta | delta/rmse | 121.07 vs 121.20 (+0.12, +0.10%): beats, noise (DM z +1.03) | 147.40 vs 147.57 (+0.17, +0.11%): beats, noise (DM z +0.65) | 170.41 vs 170.49 (+0.08, +0.05%): beats, noise (DM z +0.22) |
| zero_delta | delta/mae | 78.44 vs 78.43 (-0.01, -0.01%): does not beat, noise (DM z -0.12) | 95.83 vs 95.85 (+0.02, +0.02%): beats, noise (DM z +0.16) | 110.38 vs 110.32 (-0.06, -0.05%): does not beat, noise (DM z -0.23) |
| mean_delta | delta/rmse | 121.07 vs 121.20 (+0.13, +0.10%): beats, noise (DM z +1.11) | 147.40 vs 147.57 (+0.17, +0.11%): beats, noise (DM z +0.71) | 170.41 vs 170.50 (+0.09, +0.05%): beats, noise (DM z +0.25) |
| mean_delta | delta/mae | 78.44 vs 78.44 (+0.00, +0.00%): beats, noise (DM z +0.01) | 95.83 vs 95.85 (+0.03, +0.03%): beats, noise (DM z +0.20) | 110.38 vs 110.33 (-0.05, -0.05%): does not beat, noise (DM z -0.22) |
| const_var | variance/crps | 58.08 vs 59.92 (+1.85, +3.08%): beats (DM z +7.98) | 71.05 vs 73.20 (+2.15, +2.94%): beats (DM z +6.18) | 81.92 vs 84.18 (+2.26, +2.69%): beats (DM z +4.92) |
| const_var | variance/nll | 6.1877 vs 6.2286 (+0.0409): beats, noise (DM z +0.81) | 6.3765 vs 6.4227 (+0.0462): beats, noise (DM z +0.96) | 6.5933 vs 6.5670 (-0.0263): does not beat, noise (DM z -0.36) |
| const_var | variance/pit_ks | 0.0237 vs 0.0694 (+0.0457): beats (boot z +5.53) | 0.0275 vs 0.0696 (+0.0421): beats (boot z +3.70) | 0.0390 vs 0.0689 (+0.0299): beats (boot z +2.12) |
| const_var | variance/corr_var_err2_spearman | 0.3043 vs 0.0000 (+0.3043): beats (boot z +11.25) | 0.3163 vs 0.0000 (+0.3163): beats (boot z +11.45) | 0.2974 vs 0.0000 (+0.2974): beats (boot z +10.18) |

## Backtest (costs included)

- n_trades: 585
- total_return: 0.0038
- sharpe_net: 0.6813
- sharpe_gross: 0.6813
- sortino: 0.9744
- max_drawdown: 0.0583
- hit_rate: 0.5043
- hit_rate_gross: 0.5043
- profit_factor: 1.0115
- avg_hold_bars: 9.6410
- exposure: 0.3798
- turnover: 1146.8526
- fees_paid: 0.0000
- traded_notional: 11468898.6239
- breakeven_cost_bps: 0.0663
- gross_edge_per_trade_bps: 0.0793
- costs_paid: 0.0000
- gross_pnl: 38.0389
- net_pnl: 38.0389

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 1071.9302, indicator 1621.6351 (clip 20).
Clipped steps over the run: main 38.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.4132 / 19.5975 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.3687 / 19.3564 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1885 / 15.8335 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2429 / 19.2742 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.2902 / 45.9342 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.2398 / 19.4748 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 238.3304 / 123.0953 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.4051 / 53.6009 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 39.4110 / 199.0284 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 34.3214 / 162.6115 | 5.0000 / 8.0000 | 11.6% / 18.6% | 0.0000 | 3377.0000 / 3709.0000 / 3825.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 40.3880 / 172.8094 | 2.0000 / 8.0000 | 4.7% / 18.6% | 0.0000 | 3386.0000 / 3749.0000 / 3864.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 1071.9302 / 1621.6351 | 24.0000 / 15.0000 | 55.8% / 34.9% | 0.0000 | 3343.0000 / 3684.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.728 (corr skip/tower=-0.900), h1=0.141 (corr skip/tower=0.005), h2=0.265 (corr skip/tower=-0.651).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4517, long_above 0.5318, short_below 0.4934, median 0.5143. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.38% | +0.68 | +5.83% | 585 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.26% .. +5.89%) | -0.14% | -0.19 | | |

The random null enters at the strategy's rate (0.0635 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 58% of its seeds on net return, 58% on net Sharpe and 58% on gross return.
