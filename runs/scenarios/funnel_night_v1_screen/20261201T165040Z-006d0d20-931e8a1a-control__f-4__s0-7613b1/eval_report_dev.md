# Evaluation report - dev split - run `20261201T165040Z-006d0d20-931e8a1a-control__f-4__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.4555 | 0.3829 | 0.4206 |
| accuracy | 0.5067 | 0.5097 | 0.5202 |
| balanced accuracy | 0.5060 | 0.5099 | 0.5204 |
| precision (up) | 0.4991 | 0.5139 | 0.5255 |
| recall / sensitivity (up) | 0.4615 | 0.3928 | 0.4409 |
| specificity (down) | 0.5504 | 0.6271 | 0.5999 |
| F1 (up) | 0.4796 | 0.4452 | 0.4795 |
| MCC | 0.0120 | 0.0204 | 0.0414 |
| AUC | 0.5084 | 0.5101 | 0.5230 |
| Brier | 0.2500 | 0.2499 | 0.2499 |
| ECE (positive class) | 0.0074 | 0.0035 | 0.0183 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2016 / 2023 / 2477 / 2352 | 1925 / 1821 / 3062 / 2976 | 2285 / 2063 / 3093 / 2897 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4600 | 0.3232 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0268 | 0.0092 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5225 | 0.5107 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0116 | 0.0024 |
| Gaussian readout of the raw heads: calls up | 0.5142 | 0.4600 | 0.3232 |
| Gaussian readout of the raw heads: MCC | 0.0104 | 0.0268 | 0.0092 |
| Gaussian readout of the raw heads: AUC | 0.5122 | 0.5225 | 0.5107 |
| Gaussian readout of the raw heads: Brier | 0.2511 | 0.2522 | 0.2554 |
| Gaussian readout of the raw heads: ECE | 0.0384 | 0.0450 | 0.0681 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.44 | 123.49 |
| RMSE ($), raw heads | 88.18 | 108.20 | 125.58 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.29 | 85.69 |
| MAE ($), raw heads | 60.97 | 75.20 | 87.93 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0006 | 0.0007 |
| skill vs zero, raw heads | -0.0056 | -0.0137 | -0.0334 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0006 | 0.0008 |
| EV, raw heads | -0.0058 | -0.0135 | -0.0289 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0389 | 0.0585 | 0.0445 |
| corr, Spearman, raw heads | 0.0184 | 0.0352 | 0.0194 |
| mean predicted ($), served | 0.00 | -0.01 | -0.27 |
| mean predicted ($), raw heads | 1.28 | -0.43 | -6.25 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.5346 | 0.4831 | 0.3230 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0289 | 0.0432 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.55 | 55.67 | 64.38 |
| CRPSS vs constant variance | 0.0385 | 0.0384 | 0.0343 |
| NLL | 5.8213 | 6.0211 | 6.1672 |
| PIT KS | 0.0769 | 0.0711 | 0.0778 |
| var / err^2 Spearman | 0.3210 | 0.2839 | 0.2945 |
| coverage of the 90% interval | 0.8930 | 0.8932 | 0.8960 |
| width of the 90% interval ($) | 264.29 | 329.69 | 382.34 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0058 | [-0.0247, 0.0402] | NOISE |
| h1 | -0.0007 | [-0.0377, 0.0304] | NOISE |
| h2 | 0.0026 | [-0.0280, 0.0337] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.029 / h2 0.043) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7575 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7233 | 0.8303 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.5155 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6245 | 0.8171 | 0.7496 | 0.4394 |
| expected if the two signs were independent | 0.4949 | 0.5036 | 0.5310 | 0.2247 |

- P(up) unanimity (all three horizons call the same side): 0.5880

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0120 vs 0.0405 (-0.0284): does not beat, noise (boot z -1.03) | 0.0204 vs 0.0507 (-0.0302): does not beat, noise (boot z -1.06) | 0.0414 vs 0.0409 (+0.0005): beats, noise (boot z +0.02) |
| logreg_lags | direction/auc | 0.5084 vs 0.5252 (-0.0168): does not beat, noise (boot z -0.95) | 0.5101 vs 0.5308 (-0.0207): does not beat, noise (boot z -1.16) | 0.5230 vs 0.5261 (-0.0031): does not beat, noise (boot z -0.16) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -0.72) | 0.2499 vs 0.2493 (-0.0006): does not beat, noise (DM z -0.89) | 0.2499 vs 0.2494 (-0.0005): does not beat, noise (DM z -0.72) |
| logreg_lags | direction/ece_pos | 0.0074 vs 0.0108 (+0.0033): beats, noise (boot z +0.53) | 0.0035 vs 0.0098 (+0.0063): beats, noise (boot z +0.83) | 0.0183 vs 0.0047 (-0.0136): does not beat, noise (boot z -1.45) |
| logreg_lags | direction/acc | 0.5067 vs 0.5201 (-0.0134): does not beat, noise (DM z -0.95) | 0.5097 vs 0.5253 (-0.0156): does not beat, noise (DM z -1.07) | 0.5202 vs 0.5204 (-0.0002): does not beat, noise (DM z -0.01) |
| logreg_lags | direction/bal_acc | 0.5060 vs 0.5202 (-0.0142): does not beat, noise (boot z -1.04) | 0.5099 vs 0.5253 (-0.0154): does not beat, noise (boot z -1.10) | 0.5204 vs 0.5204 (-0.0000): does not beat, noise (boot z -0.00) |
| class_prior | direction/mcc | 0.0120 vs 0.0000 (+0.0120): beats, noise (boot z +0.59) | 0.0204 vs 0.0000 (+0.0204): beats, noise (boot z +0.90) | 0.0414 vs 0.0000 (+0.0414): beats, noise (boot z +1.93) |
| class_prior | direction/auc | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +0.62) | 0.5101 vs 0.5000 (+0.0101): beats, noise (boot z +0.69) | 0.5230 vs 0.5000 (+0.0230): beats, noise (boot z +1.65) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.76) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.65) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +1.62) |
| class_prior | direction/ece_pos | 0.0074 vs 0.0078 (+0.0004): beats, noise (boot z +0.07) | 0.0035 vs 0.0001 (-0.0034): does not beat, noise (boot z -0.57) | 0.0183 vs 0.0019 (-0.0163): does not beat, noise (boot z -1.71) |
| class_prior | direction/acc | 0.5067 vs 0.4926 (+0.0141): beats, noise (DM z +0.75) | 0.5097 vs 0.5009 (+0.0088): beats, noise (DM z +0.38) | 0.5202 vs 0.4987 (+0.0215): beats, noise (DM z +1.20) |
| class_prior | direction/bal_acc | 0.5060 vs 0.5000 (+0.0060): beats, noise (boot z +0.59) | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +0.90) | 0.5204 vs 0.5000 (+0.0204): beats, noise (boot z +1.93) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.44 vs 107.47 (+0.03, +0.03%): beats, noise (DM z +1.89) | 123.49 vs 123.54 (+0.04, +0.03%): beats, noise (DM z +1.07) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.29 vs 74.31 (+0.02, +0.03%): beats, noise (DM z +1.72) | 85.69 vs 85.71 (+0.02, +0.02%): beats, noise (DM z +0.62) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.44 vs 107.49 (+0.06, +0.05%): beats, noise (DM z +1.67) | 123.49 vs 123.58 (+0.08, +0.07%): beats, noise (DM z +1.48) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.29 vs 74.31 (+0.02, +0.03%): beats, noise (DM z +0.78) | 85.69 vs 85.74 (+0.04, +0.05%): beats, noise (DM z +0.97) |
| const_var | variance/crps | 45.55 vs 47.37 (+1.82, +3.85%): beats (DM z +11.05) | 55.67 vs 57.89 (+2.22, +3.84%): beats (DM z +10.31) | 64.38 vs 66.66 (+2.28, +3.43%): beats (DM z +8.45) |
| const_var | variance/nll | 5.8213 vs 5.9261 (+0.1048): beats (DM z +8.64) | 6.0211 vs 6.1233 (+0.1022): beats (DM z +7.32) | 6.1672 vs 6.2611 (+0.0939): beats (DM z +6.82) |
| const_var | variance/pit_ks | 0.0769 vs 0.1063 (+0.0294): beats (boot z +6.59) | 0.0711 vs 0.1055 (+0.0344): beats (boot z +8.20) | 0.0778 vs 0.1009 (+0.0231): beats (boot z +5.65) |
| const_var | variance/corr_var_err2_spearman | 0.3210 vs 0.0000 (+0.3210): beats (boot z +13.15) | 0.2839 vs 0.0000 (+0.2839): beats (boot z +10.61) | 0.2945 vs 0.0000 (+0.2945): beats (boot z +9.94) |

## Backtest (costs included)

- n_trades: 546
- total_return: -0.0019
- sharpe_net: -0.2144
- sharpe_gross: -0.2144
- sortino: -0.3094
- max_drawdown: 0.0421
- hit_rate: 0.5110
- hit_rate_gross: 0.5110
- profit_factor: 0.9933
- avg_hold_bars: 8.9505
- exposure: 0.3291
- turnover: 1082.5917
- fees_paid: 0.0000
- traded_notional: 10826227.8348
- breakeven_cost_bps: -0.0352
- gross_edge_per_trade_bps: -0.0241
- costs_paid: 0.0000
- gross_pnl: -19.0519
- net_pnl: -19.0519

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 1073.5897, indicator 4084.5125 (clip 20).
Clipped steps over the run: main 39.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 44.5612 / 37.7385 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6716 / 8.5630 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.6316 / 8.9465 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.3459 / 31.1073 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.1262 / 15.1837 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.9441 / 895.8272 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 362.8385 / 1039.3081 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.9682 / 107.7604 | 7.0000 / 5.0000 | 16.3% / 11.6% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 1073.5897 / 4084.5125 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 2967.0000 / 3353.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 31.4191 / 84.3087 | 3.0000 / 10.0000 | 7.0% / 23.3% | 0.0000 | 2972.0000 / 3304.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 66.6896 / 154.3382 | 19.0000 / 10.0000 | 44.2% / 23.3% | 0.0000 | 2960.0000 / 3343.0000 / 3539.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.886 (corr skip/tower=-0.875), h1=0.210 (corr skip/tower=-0.250), h2=0.331 (corr skip/tower=-0.560).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8528, long_above 0.5068, short_below 0.4926, median 0.4986. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.19% | -0.21 | +4.21% | 546 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.26% .. +5.27%) | +0.21% | +0.42 | | |

The random null enters at the strategy's rate (0.0548 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 44% of its seeds on net return, 46% on net Sharpe and 44% on gross return.
