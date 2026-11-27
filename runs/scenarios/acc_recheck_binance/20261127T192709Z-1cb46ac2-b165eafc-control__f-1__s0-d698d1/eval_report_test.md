# Evaluation report - test split - run `20261127T192709Z-1cb46ac2-b165eafc-control__f-1__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7398 | 8420 | 9123 |
| n_eff of the scored moves (n scored // bars ahead) | 739 | 561 | 456 |
| true up-rate | 0.4942 | 0.4957 | 0.4997 |
| calls up (predicted up-rate) | 0.5566 | 0.5502 | 0.5897 |
| accuracy | 0.4964 | 0.5075 | 0.5033 |
| balanced accuracy | 0.4970 | 0.5079 | 0.5034 |
| precision (up) | 0.4915 | 0.5029 | 0.5026 |
| recall / sensitivity (up) | 0.5536 | 0.5582 | 0.5931 |
| specificity (down) | 0.4404 | 0.4576 | 0.4137 |
| F1 (up) | 0.5207 | 0.5291 | 0.5441 |
| MCC | -0.0060 | 0.0159 | 0.0069 |
| AUC | 0.4955 | 0.5061 | 0.5035 |
| Brier | 0.2500 | 0.2503 | 0.2501 |
| ECE (positive class) | 0.0058 | 0.0066 | 0.0026 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0058 | 0.0043 | 0.0003 |
| TP / FP / TN / FN | 2024 / 2094 / 1648 / 1632 | 2330 / 2303 / 1943 / 1844 | 2704 / 2676 / 1888 / 1855 |
| Gaussian readout: calls up | 0.7482 | 0.4657 | 0.3789 |
| Gaussian readout: MCC | -0.0226 | 0.0339 | 0.0147 |
| Gaussian readout: AUC | 0.5035 | 0.5143 | 0.5213 |
| Gaussian readout: Brier | 0.2505 | 0.2500 | 0.2496 |
| Gaussian readout: ECE | 0.0302 | 0.0039 | 0.0027 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.84 | 124.54 | 144.37 |
| RMSE ($), raw heads | 102.11 | 125.00 | 145.14 |
| RMSE ($), zero prediction | 101.73 | 124.43 | 144.35 |
| MAE ($), served | 65.46 | 79.93 | 92.30 |
| MAE ($), raw heads | 65.68 | 80.14 | 92.68 |
| MAE ($), zero prediction | 65.38 | 79.98 | 92.40 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0021 | -0.0017 | -0.0002 |
| skill vs zero, raw heads | -0.0075 | -0.0091 | -0.0110 |
| EV, served | -0.0012 | -0.0018 | -0.0004 |
| EV, raw heads | -0.0053 | -0.0092 | -0.0116 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0018 | -0.0084 | 0.0073 |
| corr, Spearman, raw heads | 0.0019 | 0.0296 | 0.0361 |
| mean predicted ($), served | 1.45 | -0.08 | -0.39 |
| mean predicted ($), raw heads | 2.95 | -0.20 | -1.60 |
| mean realised ($) | -2.28 | -3.43 | -4.55 |
| share predicted up, raw heads | 0.7582 | 0.4114 | 0.3529 |
| share realised up | 0.4986 | 0.5039 | 0.5053 |
| shrink beta (served = beta x raw, fit on cal) | 0.4924 | 0.3903 | 0.2415 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 48.59 | 59.19 | 68.51 |
| CRPSS vs constant variance | 0.0439 | 0.0461 | 0.0460 |
| NLL | 5.8570 | 6.0381 | 6.2015 |
| PIT KS | 0.0421 | 0.0297 | 0.0343 |
| var / err^2 Spearman | 0.4220 | 0.4247 | 0.4258 |
| coverage of the 90% interval | 0.8983 | 0.9007 | 0.9012 |
| width of the 90% interval ($) | 295.34 | 361.94 | 418.12 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0050 | [-0.0385, 0.0284] | NOISE |
| h1 | -0.0043 | [-0.0370, 0.0344] | NOISE |
| h2 | 0.0095 | [-0.0224, 0.0397] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.492 / h1 0.390 / h2 0.241) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5487 | 0.4819 | 0.6018 |
| abs(d h1) <= abs(d h2) | 0.6486 | 0.4163 | 0.5864 |
| full chain h0 <= h1 <= h2 | 0.3281 | 0.1339 | 0.3196 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5868 | 0.6814 | 0.5363 | 0.2269 |
| expected if the two signs were independent | 0.5247 | 0.4974 | 0.4762 | 0.1330 |

- P(up) unanimity (all three horizons call the same side): 0.3396

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0060 vs 0.0163 (-0.0224): does not beat, noise (boot z -0.69) | 0.0159 vs -0.0142 (+0.0301): beats, noise (boot z +1.30) | 0.0069 vs -0.0106 (+0.0175): beats, noise (boot z +0.60) |
| logreg_lags | direction/auc | 0.4955 vs 0.5136 (-0.0181): does not beat, noise (boot z -0.86) | 0.5061 vs 0.4937 (+0.0124): beats, noise (boot z +0.92) | 0.5035 vs 0.4888 (+0.0147): beats, noise (boot z +0.88) |
| logreg_lags | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.02) | 0.2503 vs 0.2509 (+0.0006): beats, noise (DM z +1.08) | 0.2501 vs 0.2511 (+0.0010): beats, noise (DM z +1.51) |
| logreg_lags | direction/ece_pos | 0.0058 vs 0.0068 (+0.0009): beats, noise (boot z +0.15) | 0.0066 vs 0.0223 (+0.0157): beats, noise (boot z +1.52) | 0.0026 vs 0.0214 (+0.0188): beats, noise (boot z +1.86) |
| logreg_lags | direction/acc | 0.4964 vs 0.5089 (-0.0126): does not beat, noise (DM z -0.72) | 0.5075 vs 0.4928 (+0.0147): beats, noise (DM z +1.31) | 0.5033 vs 0.4947 (+0.0087): beats, noise (DM z +0.59) |
| logreg_lags | direction/bal_acc | 0.4970 vs 0.5081 (-0.0111): does not beat, noise (boot z -0.69) | 0.5079 vs 0.4929 (+0.0150): beats, noise (boot z +1.30) | 0.5034 vs 0.4947 (+0.0087): beats, noise (boot z +0.60) |
| class_prior | direction/mcc | -0.0060 vs 0.0000 (-0.0060): does not beat, noise (boot z -0.28) | 0.0159 vs 0.0000 (+0.0159): beats, noise (boot z +0.67) | 0.0069 vs 0.0000 (+0.0069): beats, noise (boot z +0.35) |
| class_prior | direction/auc | 0.4955 vs 0.5000 (-0.0045): does not beat, noise (boot z -0.32) | 0.5061 vs 0.5000 (+0.0061): beats, noise (boot z +0.41) | 0.5035 vs 0.5000 (+0.0035): beats, noise (boot z +0.26) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.72) | 0.2503 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.68) | 0.2501 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.20) |
| class_prior | direction/ece_pos | 0.0058 vs 0.0058 (-0.0000): does not beat, noise (boot z -0.01) | 0.0066 vs 0.0082 (+0.0016): beats, noise (boot z +0.29) | 0.0026 vs 0.0037 (+0.0012): beats, noise (boot z +0.27) |
| class_prior | direction/acc | 0.4964 vs 0.5058 (-0.0095): does not beat, noise (DM z -0.47) | 0.5075 vs 0.4957 (+0.0118): beats, noise (DM z +0.59) | 0.5033 vs 0.4997 (+0.0036): beats, noise (DM z +0.19) |
| class_prior | direction/bal_acc | 0.4970 vs 0.5000 (-0.0030): does not beat, noise (boot z -0.27) | 0.5079 vs 0.5000 (+0.0079): beats, noise (boot z +0.67) | 0.5034 vs 0.5000 (+0.0034): beats, noise (boot z +0.35) |
| zero_delta | delta/rmse | 101.84 vs 101.73 (-0.11, -0.10%): does not beat, noise (DM z -0.80) | 124.54 vs 124.43 (-0.11, -0.09%): does not beat, noise (DM z -0.86) | 144.37 vs 144.35 (-0.01, -0.01%): does not beat, noise (DM z -0.11) |
| zero_delta | delta/mae | 65.46 vs 65.38 (-0.09, -0.14%): does not beat, noise (DM z -1.26) | 79.93 vs 79.98 (+0.05, +0.06%): beats, noise (DM z +0.57) | 92.30 vs 92.40 (+0.09, +0.10%): beats, noise (DM z +1.07) |
| mean_delta | delta/rmse | 101.84 vs 101.83 (-0.01, -0.01%): does not beat, noise (DM z -0.08) | 124.54 vs 124.61 (+0.07, +0.05%): beats, noise (DM z +0.37) | 144.37 vs 144.62 (+0.25, +0.17%): beats, noise (DM z +1.02) |
| mean_delta | delta/mae | 65.46 vs 65.44 (-0.02, -0.03%): does not beat, noise (DM z -0.31) | 79.93 vs 80.05 (+0.12, +0.15%): beats, noise (DM z +0.86) | 92.30 vs 92.49 (+0.18, +0.20%): beats, noise (DM z +0.98) |
| const_var | variance/crps | 48.59 vs 50.82 (+2.23, +4.39%): beats (DM z +8.69) | 59.19 vs 62.05 (+2.86, +4.61%): beats (DM z +7.69) | 68.51 vs 71.82 (+3.30, +4.60%): beats (DM z +6.70) |
| const_var | variance/nll | 5.8570 vs 6.0496 (+0.1926): beats (DM z +6.34) | 6.0381 vs 6.2527 (+0.2146): beats (DM z +4.52) | 6.2015 vs 6.4017 (+0.2002): beats (DM z +3.94) |
| const_var | variance/pit_ks | 0.0421 vs 0.0938 (+0.0517): beats (boot z +6.54) | 0.0297 vs 0.0912 (+0.0615): beats (boot z +4.73) | 0.0343 vs 0.0986 (+0.0643): beats (boot z +4.00) |
| const_var | variance/corr_var_err2_spearman | 0.4220 vs 0.0000 (+0.4220): beats (boot z +19.84) | 0.4247 vs 0.0000 (+0.4247): beats (boot z +19.21) | 0.4258 vs 0.0000 (+0.4258): beats (boot z +19.16) |

## Backtest (costs included)

- n_trades: 471
- total_return: -0.0063
- sharpe_net: -1.0710
- sharpe_gross: -1.0710
- sortino: -1.4887
- max_drawdown: 0.0215
- hit_rate: 0.5159
- hit_rate_gross: 0.5159
- profit_factor: 0.9744
- avg_hold_bars: 8.1868
- exposure: 0.2597
- turnover: 940.7703
- fees_paid: 0.0000
- traded_notional: 9407424.7373
- breakeven_cost_bps: -0.1337
- gross_edge_per_trade_bps: -0.1230
- costs_paid: 0.0000
- gross_pnl: -62.8964
- net_pnl: -62.8964

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 93.8562, indicator 1590.9482 (clip 20).
Clipped steps over the run: main 18.0000, indicator 31.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.9067 / 24.1119 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2632.0000 / 2902.0000 / 3113.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 13.1956 / 8.3358 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2593.0000 / 2901.0000 / 3139.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.2349 / 10.8649 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2541.0000 / 2921.0000 / 3121.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.3567 / 15.5251 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3003.0000 / 3406.0000 / 3695.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.8448 / 12.3249 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2538.0000 / 2920.0000 / 3094.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.6385 / 47.9093 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 2506.0000 / 2893.0000 / 3087.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.9711 / 28.1512 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2717.0000 / 3038.0000 / 3316.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.6801 / 425.7098 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 2613.0000 / 2927.0000 / 3192.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 93.8562 / 1590.9482 | 4.0000 / 7.0000 | 9.3% / 16.3% | 0.0000 | 2552.0000 / 2875.0000 / 3139.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 66.6317 / 141.0601 | 9.0000 / 14.0000 | 20.9% / 32.6% | 0.0000 | 2595.0000 / 2939.0000 / 3128.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.218 (corr skip/tower=-0.881), h1=0.635 (corr skip/tower=-0.346), h2=0.658 (corr skip/tower=-0.673).

## Experiment engine: out-of-sample block and backtest

Role: **test** (shown, never used to rank or choose (D-020)). Fold -1 (TimeSeriesSplit fold 10, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-10-02T16:09:00 .. 2026-10-12T23:39:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.107, long_above 0.5146, short_below 0.4903, median 0.5015. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.63% | -1.07 | +2.15% | 471 |
| buy and hold | -4.07% | -5.15 | +7.52% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.75% .. +3.82%) | +0.04% | +0.06 | | |

The random null enters at the strategy's rate (0.0428 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 40% of its seeds on net return, 42% on net Sharpe and 40% on gross return.
