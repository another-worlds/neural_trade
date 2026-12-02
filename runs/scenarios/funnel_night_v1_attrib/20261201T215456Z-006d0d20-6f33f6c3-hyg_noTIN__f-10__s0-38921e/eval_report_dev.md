# Evaluation report - dev split - run `20261201T215456Z-006d0d20-6f33f6c3-hyg_noTIN__f-10__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.0960 | 0.0799 | 0.0627 |
| accuracy | 0.5052 | 0.4989 | 0.4943 |
| balanced accuracy | 0.5100 | 0.5075 | 0.5042 |
| precision (up) | 0.5581 | 0.5576 | 0.5452 |
| recall / sensitivity (up) | 0.1058 | 0.0872 | 0.0668 |
| specificity (down) | 0.9142 | 0.9278 | 0.9417 |
| F1 (up) | 0.1779 | 0.1509 | 0.1191 |
| MCC | 0.0340 | 0.0278 | 0.0175 |
| AUC | 0.5303 | 0.5408 | 0.5557 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0123 | 0.0103 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 466 / 369 / 3930 / 3937 | 431 / 342 / 4398 / 4509 | 356 / 297 / 4793 / 4971 |
| Gaussian readout: calls up | 0.5812 | 0.6107 | 0.7099 |
| Gaussian readout: MCC | 0.0651 | 0.0682 | 0.0713 |
| Gaussian readout: AUC | 0.5461 | 0.5538 | 0.5475 |
| Gaussian readout: Brier | 0.2490 | 0.2487 | 0.2492 |
| Gaussian readout: ECE | 0.0240 | 0.0238 | 0.0285 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.53 | 172.31 | 197.19 |
| RMSE ($), raw heads | 142.63 | 172.37 | 198.87 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.70 | 113.53 | 131.07 |
| MAE ($), raw heads | 92.83 | 113.70 | 133.23 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0014 | 0.0025 | 0.0016 |
| skill vs zero, raw heads | 0.0000 | 0.0017 | -0.0155 |
| EV, served | 0.0012 | 0.0022 | 0.0012 |
| EV, raw heads | -0.0000 | 0.0017 | -0.0094 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0398 | 0.0566 | 0.0414 |
| corr, Spearman, raw heads | 0.0636 | 0.0819 | 0.0760 |
| mean predicted ($), served | 1.03 | 1.63 | 2.59 |
| mean predicted ($), raw heads | 4.12 | 6.29 | 20.46 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.6055 | 0.6289 | 0.7230 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.2511 | 0.2597 | 0.1265 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.43 | 84.65 | 98.48 |
| CRPSS vs constant variance | 0.1443 | 0.1414 | 0.1325 |
| NLL | 6.2213 | 6.4302 | 6.5897 |
| PIT KS | 0.0853 | 0.0806 | 0.0950 |
| var / err^2 Spearman | 0.4656 | 0.4693 | 0.4833 |
| coverage of the 90% interval | 0.8812 | 0.8855 | 0.8936 |
| width of the 90% interval ($) | 390.48 | 481.80 | 558.29 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0239 | [-0.0105, 0.0544] | NOISE |
| h1 | 0.0588 | [0.0181, 0.0948] | WORKS |
| h2 | 0.0879 | [0.0377, 0.1343] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.251 / h1 0.260 / h2 0.126) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8185 | 0.8308 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7916 | 0.4716 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.6251 | 0.3312 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4360 | 0.4126 | 0.3216 | 0.2656 |
| expected if the two signs were independent | 0.4101 | 0.3871 | 0.3000 | 0.2433 |

- P(up) unanimity (all three horizons call the same side): 0.9166

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0340 vs 0.0327 (+0.0012): beats, noise (boot z +0.15) | 0.0278 vs 0.0296 (-0.0018): does not beat, noise (boot z -0.14) | 0.0175 vs 0.0107 (+0.0068): beats, noise (boot z +0.50) |
| logreg_lags | direction/auc | 0.5303 vs 0.5254 (+0.0048): beats, noise (boot z +1.63) | 0.5408 vs 0.5321 (+0.0086): beats, noise (boot z +1.91) | 0.5557 vs 0.5523 (+0.0034): beats, noise (boot z +0.77) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0002): beats, noise (DM z +0.74) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0123 vs 0.0225 (+0.0102): beats, noise (boot z +1.57) | 0.0103 vs 0.0291 (+0.0188): beats, noise (boot z +1.73) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.73) |
| logreg_lags | direction/acc | 0.5052 vs 0.5040 (+0.0011): beats, noise (DM z +0.51) | 0.4989 vs 0.4961 (+0.0028): beats, noise (DM z +0.85) | 0.4943 vs 0.4912 (+0.0031): beats, noise (DM z +0.95) |
| logreg_lags | direction/bal_acc | 0.5100 vs 0.5090 (+0.0010): beats, noise (boot z +0.42) | 0.5075 vs 0.5056 (+0.0019): beats, noise (boot z +0.57) | 0.5042 vs 0.5019 (+0.0024): beats, noise (boot z +0.74) |
| class_prior | direction/mcc | 0.0340 vs 0.0000 (+0.0340): beats, noise (boot z +1.88) | 0.0278 vs 0.0000 (+0.0278): beats, noise (boot z +1.52) | 0.0175 vs 0.0000 (+0.0175): beats, noise (boot z +0.82) |
| class_prior | direction/auc | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.77) | 0.5408 vs 0.5000 (+0.0408): beats (boot z +3.26) | 0.5557 vs 0.5000 (+0.0557): beats (boot z +3.40) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0006): beats (DM z +2.10) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0123 vs 0.0220 (+0.0097): beats, noise (boot z +1.35) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.55) | 0.0114 vs 0.0272 (+0.0159): beats, noise (boot z +1.58) |
| class_prior | direction/acc | 0.5052 vs 0.4940 (+0.0111): beats (DM z +2.02) | 0.4989 vs 0.4897 (+0.0092): beats, noise (DM z +1.74) | 0.4943 vs 0.4886 (+0.0057): beats, noise (DM z +1.07) |
| class_prior | direction/bal_acc | 0.5100 vs 0.5000 (+0.0100): beats, noise (boot z +1.90) | 0.5075 vs 0.5000 (+0.0075): beats, noise (boot z +1.55) | 0.5042 vs 0.5000 (+0.0042): beats, noise (boot z +0.83) |
| zero_delta | delta/rmse | 142.53 vs 142.63 (+0.10, +0.07%): beats, noise (DM z +1.39) | 172.31 vs 172.52 (+0.21, +0.12%): beats (DM z +1.99) | 197.19 vs 197.34 (+0.16, +0.08%): beats, noise (DM z +1.30) |
| zero_delta | delta/mae | 92.70 vs 92.83 (+0.13, +0.14%): beats (DM z +2.19) | 113.53 vs 113.81 (+0.28, +0.25%): beats (DM z +2.81) | 131.07 vs 131.31 (+0.24, +0.18%): beats (DM z +2.11) |
| mean_delta | delta/rmse | 142.53 vs 142.87 (+0.34, +0.24%): beats, noise (DM z +1.89) | 172.31 vs 172.98 (+0.67, +0.39%): beats (DM z +2.15) | 197.19 vs 198.05 (+0.87, +0.44%): beats, noise (DM z +1.82) |
| mean_delta | delta/mae | 92.70 vs 93.12 (+0.42, +0.45%): beats (DM z +2.67) | 113.53 vs 114.38 (+0.85, +0.74%): beats (DM z +3.03) | 131.07 vs 132.08 (+1.01, +0.76%): beats (DM z +2.40) |
| const_var | variance/crps | 69.43 vs 81.14 (+11.71, +14.43%): beats (DM z +26.69) | 84.65 vs 98.59 (+13.94, +14.14%): beats (DM z +21.07) | 98.48 vs 113.51 (+15.04, +13.25%): beats (DM z +19.21) |
| const_var | variance/nll | 6.2213 vs 6.5293 (+0.3080): beats (DM z +15.33) | 6.4302 vs 6.7201 (+0.2899): beats (DM z +11.09) | 6.5897 vs 6.8607 (+0.2709): beats (DM z +12.48) |
| const_var | variance/pit_ks | 0.0853 vs 0.1771 (+0.0918): beats (boot z +10.69) | 0.0806 vs 0.1768 (+0.0962): beats (boot z +8.65) | 0.0950 vs 0.1837 (+0.0887): beats (boot z +7.94) |
| const_var | variance/corr_var_err2_spearman | 0.4656 vs 0.0000 (+0.4656): beats (boot z +19.95) | 0.4693 vs 0.0000 (+0.4693): beats (boot z +19.31) | 0.4833 vs 0.0000 (+0.4833): beats (boot z +18.39) |

## Backtest (costs included)

- n_trades: 970
- total_return: 0.0088
- sharpe_net: 1.2665
- sharpe_gross: 1.2665
- sortino: 1.7615
- max_drawdown: 0.0490
- hit_rate: 0.5907
- hit_rate_gross: 0.5907
- profit_factor: 1.0183
- avg_hold_bars: 5.6062
- exposure: 0.3662
- turnover: 1961.0157
- fees_paid: 0.0000
- traded_notional: 19610252.5054
- breakeven_cost_bps: 0.0894
- gross_edge_per_trade_bps: 0.1001
- costs_paid: 0.0000
- gross_pnl: 87.6485
- net_pnl: 87.6485

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 68.4421, indicator 204.4232 (clip 20).
Clipped steps over the run: main 19.0000, indicator 33.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9051 / 20.6292 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7774 / 1.7341 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.3760 / 15.5628 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.2843 / 80.7402 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 46.3379 / 204.4232 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.7830 / 32.4235 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.5356 / 187.9878 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 68.4421 / 56.9301 | 7.0000 / 7.0000 | 16.3% / 16.3% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 50.2014 / 185.5000 | 9.0000 / 16.0000 | 20.9% / 37.2% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.991 (corr skip/tower=0.189), h1=0.995 (corr skip/tower=-0.111), h2=0.966 (corr skip/tower=0.146).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3561, long_above 0.4987, short_below 0.4886, median 0.4942. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.88% | +1.27 | +4.90% | 970 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.91% .. +5.96%) | -0.23% | -0.42 | | |

The random null enters at the strategy's rate (0.1030 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 62% of its seeds on net return, 61% on net Sharpe and 62% on gross return.
