# Evaluation report - dev split - run `20261201T170958Z-006d0d20-7db2efc9-skipfix__f-10__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.0893 | 0.0332 | 0.0225 |
| accuracy | 0.5024 | 0.4956 | 0.4905 |
| balanced accuracy | 0.5073 | 0.5052 | 0.5014 |
| precision (up) | 0.5470 | 0.5888 | 0.5427 |
| recall / sensitivity (up) | 0.0965 | 0.0383 | 0.0238 |
| specificity (down) | 0.9181 | 0.9722 | 0.9790 |
| F1 (up) | 0.1641 | 0.0718 | 0.0457 |
| MCC | 0.0257 | 0.0291 | 0.0095 |
| AUC | 0.5287 | 0.5339 | 0.5563 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0109 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 425 / 352 / 3947 / 3978 | 189 / 132 / 4608 / 4751 | 127 / 107 / 4983 / 5200 |
| Gaussian readout: calls up | 0.0808 | 0.0254 | 0.4744 |
| Gaussian readout: MCC | 0.0416 | 0.0347 | 0.0426 |
| Gaussian readout: AUC | 0.5316 | 0.5378 | 0.5268 |
| Gaussian readout: Brier | 0.2499 | 0.2500 | 0.2498 |
| Gaussian readout: ECE | 0.0112 | 0.0158 | 0.0150 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.70 | 172.57 | 197.48 |
| RMSE ($), raw heads | 143.70 | 173.83 | 198.59 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.84 | 113.86 | 131.32 |
| MAE ($), raw heads | 93.53 | 115.19 | 131.86 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0011 | -0.0005 | -0.0014 |
| skill vs zero, raw heads | -0.0151 | -0.0152 | -0.0126 |
| EV, served | -0.0006 | 0.0001 | -0.0012 |
| EV, raw heads | -0.0078 | -0.0020 | -0.0117 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0251 | 0.0096 | -0.0237 |
| corr, Spearman, raw heads | 0.0288 | 0.0205 | 0.0296 |
| mean predicted ($), served | -1.54 | -2.04 | -0.64 |
| mean predicted ($), raw heads | -10.21 | -16.77 | -2.97 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.0776 | 0.0232 | 0.4914 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1508 | 0.1215 | 0.2151 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 70.78 | 86.41 | 99.90 |
| CRPSS vs constant variance | 0.1276 | 0.1235 | 0.1200 |
| NLL | 6.2708 | 6.4681 | 6.6247 |
| PIT KS | 0.0932 | 0.0961 | 0.0965 |
| var / err^2 Spearman | 0.4164 | 0.4212 | 0.4330 |
| coverage of the 90% interval | 0.8816 | 0.8851 | 0.8937 |
| width of the 90% interval ($) | 391.20 | 483.02 | 559.39 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0283 | [-0.0031, 0.0599] | NOISE |
| h1 | 0.0474 | [0.0071, 0.0828] | WORKS |
| h2 | 0.1049 | [0.0521, 0.1537] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.151 / h1 0.121 / h2 0.215) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8420 | 0.7276 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.2933 | 0.5785 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.1908 | 0.3747 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8744 | 0.9535 | 0.5087 | 0.4678 |
| expected if the two signs were independent | 0.8643 | 0.9520 | 0.5083 | 0.4677 |

- P(up) unanimity (all three horizons call the same side): 0.9316

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0257 vs 0.0327 (-0.0071): does not beat, noise (boot z -0.89) | 0.0291 vs 0.0296 (-0.0005): does not beat, noise (boot z -0.07) | 0.0095 vs 0.0107 (-0.0011): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/auc | 0.5287 vs 0.5254 (+0.0033): beats, noise (boot z +0.98) | 0.5339 vs 0.5321 (+0.0018): beats, noise (boot z +0.38) | 0.5563 vs 0.5523 (+0.0040): beats, noise (boot z +0.57) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.51) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0109 vs 0.0225 (+0.0116): beats, noise (boot z +1.73) | 0.0104 vs 0.0291 (+0.0188): beats, noise (boot z +1.86) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.89) |
| logreg_lags | direction/acc | 0.5024 vs 0.5040 (-0.0016): does not beat, noise (DM z -0.74) | 0.4956 vs 0.4961 (-0.0005): does not beat, noise (DM z -0.38) | 0.4905 vs 0.4912 (-0.0007): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/bal_acc | 0.5073 vs 0.5090 (-0.0017): does not beat, noise (boot z -0.75) | 0.5052 vs 0.5056 (-0.0004): does not beat, noise (boot z -0.31) | 0.5014 vs 0.5019 (-0.0005): does not beat, noise (boot z -0.21) |
| class_prior | direction/mcc | 0.0257 vs 0.0000 (+0.0257): beats, noise (boot z +1.36) | 0.0291 vs 0.0000 (+0.0291): beats (boot z +2.00) | 0.0095 vs 0.0000 (+0.0095): beats, noise (boot z +0.55) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.72) | 0.5339 vs 0.5000 (+0.0339): beats (boot z +2.78) | 0.5563 vs 0.5000 (+0.0563): beats (boot z +3.44) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0006): beats, noise (DM z +1.76) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0109 vs 0.0220 (+0.0112): beats, noise (boot z +1.50) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.66) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.75) |
| class_prior | direction/acc | 0.5024 vs 0.4940 (+0.0084): beats, noise (DM z +1.54) | 0.4956 vs 0.4897 (+0.0059): beats (DM z +1.97) | 0.4905 vs 0.4886 (+0.0019): beats, noise (DM z +0.66) |
| class_prior | direction/bal_acc | 0.5073 vs 0.5000 (+0.0073): beats, noise (boot z +1.37) | 0.5052 vs 0.5000 (+0.0052): beats (boot z +2.01) | 0.5014 vs 0.5000 (+0.0014): beats, noise (boot z +0.56) |
| zero_delta | delta/rmse | 142.70 vs 142.63 (-0.08, -0.05%): does not beat, noise (DM z -1.17) | 172.57 vs 172.52 (-0.04, -0.03%): does not beat, noise (DM z -0.64) | 197.48 vs 197.34 (-0.14, -0.07%): does not beat, noise (DM z -1.12) |
| zero_delta | delta/mae | 92.84 vs 92.83 (-0.02, -0.02%): does not beat, noise (DM z -0.46) | 113.86 vs 113.81 (-0.04, -0.04%): does not beat, noise (DM z -0.82) | 131.32 vs 131.31 (-0.01, -0.01%): does not beat, noise (DM z -0.10) |
| mean_delta | delta/rmse | 142.70 vs 142.87 (+0.17, +0.12%): beats, noise (DM z +1.47) | 172.57 vs 172.98 (+0.41, +0.24%): beats, noise (DM z +1.95) | 197.48 vs 198.05 (+0.57, +0.29%): beats, noise (DM z +1.46) |
| mean_delta | delta/mae | 92.84 vs 93.12 (+0.28, +0.30%): beats (DM z +2.72) | 113.86 vs 114.38 (+0.52, +0.46%): beats (DM z +2.86) | 131.32 vs 132.08 (+0.77, +0.58%): beats (DM z +2.25) |
| const_var | variance/crps | 70.78 vs 81.14 (+10.35, +12.76%): beats (DM z +26.91) | 86.41 vs 98.59 (+12.18, +12.35%): beats (DM z +21.86) | 99.90 vs 113.51 (+13.62, +12.00%): beats (DM z +19.28) |
| const_var | variance/nll | 6.2708 vs 6.5293 (+0.2585): beats (DM z +13.05) | 6.4681 vs 6.7201 (+0.2520): beats (DM z +12.31) | 6.6247 vs 6.8607 (+0.2360): beats (DM z +11.26) |
| const_var | variance/pit_ks | 0.0932 vs 0.1771 (+0.0839): beats (boot z +13.70) | 0.0961 vs 0.1768 (+0.0808): beats (boot z +10.54) | 0.0965 vs 0.1837 (+0.0872): beats (boot z +9.75) |
| const_var | variance/corr_var_err2_spearman | 0.4164 vs 0.0000 (+0.4164): beats (boot z +17.66) | 0.4212 vs 0.0000 (+0.4212): beats (boot z +17.65) | 0.4330 vs 0.0000 (+0.4330): beats (boot z +16.47) |

## Backtest (costs included)

- n_trades: 973
- total_return: -0.0024
- sharpe_net: -0.1726
- sharpe_gross: -0.1726
- sortino: -0.2388
- max_drawdown: 0.0532
- hit_rate: 0.5797
- hit_rate_gross: 0.5797
- profit_factor: 0.9950
- avg_hold_bars: 5.5498
- exposure: 0.3636
- turnover: 1960.4404
- fees_paid: 0.0000
- traded_notional: 19604604.1998
- breakeven_cost_bps: -0.0249
- gross_edge_per_trade_bps: -0.0145
- costs_paid: 0.0000
- gross_pnl: -24.3711
- net_pnl: -24.3711

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 70.0709, indicator 145.2271 (clip 20).
Clipped steps over the run: main 22.0000, indicator 33.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8612 / 21.6650 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2602 / 4.7954 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.5115 / 4.1345 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.2535 / 11.1223 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.4691 / 15.0552 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.3391 / 24.6950 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 68.1657 / 139.2516 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 41.7847 / 133.3923 | 2.0000 / 10.0000 | 4.7% / 23.3% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 38.3238 / 145.2271 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 70.0709 / 142.0584 | 15.0000 / 11.0000 | 34.9% / 25.6% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.978 (corr skip/tower=-0.155), h1=1.012 (corr skip/tower=-0.287), h2=0.986 (corr skip/tower=-0.225).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4005, long_above 0.4986, short_below 0.4915, median 0.4951. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.24% | -0.17 | +5.32% | 973 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.76% .. +5.69%) | -0.23% | -0.42 | | |

The random null enters at the strategy's rate (0.1030 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
