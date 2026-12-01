# Evaluation report - dev split - run `20261201T163825Z-006d0d20-f9ac6f2d-control__f-6__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.5560 | 0.5456 | 0.4461 |
| accuracy | 0.5034 | 0.5039 | 0.5145 |
| balanced accuracy | 0.5043 | 0.5042 | 0.5139 |
| precision (up) | 0.4963 | 0.5005 | 0.5094 |
| recall / sensitivity (up) | 0.5603 | 0.5498 | 0.4601 |
| specificity (down) | 0.4482 | 0.4586 | 0.5676 |
| F1 (up) | 0.5264 | 0.5240 | 0.4835 |
| MCC | 0.0086 | 0.0085 | 0.0279 |
| AUC | 0.5066 | 0.5084 | 0.5134 |
| Brier | 0.2500 | 0.2509 | 0.2503 |
| ECE (positive class) | 0.0095 | 0.0232 | 0.0071 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 2442 / 2478 / 2013 / 1916 | 2697 / 2692 / 2280 / 2208 | 2400 / 2311 / 3034 / 2816 |
| Gaussian readout: calls up | 0.3301 | 0.3153 | 0.3728 |
| Gaussian readout: MCC | 0.0122 | 0.0443 | 0.0413 |
| Gaussian readout: AUC | 0.5141 | 0.5254 | 0.5196 |
| Gaussian readout: Brier | 0.2499 | 0.2498 | 0.2499 |
| Gaussian readout: ECE | 0.0103 | 0.0049 | 0.0023 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.63 | 125.47 | 142.34 |
| RMSE ($), raw heads | 105.11 | 128.19 | 144.87 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.91 | 88.48 | 101.80 |
| MAE ($), raw heads | 73.42 | 91.25 | 104.19 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0003 | 0.0005 | 0.0009 |
| skill vs zero, raw heads | -0.0095 | -0.0434 | -0.0350 |
| EV, served | -0.0008 | -0.0003 | 0.0002 |
| EV, raw heads | -0.0101 | -0.0417 | -0.0362 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0235 | 0.0238 | 0.0356 |
| corr, Spearman, raw heads | 0.0185 | 0.0359 | 0.0380 |
| mean predicted ($), served | -1.34 | -2.34 | -1.60 |
| mean predicted ($), raw heads | -2.83 | -10.18 | -5.36 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.3363 | 0.3104 | 0.3673 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.4717 | 0.2299 | 0.2984 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.67 | 67.26 | 77.18 |
| CRPSS vs constant variance | 0.0802 | 0.0822 | 0.0776 |
| NLL | 6.0529 | 6.2380 | 6.3779 |
| PIT KS | 0.0984 | 0.0992 | 0.1049 |
| var / err^2 Spearman | 0.2231 | 0.2246 | 0.2242 |
| coverage of the 90% interval | 0.8982 | 0.8995 | 0.9052 |
| width of the 90% interval ($) | 325.86 | 402.14 | 461.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0104 | [-0.0229, 0.0440] | NOISE |
| h1 | -0.0018 | [-0.0372, 0.0324] | NOISE |
| h2 | -0.0078 | [-0.0395, 0.0270] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.472 / h1 0.230 / h2 0.298) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8567 | 0.6509 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.4503 | 0.6181 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.3333 | 0.3297 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6358 | 0.6889 | 0.7472 | 0.3872 |
| expected if the two signs were independent | 0.4891 | 0.4788 | 0.5183 | 0.2078 |

- P(up) unanimity (all three horizons call the same side): 0.5187

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0086 vs 0.0439 (-0.0353): does not beat, noise (boot z -1.28) | 0.0085 vs 0.0607 (-0.0522): does not beat, noise (boot z -1.68) | 0.0279 vs 0.0425 (-0.0146): does not beat, noise (boot z -0.52) |
| logreg_lags | direction/auc | 0.5066 vs 0.5174 (-0.0107): does not beat, noise (boot z -0.63) | 0.5084 vs 0.5211 (-0.0127): does not beat, noise (boot z -0.83) | 0.5134 vs 0.5162 (-0.0028): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/brier | 0.2500 vs 0.2497 (-0.0003): does not beat, noise (DM z -0.39) | 0.2509 vs 0.2501 (-0.0009): does not beat, noise (DM z -0.74) | 0.2503 vs 0.2506 (+0.0003): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0095 vs 0.0087 (-0.0008): does not beat, noise (boot z -0.06) | 0.0232 vs 0.0184 (-0.0048): does not beat, noise (boot z -0.31) | 0.0071 vs 0.0215 (+0.0144): beats, noise (boot z +0.90) |
| logreg_lags | direction/acc | 0.5034 vs 0.5223 (-0.0189): does not beat, noise (DM z -1.18) | 0.5039 vs 0.5269 (-0.0230): does not beat, noise (DM z -1.32) | 0.5145 vs 0.5205 (-0.0060): does not beat, noise (DM z -0.40) |
| logreg_lags | direction/bal_acc | 0.5043 vs 0.5180 (-0.0137): does not beat, noise (boot z -1.11) | 0.5042 vs 0.5250 (-0.0207): does not beat, noise (boot z -1.51) | 0.5139 vs 0.5167 (-0.0029): does not beat, noise (boot z -0.24) |
| class_prior | direction/mcc | 0.0086 vs 0.0000 (+0.0086): beats, noise (boot z +0.42) | 0.0085 vs 0.0000 (+0.0085): beats, noise (boot z +0.37) | 0.0279 vs 0.0000 (+0.0279): beats, noise (boot z +1.25) |
| class_prior | direction/auc | 0.5066 vs 0.5000 (+0.0066): beats, noise (boot z +0.53) | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +0.55) | 0.5134 vs 0.5000 (+0.0134): beats, noise (boot z +0.92) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.33) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -0.92) | 0.2503 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.39) |
| class_prior | direction/ece_pos | 0.0095 vs 0.0035 (-0.0061): does not beat, noise (boot z -1.01) | 0.0232 vs 0.0002 (-0.0230): does not beat, significantly worse (boot z -2.06) | 0.0071 vs 0.0021 (-0.0050): does not beat, noise (boot z -0.86) |
| class_prior | direction/acc | 0.5034 vs 0.5075 (-0.0041): does not beat, noise (DM z -0.22) | 0.5039 vs 0.5034 (+0.0005): beats, noise (DM z +0.02) | 0.5145 vs 0.5061 (+0.0084): beats, noise (DM z +0.45) |
| class_prior | direction/bal_acc | 0.5043 vs 0.5000 (+0.0043): beats, noise (boot z +0.42) | 0.5042 vs 0.5000 (+0.0042): beats, noise (boot z +0.37) | 0.5139 vs 0.5000 (+0.0139): beats, noise (boot z +1.25) |
| zero_delta | delta/rmse | 104.63 vs 104.62 (-0.02, -0.02%): does not beat, noise (DM z -0.08) | 125.47 vs 125.50 (+0.03, +0.02%): beats, noise (DM z +0.15) | 142.34 vs 142.40 (+0.06, +0.04%): beats, noise (DM z +0.20) |
| zero_delta | delta/mae | 72.91 vs 72.82 (-0.08, -0.11%): does not beat, noise (DM z -0.76) | 88.48 vs 88.53 (+0.05, +0.05%): beats, noise (DM z +0.32) | 101.80 vs 101.73 (-0.07, -0.07%): does not beat, noise (DM z -0.33) |
| mean_delta | delta/rmse | 104.63 vs 104.64 (+0.01, +0.01%): beats, noise (DM z +0.03) | 125.47 vs 125.54 (+0.07, +0.06%): beats, noise (DM z +0.33) | 142.34 vs 142.47 (+0.13, +0.09%): beats, noise (DM z +0.40) |
| mean_delta | delta/mae | 72.91 vs 72.83 (-0.08, -0.11%): does not beat, noise (DM z -0.68) | 88.48 vs 88.54 (+0.06, +0.07%): beats, noise (DM z +0.38) | 101.80 vs 101.75 (-0.06, -0.05%): does not beat, noise (DM z -0.25) |
| const_var | variance/crps | 55.67 vs 60.52 (+4.85, +8.02%): beats (DM z +26.05) | 67.26 vs 73.28 (+6.02, +8.22%): beats (DM z +19.60) | 77.18 vs 83.67 (+6.50, +7.76%): beats (DM z +17.38) |
| const_var | variance/nll | 6.0529 vs 6.2182 (+0.1653): beats (DM z +22.75) | 6.2380 vs 6.4110 (+0.1730): beats (DM z +17.66) | 6.3779 vs 6.5428 (+0.1650): beats (DM z +17.57) |
| const_var | variance/pit_ks | 0.0984 vs 0.1580 (+0.0596): beats (boot z +12.56) | 0.0992 vs 0.1594 (+0.0602): beats (boot z +10.54) | 0.1049 vs 0.1590 (+0.0541): beats (boot z +13.03) |
| const_var | variance/corr_var_err2_spearman | 0.2231 vs 0.0000 (+0.2231): beats (boot z +9.16) | 0.2246 vs 0.0000 (+0.2246): beats (boot z +8.15) | 0.2242 vs 0.0000 (+0.2242): beats (boot z +7.60) |

## Backtest (costs included)

- n_trades: 547
- total_return: 0.0157
- sharpe_net: 2.6622
- sharpe_gross: 2.6622
- sortino: 3.7450
- max_drawdown: 0.0331
- hit_rate: 0.5503
- hit_rate_gross: 0.5503
- profit_factor: 1.0555
- avg_hold_bars: 10.4369
- exposure: 0.3845
- turnover: 1111.0357
- fees_paid: 0.0000
- traded_notional: 11110642.0891
- breakeven_cost_bps: 0.2819
- gross_edge_per_trade_bps: 0.2963
- costs_paid: 0.0000
- gross_pnl: 156.6242
- net_pnl: 156.6242

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 200.4139, indicator 428.5847 (clip 20).
Clipped steps over the run: main 30.0000, indicator 62.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.1567 / 123.3358 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 16.4162 / 69.8443 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.0020 / 4.3249 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0134 / 16.9580 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 26.6826 / 95.8985 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.8221 / 70.3670 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.7109 / 38.4676 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 200.4139 / 428.5847 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 62.4026 / 163.3557 | 6.0000 / 15.0000 | 14.0% / 34.9% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 48.4370 / 45.2724 | 4.0000 / 9.0000 | 9.3% / 20.9% | 0.0000 | 3752.0000 / 4050.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 73.1558 / 195.5879 | 12.0000 / 15.0000 | 27.9% / 34.9% | 0.0000 | 3766.0000 / 4046.0000 / 4246.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.285 (corr skip/tower=-0.903), h1=0.334 (corr skip/tower=0.008), h2=0.162 (corr skip/tower=-0.653).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5558, long_above 0.5223, short_below 0.4822, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.57% | +2.66 | +3.31% | 547 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.52% .. +4.98%) | +0.20% | +0.38 | | |

The random null enters at the strategy's rate (0.0598 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 63% on net Sharpe and 66% on gross return.
