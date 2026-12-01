# Evaluation report - dev split - run `20261201T173322Z-006d0d20-18d105d9-skipfix__f-6__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2459 | 0.2253 | 0.1600 |
| accuracy | 0.5242 | 0.5254 | 0.5205 |
| balanced accuracy | 0.5204 | 0.5235 | 0.5163 |
| precision (up) | 0.5340 | 0.5488 | 0.5450 |
| recall / sensitivity (up) | 0.2666 | 0.2489 | 0.1766 |
| specificity (down) | 0.7742 | 0.7981 | 0.8561 |
| F1 (up) | 0.3557 | 0.3425 | 0.2667 |
| MCC | 0.0474 | 0.0562 | 0.0446 |
| AUC | 0.5171 | 0.5191 | 0.5142 |
| Brier | 0.2495 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0117 | 0.0129 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1162 / 1014 / 3477 / 3196 | 1221 / 1004 / 3968 / 3684 | 921 / 769 / 4576 / 4295 |
| Gaussian readout: calls up | 0.4875 | 0.0923 | 0.1831 |
| Gaussian readout: MCC | -0.0129 | 0.0148 | 0.0259 |
| Gaussian readout: AUC | 0.4885 | 0.5112 | 0.5230 |
| Gaussian readout: Brier | 0.2503 | 0.2500 | 0.2499 |
| Gaussian readout: ECE | 0.0151 | 0.0052 | 0.0065 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.72 | 125.49 | 142.44 |
| RMSE ($), raw heads | 104.97 | 126.11 | 144.06 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.89 | 88.54 | 101.75 |
| MAE ($), raw heads | 73.08 | 89.17 | 103.08 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0019 | 0.0001 | -0.0006 |
| skill vs zero, raw heads | -0.0067 | -0.0097 | -0.0235 |
| EV, served | -0.0020 | -0.0007 | -0.0014 |
| EV, raw heads | -0.0069 | -0.0084 | -0.0215 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0108 | -0.0054 | -0.0246 |
| corr, Spearman, raw heads | -0.0141 | 0.0164 | 0.0242 |
| mean predicted ($), served | -0.18 | -2.50 | -2.17 |
| mean predicted ($), raw heads | -0.37 | -9.69 | -13.09 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.5034 | 0.0925 | 0.1858 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.4798 | 0.2578 | 0.1658 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.34 | 66.66 | 77.02 |
| CRPSS vs constant variance | 0.0857 | 0.0903 | 0.0795 |
| NLL | 6.0467 | 6.2279 | 6.3830 |
| PIT KS | 0.0922 | 0.0837 | 0.0978 |
| var / err^2 Spearman | 0.1941 | 0.1910 | 0.1896 |
| coverage of the 90% interval | 0.8981 | 0.9006 | 0.9066 |
| width of the 90% interval ($) | 325.36 | 402.16 | 464.81 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0010 | [-0.0528, 0.0457] | NOISE |
| h1 | -0.0053 | [-0.0608, 0.0462] | NOISE |
| h2 | -0.0118 | [-0.0679, 0.0470] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.480 / h1 0.258 / h2 0.166) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8280 | 0.7026 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7072 | 0.4650 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5645 | 0.2829 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5008 | 0.7756 | 0.7836 | 0.4080 |
| expected if the two signs were independent | 0.4980 | 0.7467 | 0.7274 | 0.3893 |

- P(up) unanimity (all three horizons call the same side): 0.9133

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0474 vs 0.0439 (+0.0035): beats, noise (boot z +0.51) | 0.0562 vs 0.0607 (-0.0044): does not beat, noise (boot z -0.97) | 0.0446 vs 0.0425 (+0.0021): beats, noise (boot z +0.25) |
| logreg_lags | direction/auc | 0.5171 vs 0.5174 (-0.0002): does not beat, noise (boot z -0.11) | 0.5191 vs 0.5211 (-0.0020): does not beat, noise (boot z -1.06) | 0.5142 vs 0.5162 (-0.0019): does not beat, noise (boot z -0.76) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.34) | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +0.63) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.73) |
| logreg_lags | direction/ece_pos | 0.0117 vs 0.0087 (-0.0030): does not beat, noise (boot z -0.26) | 0.0129 vs 0.0184 (+0.0056): beats, noise (boot z +0.50) | 0.0114 vs 0.0215 (+0.0101): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.5242 vs 0.5223 (+0.0019): beats, noise (DM z +0.67) | 0.5254 vs 0.5269 (-0.0015): does not beat, noise (DM z -0.89) | 0.5205 vs 0.5205 (+0.0000): does not beat, noise (DM z +0.00) |
| logreg_lags | direction/bal_acc | 0.5204 vs 0.5180 (+0.0024): beats, noise (boot z +0.81) | 0.5235 vs 0.5250 (-0.0015): does not beat, noise (boot z -0.78) | 0.5163 vs 0.5167 (-0.0004): does not beat, noise (boot z -0.12) |
| class_prior | direction/mcc | 0.0474 vs 0.0000 (+0.0474): beats, noise (boot z +1.94) | 0.0562 vs 0.0000 (+0.0562): beats (boot z +2.03) | 0.0446 vs 0.0000 (+0.0446): beats, noise (boot z +1.50) |
| class_prior | direction/auc | 0.5171 vs 0.5000 (+0.0171): beats, noise (boot z +1.14) | 0.5191 vs 0.5000 (+0.0191): beats, noise (boot z +1.09) | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +0.73) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.16) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.85) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.58) |
| class_prior | direction/ece_pos | 0.0117 vs 0.0035 (-0.0083): does not beat, noise (boot z -1.15) | 0.0129 vs 0.0002 (-0.0127): does not beat, noise (boot z -1.57) | 0.0114 vs 0.0021 (-0.0093): does not beat, noise (boot z -1.29) |
| class_prior | direction/acc | 0.5242 vs 0.5075 (+0.0167): beats, noise (DM z +1.35) | 0.5254 vs 0.5034 (+0.0220): beats, noise (DM z +1.66) | 0.5205 vs 0.5061 (+0.0144): beats, noise (DM z +1.20) |
| class_prior | direction/bal_acc | 0.5204 vs 0.5000 (+0.0204): beats (boot z +1.97) | 0.5235 vs 0.5000 (+0.0235): beats (boot z +2.08) | 0.5163 vs 0.5000 (+0.0163): beats, noise (boot z +1.53) |
| zero_delta | delta/rmse | 104.72 vs 104.62 (-0.10, -0.09%): does not beat, noise (DM z -1.16) | 125.49 vs 125.50 (+0.00, +0.00%): beats, noise (DM z +0.03) | 142.44 vs 142.40 (-0.04, -0.03%): does not beat, noise (DM z -0.35) |
| zero_delta | delta/mae | 72.89 vs 72.82 (-0.06, -0.09%): does not beat, noise (DM z -1.07) | 88.54 vs 88.53 (-0.02, -0.02%): does not beat, noise (DM z -0.23) | 101.75 vs 101.73 (-0.01, -0.01%): does not beat, noise (DM z -0.15) |
| mean_delta | delta/rmse | 104.72 vs 104.64 (-0.08, -0.07%): does not beat, noise (DM z -0.87) | 125.49 vs 125.54 (+0.04, +0.04%): beats, noise (DM z +0.34) | 142.44 vs 142.47 (+0.02, +0.02%): beats, noise (DM z +0.15) |
| mean_delta | delta/mae | 72.89 vs 72.83 (-0.06, -0.08%): does not beat, noise (DM z -0.92) | 88.54 vs 88.54 (-0.00, -0.01%): does not beat, noise (DM z -0.04) | 101.75 vs 101.75 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| const_var | variance/crps | 55.34 vs 60.52 (+5.19, +8.57%): beats (DM z +25.99) | 66.66 vs 73.28 (+6.62, +9.03%): beats (DM z +20.58) | 77.02 vs 83.67 (+6.65, +7.95%): beats (DM z +19.57) |
| const_var | variance/nll | 6.0467 vs 6.2182 (+0.1716): beats (DM z +17.30) | 6.2279 vs 6.4110 (+0.1830): beats (DM z +14.40) | 6.3830 vs 6.5428 (+0.1599): beats (DM z +15.63) |
| const_var | variance/pit_ks | 0.0922 vs 0.1580 (+0.0658): beats (boot z +22.48) | 0.0837 vs 0.1594 (+0.0756): beats (boot z +14.04) | 0.0978 vs 0.1590 (+0.0612): beats (boot z +14.50) |
| const_var | variance/corr_var_err2_spearman | 0.1941 vs 0.0000 (+0.1941): beats (boot z +8.22) | 0.1910 vs 0.0000 (+0.1910): beats (boot z +7.45) | 0.1896 vs 0.0000 (+0.1896): beats (boot z +6.84) |

## Backtest (costs included)

- n_trades: 300
- total_return: 0.0182
- sharpe_net: 3.0478
- sharpe_gross: 3.0478
- sortino: 4.3369
- max_drawdown: 0.0292
- hit_rate: 0.5333
- hit_rate_gross: 0.5333
- profit_factor: 1.0846
- avg_hold_bars: 13.8333
- exposure: 0.2795
- turnover: 606.6028
- fees_paid: 0.0000
- traded_notional: 6066191.3242
- breakeven_cost_bps: 0.5998
- gross_edge_per_trade_bps: 0.6225
- costs_paid: 0.0000
- gross_pnl: 181.9153
- net_pnl: 181.9153

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 70.3260, indicator 224.4367 (clip 20).
Clipped steps over the run: main 20.0000, indicator 24.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 35.1434 / 19.0644 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6405 / 8.3506 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1743 / 17.2946 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 23.0201 / 19.9648 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.1500 / 149.3433 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 24.2496 / 32.0337 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 53.7753 / 92.4364 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 70.3260 / 151.1412 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 45.9699 / 224.4367 | 8.0000 / 8.0000 | 18.6% / 18.6% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.960 (corr skip/tower=0.432), h1=0.956 (corr skip/tower=0.317), h2=0.896 (corr skip/tower=0.439).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5117, long_above 0.5062, short_below 0.4792, median 0.4892. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.82% | +3.05 | +2.92% | 300 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.97% .. +4.58%) | -0.19% | -0.38 | | |

The random null enters at the strategy's rate (0.0280 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 79% of its seeds on net return, 75% on net Sharpe and 79% on gross return.
