# Evaluation report - dev split - run `20261201T174402Z-006d0d20-97f1546d-skipfix__f-4__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.4955 | 0.5520 | 0.4502 |
| accuracy | 0.5153 | 0.5190 | 0.5127 |
| balanced accuracy | 0.5153 | 0.5189 | 0.5128 |
| precision (up) | 0.5080 | 0.5181 | 0.5155 |
| recall / sensitivity (up) | 0.5110 | 0.5709 | 0.4629 |
| specificity (down) | 0.5196 | 0.4669 | 0.5626 |
| F1 (up) | 0.5095 | 0.5432 | 0.4878 |
| MCC | 0.0305 | 0.0380 | 0.0257 |
| AUC | 0.5209 | 0.5196 | 0.5137 |
| Brier | 0.2496 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0082 | 0.0091 | 0.0021 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2232 / 2162 / 2338 / 2136 | 2798 / 2603 / 2280 / 2103 | 2399 / 2255 / 2901 / 2783 |
| Gaussian readout: calls up | 0.2046 | 0.1068 | 0.1423 |
| Gaussian readout: MCC | -0.0048 | -0.0076 | -0.0174 |
| Gaussian readout: AUC | 0.4905 | 0.4921 | 0.4757 |
| Gaussian readout: Brier | 0.2502 | 0.2505 | 0.2507 |
| Gaussian readout: ECE | 0.0055 | 0.0187 | 0.0222 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.91 | 107.55 | 123.63 |
| RMSE ($), raw heads | 88.02 | 107.93 | 124.20 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.68 | 74.40 | 85.90 |
| MAE ($), raw heads | 60.87 | 74.85 | 86.68 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | -0.0016 | -0.0015 |
| skill vs zero, raw heads | -0.0018 | -0.0087 | -0.0108 |
| EV, served | 0.0008 | 0.0004 | 0.0002 |
| EV, raw heads | -0.0008 | -0.0004 | -0.0021 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0282 | 0.0191 | 0.0170 |
| corr, Spearman, raw heads | -0.0069 | -0.0023 | -0.0229 |
| mean predicted ($), served | -0.62 | -3.28 | -3.32 |
| mean predicted ($), raw heads | -1.79 | -8.09 | -9.30 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.1856 | 0.0933 | 0.1259 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.3454 | 0.4056 | 0.3565 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 46.01 | 56.37 | 65.00 |
| CRPSS vs constant variance | 0.0286 | 0.0262 | 0.0249 |
| NLL | 5.8573 | 6.0593 | 6.2008 |
| PIT KS | 0.0886 | 0.0952 | 0.0913 |
| var / err^2 Spearman | 0.2942 | 0.2635 | 0.2705 |
| coverage of the 90% interval | 0.8927 | 0.8941 | 0.8970 |
| width of the 90% interval ($) | 264.04 | 330.62 | 382.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0089 | [-0.0211, 0.0389] | NOISE |
| h1 | -0.0050 | [-0.0411, 0.0287] | NOISE |
| h2 | 0.0009 | [-0.0327, 0.0333] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.345 / h1 0.406 / h2 0.356) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8672 | 0.8810 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7540 | 0.6247 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.6405 | 0.5227 | 0.3090 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5197 | 0.4841 | 0.5874 | 0.3823 |
| expected if the two signs were independent | 0.4998 | 0.4494 | 0.5303 | 0.3478 |

- P(up) unanimity (all three horizons call the same side): 0.7872

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0305 vs 0.0405 (-0.0099): does not beat, noise (boot z -1.01) | 0.0380 vs 0.0507 (-0.0126): does not beat, noise (boot z -0.93) | 0.0257 vs 0.0409 (-0.0152): does not beat, noise (boot z -0.97) |
| logreg_lags | direction/auc | 0.5209 vs 0.5252 (-0.0043): does not beat, noise (boot z -0.86) | 0.5196 vs 0.5308 (-0.0112): does not beat, noise (boot z -1.32) | 0.5137 vs 0.5261 (-0.0124): does not beat, noise (boot z -1.41) |
| logreg_lags | direction/brier | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.21) | 0.2497 vs 0.2493 (-0.0004): does not beat, noise (DM z -0.91) | 0.2498 vs 0.2494 (-0.0004): does not beat, noise (DM z -0.93) |
| logreg_lags | direction/ece_pos | 0.0082 vs 0.0108 (+0.0026): beats, noise (boot z +0.67) | 0.0091 vs 0.0098 (+0.0007): beats, noise (boot z +0.16) | 0.0021 vs 0.0047 (+0.0026): beats, noise (boot z +0.62) |
| logreg_lags | direction/acc | 0.5153 vs 0.5201 (-0.0047): does not beat, noise (DM z -0.94) | 0.5190 vs 0.5253 (-0.0063): does not beat, noise (DM z -0.93) | 0.5127 vs 0.5204 (-0.0077): does not beat, noise (DM z -1.02) |
| logreg_lags | direction/bal_acc | 0.5153 vs 0.5202 (-0.0050): does not beat, noise (boot z -1.01) | 0.5189 vs 0.5253 (-0.0064): does not beat, noise (boot z -0.95) | 0.5128 vs 0.5204 (-0.0076): does not beat, noise (boot z -0.98) |
| class_prior | direction/mcc | 0.0305 vs 0.0000 (+0.0305): beats, noise (boot z +1.33) | 0.0380 vs 0.0000 (+0.0380): beats, noise (boot z +1.53) | 0.0257 vs 0.0000 (+0.0257): beats, noise (boot z +1.01) |
| class_prior | direction/auc | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.48) | 0.5196 vs 0.5000 (+0.0196): beats, noise (boot z +1.26) | 0.5137 vs 0.5000 (+0.0137): beats, noise (boot z +0.85) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +1.23) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.96) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.55) |
| class_prior | direction/ece_pos | 0.0082 vs 0.0078 (-0.0004): does not beat, noise (boot z -0.07) | 0.0091 vs 0.0001 (-0.0090): does not beat, noise (boot z -1.20) | 0.0021 vs 0.0019 (-0.0002): does not beat, noise (boot z -0.04) |
| class_prior | direction/acc | 0.5153 vs 0.4926 (+0.0228): beats, noise (DM z +1.28) | 0.5190 vs 0.5009 (+0.0181): beats, noise (DM z +0.99) | 0.5127 vs 0.4987 (+0.0139): beats, noise (DM z +0.69) |
| class_prior | direction/bal_acc | 0.5153 vs 0.5000 (+0.0153): beats, noise (boot z +1.33) | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.52) | 0.5128 vs 0.5000 (+0.0128): beats, noise (boot z +1.01) |
| zero_delta | delta/rmse | 87.91 vs 87.94 (+0.02, +0.03%): beats, noise (DM z +0.33) | 107.55 vs 107.47 (-0.09, -0.08%): does not beat, noise (DM z -0.82) | 123.63 vs 123.54 (-0.10, -0.08%): does not beat, noise (DM z -0.65) |
| zero_delta | delta/mae | 60.68 vs 60.64 (-0.05, -0.08%): does not beat, noise (DM z -1.16) | 74.40 vs 74.31 (-0.09, -0.12%): does not beat, noise (DM z -0.95) | 85.90 vs 85.71 (-0.19, -0.22%): does not beat, noise (DM z -1.57) |
| mean_delta | delta/rmse | 87.91 vs 87.95 (+0.04, +0.04%): beats, noise (DM z +0.51) | 107.55 vs 107.49 (-0.06, -0.06%): does not beat, noise (DM z -0.75) | 123.63 vs 123.58 (-0.06, -0.04%): does not beat, noise (DM z -0.45) |
| mean_delta | delta/mae | 60.68 vs 60.64 (-0.04, -0.07%): does not beat, noise (DM z -1.16) | 74.40 vs 74.31 (-0.09, -0.12%): does not beat, noise (DM z -1.23) | 85.90 vs 85.74 (-0.17, -0.19%): does not beat, noise (DM z -1.84) |
| const_var | variance/crps | 46.01 vs 47.37 (+1.36, +2.86%): beats (DM z +12.31) | 56.37 vs 57.89 (+1.52, +2.62%): beats (DM z +8.44) | 65.00 vs 66.66 (+1.66, +2.49%): beats (DM z +7.44) |
| const_var | variance/nll | 5.8573 vs 5.9261 (+0.0688): beats (DM z +7.70) | 6.0593 vs 6.1233 (+0.0640): beats (DM z +5.13) | 6.2008 vs 6.2611 (+0.0603): beats (DM z +4.68) |
| const_var | variance/pit_ks | 0.0886 vs 0.1063 (+0.0177): beats (boot z +6.72) | 0.0952 vs 0.1055 (+0.0103): beats, noise (boot z +1.64) | 0.0913 vs 0.1009 (+0.0096): beats, noise (boot z +1.50) |
| const_var | variance/corr_var_err2_spearman | 0.2942 vs 0.0000 (+0.2942): beats (boot z +11.36) | 0.2635 vs 0.0000 (+0.2635): beats (boot z +9.54) | 0.2705 vs 0.0000 (+0.2705): beats (boot z +8.84) |

## Backtest (costs included)

- n_trades: 419
- total_return: 0.0301
- sharpe_net: 4.8973
- sharpe_gross: 4.8973
- sortino: 6.6403
- max_drawdown: 0.0377
- hit_rate: 0.6134
- hit_rate_gross: 0.6134
- profit_factor: 1.1061
- avg_hold_bars: 10.0883
- exposure: 0.2846
- turnover: 855.7282
- fees_paid: 0.0000
- traded_notional: 8557514.3870
- breakeven_cost_bps: 0.7026
- gross_edge_per_trade_bps: 0.7229
- costs_paid: 0.0000
- gross_pnl: 300.6311
- net_pnl: 300.6311

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 1099.1125, indicator 2374.1616 (clip 20).
Clipped steps over the run: main 11.0000, indicator 23.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 35.4804 / 21.0833 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3860 / 13.4136 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3573 / 9.0818 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.7943 / 18.5374 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.1754 / 157.4762 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 1099.1125 / 2374.1616 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 62.4278 / 311.2201 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 159.3274 / 170.3900 | 4.0000 / 9.0000 | 9.3% / 20.9% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.938 (corr skip/tower=-0.063), h1=0.818 (corr skip/tower=-0.109), h2=0.845 (corr skip/tower=-0.152).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8766, long_above 0.5197, short_below 0.4842, median 0.4999. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.01% | +4.90 | +3.77% | 419 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.05% .. +4.61%) | -0.13% | -0.21 | | |

The random null enters at the strategy's rate (0.0394 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 84% on net Sharpe and 89% on gross return.
