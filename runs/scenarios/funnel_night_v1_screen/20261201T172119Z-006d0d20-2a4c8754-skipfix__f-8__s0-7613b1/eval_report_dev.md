# Evaluation report - dev split - run `20261201T172119Z-006d0d20-2a4c8754-skipfix__f-8__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4362 | 0.3509 | 0.3715 |
| accuracy | 0.5026 | 0.5081 | 0.5139 |
| balanced accuracy | 0.5025 | 0.5094 | 0.5145 |
| precision (up) | 0.5023 | 0.5174 | 0.5216 |
| recall / sensitivity (up) | 0.4387 | 0.3602 | 0.3859 |
| specificity (down) | 0.5663 | 0.6585 | 0.6430 |
| F1 (up) | 0.4684 | 0.4247 | 0.4436 |
| MCC | 0.0051 | 0.0196 | 0.0299 |
| AUC | 0.5109 | 0.5179 | 0.5198 |
| Brier | 0.2499 | 0.2498 | 0.2496 |
| ECE (positive class) | 0.0183 | 0.0098 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2420 / 2398 / 3131 / 3096 | 2122 / 1979 / 3816 / 3769 | 2377 / 2180 / 3926 / 3782 |
| Gaussian readout: calls up | 0.1919 | 0.1962 | 0.1932 |
| Gaussian readout: MCC | 0.0095 | 0.0013 | -0.0027 |
| Gaussian readout: AUC | 0.4941 | 0.4929 | 0.5074 |
| Gaussian readout: Brier | 0.2501 | 0.2503 | 0.2502 |
| Gaussian readout: ECE | 0.0022 | 0.0117 | 0.0145 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.37 | 189.02 | 216.91 |
| RMSE ($), raw heads | 156.90 | 192.37 | 221.75 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.79 | 132.51 | 153.26 |
| MAE ($), raw heads | 109.93 | 135.38 | 157.26 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | -0.0017 | -0.0013 |
| skill vs zero, raw heads | -0.0203 | -0.0375 | -0.0465 |
| EV, served | -0.0005 | -0.0017 | -0.0014 |
| EV, raw heads | -0.0197 | -0.0353 | -0.0419 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0053 | -0.0172 | -0.0103 |
| corr, Spearman, raw heads | -0.0093 | -0.0064 | 0.0104 |
| mean predicted ($), served | -0.66 | -1.65 | -2.45 |
| mean predicted ($), raw heads | -4.76 | -10.24 | -16.71 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.1823 | 0.1900 | 0.1875 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1386 | 0.1607 | 0.1464 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.58 | 98.20 | 112.93 |
| CRPSS vs constant variance | 0.0096 | 0.0085 | 0.0079 |
| NLL | 6.4086 | 6.6094 | 6.7643 |
| PIT KS | 0.0531 | 0.0468 | 0.0324 |
| var / err^2 Spearman | 0.2692 | 0.2458 | 0.2321 |
| coverage of the 90% interval | 0.9016 | 0.9032 | 0.9065 |
| width of the 90% interval ($) | 473.20 | 586.31 | 685.34 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0128 | [-0.0163, 0.0496] | NOISE |
| h1 | 0.0301 | [-0.0066, 0.0670] | NOISE |
| h2 | 0.0182 | [-0.0160, 0.0612] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.139 / h1 0.161 / h2 0.146) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8608 | 0.8904 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.8214 | 0.7692 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.7063 | 0.6793 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7125 | 0.7838 | 0.7727 | 0.6324 |
| expected if the two signs were independent | 0.5531 | 0.5982 | 0.5880 | 0.4529 |

- P(up) unanimity (all three horizons call the same side): 0.8397

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0051 vs 0.0272 (-0.0221): does not beat, significantly worse (boot z -1.98) | 0.0196 vs 0.0519 (-0.0323): does not beat, noise (boot z -1.64) | 0.0299 vs 0.0380 (-0.0081): does not beat, noise (boot z -0.36) |
| logreg_lags | direction/auc | 0.5109 vs 0.5190 (-0.0082): does not beat, significantly worse (boot z -1.98) | 0.5179 vs 0.5338 (-0.0159): does not beat, significantly worse (boot z -2.31) | 0.5198 vs 0.5302 (-0.0104): does not beat, noise (boot z -1.21) |
| logreg_lags | direction/brier | 0.2499 vs 0.2503 (+0.0004): beats, noise (DM z +0.72) | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.20) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.40) |
| logreg_lags | direction/ece_pos | 0.0183 vs 0.0205 (+0.0023): beats, noise (boot z +0.40) | 0.0098 vs 0.0132 (+0.0034): beats, noise (boot z +0.34) | 0.0056 vs 0.0240 (+0.0183): beats, noise (boot z +1.51) |
| logreg_lags | direction/acc | 0.5026 vs 0.5135 (-0.0110): does not beat, noise (DM z -1.79) | 0.5081 vs 0.5263 (-0.0181): does not beat, noise (DM z -1.57) | 0.5139 vs 0.5190 (-0.0051): does not beat, noise (DM z -0.37) |
| logreg_lags | direction/bal_acc | 0.5025 vs 0.5136 (-0.0111): does not beat, significantly worse (boot z -1.99) | 0.5094 vs 0.5257 (-0.0164): does not beat, noise (boot z -1.71) | 0.5145 vs 0.5186 (-0.0041): does not beat, noise (boot z -0.38) |
| class_prior | direction/mcc | 0.0051 vs 0.0000 (+0.0051): beats, noise (boot z +0.26) | 0.0196 vs 0.0000 (+0.0196): beats, noise (boot z +0.80) | 0.0299 vs 0.0000 (+0.0299): beats, noise (boot z +1.07) |
| class_prior | direction/auc | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +0.94) | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.20) | 0.5198 vs 0.5000 (+0.0198): beats, noise (boot z +1.17) |
| class_prior | direction/brier | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.15) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.25) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.50) |
| class_prior | direction/ece_pos | 0.0183 vs 0.0015 (-0.0168): does not beat, noise (boot z -1.84) | 0.0098 vs 0.0014 (-0.0084): does not beat, noise (boot z -1.17) | 0.0056 vs 0.0022 (-0.0034): does not beat, noise (boot z -0.43) |
| class_prior | direction/acc | 0.5026 vs 0.4994 (+0.0032): beats, noise (DM z +0.19) | 0.5081 vs 0.5041 (+0.0040): beats, noise (DM z +0.18) | 0.5139 vs 0.5022 (+0.0117): beats, noise (DM z +0.48) |
| class_prior | direction/bal_acc | 0.5025 vs 0.5000 (+0.0025): beats, noise (boot z +0.26) | 0.5094 vs 0.5000 (+0.0094): beats, noise (boot z +0.80) | 0.5145 vs 0.5000 (+0.0145): beats, noise (boot z +1.07) |
| zero_delta | delta/rmse | 155.37 vs 155.33 (-0.04, -0.03%): does not beat, noise (DM z -0.53) | 189.02 vs 188.86 (-0.16, -0.08%): does not beat, noise (DM z -0.97) | 216.91 vs 216.76 (-0.14, -0.07%): does not beat, noise (DM z -0.68) |
| zero_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.02%): does not beat, noise (DM z -0.56) | 132.51 vs 132.39 (-0.12, -0.09%): does not beat, noise (DM z -1.01) | 153.26 vs 153.19 (-0.08, -0.05%): does not beat, noise (DM z -0.47) |
| mean_delta | delta/rmse | 155.37 vs 155.33 (-0.04, -0.03%): does not beat, noise (DM z -0.53) | 189.02 vs 188.86 (-0.16, -0.08%): does not beat, noise (DM z -0.96) | 216.91 vs 216.76 (-0.14, -0.07%): does not beat, noise (DM z -0.68) |
| mean_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.02%): does not beat, noise (DM z -0.55) | 132.51 vs 132.39 (-0.12, -0.09%): does not beat, noise (DM z -1.01) | 153.26 vs 153.19 (-0.08, -0.05%): does not beat, noise (DM z -0.47) |
| const_var | variance/crps | 80.58 vs 81.35 (+0.78, +0.96%): beats (DM z +3.18) | 98.20 vs 99.04 (+0.85, +0.85%): beats (DM z +2.35) | 112.93 vs 113.83 (+0.90, +0.79%): beats, noise (DM z +1.89) |
| const_var | variance/nll | 6.4086 vs 6.4797 (+0.0712): beats (DM z +4.17) | 6.6094 vs 6.6737 (+0.0643): beats (DM z +3.09) | 6.7643 vs 6.8097 (+0.0453): beats, noise (DM z +1.70) |
| const_var | variance/pit_ks | 0.0531 vs 0.0395 (-0.0136): does not beat, significantly worse (boot z -3.22) | 0.0468 vs 0.0423 (-0.0045): does not beat, noise (boot z -1.11) | 0.0324 vs 0.0396 (+0.0072): beats, noise (boot z +1.31) |
| const_var | variance/corr_var_err2_spearman | 0.2692 vs 0.0000 (+0.2692): beats (boot z +9.99) | 0.2458 vs 0.0000 (+0.2458): beats (boot z +8.58) | 0.2321 vs 0.0000 (+0.2321): beats (boot z +8.11) |

## Backtest (costs included)

- n_trades: 424
- total_return: -0.0408
- sharpe_net: -4.0085
- sharpe_gross: -4.0085
- sortino: -5.5649
- max_drawdown: 0.0676
- hit_rate: 0.5236
- hit_rate_gross: 0.5236
- profit_factor: 0.9028
- avg_hold_bars: 12.0660
- exposure: 0.3445
- turnover: 832.3012
- fees_paid: 0.0000
- traded_notional: 8323221.3879
- breakeven_cost_bps: -0.9803
- gross_edge_per_trade_bps: -0.9480
- costs_paid: 0.0000
- gross_pnl: -407.9796
- net_pnl: -407.9796

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 484.7661, indicator 607.4113 (clip 20).
Clipped steps over the run: main 25.0000, indicator 31.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.8527 / 37.4587 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.0382 / 4.4816 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.4645 / 27.0966 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2417 / 16.9854 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.7854 / 59.7797 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 124.6116 / 23.1514 | 4.0000 / 2.0000 | 9.3% / 4.7% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 38.9695 / 100.5364 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 42.8905 / 185.8885 | 6.0000 / 7.0000 | 14.0% / 16.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 32.3003 / 417.2207 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 484.7661 / 607.4113 | 9.0000 / 7.0000 | 20.9% / 16.3% | 0.0000 | 3062.0000 / 3319.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.794 (corr skip/tower=0.174), h1=0.486 (corr skip/tower=0.195), h2=0.484 (corr skip/tower=0.185).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.217, long_above 0.5360, short_below 0.4768, median 0.4953. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.08% | -4.01 | +6.76% | 424 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.13% .. +7.62%) | +0.08% | +0.12 | | |

The random null enters at the strategy's rate (0.0436 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 21% of its seeds on net return, 23% on net Sharpe and 21% on gross return.
