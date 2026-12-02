# Evaluation report - dev split - run `20261201T234120Z-006d0d20-a90e5486-hyg_noLET__f-3__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.1437 | 0.1306 | 0.0934 |
| accuracy | 0.4939 | 0.4936 | 0.4886 |
| balanced accuracy | 0.5106 | 0.5144 | 0.5136 |
| precision (up) | 0.5601 | 0.5829 | 0.6034 |
| recall / sensitivity (up) | 0.1537 | 0.1441 | 0.1062 |
| specificity (down) | 0.8674 | 0.8846 | 0.9210 |
| F1 (up) | 0.2412 | 0.2311 | 0.1807 |
| MCC | 0.0301 | 0.0425 | 0.0468 |
| AUC | 0.5004 | 0.5008 | 0.5010 |
| Brier | 0.2540 | 0.2547 | 0.2540 |
| ECE (positive class) | 0.0532 | 0.0573 | 0.0578 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 620 / 487 / 3186 / 3413 | 661 / 473 / 3625 / 3925 | 531 / 349 / 4071 / 4467 |
| Gaussian readout: calls up | 0.5869 | 0.5122 | 0.4685 |
| Gaussian readout: MCC | -0.0270 | -0.0254 | 0.0028 |
| Gaussian readout: AUC | 0.4781 | 0.4771 | 0.4975 |
| Gaussian readout: Brier | 0.2505 | 0.2506 | 0.2501 |
| Gaussian readout: ECE | 0.0203 | 0.0280 | 0.0310 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.71 | 160.42 | 185.72 |
| RMSE ($), raw heads | 133.14 | 161.43 | 186.36 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.57 | 86.23 | 100.11 |
| MAE ($), raw heads | 71.20 | 87.69 | 101.73 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0014 | -0.0014 | 0.0002 |
| skill vs zero, raw heads | -0.0078 | -0.0140 | -0.0067 |
| EV, served | -0.0020 | -0.0012 | 0.0002 |
| EV, raw heads | -0.0098 | -0.0131 | -0.0063 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0393 | -0.0250 | 0.0173 |
| corr, Spearman, raw heads | -0.0333 | -0.0355 | -0.0039 |
| mean predicted ($), served | 0.68 | -0.17 | -0.04 |
| mean predicted ($), raw heads | 2.22 | -0.87 | -0.48 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.6847 | 0.6123 | 0.5299 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.3043 | 0.1905 | 0.0804 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.60 | 65.24 | 76.75 |
| CRPSS vs constant variance | 0.1433 | 0.1452 | 0.1328 |
| NLL | 5.8615 | 6.0547 | 6.2710 |
| PIT KS | 0.0961 | 0.0954 | 0.1200 |
| var / err^2 Spearman | 0.5893 | 0.5815 | 0.5947 |
| coverage of the 90% interval | 0.8952 | 0.9030 | 0.9000 |
| width of the 90% interval ($) | 330.79 | 416.57 | 484.89 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0103 | [-0.0611, 0.0352] | NOISE |
| h1 | -0.0207 | [-0.0726, 0.0253] | NOISE |
| h2 | -0.0029 | [-0.0641, 0.0585] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.304 / h1 0.190 / h2 0.080) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6837 | 0.5121 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.6250 | 0.2626 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.3609 | 0.0543 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4530 | 0.4625 | 0.5066 | 0.2452 |
| expected if the two signs were independent | 0.3939 | 0.4227 | 0.4757 | 0.2091 |

- P(up) unanimity (all three horizons call the same side): 0.8154

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0301 vs 0.0415 (-0.0114): does not beat, noise (boot z -0.66) | 0.0425 vs 0.0396 (+0.0030): beats, noise (boot z +0.17) | 0.0468 vs 0.0503 (-0.0035): does not beat, noise (boot z -0.25) |
| logreg_lags | direction/auc | 0.5004 vs 0.5137 (-0.0133): does not beat, noise (boot z -1.45) | 0.5008 vs 0.5180 (-0.0172): does not beat, noise (boot z -1.21) | 0.5010 vs 0.5112 (-0.0102): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/brier | 0.2540 vs 0.2521 (-0.0019): does not beat, significantly worse (DM z -3.14) | 0.2547 vs 0.2524 (-0.0022): does not beat, significantly worse (DM z -2.66) | 0.2540 vs 0.2532 (-0.0008): does not beat, noise (DM z -1.23) |
| logreg_lags | direction/ece_pos | 0.0532 vs 0.0499 (-0.0033): does not beat, noise (boot z -1.80) | 0.0573 vs 0.0571 (-0.0001): does not beat, noise (boot z -0.04) | 0.0578 vs 0.0621 (+0.0043): beats (boot z +2.44) |
| logreg_lags | direction/acc | 0.4939 vs 0.4922 (+0.0017): beats, noise (DM z +0.28) | 0.4936 vs 0.4870 (+0.0066): beats, noise (DM z +1.17) | 0.4886 vs 0.4868 (+0.0018): beats, noise (DM z +0.45) |
| logreg_lags | direction/bal_acc | 0.5106 vs 0.5116 (-0.0010): does not beat, noise (boot z -0.18) | 0.5144 vs 0.5107 (+0.0037): beats, noise (boot z +0.67) | 0.5136 vs 0.5131 (+0.0005): beats, noise (boot z +0.14) |
| class_prior | direction/mcc | 0.0301 vs 0.0000 (+0.0301): beats, noise (boot z +1.51) | 0.0425 vs 0.0000 (+0.0425): beats, noise (boot z +1.85) | 0.0468 vs 0.0000 (+0.0468): beats, noise (boot z +1.69) |
| class_prior | direction/auc | 0.5004 vs 0.5000 (+0.0004): beats, noise (boot z +0.02) | 0.5008 vs 0.5000 (+0.0008): beats, noise (boot z +0.04) | 0.5010 vs 0.5000 (+0.0010): beats, noise (boot z +0.05) |
| class_prior | direction/brier | 0.2540 vs 0.2513 (-0.0027): does not beat, significantly worse (DM z -2.31) | 0.2547 vs 0.2515 (-0.0031): does not beat, significantly worse (DM z -2.28) | 0.2540 vs 0.2518 (-0.0022): does not beat, noise (DM z -1.61) |
| class_prior | direction/ece_pos | 0.0532 vs 0.0427 (-0.0105): does not beat, significantly worse (boot z -3.30) | 0.0573 vs 0.0482 (-0.0090): does not beat, significantly worse (boot z -2.90) | 0.0578 vs 0.0523 (-0.0055): does not beat, noise (boot z -1.91) |
| class_prior | direction/acc | 0.4939 vs 0.4766 (+0.0173): beats (DM z +2.12) | 0.4936 vs 0.4719 (+0.0216): beats (DM z +2.55) | 0.4886 vs 0.4693 (+0.0193): beats (DM z +2.25) |
| class_prior | direction/bal_acc | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +1.48) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.82) | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.66) |
| zero_delta | delta/rmse | 132.71 vs 132.62 (-0.09, -0.07%): does not beat, noise (DM z -0.77) | 160.42 vs 160.32 (-0.11, -0.07%): does not beat, noise (DM z -1.05) | 185.72 vs 185.74 (+0.02, +0.01%): beats, noise (DM z +0.27) |
| zero_delta | delta/mae | 70.57 vs 70.44 (-0.13, -0.19%): does not beat, significantly worse (DM z -2.41) | 86.23 vs 86.07 (-0.15, -0.18%): does not beat, significantly worse (DM z -2.41) | 100.11 vs 100.08 (-0.03, -0.03%): does not beat, noise (DM z -0.91) |
| mean_delta | delta/rmse | 132.71 vs 132.88 (+0.17, +0.13%): beats, noise (DM z +1.22) | 160.42 vs 160.80 (+0.38, +0.24%): beats (DM z +2.79) | 185.72 vs 186.49 (+0.76, +0.41%): beats (DM z +3.34) |
| mean_delta | delta/mae | 70.57 vs 70.68 (+0.11, +0.16%): beats, noise (DM z +1.15) | 86.23 vs 86.42 (+0.20, +0.23%): beats, noise (DM z +1.49) | 100.11 vs 100.60 (+0.49, +0.48%): beats (DM z +2.56) |
| const_var | variance/crps | 53.60 vs 62.57 (+8.97, +14.33%): beats (DM z +29.95) | 65.24 vs 76.32 (+11.08, +14.52%): beats (DM z +24.84) | 76.75 vs 88.50 (+11.75, +13.28%): beats (DM z +22.61) |
| const_var | variance/nll | 5.8615 vs 6.3116 (+0.4500): beats (DM z +16.72) | 6.0547 vs 6.5037 (+0.4490): beats (DM z +16.28) | 6.2710 vs 6.6512 (+0.3802): beats (DM z +15.33) |
| const_var | variance/pit_ks | 0.0961 vs 0.1940 (+0.0979): beats (boot z +15.59) | 0.0954 vs 0.1981 (+0.1027): beats (boot z +15.31) | 0.1200 vs 0.2031 (+0.0831): beats (boot z +15.90) |
| const_var | variance/corr_var_err2_spearman | 0.5893 vs 0.0000 (+0.5893): beats (boot z +25.05) | 0.5815 vs 0.0000 (+0.5815): beats (boot z +24.04) | 0.5947 vs 0.0000 (+0.5947): beats (boot z +24.94) |

## Backtest (costs included)

- n_trades: 673
- total_return: -0.0715
- sharpe_net: -7.3000
- sharpe_gross: -7.3000
- sortino: -9.9598
- max_drawdown: 0.1360
- hit_rate: 0.5750
- hit_rate_gross: 0.5750
- profit_factor: 0.8540
- avg_hold_bars: 10.2199
- exposure: 0.4632
- turnover: 1291.1719
- fees_paid: 0.0000
- traded_notional: 12913335.5337
- breakeven_cost_bps: -1.1072
- gross_edge_per_trade_bps: -1.0777
- costs_paid: 0.0000
- gross_pnl: -714.8549
- net_pnl: -714.8549

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9910, indicator 186.9430 (clip 20).
Clipped steps over the run: main 3.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9910 / 6.3504 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5932 / 2.2835 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.8098 / 3.7262 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.1836 / 10.4212 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.1012 / 14.6048 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.8831 / 181.7280 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.5173 / 186.9430 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.9961 / 21.7240 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.968 (corr skip/tower=0.233), h1=0.914 (corr skip/tower=0.193), h2=0.947 (corr skip/tower=0.022).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2848, long_above 0.5015, short_below 0.4610, median 0.4860. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.15% | -7.30 | +13.60% | 673 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.82% .. +7.94%) | +0.59% | +0.65 | | |

The random null enters at the strategy's rate (0.0844 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 5% of its seeds on net return, 8% on net Sharpe and 5% on gross return.
