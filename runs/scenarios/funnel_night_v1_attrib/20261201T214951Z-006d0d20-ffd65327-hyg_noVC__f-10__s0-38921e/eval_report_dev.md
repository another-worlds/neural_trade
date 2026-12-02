# Evaluation report - dev split - run `20261201T214951Z-006d0d20-ffd65327-hyg_noVC__f-10__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1245 | 0.0466 | 0.0098 |
| accuracy | 0.5077 | 0.4962 | 0.4882 |
| balanced accuracy | 0.5122 | 0.5055 | 0.4994 |
| precision (up) | 0.5549 | 0.5698 | 0.4804 |
| recall / sensitivity (up) | 0.1365 | 0.0520 | 0.0092 |
| specificity (down) | 0.8879 | 0.9591 | 0.9896 |
| F1 (up) | 0.2191 | 0.0953 | 0.0181 |
| MCC | 0.0369 | 0.0263 | -0.0062 |
| AUC | 0.5273 | 0.5374 | 0.5442 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0132 | 0.0103 | 0.0118 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 601 / 482 / 3817 / 3802 | 257 / 194 / 4546 / 4683 | 49 / 53 / 5037 / 5278 |
| Gaussian readout: calls up | 0.4323 | 0.4020 | 0.3945 |
| Gaussian readout: MCC | -0.0123 | -0.0134 | 0.0233 |
| Gaussian readout: AUC | 0.4938 | 0.5014 | 0.5217 |
| Gaussian readout: Brier | 0.2503 | 0.2502 | 0.2500 |
| Gaussian readout: ECE | 0.0158 | 0.0166 | 0.0116 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.84 | 172.69 | 197.35 |
| RMSE ($), raw heads | 144.88 | 174.76 | 199.80 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.98 | 113.91 | 131.31 |
| MAE ($), raw heads | 94.82 | 115.63 | 133.02 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0030 | -0.0020 | -0.0000 |
| skill vs zero, raw heads | -0.0318 | -0.0262 | -0.0251 |
| EV, served | -0.0030 | -0.0018 | -0.0000 |
| EV, raw heads | -0.0316 | -0.0247 | -0.0219 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0401 | -0.0236 | -0.0057 |
| corr, Spearman, raw heads | -0.0208 | -0.0084 | 0.0359 |
| mean predicted ($), served | -0.19 | -0.76 | -0.09 |
| mean predicted ($), raw heads | -0.99 | -4.15 | -7.61 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.5223 | 0.4523 | 0.4152 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1935 | 0.1837 | 0.0119 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 70.99 | 85.84 | 99.58 |
| CRPSS vs constant variance | 0.1251 | 0.1293 | 0.1227 |
| NLL | 6.2669 | 6.4428 | 6.6153 |
| PIT KS | 0.1002 | 0.0949 | 0.0949 |
| var / err^2 Spearman | 0.4212 | 0.4466 | 0.4596 |
| coverage of the 90% interval | 0.8812 | 0.8840 | 0.8933 |
| width of the 90% interval ($) | 389.85 | 481.49 | 559.78 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0175 | [-0.0140, 0.0464] | NOISE |
| h1 | 0.0561 | [0.0152, 0.0931] | WORKS |
| h2 | 0.0797 | [0.0321, 0.1293] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.193 / h1 0.184 / h2 0.012) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5896 | 0.5587 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.6253 | 0.0422 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3355 | 0.0036 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4528 | 0.5377 | 0.5894 | 0.3384 |
| expected if the two signs were independent | 0.4822 | 0.5442 | 0.5834 | 0.3401 |

- P(up) unanimity (all three horizons call the same side): 0.9009

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0369 vs 0.0327 (+0.0042): beats, noise (boot z +0.46) | 0.0263 vs 0.0296 (-0.0033): does not beat, noise (boot z -0.37) | -0.0062 vs 0.0107 (-0.0168): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/auc | 0.5273 vs 0.5254 (+0.0019): beats, noise (boot z +0.76) | 0.5374 vs 0.5321 (+0.0053): beats, noise (boot z +1.18) | 0.5442 vs 0.5523 (-0.0080): does not beat, noise (boot z -1.17) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0002): beats, noise (DM z +0.87) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0132 vs 0.0225 (+0.0093): beats, noise (boot z +1.49) | 0.0103 vs 0.0291 (+0.0188): beats, noise (boot z +1.82) | 0.0118 vs 0.0299 (+0.0181): beats (boot z +1.97) |
| logreg_lags | direction/acc | 0.5077 vs 0.5040 (+0.0037): beats, noise (DM z +1.22) | 0.4962 vs 0.4961 (+0.0001): beats, noise (DM z +0.06) | 0.4882 vs 0.4912 (-0.0030): does not beat, noise (DM z -0.97) |
| logreg_lags | direction/bal_acc | 0.5122 vs 0.5090 (+0.0032): beats, noise (boot z +1.07) | 0.5055 vs 0.5056 (-0.0001): does not beat, noise (boot z -0.05) | 0.4994 vs 0.5019 (-0.0025): does not beat, noise (boot z -0.95) |
| class_prior | direction/mcc | 0.0369 vs 0.0000 (+0.0369): beats (boot z +2.00) | 0.0263 vs 0.0000 (+0.0263): beats, noise (boot z +1.82) | -0.0062 vs 0.0000 (-0.0062): does not beat, noise (boot z -0.38) |
| class_prior | direction/auc | 0.5273 vs 0.5000 (+0.0273): beats (boot z +2.55) | 0.5374 vs 0.5000 (+0.0374): beats (boot z +2.97) | 0.5442 vs 0.5000 (+0.0442): beats (boot z +2.70) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0006): beats (DM z +2.20) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0132 vs 0.0220 (+0.0088): beats, noise (boot z +1.27) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.62) | 0.0118 vs 0.0272 (+0.0155): beats, noise (boot z +1.82) |
| class_prior | direction/acc | 0.5077 vs 0.4940 (+0.0137): beats (DM z +2.13) | 0.4962 vs 0.4897 (+0.0065): beats, noise (DM z +1.93) | 0.4882 vs 0.4886 (-0.0004): does not beat, noise (DM z -0.23) |
| class_prior | direction/bal_acc | 0.5122 vs 0.5000 (+0.0122): beats (boot z +2.01) | 0.5055 vs 0.5000 (+0.0055): beats, noise (boot z +1.85) | 0.4994 vs 0.5000 (-0.0006): does not beat, noise (boot z -0.38) |
| zero_delta | delta/rmse | 142.84 vs 142.63 (-0.21, -0.15%): does not beat, noise (DM z -1.94) | 172.69 vs 172.52 (-0.17, -0.10%): does not beat, noise (DM z -1.13) | 197.35 vs 197.34 (-0.00, -0.00%): does not beat, noise (DM z -0.32) |
| zero_delta | delta/mae | 92.98 vs 92.83 (-0.16, -0.17%): does not beat, significantly worse (DM z -2.11) | 113.91 vs 113.81 (-0.10, -0.09%): does not beat, noise (DM z -1.08) | 131.31 vs 131.31 (+0.00, +0.00%): beats, noise (DM z +0.39) |
| mean_delta | delta/rmse | 142.84 vs 142.87 (+0.03, +0.02%): beats, noise (DM z +0.25) | 172.69 vs 172.98 (+0.28, +0.16%): beats, noise (DM z +1.36) | 197.35 vs 198.05 (+0.70, +0.35%): beats, noise (DM z +1.79) |
| mean_delta | delta/mae | 92.98 vs 93.12 (+0.14, +0.15%): beats, noise (DM z +0.96) | 113.91 vs 114.38 (+0.46, +0.41%): beats (DM z +2.01) | 131.31 vs 132.08 (+0.78, +0.59%): beats (DM z +2.28) |
| const_var | variance/crps | 70.99 vs 81.14 (+10.15, +12.51%): beats (DM z +27.83) | 85.84 vs 98.59 (+12.75, +12.93%): beats (DM z +21.83) | 99.58 vs 113.51 (+13.93, +12.27%): beats (DM z +19.61) |
| const_var | variance/nll | 6.2669 vs 6.5293 (+0.2624): beats (DM z +17.03) | 6.4428 vs 6.7201 (+0.2773): beats (DM z +15.25) | 6.6153 vs 6.8607 (+0.2454): beats (DM z +12.28) |
| const_var | variance/pit_ks | 0.1002 vs 0.1771 (+0.0769): beats (boot z +9.84) | 0.0949 vs 0.1768 (+0.0819): beats (boot z +8.24) | 0.0949 vs 0.1837 (+0.0888): beats (boot z +9.23) |
| const_var | variance/corr_var_err2_spearman | 0.4212 vs 0.0000 (+0.4212): beats (boot z +18.84) | 0.4466 vs 0.0000 (+0.4466): beats (boot z +19.32) | 0.4596 vs 0.0000 (+0.4596): beats (boot z +18.25) |

## Backtest (costs included)

- n_trades: 965
- total_return: 0.0221
- sharpe_net: 2.9606
- sharpe_gross: 2.9606
- sortino: 4.1392
- max_drawdown: 0.0401
- hit_rate: 0.5917
- hit_rate_gross: 0.5917
- profit_factor: 1.0478
- avg_hold_bars: 5.6238
- exposure: 0.3654
- turnover: 1968.9313
- fees_paid: 0.0000
- traded_notional: 19689120.3903
- breakeven_cost_bps: 0.2246
- gross_edge_per_trade_bps: 0.2368
- costs_paid: 0.0000
- gross_pnl: 221.0892
- net_pnl: 221.0892

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8035, indicator 62.3172 (clip 20).
Clipped steps over the run: main 13.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8035 / 5.9243 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1965 / 2.0183 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0210 / 5.2529 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0015 / 7.9535 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.0931 / 37.1290 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.1626 / 49.0049 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.9602 / 62.3172 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.2694 / 49.3935 | 9.0000 / 6.0000 | 20.9% / 14.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.961 (corr skip/tower=0.264), h1=0.975 (corr skip/tower=-0.098), h2=0.986 (corr skip/tower=-0.328).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3954, long_above 0.4995, short_below 0.4862, median 0.4933. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.21% | +2.96 | +4.01% | 965 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.51% .. +5.60%) | -0.18% | -0.34 | | |

The random null enters at the strategy's rate (0.1024 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 75% of its seeds on net return, 73% on net Sharpe and 75% on gross return.
