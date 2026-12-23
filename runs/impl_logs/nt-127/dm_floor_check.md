# NT-127: the minimum chunk length, checked on new draws (400 draws per design, seed 1270)

The rule: batch means, K = min(10, n // 720) (the rule); no z when K < 2. Chosen after dm_rule_study.md; the requirements A-C are in dm_floor_check.py's docstring, committed before this run. Size: two-sided 5% rejection rate under the null (Monte Carlo sd 0.011 at a true 0.05). Power: share with z >= 1.96. Each cell: CRPS / NLL.

- A (size <= 0.08 in every design but phi 0.999): met; worst per design: n1500 0.058, n2200 0.043, n3000 0.043, n4500 0.043, n6000 0.065, main 0.070, n10000 0.037, n14800 0.065, h10 0.068, h20 0.068, phi98 0.072, onesided 0.070, iid_fc 0.045, iid_all 0.050
- B (oracle power >= 0.80 at n 7,236): met (0.985 / 0.953)
- C (the production dm_z equals the vectorised rule): max |z difference| 0.00e+00

## Size

| design | K of the rule | NW lag 2h, N(0,1) | batch means, K = 10 fixed | batch means, K = 5 fixed | batch means, K = min(10, n // 720) (the rule) |
|---|---|---|---|---|---|
| n 1,500 | 2 | 0.432 / 0.345 | 0.140 / 0.113 | 0.085 / 0.070 | 0.035 / 0.058 |
| n 2,200 | 3 | 0.390 / 0.325 | 0.090 / 0.087 | 0.030 / 0.040 | 0.037 / 0.043 |
| n 3,000 | 4 | 0.385 / 0.340 | 0.092 / 0.068 | 0.055 / 0.045 | 0.043 / 0.030 |
| n 4,500 | 6 | 0.445 / 0.362 | 0.055 / 0.060 | 0.035 / 0.028 | 0.043 / 0.022 |
| n 6,000 | 8 | 0.460 / 0.333 | 0.070 / 0.048 | 0.050 / 0.043 | 0.065 / 0.048 |
| n 7,236 (main) | 10 | 0.425 / 0.365 | 0.070 / 0.052 | 0.068 / 0.055 | 0.070 / 0.052 |
| n 10,000 | 10 | 0.372 / 0.328 | 0.037 / 0.028 | 0.022 / 0.037 | 0.037 / 0.028 |
| n 14,800 | 10 | 0.430 / 0.385 | 0.065 / 0.052 | 0.058 / 0.062 | 0.065 / 0.052 |
| n 7,236, h 10 | 10 | 0.532 / 0.400 | 0.068 / 0.045 | 0.043 / 0.025 | 0.068 / 0.045 |
| n 7,236, h 20 | 10 | 0.360 / 0.320 | 0.068 / 0.045 | 0.052 / 0.030 | 0.068 / 0.045 |
| n 7,236, forecasts phi 0.98 | 10 | 0.245 / 0.190 | 0.072 / 0.052 | 0.052 / 0.037 | 0.072 / 0.052 |
| n 7,236, phi 0.995 vs independent | 10 | 0.420 / 0.350 | 0.070 / 0.065 | 0.050 / 0.055 | 0.070 / 0.065 |
| n 7,236, independent forecasts, vol regimes | 10 | 0.045 / 0.040 | 0.045 / 0.035 | 0.058 / 0.033 | 0.045 / 0.035 |
| n 7,236, independent forecasts, constant vol | 10 | 0.052 / 0.055 | 0.050 / 0.030 | 0.065 / 0.050 | 0.050 / 0.030 |
| n 7,236, forecasts phi 0.999 (reported) | 10 | 0.630 / 0.560 | 0.125 / 0.105 | 0.072 / 0.077 | 0.125 / 0.105 |
| n 14,800, forecasts phi 0.999 (reported) | 10 | 0.667 / 0.520 | 0.065 / 0.060 | 0.037 / 0.045 | 0.065 / 0.060 |

## Power: sigma forecasts

| design | K of the rule | NW lag 2h, N(0,1) | batch means, K = 10 fixed | batch means, K = 5 fixed | batch means, K = min(10, n // 720) (the rule) |
|---|---|---|---|---|---|
| oracle vs constant, n 1,500 | 2 | 0.848 / 0.860 [3.4 / 3.3] | 0.685 / 0.652 [2.3 / 2.2] | 0.432 / 0.390 [1.8 / 1.8] | 0.120 / 0.100 [1.3 / 1.3] |
| oracle vs constant, n 3,000 | 4 | 0.993 / 0.990 [4.9 / 4.7] | 0.865 / 0.843 [2.7 / 2.6] | 0.647 / 0.625 [2.2 / 2.1] | 0.520 / 0.507 [2.0 / 2.0] |
| oracle vs constant, n 4,500 | 6 | 0.995 / 1.000 [6.0 / 5.8] | 0.948 / 0.912 [2.9 / 2.9] | 0.775 / 0.730 [2.3 / 2.2] | 0.855 / 0.830 [2.5 / 2.4] |
| oracle vs constant, n 7,236 (criterion 2) | 10 | 1.000 / 0.998 [7.5 / 6.9] | 0.985 / 0.953 [3.2 / 3.1] | 0.892 / 0.825 [2.5 / 2.4] | 0.985 / 0.953 [3.2 / 3.1] |
| oracle vs constant, n 14,800 | 10 | 1.000 / 1.000 [10.6 / 9.5] | 0.995 / 0.983 [3.6 / 3.4] | 0.953 / 0.915 [2.7 / 2.6] | 0.995 / 0.983 [3.6 / 3.4] |
| trailing RV60 vs constant, n 7,236 | 10 | 0.978 / 0.938 [4.9 / 4.0] | 0.785 / 0.630 [2.4 / 2.2] | 0.485 / 0.365 [1.9 / 1.8] | 0.785 / 0.630 [2.4 / 2.2] |
| trailing RV60 vs constant, n 14,800 | 10 | 0.998 / 0.995 [7.3 / 5.8] | 0.960 / 0.890 [2.9 / 2.6] | 0.785 / 0.652 [2.4 / 2.2] | 0.960 / 0.890 [2.9 / 2.6] |

## Power: a weak delta edge (RMSE / MAE)

| design | K of the rule | NW lag 2h, N(0,1) | batch means, K = 10 fixed | batch means, K = 5 fixed | batch means, K = min(10, n // 720) (the rule) |
|---|---|---|---|---|---|
| weak delta edge, constant vol, n 7,236 | 10 | 0.790 / 0.605 | 0.655 / 0.492 | 0.537 / 0.383 | 0.655 / 0.492 |
| weak delta edge, constant vol, n 3,000 | 4 | 0.372 / 0.268 | 0.318 / 0.245 | 0.258 / 0.212 | 0.245 / 0.168 |
| weak delta edge, vol regimes, n 7,236 | 10 | 0.890 / 0.677 | 0.738 / 0.560 | 0.500 / 0.438 | 0.738 / 0.560 |

Wall time 105.5 s.
