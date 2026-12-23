# NT-127: size and power of Diebold-Mariano rules (400 draws per design, seed 127)

> **Note (2026-12-23, NT-446 (8), added after the study; the tables below are unchanged).** The selection rule this
> study pre-registered (`dm_rule_study.py`'s docstring) failed every candidate: no rule held a size of at most 0.08
> in every size design, the 1,500-bar design included, and also reached an oracle power of at least 0.80 at 7,236
> bars (batch means K = 5 comes closest: NLL 0.085 at 1,500 bars). The rule the report uses, batch means with
> K = min(10, n // 720) chunks, was chosen afterwards. It was checked on fresh draws of the same simulator in
> `dm_floor_check.md` (seed 1270; the requirements in `dm_floor_check.py`'s docstring, committed before that run), and
> by the verifier's own nulls on real disjoint blocks and on a regime-switch design
> (`D:/Разобрать/nt/nt_scratch_1223/qa127/QA_REPORT.md`, check 2: at most 0.065 in every cell but one extreme one,
> 0.093). Commit a30b448f's message records the failure too; it names K = 5's oracle power (0.877 / 0.805) as the
> reason, where by the table K = 5 fails on its NLL size of 0.085 at 1,500 bars.

Size: two-sided 5% rejection rate under the null (Monte Carlo sd 0.011 at a true 0.05; criterion 1 needs <= 0.08 for CRPS and NLL in the main design). Power: share of draws with z >= 1.96 for the better forecast. Each cell: CRPS / NLL.

Process check: sd of log RV60 0.947 (file 0.98); acf at 60 / 200 / 600 bars 0.767 / 0.509 / 0.341 (file 0.725 / 0.50 / 0.32).

## Size (CRPS / NLL)

| rule | main: n 7236, h 15, phi 0.995 | h 10 | h 20 | n 3000 (n_eff 200), h 15 | n 1500 (n_eff 100), h 15 | forecasts phi 0.98 | forecasts phi 0.999 | A phi 0.995 vs B independent (same marginal) | independent forecasts (phi 0), vol regimes on | independent forecasts, constant vol (overlap only) |
|---|---|---|---|---|---|---|---|---|---|---|
| NW lag 2h, N(0,1) | 0.417 / 0.333 | 0.490 / 0.400 | 0.378 / 0.300 | 0.393 / 0.352 | 0.422 / 0.355 | 0.200 / 0.160 | 0.610 / 0.510 | 0.403 / 0.310 | 0.040 / 0.040 | 0.055 / 0.052 |
| NW lag 10h, N(0,1) | 0.175 / 0.138 | 0.275 / 0.212 | 0.177 / 0.135 | 0.215 / 0.180 | 0.280 / 0.237 | 0.080 / 0.052 | 0.393 / 0.310 | 0.225 / 0.175 | 0.040 / 0.037 | 0.068 / 0.062 |
| Andrews AR(1) plug-in, N(0,1) | 0.233 / 0.198 | 0.333 / 0.245 | 0.245 / 0.185 | 0.302 / 0.260 | 0.352 / 0.282 | 0.100 / 0.075 | 0.485 / 0.367 | 0.432 / 0.352 | 0.040 / 0.043 | 0.055 / 0.048 |
| Andrews AR(1) plug-in, >= 2h, N(0,1) | 0.233 / 0.198 | 0.333 / 0.245 | 0.245 / 0.185 | 0.302 / 0.260 | 0.352 / 0.282 | 0.100 / 0.075 | 0.485 / 0.367 | 0.403 / 0.305 | 0.040 / 0.040 | 0.055 / 0.052 |
| Newey-West 1994 automatic lag, N(0,1) | 0.290 / 0.242 | 0.365 / 0.305 | 0.330 / 0.228 | 0.365 / 0.333 | 0.427 / 0.362 | 0.135 / 0.102 | 0.547 / 0.450 | 0.343 / 0.258 | 0.040 / 0.037 | 0.058 / 0.052 |
| block bootstrap, 80 bars, N(0,1) | 0.253 / 0.217 | 0.312 / 0.245 | 0.292 / 0.205 | 0.278 / 0.242 | 0.315 / 0.263 | 0.113 / 0.077 | 0.497 / 0.398 | 0.310 / 0.228 | 0.037 / 0.033 | 0.060 / 0.050 |
| block bootstrap, 0.1 n bars, N(0,1) | 0.092 / 0.068 | 0.102 / 0.090 | 0.122 / 0.095 | 0.168 / 0.168 | 0.290 / 0.260 | 0.077 / 0.068 | 0.228 / 0.165 | 0.133 / 0.130 | 0.060 / 0.065 | 0.098 / 0.083 |
| LLSW NW: S = 1.3 sqrt(n), fixed-b cv | 0.200 / 0.172 | 0.255 / 0.190 | 0.245 / 0.182 | 0.260 / 0.233 | 0.343 / 0.275 | 0.083 / 0.060 | 0.435 / 0.330 | 0.237 / 0.193 | 0.035 / 0.035 | 0.060 / 0.048 |
| EWC, B = 0.4 n^(2/3), t_B | 0.312 / 0.242 | 0.362 / 0.292 | 0.340 / 0.240 | 0.362 / 0.312 | 0.398 / 0.315 | 0.122 / 0.092 | 0.545 / 0.445 | 0.338 / 0.255 | 0.035 / 0.037 | 0.055 / 0.050 |
| fixed-b Bartlett b = 0.1, KV cv | 0.055 / 0.040 | 0.068 / 0.052 | 0.052 / 0.048 | 0.107 / 0.110 | 0.207 / 0.188 | 0.043 / 0.028 | 0.155 / 0.095 | 0.092 / 0.075 | 0.030 / 0.035 | 0.055 / 0.037 |
| fixed-b Bartlett b = 0.2, KV cv | 0.050 / 0.030 | 0.050 / 0.043 | 0.028 / 0.043 | 0.080 / 0.077 | 0.130 / 0.135 | 0.037 / 0.030 | 0.087 / 0.058 | 0.065 / 0.060 | 0.033 / 0.020 | 0.062 / 0.028 |
| fixed-b Bartlett b = 1, KV cv | 0.045 / 0.022 | 0.045 / 0.045 | 0.035 / 0.033 | 0.065 / 0.062 | 0.100 / 0.085 | 0.037 / 0.040 | 0.070 / 0.062 | 0.048 / 0.043 | 0.048 / 0.030 | 0.062 / 0.050 |
| EWC, B = 12, t_B | 0.052 / 0.037 | 0.062 / 0.045 | 0.040 / 0.043 | 0.102 / 0.110 | 0.203 / 0.182 | 0.035 / 0.028 | 0.145 / 0.092 | 0.077 / 0.072 | 0.025 / 0.037 | 0.062 / 0.040 |
| EWC, B = 8, t_B | 0.035 / 0.025 | 0.055 / 0.037 | 0.025 / 0.030 | 0.075 / 0.075 | 0.147 / 0.133 | 0.043 / 0.030 | 0.095 / 0.065 | 0.065 / 0.055 | 0.033 / 0.035 | 0.068 / 0.050 |
| batch means K = 20, t_19 | 0.077 / 0.048 | 0.095 / 0.077 | 0.098 / 0.072 | 0.190 / 0.140 | 0.282 / 0.233 | 0.052 / 0.045 | 0.225 / 0.163 | 0.102 / 0.102 | 0.037 / 0.035 | 0.052 / 0.043 |
| batch means K = 15, t_14 | 0.068 / 0.043 | 0.075 / 0.065 | 0.062 / 0.062 | 0.145 / 0.133 | 0.250 / 0.210 | 0.040 / 0.030 | 0.182 / 0.135 | 0.092 / 0.085 | 0.030 / 0.030 | 0.052 / 0.052 |
| batch means K = 12, t_11 | 0.060 / 0.033 | 0.072 / 0.050 | 0.045 / 0.040 | 0.120 / 0.120 | 0.215 / 0.193 | 0.043 / 0.030 | 0.158 / 0.098 | 0.075 / 0.080 | 0.022 / 0.033 | 0.058 / 0.052 |
| batch means K = 10, t_9 | 0.050 / 0.033 | 0.062 / 0.058 | 0.043 / 0.043 | 0.090 / 0.100 | 0.185 / 0.180 | 0.048 / 0.030 | 0.120 / 0.080 | 0.075 / 0.070 | 0.043 / 0.025 | 0.062 / 0.045 |
| batch means K = 8, t_7 | 0.043 / 0.030 | 0.062 / 0.043 | 0.037 / 0.045 | 0.083 / 0.090 | 0.142 / 0.147 | 0.045 / 0.030 | 0.087 / 0.058 | 0.075 / 0.072 | 0.052 / 0.035 | 0.060 / 0.055 |
| batch means K = 5, t_4 | 0.048 / 0.025 | 0.055 / 0.045 | 0.035 / 0.040 | 0.060 / 0.058 | 0.077 / 0.085 | 0.030 / 0.025 | 0.052 / 0.043 | 0.062 / 0.045 | 0.060 / 0.030 | 0.058 / 0.045 |

## Power (CRPS / NLL; median z in brackets)

| rule | oracle sigma vs constant (criterion 2) | oracle vs constant, n 1500 | trailing RV60 sigma vs constant | noisy oracle (tau 0.55, persistent noise) vs constant |
|---|---|---|---|---|
| NW lag 2h, N(0,1) | 1.000 / 0.995 [7.4 / 6.6] | 0.863 / 0.863 [3.5 / 3.4] | 0.990 / 0.945 [5.2 / 4.2] | 0.145 / 0.010 [-0.9 / -3.0] |
| NW lag 10h, N(0,1) | 1.000 / 0.993 [5.7 / 5.2] | 0.823 / 0.802 [2.9 / 2.8] | 0.963 / 0.900 [3.9 / 3.3] | 0.080 / 0.003 [-0.7 / -2.2] |
| Andrews AR(1) plug-in, N(0,1) | 1.000 / 0.995 [6.4 / 5.7] | 0.848 / 0.825 [3.3 / 3.1] | 0.980 / 0.920 [4.4 / 3.6] | 0.102 / 0.010 [-0.7 / -2.4] |
| Andrews AR(1) plug-in, >= 2h, N(0,1) | 1.000 / 0.995 [6.4 / 5.7] | 0.848 / 0.825 [3.3 / 3.1] | 0.980 / 0.920 [4.4 / 3.6] | 0.102 / 0.010 [-0.7 / -2.4] |
| Newey-West 1994 automatic lag, N(0,1) | 1.000 / 0.995 [6.9 / 6.1] | 0.873 / 0.880 [3.5 / 3.4] | 0.983 / 0.938 [4.7 / 3.9] | 0.125 / 0.010 [-0.8 / -2.7] |
| block bootstrap, 80 bars, N(0,1) | 1.000 / 0.995 [6.4 / 5.8] | 0.825 / 0.815 [3.1 / 3.0] | 0.975 / 0.925 [4.4 / 3.7] | 0.113 / 0.007 [-0.7 / -2.5] |
| block bootstrap, 0.1 n bars, N(0,1) | 0.998 / 0.985 [4.7 / 4.5] | 0.840 / 0.810 [2.9 / 2.9] | 0.917 / 0.860 [3.2 / 2.8] | 0.058 / 0.003 [-0.6 / -1.9] |
| LLSW NW: S = 1.3 sqrt(n), fixed-b cv | 1.000 / 0.995 [5.9 / 5.3] | 0.812 / 0.820 [3.1 / 3.0] | 0.970 / 0.900 [4.1 / 3.4] | 0.087 / 0.003 [-0.7 / -2.3] |
| EWC, B = 0.4 n^(2/3), t_B | 1.000 / 0.995 [6.3 / 5.6] | 0.833 / 0.833 [3.2 / 3.0] | 0.978 / 0.922 [4.5 / 3.7] | 0.122 / 0.010 [-0.8 / -2.6] |
| fixed-b Bartlett b = 0.1, KV cv | 0.995 / 0.963 [4.1 / 3.8] | 0.745 / 0.700 [2.5 / 2.4] | 0.863 / 0.752 [2.8 / 2.4] | 0.040 / 0.003 [-0.5 / -1.6] |
| fixed-b Bartlett b = 0.2, KV cv | 0.973 / 0.932 [3.5 / 3.3] | 0.593 / 0.540 [2.1 / 2.1] | 0.713 / 0.605 [2.4 / 2.1] | 0.020 / 0.003 [-0.4 / -1.4] |
| fixed-b Bartlett b = 1, KV cv | 0.823 / 0.765 [3.0 / 2.8] | 0.425 / 0.400 [1.8 / 1.7] | 0.542 / 0.458 [2.0 / 1.9] | 0.018 / 0.003 [-0.3 / -1.2] |
| EWC, B = 12, t_B | 0.993 / 0.960 [3.3 / 3.2] | 0.728 / 0.693 [2.4 / 2.3] | 0.845 / 0.713 [2.6 / 2.3] | 0.033 / 0.003 [-0.5 / -1.6] |
| EWC, B = 8, t_B | 0.978 / 0.927 [3.0 / 2.9] | 0.635 / 0.583 [2.2 / 2.1] | 0.750 / 0.605 [2.3 / 2.1] | 0.028 / 0.000 [-0.5 / -1.5] |
| batch means K = 20, t_19 | 0.998 / 0.988 [3.9 / 3.7] | 0.790 / 0.785 [2.7 / 2.6] | 0.915 / 0.835 [2.9 / 2.6] | 0.058 / 0.003 [-0.6 / -1.7] |
| batch means K = 15, t_14 | 0.995 / 0.975 [3.6 / 3.4] | 0.757 / 0.748 [2.6 / 2.5] | 0.877 / 0.777 [2.7 / 2.5] | 0.043 / 0.003 [-0.6 / -1.7] |
| batch means K = 12, t_11 | 0.995 / 0.958 [3.3 / 3.2] | 0.730 / 0.698 [2.4 / 2.3] | 0.850 / 0.723 [2.6 / 2.3] | 0.040 / 0.003 [-0.5 / -1.6] |
| batch means K = 10, t_9 | 0.980 / 0.935 [3.1 / 3.0] | 0.680 / 0.660 [2.3 / 2.2] | 0.818 / 0.660 [2.4 / 2.2] | 0.025 / 0.000 [-0.5 / -1.6] |
| batch means K = 8, t_7 | 0.988 / 0.925 [2.9 / 2.8] | 0.645 / 0.603 [2.2 / 2.1] | 0.743 / 0.610 [2.3 / 2.1] | 0.028 / 0.003 [-0.5 / -1.5] |
| batch means K = 5, t_4 | 0.877 / 0.805 [2.5 / 2.4] | 0.407 / 0.388 [1.8 / 1.8] | 0.505 / 0.407 [2.0 / 1.8] | 0.015 / 0.000 [-0.5 / -1.4] |

## The other DM cells

### RMSE / MAE null: two persistent delta forecasts, vol regimes (two-sided size)

| rule | rmse | mae |
|---|---|---|
| today (NW lag 2h) | 0.080 | 0.080 |
| dm_z default (this code) | 0.040 | 0.043 |
| NW lag 2h, N(0,1) | 0.080 | 0.080 |
| NW lag 10h, N(0,1) | 0.065 | 0.062 |
| Andrews AR(1) plug-in, N(0,1) | 0.062 | 0.072 |
| Andrews AR(1) plug-in, >= 2h, N(0,1) | 0.062 | 0.072 |
| Newey-West 1994 automatic lag, N(0,1) | 0.070 | 0.075 |
| block bootstrap, 80 bars, N(0,1) | 0.070 | 0.065 |
| block bootstrap, 0.1 n bars, N(0,1) | 0.075 | 0.095 |
| LLSW NW: S = 1.3 sqrt(n), fixed-b cv | 0.058 | 0.050 |
| EWC, B = 0.4 n^(2/3), t_B | 0.062 | 0.068 |
| fixed-b Bartlett b = 0.1, KV cv | 0.035 | 0.048 |
| fixed-b Bartlett b = 0.2, KV cv | 0.033 | 0.045 |
| fixed-b Bartlett b = 1, KV cv | 0.035 | 0.050 |
| EWC, B = 12, t_B | 0.045 | 0.060 |
| EWC, B = 8, t_B | 0.033 | 0.050 |
| batch means K = 20, t_19 | 0.033 | 0.052 |
| batch means K = 15, t_14 | 0.050 | 0.050 |
| batch means K = 12, t_11 | 0.045 | 0.062 |
| batch means K = 10, t_9 | 0.040 | 0.043 |
| batch means K = 8, t_7 | 0.033 | 0.037 |
| batch means K = 5, t_4 | 0.037 | 0.048 |

### RMSE / MAE power: a weak delta edge, constant vol (independent errors) (power, z >= 1.96)

| rule | rmse | mae |
|---|---|---|
| today (NW lag 2h) | 0.802 | 0.593 |
| dm_z default (this code) | 0.685 | 0.485 |
| NW lag 2h, N(0,1) | 0.802 | 0.593 |
| NW lag 10h, N(0,1) | 0.795 | 0.593 |
| Andrews AR(1) plug-in, N(0,1) | 0.792 | 0.588 |
| Andrews AR(1) plug-in, >= 2h, N(0,1) | 0.802 | 0.593 |
| Newey-West 1994 automatic lag, N(0,1) | 0.800 | 0.595 |
| block bootstrap, 80 bars, N(0,1) | 0.805 | 0.585 |
| block bootstrap, 0.1 n bars, N(0,1) | 0.823 | 0.642 |
| LLSW NW: S = 1.3 sqrt(n), fixed-b cv | 0.787 | 0.573 |
| EWC, B = 0.4 n^(2/3), t_B | 0.802 | 0.583 |
| fixed-b Bartlett b = 0.1, KV cv | 0.720 | 0.512 |
| fixed-b Bartlett b = 0.2, KV cv | 0.685 | 0.477 |
| fixed-b Bartlett b = 1, KV cv | 0.565 | 0.365 |
| EWC, B = 12, t_B | 0.718 | 0.502 |
| EWC, B = 8, t_B | 0.677 | 0.495 |
| batch means K = 20, t_19 | 0.743 | 0.550 |
| batch means K = 15, t_14 | 0.730 | 0.522 |
| batch means K = 12, t_11 | 0.713 | 0.500 |
| batch means K = 10, t_9 | 0.688 | 0.492 |
| batch means K = 8, t_7 | 0.650 | 0.472 |
| batch means K = 5, t_4 | 0.530 | 0.367 |

### RMSE / MAE power: the same weak delta edge, vol regimes (power, z >= 1.96)

| rule | rmse | mae |
|---|---|---|
| today (NW lag 2h) | 0.865 | 0.613 |
| dm_z default (this code) | 0.738 | 0.507 |
| NW lag 2h, N(0,1) | 0.865 | 0.613 |
| NW lag 10h, N(0,1) | 0.860 | 0.623 |
| Andrews AR(1) plug-in, N(0,1) | 0.873 | 0.608 |
| Andrews AR(1) plug-in, >= 2h, N(0,1) | 0.865 | 0.613 |
| Newey-West 1994 automatic lag, N(0,1) | 0.873 | 0.608 |
| block bootstrap, 80 bars, N(0,1) | 0.868 | 0.608 |
| block bootstrap, 0.1 n bars, N(0,1) | 0.860 | 0.642 |
| LLSW NW: S = 1.3 sqrt(n), fixed-b cv | 0.860 | 0.600 |
| EWC, B = 0.4 n^(2/3), t_B | 0.863 | 0.588 |
| fixed-b Bartlett b = 0.1, KV cv | 0.772 | 0.542 |
| fixed-b Bartlett b = 0.2, KV cv | 0.657 | 0.477 |
| fixed-b Bartlett b = 1, KV cv | 0.477 | 0.405 |
| EWC, B = 12, t_B | 0.772 | 0.530 |
| EWC, B = 8, t_B | 0.693 | 0.497 |
| batch means K = 20, t_19 | 0.818 | 0.565 |
| batch means K = 15, t_14 | 0.795 | 0.537 |
| batch means K = 12, t_11 | 0.762 | 0.540 |
| batch means K = 10, t_9 | 0.740 | 0.510 |
| batch means K = 8, t_7 | 0.665 | 0.487 |
| batch means K = 5, t_4 | 0.438 | 0.383 |

### Brier / accuracy null: two persistent P(up), deadband NaN (two-sided size)

| rule | brier | acc |
|---|---|---|
| today (NW lag 2h) | 0.095 | 0.072 |
| dm_z default (this code) | 0.048 | 0.040 |


Wall time 161.9 s.
