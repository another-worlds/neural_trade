# NT-326 calibration table

42 configurations measured, 0 could not run.

| check | worst value over the set | threshold | margin |
|---|---|---|---|
| loss at init, relative error | 6.87e-07 | 0.001 | x1.46e+03 |
| loss at init, absolute error | 1.04e-06 | 1.04e-05 | x10 |
| direction BCE vs ln 2 | 1.1619 | 0.25 | x0.215 |
| units, relative change | 1.58e-07 | 0.001 | x6.32e+03 |
| overfit reduction (K=10) | 0.1395 (smallest) | 0.06 | x2.33 |

Group share of the whole loss's gradient norm (smallest, largest, bounds): {"head": [0.01720440134024604, 0.143239856658333, [0.00172, 0.215]], "indicator": [0.16302842942700477, 0.5852533030552135, [0.0163, 0.878]], "trunk": [0.28921435180009675, 0.9102002450798652, [0.0289, 1.0]]}

| term | group | smallest norm | floor | smallest share | largest share | share bounds |
|---|---|---|---|---|---|---|
| crps | head | 0.229 | 0.000229 | 0.0354 | 0.184 | [0.0118, 0.276] |
| crps | indicator | 1.64 | 0.00164 | 0.0215 | 0.213 | [0.00716, 0.32] |
| crps | trunk | 3.58 | 0.00358 | 0.0621 | 0.21 | [0.0207, 0.315] |
| dir | head | 0.248 | 0.000248 | 0.027 | 0.26 | [0.00899, 0.39] |
| dir | indicator | 8.9 | 0.0089 | 0.105 | 0.246 | [0.035, 0.37] |
| dir | trunk | 10.4 | 0.0104 | 0.106 | 0.197 | [0.0352, 0.295] |
| hd | head | 0.0623 | 6.23e-05 | 0.00383 | 0.126 | [0.00128, 0.188] |
| hd | indicator | 0.164 | 0.000164 | 0.00521 | 0.149 | [0.00174, 0.223] |
| hd | trunk | 1.5 | 0.0015 | 0.00916 | 0.0754 | [0.00305, 0.113] |
| nll | head | 1.59 | 0.00159 | 0.252 | 0.69 | [0.084, 1.0] |
| nll | indicator | 12.9 | 0.0129 | 0.141 | 0.836 | [0.047, 1.0] |
| nll | trunk | 25.5 | 0.0255 | 0.288 | 0.753 | [0.0959, 1.0] |
| point | head | 0.784 | 0.000784 | 0.0766 | 0.212 | [0.0255, 0.318] |
| point | indicator | 2.27 | 0.00227 | 0.0347 | 0.266 | [0.0116, 0.399] |
| point | trunk | 6.65 | 0.00665 | 0.0363 | 0.264 | [0.0121, 0.395] |
| soft_ece | head | 0.188 | 0.000188 | 0.0189 | 0.238 | [0.0, 1.0] |
| soft_ece | indicator | 40.1 | 0.0401 | 0.165 | 0.165 | [0.0, 1.0] |
| soft_ece | trunk | 42.7 | 0.0427 | 0.185 | 0.185 | [0.0, 1.0] |
| t_perp | head | 0.104 | 0.000104 | 0.0115 | 0.0552 | [0.00384, 0.0829] |
| t_perp | indicator | 0.109 | 0.000109 | 0.00347 | 0.0584 | [0.00116, 0.0877] |
| t_perp | trunk | 0.76 | 0.00076 | 0.00758 | 0.0367 | [0.00253, 0.055] |
| trend | head | 0.0452 | 4.52e-05 | 0.00756 | 0.0235 | [0.00252, 0.0352] |
| trend | indicator | 0.906 | 0.000906 | 0.00665 | 0.0565 | [0.00222, 0.0848] |
| trend | trunk | 1.4 | 0.0014 | 0.0138 | 0.0493 | [0.00462, 0.0739] |
| vol | head | 0.051 | 5.1e-05 | 0.00502 | 0.00502 | [0.0, 1.0] |
| vol | indicator | 1.84 | 0.00184 | 0.00756 | 0.00756 | [0.0, 1.0] |
| vol | trunk | 3.51 | 0.00351 | 0.0152 | 0.0152 | [0.0, 1.0] |

Exact zeros (term, group): {"inter_reg:indicator": 40, "inter_reg:trunk": 41, "vac_overflow:head": 42, "vac_overflow:indicator": 41, "vac_overflow:trunk": 42}

Families: {"skip": {"smallest": 0.04548006132245064, "floor": 4.55e-05}, "context": {"smallest": 0.1136234849691391, "floor": 0.000114}}

Failed to run:


Hinge terms (active weight) at initialisation and after the 10-step overfit:

| term | active configs | 0 at init | non-zero after | 0 at init and non-zero after | value changed |
|---|---|---|---|---|---|
| casimir_val | 42 | 9 | 42 | 9 | 42 |
| ife_val | 42 | 42 | 0 | 0 | 0 |
| coherence_penalty_val | 42 | 0 | 42 | 0 | 42 |
| vac_overflow_val | 42 | 0 | 42 | 0 | 42 |

Configurations whose direction BCE at initialisation is more than 0.25 from ln 2 (16 of 42; a note, never a block):

- run:experiments/nt074_gpu_check/baseline/20261001T060645Z-d71e3b4-3afcfb38-base_r1
- run:experiments/nt074_gpu_check/seeded_layers/20261001T061145Z-d71e3b4-6f0834ac-seeded_r1
- run:experiments/nt114_gpu_check/runs/20261006T061501Z-f9b60eb-995467d5-det_gru_r1
- run:experiments/nt114_gpu_check/runs/20261006T062222Z-f9b60eb-b8e98292-det_cudnn_ref
- run:experiments/nt323_speed/20261202T124028Z-55554c6f-28c04e42-OLD_r1
- run:scenarios/acc_recheck_binance/20261127T180515Z-1cb46ac2-e09e069e-control__f-10__s0-d698d1
- run:scenarios/acc_recheck_h2/20261127T213836Z-e3f02624-dd977eac-var_context__f-10__s0-125511
- run:scenarios/capacity_v1/20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0
- run:scenarios/capacity_v1/20261006T083939Z-61014d0-79ae6ea2-gru_small__f-96__s0
- run:scenarios/capacity_v1/20261006T094854Z-61014d0-e76a3912-linear_indicators__f-96__s0
- scenarios/acc_recheck_h1.yaml:chan_norm
- scenarios/capacity_v1.yaml:control
- scenarios/capacity_v1.yaml:gru_small
- scenarios/capacity_v1.yaml:linear_indicators
- scenarios/micro_l2.yaml:focal
- scenarios/micro_pnl_e1.yaml:db26
