# NT-326 calibration table, thresholds v2

42 configurations x 5 draws (seeds [20251202, 20259121, 20267040, 20274959, 20282878]): 210 measured, 0 could not run.

| check | worst value over all draws | threshold | margin |
|---|---|---|---|
| loss at init, relative error | 1.16e-06 | 0.001 | x859 |
| loss at init, absolute error | 2.4e-06 | 2.4e-05 | x10 |
| direction BCE vs ln 2 (a note) | 1.3590 | 0.25 | x0.184 |
| units, relative change | 1.9e-07 | 0.001 | x5.27e+03 |
| overfit reduction (K=10, smallest) | 0.2368 | 0.11 | x2.15 |
| indicator channels with std < 1e-06 (most) | 0 | 0 | - |
| indicator channel std (smallest) | 0.0179 | 0.00178 | x10 |

Group share of the whole loss's gradient norm (smallest, largest, bounds):

- head: 0.001015, 0.308, [0.000101, 0.463]
- indicator: 0.05704, 0.8054, [0.0057, 1.0]
- trunk: 0.1363, 0.922, [0.0136, 1.0]

| term | group | draws checked | smallest norm | floor | smallest margin | smallest share | largest share | share bounds |
|---|---|---|---|---|---|---|---|---|
| casimir | head | 130 | 0.00112 | 1.11e-06 | x1.01e+03 | 0.000119 | 0.00706 | [3.96e-05, 0.0106] |
| casimir | indicator | 126 | 0.00487 | 4.86e-06 | x1e+03 | 1.48e-05 | 0.00767 | [4.93e-06, 0.0115] |
| casimir | trunk | 130 | 0.0119 | 1.18e-05 | x1.01e+03 | 9.74e-05 | 0.00463 | [3.24e-05, 0.00695] |
| coherence | head | 210 | 0.21 | 0.000209 | x1e+03 | 0.0112 | 0.132 | [0.00372, 0.198] |
| coherence | indicator | 205 | 0.293 | 0.000293 | x1e+03 | 0.00297 | 0.257 | [0.000989, 0.386] |
| coherence | trunk | 210 | 3.38 | 0.00337 | x1e+03 | 0.00219 | 0.16 | [0.000729, 0.24] |
| crps | head | 210 | 0.252 | 0.000252 | x1e+03 | 0.0361 | 0.219 | [0.012, 0.329] |
| crps | indicator | 205 | 0.703 | 0.000702 | x1e+03 | 0.0244 | 0.289 | [0.00811, 0.434] |
| crps | trunk | 210 | 4.17 | 0.00416 | x1e+03 | 0.0226 | 0.277 | [0.00753, 0.416] |
| dir | head | 210 | 0.201 | 0.0002 | x1e+03 | 0.00959 | 0.406 | [0.00319, 0.609] |
| dir | indicator | 75 | 8.09 | 0.00808 | x1e+03 | 0.00868 | 0.426 | [0.00289, 0.639] |
| dir | trunk | 75 | 6.59 | 0.00659 | x1e+03 | 0.0117 | 0.441 | [0.00389, 0.663] |
| hd | head | 210 | 0.0503 | 5.03e-05 | x1e+03 | 0.000614 | 0.105 | [0.000204, 0.159] |
| hd | indicator | 205 | 0.174 | 0.000173 | x1e+03 | 0.00138 | 0.226 | [0.000459, 0.34] |
| hd | trunk | 210 | 0.174 | 0.000173 | x1.01e+03 | 0.00143 | 0.129 | [0.000477, 0.194] |
| inter_reg | head | 205 | 2.86e-05 | 2.86e-08 | x1e+03 | 1.28e-07 | 1.07e-05 | [4.25e-08, 1.61e-05] |
| nll | head | 210 | 1.5 | 0.0015 | x1e+03 | 0.226 | 0.888 | [0.0754, 1.0] |
| nll | indicator | 205 | 3.63 | 0.00362 | x1e+03 | 0.132 | 0.78 | [0.0441, 1.0] |
| nll | trunk | 210 | 21.7 | 0.0217 | x1e+03 | 0.13 | 0.772 | [0.0431, 1.0] |
| point | head | 210 | 0.565 | 0.000564 | x1e+03 | 0.036 | 0.327 | [0.0119, 0.491] |
| point | indicator | 205 | 0.856 | 0.000855 | x1e+03 | 0.0222 | 0.601 | [0.0074, 0.902] |
| point | trunk | 210 | 5.66 | 0.00566 | x1e+03 | 0.0152 | 0.564 | [0.00505, 0.847] |
| soft_ece | head | 20 | 0.176 | 0.000175 | x1e+03 | 0.011 | 0.31 | [0.00368, 0.465] |
| soft_ece | indicator | 10 | 9.1 | 0.0091 | x1e+03 | 0.00475 | 0.569 | [0.00158, 0.855] |
| soft_ece | trunk | 10 | 14.9 | 0.0149 | x1e+03 | 0.0175 | 0.612 | [0.00582, 0.918] |
| t_perp | head | 210 | 0.0703 | 7.03e-05 | x1e+03 | 0.012 | 0.0795 | [0.004, 0.12] |
| t_perp | indicator | 205 | 0.105 | 0.000104 | x1.01e+03 | 0.00437 | 0.391 | [0.00145, 0.587] |
| t_perp | trunk | 210 | 0.739 | 0.000738 | x1e+03 | 0.00519 | 0.316 | [0.00173, 0.475] |
| trend | head | 85 | 0.0526 | 5.25e-05 | x1e+03 | 0.00386 | 0.0257 | [0.00128, 0.0386] |
| trend | indicator | 85 | 1.12 | 0.00111 | x1.01e+03 | 0.00241 | 0.0523 | [0.000802, 0.0786] |
| trend | trunk | 85 | 1.47 | 0.00147 | x1e+03 | 0.00268 | 0.0427 | [0.000894, 0.0641] |
| vac_overflow | indicator | 205 | 0.00542 | 5.42e-06 | x1e+03 | 0.000111 | 0.0101 | [3.68e-05, 0.0152] |
| vac_overflow | trunk | 210 | 0.103 | 0.000103 | x1e+03 | 0.000113 | 0.00927 | [3.78e-05, 0.014] |
| vol | head | 10 | 0.0512 | 5.12e-05 | x1e+03 | 0.00336 | 0.00917 | [0.00112, 0.0138] |
| vol | indicator | 10 | 2.2 | 0.0022 | x1e+03 | 0.00254 | 0.0248 | [0.000846, 0.0372] |
| vol | trunk | 10 | 2.25 | 0.00224 | x1e+03 | 0.00124 | 0.0184 | [0.000414, 0.0277] |

Checked pairs with an exactly zero gradient in a healthy draw (findings; no floor for them): none

Exempt (differentiable part exactly 0), draws per term: {"trend": 125, "dir_align": 210, "soft_ece": 190, "vol": 200, "ife": 210, "vac": 210, "pnl": 210, "casimir": 80, "inter_reg": 5}

Declared zero, draws per (term, group): {"dir:indicator": 130, "dir:trunk": 135, "inter_reg:indicator": 200, "inter_reg:trunk": 205, "soft_ece:indicator": 10, "soft_ece:trunk": 10, "vac_overflow:head": 210}

Families: {"context": {"smallest": 0.1130271926522255, "floor": 0.000113, "draws": 120}, "skip": {"smallest": 0.03086051717400551, "floor": 3.08e-05, "draws": 205}}

Failed to run:


Hinge terms (active weight) at initialisation and after the 10-step overfit, all draws (train_step's forward):

| term | active draws | 0 at init | non-zero after | 0 at init and non-zero after | value changed |
|---|---|---|---|---|---|
| casimir_val | 210 | 80 | 204 | 74 | 204 |
| ife_val | 210 | 210 | 0 | 0 | 0 |
| coherence_penalty_val | 210 | 0 | 210 | 0 | 210 |
| vac_overflow_val | 210 | 0 | 210 | 0 | 210 |

Configurations whose direction BCE at initialisation is more than 0.25 from ln 2 in at least one draw (18 of 42; a note, never a block):

- run:experiments/nt074_gpu_check/baseline/20261001T060645Z-d71e3b4-3afcfb38-base_r1
- run:experiments/nt074_gpu_check/seeded_layers/20261001T061145Z-d71e3b4-6f0834ac-seeded_r1
- run:experiments/nt114_gpu_check/runs/20261006T061501Z-f9b60eb-995467d5-det_gru_r1
- run:experiments/nt114_gpu_check/runs/20261006T062222Z-f9b60eb-b8e98292-det_cudnn_ref
- run:experiments/nt323_speed/20261202T124028Z-55554c6f-28c04e42-OLD_r1
- run:impl_logs/nt-328/round1/tiny_live_run
- run:scenarios/acc_recheck_binance/20261127T180515Z-1cb46ac2-e09e069e-control__f-10__s0-d698d1
- run:scenarios/acc_recheck_h2/20261127T213836Z-e3f02624-dd977eac-var_context__f-10__s0-125511
- run:scenarios/capacity_v1/20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0
- run:scenarios/capacity_v1/20261006T083939Z-61014d0-79ae6ea2-gru_small__f-96__s0
- run:scenarios/capacity_v1/20261006T094854Z-61014d0-e76a3912-linear_indicators__f-96__s0
- scenarios/acc_recheck_h1.yaml:chan_norm
- scenarios/acc_recheck_h1.yaml:no_skip
- scenarios/capacity_v1.yaml:control
- scenarios/capacity_v1.yaml:gru_small
- scenarios/capacity_v1.yaml:linear_indicators
- scenarios/micro_l2.yaml:focal
- scenarios/micro_pnl_e1.yaml:db26

Replay of all 210 draws against the derived thresholds: 0 violations, notes {"direction_prior": 123}.
