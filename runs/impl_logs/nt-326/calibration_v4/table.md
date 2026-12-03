# NT-326 calibration table, thresholds v4

45 configurations x 5 draws (seeds [20251202, 20259121, 20267040, 20274959, 20282878]): 225 measured, 0 could not run.

| check | worst value over all draws | threshold | margin |
|---|---|---|---|
| loss at init, relative error | 5.58e-06 | 0.001 | x179 |
| loss at init, absolute error | 2.08e-06 | 2.08e-05 | x10 |
| direction BCE vs ln 2 (a note) | 0.8432 | 0.25 | x0.296 |
| units, relative change | 1.65e-07 | 0.001 | x6.07e+03 |
| overfit reduction (K=10, smallest) | 0.2216 | 0.11 | x2.01 |
| indicator channels with std < 1e-06 (most) | 0 | 0 | - |
| indicator channel std (smallest) | 0.0273 | 0.00272 | x10 |

Group share of the whole loss's gradient norm (smallest, largest, bounds):

- head: 0.001528, 0.412, [7.63e-05, 1.0]
- indicator: 0.04266, 0.7953, [0.00213, 1.0]
- trunk: 0.1648, 0.8789, [0.00823, 1.0]

| term | group | draws checked | smallest norm | floor | smallest margin | smallest share | largest share | share bounds |
|---|---|---|---|---|---|---|---|---|
| casimir | head | 213 | 0.000117 | 1.16e-07 | x1e+03 | 1.78e-05 | 0.0198 | [0.0, 0.0992] |
| casimir | indicator | 208 | 0.00056 | 5.59e-07 | x1e+03 | 7.1e-06 | 0.0325 | [0.0, 0.163] |
| casimir | trunk | 213 | 0.00179 | 1.79e-06 | x1e+03 | 1.96e-05 | 0.0106 | [0.0, 0.0529] |
| coherence | head | 225 | 0.121 | 0.00012 | x1.01e+03 | 0.0126 | 0.254 | [0.000628, 0.762] |
| coherence | indicator | 220 | 0.0815 | 8.14e-05 | x1e+03 | 0.00404 | 0.274 | [0.000201, 0.822] |
| coherence | trunk | 225 | 1.42 | 0.00142 | x1e+03 | 0.00456 | 0.276 | [0.000228, 0.829] |
| crps | head | 225 | 0.193 | 0.000192 | x1e+03 | 0.0573 | 0.285 | [0.00286, 0.571] |
| crps | indicator | 220 | 0.254 | 0.000254 | x1e+03 | 0.0535 | 0.369 | [0.00267, 0.739] |
| crps | trunk | 225 | 1.69 | 0.00168 | x1.01e+03 | 0.0429 | 0.344 | [0.00214, 0.688] |
| dir | head | 225 | 0.0827 | 8.27e-05 | x1e+03 | 0.0158 | 0.229 | [0.000788, 0.459] |
| dir | indicator | 75 | 5.14 | 0.00514 | x1e+03 | 0.0258 | 0.29 | [0.00129, 0.58] |
| dir | trunk | 75 | 3.35 | 0.00334 | x1e+03 | 0.027 | 0.328 | [0.00134, 0.656] |
| hd | head | 225 | 0.016 | 1.59e-05 | x1e+03 | 0.000546 | 0.0527 | [2.73e-05, 0.264] |
| hd | indicator | 220 | 0.0428 | 4.27e-05 | x1e+03 | 0.00198 | 0.269 | [9.88e-05, 1.0] |
| hd | trunk | 225 | 0.419 | 0.000419 | x1e+03 | 0.00437 | 0.166 | [0.000218, 0.828] |
| inter_reg | head | 220 | 2.27e-05 | 2.27e-08 | x1e+03 | 2.99e-07 | 2.63e-05 | [1.49e-08, 5.27e-05] |
| nll | head | 225 | 0.366 | 0.000365 | x1e+03 | 0.0942 | 0.538 | [0.0047, 1.0] |
| nll | indicator | 220 | 0.431 | 0.000431 | x1e+03 | 0.0479 | 0.688 | [0.00239, 1.0] |
| nll | trunk | 225 | 3.85 | 0.00384 | x1e+03 | 0.0646 | 0.642 | [0.00323, 1.0] |
| point | head | 225 | 0.524 | 0.000523 | x1e+03 | 0.147 | 0.324 | [0.00736, 0.649] |
| point | indicator | 220 | 0.501 | 0.000501 | x1e+03 | 0.0884 | 0.641 | [0.00441, 1.0] |
| point | trunk | 225 | 6.09 | 0.00608 | x1e+03 | 0.0568 | 0.49 | [0.00284, 0.981] |
| soft_ece | head | 20 | 0.857 | 0.000857 | x1e+03 | 0.11 | 0.335 | [0.00549, 0.671] |
| soft_ece | indicator | 10 | 75.7 | 0.0757 | x1e+03 | 0.134 | 0.695 | [0.00671, 1.0] |
| soft_ece | trunk | 10 | 35.4 | 0.0354 | x1e+03 | 0.173 | 0.721 | [0.00863, 1.0] |
| t_perp | head | 225 | 0.0934 | 9.34e-05 | x1e+03 | 0.0246 | 0.0886 | [0.00123, 0.266] |
| t_perp | indicator | 220 | 0.039 | 3.9e-05 | x1e+03 | 0.00446 | 0.221 | [0.000222, 0.664] |
| t_perp | trunk | 225 | 0.571 | 0.000571 | x1e+03 | 0.00536 | 0.154 | [0.000267, 0.463] |
| trend | head | 85 | 0.0454 | 4.54e-05 | x1e+03 | 0.00863 | 0.035 | [0.000431, 0.0701] |
| trend | indicator | 85 | 0.996 | 0.000995 | x1e+03 | 0.00241 | 0.057 | [0.00012, 0.114] |
| trend | trunk | 85 | 0.618 | 0.000618 | x1e+03 | 0.00389 | 0.0525 | [0.000194, 0.106] |
| vac_overflow | indicator | 220 | 0.0083 | 8.3e-06 | x1e+03 | 1.8e-05 | 0.0153 | [0.0, 0.0764] |
| vac_overflow | trunk | 225 | 0.0656 | 6.55e-05 | x1e+03 | 0.000186 | 0.00914 | [0.0, 0.0458] |
| vol | head | 225 | 0.00468 | 4.67e-06 | x1e+03 | 0.00027 | 0.113 | [1.34e-05, 1.0] |
| vol | indicator | 220 | 0.00433 | 4.33e-06 | x1e+03 | 0.000258 | 0.275 | [1.28e-05, 1.0] |
| vol | trunk | 225 | 0.0362 | 3.62e-05 | x1e+03 | 0.000505 | 0.227 | [2.52e-05, 1.0] |

Checked pairs with an exactly zero gradient in a healthy draw (findings; no floor for them): none

Hinges (no lower share bound; upper bound and floor apply): casimir, ife, vac, vac_overflow

Margin selection (draws blocked by the held-out replays at each grid margin; chosen = one step above the smallest with none): {"grid": [1.5, 2.0, 3.0, 5.0, 10.0, 20.0], "share_upper": {"chosen": {"casimir": 5.0, "coherence": 3.0, "crps": 2.0, "dir": 2.0, "hd": 5.0, "inter_reg": 2.0, "nll": 2.0, "point": 2.0, "soft_ece": 2.0, "t_perp": 3.0, "trend": 2.0, "vac_overflow": 5.0, "vol": 20.0}, "blocked": {"casimir": {"1.5": 2, "2.0": 1, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "coherence": {"1.5": 1, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "crps": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "dir": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "hd": {"1.5": 7, "2.0": 6, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "inter_reg": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "nll": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "point": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "soft_ece": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "t_perp": {"1.5": 2, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "trend": {"1.5": 0, "2.0": 0, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "vac_overflow": {"1.5": 2, "2.0": 1, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}, "vol": {"1.5": 5, "2.0": 5, "3.0": 5, "5.0": 1, "10.0": 1, "20.0": 1}}}, "share_upper_one_for_all_terms": {"chosen": 20.0, "blocked": {"1.5": 18, "2.0": 12, "3.0": 5, "5.0": 1, "10.0": 1, "20.0": 1}}, "share_lower": {"chosen": 20.0, "blocked": {"1.5": 13, "2.0": 8, "3.0": 5, "5.0": 1, "10.0": 0, "20.0": 0}}, "group_upper": {"chosen": 5.0, "blocked": {"1.5": 2, "2.0": 1, "3.0": 0, "5.0": 0, "10.0": 0, "20.0": 0}}, "group_lower": {"chosen": 20.0, "blocked": {"1.5": 6, "2.0": 5, "3.0": 4, "5.0": 4, "10.0": 0, "20.0": 0}}}

Exempt (differentiable part exactly 0), draws per term: {"trend": 140, "dir_align": 225, "soft_ece": 205, "ife": 225, "vac": 225, "pnl": 225, "inter_reg": 5, "casimir": 12}

Declared zero, draws per (term, group): {"dir:indicator": 145, "dir:trunk": 150, "inter_reg:indicator": 215, "inter_reg:trunk": 220, "soft_ece:indicator": 10, "soft_ece:trunk": 10, "vac_overflow:head": 225}

Families: {"context": {"smallest": 0.0160174909979105, "floor": 1.6e-05, "draws": 135}, "skip": {"smallest": 5.553314622375183e-05, "floor": 5.55e-08, "draws": 220}}

Failed to run:


Hinge terms (active weight) at initialisation and after the 10-step overfit, all draws (train_step's forward):

| term | active draws | 0 at init | non-zero after | 0 at init and non-zero after | value changed |
|---|---|---|---|---|---|
| casimir_val | 225 | 12 | 223 | 10 | 223 |
| ife_val | 225 | 225 | 0 | 0 | 0 |
| coherence_penalty_val | 225 | 0 | 225 | 0 | 225 |
| vac_overflow_val | 225 | 0 | 225 | 0 | 225 |

Configurations whose direction BCE at initialisation is more than 0.25 from ln 2 in at least one draw (16 of 45; a note, never a block):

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

Replay of all 225 draws against the derived thresholds: 0 violations, notes {"direction_prior": 136}.
