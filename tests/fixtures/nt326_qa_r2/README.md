# qa-deep's three false blocks of NT-326 round 2

The measurement files of three fresh healthy draws from qa-deep's re-QA of NT-326 repair round 2. The originals are in
`D:/Разобрать/nt/nt_qa/nt326_r2/fresh/measurements/` and the judgement in its `fresh_judge.log`. They were measured
by `scripts/calibrate_preflight.py --one`, the census's full measurement: spec 3, 128 windows, calibrated weights. On
the code of the v4 thresholds file, the share bounds alone blocked each of them.

| file | configuration | N | census seed k | share above its upper bound |
|---|---|---|---|---|
| `micro_pnl_e1__db26_N3_k71.json` | `configs/scenarios/micro_pnl_e1.yaml` db26 | 3 | 71 | inter_reg / head: 1.02e-4 against 5.27e-5 |
| `micro_pnl_e1__db26_N3_k72.json` | the same | 3 | 72 | inter_reg / head: 7.8e-5 against 5.27e-5 |
| `funnel_attrib__hyg_noLET_N4_k72.json` | `configs/scenarios/funnel_night_v1_attrib.yaml` hyg_noLET, a fourth horizon at 1.5 x the last | 4 | 72 | trend / trunk 0.129 against 0.106; trend / indicator 0.145 against 0.114 |

`tests/test_preflight_maths.py::test_qa_deeps_false_blocks_of_round_2_now_pass_with_warnings` judges them again. Under
NT-326's fallback the share bounds are advisory, so each finding is a warning and none blocks.
`test_one_of_qa_deeps_false_block_draws_measured_again_gives_its_record_and_a_warning` (slow) measures db26 at k = 71
again and finds the same share. The configurations in the scenario files equal qa-deep's configuration files value for
value.
