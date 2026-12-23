### T0. The rule as the screen applies it against the clip that training applies (judged steps = epoch 2)

A row fails when its share is above 0.5. "Combined" is the screen's rule (the norm of both groups at or above 20); "per group" judges each group's own share of steps above 20 (the steps `tf.clip_by_global_norm` rescales); "either group" the share of steps on which at least one group was rescaled.

| device | calibrate | overrides | trials | LR values | batch values | rows that failed the clip rule | would fail: combined / per group / either group | judged steps | combined >= 20 | a group > 20 | max relative gap, combined vs sqrt(main^2 + indicator^2) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 2 | 0.0001 | 64, 256 | 0 | 0 / 0 / 0 | 8 | 1 | 0 | 1.8e-07 |
| CPU | False | - | 8 | 0.0001 | 64, 256 | 7 | 7 / 4 / 4 | 32 | 24 | 17 | 5.5e-07 |
| CPU | False | - | 8 | 0.001 | 64, 256 | 0 | 0 / 0 / 0 | 32 | 2 | 2 | 5.5e-07 |
| CPU | True | - | 8 | 0.0001 | 64, 256 | 0 | 0 / 0 / 0 | 32 | 4 | 3 | 1.0e-06 |
| CPU | True | - | 2 | 0.001 | 64, 256 | 0 | 0 / 0 / 0 | 8 | 0 | 0 | 5.2e-07 |
| GPU | False | - | 2 | 0.0001 | 64, 256 | 2 | 2 / 1 / 1 | 8 | 8 | 4 | 3.9e-07 |
| GPU | False | - | 1 | 0.001 | 64 | 0 | 0 / 0 / 0 | 6 | 1 | 0 | 4.9e-07 |

### T1. Per trial: the screen's share against the per-group shares (judged steps = epoch 2)

| source | trial | LR | batch | slice | seed | calibrate | row `clipped_share` | combined >= 20 | main > 20 | indicator > 20 | median norm combined / main / indicator | first step combined / main / indicator | row passed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 1.00 | 6/6 | 1/6 | 1/6 | 23.4 / 18.7 / 12.7 | 48.3 / 47.5 / 8.9 | False |
| gpu_cal_false | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 1.00 | 2/2 | 2/2 | 0/2 | 32.1 / 29.9 / 11.7 | 70.3 / 59.6 / 37.2 | False |
| gpu_cal_false | 8 | 0.001 | 64 | 2025-10-20 | 0 | False | 0.17 | 1/6 | 0/6 | 0/6 | 10.1 / 9.3 / 2.6 | 48.3 / 47.5 / 8.9 | True |
| cpu_cal_false | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 0.83 | 5/6 | 1/6 | 0/6 | 21.6 / 18.4 / 10.6 | 48.2 / 47.4 / 8.7 | False |
| cpu_cal_false_rest_a | 1 | 0.0001 | 64 | 2025-10-20 | 1 | False | 0.67 | 4/6 | 3/6 | 0/6 | 22.5 / 20.6 / 6.5 | 58.5 / 49.2 / 31.6 | False |
| cpu_cal_false_rest_a | 2 | 0.0001 | 64 | 2025-10-28 | 0 | False | 0.67 | 4/6 | 2/6 | 0/6 | 21.1 / 18.3 / 5.3 | 36.1 / 35.4 / 7.1 | False |
| cpu_cal_false_rest_a | 3 | 0.0001 | 64 | 2025-10-28 | 1 | False | 0.67 | 4/6 | 4/6 | 0/6 | 22.1 / 21.1 / 3.7 | 39.1 / 38.2 / 8.6 | False |
| cpu_cal_false | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 1.00 | 2/2 | 2/2 | 1/2 | 45.6 / 33.5 / 29.0 | 65.1 / 59.5 / 26.5 | False |
| cpu_cal_false_rest_a | 5 | 0.0001 | 256 | 2025-10-20 | 1 | False | 1.00 | 2/2 | 2/2 | 0/2 | 26.1 / 25.8 / 3.7 | 40.2 / 37.3 / 14.9 | False |
| cpu_cal_false_rest_a | 6 | 0.0001 | 256 | 2025-10-28 | 0 | False | 0.50 | 1/2 | 1/2 | 1/2 | 64.0 / 19.9 / 55.3 | 30.0 / 29.6 / 4.7 | True |
| cpu_cal_false_rest_a | 7 | 0.0001 | 256 | 2025-10-28 | 1 | False | 1.00 | 2/2 | 2/2 | 1/2 | 45.7 / 26.7 / 31.8 | 36.1 / 35.6 / 6.4 | False |
| cpu_cal_false | 8 | 0.001 | 64 | 2025-10-20 | 0 | False | 0.00 | 0/6 | 0/6 | 0/6 | 10.2 / 9.3 / 2.7 | 48.2 / 47.4 / 8.7 | True |
| cpu_cal_false_rest_b | 9 | 0.001 | 64 | 2025-10-20 | 1 | False | 0.17 | 1/6 | 0/6 | 1/6 | 12.2 / 12.0 / 1.2 | 58.5 / 49.2 / 31.6 | True |
| cpu_cal_false_rest_b | 10 | 0.001 | 64 | 2025-10-28 | 0 | False | 0.00 | 0/6 | 0/6 | 0/6 | 8.9 / 8.5 / 2.5 | 36.1 / 35.4 / 7.1 | True |
| cpu_cal_false_rest_b | 11 | 0.001 | 64 | 2025-10-28 | 1 | False | 0.00 | 0/6 | 0/6 | 0/6 | 12.2 / 12.1 / 1.4 | 39.1 / 38.2 / 8.6 | True |
| cpu_cal_false | 12 | 0.001 | 256 | 2025-10-20 | 0 | False | 0.50 | 1/2 | 0/2 | 1/2 | 26.3 / 12.0 / 22.9 | 65.1 / 59.5 / 26.5 | True |
| cpu_cal_false_rest_b | 13 | 0.001 | 256 | 2025-10-20 | 1 | False | 0.00 | 0/2 | 0/2 | 0/2 | 12.3 / 10.7 / 5.4 | 40.2 / 37.3 / 14.9 | True |
| cpu_cal_false_rest_b | 14 | 0.001 | 256 | 2025-10-28 | 0 | False | 0.00 | 0/2 | 0/2 | 0/2 | 7.7 / 7.3 / 2.2 | 30.0 / 29.6 / 4.7 | True |
| cpu_cal_false_rest_b | 15 | 0.001 | 256 | 2025-10-28 | 1 | False | 0.00 | 0/2 | 0/2 | 0/2 | 12.0 / 11.1 / 4.4 | 36.1 / 35.6 / 6.4 | True |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | 2025-10-20 | 0 | False | 0.17 | 1/6 | 0/6 | 0/6 | 13.7 / 11.8 / 6.4 | 23.0 / 22.4 / 5.0 | True |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | 2025-10-20 | 0 | False | 0.00 | 0/2 | 0/2 | 0/2 | 16.3 / 14.3 / 7.6 | 25.9 / 23.8 / 10.3 | True |
| cpu_cal_true | 0 | 0.0001 | 64 | 2025-10-20 | 0 | True | 0.17 | 1/6 | 0/6 | 1/6 | 15.3 / 13.1 / 7.1 | 30.1 / 28.7 / 9.2 | True |
| cpu_cal_true_rest_a | 1 | 0.0001 | 64 | 2025-10-20 | 1 | True | 0.17 | 1/6 | 0/6 | 0/6 | 15.2 / 14.6 / 4.7 | 30.3 / 30.1 / 3.8 | True |
| cpu_cal_true_rest_a | 2 | 0.0001 | 64 | 2025-10-28 | 0 | True | 0.17 | 1/6 | 1/6 | 1/6 | 13.8 / 13.0 / 4.0 | 24.8 / 24.4 / 4.8 | True |
| cpu_cal_true_rest_a | 3 | 0.0001 | 64 | 2025-10-28 | 1 | True | 0.00 | 0/6 | 0/6 | 0/6 | 15.2 / 15.1 / 2.3 | 23.4 / 23.3 / 2.3 | True |
| cpu_cal_true | 4 | 0.0001 | 256 | 2025-10-20 | 0 | True | 0.00 | 0/2 | 0/2 | 0/2 | 16.9 / 14.6 / 8.4 | 30.7 / 28.8 / 10.5 | True |
| cpu_cal_true_rest_b | 5 | 0.0001 | 256 | 2025-10-20 | 1 | True | 0.00 | 0/2 | 0/2 | 0/2 | 17.1 / 16.9 / 2.7 | 45.6 / 24.6 / 38.5 | True |
| cpu_cal_true_rest_b | 6 | 0.0001 | 256 | 2025-10-28 | 0 | True | 0.50 | 1/2 | 0/2 | 1/2 | 20.6 / 13.6 / 15.0 | 18.5 / 18.1 / 3.8 | True |
| cpu_cal_true_rest_b | 7 | 0.0001 | 256 | 2025-10-28 | 1 | True | 0.00 | 0/2 | 0/2 | 0/2 | 16.0 / 15.8 / 2.6 | 22.4 / 21.9 / 4.4 | True |
| cpu_cal_true | 8 | 0.001 | 64 | 2025-10-20 | 0 | True | 0.00 | 0/6 | 0/6 | 0/6 | 7.5 / 7.3 / 1.7 | 30.1 / 28.7 / 9.2 | True |
| cpu_cal_true | 12 | 0.001 | 256 | 2025-10-20 | 0 | True | 0.00 | 0/2 | 0/2 | 0/2 | 7.5 / 7.1 / 2.3 | 30.7 / 28.8 / 10.5 | True |

Cross-check: 20 trials carry the model's own per-epoch counters (`grad_clip_steps_*`, norm > clip on every step); in 20 of them the counts equal this script's per-step counts for both groups in every epoch.

### T1c. A one-epoch screen, as NT-423's smoke ran (`--epochs 1`): with `rules.clip_skip_epochs` unset the screen clamps the skip to 0, so the rule judges epoch 1

| device | calibrate | overrides | LR | trials | judged steps (epoch 1) | combined >= 20 | a group > 20 | rows whose share would be 1.0 | would fail: combined / per group |
|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 2 | 8 | 6 | 5 | 1 | 2 / 1 |
| CPU | False | - | 0.0001 | 8 | 32 | 32 | 32 | 8 | 8 / 8 |
| CPU | False | - | 0.001 | 8 | 32 | 16 | 14 | 0 | 1 / 0 |
| CPU | True | - | 0.0001 | 8 | 32 | 25 | 24 | 4 | 7 / 6 |
| CPU | True | - | 0.001 | 2 | 8 | 2 | 2 | 0 | 0 / 0 |
| GPU | False | - | 0.0001 | 2 | 8 | 8 | 8 | 2 | 2 / 2 |
| GPU | False | - | 0.001 | 1 | 6 | 3 | 3 | 0 | 0 / 0 |

NT-423's CPU smoke (`data/nt423_smoke/`, copied from its scratch store; its specs' `run`: {"calibrate": false, "epochs": 1}): 8 rows over 4 arms, trials [0, 1]; `clipped_share` [1.0]; rows passed 0.

### T1b. By training step: the median over trials of the pre-clip norm at each update (combined / main / indicator; epoch 1 = steps the rule skips)

| device | calibrate | overrides | LR | batch | trials | step 1 | step 2 | step 3 | step 4 | step 5 | step 6 | step 7 | step 8 | step 9 | step 10 | step 11 | step 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 256 | 1 | e1 25.9 / 23.8 / 10.3 | e1 35.8 / 34.5 / 9.7 | 15.3 / 12.5 / 8.7 | 17.3 / 16.0 / 6.4 |  |  |  |  |  |  |  |  |
| CPU | False | {'LAMBDA_VAR': 0.31} | 0.0001 | 64 | 1 | e1 23.0 / 22.4 / 5.0 | e1 29.5 / 24.9 / 15.9 | e1 19.7 / 18.5 / 6.6 | e1 18.2 / 16.5 / 7.6 | e1 62.7 / 16.8 / 60.4 | e1 21.9 / 19.8 / 9.3 | 22.8 / 13.2 / 18.7 | 13.4 / 11.7 / 6.5 | 12.9 / 12.0 / 4.8 | 12.3 / 10.6 / 6.3 | 14.0 / 11.7 / 7.8 | 14.0 / 13.7 / 3.0 |
| CPU | False | - | 0.0001 | 256 | 4 | e1 38.1 / 36.4 / 10.7 | e1 34.4 / 33.3 / 9.4 | 47.2 / 25.8 / 34.7 | 25.7 / 25.3 / 4.8 |  |  |  |  |  |  |  |  |
| CPU | False | - | 0.0001 | 64 | 4 | e1 43.7 / 42.8 / 8.7 | e1 44.5 / 42.9 / 16.6 | e1 41.4 / 41.2 / 4.8 | e1 32.0 / 28.3 / 11.2 | e1 29.3 / 26.1 / 12.3 | e1 37.7 / 32.0 / 19.6 | 23.7 / 20.8 / 9.8 | 22.6 / 21.4 / 6.9 | 20.6 / 19.8 / 6.3 | 21.0 / 16.9 / 13.9 | 18.7 / 18.0 / 5.0 | 22.0 / 21.0 / 4.4 |
| CPU | False | - | 0.001 | 256 | 4 | e1 38.1 / 36.4 / 10.7 | e1 16.5 / 15.4 / 3.9 | 10.2 / 10.0 / 2.4 | 14.1 / 11.7 / 7.7 |  |  |  |  |  |  |  |  |
| CPU | False | - | 0.001 | 64 | 4 | e1 43.7 / 42.8 / 8.7 | e1 21.7 / 19.8 / 6.9 | e1 19.5 / 17.6 / 3.6 | e1 19.1 / 13.9 / 7.2 | e1 11.2 / 10.9 / 2.2 | e1 16.6 / 13.7 / 7.9 | 10.1 / 9.5 / 2.1 | 10.1 / 10.0 / 1.4 | 10.2 / 10.0 / 2.7 | 10.2 / 9.3 / 2.6 | 12.2 / 11.4 / 2.2 | 14.2 / 14.2 / 1.4 |
| CPU | True | - | 0.0001 | 256 | 4 | e1 26.5 / 23.3 / 7.4 | e1 39.6 / 24.3 / 29.9 | 15.8 / 14.8 / 4.8 | 18.0 / 16.0 / 6.5 |  |  |  |  |  |  |  |  |
| CPU | True | - | 0.0001 | 64 | 4 | e1 27.5 / 26.5 / 4.3 | e1 26.1 / 24.4 / 3.7 | e1 24.7 / 23.9 / 6.0 | e1 21.7 / 19.6 / 11.8 | e1 18.9 / 18.4 / 4.4 | e1 37.9 / 22.4 / 31.3 | 16.4 / 15.4 / 5.3 | 14.9 / 14.1 / 4.4 | 15.0 / 14.0 / 2.7 | 13.7 / 13.2 / 6.4 | 13.5 / 12.9 / 4.2 | 15.8 / 14.8 / 3.7 |
| CPU | True | - | 0.001 | 256 | 1 | e1 30.7 / 28.8 / 10.5 | e1 18.5 / 17.7 / 5.2 | 7.2 / 6.9 / 2.1 | 7.8 / 7.4 / 2.6 |  |  |  |  |  |  |  |  |
| CPU | True | - | 0.001 | 64 | 1 | e1 30.1 / 28.7 / 9.2 | e1 15.7 / 12.6 / 9.5 | e1 10.8 / 10.7 / 1.8 | e1 9.0 / 8.9 / 1.7 | e1 7.1 / 6.8 / 2.0 | e1 10.0 / 9.8 / 2.0 | 6.9 / 6.8 / 1.0 | 6.5 / 6.2 / 2.0 | 6.4 / 6.2 / 1.7 | 8.1 / 8.0 / 1.3 | 8.1 / 7.9 / 1.8 | 9.6 / 9.4 / 2.0 |
| GPU | False | - | 0.0001 | 256 | 1 | e1 70.3 / 59.6 / 37.2 | e1 94.5 / 87.0 / 37.0 | 27.7 / 26.1 / 9.2 | 36.5 / 33.6 / 14.3 |  |  |  |  |  |  |  |  |
| GPU | False | - | 0.0001 | 64 | 1 | e1 48.3 / 47.5 / 8.9 | e1 55.7 / 52.6 / 18.3 | e1 40.7 / 38.3 / 14.0 | e1 35.7 / 33.3 / 13.1 | e1 26.8 / 26.3 / 5.3 | e1 41.8 / 33.7 / 24.8 | 23.6 / 19.8 / 12.9 | 27.7 / 18.1 / 21.0 | 20.1 / 18.7 / 7.5 | 20.2 / 15.8 / 12.5 | 25.6 / 18.8 / 17.4 | 23.1 / 20.1 / 11.3 |
| GPU | False | - | 0.001 | 64 | 1 | e1 48.3 / 47.5 / 8.9 | e1 33.4 / 32.6 / 7.1 | e1 19.6 / 18.3 / 6.9 | e1 65.1 / 12.4 / 63.9 | e1 11.5 / 10.9 / 3.6 | e1 13.3 / 12.8 / 3.7 | 9.9 / 9.7 / 2.1 | 9.4 / 9.0 / 3.0 | 8.9 / 8.6 / 2.2 | 20.1 / 8.7 / 18.1 | 10.3 / 9.9 / 2.9 | 17.6 / 17.5 / 1.8 |

### T2. Pooled over trials: the mean share of judged steps over the clip, by grouping (combined: at or above 20; main, indicator: above 20)

| grouping | key | trials | row `clipped_share` mean | combined | main | indicator | median of the trials' median norm: combined / main / indicator | rows passed |
|---|---|---|---|---|---|---|---|---|
| file/calibrate/overrides | cpu_cal_false, calibrate False | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/calibrate/overrides | cpu_cal_false_lambda_var031, calibrate False | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/calibrate/overrides | cpu_cal_false_rest_a, calibrate False | 6 | 0.75 | 0.75 | 0.67 | 0.17 | 24.3 / 20.8 / 5.9 | 1 |
| file/calibrate/overrides | cpu_cal_false_rest_b, calibrate False | 6 | 0.03 | 0.03 | 0.00 | 0.03 | 12.1 / 10.9 / 2.4 | 6 |
| file/calibrate/overrides | cpu_cal_true, calibrate True | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/calibrate/overrides | cpu_cal_true_rest_a, calibrate True | 3 | 0.11 | 0.11 | 0.06 | 0.06 | 15.2 / 14.6 / 4.0 | 3 |
| file/calibrate/overrides | cpu_cal_true_rest_b, calibrate True | 3 | 0.17 | 0.17 | 0.00 | 0.17 | 17.1 / 15.8 / 2.7 | 3 |
| file/calibrate/overrides | gpu_cal_false, calibrate False | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |
| file/lr/batch | cpu_cal_false, 0.0001, 256 | 1 | 1.00 | 1.00 | 1.00 | 0.50 | 45.6 / 33.5 / 29.0 | 0 |
| file/lr/batch | cpu_cal_false, 0.0001, 64 | 1 | 0.83 | 0.83 | 0.17 | 0.00 | 21.6 / 18.4 / 10.6 | 0 |
| file/lr/batch | cpu_cal_false, 0.001, 256 | 1 | 0.50 | 0.50 | 0.00 | 0.50 | 26.3 / 12.0 / 22.9 | 1 |
| file/lr/batch | cpu_cal_false, 0.001, 64 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 10.2 / 9.3 / 2.7 | 1 |
| file/lr/batch | cpu_cal_false_lambda_var031, 0.0001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 16.3 / 14.3 / 7.6 | 1 |
| file/lr/batch | cpu_cal_false_lambda_var031, 0.0001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 13.7 / 11.8 / 6.4 | 1 |
| file/lr/batch | cpu_cal_false_rest_a, 0.0001, 256 | 3 | 0.83 | 0.83 | 0.83 | 0.33 | 45.7 / 25.8 / 31.8 | 1 |
| file/lr/batch | cpu_cal_false_rest_a, 0.0001, 64 | 3 | 0.67 | 0.67 | 0.50 | 0.00 | 22.1 / 20.6 / 5.3 | 0 |
| file/lr/batch | cpu_cal_false_rest_b, 0.001, 256 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 12.0 / 10.7 / 4.4 | 3 |
| file/lr/batch | cpu_cal_false_rest_b, 0.001, 64 | 3 | 0.06 | 0.06 | 0.00 | 0.06 | 12.2 / 12.0 / 1.4 | 3 |
| file/lr/batch | cpu_cal_true, 0.0001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 16.9 / 14.6 / 8.4 | 1 |
| file/lr/batch | cpu_cal_true, 0.0001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.17 | 15.3 / 13.1 / 7.1 | 1 |
| file/lr/batch | cpu_cal_true, 0.001, 256 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 7.5 / 7.1 / 2.3 | 1 |
| file/lr/batch | cpu_cal_true, 0.001, 64 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 7.5 / 7.3 / 1.7 | 1 |
| file/lr/batch | cpu_cal_true_rest_a, 0.0001, 64 | 3 | 0.11 | 0.11 | 0.06 | 0.06 | 15.2 / 14.6 / 4.0 | 3 |
| file/lr/batch | cpu_cal_true_rest_b, 0.0001, 256 | 3 | 0.17 | 0.17 | 0.00 | 0.17 | 17.1 / 15.8 / 2.7 | 3 |
| file/lr/batch | gpu_cal_false, 0.0001, 256 | 1 | 1.00 | 1.00 | 1.00 | 0.00 | 32.1 / 29.9 / 11.7 | 0 |
| file/lr/batch | gpu_cal_false, 0.0001, 64 | 1 | 1.00 | 1.00 | 0.17 | 0.17 | 23.4 / 18.7 / 12.7 | 0 |
| file/lr/batch | gpu_cal_false, 0.001, 64 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 10.1 / 9.3 / 2.6 | 1 |
| file/slice | cpu_cal_false, 2025-10-20T00:00:00 | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/slice | cpu_cal_false_lambda_var031, 2025-10-20T00:00:00 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/slice | cpu_cal_false_rest_a, 2025-10-20T00:00:00 | 2 | 0.83 | 0.83 | 0.75 | 0.00 | 24.3 / 23.2 / 5.1 | 0 |
| file/slice | cpu_cal_false_rest_a, 2025-10-28T00:00:00 | 4 | 0.71 | 0.71 | 0.62 | 0.25 | 33.9 / 20.5 / 18.6 | 1 |
| file/slice | cpu_cal_false_rest_b, 2025-10-20T00:00:00 | 2 | 0.08 | 0.08 | 0.00 | 0.08 | 12.2 / 11.3 / 3.3 | 2 |
| file/slice | cpu_cal_false_rest_b, 2025-10-28T00:00:00 | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 10.5 / 9.8 / 2.4 | 4 |
| file/slice | cpu_cal_true, 2025-10-20T00:00:00 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/slice | cpu_cal_true_rest_a, 2025-10-20T00:00:00 | 1 | 0.17 | 0.17 | 0.00 | 0.00 | 15.2 / 14.6 / 4.7 | 1 |
| file/slice | cpu_cal_true_rest_a, 2025-10-28T00:00:00 | 2 | 0.08 | 0.08 | 0.08 | 0.08 | 14.5 / 14.0 / 3.2 | 2 |
| file/slice | cpu_cal_true_rest_b, 2025-10-20T00:00:00 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 17.1 / 16.9 / 2.7 | 1 |
| file/slice | cpu_cal_true_rest_b, 2025-10-28T00:00:00 | 2 | 0.25 | 0.25 | 0.00 | 0.25 | 18.3 / 14.7 / 8.8 | 2 |
| file/slice | gpu_cal_false, 2025-10-20T00:00:00 | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |
| file/seed | cpu_cal_false, 0 | 4 | 0.58 | 0.58 | 0.29 | 0.25 | 23.9 / 15.2 / 16.7 | 2 |
| file/seed | cpu_cal_false_lambda_var031, 0 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.0 / 13.1 / 7.0 | 2 |
| file/seed | cpu_cal_false_rest_a, 0 | 2 | 0.58 | 0.58 | 0.42 | 0.25 | 42.5 / 19.1 / 30.3 | 1 |
| file/seed | cpu_cal_false_rest_a, 1 | 4 | 0.83 | 0.83 | 0.79 | 0.12 | 24.3 / 23.5 / 5.1 | 0 |
| file/seed | cpu_cal_false_rest_b, 0 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 8.3 / 7.9 / 2.4 | 2 |
| file/seed | cpu_cal_false_rest_b, 1 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 12.2 / 11.5 / 2.9 | 4 |
| file/seed | cpu_cal_true, 0 | 4 | 0.04 | 0.04 | 0.00 | 0.04 | 11.4 / 10.2 / 4.7 | 4 |
| file/seed | cpu_cal_true_rest_a, 0 | 1 | 0.17 | 0.17 | 0.17 | 0.17 | 13.8 / 13.0 / 4.0 | 1 |
| file/seed | cpu_cal_true_rest_a, 1 | 2 | 0.08 | 0.08 | 0.00 | 0.00 | 15.2 / 14.8 / 3.5 | 2 |
| file/seed | cpu_cal_true_rest_b, 0 | 1 | 0.50 | 0.50 | 0.00 | 0.50 | 20.6 / 13.6 / 15.0 | 1 |
| file/seed | cpu_cal_true_rest_b, 1 | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 16.6 / 16.3 / 2.7 | 2 |
| file/seed | gpu_cal_false, 0 | 3 | 0.72 | 0.72 | 0.39 | 0.06 | 23.4 / 18.7 / 11.7 | 1 |

### T3. Which loss term carries the main group's gradient (fixed batch, training=False)

| source | trial | LR | batch | calibrate | when | loss | main-group norm of the total | NLL | point | CRPS | NLL norm / total norm | NLL's share of the term norms | indicator-group norm of the total | main-group norm / the first training step's (begin only; same initial weights) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 0.0001 | 64 | False | begin | 10.78 | 114.5 | 107.9 | 10.9 | 11.1 | 94% | 79% | 44.8 | 2.41 |
| gpu_cal_false | 0 | 0.0001 | 64 | False | after_epoch_1 | 7.70 | 26.4 | 19.9 | 5.6 | 5.0 | 75% | 53% | 7.3 | - |
| gpu_cal_false | 4 | 0.0001 | 256 | False | begin | 12.65 | 102.6 | 96.0 | 6.1 | 6.5 | 94% | 84% | 38.1 | 1.72 |
| gpu_cal_false | 4 | 0.0001 | 256 | False | after_epoch_1 | 9.98 | 20.4 | 13.9 | 4.4 | 4.1 | 68% | 53% | 14.8 | - |
| gpu_cal_false | 8 | 0.001 | 64 | False | begin | 10.78 | 114.5 | 107.9 | 10.9 | 11.1 | 94% | 79% | 44.8 | 2.41 |
| gpu_cal_false | 8 | 0.001 | 64 | False | after_epoch_1 | 6.44 | 14.1 | 7.2 | 4.0 | 3.6 | 51% | 36% | 6.6 | - |
| cpu_cal_false | 0 | 0.0001 | 64 | False | begin | 10.78 | 114.6 | 96.4 | 10.0 | 10.2 | 84% | 78% | 46.4 | 2.42 |
| cpu_cal_false | 0 | 0.0001 | 64 | False | after_epoch_1 | 7.71 | 26.7 | 18.5 | 5.2 | 4.6 | 69% | 53% | 8.0 | - |
| cpu_cal_false | 4 | 0.0001 | 256 | False | begin | 12.65 | 102.6 | 92.0 | 5.9 | 6.2 | 90% | 84% | 38.5 | 1.72 |
| cpu_cal_false | 4 | 0.0001 | 256 | False | after_epoch_1 | 9.98 | 20.8 | 13.4 | 4.2 | 3.9 | 64% | 53% | 17.7 | - |
| cpu_cal_false | 8 | 0.001 | 64 | False | begin | 10.78 | 114.6 | 96.4 | 10.0 | 10.2 | 84% | 78% | 46.4 | 2.42 |
| cpu_cal_false | 8 | 0.001 | 64 | False | after_epoch_1 | 6.44 | 14.4 | 6.9 | 3.7 | 3.4 | 48% | 36% | 7.2 | - |
| cpu_cal_false | 12 | 0.001 | 256 | False | begin | 12.65 | 102.6 | 92.0 | 5.9 | 6.2 | 90% | 84% | 38.5 | 1.72 |
| cpu_cal_false | 12 | 0.001 | 256 | False | after_epoch_1 | 8.66 | 9.9 | 4.5 | 2.8 | 2.4 | 45% | 35% | 2.1 | - |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | False | begin | 6.53 | 49.4 | 29.9 | 10.0 | 10.2 | 60% | 53% | 21.8 | 2.21 |
| cpu_cal_false_lambda_var031 | 0 | 0.0001 | 64 | False | after_epoch_1 | 4.94 | 15.2 | 6.1 | 5.3 | 4.7 | 40% | 27% | 5.3 | - |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | False | begin | 8.00 | 39.9 | 28.5 | 5.9 | 6.2 | 71% | 62% | 16.6 | 1.68 |
| cpu_cal_false_lambda_var031 | 4 | 0.0001 | 256 | False | after_epoch_1 | 6.74 | 12.8 | 4.4 | 4.2 | 4.0 | 35% | 27% | 12.9 | - |
| cpu_cal_true | 0 | 0.0001 | 64 | True | begin | 6.77 | 50.7 | 30.3 | 12.2 | 9.1 | 60% | 52% | 22.9 | 1.77 |
| cpu_cal_true | 0 | 0.0001 | 64 | True | after_epoch_1 | 5.13 | 15.4 | 4.4 | 6.8 | 4.2 | 29% | 20% | 5.2 | - |
| cpu_cal_true | 4 | 0.0001 | 256 | True | begin | 8.17 | 39.4 | 27.8 | 7.3 | 5.6 | 71% | 60% | 16.7 | 1.37 |
| cpu_cal_true | 4 | 0.0001 | 256 | True | after_epoch_1 | 6.88 | 12.8 | 4.5 | 5.3 | 3.3 | 35% | 27% | 7.2 | - |
| cpu_cal_true | 8 | 0.001 | 64 | True | begin | 6.77 | 50.7 | 30.3 | 12.2 | 9.1 | 60% | 52% | 22.9 | 1.77 |
| cpu_cal_true | 8 | 0.001 | 64 | True | after_epoch_1 | 4.40 | 10.2 | 2.0 | 4.8 | 3.2 | 19% | 13% | 2.1 | - |
| cpu_cal_true | 12 | 0.001 | 256 | True | begin | 8.17 | 39.4 | 27.8 | 7.3 | 5.6 | 71% | 60% | 16.7 | 1.37 |
| cpu_cal_true | 12 | 0.001 | 256 | True | after_epoch_1 | 6.07 | 7.3 | 1.2 | 3.6 | 2.1 | 17% | 12% | 2.4 | - |

### T4. Applied loss weights (calibrate true against false)

| source | trial | lambda_point | lambda_dir | lambda_var (NLL) | lambda_crps | lambda_vol |
|---|---|---|---|---|---|---|
| gpu_cal_false | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| gpu_cal_false | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| gpu_cal_false | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_a | 7 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 9 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 10 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 11 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false | 12 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 14 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_rest_b | 15 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| cpu_cal_false_lambda_var031 | 0 | 1.000 | 1.000 | 0.310 | 1.000 | 0.000 |
| cpu_cal_false_lambda_var031 | 4 | 1.000 | 1.000 | 0.310 | 1.000 | 0.000 |
| cpu_cal_true | 0 | 1.132 | 1.105 | 0.315 | 0.893 | 0.100 |
| cpu_cal_true_rest_a | 1 | 1.199 | 1.228 | 0.360 | 0.863 | 0.100 |
| cpu_cal_true_rest_a | 2 | 1.435 | 1.095 | 0.311 | 0.887 | 0.100 |
| cpu_cal_true_rest_a | 3 | 1.326 | 1.405 | 0.366 | 0.883 | 0.100 |
| cpu_cal_true | 4 | 1.116 | 1.023 | 0.302 | 0.899 | 0.100 |
| cpu_cal_true_rest_b | 5 | 1.246 | 1.192 | 0.355 | 0.869 | 0.100 |
| cpu_cal_true_rest_b | 6 | 1.297 | 1.121 | 0.317 | 0.897 | 0.100 |
| cpu_cal_true_rest_b | 7 | 1.266 | 1.492 | 0.351 | 0.869 | 0.100 |
| cpu_cal_true | 8 | 1.132 | 1.105 | 0.315 | 0.893 | 0.100 |
| cpu_cal_true | 12 | 1.116 | 1.023 | 0.302 | 0.899 | 0.100 |

Calibration's build cost, `build_s` calibrated minus uncalibrated for the same trial and device (10 pairs; the CPU was shared, so an indication): +2.6 to +63.1 s; by trial 0: +2.6, 1: +40.5, 2: +23.9, 3: +50.6, 4: +10.4, 5: +45.0, 6: +35.4, 7: +63.1, 8: +9.1, 12: +9.4.

### T5. Stored real trainings (calibrated): the exact per-group clip counters, as a share of each epoch's steps

368 runs read; 290 have the per-group counters (NT-037); 3 of those inject a defect on purpose (monitor_v5_inject, monitor_v6_pc) and are left out. "Hygiene bundle" true = VARIANCE_CONTEXT, TRUNK_INPUT_NORM standardize and DIRECTION_SKIP_INIT logistic (D-073: today's default and the study arms built on it); false = the earlier default and partial-bundle arms. Each epoch's share = the counter / the epoch's steps (ceil(n_train / batch); notebook 01's from its steps.jsonl). The combined norm's epoch mean is over the logged steps only (every TRAIN_METRICS_EVERY-th).

| layout | hygiene bundle | calibrate | batch | LR | cells | cell-epochs | main clipped (mean share) | first epoch | later epochs | indicator clipped | epoch-max main norm: median (max) | epoch-max indicator norm: median (max) | combined epoch mean, logged steps: p10 / median / p90 | epochs with >= 1 clip: main / indicator | p90 of the epoch clip share: main / indicator | p90 of the epoch-max norm: main / indicator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binance_timed | False | True | 1024 | 0.001 | 89 | 906 | 6.2% | 2.7% | 6.6% | 8.4% | 24.6 (4360) | 49.7 (11952) | 2.5 / 9.8 / 29.0 | 56% / 72% | 20.9% / 23.3% | 111.6 / 353.6 |
| binance_timed | True | True | 1024 | 0.00025 | 10 | 99 | 0.8% | 3.5% | 0.5% | 2.5% | 10.2 (85) | 20.3 (499) | 1.2 / 5.2 / 13.7 | 24% / 51% | 2.3% / 7.0% | 29.6 / 68.8 |
| binance_timed | True | True | 1024 | 0.0005 | 12 | 105 | 2.6% | 2.5% | 2.6% | 3.5% | 17.5 (395) | 27.4 (611) | 1.3 / 7.8 / 17.8 | 45% / 61% | 9.3% / 9.3% | 43.4 / 153.4 |
| binance_timed | True | True | 1024 | 0.001 | 138 | 1126 | 2.1% | 1.8% | 2.2% | 3.4% | 16.6 (1120) | 23.9 (1890) | 1.6 / 7.3 / 16.9 | 42% / 55% | 4.7% / 9.3% | 49.4 / 150.2 |
| long_file | False | True | 1024 | 0.001 | 31 | 360 | 5.2% | 7.8% | 5.0% | 7.6% | 19.2 (1123) | 41.6 (1907) | 2.3 / 8.1 / 29.9 | 48% / 66% | 17.2% / 22.2% | 100.4 / 321.5 |
| reference_30d | True | True | 256 | 0.001 | 7 | 57 | 1.3% | 1.6% | 1.3% | 2.2% | 14.8 (688) | 14.2 (1222) | 2.3 / 4.3 / 15.2 | 40% / 44% | 5.9% / 6.7% | 99.4 / 201.0 |

Notebook 01's newest run (`20261202T223511Z-0d2047cd-dirty-09778eb4`, batch 256, LR 0.001, 119 steps per epoch from steps.jsonl: (step - batch) / epoch): main group clipped on [0, 1, 0, 0, 0, 0, 0, 1, 2] steps of each epoch, indicator group on [1, 0, 0, 0, 0, 0, 1, 2, 4]; epoch-max main norm [14.8, 22.5, 8.1, 8.5, 12.8, 11.1, 17.5, 99.4, 688.0], indicator [25.7, 12.4, 5.6, 11.4, 11.7, 12.1, 24.1, 79.1, 1222.5].
