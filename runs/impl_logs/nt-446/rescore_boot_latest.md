# NT-446 criterion 4: run `20261202T223511Z-0d2047cd-dirty-09778eb4`, the ranked-metric cells re-scored (code cde1df7f6cb75a53698256b85051d1631ac801ef)

7236 test bars, 10 chunks of about 723 bars. z > 0: the network is better. stored: the run's own report (moving-block bootstrap, 80-bar blocks, 500 resamples, GPU predictions); old: the same bootstrap on the rebuilt predictions (CPU, QA of NT-127); new: the delete-a-chunk jackknife, t on 9 df shown as the normal z with the same p-value. Verdict at |z| >= 1.96.

Label check on the saved report rendered with this code: {"stored_rule": "paired moving-block bootstrap, block max(80, 4 x the longest horizon) bars, 500 resamples: margin / its bootstrap standard error", "stored_boot_block": 80, "markdown_names_stored_rule": true, "caption_names_stored_rule": true, "markdown_cells_say_boot_z": true, "markdown_cells_say_chunk_z": false, "markdown_names_new_rule": false, "caption_names_new_rule": false, "caption_blocks": true}

ECE (``JACKKNIFE_UNTESTED``) gets no z under the new rule; its jackknife se / bootstrap se is shown all the same, and the jackknife z it would have had is in the JSON (z_jackknife_raw).

| baseline | metric | h | margin | stored z | old z | new z | new se / old se | old verdict | new verdict |
|---|---|---|---|---|---|---|---|---|---|
| zero_delta | delta/ev | h0 | -0.0092 | -3.091 | -3.091 | -2.401 | 1.05 | worse | worse |
| zero_delta | delta/ev | h1 | +0.0000 | - | - | - | nan | not resolved | not resolved |
| zero_delta | delta/ev | h2 | -0.0079 | -3.315 | -3.316 | -2.394 | 1.13 | worse | worse |
| zero_delta | delta/corr | h0 | -0.0813 | -2.334 | -2.334 | -2.089 | 0.95 | worse | worse |
| zero_delta | delta/corr | h1 | +0.0000 | - | - | - | nan | not resolved | not resolved |
| zero_delta | delta/corr | h2 | -0.1259 | -2.882 | -2.882 | -2.280 | 1.05 | worse | worse |
| mean_delta | delta/ev | h0 | -0.0092 | -3.091 | -3.091 | -2.401 | 1.05 | worse | worse |
| mean_delta | delta/ev | h1 | -0.0000 | +0.000 | -0.892 | -0.460 | 1.87 | noise | noise |
| mean_delta | delta/ev | h2 | -0.0079 | -3.315 | -3.316 | -2.394 | 1.13 | worse | worse |
| mean_delta | delta/corr | h0 | -0.0813 | -2.334 | -2.334 | -2.089 | 0.95 | worse | worse |
| mean_delta | delta/corr | h1 | +0.0000 | - | - | - | nan | not resolved | not resolved |
| mean_delta | delta/corr | h2 | -0.1259 | -2.882 | -2.882 | -2.280 | 1.05 | worse | worse |
| class_prior | direction/mcc | h0 | -0.0025 | -0.089 | -0.089 | -0.124 | 0.70 | noise | noise |
| class_prior | direction/mcc | h1 | -0.0259 | -0.834 | -0.834 | -0.802 | 0.99 | noise | noise |
| class_prior | direction/mcc | h2 | -0.0254 | -0.748 | -0.748 | -0.792 | 0.90 | noise | noise |
| class_prior | direction/auc | h0 | +0.0002 | +0.014 | +0.014 | +0.026 | 0.53 | noise | noise |
| class_prior | direction/auc | h1 | -0.0039 | -0.202 | -0.202 | -0.235 | 0.83 | noise | noise |
| class_prior | direction/auc | h2 | -0.0162 | -0.770 | -0.770 | -0.788 | 0.93 | noise | noise |
| class_prior | direction/ece_pos | h0 | +0.0069 | +0.798 | +0.798 | - | 0.00 | noise | not resolved |
| class_prior | direction/ece_pos | h1 | +0.0049 | +0.418 | +0.418 | - | 1.18 | noise | not resolved |
| class_prior | direction/ece_pos | h2 | +0.0045 | +0.371 | +0.371 | - | 0.78 | noise | not resolved |
| class_prior | direction/bal_acc | h0 | -0.0013 | -0.089 | -0.089 | -0.124 | 0.70 | noise | noise |
| class_prior | direction/bal_acc | h1 | -0.0130 | -0.834 | -0.834 | -0.802 | 0.99 | noise | noise |
| class_prior | direction/bal_acc | h2 | -0.0127 | -0.748 | -0.748 | -0.791 | 0.90 | noise | noise |
| const_var | variance/pit_ks | h0 | +0.0239 | +4.052 | +4.053 | +1.796 | 1.99 | better | noise |
| const_var | variance/pit_ks | h1 | +0.0185 | +3.429 | +3.430 | +1.381 | 2.28 | better | noise |
| const_var | variance/pit_ks | h2 | +0.0145 | +2.509 | +2.509 | +0.993 | 2.39 | better | noise |
| const_var | variance/corr_var_err2_spearman | h0 | +0.3075 | +9.531 | +9.531 | +3.445 | 1.84 | better | better |
| const_var | variance/corr_var_err2_spearman | h1 | +0.2918 | +7.887 | +7.886 | +3.484 | 1.49 | better | better |
| const_var | variance/corr_var_err2_spearman | h2 | +0.2977 | +7.749 | +7.749 | +3.531 | 1.43 | better | better |
| logreg_lags | direction/mcc | h0 | -0.0415 | -1.750 | -1.750 | -1.294 | 1.25 | noise | noise |
| logreg_lags | direction/mcc | h1 | -0.0656 | -2.397 | -2.397 | -1.581 | 1.37 | worse | noise |
| logreg_lags | direction/mcc | h2 | -0.0665 | -1.782 | -1.782 | -1.724 | 0.92 | noise | noise |
| logreg_lags | direction/auc | h0 | -0.0239 | -2.158 | -2.159 | -1.653 | 1.17 | worse | noise |
| logreg_lags | direction/auc | h1 | -0.0267 | -2.076 | -2.076 | -1.664 | 1.12 | worse | noise |
| logreg_lags | direction/auc | h2 | -0.0480 | -2.498 | -2.499 | -2.273 | 0.91 | worse | worse |
| logreg_lags | direction/ece_pos | h0 | +0.0071 | +1.024 | +1.024 | - | 0.20 | noise | not resolved |
| logreg_lags | direction/ece_pos | h1 | +0.0050 | +0.537 | +0.537 | - | 1.58 | noise | not resolved |
| logreg_lags | direction/ece_pos | h2 | +0.0042 | +0.371 | +0.371 | - | 0.68 | noise | not resolved |
| logreg_lags | direction/bal_acc | h0 | -0.0203 | -1.732 | -1.732 | -1.282 | 1.25 | noise | noise |
| logreg_lags | direction/bal_acc | h1 | -0.0324 | -2.393 | -2.393 | -1.573 | 1.37 | worse | noise |
| logreg_lags | direction/bal_acc | h2 | -0.0327 | -1.775 | -1.775 | -1.713 | 0.92 | noise | noise |
| contrarian | direction/mcc | h0 | -0.0515 | -2.138 | -2.138 | -1.500 | 1.30 | worse | noise |
| contrarian | direction/mcc | h1 | -0.0905 | -2.795 | -2.795 | -1.994 | 1.21 | worse | worse |
| contrarian | direction/mcc | h2 | -0.1143 | -2.444 | -2.444 | -2.463 | 0.80 | worse | worse |
| contrarian | direction/auc | h0 | -0.0280 | -2.640 | -2.640 | -2.022 | 1.12 | worse | worse |
| contrarian | direction/auc | h1 | -0.0513 | -3.067 | -3.067 | -2.624 | 0.92 | worse | worse |
| contrarian | direction/auc | h2 | -0.0814 | -3.194 | -3.194 | -2.878 | 0.83 | worse | worse |
| contrarian | direction/ece_pos | h0 | +0.0078 | +1.128 | +1.128 | - | 0.16 | noise | not resolved |
| contrarian | direction/ece_pos | h1 | +0.0061 | +0.477 | +0.477 | - | 0.29 | noise | not resolved |
| contrarian | direction/ece_pos | h2 | +0.0051 | +0.350 | +0.350 | - | 1.40 | noise | not resolved |
| contrarian | direction/bal_acc | h0 | -0.0250 | -2.100 | -2.100 | -1.480 | 1.29 | worse | noise |
| contrarian | direction/bal_acc | h1 | -0.0444 | -2.774 | -2.774 | -1.974 | 1.22 | worse | worse |
| contrarian | direction/bal_acc | h2 | -0.0537 | -2.386 | -2.386 | -2.413 | 0.80 | worse | worse |
| rv_gauss | variance/pit_ks | h0 | -0.0213 | -2.261 | -2.260 | -2.236 | 0.84 | worse | worse |
| rv_gauss | variance/pit_ks | h1 | -0.0244 | -2.225 | -2.224 | -1.769 | 1.11 | worse | noise |
| rv_gauss | variance/pit_ks | h2 | -0.0254 | -2.915 | -2.915 | -1.459 | 1.82 | worse | noise |
| rv_gauss | variance/corr_var_err2_spearman | h0 | +0.0215 | +1.804 | +1.803 | +2.539 | 0.57 | noise | better |
| rv_gauss | variance/corr_var_err2_spearman | h1 | +0.0207 | +1.589 | +1.589 | +1.844 | 0.76 | noise | noise |
| rv_gauss | variance/corr_var_err2_spearman | h2 | +0.0297 | +2.112 | +2.112 | +2.258 | 0.78 | better | better |
| har | variance/pit_ks | h0 | +0.0035 | +0.727 | +0.727 | +0.542 | 1.30 | noise | noise |
| har | variance/pit_ks | h1 | +0.0084 | +1.528 | +1.529 | +1.115 | 1.29 | noise | noise |
| har | variance/pit_ks | h2 | +0.0125 | +2.297 | +2.296 | +1.019 | 2.13 | better | noise |
| har | variance/corr_var_err2_spearman | h0 | +0.0576 | +2.930 | +2.930 | +2.875 | 0.77 | better | better |
| har | variance/corr_var_err2_spearman | h1 | +0.0757 | +3.341 | +3.341 | +2.889 | 0.87 | better | better |
| har | variance/corr_var_err2_spearman | h2 | +0.0911 | +3.377 | +3.377 | +2.888 | 0.88 | better | better |

66 ranked cells; 22 change their verdict between the old and the new rule on the same predictions (22 against the stored z). Median new se / old se: 1.05 (ECE left out). Wall time 49.1 s.

ECE's jackknife se / bootstrap se: class_prior h0 0.00 (z +10.841), class_prior h1 1.18 (z +0.344), class_prior h2 0.78 (z +0.457), logreg_lags h0 0.20 (z +3.381), logreg_lags h1 1.58 (z +0.330), logreg_lags h2 0.68 (z +0.524), contrarian h0 0.16 (z +3.987), contrarian h1 0.29 (z +1.498), contrarian h2 1.40 (z +0.243): the jackknife cannot test a sum of absolute values (it collapses where the model and the baseline sit on the same side of every bin's rate), so the report leaves ECE untested.

Cells whose verdict changes (old rule -> new rule, same predictions):

- class_prior direction/ece_pos h0: noise -> not resolved (old z +0.798, new z -; stored z +0.798)
- class_prior direction/ece_pos h1: noise -> not resolved (old z +0.418, new z -; stored z +0.418)
- class_prior direction/ece_pos h2: noise -> not resolved (old z +0.371, new z -; stored z +0.371)
- const_var variance/pit_ks h0: better -> noise (old z +4.053, new z +1.796; stored z +4.052)
- const_var variance/pit_ks h1: better -> noise (old z +3.430, new z +1.381; stored z +3.429)
- const_var variance/pit_ks h2: better -> noise (old z +2.509, new z +0.993; stored z +2.509)
- logreg_lags direction/mcc h1: worse -> noise (old z -2.397, new z -1.581; stored z -2.397)
- logreg_lags direction/auc h0: worse -> noise (old z -2.159, new z -1.653; stored z -2.158)
- logreg_lags direction/auc h1: worse -> noise (old z -2.076, new z -1.664; stored z -2.076)
- logreg_lags direction/ece_pos h0: noise -> not resolved (old z +1.024, new z -; stored z +1.024)
- logreg_lags direction/ece_pos h1: noise -> not resolved (old z +0.537, new z -; stored z +0.537)
- logreg_lags direction/ece_pos h2: noise -> not resolved (old z +0.371, new z -; stored z +0.371)
- logreg_lags direction/bal_acc h1: worse -> noise (old z -2.393, new z -1.573; stored z -2.393)
- contrarian direction/mcc h0: worse -> noise (old z -2.138, new z -1.500; stored z -2.138)
- contrarian direction/ece_pos h0: noise -> not resolved (old z +1.128, new z -; stored z +1.128)
- contrarian direction/ece_pos h1: noise -> not resolved (old z +0.477, new z -; stored z +0.477)
- contrarian direction/ece_pos h2: noise -> not resolved (old z +0.350, new z -; stored z +0.350)
- contrarian direction/bal_acc h0: worse -> noise (old z -2.100, new z -1.480; stored z -2.100)
- rv_gauss variance/pit_ks h1: worse -> noise (old z -2.224, new z -1.769; stored z -2.225)
- rv_gauss variance/pit_ks h2: worse -> noise (old z -2.915, new z -1.459; stored z -2.915)
- rv_gauss variance/corr_var_err2_spearman h0: noise -> better (old z +1.803, new z +2.539; stored z +1.804)
- har variance/pit_ks h2: better -> noise (old z +2.296, new z +1.019; stored z +2.297)
