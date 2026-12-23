# NT-127 criterion 4: run `20261202T223511Z-0d2047cd-dirty-09778eb4` re-scored (code 8bc5c42a351b6b736d34bd5cbc80f15d683053fa)

Every Diebold-Mariano cell of the test-block report. z > 0: the network is better. stored: the run's own report (Bartlett lag 2h, GPU predictions); old rule: the same rule on the rebuilt predictions (CPU); new: batch means, this code. Verdict at |z| >= 1.96.

Label check on the saved report rendered with this code: {"stored_rule": "Diebold-Mariano, Bartlett (Newey-West) long-run variance, lag 2 x bars ahead", "markdown_names_stored_rule": true, "caption_names_stored_rule": true, "markdown_names_new_rule": false, "caption_names_new_rule": false}

| baseline | metric | h | margin | stored z | old rule z | new z | old verdict | new verdict |
|---|---|---|---|---|---|---|---|---|
| zero_delta | delta/rmse | h0 | -0.9008 | -2.821 | -2.822 | -2.279 | worse | worse |
| zero_delta | delta/rmse | h2 | -1.0517 | -2.958 | -2.958 | -2.308 | worse | worse |
| zero_delta | delta/mae | h0 | -0.5894 | -2.635 | -2.636 | -2.376 | worse | worse |
| zero_delta | delta/mae | h2 | -0.6229 | -2.324 | -2.324 | -2.576 | worse | worse |
| zero_delta | delta/skill_vs_zero | h0 | -0.0092 | -2.821 | -2.822 | -2.279 | worse | worse |
| zero_delta | delta/skill_vs_zero | h2 | -0.0078 | -2.958 | -2.958 | -2.308 | worse | worse |
| mean_delta | delta/rmse | h0 | -0.8776 | -2.776 | -2.776 | -2.270 | worse | worse |
| mean_delta | delta/rmse | h1 | +0.0426 | +1.091 | +1.091 | +1.007 | noise | noise |
| mean_delta | delta/rmse | h2 | -0.9877 | -2.864 | -2.865 | -2.281 | worse | worse |
| mean_delta | delta/mae | h0 | -0.5696 | -2.538 | -2.539 | -2.239 | worse | worse |
| mean_delta | delta/mae | h1 | +0.0321 | +0.941 | +0.941 | +0.822 | noise | noise |
| mean_delta | delta/mae | h2 | -0.5767 | -2.089 | -2.089 | -2.437 | worse | worse |
| mean_delta | delta/skill_vs_zero | h0 | -0.0090 | -2.776 | -2.776 | -2.270 | worse | worse |
| mean_delta | delta/skill_vs_zero | h1 | +0.0004 | +1.091 | +1.091 | +1.007 | noise | noise |
| mean_delta | delta/skill_vs_zero | h2 | -0.0074 | -2.864 | -2.865 | -2.281 | worse | worse |
| class_prior | direction/brier | h0 | +0.0002 | +0.995 | +0.995 | +0.906 | noise | noise |
| class_prior | direction/brier | h1 | +0.0002 | +0.855 | +0.855 | +0.787 | noise | noise |
| class_prior | direction/brier | h2 | +0.0002 | +0.949 | +0.949 | +0.824 | noise | noise |
| class_prior | direction/acc | h0 | +0.0127 | +0.563 | +0.563 | +0.503 | noise | noise |
| class_prior | direction/acc | h1 | +0.0018 | +0.068 | +0.068 | +0.057 | noise | noise |
| class_prior | direction/acc | h2 | +0.0060 | +0.206 | +0.206 | +0.211 | noise | noise |
| const_var | variance/crps | h0 | +2.4282 | +6.184 | +6.185 | +2.167 | better | better |
| const_var | variance/crps | h1 | +2.9296 | +6.751 | +6.751 | +2.547 | better | better |
| const_var | variance/crps | h2 | +2.4964 | +4.630 | +4.630 | +2.082 | better | better |
| const_var | variance/nll | h0 | +0.0773 | +5.550 | +5.550 | +2.706 | better | better |
| const_var | variance/nll | h1 | +0.0705 | +5.303 | +5.303 | +2.743 | better | better |
| const_var | variance/nll | h2 | +0.0599 | +4.706 | +4.706 | +2.528 | better | better |
| logreg_lags | direction/brier | h0 | -0.0005 | -0.455 | -0.455 | -0.527 | noise | noise |
| logreg_lags | direction/brier | h1 | -0.0007 | -0.706 | -0.706 | -0.871 | noise | noise |
| logreg_lags | direction/brier | h2 | -0.0008 | -1.085 | -1.085 | -0.871 | noise | noise |
| logreg_lags | direction/acc | h0 | -0.0172 | -1.279 | -1.279 | -0.842 | noise | noise |
| logreg_lags | direction/acc | h1 | -0.0295 | -1.967 | -1.967 | -1.394 | worse | noise |
| logreg_lags | direction/acc | h2 | -0.0286 | -1.423 | -1.423 | -1.467 | noise | noise |
| contrarian | direction/brier | h0 | -0.0002 | -0.258 | -0.258 | -0.295 | noise | noise |
| contrarian | direction/brier | h1 | -0.0014 | -1.791 | -1.791 | -2.195 | noise | worse |
| contrarian | direction/brier | h2 | -0.0012 | -2.483 | -2.483 | -2.686 | worse | worse |
| contrarian | direction/acc | h0 | -0.0217 | -1.598 | -1.598 | -1.173 | noise | noise |
| contrarian | direction/acc | h1 | -0.0409 | -2.338 | -2.338 | -1.564 | worse | noise |
| contrarian | direction/acc | h2 | -0.0466 | -1.852 | -1.852 | -2.213 | noise | worse |
| rv_gauss | variance/crps | h0 | -0.3736 | -1.288 | -1.288 | -1.500 | noise | noise |
| rv_gauss | variance/crps | h1 | +0.0776 | +0.197 | +0.197 | +0.178 | noise | noise |
| rv_gauss | variance/crps | h2 | -0.7206 | -1.329 | -1.329 | -1.056 | noise | noise |
| rv_gauss | variance/nll | h0 | +0.0329 | +1.587 | +1.588 | +2.311 | noise | better |
| rv_gauss | variance/nll | h1 | +0.0392 | +1.504 | +1.504 | +2.177 | noise | better |
| rv_gauss | variance/nll | h2 | +0.0268 | +0.973 | +0.973 | +2.078 | noise | better |
| har | variance/crps | h0 | +0.5553 | +1.790 | +1.790 | +1.479 | noise | noise |
| har | variance/crps | h1 | +2.0036 | +4.446 | +4.446 | +2.651 | better | better |
| har | variance/crps | h2 | +2.7252 | +4.124 | +4.124 | +2.613 | better | better |
| har | variance/nll | h0 | +0.0219 | +2.735 | +2.735 | +2.076 | better | better |
| har | variance/nll | h1 | +0.0377 | +3.836 | +3.837 | +2.562 | better | better |
| har | variance/nll | h2 | +0.0474 | +4.135 | +4.135 | +2.713 | better | better |

51 DM cells; 7 change their verdict. Median |new z| / |old z| (cells with |old z| > 0.5): 0.813. Wall time 354.3 s.

Cells whose verdict changes:

- logreg_lags direction/acc h1: worse -> noise (old -1.967, new -1.394)
- contrarian direction/brier h1: noise -> worse (old -1.791, new -2.195)
- contrarian direction/acc h1: worse -> noise (old -2.338, new -1.564)
- contrarian direction/acc h2: noise -> worse (old -1.852, new -2.213)
- rv_gauss variance/nll h0: noise -> better (old +1.588, new +2.311)
- rv_gauss variance/nll h1: noise -> better (old +1.504, new +2.177)
- rv_gauss variance/nll h2: noise -> better (old +0.973, new +2.078)
