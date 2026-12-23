# NT-446: how large each interval's size is when volatility regimes last, and the rule each one uses now

**What.** NT-127 found that the report's Diebold-Mariano cells rejected a true null far too often when volatility
regimes outlast a short HAC lag, and fixed them with batch means over contiguous chunks. NT-446 measures the size of
every remaining interval of the report and the figures under two null designs and four block lengths, and picks each
interval's rule by a selection rule written down before the first draw.

**Pre-registration.** The designs, the block lengths, the candidates per interval and the selection rule are the
docstring of `interval_rule_study.py`, committed in 0347727f (06:32) before any draw, together with toolkit helpers that
nothing called yet. The docstring is byte-identical at the branch head (checked with `ast.get_docstring` at both
commits). The later commits to the script (5ba70d5e, fa5699ee) only split the draws over processes and make the
workers lean.

**Designs** (the docstring has the details). `sim`: NT-127's simulator, 1-minute returns with Student t(5)
innovations and a two-component log-volatility (AR 0.99 and 0.999) fitted to the bundled file's persistence.
`real`: the verifier's design in QA of NT-127, disjoint blocks of the long BTC/USDT file from 2018-01-01 with their
real overlapping 15-bar targets as returns. In both, every block gets forecasts that carry no information about the
target (persistent AR(1) noise, phi 0.995, around the trailing realised volatility for sigma). The truth an interval
should cover is 0 for a paired comparison or a signal-free correlation, and for a band of a mean the population
value, pooled over every block of the design at that length. Lengths 1,500, 3,000, 7,236 (the reference test block)
and 14,851 bars (the timed layout's out-of-sample block); 200 draws per cell (120 at 14,851); seed 446. Size: the
share of draws (for a binned band, of draw x bin pairs) in which the 95% interval misses its truth; the Monte Carlo sd
at a true 0.05 is about 0.015 at 200 draws. Power (boot_z): the share of z >= 1.96 in the power designs, where the
forecast does carry information.

**The selection rule** (verbatim in the docstring):

1. a candidate passes at a length when its size is at most 0.08 in both designs (RMS: sim only);
2. today's rule stays where it passes at 7,236 and 14,851;
3. otherwise the passing candidate with the best power (boot_z) or the narrowest median half-width wins, and the
   chunk rule is preferred within 0.02 of power or 10% of width;
4. below the shortest length where the chosen rule passes, the cell or band says "not resolved";
5. when no candidate passes at 7,236 and 14,851, today's rule stays and the figure or report says that its size is not
   held.

## What changed in the code (branch nt-446)

| interval | where | chosen | by | what the reader sees |
|---|---|---|---|---|
| ranked-metric z (MCC, AUC, balanced accuracy, EV, corr, PIT KS, var / err^2 Spearman) | `evaluation/report.py` | delete-a-chunk jackknife over NT-127's chunks, t on K - 1 df as the normal z | rule 3 | "chunk z"; no z on a block under 1,440 bars ("not resolved") |
| ECE in the same table | `evaluation/report.py` | no z | not pre-registered (below) | "not resolved (no noise test)" |
| rank-correlation difference (head against realised volatility) | `analytics_variance.py` | delete-a-chunk jackknife | rule 3 | "ρ difference: chunk t, K chunks" or "not resolved" |
| reliability bars | `metrics/statistics.reliability_bins`, the one function of `calibration_plots.reliability_table` and `analytics_direction.reliability_rows` | the direction figure's clusters of max(80, 2h) bars | rule 2 | the calibration explorer's bars are wider than its HAC band was |
| decile means | `analytics_delta.py` | Newey-West, lag 2h | rule 2 | unchanged |
| confidence gap | `analytics_confidence.py` | 80-bar moving-block bootstrap | rule 2 | unchanged |
| skill, correlation band, RMS per sigma bin, PIT band, tail ratios, rolling coverage | `analytics_delta.py`, `analytics_variance.py`, `analytics_tables.py` | today's rules | rule 5 | each subtitle says the bands are too narrow when volatility regimes last |

The PIT band of the variance figure is drawn per bin since NT-015 (3), from each bin's own Bartlett factor, so the edge
bins, whose hits come in bursts, get the wider band they need; its size is still not held (rule 5).

## Deviations and readings (not pre-registered)

1. **The first run was stopped and its results lost.** The study started at 06:40 with 8 processes that imported
   TensorFlow through the package (about 1.7 GB each, 15 GB in all) and held the machine's memory gate for every
   other agent; at the coordinator's request it was stopped at about 07:05. The restarted study (fa5699ee) runs workers
   that import only numpy, scipy and the statistics functions, with the real bars memory-mapped (peak 0.21-0.34 GB per
   worker, TensorFlow absent, checked in each worker's log). Nothing of the first run's draws is used.
2. **The code under study** is `git archive fa5699ee src`, exported beside the scratch folder: "today's rules" are
   imported by name and the worktree was being edited meanwhile.
3. **A second pool** of 3 processes (07:44) took tasks that the main pool had not started, through the same partial
   files (`run_task` skips a finished task). The draws, seeds and the task split are the pre-registered ones.
4. **boot_z is one interval across its five metrics:** its size in the rule is the largest of the five metrics' sizes
   (`study_tables.py` `size_of`).
5. **ECE gets no z.** The delete-a-chunk jackknife cannot test ECE, a sum of absolute values: on the newest stored run
   (criterion 4) its jackknife se was 0.00 to 0.29 times the bootstrap se on four of nine cells, and class_prior h0 read
   z +10.8 against +0.8 under the bootstrap. This decision was made after the re-scoring, not by the selection rule;
   the study's boot_z candidates did not include ECE.
6. **Truths of the binned estimands.** For the RMS per sigma bin and the real design's PIT and tail rates, the truth
   is pooled over the draws of a design and length, so it mixes regimes and years; part of their "size not held" may
   come from that definition rather than from the interval. The rule-5 outcome for them does not depend on it: no
   candidate came near 0.08.
7. **Where chunks also fail.** In a seeded check (`tests/test_interval_toolkit.py`) 723-bar chunks hold about 0.06
   when a phi-0.995 component carries half the long-run variance, but reach 0.08-0.10 when it carries 80-97%
   (Bartlett with a lag of 2 x 15 bars: 0.32-0.56). The chunk rule is the best of the candidates, not exact.

## Results

The tables below are `study_tables.py` applied to `interval_rule_study.json` (every draw of every cell). "-" marks a
candidate the design does not define (RMS on the real design).

### boot_z (the report's ranked metrics): size at a nominal 5% (bold: above 0.08)

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| auc, MBB 80 | 0.075 | 0.070 | 0.070 | 0.067 | 0.060 | 0.070 | 0.045 | 0.025 |
| auc, MBB 720 | **0.325** | **0.090** | **0.090** | **0.092** | **0.230** | **0.130** | 0.065 | 0.042 |
| auc, chunks | 0.055 | 0.020 | 0.045 | 0.067 | 0.045 | 0.035 | 0.035 | 0.050 |
| mcc, MBB 80 | **0.100** | **0.085** | 0.055 | 0.050 | 0.075 | 0.080 | 0.065 | 0.025 |
| mcc, MBB 720 | **0.290** | **0.135** | 0.070 | **0.083** | **0.305** | **0.190** | **0.115** | 0.033 |
| mcc, chunks | 0.080 | 0.020 | 0.045 | 0.033 | 0.035 | 0.070 | 0.065 | 0.033 |
| corr, MBB 80 | **0.120** | **0.115** | 0.050 | 0.067 | 0.075 | 0.080 | 0.060 | 0.050 |
| corr, MBB 720 | **0.285** | **0.205** | 0.080 | **0.083** | **0.240** | **0.160** | **0.110** | **0.083** |
| corr, chunks | 0.070 | 0.060 | 0.040 | 0.050 | 0.045 | 0.060 | 0.050 | 0.050 |
| corr_var_err2_spearman, MBB 80 | 0.060 | **0.095** | **0.105** | 0.075 | 0.075 | 0.070 | **0.115** | **0.108** |
| corr_var_err2_spearman, MBB 720 | **0.270** | **0.130** | **0.100** | 0.033 | **0.255** | **0.085** | **0.095** | 0.042 |
| corr_var_err2_spearman, chunks | 0.055 | 0.030 | 0.065 | 0.008 | 0.060 | 0.040 | 0.025 | 0.033 |
| pit_ks, MBB 80 | **0.120** | 0.060 | **0.090** | **0.117** | **0.245** | **0.190** | **0.155** | **0.267** |
| pit_ks, MBB 720 | **0.225** | 0.080 | 0.015 | 0.025 | **0.320** | **0.130** | **0.085** | 0.075 |
| pit_ks, chunks | 0.055 | 0.030 | 0.015 | 0.033 | 0.070 | 0.060 | 0.055 | 0.067 |

### boot_z: power (share of z >= 1.96 in the power designs)

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| auc, MBB 80 | 0.225 | 0.245 | 0.480 | 0.692 | 0.250 | 0.305 | 0.565 | 0.917 |
| auc, MBB 720 | 0.410 | 0.320 | 0.545 | 0.700 | 0.435 | 0.425 | 0.645 | 0.900 |
| auc, chunks | 0.075 | 0.085 | 0.410 | 0.583 | 0.085 | 0.190 | 0.515 | 0.800 |
| mcc, MBB 80 | 0.185 | 0.180 | 0.390 | 0.583 | 0.225 | 0.225 | 0.490 | 0.783 |
| mcc, MBB 720 | 0.365 | 0.300 | 0.475 | 0.567 | 0.465 | 0.360 | 0.555 | 0.783 |
| mcc, chunks | 0.060 | 0.090 | 0.350 | 0.467 | 0.055 | 0.140 | 0.415 | 0.692 |
| corr, MBB 80 | 0.565 | 0.690 | 0.890 | 0.975 | 0.645 | 0.795 | 0.895 | 0.983 |
| corr, MBB 720 | 0.740 | 0.750 | 0.895 | 0.967 | 0.800 | 0.840 | 0.915 | 0.975 |
| corr, chunks | 0.105 | 0.365 | 0.760 | 0.942 | 0.185 | 0.500 | 0.840 | 0.925 |
| corr_var_err2_spearman, MBB 80 | 0.735 | 0.975 | 1.000 | 1.000 | 0.585 | 0.800 | 0.980 | 1.000 |
| corr_var_err2_spearman, MBB 720 | 0.865 | 0.980 | 1.000 | 1.000 | 0.760 | 0.840 | 0.980 | 1.000 |
| corr_var_err2_spearman, chunks | 0.160 | 0.610 | 1.000 | 1.000 | 0.110 | 0.400 | 0.960 | 1.000 |
| pit_ks, MBB 80 | 0.070 | 0.305 | 0.900 | 1.000 | 0.210 | 0.365 | 0.670 | 0.700 |
| pit_ks, MBB 720 | 0.220 | 0.170 | 0.540 | 0.958 | 0.275 | 0.255 | 0.500 | 0.633 |
| pit_ks, chunks | 0.020 | 0.000 | 0.160 | 0.442 | 0.020 | 0.040 | 0.320 | 0.508 |

### reliability: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| HAC lag h | **0.141** / 0.1839 | **0.121** / 0.1360 | **0.101** / 0.0906 | **0.098** / 0.0640 | **0.115** / 0.1834 | **0.091** / 0.1359 | 0.080 / 0.0909 | **0.081** / 0.0633 |
| clusters max(80, 2h) | **0.144** / 0.1863 | **0.114** / 0.1450 | 0.077 / 0.1005 | 0.068 / 0.0717 | **0.140** / 0.1789 | **0.092** / 0.1404 | 0.070 / 0.0960 | 0.066 / 0.0682 |
| chunks | 0.001 / 0.7953 | 0.054 / 0.2227 | 0.074 / 0.1142 | 0.062 / 0.0817 | 0.000 / 0.7668 | 0.046 / 0.2118 | 0.077 / 0.1061 | 0.073 / 0.0739 |

### decile_mean: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| NW lag 2h | **0.112** / 0.0009 | **0.083** / 0.0008 | 0.070 / 0.0005 | 0.062 / 0.0004 | **0.086** / 0.0008 | 0.075 / 0.0007 | 0.068 / 0.0005 | 0.073 / 0.0004 |
| chunks | 0.000 / 0.0042 | 0.048 / 0.0012 | 0.054 / 0.0006 | 0.058 / 0.0004 | 0.000 / 0.0040 | 0.037 / 0.0011 | 0.057 / 0.0005 | 0.053 / 0.0004 |

### skill: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| NW lag 2h | **0.095** / 0.0356 | **0.105** / 0.0257 | **0.085** / 0.0188 | **0.125** / 0.0143 | **0.105** / 0.0344 | 0.080 / 0.0271 | 0.070 / 0.0193 | 0.067 / 0.0150 |
| chunks | 0.060 / 0.1470 | 0.065 / 0.0333 | **0.085** / 0.0205 | 0.058 / 0.0168 | 0.045 / 0.1159 | **0.090** / 0.0370 | **0.120** / 0.0190 | **0.108** / 0.0157 |

### corr: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| Bartlett design effect | **0.085** / 0.1782 | 0.080 / 0.1327 | **0.100** / 0.0857 | **0.167** / 0.0616 | 0.050 / 0.1653 | **0.085** / 0.1253 | **0.110** / 0.0829 | **0.133** / 0.0584 |
| chunks | 0.065 / 0.7107 | **0.100** / 0.1691 | **0.100** / 0.1017 | **0.083** / 0.0800 | 0.050 / 0.5449 | **0.100** / 0.1593 | **0.130** / 0.0869 | 0.075 / 0.0692 |

### pit: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| mean Bartlett factor 3h | **0.094** / 0.0183 | **0.081** / 0.0132 | **0.089** / 0.0086 | **0.095** / 0.0060 | **0.135** / 0.0184 | **0.171** / 0.0131 | **0.254** / 0.0086 | **0.379** / 0.0060 |
| Bartlett factor 3h per bin | **0.111** / 0.0159 | **0.092** / 0.0113 | **0.089** / 0.0073 | **0.104** / 0.0051 | **0.166** / 0.0159 | **0.200** / 0.0113 | **0.281** / 0.0073 | **0.417** / 0.0051 |
| chunks per bin | 0.058 / 0.0805 | 0.054 / 0.0186 | 0.059 / 0.0091 | 0.062 / 0.0065 | 0.065 / 0.0805 | **0.103** / 0.0195 | **0.201** / 0.0093 | **0.304** / 0.0068 |

### tails: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| Wilson, Bartlett factor 3h | **0.245** / 0.0418 | **0.202** / 0.0300 | **0.217** / 0.0198 | **0.281** / 0.0138 | **0.245** / 0.0385 | **0.305** / 0.0275 | **0.410** / 0.0183 | **0.575** / 0.0128 |
| Wilson, chunk factor, t | 0.005 / 0.2723 | 0.047 / 0.0633 | **0.085** / 0.0313 | **0.097** / 0.0232 | 0.005 / 0.2339 | **0.108** / 0.0486 | **0.233** / 0.0244 | **0.411** / 0.0174 |

### coverage: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| Bartlett factor 3h | **0.213** / 0.0895 | **0.183** / 0.0921 | **0.166** / 0.0933 | **0.208** / 0.0942 | **0.215** / 0.0807 | **0.183** / 0.0813 | **0.163** / 0.0852 | **0.175** / 0.0849 |
| Bartlett factor over the window | **0.195** / 0.0891 | **0.102** / 0.1100 | 0.070 / 0.1238 | 0.055 / 0.1285 | **0.249** / 0.0667 | **0.160** / 0.0844 | **0.108** / 0.0950 | **0.120** / 0.1010 |

### rms: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 |
|---|---|---|---|---|
| circular bootstrap 3h | **0.461** / 0.2487 | **0.477** / 0.2095 | **0.464** / 0.1646 | **0.428** / 0.1236 |
| chunks | **0.102** / 1.5781 | **0.291** / 0.3961 | **0.328** / 0.2274 | **0.295** / 0.1796 |

### rank_diff: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| circular bootstrap 200 | **0.085** / 0.1104 | **0.085** / 0.0810 | **0.105** / 0.0512 | 0.058 / 0.0366 | **0.090** / 0.1025 | 0.075 / 0.0808 | **0.105** / 0.0546 | **0.092** / 0.0361 |
| chunks | 0.035 / 0.5701 | 0.050 / 0.1543 | 0.070 / 0.0662 | 0.008 / 0.0457 | 0.075 / 0.4882 | 0.060 / 0.1416 | 0.025 / 0.0704 | 0.033 / 0.0492 |

### confidence_gap: size (bold: above 0.08) / median half-width

| candidate | sim 1500 | sim 3000 | sim 7236 | sim 14851 | real 1500 | real 3000 | real 7236 | real 14851 |
|---|---|---|---|---|---|---|---|---|
| MBB 80 percentile | 0.065 / 0.1464 | 0.080 / 0.1029 | 0.040 / 0.0681 | 0.050 / 0.0489 | **0.100** / 0.1383 | 0.060 / 0.1010 | 0.065 / 0.0662 | 0.025 / 0.0458 |
| chunks | 0.045 / 0.6982 | 0.035 / 0.1632 | 0.050 / 0.0798 | 0.067 / 0.0590 | 0.060 / 0.7019 | 0.040 / 0.1436 | 0.055 / 0.0753 | 0.033 / 0.0521 |

### The selection rule applied

| interval | chosen | why | resolved from (bars) |
|---|---|---|---|
| boot_z | chunks | rule 3: the passing candidate with the best power / width | 1500 |
| reliability | clusters max(80, 2h) | rule 2: today's rule passes at 7,236 and 14,851 | 7236 |
| decile_mean | NW lag 2h | rule 2: today's rule passes at 7,236 and 14,851 | 7236 |
| skill | NW lag 2h | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| corr | Bartlett design effect | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| pit | mean Bartlett factor 3h | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| tails | Wilson, Bartlett factor 3h | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| coverage | Bartlett factor 3h | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| rms | circular bootstrap 3h | rule 5: no candidate passes at 7,236 and 14,851; size not held | never |
| rank_diff | chunks | rule 3: the passing candidate with the best power / width | 1500 |
| confidence_gap | MBB 80 percentile | rule 2: today's rule passes at 7,236 and 14,851 | 3000 |

Truths (pooled per design and length):

- real|14851: draws 120, cpu 4525.4 s, truths {"up_rate": 0.502719419702074, "mean_y": 1.000235238654892e-05, "skill": -0.011652715910096312, "coverage": 0.8967353489102866, "tails": [0.2542999349089848, 0.06629744349426525, 0.023681906942293447], "pit_edge_centre": [0.05193028527820798, 0.06527955468767535, 0.0507126343905012]}
- real|1500: draws 200, cpu 660.0 s, truths {"up_rate": 0.50510398778859, "mean_y": -1.1006388838753863e-05, "skill": -0.012471295828972773, "coverage": 0.89816, "tails": [0.25347333333333333, 0.06548333333333334, 0.023506666666666665], "pit_edge_centre": [0.050223333333333335, 0.06524333333333333, 0.051223333333333336]}
- real|3000: draws 200, cpu 1551.0 s, truths {"up_rate": 0.5031474069916857, "mean_y": 1.2274514089063203e-05, "skill": -0.008281650005445673, "coverage": 0.8949483333333333, "tails": [0.259515, 0.06717833333333334, 0.023421666666666667], "pit_edge_centre": [0.05243, 0.06455166666666666, 0.05192]}
- real|7236: draws 200, cpu 3643.0 s, truths {"up_rate": 0.5058349615307426, "mean_y": 3.141048436869552e-05, "skill": -0.009264402821593354, "coverage": 0.8936346047540077, "tails": [0.2607780541735766, 0.06838584853510227, 0.024074074074074074], "pit_edge_centre": [0.05239289662797125, 0.06409825870646767, 0.05332296849087894]}
- sim|14851: draws 120, cpu 4488.7 s, truths {"up_rate": 0.5013166232582457, "mean_y": 8.744797001423545e-06, "skill": -0.009649356781546325, "coverage": 0.8574400152627208, "tails": [0.33455603438601217, 0.08815399636388122, 0.023529279734249096], "pit_edge_centre": [0.07077637869503738, 0.051538055798711645, 0.07173983794581734]}
- sim|1500: draws 200, cpu 808.3 s, truths {"up_rate": 0.4975476638271195, "mean_y": -2.1009281864532574e-05, "skill": -0.007330622109852802, "coverage": 0.8598766666666666, "tails": [0.32917, 0.08607666666666666, 0.022173333333333333], "pit_edge_centre": [0.07150666666666666, 0.05259, 0.06860666666666666]}
- sim|3000: draws 200, cpu 1514.6 s, truths {"up_rate": 0.4959759920840521, "mean_y": -2.6900120880781984e-05, "skill": -0.009984088941847213, "coverage": 0.857805, "tails": [0.33165, 0.08777333333333333, 0.024033333333333334], "pit_edge_centre": [0.07213833333333333, 0.05229333333333333, 0.07001666666666667]}
- sim|7236: draws 200, cpu 3574.6 s, truths {"up_rate": 0.5021990769015634, "mean_y": 1.4302354893121607e-05, "skill": -0.010684584411726483, "coverage": 0.8590796019900497, "tails": [0.33132946379215034, 0.08727473742399115, 0.023099778883360973], "pit_edge_centre": [0.06989427860696518, 0.05211788280818132, 0.07100815367606413]}

## Where the code does not yet follow the rule

1. **Rule 4 for the three intervals that rule 2 kept.** The reliability bars (clusters of max(80, 2h) bars) and the
   decile means (Newey-West) pass only from 7,236 bars on (at 3,000 bars: reliability 0.114 / 0.092, decile means 0.083
   in the sim design), and the confidence gap (80-bar moving-block bootstrap) from 3,000 bars on (real 1,500: 0.100).
   Rule 4 says that below those lengths they read "not resolved". The branch does not do that yet: they still draw an
   interval on shorter blocks. The reference test block (7,236 bars) and the timed layout's block (14,851) are not
   affected; the 6-hour screen layout and other short blocks are.
2. **The PIT band per bin (NT-015 (3)) against rule 5.** NT-015 (3) asks for a band per bin. On the real design the
   per-bin Bartlett band's size is higher than the mean-factor band's (0.166-0.417 against 0.135-0.379); both fail, so
   rule 5 alone would keep the mean-factor band. The branch draws the per-bin band, as NT-015 (3) requires, and the
   subtitle says that its size is not held.
3. **The chunk rule at 1,440-1,499 bars.** The chunk intervals have a z from 1,440 bars on (two chunks of 720); the
   study measured them from 1,500. Both lengths give the same rule (two chunks, a t on 1 df), so this reads the 1,500-bar
   measurement as covering it.
