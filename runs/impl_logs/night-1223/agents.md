# The agents of the night of 2026-12-23 (D-088)

From the harness's own notices. Tokens: the largest value the harness reported for the agent. Minutes: its working time,
waits for memory included, one number per run (a second number is a repair round or a follow-up). Model and effort are in
`.claude/agents/<role>.md`. The verdicts are in each item's BACKLOG line.

| role | agents | tokens | minutes |
|---|---|---|---|
| qa-deep | 20 | 5,774,980 | 1,814 |
| implementer | 19 | 5,578,393 | 3,081 |
| qa | 19 | 5,043,339 | 1,647 |
| implementer-maths | 14 | 4,395,972 | 3,927 |
| experimenter-maths | 1 | 350,954 | 196 |
| all | 73 | 21,143,638 | 10,665 |

| agent | role | tokens | minutes |
|---|---|---|---|
| NT-423(1) GPU timing and NT-434 | experimenter-maths | 350,954 | 196 |
| Implement NT-387 masked-step diagnostics | implementer-maths | 342,004 | 227 |
| Implement NT-045 one home per figure | implementer | 322,536 | 20 |
| Implement NT-127 DM test bandwidth | implementer-maths | 159,770 | 200 |
| Implement leaderboard batch NT-168/171/364 | implementer | 338,277 | 76+89+64 |
| Implement NT-103 epoch selection switch | implementer-maths | 365,502 | 202+61 |
| Implement NT-016 and NT-409 backtest data | implementer | 274,558 | 105 |
| Implement NT-315 seed ensembles in the engine | implementer-maths | 362,628 | 275+73 |
| Implement NT-320 unsigned-target head | implementer-maths | 262,510 | 273 |
| QA NT-045 one home per figure | qa | 272,333 | 380 |
| Fix figure crashes NT-139 and NT-213 | implementer | 274,864 | 57 |
| Implement stability harness batch NT-209/206/208 | implementer | 146,486 | 199 |
| Implement CI batch NT-055/056/132/375/348 | implementer | 366,117 | 134 |
| Implement indicator views NT-403 and NT-058 | implementer-maths | 353,178 | 459 |
| Implement indicator numerics NT-392/394/136 | implementer-maths | 264,683 | 269 |
| Implement loss-term maths NT-126/135/089/090 | implementer-maths | 353,712 | 445+32 |
| Implement preflight batch NT-380/386/363/402 | implementer-maths | 308,183 | 408+26 |
| Implement monitor batch NT-382/391/431/429/366/383 | implementer-maths | 241,819 | 231 |
| Implement NT-193 purge gap and NT-130 pins | implementer | 361,522 | 52+74 |
| Implement machine gate batch NT-169/428/439 | implementer | 350,416 | 110+37 |
| Implement tests batch NT-376/339/346/379/317 | implementer | 363,218 | 316 |
| QA NT-168, NT-171, NT-364 leaderboard batch | qa | 264,957 | 120+88+15 |
| QA NT-139 and NT-213 variance figure | qa | 241,524 | 80 |
| QA tail_reversal_s1, hardest look | qa-deep | 349,063 | 26+15+6 |
| QA seriesnet_s1 and long_linear_s1 | qa-deep | 290,843 | 64+26 |
| QA NT-016 and NT-409 backtest data | qa | 237,987 | 86 |
| Implement backtest engine batch NT-081/145/146/150/149 | implementer | 295,883 | 141+29 |
| Implement NT-441 and NT-437 (1)(2) comparator | implementer-maths | 357,732 | 262 |
| QA NT-169, NT-428, NT-439 machine gate | qa | 329,774 | 52+41 |
| QA CI batch NT-055/056/132/375/348 | qa | 238,182 | 36 |
| Implement figures batch NT-023/021/022 | implementer | 347,089 | 298+51 |
| Implement light test tiers NT-131 and NT-128 | implementer | 250,845 | 122 |
| Implement figures batch NT-020 and NT-443 | implementer | 355,886 | 226 |
| QA NT-193 purge gap and NT-130 pins | qa | 311,334 | 77 |
| QA NT-434 clip share and NT-423 (1) timing | qa-deep | 352,338 | 182 |
| QA NT-127 Diebold-Mariano rule | qa-deep | 295,274 | 201 |
| QA NT-103 epoch selection switch | qa-deep | 350,716 | 192 |
| Implement notebook tooling batch NT-343/138/161 | implementer | 257,512 | 236+50 |
| QA NT-387 masked-step diagnostics | qa-deep | 350,193 | 175 |
| QA stability harness batch NT-209/206/208 | qa | 339,718 | 159 |
| QA NT-081 backtest engine batch | qa | 365,659 | 32+14 |
| Implement test pins NT-129 and NT-170 | implementer | 312,875 | 115 |
| QA NT-441 and NT-437 comparator | qa-deep | 300,421 | 62+42 |
| Implement study engine options NT-063/324/437(3) | implementer-maths | 368,104 | 100 |
| QA NT-315 seed ensembles in the engine | qa-deep | 348,368 | 92 |
| QA NT-320 unsigned-target head | qa-deep | 226,945 | 107 |
| QA NT-382 monitor batch | qa-deep | 127,740 | 90 |
| Implement interval toolkit NT-446 and NT-015 | implementer-maths | 302,459 | 184+30 |
| QA NT-392 indicator numerics batch | qa-deep | 349,298 | 101 |
| QA light test tiers NT-131/128/447 | qa | 281,703 | 41 |
| QA policynet_s1 trading network study | qa-deep | 305,962 | 16+1 |
| QA unseen_days_s2 and freshness_s1 studies | qa-deep | 259,588 | 16 |
| Implement strategy-parameter batch NT-151/079/057/468 | implementer | 222,434 | 97+56 |
| Implement scoring record gaps NT-470 | implementer | 254,925 | 56 |
| Implement screen protection batch NT-091/093/436 | implementer | 280,014 | 99+44 |
| Implement stored-cell identity batch NT-172/442/158 | implementer | 202,936 | 128 |
| QA NT-129 pins and NT-170 look-ahead guard | qa | 212,138 | 43 |
| QA NT-063/324/437(3) study engine options | qa-deep | 318,926 | 60 |
| QA NT-020 and NT-443 analytics figures | qa | 117,131 | 52 |
| QA NT-438 and NT-319 (1) variance calibration | qa-deep | 308,968 | 56 |
| QA NT-446 and NT-015 interval toolkit | qa-deep | 330,614 | 46+23+1 |
| QA NT-403 and NT-058 indicator views | qa-deep | 119,457 | 56 |
| QA NT-343/138/161/462 notebook tooling batch | qa | 290,413 | 48+17+15 |
| QA NT-151/079/057/468 strategy parameters batch | qa | 343,007 | 41+26 |
| QA NT-091/093/436 screen batch | qa | 249,037 | 41+21 |
| Implement NT-444 per-group clip rule | implementer-maths | 353,688 | 170 |
| QA NT-380/386/363/402/440 preflight batch | qa-deep | 303,788 | 54+16 |
| QA NT-126/135/089/090 loss-term maths | qa-deep | 276,099 | 52 |
| QA NT-172/442/158 stored-cell batch | qa | 231,856 | 47 |
| QA NT-023/021/022/211 figures batch | qa | 283,119 | 37+5 |
| QA NT-481 masked epoch selection | qa-deep | 210,379 | 36 |
| QA NT-478 seed-ensemble leftovers | qa | 218,417 | 23 |
| QA of the executed notebooks 01-10 | qa | 215,050 | 10 |
