# The agents of the night of 2026-12-23 (D-088)

From the harness's own notices. Tokens: the largest value the harness reported for the agent, all its rounds
included. Minutes: its working time, waits for memory included, one number per run (a second number is a repair
round or a follow-up). Model and effort are in `.claude/agents/<role>.md`.

| role | agents | tokens | minutes |
|---|---|---|---|
| qa-deep | 21 | 6,051,967 | 1,848 |
| implementer | 19 | 5,578,393 | 3,081 |
| qa | 19 | 5,043,339 | 1,647 |
| implementer-maths | 14 | 4,395,972 | 3,981 |
| experimenter-maths | 1 | 350,954 | 196 |
| all | 74 | 21,420,625 | 10,753 |

## By work

One row per branch; the hub reads this table (`docs/hub/model.py`, NT-518). A verdict stands for one round of QA, in
order; the reports are in `D:/Разобрать/nt/nt_scratch_1223/qa*/`.

| item | implementer | QA rounds |
|---|---|---|
| NT-016 | implementer: 275k (with NT-409) | qa: 238k, PASS |
| NT-020 | implementer: 356k (with NT-443) | qa: 117k, PASS |
| NT-023 | implementer: 347k (with NT-021, 022, 211) | qa: 283k, FAIL, PASS |
| NT-045 | implementer: 323k | qa: 272k, PASS |
| NT-055 | implementer: 366k (with NT-056, 132, 375, 348) | qa: 238k, PASS |
| NT-063 | implementer-maths: 368k (with NT-324, 437 (3)) | qa-deep: 319k, PASS |
| NT-081 | implementer: 296k (with NT-145, 146, 149, 150) | qa: 366k, FAIL, PASS |
| NT-091 | implementer: 280k (with NT-093, 436) | qa: 249k, FAIL, PASS |
| NT-103 | implementer-maths: 366k (with NT-481 (the same author)) | qa-deep: 351k, PASS |
| NT-126 | implementer-maths: 354k (with NT-135, 089, 090) | qa-deep: 276k, PASS |
| NT-127 | implementer-maths: 160k | qa-deep: 295k, PASS |
| NT-129 | implementer: 313k (with NT-170) | qa: 212k, PASS |
| NT-131 | implementer: 251k (with NT-128, 447, 461) | qa: 282k, PASS |
| NT-139 | implementer: 275k (with NT-213) | qa: 242k, PASS |
| NT-151 | implementer: 222k (with NT-079, 057, 468, 500) | qa: 343k, PASS, PASS |
| NT-168 | implementer: 338k (with NT-171, 364, 445) | qa: 265k, FAIL, PASS, PASS |
| NT-169 | implementer: 350k (with NT-428, 439) | qa: 330k, FAIL, PASS |
| NT-172 | implementer: 203k (with NT-442, 158) | qa: 232k, PASS |
| NT-193 | implementer: 362k (with NT-130) | qa: 311k, PASS |
| NT-209 | implementer: 146k (with NT-206, 208) | qa: 340k, PASS |
| NT-315 | implementer-maths: 363k (with NT-478 (the same author)) | qa-deep: 348k, PASS |
| NT-320 | implementer-maths: 263k | qa-deep: 227k, PASS |
| NT-343 | implementer: 258k (with NT-138, 161, 462) | qa: 290k, FAIL, FAIL, PASS |
| NT-376 | implementer: 363k (with NT-317, 339, 346, 379) | lead-verified |
| NT-380 | implementer-maths: 308k (with NT-386, 363, 402, 440) | qa-deep: 304k, FAIL, PASS |
| NT-382 | implementer-maths: 242k (with NT-366, 383, 391, 429, 431) | qa-deep: 128k, FAIL on one point (its SPEC's windows) |
| NT-387 | implementer-maths: 342k | qa-deep: 350k, PASS |
| NT-392 | implementer-maths: 265k (with NT-394, 136) | qa-deep: 349k, PASS |
| NT-403 | implementer-maths: 353k (with NT-058) | qa-deep: 119k, PASS |
| NT-434 | experimenter-maths: 351k (with NT-423 (1)) | qa-deep: 352k, PASS |
| NT-438 | - (with NT-319 (1); the second session wrote it) | qa-deep: 309k, PASS |
| NT-441 | implementer-maths: 358k (with NT-437 (1)(2)) | qa-deep: 300k, PASS, PASS |
| NT-444 | implementer-maths: 354k | qa-deep: 277k, PASS |
| NT-446 | implementer-maths: 302k (with NT-015) | qa-deep: 331k, FAIL, PASS |
| NT-470 | implementer: 255k | lead-verified |
| NT-478 | - (the author under NT-315) | qa: 218k, PASS |
| NT-481 | - (the author under NT-103) | qa-deep: 210k, FAIL (one test; the lead fixed it, CI green) |
| notebooks | - (01 to 10 executed) | qa: 215k, PASS |
| studies | - (four checks for the second session) | qa-deep: 349k; qa-deep: 291k; qa-deep: 306k; qa-deep: 260k, verdicts in the reports |

## By agent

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
| Implement NT-444 per-group clip rule | implementer-maths | 353,688 | 170+54 |
| QA NT-380/386/363/402/440 preflight batch | qa-deep | 303,788 | 54+16 |
| QA NT-126/135/089/090 loss-term maths | qa-deep | 276,099 | 52 |
| QA NT-172/442/158 stored-cell batch | qa | 231,856 | 47 |
| QA NT-023/021/022/211 figures batch | qa | 283,119 | 37+5 |
| QA NT-481 masked epoch selection | qa-deep | 210,379 | 36 |
| QA NT-478 seed-ensemble leftovers | qa | 218,417 | 23 |
| QA of the executed notebooks 01-10 | qa | 215,050 | 10 |
| QA NT-444 clip rule | qa-deep | 276,987 | 34 |
