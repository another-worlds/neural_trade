# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-05 13:30 (the stage-2 screen of NT-107
and NT-395 finished, both arms leads; NT-407 started; the pause of 2026-12-04 18:50 ended at 05:17)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:** green on d2122560 (run 47523345146), with the merge batch of NT-337, NT-407 and NT-399/400/401 (its suites
  on a96a73e4, whose code equals d2122560: fast 4315 passed, 1 skipped; `-m stability` 49; slow 109 at `-n 8`; ruff
  clean); green on 44332dfe (run 47504944822), with nt107_nt395_s2 merged (the lead's fast suite on 5fc12476: 4254
  passed, 1 skipped; ruff clean); green on 80c41202 (run 47485567829), with NT-406 and NT-404's SPEC; green on 4d604034
  (run 47481572602), with NT-369 merged.
- **The merge batch's suites on 27121459** (NT-369): census 34 passed; fast 4252 passed, 1 skipped; slow 106 passed
  (NT-337's flake did not recur); `-m stability` 49 passed; ruff clean. The lead's fast suite on 8027e1e2 (NT-406):
  4254 passed, 1 skipped.
- **The merge batch's suites on df05b41b** (NT-385 with NT-365 and NT-381; logs in the lead's scratch): census tests
  34 passed; fast 4211 passed, 1 skipped; slow 105 passed and 1 failed, NT-337's recurring load flake, which passes
  alone twice (preflight cache warm and empty); ruff clean. Since NT-374 the tests run in five shards: 10.7-17.3 minutes against 31-57 before. CI on
  31c0c791 failed (run 47251816719): the hub model could not parse this line; 8aa28df9 fixed it.
- **Final suites on fa61730e** (NT-329 and NT-357 merged): fast 4111 passed; slow 63 passed plus 30 census, and one
  load flake that passes alone (NT-337's kind). NT-354, merged after, ran its slow probe tests on its branch.
- **The batch's suites on 5d45614d** (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite 4036 passed; slow suite 64 passed
  plus 30 census tests (D-059); ruff clean. Golden: refactors now verify against the wide record `golden_nt312.npz`.
- **Money (D-084, experiment 1, `runs/experiments/vol_sizing_s1/`):** the default strategy trades 46 times a day with a
  gross edge of 0.48 bps per round trip; at 10 bps per side it loses about half its equity per 10-day block (question
  L). Sizing by predicted volatility cuts risk 7-10% per unit of exposure but does not pay off, and the network's sigma
  is worse than HAR's for it. Experiment 2 (NT-388, `runs/experiments/nt388_big_moves_s1/`): fewer trades, only on
  large predicted moves, does not pay either. No rule reaches 20 bps per round trip; the best, always long on the top
  5% of predicted large moves, makes +4.8 bps, and that is drift. The side is the binding constraint. Stopped at stage 1.
  Experiment 3 (NT-398, `runs/experiments/nt398_hour_holds_s1/`): at 1- and 4-hour holds no price-only side rule clears
  20 bps either (every decided upper bound at most +8 bps); stopped, no GPU stage 2. Across the three: at holds up to 4
  hours no signal the project has pays at 10 bps per side, and the one recurring pattern, long exposure in
  predicted-volatile hours, is one year's drift (NT-396 tests it on 2022-2025 after question B). The stage-2 screen
  of NT-107 and NT-395 (`runs/experiments/nt107_nt395_s2/`) shows the same picture on three network arms: a gross edge
  of 0.37-0.43 bps per trade, and 58.6-64.0% lost per 10-day block at 10 bps per side.
- **Model quality:** the default network is the hygiene bundle (D-073). Its direction is level with a
  13-feature logistic on the same bars, not above it; its variance head loses to HAR and rv_gauss (NT-309). New
  tonight, behind a switch (default unchanged): `WINDOW_NORMALIZER: window_sigma` (NT-107). It removes the input scale
  shift that acc_recheck C1 blamed for the variance head's under-dispersion: test/train input std went from 1.46-2.62
  to 0.88-0.94. Its funnel stage 2 (`nt107_nt395_s2`, 7 Binance folds, 1 seed) passed at its minimum effect: h1
  CRPSS +0.0102 [+0.0027, +0.0178] against +0.010, a lead and not a win; the variance head still trails rv_gauss and
  HAR in every arm. A stage 3 waits for each arm's LR (NT-408) and an owner budget.
- **Training safety (D-074):**
  - **Before training:** the preflight checks the effective config and every knob (NT-325), then the maths at
    initialisation: loss values, units, the gradient census and the one-batch overfit (NT-326). The share part of the
    census is advisory until question K; the floors and every other check block.
  - **During training:** the detectors run (NT-327) with thresholds v2 by default (D-081, NT-333), switchable per run
    (MONITOR_MODE, NT-334). An opt-in v3 adds per-layout overfitting thresholds (NT-357). The per-term gradient probe
    now trains on the GPU (NT-354).
- **Determinism (D-082):** `DETERMINISTIC_GRU` gives bit-identical runs across processes (NT-312), at about +34% per
  step (indicative). Verdict studies use it in every arm; screens, sweeps and the default stay fast.
- **Speed (D-018):** the step was 4.7% slower than on 2026-10-04 (NT-336). NT-355, merged, removes 586 of 23,323 ops
  per training step with every number bit-identical; its timing, and NT-336's, need question G.
- **Known defects:**
  - dollar units without the switch (NT-107's A/B);
  - the indicator layer amplifies 1e-6 input noise by up to about 100 points on 9 channels, because RSI, CCI and ADX
    divide two statistics that are both 0 on a flat stretch (NT-369, its switch built and off by default, and
    non-inferior at stage 2, where it moved the forecasts by thousandths, NT-395);
  - the indicator EWMAs start at 0 in every window, so a window's first bars carry the warm-up (NT-392);
  - after a masked step, `crps_h*` and `soft_ece_h*` epoch means are NaN (NT-387);
  - the engine test's two trainings of one scenario differ, rarely and only under load, cause not found (NT-411),
    while NT-337 fixed the `val_loss` flip of close-only configs.
- **Data:** the long file is not Binance (NT-308, question B). Verdicts need 3 seeds per fold (D-070), in deterministic
  mode (D-082).

## Done this morning (2026-12-05, from 05:17)

- **The pause ended** at 05:17 (D-085): three agents resumed at 05:30; ЕКБ and the Tashkent session were told.
- **NT-385, done:** qa-deep PASS on 8711126f; merged d4ebd629; the lead's fast suite passed (4170 passed, 1 skipped);
  CI green on a459a739.
- **The merge batch** (NT-385, NT-365, NT-381) passed its suites on df05b41b, apart from NT-337's recurring flake.
- **NT-388, done:** no lead, stopped at stage 1 (merge 55c6f88d, REPORT 71388df5). Question L gets its evidence.
- **NT-398, done** (D-084 experiment 3): no lead at 1- or 4-hour holds, stopped at stage 1 (merge 479bd06c, REPORT
  bab7cc12). Question L gets its third case.
- **NT-369, done:** golden equal with the floor off (466 of 466); the floor-on diff explained. qa-deep FAILED one
  number (the stated noise bound holds only for bounded noise); after one repair round, re-QA PASS on 02f61ea2;
  merged 27121459; the batch's suites passed; CI green on 4d604034. Its A/B is NT-395. NT-406 states the float32
  term beside each bound (the lead's wording edit, code unchanged).
- **Question M corrected:** the memory limit grows with the page file to 95-98 GB; it is not a fixed 80 GB.
- **NT-365 and NT-381, done:** `qa` PASS on 7028fdcb (real child processes, real lock files); merged df05b41b; CI
  green on 64c3fb63.
- **NT-329 measured** (lr_range_v2, merged c149bd94, REPORT by the lead): criterion 1 met, 80-98 s of GPU per test
  against 120 s; bands main [0.00112, open], indicator [0.0794, open]. **D-086 (lead):** the measured band file is
  withheld (3adb3bc3), because its two warnings on every default run are within noise and a sweep confound; NT-404
  writes lr_range_v3. qa-deep PASS on the measurement (its own re-derivation: 0 mismatches; D-086 follows from the
  numbers, 1.12 being one grid step); NT-329 done, CI green on 9acca705. One incident: NT-389's fast
  suite overlapped the measurement for about 75 s (only a timing re-run, repeated quietly; RUNBOOK "Traps on this
  machine").
- **NT-389, done:** `qa` PASS on 936106ad; merged 99dd5e88; the lead's fast suite on it 4234 passed; CI green; the hub published with
  the «Эксперименты» module and three cards (version 28).
- **Decisions:** D-086.
- **NT-404's SPEC** (lr_range_v3) is committed alone (bd9fd577): an inference-mode curve on the whole training block,
  because v2's batch-loss curve gives a flat curve an interior minimum in 52% of sweeps; the other group frozen; a
  warning only when 10 of 12 tests put the edge more than 1.5 grid steps beyond the configured LR. Its code is NT-407.
  The earlier claim that qa-deep's frozen-main reproduction "found interior minima" was wrong: that curve is within its
  noise (the lead recomputed it: 4.0% detrended sd against a 3.1% descent); corrected in BACKLOG and the v2 REPORT.
- **NT-107 point (3) and NT-395, funnel stage 2 done** (merge c3cab1f1; the REPORT written by the lead from the
  returned text; the lead's full-precision recheck of the pass table is identical). Both arms are leads, not wins:
  - window_sigma: h1 CRPSS +0.0102 [+0.0027, +0.0178] at its +0.010 effect (h0 and h2 improve too); the size ranking
    fails; direction holds;
  - the ratio floor: non-inferior, every fold within 0.0073.
  - No stage 3 yet (lead): at the measured effect a 5-fold x 3-seed stage 3 confirms with probability 0.029, and it
    would use the last 5 never-scored blocks of the Binance file. Each arm's LR comes first (NT-408).
  - GPU: 2.41 of 2.5 GPU-h; the window ended at about 12:55, and ЕКБ and the Tashkent session were told.
- **NT-407 started** (about 13:17), NT-404's code, as the second TensorFlow slot.
- **NT-337: qa-deep PASS** on b6e3ca35, merged a7cb5688. The cause, named: Grappler's rewrite turns the loss sums into
  `AddN`, whose CPU kernel reorders its inputs at run time. The default network's graph is identical node for node. **NT-407: qa-deep PASS** on a56e758f, merged 94c3c368: the
  LR range test's v3 options (the other group frozen, the inference-mode curve, the v3 band rule, the band identity).
- **Machine: C: fell to 0.2 GB free twice today**, at 10:34 and 12:24 local (NT-337's `machine_state.log`). A GPU run,
  suites at `-n 8` and a preflight subprocess together reached 84.6 and 90 GB of commit. The 45 GB gate read the
  commit before a suite, not the suite's own peak (about 20 GB fast, 40 GB slow). Full suites now start only below
  35 GB (RUNBOOK "Traps on this machine").
- **NT-399, NT-400, NT-401: `qa` PASS** on 9730264c, merged a96a73e4: a machine failure is no longer recorded as a
  result about the configuration.
- **The merge batch, done** (NT-337, NT-407, NT-399, NT-400, NT-401): its suites on a96a73e4 passed (fast 4315 passed,
  1 skipped; `-m stability` 49; slow 109 at `-n 8`, the engine test included; ruff clean); pushed d2122560; CI green
  (run 47523345146, 18:21).
- **NT-404 point 2, measured** (lr_range_v3, 45.7 GPU-minutes; REPORT 9b5412b5 on `nt-404`). No warning on today's
  defaults: main 1e-3 is 4.0 grid steps above `L*` (6.31e-4), and the indicator LR has no bound, because its curve still
  falls at LR 1.0. The band file waits for one fix: test 9 reads `frozen_moved` only because the guard's counter moved
  (NT-414). The lead chose to fix the check and re-run test 9 (about 3.5 GPU-minutes) rather than freeze a status that
  the SPEC contradicts.
- **Filed:** NT-390 to NT-414.
- **Agent ledger** (harness tokens of the resumed or new runs): NT-385's qa-deep 312k; NT-369's implementer-maths 590k
  and about 120k more (rounds 2-3); NT-388's experimenter-maths 596k; NT-365's implementer 291k and its `qa` 170k;
  NT-398's experimenter-maths 481k; NT-329's experimenter-maths 332k and its qa-deep 178k; NT-389's implementer 290k
  and its `qa` 157k; NT-404's experimenter-maths (the SPEC) 448k; nt107_nt395_s2's experimenter-maths 576k (about 3 h
  9 min); NT-337's implementer-maths 835k (about 5 h 42 min); NT-407's implementer-maths 616k (about 1 h 39 min);
  NT-337's qa-deep 256k (about 1 h 15 min); NT-407's qa-deep 283k (about 42 min); NT-399's batch
  implementer 248k (about 46 min) and its `qa` 158k (about 33 min); NT-404's experimenter-maths, the measurement, about
  212k more (660k in all; about 66 min).

## Done today (2026-12-04, 09:00 to 18:50)

- **Done, QA PASS and CI green:** NT-354 and NT-357 (closed on 8aa28df9); NT-370 (the monitor's rates out of
  sample; D-083 keeps v2); NT-338 (the census follow-ups, after one repair round); NT-373 (the probe changes no state
  training reads: Grappler's arithmetic rewrite caused the drift).
- **Merged, one part open:** NT-374 (CI in five shards; the live annotation on GitHub is still unseen); NT-355 (-586
  ops per training step; its GPU timing waits for question G).
- **The owner:** confirmed the direction and asked for fast, bold and realistic experiments with a material payoff
  (D-084, with a note: the foundation keeps its full scope); `docs/qa/2026-12-04-status-feedback.md`.
- **Experiments (D-084):** experiment 1, `vol_sizing_s1`, is done (see "Money" above); experiment 2, NT-388, was paused at 18:50 and finished on 2026-12-05 (no lead).
- **Decisions:** D-083, D-084. **Asked:** question L.
- **Filed:** NT-374 to NT-388. **GPU:** NT-370 2.81 GPU-h.
- **Machine:** at 18:50 four agents at once filled C: through the page file; the lead stopped them (RUNBOOK "Traps on
  this machine": at most two agents with TensorFlow work at once).
- **Agent ledger** (harness tokens): 18 agent runs and about 6 million tokens, not counting the share of the four
  runs stopped at 18:50. Each item's BACKLOG line has its own.

## Done tonight (2026-12-03 20:09 to 2026-12-04 09:00, D-080)

- **Done, QA PASS and CI green:**
  - Track HUB: NT-349, NT-350, NT-351, NT-352 and NT-353 (P3 polish, lead-verified). The hub's G1 is published, and
    G2 is the owner's.
  - Training safety: NT-334 (the monitor switch), NT-333 (thresholds v2 and the switch to it, D-081).
  - Correctness: NT-345 and NT-360 (old screens refuse to resume), NT-322 (the direction skip's tests), NT-342 (live
    panel follow-ups), NT-310 (the scorer's alignment and leak guard).
- **Merged with QA PASS; CI green on 5d45614d (run 47237805130):**
  - NT-107 points (1)-(2): the `window_sigma` switch;
  - NT-312: the determinism measurement, D-082 and the wide golden record;
  - NT-367: the rescore, the run report and notebook 09 check stored predictions;
  - NT-326: merged with the advisory share check; **blocked on question K**.
- **Notebooks:** 10 was re-executed twice and 09 once on merged heads. `check.py`: 11 notebooks, 61 figures, clean.
- **Decisions:** D-081 (monitor v2 is the default) and D-082 (verdict studies run deterministic; D-025's note
  corrected).
- **Filed:** NT-355 to NT-371; NT-098 folded into NT-356.
- **GPU:** NT-333 1.42 GPU-h; NT-354's cell about 12 min (FAIL, the new GPU error); NT-312's measurement 39.5 min;
  NT-357's full-block run about 23 min; NT-354's two repair cells 7 and 13 min. The total is about 2.9 GPU-h, within each
  item's cap.
- **Machine traps found** (RUNBOOK "Traps on this machine"):
  - The 80 GB memory commit limit. Suites and censuses died on memory under parallel load, and every such failure was
    re-run alone before it counted.
  - Re-running one engine cell needs a fresh `--store`.
- **Harness:** the experimenters' REPORT.md writes were refused 4 times (NT-333, NT-354, NT-312, NT-357). The lead wrote
  each from the returned text and labelled it so.
- **Agent ledger** (harness tokens; each item's BACKLOG line has its own):
  - about 40 agent runs and about 10 million tokens;
  - the largest items: NT-326's two rounds plus the fallback (implementer about 1.2M, qa-deep about 0.63M), NT-357
    (implementer 0.66M), NT-333's implementer part (0.66M), NT-107 (0.60M) and NT-329 (0.56M).

## In progress / blocked

- **The pause of 2026-12-04 18:50 ended on 2026-12-05 at 05:17** (D-085, reading 4):
  - At 18:50 four agents at once took the machine's memory to its limit, and C: fell to 0.24 GB free through the page
    file (RUNBOOK "Traps on this machine"). The lead stopped them and killed their processes.
  - The Tashkent session's Visum run (the 2045 model, at the owner's request) ended at 05:17. Its morning scenario is
    computed. Its evening scenario stopped itself twice for memory, at 01:12 at 89 GB and at 04:26 at 94 GB, both times
    with C: down to 0.9 GB free. At about 10:05 the Tashkent session said it will not re-run it: it asks the developers for
    those results through the owner, so question M is parked.
  - At 05:22 the machine had commit 29.1 of 80.3 GB, 14.8 GB free on C: and 50.8 GB on D:, and none of our processes.
  - The Tashkent session now runs only light work (Python and WSL, a few GB). Before anything heavy it tells us and
    ЕКБ, and we stop our agents if asked (their work is kept).
  - ЕКБ accepted our window, 05:30 to about 11:00 (an estimate), and has no heavy run queued. Its rules hold until the
    morning of 2026-12-05: no `wsl --shutdown` without telling the other sessions; never close another session's
    PowerPoint or Word; one heavy Visum run at a time; a time window to ЕКБ before a long heavy run.
- **Running** (at most two agents with TensorFlow at once, RUNBOOK):
  - `implementer-maths` on `nt-414` (from about 19:25): NT-414, the lr-range frozen check without metric variables,
    batched with NT-404 point 3, the preflight's LR check on the v3 rule;
  - `experimenter-maths` on `nt-408` (from about 19:25): NT-408's SPEC, the pass rule first. It uses no GPU until the
    lead resumes it, after test 9's re-run;
  - the GPU is free since 19:15. Next on it: test 9's re-run for NT-404 (about 3.5 GPU-minutes, on NT-414's code), then
    NT-408's screen (at most 2.5 GPU-h). ЕКБ and the Tashkent session hear of each GPU job before it starts;
  - Finished this morning: NT-399's batch implementer and its `qa`; NT-407's and NT-337's qa-deep; NT-407's and NT-337's implementer-maths; the stage-2 screen's experimenter-maths (nt107_nt395_s2);
    NT-385's qa-deep; NT-388's and NT-398's experimenter-maths; NT-365's implementer and its
    `qa` (PASS); NT-369's implementer-maths; NT-329's experimenter-maths (the GPU measurement); NT-389's implementer; NT-404's experimenter-maths (the SPEC).
    Each item's BACKLOG line says what is committed.
- **Merged at the end of the night; CI is green on them (the CI line above):**
  - NT-354 (done): the probe trains on the GPU. It took two repairs, after a determinism kernel and then GPU memory; criterion
    5 passes on the GPU.
  - NT-357 (done): v3 (opt-in) per-layout overfitting thresholds. Both detectors fire on a full-block overfit; that evidence
    is post hoc.
  - NT-329's CPU part: `neural-trade lr-range` and the never-blocking LR band check. The per-arm LR rule is in
    OPERATING_MODEL. The measurement (9 range tests, a quiet machine) is next.
- **Blocked:** NT-326 (question K), NT-336 (question G), NT-335.
- **Worktrees:**
  - pinned (keep): `nt_exp_funnel_night`, `nt_exp_acc_*`, `nt_exp_bisect336`, `nt_exp_nb336`, `nt_exp_333`,
    `nt_exp_354`, `nt_exp_312`, `nt_exp_357`;
  - tonight's branch worktrees `nt_3xx` and `nt_107` may be removed once their branches are merged.
  - Never `git worktree prune` (STATUS 2026-12-03; question A).
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit).
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (20 open: 9 live, 11 parked)

The hub's «Вопросы» tab shows these in Russian (D-077). Its build checks this list against `docs/hub/content.py`
`QUESTIONS`, so keep one line per question, starting `- **<id>** (<date asked>)`.

Live (they block current work):

- **L** (2026-12-04) Trading costs in the yardstick (D-044 against D-084). vol_sizing_s1 found that the default
  strategy's gross edge is 0.48 bps per round trip at 46 trades a day. At cost 0 its net Sharpe is +2.34; at 10 bps
  per side it loses about half its equity in each 10-day block. So ranking at cost 0 (D-044) rewards trading that
  cannot pay off materially (D-084). New (2026-12-05, NT-388): always long on the top 5% of predicted large moves
  ranks above buy-and-hold and the default strategy at cost 0 (net Sharpe +4.70 against +1.43 and +2.34) and loses
  6.7% per 10-day block at 10 bps per side. NT-398 found a third such case: always long in predicted-volatile hours,
  held 1 hour, makes a net Sharpe of +3.25 at cost 0 and loses 7.9% per 10-day block at 10 bps per side. A fourth
  (2026-12-05, nt107_nt395_s2): on three network arms the default strategy's gross edge is 0.37-0.43 bps per trade,
  and it loses 58.6-64.0% per 10-day block at 10 bps per side.
  - (a) keep cost 0 for ranking and verdicts, with the 10 bps line shown beside it (today's reading of D-084);
  - (b) rank and judge at 10 bps per side, the Binance spot taker cost recommended for the desk (Q3) (recommended);
  - (c) keep cost 0 for ranking, but disqualify a row that loses money at 10 bps per side.
- **K** (2026-12-04) NT-326's share bounds failed QA twice. The preflight's share check now warns and does not block (the
  fallback fixed before round 2); every other check blocks. qa-deep's own fresh draws: 3 of 78 healthy runs falsely
  blocked; NLL and vol have no upper bound. The fallback's cost: 27 of 47 injected defects now only warn, among them a
  nearly dead NLL and any loss weight ×100 to ×1000. Dead terms, units and the loss at initialisation still block.
  - (a) keep the warning-only share check; the floors, loss and units checks and the detectors cover the rest;
  - (b) also make the lower share bounds block again (0 false blocks in 186 fresh draws), with the upper bounds
    warning (recommended);
  - (c) fund a v5 round: odds-space upper bounds, vol bounds by its trained weight, 20 draws per configuration, a new
    fresh test (about one night of agent time, an estimate).
- **J** (2026-12-03) How far may the owner's delegate decide for you (D-079)? It acts only within your level. Each of its
  decisions is logged, reversible and shown on your desk. The never-list stays yours: GPU over limits, publishing,
  deletions, `master`, the environment, reserved costs, the direction, and the delegation itself. Until you answer, it is
  off.
  - (a) precedent: it answers only when your recorded words settle a question, and quotes them;
  - (b) precedent and defaults: it also applies a reversible question's default, not the recommendation, after 21 days
    (recommended);
  - (c) off: agents prepare, you decide.
- **H** (2026-12-03) The hub after its critique (page 9 of the reports, 14 recommendations;
  `docs/research/2026-12-03-hub-critique/`):
  - (a) the defects first (recs 7 and 8), then 1, 3, 5, 6, 9, 10 and 12-14 in order, and 2, 4 and 11 as recommended:
    pages 5-8 published as separate private links, the MVP strip and goal badges under a rule the owner signs off, the
    Sheet with an owner-notes column and a review after four weeks (recommended);
  - (b) only the defects (7 and 8) now, the rest after the discussion;
  - (c) the owner names the numbers.
- **G** (2026-12-03) GPU for NT-336. The step is 4.7% slower; NT-336 narrowed it to six commits, but 2.75 of the item's
  3.0 GPU-h are spent. About 1.3 GPU-h more: a quiet re-run of d1f6fa9 and positions 1, 3, 6 and 12 (three interleaved
  repeats each), plus the notebook-against-CLI gap. New (2026-12-03 night): the lead's code read names nt-037 as the
  only merge of the six that adds per-step work. The fix, NT-355, is built on the CPU; only its timing check
  (about 0.3 GPU-h, an estimate) needs this answer.
  - (a) approve, in a quiet window (recommended);
  - (b) read the six diffs first, then probe the suspects (about 0.5 GPU-h, still over the cap);
  - (c) accept the 4.7% (D-018).
- **D** (2026-12-01) Which architecture path (page 6, sections 4.8 and 4.10): (a) staged with gates (recommended),
  (b) hygiene only, (c) a full rework.
- **F** (2026-12-02) What the harness autopilot may do on its own (page 8):
  - (a) stop and diagnose;
  - (b) also roll back and lower the LR, at most twice per run (recommended);
  - (c) also change the architecture in exploratory stages.
- **A** (2026-11-28) Is `D:/Разобрать/nt` permanent? If so, re-point the editable install and repair the moved worktrees
  (recommended: yes).
- **B** (2026-11-28) NT-308, the long file is not Binance. New (2026-12-05, nt107_nt395_s2's fold audit): exactly 5
  OOS blocks of the Binance forward file remain never scored for a forecast choice, the minimum for one stage 3; after
  one stage 3 only the lockbox is left, so (c) would also supply the fresh folds that verdicts need.
  - (a) keep it, documented;
  - (b) re-stamp its clock and mask the seams;
  - (c) download Binance BTC/USDT 1-minute 2017-08..2025-09 (recommended).

Parked (a paused track, or work runs on a default meanwhile):

- **M** (2026-12-05) A page file on D: (D-085: "the owner decides whether to free more"). New (2026-12-05 afternoon):
  our own runs filled C: to 0.2 GB free twice today (10:34 and 12:24 local) through the page file; the lead tightened
  the suite gate to 35 GB of commit (RUNBOOK). Parked at about 10:05 on 2026-12-05:
  the Tashkent session no longer plans to re-run the evening scenario (it asks the developers for those results
  through the owner), so M holds up no run; until the owner answers, the page file stays on C: alone and at most two of
  our agents run TensorFlow. The Tashkent Visum run's evening scenario stopped itself twice for memory, at 01:12 at
  89 GB and at 04:26 at 94 GB, both times with the page file filling C: down to 0.9 GB free. Our incident at 18:50 had
  the same cause (85 GB). Correction (2026-12-05, the question as first asked said "about 80 GB"): the limit is not
  fixed. It is 64 GB of RAM plus the page file: 80 GB at the page file's present 16 GB, and 95-98 GB once the page file
  has grown into all of C:'s free space, which is where both attempts stopped. D: is a partition of the same NVMe SSD,
  with 51 GB free at 05:22, so a page file there is as fast. Only the owner changes the machine's settings
  (OPERATING_MODEL "Escalate to the owner"). Windows may ask for a restart; the Tashkent session asks to agree its time.
  - (a) add a fixed 32 GB page file on D: and fix C:'s at its present 16 GB: the limit becomes about 112 GB, 18 GB
    above where the evening scenario stopped (whether that is enough is not known); paging no longer fills C:, and D:
    keeps about 19 GB free (recommended);
  - (b) add the 32 GB page file on D: and keep C:'s growing as now;
  - (c) leave it: the two-agent rule (RUNBOOK) and the other sessions' guards stay the protection.
- **Q1** (2026-10-16) Desk: amend VISION "Not in the MVP" for the desk (recommended: yes, as D-067 reads it).
- **Q2** (2026-10-16) Desk order: after MVP-5 (recommended) or interleaved.
- **Q3** (2026-10-16) Desk costs: paper and live accounts at Binance spot taker 10 bps (recommended); research stays at 0.
- **Q5** (2026-10-16) Desk security: localhost-only on the Python 3.10 stack with the PLAN "Risks" mitigations
  (recommended), or a separate service later.
- **Q6** (2026-10-16) Desk chart spikes: two one-day spikes (recommended), or lightweight-charts by default.
- **Q7** (2026-10-16) Desk scope v1: the basic drawing tools (recommended); the rest later.
- **S** (2026-10-07) Commit the owner's `.claude/settings.json` edit (D-061: the lead's model and effort, the agent hook).
- **NT-143** (2026-10-07) A `permissions.deny` list for the git commands CLAUDE.md forbids (only the owner can write it).
- **NT-144** (2026-10-07) Security updates of the `nt` env (TF 2.10.1 and 12 packages).
- **NT-050** (2026-10-07) Budget heads-up for the first Optuna sweep: two launches of up to one night each.

Not questions: the readings in D-073, D-074 and D-077 are the lead's, and the owner may correct them.

## Next

0. **Owner gates:** G2 of the hub (walk the "owner's morning" on the published hub and decide P2), and question K, which
   decides NT-326's share bounds.
1. **Implementer slot, in priority order:**
   - NT-374 (P1): merged a569726a (five CI shards, QA PASS); the lead watches five CI runs (criterion 1);
   - NT-355 (P1): merged 20257183 with qa-deep PASS; its GPU timing waits for question G;
   - NT-338 and NT-373 (P2): done (qa-deep PASS, NT-338 after one repair round; CI green on 82926fbc);
   - NT-385 (P2): done (qa-deep PASS, CI green on a459a739);
   - NT-337 (raised to P2): the engine test's load flake recurred in the slow suite on df05b41b;
   - NT-365 with NT-381 (P2, P3): done (`qa` PASS, CI green on 64c3fb63). NT-369 (P2): implemented, qa-deep after
     NT-329's measurement;
   - new P2 from NT-365's QA: NT-399, NT-400, NT-401; P3: NT-402;
   - new P2: NT-390 (the screen and masked steps), NT-392 (the zero-started EWMAs, after NT-369); P3: NT-391, NT-393,
     NT-394;
   - P2: NT-365 and NT-363 (`preflight.py`, after NT-338), NT-358 (after NT-338), NT-380, NT-382, NT-377, NT-378,
     NT-369, NT-376, NT-319, NT-320;
   - P3 follow-ups: NT-359, NT-361, NT-362, NT-364, NT-366, NT-368, NT-371, NT-375, NT-379, NT-381, NT-383, NT-384,
     NT-386.
2. **Experimenter slot** (D-084: the experiment loop runs beside the foundation track; they do not compete):
   - experiment 1 done: `vol_sizing_s1` (stage 1, CPU). Sizing by predicted volatility cuts risk 7-10% per unit of
     exposure but does not pay off; the network's sigma is worse than HAR's for it; stop. The default strategy
     loses at 10 bps per side (question L);
   - experiment 2 done: NT-388 (`nt388_big_moves_s1`, stage 1, CPU). No rule reaches 20 bps per round trip; the
     side is the binding constraint; stop. At 15-60 minute holds no signal the project has pays at 10 bps per side;
   - experiment 3 done: NT-398 (`nt398_hour_holds_s1`). At 1- and 4-hour holds no price-only side rule clears 20
     bps (every decided upper bound at most +8 bps); stop, no GPU stage 2. The routes left to a material payoff are a
     far stronger side signal (question D), lower costs (question L), and holds of days or the drift pattern on
     2022-2025 data (NT-396, question B);
   - NT-107 point (3) and NT-395: funnel stage 2 done (`nt107_nt395_s2`), both leads. Next NT-408 (each arm's LR on
     the Binance timed layout), then one stage-3 SPEC for both, whose GPU budget (about 4-5 GPU-h, an estimate) goes
     to the owner; then seed ensembles (NT-315);
   - NT-404's measurement: done (45.7 GPU-minutes; REPORT 9b5412b5 on `nt-404`). The band file waits for NT-414 and
     test 9's re-run;
   - NT-356, `grad_share_*` thresholds on probe-on runs: the probe now trains on the GPU; read NT-373 first;
   - NT-370: done (qa-deep PASS; D-083 keeps v2 the default);
   - NT-336 and NT-355's timing after question G.
3. **Lead:** when `nt-414` reports, resume NT-404's experimenter for test 9's re-run and the band file; add the
   sha256 pin; then one qa-deep call for NT-414, NT-404 point 3, the measurement and the file. Review NT-408's SPEC
   when it reports.
