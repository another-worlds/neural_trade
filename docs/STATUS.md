# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-06 00:55 (session end):
- done: NT-337, NT-407 and NT-399/400/401 in one merge batch, then NT-404 and NT-414; the LR band of today's defaults is
  live;
- NT-408 done: both arms keep LR 1e-3;
- NT-415: the GPU runs in a slow regime since 2026-12-04, and the code is not the cause; question N asked._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:** green on f711bd86 (run 48208782642), with NT-419 and NT-427 merged; green on 7423c5d2 (run 48205438679), with NT-425 merged; green on 832b0fc1 (run 48201044419), with NT-417, NT-426 and NT-424 merged; red on 217da5ab (run 48197793166: `test_hub_cards` did not know NT-417's card; fixed in 1a9b3cbb). Earlier: green on 7e0e85bd (run 47562309491), the session's last hub and records; green on 251409be (run 47560464633),
  with NT-408 merged; the run on e704680e (the handoff's hub) was cancelled
  by that push. Green on 00cba27d (run 47552106217), with NT-404 and NT-414 merged; green on 53dbc7f7 (run 47531779827), the
  condensed STATUS and the hub; green on 7e0b4030 (run 47530260737);
  green on d2122560 (run 47523345146), with the merge batch of NT-337, NT-407 and NT-399/400/401; green on 44332dfe (run
  47504944822), with nt107_nt395_s2 merged. Since NT-374 the tests run in five shards, 10.7-17.3 minutes against 31-57 before.
- **The last merge batch's suites,** on a96a73e4, whose code equals d2122560: fast 4315 passed, 1 skipped;
  `-m stability` 49; slow 109 at `-n 8`, NT-337's engine test among them; ruff clean.
- **Money (D-084):** at holds up to 4 hours no signal the project has pays at 10 bps per side.
  - The default strategy trades 46 times a day with a gross edge of 0.48 bps per round trip, and loses about half its
    equity per 10-day block at 10 bps per side (`vol_sizing_s1`, question L). Sizing by predicted volatility cuts risk
    7-10% per unit of exposure but does not pay off, and the network's sigma is worse than HAR's for it.
  - Fewer trades on large predicted moves (NT-388) and 1- or 4-hour holds (NT-398) clear 20 bps per round trip with no
    rule: the side is the binding constraint. The one recurring pattern, long exposure in predicted-volatile hours, is
    one year's drift (NT-396 tests it on 2022-2025 after question B).
  - The stage-2 screen of NT-107 and NT-395 (`nt107_nt395_s2`) shows the same on three network arms: a gross edge of
    0.37-0.43 bps per trade, and 58.6-64.0% lost per 10-day block at 10 bps per side.
- **Model quality:** the default network is the hygiene bundle (D-073). Its direction is level with a
  13-feature logistic on the same bars, not above it; its variance head loses to HAR and rv_gauss (NT-309). New
  tonight, behind a switch (default unchanged): `WINDOW_NORMALIZER: window_sigma` (NT-107). It removes the input scale
  shift that acc_recheck C1 blamed for the variance head's under-dispersion: test/train input std went from 1.46-2.62
  to 0.88-0.94. Its funnel stage 2 (`nt107_nt395_s2`, 7 Binance folds, 1 seed) passed at its minimum effect: h1
  CRPSS +0.0102 [+0.0027, +0.0178] against +0.010, a lead and not a win; the variance head still trails rv_gauss and
  HAR in every arm. NT-408 keeps both arms at LR 1e-3, and the lead specifies no stage 3 now: the measured effect is the
  minimum effect itself, so a stage 3 confirms with probability 0.03-0.04 (BACKLOG NT-107).
- **Training safety (D-074):**
  - **Before training:** the preflight checks the effective config and every knob (NT-325), then the maths at
    initialisation: loss values, units, the gradient census and the one-batch overfit (NT-326). The share part of the
    census is advisory until question K; the floors and every other check block.
  - **During training:** the detectors run (NT-327) with thresholds v2 by default (D-081, NT-333), switchable per run
    (MONITOR_MODE, NT-334). An opt-in v3 adds per-layout overfitting thresholds (NT-357). The per-term gradient probe
    now trains on the GPU (NT-354).
  - **The learning rate (NT-329, NT-404, NT-407, NT-414):** the preflight checks every run's LRs against the measured
    band `configs/lr_bands_v2.yaml` by a noise rule. Today's defaults get no warning (main 1e-3 is 4.0 grid steps
    above `L*` 6.31e-4), and the indicator LR has no measured bound: its curve still falls at LR 1.0.
- **Determinism (D-082):** `DETERMINISTIC_GRU` gives bit-identical runs across processes (NT-312). On a quiet machine it
  costs +47.5% per training step, +75.6% per evaluation and +49.9% per LR range test (lr_range_v3 F4, one pair): under
  D-082's +50% line, but close. That pair ran in the machine's slow regime (NT-415). NT-312's +34% was on a loaded CPU. Verdict studies use it in every arm; screens, sweeps
  and the default stay fast.
- **Speed (D-018):**
  - **The machine runs in a slow regime since 2026-12-04 01:00** (NT-415). Epochs take about 1.5x longer, and the code
    is not the cause: the 2026-12-01 code is as slow today. The candidate cause is the GPU's PCIe link at gen 1 x8 under
    load (question N). So timings of different days compare only within one regime, and GPU budgets measured since then
    overstate a fast-regime run.
  - The step was 4.7% slower than on 2026-10-04 (NT-336). NT-355, merged, removes 586 of 23,323 ops per training step
    with every number bit-identical. Its timing, and NT-336's, need question G and the fast regime.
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

## Done this session (2026-12-05, from 05:17)

- **The pause of D-085 ended** at 05:17. ЕКБ and the Tashkent session were told, and each later GPU window was agreed
  with them.
- **Done, QA PASS and CI green:** NT-385; NT-365 and NT-381; NT-369 (after one repair round; its A/B is NT-395); NT-389
  (the hub's «Эксперименты» module); NT-329 (the lr_range_v2 measurement; D-086 withholds its band); NT-337, NT-407,
  NT-399, NT-400 and NT-401 in one merge batch (above).
- **NT-337's cause, named:** Grappler's rewrite turns the loss sums of close-only configs into `AddN`, whose CPU kernel
  reorders its inputs at run time. The sums are now pinned while the rewrite is on, and the default network's graph is
  identical node for node. The engine test's rare flake under load has another cause, not found (NT-411).
- **Experiments (D-084):**
  - NT-388 and NT-398 stopped at stage 1, with no lead.
  - NT-107 point (3) and NT-395 passed funnel stage 2 (`nt107_nt395_s2`, merge c3cab1f1). Both arms are leads, not wins:
    window_sigma's h1 CRPSS is +0.0102 [+0.0027, +0.0178] at its +0.010 effect, and the ratio floor is non-inferior, every
    fold within 0.0073.
  - No stage 3 yet (lead): at the measured effect a 5-fold x 3-seed stage 3 confirms with probability 0.029, and it
    would use the last 5 never-scored blocks of the Binance file. Each arm's LR comes first (NT-408).
- **NT-404, the LR range test v3:** the SPEC (bd9fd577) and the measurement (lr_range_v3, REPORT 9b5412b5 on `nt-404`).
  - No warning on today's defaults: main 1e-3 is 4.0 grid steps above `L*` (6.31e-4), and the indicator LR has no bound
    (11 of 12 curves still fall at LR 1.0).
  - The band file waits for one fix: test 9 reads `frozen_moved` only because the guard's counter moved (NT-414). The lead
    chose to fix the check and re-run test 9 (about 3.5 GPU-minutes) rather than freeze a status that the SPEC
    contradicts.
- **Decisions:** D-086 (the lr_range_v2 band withheld; v3 next).
- **Machine:** C: fell to 0.2 GB free twice (10:34 and 12:24), when a GPU run, suites at `-n 8` and a preflight subprocess
  reached 84.6 and 90 GB of commit. Full suites now start only below 35 GB of commit (RUNBOOK "Traps on this machine",
  CLAUDE.md). Question M corrected: the commit limit grows with the page file to 95-98 GB.
- **NT-404 and NT-414, done:** qa-deep PASS on 0ee8ad42, merged 13b582ef, CI green on 00cba27d. The LR band of today's
  defaults is live (`configs/lr_bands_v2.yaml`): no warning on today's LRs.
- **NT-408, done** (`nt408_arm_lr_s2`; qa-deep PASS on 3e32e262, merged 0111806c, CI green on 251409be).
  - Both arms keep LR 1e-3, undecided. A lower LR serves a later epoch, with no better forecast.
  - window_sigma's effect at those LRs is E_cv +0.0106 [-0.0009, +0.0221].
  - The lead specifies no NT-107 stage 3 now (see "Model quality").
- **NT-415, done** (lead-verified; merged 709a75f1).
  - The timed layout's slower epoch is a machine regime, not the code. The same cell on the 2026-12-01 code took
    18.4-19.3 s per epoch then and 27.9-33.2 s tonight.
  - The monitor costs 0.6%.
  - Follow-ups: question N, NT-416.
- **Asked:** question N (a reboot for the GPU's slow regime). ЕКБ and the Tashkent session have no constraints on its
  time.
- **Hub:** published to version 32 during the session. The session end rebuilds it with question N, and the Sheet «План и
  история» got the LR feature's row (revision 11).
- **Filed:** NT-390 to NT-415.
- **GPU:** NT-107 2.41 GPU-h (the stage-2 screen, with NT-395); NT-408 130.0 min (the stage-2 LR screen); NT-404
  49.6 min (lr_range_v3, test 9's re-run included); NT-329 16.2 min (lr_range_v2).
- **Agent ledger** (harness tokens of the resumed or new runs; each item's BACKLOG line has its own): NT-385's qa-deep 312k; NT-369's implementer-maths 590k
  and about 120k more (rounds 2-3); NT-388's experimenter-maths 596k; NT-365's implementer 291k and its `qa` 170k;
  NT-398's experimenter-maths 481k; NT-329's experimenter-maths 332k and its qa-deep 178k; NT-389's implementer 290k
  and its `qa` 157k; NT-404's experimenter-maths (the SPEC) 448k; nt107_nt395_s2's experimenter-maths 576k (about 3 h
  9 min); NT-337's implementer-maths 835k (about 5 h 42 min); NT-407's implementer-maths 616k (about 1 h 39 min);
  NT-337's qa-deep 256k (about 1 h 15 min); NT-407's qa-deep 283k (about 42 min); NT-399's batch
  implementer 248k (about 46 min) and its `qa` 158k (about 33 min); NT-404's experimenter-maths, the measurement, about
  212k more (660k in all; about 66 min); NT-414's implementer-maths 544k (about 62 min); NT-408's experimenter-maths, the
  SPEC, 537k (about 33 min), and its CPU checks to 637k in all (about 41 min); NT-404's experimenter-maths, test 9's
  re-run and the band file, about 51k more (711k in all; about 11 min); qa-deep on NT-414 and NT-404 262k (about 59 min); NT-408's
  experimenter-maths, the screen, about 112k more (749k in all; about 3 h 10 min); NT-415's experimenter 257k (about
  57 min); qa-deep on NT-408 211k (about 8 min).

## In progress / blocked

- **Running** (at most two agents with TensorFlow at once, RUNBOOK):
  - **The night of 2026-12-08/09 (owner, D-087):** experiment infrastructure autonomously, the GPU loaded to the
    maximum, until 09:00. From about 20:50:
    - NT-356: **done** (v5 frozen 79e19fc2, opt-in only; qa-deep PASS on 85c41547, every number recomputed; merged
      28e56bf6; CI green on ebda6f04, run 48141302360). Two cells in parallel over-fill the GPU
      on the Binance timed layout, so cells run one at a time (D-087 note; NT-422). Follow-up NT-421;
    - NT-426: **done** (qa-deep PASS on 2c0ea36e; merged bbe2e23d): the `grad_share_*` LR-clock gate for NT-421. Follow-up NT-431;
    - NT-417: **done, neither arm passes** (REPORT f72d6750 on `nt-417`): train90 +0.0072 [-0.0026, +0.0171], undecided;
      compact +0.0022 [-0.0042, +0.0085], not a lever at +0.010; train60 not run. 167.9 of 180 cell-minutes. qa-deep
      done: qa-deep PASS on f72d6750, merged b351ab64. Findings NT-427, NT-428, NT-430;
    - NT-424: **done** (criterion 3 measured 05:33-05:50, 16.1 GPU-minutes; merged fd5653d0; CI green on 832b0fc1, run 48201044419, with NT-417 and NT-426): a reference cell needs
      3,282 MiB, allowed N 1 (a pair runs 1.9x slower in the slow regime). NT-419 criterion 2 met. Follow-up NT-432;
    - NT-425: **done** (`qa` PASS on 8f7d2ae0 after one repair round; merged 114d83cd; CI green on 7423c5d2, run 48205438679): sweep baselines skip unmarked
      parallel trials, the parallel mark, baselines by GPU regime. Follow-up NT-433;
    - NT-419 (criterion 1) and NT-427: **done** (`qa` PASS on 7d80a96b; merged 87cfa612; CI green on f711bd86, run 48208782642): an idle GPU reading is flagged
      and matches no regime; `write_png` and `render.py` wait for Edge's PNG (it returned False on this machine);
    - NT-421 on the GPU from 05:56 (`experimenter-maths`; v6 frozen 2bbd8084; one cell at a time; no launch after
      09:00, the driver resumable); ЕКБ and the Tashkent session told;
    - NT-390 with NT-358: **done** (`qa` PASS on 11c9c47b; merged cbe7116b; CI green on df3e867d, run
      48149672336). Two new default-on screen rules
      (`max_masked_steps`, `output_checks`): a re-run of an old screen spec applies them. The merge batch's slow suite runs
      after NT-417's GPU training. Follow-up NT-423;
    - NT-422: **done** (`qa` PASS on 43a95d50; merged 7bfb5ea9; CI green on abf662ea, run 48158874299): a sweep refuses parallel cells that exceed the card,
      watches the step rate, and reads the allowed N per layout (Binance timed 1). Follow-up NT-424;
    - NT-424 (code parts): `qa` PASS on 3980628d; merged 18e0cb02; the lead's fast suite on f400f53e 4428 passed; CI green on 2eadcbb3, run 48188278628. Its
      criterion 3 (today's reference cell memory) is a short experimenter measurement. Follow-up NT-425;
    - NT-416: **done** (`qa` PASS on d96c5ea6, criteria 1-4, golden equal; merged b4592e61; CI green on cbd93844,
      run 48127972521, the full fast suite QA could not run under the memory gate). Follow-ups NT-419 (P2: an idle reading says `ok`) and NT-420
      (P3);
    ЕКБ and the Tashkent session were told; neither plans a heavy run tonight.
- **The GPU** is idle since 23:56. Before the next GPU job (question N): a reboot, then NT-415's 5-minute check.
- **Corrections:** NT-408's screen started at 20:39:46 (its driver log), and the qa-deep call on NT-404 started at about
  20:43. The lead had written "about 21:12" and "about 21:15", and told the other sessions 21:10, without checking the
  clock.
- **The other sessions on this machine** (ЕКБ and the Tashkent session) hear of each GPU job before it starts, and
  write to us before any heavy run of theirs (Visum). Both kept a quiet window for NT-404's measurement (18:15-19:15).
  The Tashkent session will not re-run its evening scenario, so question M is parked.
- **Blocked:** NT-326 (question K), NT-336 (question G), NT-335.
- **Worktrees:**
  - pinned (keep): `nt_exp_funnel_night`, `nt_exp_acc_*`, `nt_exp_bisect336`, `nt_exp_nb336`, `nt_exp_333`,
    `nt_exp_354`, `nt_exp_312`, `nt_exp_357`;
  - tonight's branch worktrees `nt_3xx` and `nt_107` may be removed once their branches are merged.
  - Never `git worktree prune` (STATUS 2026-12-03; question A).
  - `nt_exp_404` (merged), `nt_exp_408` (until its merge), `nt_exp_415` and `nt_exp_415_old` (for the check after a
    reboot) stay; the heavy run files live only there.
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit).
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (21 open: 10 live, 11 parked)

The hub's «Вопросы» tab shows these in Russian (D-077). Its build checks this list against `docs/hub/content.py`
`QUESTIONS`, so keep one line per question, starting `- **<id>** (<date asked>)`.

Live (they block current work):

- **N** (2026-12-06) A reboot for the GPU's slow regime (NT-415).
  - **The problem.** Since about 01:00 on 2026-12-04 every GPU epoch takes about 1.5 times longer. The same cell on the
    same 2026-12-01 code trained at 18.4-19.3 s per epoch then, and takes 27.9-33.2 s now.
  - **Not the code:** the old code is as slow today, and the monitor costs 0.6%.
  - **Candidate cause, unverified:** the GPU's PCIe link runs at gen 1 x8 under load instead of gen 4 x16. The same slow
    regime on 2026-11-27 was gone after the reboot of 2026-11-30.
  - **Until it is fixed:** every GPU job takes longer, timings of different days cannot be compared (D-018), and
    NT-336's 4.7% cannot be resolved.
  - **The other sessions** (2026-12-06 00:15): ЕКБ and the Tashkent session have no constraints on the time, and nothing
    of theirs runs. ЕКБ reads the idle link as gen 1 of 4, width x8 of 16. Question M's page file on D: needs a reboot
    too, so both can be done in one.
  - (a) reboot in a quiet window agreed with the other sessions, then a check of 5 GPU-minutes before any other GPU job.
    If the link stays at gen 1 x8, check the card's seating, the slot and the BIOS PCIe setting (recommended);
  - (b) check the seating, the slot and the BIOS first, then reboot;
  - (c) leave it: every GPU job takes about 1.5 times longer.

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
- **G** (2026-12-03) GPU for NT-336. New (2026-12-06, NT-415): the machine has been in a slow regime since 2026-12-04
  (epochs about 1.5x longer, the code not the cause), so NT-336's timing must run in the fast regime, with the link state
  recorded (question N). The step is 4.7% slower; NT-336 narrowed it to six commits, but 2.75 of the item's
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
1. **Implementer slot,** in pick order (at most two agents with TensorFlow at once):
   - now: NT-414 with NT-404 point 3 (`nt-414`);
   - P2 maths (`implementer-maths`): NT-411 (the engine test's flake under load), NT-387 (`crps_h*` and `soft_ece_h*`
     NaN after a masked step), NT-392 (the zero-started indicator EWMAs), NT-380, NT-382, NT-377, NT-378, NT-403;
   - P2 (`implementer`): NT-419 (the GPU regime's idle reading), NT-390, NT-358, NT-376;
   - P3 follow-ups: NT-402, NT-405, NT-409, NT-410, NT-412, NT-413, then the older P3 items in BACKLOG;
   - open parts: NT-374 (criterion 3, the live annotation, waits for a red shard or a pull request) and NT-355 (its GPU
     timing waits for question G).
2. **Experimenter slot** (D-084: beside the foundation track, not against it):
   - NT-404: test 9's re-run and `configs/lr_bands_v2.yaml`, after NT-414;
   - NT-408: screened (both arms keep LR 1e-3, undecided); its QA next. NT-107's stage 3 is not specified now (the lead,
     2026-12-05): the measured effect equals its minimum effect, so a stage 3 confirms with probability 0.03-0.04. Then
     seed ensembles (NT-315);
   - NT-415: done. After question N, its check: `pcie_probe.py`, then one cell of arm C (about 5 GPU-minutes);
   - NT-356, `grad_share_*` thresholds on probe-on runs (read NT-373 first);
   - NT-396 after question B; NT-336 and NT-355's timing after question G.
3. **Lead:**
   - NT-408's hub card. Its `results.json` lacks the buy-and-hold rows that a card needs: resume NT-408's experimenter to
     add them from its rescore and write `card.json` with a `make_card.py`, as nt107_nt395_s2 did. Then extend
     `tests/test_hub_cards.py`'s study list.
   - Question N's answer, then NT-415's check.
   - NT-319 and NT-347, the lead's own P2 items. NT-319 and NT-347 are the lead's own P2 items.
