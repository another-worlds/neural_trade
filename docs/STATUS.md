# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-09 about 10:15 (the end of the night
of D-087):
- the experiment infrastructure tonight: NT-416, NT-356, NT-390/358, NT-422, NT-424, NT-425, NT-426, NT-419 and NT-427
  done; NT-423's criteria 2-4 merged (its GPU criterion 1 is next);
- two GPU studies: NT-417 (more data or a smaller network: neither passes) and NT-421 (monitor v6: every rule that ran
  passed, v6 opt-in);
- the GPU ran 00:25-08:40 with one 25-minute gap; the machine stays in its slow regime (question N)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:**
  - green on 0e8503ac (run 48233437484), the handoff head with NT-421 and NT-423 merged;
  - green on f711bd86 (run 48208782642), with NT-419 and NT-427 merged;
  - green on 7423c5d2 (run 48205438679), with NT-425;
  - green on 832b0fc1 (run 48201044419), with NT-417, NT-426 and NT-424;
  - red on 217da5ab (run 48197793166): `test_hub_cards` did not know NT-417's card; fixed in 1a9b3cbb;
  - green on 2eadcbb3 (run 48188278628), with NT-424's code.
  - Since NT-374 the tests run in five shards.
- **Suites tonight:**
  - the lead's fast suite on f400f53e: 4428 passed, 1 skipped;
  - the slow suite of tonight's merge batch, on 61f458c4 (08:42-09:54): 120 passed, 1 failed. The failure is NT-411's
    flake under load (the engine test's second training differed while commit charge reached 75 GB); alone, on the
    same code, it passed. Ruff clean.
  - Later merges equal their QA's code (D-060) or were checked by targeted runs, because NT-417's and NT-421's GPU cells
    kept the commit charge above the 35 GB suite gate. CI ran the full fast suite on every merged head.
- **Money (D-084):** at holds up to 4 hours no signal the project has pays at 10 bps per side.
  - The default strategy trades 46 times a day with a gross edge of 0.48 bps per round trip, and loses about half its
    equity per 10-day block at 10 bps per side (`vol_sizing_s1`, question L).
  - Fewer trades (NT-388) and longer holds (NT-398) clear 20 bps per round trip with no rule: the side is the binding
    constraint.
  - Every network arm since has the same picture: NT-417's train90 makes +0.79 bps per trade and loses 55.7% per 10-day
    block at 10 bps per side.
- **Model quality:**
  - The default network is the hygiene bundle (D-073). Its direction is level with a 13-feature logistic, and its
    variance head loses to HAR and rv_gauss (NT-309).
  - `WINDOW_NORMALIZER: window_sigma` (NT-107, behind a switch) passed stage 2 at its minimum effect, a lead and not a
    win; no stage 3 is specified (BACKLOG NT-107).
  - New (NT-417, stage 2, 1 seed):
    - **train90** (3x the training data): +0.0072 [-0.0026, +0.0171] in h1 CRPSS, undecided. Its direction rose on 6 of
      7 folds (exploratory). A stage 3 of a long block needs question B's data.
    - **compact** (no attention, mean pooling): +0.0022 [-0.0042, +0.0085], not a lever at +0.010, though it memorises
      less.
- **Training safety (D-074):**
  - **Before training:** the preflight checks the config, the knobs and the maths at initialisation (NT-325, NT-326; the
    share check is advisory until question K).
  - **During training:** the detectors run with v2 by default (D-081, D-083).
    - v5 (NT-356) and v6 (NT-421) are opt-in for the Binance timed layout. v6 adds an LR-clock gate (`min_lr_sum`,
      NT-426) so that `grad_share_low` no longer fires on the zero-initialised direction kernel's first steps.
    - v6 fired on 0 of 11 held-out healthy cells. That bounds the false-alarm rate only at 28.5% (95%): it catches gross
      misses only.
  - **The learning rate:** the preflight checks every run's LRs against `configs/lr_bands_v2.yaml` (NT-404); today's
    defaults get no warning.
- **Experiment infrastructure (tonight, D-087):**
  - every run records its GPU regime, and a reading taken while the card idled is flagged and matches no regime (NT-416,
    NT-419);
  - the screen has two default-on rules, masked steps and output checks (NT-390, NT-358);
  - a sweep refuses parallel cells that over-fill the card, watches the step rate against a lone baseline of its own
    setup and GPU regime, and marks parallel cells (NT-422, NT-424, NT-425);
  - **allowed N is 1 on both measured layouts in the slow regime.** The Binance timed layout over-fills the card. A
    reference cell needs 3,282 MiB, and a pair fits but runs 1.9x slower;
  - `write_png` and the notebook renders wait for Edge's PNG (NT-427: they returned False on this machine).
- **Determinism (D-082):** `DETERMINISTIC_GRU` gives bit-identical runs (NT-312); verdict studies use it.
  - New (NT-423): on the CPU, Grappler's arithmetic rewrite makes forward passes scheduling-dependent for close-only
    configs (NT-435); the OHLCV default's screen trial runs with the rewrite off and is exact.
- **Speed (D-018):** the machine has run in a slow regime since 2026-12-04 01:00: the GPU's PCIe link reads gen 1 x8
  under load in every reading tonight (NT-415, NT-416; question N). No D-018 verdict is drawn from tonight's timings.
- **Known defects:**
  - dollar units without the switch (NT-107);
  - the indicator layer's 0/0 amplification (NT-369's switch, off by default);
  - zero-started EWMAs (NT-392);
  - NaN epoch means after a masked step (NT-387);
  - the engine test's rare flake (NT-411, perhaps NT-435);
  - `example_6h`'s clip rule fails every default trial (NT-434).
- **Data:** the long file is not Binance (NT-308, question B). Verdicts need 3 seeds per fold (D-070), deterministic
  (D-082).

## Done this session (2026-12-08 20:40 to 2026-12-09 09:00, the night of D-087)

- **Owner:** D-087 «Возьми автономно на ночь разработку инфрастурктуры эксперименты. По максимум грузи видеокарту». A
  note under D-087 corrects reading 3: cells of the Binance timed layout run one at a time, because two over-fill the GPU.
- **Done, with QA PASS and merged** (each item's BACKLOG line has its evidence):
  - **NT-416:** the GPU regime per run.
  - **NT-356:** monitor v5, opt-in.
  - **NT-390 with NT-358:** the screen's masked-step and output-check rules.
  - **NT-422 and NT-424:** the parallel-cell guards, and the reference cell measured.
  - **NT-425:** baselines, one repair round.
  - **NT-426:** the LR-clock gate.
  - **NT-419 and NT-427:** the idle GPU reading flagged, and PNGs that wait.
  - **NT-417:** a stage-2 screen; neither arm passes.
- **NT-421, done** (qa-deep PASS on 64640dfd, every number recomputed; merged 54c66178): monitor v6, opt-in by path,
  every rule that ran passed. 11 of 22
  held-out cells fit the 3-hour cap. The lead does not ask for the 1.7 GPU-h more: 22 cells would still not bound the
  false-alarm rate near 5%. That needs about 59 cells and question B's fresh windows.
- **NT-423 criteria 2-4 merged** (`qa` PASS on c0e7c262; merged d168a04e). Criterion 1 is a GPU measurement with the
  implementer's script.
- **GPU** (all in the slow regime):
  - NT-356: one pair and singles, to 00:01;
  - NT-417: 167.9 cell-minutes, 01:05-05:13, with 83.5 minutes waiting on the launch gate for `pytest -n` (NT-428);
  - NT-424: 16.1 minutes, 05:33-05:50;
  - NT-421: 2.69 GPU-h, 05:56-08:40.
- **Filed:** NT-416 to NT-436.
- **Corrections:** the lead wrote clock times without checking the clock (NT-417's and NT-426's done times, NT-424's
  window). They were corrected from the run ids and `date` the same night.
- **Agent ledger** (tokens and time as the harness reported them; each item's BACKLOG line has its own):
  - NT-416: `implementer` (see BACKLOG) and `qa` 155k (about 2 h).
  - NT-356: experimenter-maths 307k (about 3 h 30 min) and qa-deep 231k (about 7 min).
  - NT-390/358: `implementer` 287k (about 1 h 33 min) and `qa` 186k (about 16 min).
  - NT-422 and NT-424:
    - `implementer` 283k (about 36 min), then 365k in all with NT-424 (about 1 h 9 min more);
    - `qa` 164k (about 11 min) and 177k (about 15 min);
    - NT-424's measurement, `experimenter` 194k (about 21 min).
  - NT-425: `implementer` about 290k in all, with one repair round; `qa` 145k (about 10 min) for round 1.
  - NT-417: experimenter-maths 381k (about 5 h 16 min, the SPEC and the screen) and qa-deep 229k (about 6 min).
  - NT-421: experimenter-maths 274k (the SPEC, about 53 min) and about 226k more (the calibration and the runs, about
    3 h 10 min); qa-deep 275k (about 8 min).
  - NT-426: implementer-maths 310k (about 75 min) and qa-deep 157k (about 4 min).
  - NT-419 and NT-427: `implementer` 206k (about 25 min) and `qa` 123k (about 6 min).
  - NT-423: `implementer` 252k (about 53 min) and `qa` 151k (about 54 min).

## In progress / blocked

- **The night of 2026-12-23 (D-088, D-089), written at 08:52; the handoff after 11:00 replaces this note.** Each item's
  BACKLOG entry names its branch, commit and QA verdict; evidence `runs/impl_logs/nt-<id>/`; QA reports in
  `D:/Разобрать/nt/nt_scratch_1223/qa<id>/`.
  - **On the plan** (315e4958, pushed 08:48, CI queued): the group NT-169, 209, 434, 168, 103, 382, 320, 315, 392, 376,
    470, 129, 441 with their batches, all with a QA PASS or lead-verified. After a green CI their items become `done`;
    then the worktrees `nt_169`, `nt_209`, `nt_434`, `nt_103`, `nt_382`, `nt_320`, `nt_315`, `nt_392`, `nt_376`,
    `nt_129`, `nt_470`, `nt_168`, `nt_055` may go.
  - **In review:** NT-063 (with 324, 437 (3)), NT-020 (443), NT-445, NT-446 (015), NT-438 (319 (1)).
  - **In work:** NT-023 (021, 022, 211), NT-343 (138, 161, 462), NT-380 (386, 363, 402, 440), NT-091 (093, 436), NT-126
    (135, 089, 090), NT-403 (058, on top of `nt-045`, whose QA passed), NT-151 (079, 057, 468), NT-172 (442, 158).
  - **Notebooks** (01 to 07 and 09): once, in a window without GPU cells at about 09:45 to 10:15. `nt-045` and `nt-403`
    merge with them, because their tests want executed notebooks.
  - The second session («Торговые сети и алгоритмы») has the branches `nt-hyp-night` (merged as labelled leads at
    about 10:45) and `nt-438`. Its GPU queue stands still until the lead's message after the notebook window.
  - Temporary files of the night in `D:/Разобрать/nt/`: `gpu_cell.lock`, `gpu_cell.wait`, `suite_window.lock`,
    `nt_scratch_1223/` (its `gate.py` is the memory gate, now with wider limits because no GPU cell runs). A lock whose
    process is gone is abandoned. The trial branches `nt-batch`, `nt-batch2`, `nt-batch3` on origin are the lead's.
- **NT-423** stays in progress for criterion 1: the experimenter's `measure_output_checks.py` on the GPU, a few minutes.
- **v6 by name:** not registered; v2 stays the default (D-083). qa-deep notes that v6's high side has a thin margin
  (calibration max 0.4738, held-out H11 0.4645, against 0.5).
- **The GPU** is idle since 08:40. Before the next timed GPU job (question N): a reboot, then NT-415's 5-minute check.
- **The other sessions on this machine** (ЕКБ and the Tashkent session) hear of each GPU job before it starts, and write
  to us before any heavy run of theirs (Visum). Both were told of every job tonight and that the GPU is free since 08:40.
- **Blocked:** NT-326 (question K), NT-336 (question G), NT-335.
- **Worktrees:**
  - pinned (keep): `nt_exp_funnel_night`, `nt_exp_acc_*`, `nt_exp_bisect336`, `nt_exp_nb336`, `nt_exp_333`,
    `nt_exp_354`, `nt_exp_312`, `nt_exp_357`;
  - tonight's study worktrees hold heavy run files that live only there, so they stay: `nt_exp_356`, `nt_exp_417`,
    `nt_exp_421`, `nt_exp_424m`; also `nt_exp_404`, `nt_exp_408`, `nt_exp_415`, `nt_exp_415_old`;
  - the implementer worktrees of merged branches (`nt_416`, `nt_424`, `nt_425`, `nt_426`, `nt_419`, and `nt_423` after
    its merge) may be removed with `git worktree remove`; never `git worktree prune` (question A).
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit). The scratch store `D:/Разобрать/nt/nt423_scratch` (NT-423's CPU smoke) may
  be deleted.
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

0. **Owner gates:**
   - question N: a reboot for the GPU's slow regime, then NT-415's 5-minute check before any timed GPU job;
   - G2 of the hub;
   - question K, which decides NT-326's share bounds.
1. **Lead, first:** check CI on the merged head of 2026-12-09 morning (NT-421, NT-423 and the handoff).
2. **Implementer slot,** in pick order (at most two agents with TensorFlow at once):
   - P2 (`experimenter-maths`, CPU and screen): NT-434 (`example_6h`'s clip rule fails every default trial);
   - P2 maths (`implementer-maths`): NT-411 (the engine test's flake under load; NT-435 may be its cause), NT-387,
     NT-392, NT-380, NT-382, NT-377, NT-378, NT-403;
   - P2 (`implementer`): NT-376;
   - P3 follow-ups of tonight: NT-428, NT-429, NT-431, NT-432, NT-433, NT-435, NT-436, then NT-402, NT-405, NT-409,
     NT-410, NT-412, NT-413, NT-420, NT-423's leftovers and the older P3 items in BACKLOG;
   - open parts: NT-374 (criterion 3) and NT-355 (its GPU timing waits for question G).
3. **Experimenter slot** (D-084: beside the foundation track):
   - NT-423 criterion 1: `runs/impl_logs/nt-423/measure_output_checks.py` on the GPU, a few minutes;
   - NT-417's follow-ups: train90 is the stronger lead. A stage 3 of a long training block needs question B's data;
     NT-430 is filed for its val/cal blocks;
   - NT-421's follow-up: a v6 that bounds the false-alarm rate near 5% needs about 59 held-out cells (question B's
     fresh windows);
   - seed ensembles (NT-315); NT-396 after question B; NT-336 and NT-355's timing after question G.
4. **Lead:**
   - NT-408's hub card (seq 5): resume NT-408's experimenter to add the buy-and-hold rows and a `make_card.py`, then
     extend `tests/test_hub_cards.py`;
   - NT-319 and NT-347, the lead's own P2 items.
