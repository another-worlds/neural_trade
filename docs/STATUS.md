# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-23 about 14:45 (the end of the
night of D-088 and D-089):
- this session took backlog items and integrated them: 103 are done, 88 new ones are filed;
- a second session tested hypotheses and built new trading networks on the GPU (branch `nt-hyp-night`, D-089): nothing
  of it can be traded, two of its results repair the network;
- the fast suite of any branch and the slow suite now run on GitHub on request (D-091)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:**
  - green on 93c47989 (run 51295442136), the first handoff of the day; after it only records and the
    second session's corrections;
  - green on 56de4bed (run 51269720950), the merged code of the night with its executed notebooks;
  - the slow suite: green on 1dc471a9 (run 51282801380): 12 jobs, 8 to 24 minutes each.
- **Records:** the training record (`golden_nt312.npz`) and the scoring record (NT-128, NT-470: 3,090 arrays, 20 s, no
  TensorFlow) are equal on the merged code. Tests that need no TensorFlow have their own tier (NT-131).
- **Notebooks** 01 to 10 are executed on the merged code; reference run `20261223T044444Z-1a3b3249-dirty-d2a037b4`,
  served epoch 6. QA recomputed 40 printed values, all equal. One statistic misleads: the rank among random entries
  counts a rising market as skill for a strategy that only buys (NT-516).
- **Money (D-084):** nothing the project has pays at 10 bps per side.
  - The default strategy trades 46 times a day with a gross edge of 0.48 bps per round trip and loses about half its
    equity per 10-day block (question L).
  - None of the 58 leaderboard rows that trade is estimated to pay even 1 bp per side (`yardstick_s1`; as a column of the
    board: NT-523). Direction times size finds no trades that pay a round trip of 20 bps: 30, 130 and 75 trades in 6.5
    years, none shown to earn (`edge_size_s1`).
  - The second session's slow rules and its network trained on its own profit are leads at best: none is shown to be
    better than holding bitcoin (`runs/experiments/hyp_night_v1/JOURNAL.md`).
- **Model quality:**
  - The default network is the hygiene bundle (D-073). Its direction is level with the simple models, not above them (a
    13-feature logistic); its variance head loses to HAR on 23 of 23 blocks, by 0.0073 CRPSS at the same scale (NT-309,
    `har_anchor_s1`).
  - Two repairs are built and off by default (`VARIANCE_CALIBRATION`, NT-438): one scale per horizon fitted on the
    calibration block closes about 55% of that gap, and HAR in the head's place closes it. A default change needs a
    stage 3: `other_years_s3` is registered and queued (15 Bitstamp blocks of 2021 to 2025, NT-438 (6)). The five closed
    Binance blocks stay closed.
  - 19 indicators in place of the 8 returns in the direction skip gain +0.0083 AUC on the 14 blocks that chose them and
    nothing on other days: -0.0004 [-0.0029, +0.0018] on 160 Bitstamp blocks since 2021 (`ind_skip_s2`, NT-450). The
    network's direction equals its logistic start, so inputs are screened with logistics on the CPU first (NT-520).
  - For a linear reader the 60-minute window costs 0.002 to 0.004 AUC of direction (`memory_s1`; ROADMAP R6).
  - Averaging several trainings helped the network before D-073 (+0.0161 h1 AUC on capacity_v1, NT-315). Today's default
    gains +0.0013 AUC and +0.0007 CRPSS on 14 Binance blocks, because its trainings hardly differ (`ensemble_s1`, NT-514).
  - `WINDOW_NORMALIZER: window_sigma` (NT-107) and train90 (NT-417) stay leads; both need question B's data.
  - Learned periods, on a linear model: a random search with as many fits was as good as the gradient, and neither is
    shown to beat the textbook periods when the move starts one minute later (D-092 and its note).
- **Switches added this night, all off by default;** each needs its own A/B (D-045):
  - `EPOCH_SELECT_METRIC` (NT-103; A/B NT-482); the unsigned-target head (NT-320; study NT-515);
  - `INDICATOR_WARMUP`, `INDICATOR_VOLUME_FLOOR`, `INDICATOR_NORMALIZE` (NT-392, NT-394, NT-136; A/B NT-484);
  - `VAC_OVERFLOW_FORM` (NT-126: the gradient of the default form has the wrong sign, so NT-006 may judge only the new
    form) and `HD_LOCAL_VOL` (NT-135);
  - `VARIANCE_CALIBRATION`, `CONFORMAL_SCALE: har` (NT-438, NT-319).
- **Training safety (D-074):** an epoch whose validation pass masked a value is never served (NT-481); the overfitting
  detectors can judge only the epochs whose weights are served (NT-382, a parameter of the thresholds file); a masked
  step no longer turns epoch means into NaN (NT-387); GRAD_CLIP_NORM is checked before training (NT-380). v2 stays the
  default thresholds file (D-083).
- **Statistics:** the report's Diebold-Mariano cells and ranked metrics use chunks of bars with a t test (NT-127,
  NT-446), because the 80-bar blocks rejected a true null in up to 25% of draws. The comparator prints the break-even
  correlation (D-090, NT-441); two old studies are fragile by it (D-057, capacity_v1). No verdict changed. The label
  will change: neighbouring folds correlate because effects change over the years, and the share of common training bars
  does not measure that (`fold_corr_s1`, NT-524).
- **Speed (D-018):** the night's merges did not slow the training step: new over old code 0.94 [0.86, 1.02], measured in
  alternating blocks (`runs/impl_logs/speed-1223/`). The machine is still in its slow regime (question N): a step of the
  reference setup takes about 0.41 s on a quiet machine and took 0.18 s on 2026-12-02.
- **Memory** stopped work eight times this night (02:01, 02:13, 03:01, 06:41, 07:50, 08:04, 09:48, 10:36), and C: fell to
  0.6 GB (question M). `scripts/machine_gate.py` (NT-169) is the gate every run of size passes now.
- **Known defects:** one huge gradient element passes the finite check and turns the weights into NaN (NT-142); dollar
  units without the switch (NT-107); views that ignore the new indicator switches (NT-483); the soft rolling high and
  low near a whole period (NT-495, NT-503); one NaN prediction stops a cell's scoring (NT-486); NaN passes the
  strategies' gates (NT-491); a run bundle without its calibration is served without a word (NT-506); the NLL term
  differs between GPU and CPU (NT-493); the engine test's rare flake (NT-411, perhaps NT-435).
- **Data:** the long file is not Binance (NT-308, question B). Its direction AUCs until 2020 are 0.03 to 0.04 too high,
  because they count the jump from the last trade of a minute to the next one (NT-519). The project's own findings on
  that file (folds of 2023 and early 2024) stand without the jump: it costs them 3 to 5% of the skill
  (`stored_audit_s1`).
- **Verdicts** need 3 seeds per fold (D-070), deterministic arms (D-082), and state what their folds share (D-090).

## Done this session (2026-12-23 01:17 to 14:45, the night of D-088)

- **Owner:** D-088 (this session takes backlog items by itself, at least until 11:00) and D-089 (the second session).
- **Decisions of the lead, each revocable by the owner:** D-090 (what the folds of a verdict share), D-091 (CI on request
  for a work branch, the slow suite included), D-092 (a random search beside every claim that learned indicators help).
- **103 items done** (each BACKLOG line has its branch, tests and QA verdict). By theme:
  - **maths and loss terms:** NT-126, 135, 089, 090, 392, 394, 136, 387, 320;
  - **statistics:** NT-127, 446, 015, 178, 441, 437, 453, 474;
  - **training and its guards:** NT-103, 481, 386, 363, 402, 440, 391, 383, 429, 431, 366; code only: NT-380, NT-382;
  - **experiment engine:** NT-315, 478, 063, 324, 168, 171, 364, 445, 172, 442, 158, 091, 093, 434, 423, 436, 438, 444;
  - **backtest and strategies:** NT-016, 409, 081, 145, 146, 150, 151, 079, 057, 468, 500;
  - **figures, notebooks and the hub:** NT-020 to 023, 211, 443, 403, 058, 502, 139, 213, 045, 343, 138, 161, 462, 086,
    347, 518;
  - **tests, CI and the machine:** NT-055, 056, 128 to 132, 169, 170, 193, 206, 208, 209, 317, 339, 346, 348, 374 to
    376, 379, 428, 439, 447, 461, 470;
  - **studied, not adopted:** NT-450 (the second session's study).
- **The second session** (branch `nt-hyp-night`, merged up to 4390d8f6): 29 studies. 26 are finished, all exploratory:
  `qa-deep` checked 24 of them, the lead recomputed `ensemble_s1` and `fold_corr_s1` and the averages of `memory_s1`,
  whose inputs nobody has checked yet (`runs/impl_logs/night-1223/checks/`). Its page:
  `presentations/10_night_networks.html`; its summary with the size of the evidence:
  `runs/experiments/hyp_night_v1/JOURNAL.md`; its backlog items: NT-450 to NT-459, NT-519 to NT-521, NT-523 and NT-524.
- **GPU:** NT-423 16.6 min; notebook routine 21 min; the step-time comparison, 7 minutes. The rest was the second
  session's queue (5.2 hours of cells from 02:00 to 11:08, 0.9 of them stopped for memory, and more since).
- **Agent ledger:** 74 agents, 21,420,625 tokens (the peak of each agent, as the harness reports it), one row per
  work in `runs/impl_logs/night-1223/agents.md`.
- **Rules that were broken:**
  - three agents and once the lead started a small run without a GO from the memory gate. The role files now name
    `scripts/machine_gate.py`, whose exit code stops a chained command;
  - the self-test of `policynet_s1/data.py` read the five closed Binance blocks and the lockbox at 02:42; nothing was
    chosen from it (question B);
  - `ind_skip_s2` used 197 GPU minutes, 17 over the three hours of a study: its queue counted only the finished cells;
  - 27 headless Edge processes of our own renders stayed alive and held memory; NT-462 ends them now;
  - two commits with corrections after QA (`nt-382`, `nt-434`) were left out of the merges and found at the handoff:
    check `git log remediation/plan..nt-<id>` before a worktree is removed.

## In progress / blocked

- **This session's own items:** none is open.
- **The second session goes on** (D-089), queue `hyp_night_v1/gpu_queue.py` in `D:/Разобрать/nt/nt_hyp_night`:
  - `planted_indicator_v1`, 5 of 11 cells done at 14:44, the end about 15:50 (an estimate);
  - then `other_years_s3`, the stage 3 of NT-438 (6): 15 cells in the fast mode (the note under D-082), about 130 GPU
    minutes, the end about 18:00 (an estimate);
  - beside them a CPU study, `luck_line_s1`: how good the best of many settings looks by luck, for NT-050;
  - it writes the reports on `nt-hyp-night`. If it ended earlier, the next session runs
    `planted_indicator_v1/analyse.py` and `other_years_s3/report.py` under their SPECs;
  - **the next session merges that branch's head** (D-033: every REPORT read, `test_hub_cards` run).
- **Blocked:** NT-319 (2)(3) and NT-382 (2) (question B); NT-326 (question K); NT-336 (question G); NT-335; NT-051.
- **Waits for a quiet machine:** NT-380 (3), the cost of a cold census
  (`runs/impl_logs/nt-380/scripts/interleaved_cost.py`).
- **Before any timed GPU job:** the slow regime (question N). To compare two versions of the code in it, use
  `runs/impl_logs/speed-1223/step_ab.py`: alternating blocks, 12 minutes.
- **The other sessions on this machine** (ЕКБ and the Tashkent session) hear of each GPU job before it starts, and write
  to us before any heavy run of theirs (Visum).
- **Locks:** `D:/Разобрать/nt/gpu_cell.lock` is the second session's driver's, one per cell. While its queue runs, start
  `scripts/machine_gate.py` with `NT_GATE_FOREIGN_CELL_LOCKS=D:/Разобрать/nt/gpu_cell.lock`. The scratch gate of the
  night (`nt_scratch_1223/gate.py`) is that session's until then. A lock whose process is gone is abandoned.
- **Worktrees:**
  - pinned (keep): `nt_exp_funnel_night`, `nt_exp_acc_*`, `nt_exp_bisect336`, `nt_exp_nb336`, `nt_exp_333`,
    `nt_exp_354`, `nt_exp_312`, `nt_exp_357`; also `nt_exp_356`, `nt_exp_417`, `nt_exp_421`, `nt_exp_424m`,
    `nt_exp_404`, `nt_exp_408`, `nt_exp_415`, `nt_exp_415_old`; the second session's `nt_hyp_night`, `nt_hyp_ci`,
    `nt_438`;
  - this session's own worktrees of the night are gone; their branches stay;
  - never `git worktree prune` (question A).
- **Branches on origin** that were only trials of a merge and may go when the owner agrees: `nt-batch`, `nt-batch2`,
  `nt-batch3`, `nt-batch6`, `nt-batch7`, `nt-batch8`, `nt-batch9`, `nt-batch10`.
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit); `D:/Radobrat_placeholder`. Stray files of our agents that the safety check
  did not let them delete: `targeted.txt` and `mutants_run.txt` at the root of Git Bash, `tmp_x` in
  `C:/Users/Step/AppData/Local/Programs/Git`.
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (21 open: 11 live, 10 parked)

The hub's «Вопросы» tab shows these in Russian (D-077). Its build checks this list against `docs/hub/content.py`
`QUESTIONS`, so keep one line per question, starting `- **<id>** (<date asked>)`.

Live (they block current work):

- **N** (2026-12-06) A reboot for the GPU's slow regime (NT-415).
  - **The problem.** Since about 01:00 on 2026-12-04 every GPU epoch takes about 1.5 times longer. The same cell on the
    same 2026-12-01 code trained at 18.4-19.3 s per epoch then, and takes 27.9-33.2 s now.
  - **Not the code:** the old code is as slow today, and the monitor costs 0.6%.
  - **New (2026-12-23):** on the reference setup it is worse, about 2.2 times: a step takes about 0.41 s on a quiet
    machine and took 0.18 s on 2026-12-02. The link still reads gen 1 x8 in every reading under load.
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

- **L** (2026-12-04) Trading costs in the yardstick (D-044 against D-084). At cost 0 the board rewards trading that
  cannot pay off (D-084): the default strategy makes 0.48 bps per round trip, 46 times a day, and loses about half its
  equity per 10-day block at 10 bps per side (vol_sizing_s1). NT-388, NT-398 and nt107_nt395_s2 found three more such
  cases. New (2026-12-23, `runs/experiments/yardstick_s1/REPORT.md`): the three rules on real rows, six networks times
  nine strategies, guard-rails included. On nine blocks nobody wins under any rule: holding is better even at cost 0.
  On five blocks today's rule crowns `liberal` on `hygiene` (mean of three seeds: Sharpe 6.2, +1.1% a block, rank 88),
  which loses about 11% of the account per 10-day block at 10 bps per side; with the costs counted, by (b) or by (c),
  nobody wins. So the numbers say: count the costs. They do not separate (b) from (c): the difference rests on one row
  whose three seeds differ much (Sharpe 9.3, 5.0, 4.2), and (b) failed its own registered test (7.4% of the pairs of
  losing rows in the wrong order, 5% allowed). None of the 58 rows that trade is estimated to pay even 1 bp per side:
  the best come out at zero at 0.51 and 0.78 bps. That number becomes a column of the board under every option.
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
  (about 0.3 GPU-h, an estimate) needs this answer. New (2026-12-23): `runs/impl_logs/speed-1223/step_ab.py` trains two
  versions of the code in alternating blocks, so the machine's state falls on both; one comparison to about 3% takes
  about 40 minutes (an estimate). A ratio measured in the slow regime may differ from the fast one.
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
  one stage 3 only the lockbox is left, so (c) would also supply the fresh folds that verdicts need. New (2026-12-23):
  Binance minutes of 2017 to 2025 can confirm changes of the network. They cannot confirm the night's trading leads,
  which were found on the same days of another exchange. HAR in place of the variance head is being checked on 15 blocks
  of the present file (`other_years_s3`); if that does not settle it, this history or the five blocks do. A self-test of
  the second session read the five blocks and the lockbox at 02:42; nothing was chosen from it. Two blocked items wait
  for this answer: NT-319 (2)(3) and NT-382 (2).
  - (a) keep it, documented;
  - (b) re-stamp its clock and mask the seams;
  - (c) download Binance BTC/USDT 1-minute 2017-08..2025-09 (recommended).
- **M** (2026-12-05) A page file on D: (D-085: "the owner decides whether to free more"). Live again since 2026-12-23:
  memory stopped our work eight times in that night, and C: fell to 0.6 GB at 02:14. The limit is 64 GB of RAM plus
  the page file: 80 GB with a file of 16 GB, 82 GB today, 95-98 GB once it has grown into all of C:'s free space,
  which is where the Visum runs of the Tashkent session stopped twice (89 and 94 GB). D: is a partition of the same
  NVMe SSD, so a page file there is as fast, but it has only about 18 GB free (51 GB on 2026-12-05). A 32 GB file
  needs about 25 GB freed on D: first. The largest folders of `D:/Разобрать/nt` that are old: `nt_mm_cache` 7.2 GB,
  `nt_scratch` 5.5, `nt_mm_env` 5.2, `nt_tactical_geom2` 5.2, `nt_mm_legacy` 5.0, `nt_qa` 4.2, `nt_tactical_newnet`,
  `2` and `3` together 2.6, `nt_tactical` 1.4, `nt_t06_cache` 1.0 (the whole list, 375 folders and 120 GB:
  `D:/Разобрать/nt/nt_scratch_1223/joint/sizes_nt.txt`). Nothing of it is deleted without your word. Only the owner
  changes the machine's settings; Windows may ask for a restart (question N can share it).
  - (a) name the folders that may go, then add a fixed 32 GB page file on D: and fix C:'s at its present 16 GB: the
    limit becomes about 112 GB, and paging no longer fills C: (recommended; rule 8 of `scripts/machine_gate.py` then
    needs a change);
  - (b) the same page file on D:, and C:'s keeps growing as now;
  - (c) leave it: the gate for memory and the other sessions' guards stay the protection.

Parked (a paused track, or work runs on a default meanwhile):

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
   - question M: what may go from D:, because two TensorFlow runs at once are the limit until then;
   - question B: its answer opens NT-319 and NT-382, and the check of HAR in the variance head's place if
     `other_years_s3` does not settle it.
1. **Lead, first:** CI on the handoff head; the second session's reports (`nt-hyp-night`), then its worktrees. When
   `other_years_s3` confirms HAR (V1), the lead decides about the default (NT-438 (6)) and files the edit.
2. **Implementer slot,** in pick order; items on one line are one batch with one branch (their BACKLOG entries say why):
   - wrong or misleading numbers: NT-516 (with NT-458 after question L); NT-486, NT-491 and NT-506 (a
     missing value or a missing calibration passes in silence); NT-523 (the cost at which a row pays); NT-418;
   - training: NT-142, NT-192 and NT-460 (non-finite steps, the overflow confirmed by numbers; `implementer-maths`);
     NT-134, NT-162, NT-449 and NT-456 (the loss-weight calibration, `implementer-maths`); NT-049, NT-137, NT-140,
     NT-163, NT-164 and NT-062; NT-448 with the next thresholds file;
   - indicators (`implementer-maths`): NT-495 and NT-503; NT-483;
   - evaluation: NT-013, NT-014, NT-180, NT-344, NT-153 and NT-475; NT-494; NT-519 (the start of the target move,
     `implementer-maths`; before anything else is trained or scored on the Bitstamp file);
   - engine and tests: NT-480; NT-411 with NT-410 and NT-435; NT-469 and NT-471; NT-479, NT-190 and NT-207 (1)-(4);
     NT-133; NT-212 and NT-154; NT-210; NT-080;
   - P3 of the night: NT-511 (figures), NT-497 to NT-499, NT-501, NT-504, NT-507 to NT-510, NT-512, NT-513,
     NT-522 (the newcomer's first task).
3. **Experimenter slot** (D-084: beside the foundation track). The queue of the second session ends first. Then:
   - NT-482: a cheap screen of `EPOCH_SELECT_METRIC` on the dev folds, then its A/B; NT-451 asks the same of direction;
   - NT-520: indicators with periods up to a day, averaged over the whole past, as the input of the direction: logistics
     on the CPU, on days nobody has looked at (question B), after NT-519;
   - NT-457: the size of a move as a t distribution with one scale per horizon (CPU first);
   - NT-515: the unsigned head against the HAR logistic, after NT-480;
   - NT-006 with `VAC_OVERFLOW_FORM` and `HD_LOCAL_VOL` on (D-052: 7 to 10 GPU-hours; in the slow regime about twice
     that, an estimate, so after question N);
   - NT-524 before the next stage-3 SPEC: the label "fragile" by a measured correlation (CPU);
   - after question B: NT-396, NT-452, NT-521; NT-514 only for the size of the move.
4. **Lead:** NT-061 (the TF32 decision; with NT-060 it closes MVP-6). MVP-5 closed this night. MVP-2 waits for NT-050,
   MVP-3 for NT-051 and MVP-4 for NT-052 (ROADMAP "Order").
