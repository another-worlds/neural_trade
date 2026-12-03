# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-03 evening (D-078: the hub vision board's
round 6, graphics first, after the owner's critique)._

## Tonight (2026-12-03 20:09 to 2026-12-04 09:00, D-080)

- **Done tonight:**
  - NT-349 (the hub's data model) and NT-351 (role holders), each with QA PASS and CI green (run 47138459924);
  - NT-350, the new hub page: QA PASS in round 3, merged d0841765, published as version 11 (gate G1); CI green
    (run 47152632080);
  - NT-352 (docs drift);
  - two newcomer tests: 80-95 to 50-55 minutes, and 27 to 12 gaps (`runs/impl_logs/newcomer/`).
- **Running:**
  - NT-326's re-QA (qa-deep), after repair round 1 (v3 thresholds);
  - NT-334 (the monitor switch, implementer);
  - NT-333 (thresholds v2, experimenter-maths, GPU).
- **Next:** NT-329 after NT-326 merges, then STATUS "Next".
- **GPU budget, stated before each launch:**
  - NT-333 up to its 3 GPU-hours (used 1.42);
  - NT-354's criterion-5 cell up to 20 GPU-minutes (used about 12);
  - NT-312's measurement up to 60 GPU-minutes (used 39.5);
  - NT-357's full-block overfit run up to 30 GPU-minutes (running).
  - NT-336 waits for question G.

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:** green on ddfd9be5 (run 46970116426). Before the night's last push, on 9846037b: fast suite 3766 passed after one
  evidence fix (`D:/Разобрать/nt/nt_qa/night_1203/fast_suite.log`), slow suite 79 passed (`slow_suite.log`), golden equal.
  - CI on 161c6b9b failed on two CI-only test issues, both fixed:
    - the panel-resume test raced a sweep that outran its 300 s wait (b539b0d1);
    - the NT-340 probe-value test compared Linux values with a Windows fixture (4ae1f974; NT-346).
  - **CI green on 4ae1f974** (run 47010990905). NT-325, NT-328, NT-331, NT-309, NT-332 and NT-340 are done with that
    run, and the hub is rebuilt.
  - **CI green on 2311b06c** (run 47054006884): D-077 (roles, hook, off-plan items) and the hub's «Вопросы» tab.
  - **CI green on b8144e2c** (run 47067420819): the hub critique's page and research.
  - **CI green on 7f69de6e** (run 47084349126): the hub vision board, rounds 4 and 5. The `unit` job now runs 40-53
    minutes (NT-348).
  - **CI green on 427715b5** (run 47117563365): the hub vision's round 6, graphics first, and the text budget check (D-078).
  - **CI green on 43781917** (run 47138459924): NT-349 merged (the hub's data model); NT-349 and NT-351 are done.
  - **CI green on a99c94eb** (run 47152632080): NT-350 merged (the new hub page), which is done.
- **Model quality** (unchanged tonight): the default network is the hygiene bundle (D-073, NT-323 done). Its direction
  is level with a 13-feature logistic on the same bars, not above it; its variance head loses to HAR and rv_gauss (below). New: every report carries the honest yardsticks (NT-309):
  rv_gauss, HAR, contrarian, unmasked AUC, and the network-minus-baseline gaps with the report's own noise z. On four
  stored cells the network's variance head loses to rv_gauss (CRPS) and to HAR (Spearman gap -0.026 to -0.093, z -3 to
  -5; qa-deep recomputed them from raw bars).
- **Training safety (D-074):** NT-325 (the preflight: the effective config and a knob census before the first step,
  blocks by default, cold census about 23 s, cached 0.005 s), NT-327 (detectors) and NT-328 (live panel, notebook 10)
  are in. NT-326 and NT-329 are next.
- **Speed (D-018):** the reference step is 4.7% slower than on 2026-10-04 (0.1795 against 0.1714 s/step on a quiet
  machine). NT-336 narrowed it to the first six commits after d1f6fa9; nt-037 (per-step gradient health and the probe's
  `tf.cond`) is the first suspect by code. GPU cap reached: question G.
- **Known defects:** dollar units (NT-107); EWMA restarts at the window start; NT-322; `val_loss` flips 2 float32 ULP
  between processes (NT-337).
- **Data:** the long file is not Binance (NT-308, question B). Verdicts need 3 seeds per fold (D-070).
- **Organisation (owner, D-077, 2026-12-03 day):**
  - maths items run on Opus 5.5 max (`implementer-maths`, `experimenter-maths`; QA by qa-deep);
  - the other implementer and experimenter work runs on Opus 5.5 medium;
  - Sonnet runs only on the tracker, and the agent hook denies it elsewhere;
  - the nine items stale in-progress since early October are `todo (off-plan)`;
  - the owner's questions are on the hub's «Вопросы» tab.
- **Hub critique (2026-12-03, `/research`, workflow wf_ea525545-5c7):**
  - outputs: `docs/research/2026-12-03-hub-critique/`, and page 9 `presentations/9_hub_critique.html` for the owner;
  - 14 ranked recommendations; 3 need the owner, and they are question H;
  - NT-347 is filed for the live defects;
  - cost: 8 agents and 2.27M tokens against the ceiling of about 1M stated in advance. The estimate was wrong, and the
    `/research` skill now plans about 300k per agent.
- **Hub vision board (G0 passed 2026-12-03, D-079; question I answered):**
  - the owner's request: a hub built around the work of each role, on industry standards, with the owner's proposals
    criticised (`docs/qa/2026-12-03-hub-vision.md`); the standards research is `docs/research/2026-12-03-hub-vision/`;
  - builders `docs/presentation/hub_vision/` read the repository files. The board, the concept and the owner's personal
    aggregates stay local (`D:/Разобрать/nt/nt_qa/hub_vision/`), because the repository is public;
  - 10 concept screens on the project's data, shot at 1440 and 390 px. The shots fail when a count differs between two
    screens of one state or a page overflows at 390 px;
  - an independent reviewer graded five rounds against a fixed rubric, with a target of 4.0 per screen:
    - the concept's mean went 3.31, 3.58, 3.78, 3.45, 3.79; in round 5, 4 of 10 screens reach 4.0;
    - today's hub scores 2.47;
    - the stop rule, written before round 5, ends the grading there; round 5's fixes are G0 debt for phase P0;
  - cost: the standards research 4 agents, 0.78M tokens. Rounds 4 and 5 took 130k and 140k tokens; rounds 1-3 are
    estimated at about 120k each;
  - **G0 approved (owner, D-079: «Запускай»)**: phases P0 and P1 run to gate G2 (Track HUB: NT-349, NT-350, NT-351); the
    board's decisions 2-8 take their defaults; roles get holders, and an agent may hold a person's role within limits;
  - **round 6 (D-078):** the owner's critique of round 5: «Очень мало визуализаций и графики. Перегруз текстом». Read as
    option (b) of question I. The lead's rework, with no agents:
    - a chart kit `docs/presentation/hub_vision/viz.js` and the board's script `board.js`;
    - the check `docs/presentation/text_budget.py`, whose budgets were fixed before the rework;
    - the concept: 3,029 → 579 words, 1 → 31 charts, every screen at a visual share of 0.37-0.46;
    - the board: about 2,960 → 726 words, every chapter at a visual share of 0.35-0.67;
    - `shots.py` now fails on a breach of the budget;
    - the reviewer did not grade round 6; the text budget checks it.

## Done this session (2026-12-02 22:20 to 2026-12-03 ~05:30, D-076; ultracode off)

- **Merged and pushed:**
  - NT-323 + NT-327 (CI 46952032251 green);
  - NT-332: the probe test now takes 116 s and 1.9 GB, against about 1,100 s and 19 GB;
  - NT-328: the live panel;
  - NT-331: the screen trains the default network; on the GPU it costs the same (ratio 0.998);
  - NT-309: the honest yardsticks;
  - NT-340: the gradient probe is one Jacobian, 1.7-2x the probe-off run and 2.8 GB, against over 8 GB before;
  - NT-325: the preflight.
- **Blocked:**
  - NT-335: `val_loss`'s float32 total flips per process. The lead's test rule (5952752c) judges it within 4 ULP; NT-337
    is filed.
  - NT-336: GPU cap.
- **Notebook routine:** 01, 04, 09 and 10 executed on run 20261202T223511Z-0d2047cd-dirty-09778eb4; `check.py` gives 61
  figures, all clean. The lead looked at notebook 10 and a sample of 04. Golden equal on the merged head (841a2fba).
- **The lead's error:** CPU-heavy suites ran in parallel with the NT-336 GPU timing and spoiled about 40% of its runs.
  RUNBOOK "GPU rules" and `experimenter.md` now require a quiet CPU for timing runs.
- **Filed:** NT-337 to NT-345 (follow-ups of tonight's QA). A note on D-026: the probe's cost was measured.
- **GPU:** NT-336 about 2.75 GPU-h (cap 3.0); the notebook routine about 8 min; the NT-331 timing about 17 min.
- **Agent ledger** (tokens; wall time):

  | item | implementer | QA rounds |
  |---|---|---|
  | NT-335 | Sonnet: 213k (2 h 28 min) and 166k (65 min), not fixed | - |
  | NT-336 | experimenter Sonnet: 214k (4.5 h), blocked | - |
  | NT-325 | Sonnet: 446k and 121k; Opus (round 2): 224k | qa-deep: 261k FAIL, 202k FAIL, 166k PASS |
  | NT-328 | Sonnet: 402k, 130k, 27k | qa-deep: 219k FAIL, 284k PASS |
  | NT-332 | Sonnet: 187k, 26k | qa Opus: 175k PASS (with the NT-335 rule) |
  | NT-309 | Sonnet: 237k, 41k | qa-deep: 247k FAIL (one import), 174k PASS |
  | NT-331 | Sonnet: 186k | qa Opus: 145k PASS |
  | NT-340 | Sonnet: 185k | qa Opus: 168k PASS |

  Earlier in the night: NT-323 re-QA 158k, NT-327 re-QA 128k, the D-018 speed experimenter 131k (about 71 GPU-min).

## In progress / blocked

- **NT-326 (contract part 2), repair round 1:** `implementer-maths` on `nt-326` since 2026-12-03 evening; qa-deep had
  failed criterion 3 only (a dead Casimir passes; a 4-horizon config is blocked falsely). After a PASS: merge, then one
  slow suite (D-059).
- **Blocked:** NT-336 (question G) and NT-335 (the residual in-process weight gap is not reproduced with
  `DETERMINISTIC_GRU` on).
- **Done tonight with CI green** (run 47010990905 on 4ae1f974): NT-323, NT-327, NT-330, NT-332, NT-328, NT-331, NT-309,
  NT-340, NT-325.
- **Pinned worktrees (keep):** `nt_exp_funnel_night`, `nt_exp_acc_seeds`, `nt_exp_acc_binance`, `nt_exp_acc_h`; merged
  branch worktrees `nt_305` to `nt_313`, `nt_323` to `nt_340`; NT-336's `nt_exp_bisect336` and `nt_exp_nb336`.
- **Worktree links (2026-12-03 night).** Two QA agents ran `git worktree prune`, as their role files then said.
  - It removed the admin entries of about 40 old worktrees. The folder move of 2026-11-27 had already broken their links:
    their `.git` files point to `D:/nt/...`. `nt_tactical` is among them.
  - Their files and branches are intact.
  - Relinking them, part of question A, now needs `git worktree add` rather than `repair`.
  - The pinned worktrees are intact.
  - `qa.md` and `qa-deep.md` now forbid prune. The QA worktrees `qa_326` and `qa_350c` remain, because the classifier
    refused one removal; the lead leaves them.
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit); `C:\Users\Step\AppData\Local\Programs\Git\tmp_edit.py`, a 1.5 KB scratch
  file an implementer left (the safety check refused the lead's delete; the owner may delete it).
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (18 open: 8 live, 10 parked)

The hub's «Вопросы» tab shows these in Russian (D-077). Its build checks this list against `docs/hub/content.py`
`QUESTIONS`, so keep one line per question, starting `- **<id>** (<date asked>)`.

Live (they block current work):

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
- **B** (2026-11-28) NT-308, the long file is not Binance:
  - (a) keep it, documented;
  - (b) re-stamp its clock and mask the seams;
  - (c) download Binance BTC/USDT 1-minute 2017-08..2025-09 (recommended).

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

0. **Track HUB (owner, D-079):** P0 and P1 are done (NT-349, NT-350, NT-351). **G2 is the owner's:** walk the "owner's
   morning" on the published hub and decide P2. NT-353 (P3 polish) waits.
1. **Implementer slot (training safety, D-074):** NT-326 repair round 1 (`implementer-maths`, D-077), then its re-QA
   (qa-deep); then NT-329 (the LR by measurement, `implementer-maths`; it also edits `training/preflight.py`, so after
   NT-326). Then NT-334 (a per-run monitor switch), NT-338, NT-342 and NT-345
   (tonight's follow-ups), NT-322, NT-310, NT-107, NT-319, NT-320.
2. **Experimenter slot:** NT-333 (monitor thresholds v2 on hygiene runs with the probe on, `experimenter-maths`; NT-340
   made the probe usable). NT-336 (`experimenter`) after question G, in a quiet window with no suites on the machine.
3. **Lead:** a code read of NT-336's six suspect diffs (no GPU) before any re-run.
