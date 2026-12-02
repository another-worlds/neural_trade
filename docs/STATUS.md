# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-02 ~10:45 (the night of D-072,
the funnel; in the morning, page 6 finished at the owner's request)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:** green on b7a68bef, the pushed head (run 46851005501), and on 4c6d2a93, the project hub (run 46846395730).
  The STATUS, decision and backlog commits are docs-only, so CI skips them.
- **Model quality:**
  - Today's default network ([acc_recheck_v1](../runs/experiments/acc_recheck_v1/REPORT.md)): direction at or below
    linear baselines; its variance head trails HAR by 0.068 Spearman.
  - **The hygiene bundle** ([funnel_night_v1 REPORT](../runs/experiments/funnel_night_v1/REPORT.md), qa-deep PASS):
    - size +0.055 Spearman, **confirmed** (5 never-scored folds × 3 seeds, NT-032 rule);
    - direction +0.020, inconclusive against +0.010;
    - CRPSS h1 +0.018;
    - on the same bars it is **level with HAR and a 13-feature logistic, not above them**.
  - **CPU** ([REPORT_cpu](../runs/experiments/funnel_night_v1/cpu/REPORT_cpu.md)):
    - a range-aware anchor beats close-only HAR on the ±1σ barrier touch: +0.024 AUC, confirmed on 18 folds;
    - indicators and regime keys add +0.011 over it, confirmed. The gain comes from unsigned stretch and hour ×
      weekend, not the oscillators.
- **Default change decided, not applied:** D-073 (lead, owner-revocable) adopts the hygiene bundle. NT-323 edits the
  defaults. Until it merges, the defaults are unchanged.
- **Known defects:** dollar units (NT-107); EWMA restarts at the window start; NT-322.
- **Data:** the long file is not Binance (NT-308, question B). Verdicts need 3 seeds per fold (D-070).

## Done this session (2026-12-01 21:00 to 2026-12-02 06:00; ultracode off)

- **funnel_night_v1**, the first night under the funnel (D-072):
  - **CPU:** stage 1 screens, a stage-3 confirmation on 18 folds, family attribution.
  - **GPU stage 2:** 27 cells, the finalist is `hygiene`.
  - **GPU stage 3:** 30 cells, verdicts above.
  - **Attribution screen:** 27 cells, exploratory. `VARIANCE_CONTEXT` carries about half of the size gain; the other
    two components are not shown needed.
  - **Lead's checks:**
    - price-only baselines on set B;
    - the NT-032 re-judge;
    - speed: quiet-machine floor, hygiene / control 1.0009;
    - NT-311 on `delta_raw`: the prior moves the heads, not the metrics.
- **Corrections:**
  - The experimenter judged stage 3 by the stage-2 rule. Under NT-032, direction is inconclusive.
  - CPU H2 is inconclusive (erratum).
  - OPERATING_MODEL "The funnel" and `experimenter.md` now say the NT-032 rule decides, and a stage-3 SPEC is
    committed alone.
- **Owner page:** [7_night_funnel.html](../presentations/7_night_funnel.html), builder `docs/presentation/night_funnel/`.
- **Morning, owner request ("закончи HTML, который был вчера оборван ночной сессией" + the fork of checks from 1 to
  the maximum, with drawbacks):** [6_architecture_paths.html](../presentations/6_architecture_paths.html) finished,
  968fbf05.
  - 4.8 now shows each step's status after the night.
  - New 4.10 is the fork: 1, 2, 5, 10 or 25 gates, each with GPU hours at the night's cost per cell, fresh folds,
    pros and cons.
  - Finding: all 27 Binance OOS blocks of the acc_recheck and night sets are scored; only the lockbox is untouched.
    Any further confirmation needs question B or downloaded forward months: 4 blocks since 2026-10-12, one more every
    10.3 days.
  - The lead read "the interrupted HTML" as page 6, the work the night session cut off. Page 7 was finished and sent.
- **Owner request, page 6 section 4.1:** "псевдокод и сниппеты реального кода при нажатии на элемент диаграммы … от 0 до
  4", as a preliminary analysis. Done in beb21c36.
  - **What a click shows:** the block's Russian pseudocode and 61 real code snippets, per level 0-4:
    - the original network, `git show 7002a716`;
    - today's `src/`;
    - for levels 2-3, the night's CPU scripts and the window-free prototype kernel.
  - **How the snippets stay current:** they are taken by anchors in `docs/presentation/architecture_paths/code_map.py`.
    The build fails if code moves.
  - **Readiness by level (changes in the package / partly / prototype or CPU script / no code):**
    - level 1: 4 / 1 / 0 / 2;
    - level 2: 1 / 3 / 3 / 1;
    - level 3: 0 / 0 / 4 / 1;
    - level 4: 1 / 0 / 0 / 2.
- **Owner request, the documentation hub** (D-075; "Разщрешаю обновлять ссылку без моего разрешения"): one HTML page
  and three shared documents, in simplified technical Russian. Routine and links: [docs/hub/README.md](hub/README.md).
  - Hub: https://claude.ai/artifact/3dCtHYn7JJb8Cm1xAfiUWo (built by `docs/hub/build.py`; 50 features, 25 stack numbers
    checked against their reports at build time).
  - План и история (Sheet, owner + lead): https://claude.ai/artifact/DMbU5CBJxdakGgPfNPDr7G, revision 6.
  - Стек (Doc, lead only): https://claude.ai/artifact/2KhVZ6SM6Qq8kPP2an7eqw.
  - Холст (Whiteboard, owner + lead): https://claude.ai/artifact/J52p7zRBKJ1nnvbBb9V1Mk, seeded with four sections and
    an unapproved sketch of the live training panel (NT-328).
  - The `/handoff` skill now rebuilds and republishes the hub at every session end (step 6).
- **Items:** NT-307 done; NT-311 done (answered); NT-323 filed (P1, the default edit) and started; NT-324 filed (P3,
  interleave arms).
- **Decisions:** D-073, D-074, D-075.
- **GPU:** about 7.6 GPU-h, 21:15-04:59.
  - Stated before launch: 6.9 for stages 2-3 (used 5.5), 2.4-2.8 for the attribution (used 2.2).
  - No cell started after 06:15. The GPU has been idle since 04:59.
- **Agent ledger:**

  | agent | role | model | tokens | time |
  |---|---|---|---|---|
  | funnel_night_v1 GPU | experimenter | Sonnet medium | ~225k | 21:13-05:00, two segments |
  | funnel_night_v1 | qa-deep | Opus high | ~179k | ~9 min |
  | NT-327 | implementer | Sonnet medium | ~359k | ~2 h 1 min |
  | NT-323 | implementer | Sonnet medium | ~351k | ~3 h 18 min |
  | NT-323 | qa | Opus medium | ~205k | ~20 min, FAIL criterion 6 |
  | NT-327 | qa-deep | Opus high | ~231k | ~32 min, FAIL criterion 3 |

  The CPU branch, the re-judge, the baselines, the speed and NT-311 checks, the page and the decisions were done by the
  lead itself.

## In progress / blocked

- **NT-323** (the hygiene defaults): repair round 1 done on ef1de52e; re-QA (Opus medium) running.
  - QA: FAIL on criterion 6 (resume identity of the pinned scenarios); the other criteria are met.
  - The cause is a regression: a stored run config that lacks one of the six keys reads it at the new default. Across
    `runs/`, 386 of 498 configs read as a different network and 28 no longer parse.
  - The repair adds one shared reader for stored configs (the old values for absent keys), used by every reader of
    run directories and bundles. NT-330 is folded into it.
  - Findings filed: NT-331 (screen context, P2), NT-332 (a 19 GB test, P2).
- **NT-327** (detectors during training): repair round 1 done on e3cf260e (thresholds re-frozen, 4.7% and 4.5% overall);
  re-QA (qa-deep) running.
  - qa-deep: FAIL on criterion 3; the other criteria are met. Training numbers are unchanged, the hard alarms fire on
    no healthy run, and the cost is 1.16-1.29% of a GPU step.
  - The cause: two soft detectors fire on 8-10% of healthy stored runs (17-21% on hygiene runs) against the stated 5%,
    and a rounding defect.
  - The repair recalibrates on all healthy runs and rounds outward.
  - Follow-ups filed: NT-333 (thresholds v2), NT-334 (a per-run switch), NT-335 (in-process 4e-6).
- **After both PASS:**
  - merge NT-323 and NT-327 as one batch;
  - the slow suite (D-059);
  - the GPU `sec_per_step` check, including the monitor probe's one-off trace (D-018);
  - notebooks 01 and 06, and the momentum-prior text in `scripts/notebooks/build.py`.
- NT-325 waits for NT-323's merge (both edit `core/config.py`).
- **Pinned worktrees (keep):**
  - `nt_exp_funnel_night` (006d0d20, the night's code);
  - `nt_exp_acc_seeds`, `nt_exp_acc_binance`, `nt_exp_acc_h`;
  - merged branch worktrees `nt_305`, `nt_306`, `nt_307`, `nt_313`.
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit).
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (14 open)

- **D. Which architecture path** (page 6, sections 4.8 and 4.10, the fork of checks)? The night adds evidence for (a):
  - hygiene brings the network level with the simple models, not above them;
  - the information sits in a range-aware anchor plus unsigned indicators on barrier targets.

  Options:
  - (a) staged, with gates (recommended);
  - (b) hygiene only, then decide;
  - (c) a full rework at once.
- **2026-11-28:**
  - A: re-point the editable install and repair the worktrees (recommended yes).
  - B: NT-308, the long file (recommended (c), download Binance 2017-08..2025-09).
- **Earlier (one line each):** desk Q1 VISION amendment, Q2 order, Q3 desk costs, Q5 security posture, Q6 chart spikes,
  Q7 scope v1 (2026-10-16); commit `.claude/settings.json` (D-061); NT-143 `permissions.deny`; NT-144 env security
  updates; NT-050 budget heads-up.
- **Not a question:** D-073 is the lead's decision. The owner may revoke it before NT-323 merges.
- **F (asked 2026-12-02; page 8, 8_training_control.html): what may the harness autopilot do on its own?**
  - (a) only stop and diagnose;
  - (b) also roll back to the last good checkpoint and lower the LR, at most twice per run, all logged (recommended);
  - (c) also change the architecture or the hyperparameters, only in the funnel's exploratory stages and at run
    level, through the lead.

  In every option the harness repairs training health on its own, but never tunes toward prediction quality on
  verdict data.
- **Not a question:** D-074's readings are the lead's, and the owner may correct them:
  - each A/B arm gets its own LR;
  - the contract blocks, except on the LR, where it only warns until calibrated;
  - the live panel lives in Jupyter.

## Next

1. **Implementer slot:**
   - NT-323 (P1, the default edit; QA: Opus medium, a default change).
   - **The training-safety track (D-074, owner, 2026-12-02):**
     - NT-325 then NT-326, the training contract;
     - NT-327, the detectors during training (disjoint files, so in parallel with the contract);
     - then NT-328, the live panel;
     - then NT-329, the LR by measurement.

     These items edit training code, so their QA is escalated (OPERATING_MODEL).
   - Then NT-322 (P2), NT-309 and NT-310 (honest yardsticks, alignment guard), NT-107 (scale-free units), NT-319 (HAR
     conformal scale), NT-320 (unsigned head).
2. **Lead, after NT-323 merges:**
   - the notebook routine on the new defaults (notebook 01 trains about 5 minutes on the GPU);
   - the D-018 check against the previous notebook 01 run;
   - the slow suite for the merge batch.
3. **Experimenter slot:** nothing actionable without code. Barrier-touch targets (NT-320) and an anchor + Δ skeleton
   need implementer items first, and question D decides the path.
