# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-01 ~21:40 (the strategic session,
then the night grant D-072)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  owner moved `D:/nt`; the editable install points at the deleted path, so every command sets `PYTHONPATH=<checkout>/src`
  (question A). Without it, 6 subprocess tests fail.
- **Code merged** in ca93a60a: NT-307 (1)-(3), new opt-in skip switches, qa-deep PASS; NT-313, the UTF-8 git decode.
  Fast suite on the merged tree with PYTHONPATH: `runs/experiments/nt307/merged_fast_suite.log`. CI on the pushed head:
  see the RUNBOOK call. Previous green: 857b37f2 (run 46612751825).
- **Model quality** ([acc_recheck_v1 REPORT](../runs/experiments/acc_recheck_v1/REPORT.md)): on Binance, the default network
  scores direction AUC 0.495 / 0.527 / 0.506, at or below linear baselines. Its variance head trails HAR by 0.068
  Spearman. The information is in unsigned targets: a HAR logistic reaches 0.57-0.61 on barriers and 0.70-0.73 on
  moves above 20 bps.
- **Known defects:** the untrained skip (fix opt-in since ca93a60a; its study runs tonight); dollar units (NT-107); a
  momentum prior (NT-311); EWMA restarts at the window start.
- **Data:** the long file is not Binance (NT-308, question B). **Noise:** seed sd = fold sd; verdicts need 3 seeds
  per fold (D-070).

## Done this session (2026-12-01; ultracode off)

- **Owner pages** (format confirmed by the owner, now in CLAUDE.md):
  - [5_strategy_vision.html](../presentations/5_strategy_vision.html): how we verify, the frontier, the original network, a
    control panel over 160 Config fields and 15 strategies;
  - [6_architecture_paths.html](../presentations/6_architecture_paths.html): depths 0-4 for the original network, anchor + Δ,
    the gated path, and 4.9, the owner's bank idea.
  - Builders and data provenance: `docs/presentation/`. Q&A record: [qa/2026-12-01-strategy.md](qa/2026-12-01-strategy.md).
- **CPU measurements:**
  - Timeframes: 15 min / 1 h / 6 h / 1 d score AUC 0.554 / 0.552 / 0.518 / 0.516; 15 min and 1 h fall to 0.52 in 2025.
  - The daily base-rate trap; the original notebook's numbers sit inside the noise.
  - **NT-321 (the owner's precomputed EMA bank) done, negative**: warm long EMAs add nothing beyond HAR
    ([REPORT](../runs/experiments/nt321_bank_screen/REPORT.md)).
- **Items:**
  - NT-307 (1)-(3) merged; (4) is tonight's funnel.
  - NT-313 done (lead-verified).
  - NT-321 done.
  - NT-322 filed: NT-307 follow-ups from QA.
- **Decisions:** D-072, the night grant. Question C is answered as the funnel, now OPERATING_MODEL "The funnel for
  exploratory work"; question E is answered by the grant.
- **Agent ledger:**

  | agent | role | model | tokens | time |
  |---|---|---|---|---|
  | NT-307 | implementer | Opus medium | ~208k | 69 min |
  | NT-307 | qa-deep | Opus high | ~205k | 23 min |
  | NT-313 | implementer | Sonnet medium | ~105k | 1 min |

  The pages, the screens and the decisions were done by the lead itself.

## In progress / blocked

- **funnel_night_v1** ([SPEC](../runs/experiments/funnel_night_v1/SPEC.md), fixed before any GPU time). **GPU budget stated
  before launch: about 6.9 GPU-h, inside the owner's window to 07:00 (D-072).**
  - Stage 2 (1 seed): `control` / `skipfix` / `hygiene` on 9 never-scored Binance folds (set A); 27 cells, about 3.3 h.
  - Stage 3 (3 seeds): the finalist vs `control` on 5 more never-scored folds (set B); 30 cells, about 3.6 h.
  - No cell starts after 06:15.
  - An experimenter runs it from a pinned worktree. Check: `$PY -m neural_trade.cli scenario plan
    configs/scenarios/funnel_night_v1_screen.yaml`; resume: `scenario run` (done cells are kept).
- Pinned worktrees of the 2026-11-27/28 runs (keep): `nt_exp_acc_seeds`, `nt_exp_acc_binance`, `nt_exp_acc_h`; merged
  branch worktrees `nt_305`, `nt_306`, `nt_307`, `nt_313`. Untracked `runs/nt_l2_run.log` and
  `runs/screens_smoke_console.log` (an earlier session's) stay; `.claude/settings.json` is still the owner's edit.
- No open pull request into `remediation/plan`. Two old pull requests into `master` (#1, #8) are the owner's.

## Waiting for the owner (13 open)

- **D. Which architecture path** (page 6, section 4.8)? Options:
  - (a) Staged, with gates (recommended): hygiene, then CPU screens of blocks against a HAR anchor, then an "anchor
    + correction" skeleton, then confirmation and a lockbox. The series engine is a speed-only option (NT-321).
  - (b) Hygiene only, then decide.
  - (c) A full rework at once, without gates.
- **2026-11-28:** A (working copy: re-point the editable install and repair the worktrees; recommended yes); B (NT-308,
  the long file: recommended (c), download Binance 2017-08..2025-09).
- **Earlier (one line each):** desk Q1 VISION amendment, Q2 order, Q3 desk costs, Q5 security posture, Q6 chart spikes,
  Q7 scope v1 (2026-10-16); commit `.claude/settings.json` (D-061); NT-143 `permissions.deny`; NT-144 env security
  updates; NT-050 budget heads-up.

## Next

1. **Morning:** read funnel_night_v1's REPORT. If stage 3 reached a verdict, QA it (qa-deep: a statistics verdict).
   Record the outcome on NT-307 (and on NT-306, NT-305 and NT-311 if the `hygiene` arm is the finalist).
2. **Implementer slot:** NT-322 (P2, NT-307 follow-ups), NT-309 and NT-310 (honest yardsticks, alignment guard), NT-107
   (scale-free units), NT-319 (HAR conformal scale), NT-320 (unsigned head; it passes the funnel's CPU screen by
   construction).
3. **Lead:** question D; tonight's CPU screens (regime keys for the anchor; textbook indicators over HAR) go into the
   night REPORT.
