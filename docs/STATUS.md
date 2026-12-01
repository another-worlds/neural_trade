# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-01 (the strategic session)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  owner moved `D:/nt`; the editable install points at the deleted path, so every command sets `PYTHONPATH=<checkout>/src`
  (CLAUDE.md "Environment essentials", question A). Last code merge 7aaab0a3 (NT-305, NT-306); CI green on f015f13c
  (run 46080445377). The 2026-12-01 push adds the strategy page and its builder; no package code changed.
- **Model quality, re-checked 2026-11-27/28** ([REPORT](../runs/experiments/acc_recheck_v1/REPORT.md), qa-deep checked):
  the stored scores are computed correctly, but the default network is weak against trivial baselines. **On real Binance
  BTC/USDT** (9 folds, 2025-12..2026-09): direction AUC 0.495 / 0.527 / 0.506 (h0/h1/h2): h1 ties a logistic regression
  or a one-feature reversal score, h0/h2 are below every baseline; P(up) at the constant level; the variance head trails
  HAR by 0.068 Spearman; zero-cost backtest Sharpe -4.4. The unsigned targets are where the information is: a HAR
  logistic scores barrier hits at 0.57-0.61 AUC and moves above 20 bps at 0.70-0.73. Pre-registered H1 `no_skip`, H1
  `chan_norm`, H2 `var_context`: all inconclusive (1 seed x 9 folds). 6.7 GPU-hours, D-069.
- **Defects found:** the direction skip is effectively untrained (C0, NT-307); dollar-unit inputs/targets (NT-107);
  unnormalised trunk inputs (92% of GRU input gates saturated); EWMA restarts at the window start; a momentum prior in
  the loss (NT-311).
- **Data:** `Bitcoin_BTCUSDT.csv` is not Binance BTC/USDT (likely Bitstamp BTC/USD, clock UTC+4/+5 before 2024-09-13):
  NT-308, question B. **Noise:** the default cuDNN GRU is non-deterministic run-to-run (up to 0.035 AUC on one fold);
  seed + run-to-run sd equals the fold sd: verdicts on network arms need at least 3 seeds per fold (D-070).
- Suites on the merged code: fast 3556 passed + 1 local-only failure (NT-313: Cyrillic path decode), slow 44 passed,
  golden 455/455, ruff clean.

## Done this session (2026-12-01; ultracode off; no subagents)

- **Strategic session** ([qa record](qa/2026-12-01-strategy.md), the owner's words verbatim): the page
  [presentations/5_strategy_vision.html](../presentations/5_strategy_vision.html) (Russian, dark): how we verify (noise
  ruler, base-rate trap, best-of-N, cost against detectable effect, a funnel), frontier validation practice and ranked
  candidates, the original attention-GRU (master 7002a71) with its gradient defects and the geometry results, frontier
  tasks for later, and a control panel over all 160 Config fields and 15 strategies. The panel writes a train command, a
  scenario YAML (changes as a variant against control) and a strategy YAML. Built by
  `docs/presentation/strategy_vision/build.py`; data provenance in its README. Checked in headless Chrome at 1280 and
  390 px, no console errors.
- **New CPU measurements** (`docs/presentation/strategy_vision/data/`): the same walk-forward logistic on 15 min / 1 h /
  6 h / 1 d / 1 w bars scores AUC 0.554 / 0.552 / 0.518 / 0.516 / 0.510. 15 min and 1 h fall to 0.52 in 2025. Daily
  accuracy is 51.3%, below "always up" at 52.3%. At a 15-day horizon, "always up" scores at least 60% in 38% of 200-day
  windows. The original notebook's 9 stored accuracy tables (480 test minutes) all sit inside the coin band, except one
  below it. The owner's daily branch is in neither GitHub repository (as tactical H29 found).
- From the tactical journal, for the record: JEPA (H34-H55) and foundation models (H97: Chronos-2, TTM, Kronos,
  VisionTS) add nothing beyond HAR or controls. LightGBM on 12 regime keys (H97 M7) passed both targets on two looks.
- **Architecture paths** (the owner's follow-up): [presentations/6_architecture_paths.html](../presentations/6_architecture_paths.html),
  builder `docs/presentation/architecture_paths/`. It sets out five depths for the original network: done, hygiene,
  new inputs and targets, new core, new network. Each depth has a cost, estimated effects and a stop condition. The
  reworked network is learned indicators plus a linear anchor (HAR, lr13, regime keys), with each head = anchor + Δ.
  A gated path follows; question D.
- The owner confirmed the report format ("Это очень крутой формат отчетов"); it is now in CLAUDE.md "Talking to the owner".
- **Agent ledger:** no subagents; the lead only (Opus 5.5 high).

## In progress / blocked

- Nothing running. Pinned worktrees of the 2026-11-27/28 runs (keep): `D:/Разобрать/nt/nt_exp_acc_seeds`,
  `nt_exp_acc_binance`, `nt_exp_acc_h`; merged branch worktrees `nt_305`, `nt_306`. The heavy files of those 49 cells
  are in `runs/scenarios/acc_recheck_*` (git-ignored, this machine only). Untracked `runs/nt_l2_run.log`,
  `runs/screens_smoke_console.log` (an earlier session's) stay; `.claude/settings.json` is still the owner's edit.
- No open pull request into `remediation/plan`. Two old pull requests into `master` (#1 SRS, #8 notebook-fix) are the
  owner's (D-004).

## Waiting for the owner (14 open)

**New (2026-12-01):**

- **D. Which architecture path** (page 6, section 4.8)? (a) Staged, with gates (recommended). The steps: hygiene
  (NT-307, NT-107 + VARIANCE_CONTEXT, NT-311); CPU screens of the blocks against a HAR anchor; a skeleton "anchor +
  correction" model in the registry; the series engine, only if warm long EMAs pass the CPU screen; confirmation and
  a lockbox. The series-engine step brings part of D-039's after-MVP work forward. (b) Hygiene only, then decide.
  (c) A full rework at once, without gates.

- **C. Research paradigm** (the owner's "захват большего объема сначала с массовой проверкой потом"): adopt a funnel
  for exploratory work. (1) A CPU screen on stored predictions and linear or HAR models (seconds to minutes). (2) A
  short GPU screen: 1 seed, at least 5 dev folds, passing only effects above the measured noise, and selecting on the
  size of the move rather than direction AUC differences of 0.005-0.02. (3) Confirmation for finalists only: at least
  3 seeds x 5 untouched folds (D-046, D-070), with the number of tries recorded and corrected for. (4) A lockbox or
  forward months, looked at once. QA and pre-registration move to step 3. Options: (a) adopt it as OPERATING_MODEL's
  rule for exploratory work (recommended); (b) keep today's rules; (c) adopt with changes. The page's tab 1 (1.6-1.8)
  shows why.

**2026-11-28:** A (working copy: re-point the editable install and repair the worktrees; recommended yes); B (NT-308,
the long file: recommended (c), download Binance 2017-08..2025-09).

**Earlier (one line each):** desk Q1 VISION amendment, Q2 order, Q3 desk costs, Q5 security posture, Q6 chart spikes,
Q7 scope v1 (2026-10-16); commit `.claude/settings.json` (D-061); NT-143 `permissions.deny`; NT-144 env security
updates; NT-050 budget heads-up.

## Next

1. **Implementer slot:** NT-307 (train the direction skip; P1), then NT-313 (P3, quick), NT-309 and NT-310 (honest
   yardsticks, alignment guard), NT-107 (scale-free units, with NT-306), NT-319 (QA and merge `nt-tactical-harscale`).
2. **Experimenter slot:** NT-312 (run-to-run noise in the default and the deterministic mode, with the step cost), then
   one multi-seed confirmation study (D-070) of NT-307's fix + `var_context` + `chan_norm` against the default on
   Binance OOS blocks never scored, 3 seeds per fold. If the owner adopts C, CPU screens come first: size-of-move heads
   (NT-320) and regime keys against the HAR logistic on stored predictions, before any GPU study.
3. **Lead:** questions A-D. If D is (a), page 6 section 4.8 orders the model work: hygiene first, then the CPU
   screens. The desk track continues when the owner answers its order question (Q2).
