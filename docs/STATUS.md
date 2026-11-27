# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-11-28 (the overnight accuracy re-check, D-069)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  owner moved `D:/nt`; the editable install points at the deleted path, so every command sets `PYTHONPATH=<checkout>/src`
  (CLAUDE.md "Environment essentials", question A). Code merged at 7aaab0a3 (NT-305, NT-306; CI green, run
  46052696422); **CI green on the handoff head f015f13c** (run 46080445377: lint, unit, coverage gates, CLI smoke); the
  commits after it change the REPORT text only.
- **Model quality, re-checked 2026-11-27/28** ([REPORT](../runs/experiments/acc_recheck_v1/REPORT.md), qa-deep checked):
  the stored scores are computed correctly, but the default network is weak against trivial baselines. **On real Binance
  BTC/USDT** (9 folds, 2025-12..2026-09): direction AUC 0.495 / 0.527 / 0.506 (h0/h1/h2): h1 ties a logistic regression
  or a one-feature reversal score, h0/h2 are below every baseline; P(up) at the constant level; the variance head trails
  HAR by 0.068 Spearman and a trailing-RV Gaussian on CRPSS; zero-cost backtest Sharpe -4.4. In stacks it adds nothing
  over a 13-feature logistic or HAR. On the 2023 long-file folds the MVP verdicts used: h1 0.535 (seed 0; seeds 1-2:
  0.513, 0.521), below logreg_lags 0.552.
- **Defects found:** the direction skip is effectively untrained (C0, NT-307: seed 0's random kernel loads on momentum
  at h0/h2 in every MVP study); dollar-unit inputs/targets (NT-107); unnormalised trunk inputs (92% of GRU input gates
  saturated); EWMA restarts at the window start; a momentum prior in the loss (NT-311).
- **Data:** `Bitcoin_BTCUSDT.csv` is not Binance BTC/USDT (likely Bitstamp BTC/USD, clock UTC+4/+5 before 2024-09-13):
  NT-308, question B. **Noise:** the default cuDNN GRU is non-deterministic run-to-run (up to 0.035 AUC on one fold);
  seed + run-to-run sd equals the fold sd: verdicts on network arms need at least 3 seeds per fold (D-070).
- Suites on the merged code: fast 3556 passed + 1 local-only failure (NT-313: Cyrillic path decode), slow 44 passed,
  golden 455/455, ruff clean.

## Done this session (2026-11-27/28, D-069; ultracode on)

- **acc_recheck_v1:** CPU re-check (workflow A, 9 agents), adversarial verification (workflow B, 7), CPU experiments
  (workflow C, 4); GPU parts S (seeds, ensemble: 2.15 h), B (Binance re-measure: 1.2 h), gate + H1 + H2 (3.3 h): **6.7
  GPU-hours**, each part within its cap and stated here before launch. Pre-registered verdicts (1 seed x 9 Binance folds):
  H1 `no_skip`, H1 `chan_norm`, H2 `var_context` **all inconclusive**; `var_context` raises the variance ranking by
  +0.04..+0.06 Spearman at every horizon (secondary). qa-deep: verdicts and pre-registration PASS; REPORT corrected.
- **Merged and done:** NT-305 `TRUNK_INPUT_NORM`, NT-306 `VARIANCE_CONTEXT` (opt-in; QA PASS). **Decisions:** D-068
  (backfilled), D-069, D-070, D-071. **Filed:** NT-307 to NT-315, NT-317 to NT-320 (NT-314 done by D-070); notes on
  NT-050, NT-103, NT-104, NT-107, NT-176. Pushed 65 commits, including the desk waves of 2026-10-23/27 that were never pushed.
- **Agent ledger:** about 6.3M subagent tokens: workflows A 2.05M, B 1.42M, C 0.71M; experimenters (Sonnet medium)
  0.62M; implementers (Opus medium) 0.53M; QA (Opus medium) 0.32M; qa-deep 0.23M.

## In progress / blocked

- Nothing running. Pinned worktrees of tonight's runs (keep): `D:/Разобрать/nt/nt_exp_acc_seeds`, `nt_exp_acc_binance`,
  `nt_exp_acc_h`; merged branch worktrees `nt_305`, `nt_306`. The heavy files (weights, npz) of tonight's 49 cells are in
  the main checkout's `runs/scenarios/acc_recheck_*` (git-ignored, this machine only). Untracked `runs/nt_l2_run.log`,
  `runs/screens_smoke_console.log` (an earlier session's) stay; `.claude/settings.json` is still the owner's edit.

## Waiting for the owner (12 open)

**New (2026-11-28):**

- **A. Working copy:** is `D:/Разобрать/nt` permanent? If yes, approve (1) re-pointing the editable install
  (`pip install --no-deps -e .` from the new checkout, an env change like D-030/D-058) and (2) `git worktree repair` of
  the ~60 moved worktrees (no data change) (recommended: yes to both). Until then every session sets PYTHONPATH.
- **B. NT-308, the long history file is not the reference market:** (a) keep it as documented Bitstamp-like history;
  (b) re-stamp its pre-2024-09-13 clock to UTC and mask seams; (c) download Binance BTC/USDT 1-minute bars 2017-08..2025-09
  (an exception to D-050) (recommended: c).

**Earlier (one line each):** desk Q1 VISION amendment, Q2 order, Q3 desk costs, Q5 security posture, Q6 chart spikes,
Q7 scope v1 (2026-10-16; Q0 and Q4 were answered by D-068); commit `.claude/settings.json` (D-061); NT-143
`permissions.deny`; NT-144 env security updates; NT-050 budget heads-up. (The MVP questions 1-2 of 2026-10-07 were
answered by D-066.)

## Next

1. **Implementer slot:** NT-307 (train the direction skip; P1), then NT-313 (P3, quick), NT-309 and NT-310 (honest
   yardsticks, alignment guard), NT-107 (scale-free units, with NT-306), NT-319 (QA and merge `nt-tactical-harscale`).
2. **Experimenter slot:** NT-312 (measure the run-to-run noise in the default and the deterministic mode, with the step
   cost), then one multi-seed confirmation study (D-070) of NT-307's fix + `var_context` + `chan_norm` against the
   default on Binance OOS blocks never scored (the 19 back-to-back folds tonight skipped), 3 seeds per fold.
3. **Lead:** questions A and B; read REPORT section 7 (ranked hypotheses) before picking model work; the desk track
   continues when the owner answers its order question (Q2).
