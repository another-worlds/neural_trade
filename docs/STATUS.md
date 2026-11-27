# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-10-16 (the trading-desk planning session; the MVP state below is unchanged since 2026-10-07)._

## Session 2026-11-27 (IN PROGRESS, overnight): accuracy re-check and experiments (D-069)

- The owner asked to re-check the networks' accuracy, run experiments and give hypotheses for predictive power (D-069). Work
  folder `runs/experiments/acc_recheck_v1/`; scratch `D:/Разобрать/nt/acc_scratch/`. If this section is still here, the session
  stopped before its handoff: read the workflow journals named in that folder.
- **Machine facts (2026-11-27):** the working copy moved to `D:/Разобрать/nt/neural_trade` (`D:/nt` is gone; every listed git
  worktree is "prunable"); the editable install points at the deleted `D:\nt\neural_trade\src`, so commands set
  `PYTHONPATH=D:/Разобрать/nt/neural_trade/src` (h5py, TF checkpoints and the GPU work under the Cyrillic path: checked).
  `remediation/plan` was 40 commits ahead of origin (the desk waves of 2026-10-23/27 were never pushed). CI green on origin's head
  3be6e1c5 (run 39966236873). Open PRs: #1 and #8, both into `master` (the owner's).
- **GPU budget of the night (D-069, stated before launch):** part S (SPEC_seeds.md, 034e70ee): 11 cells, estimate 1.85,
  cap 2.5 GPU-hours, launched about 20:55 local by the experimenter from worktree `D:/Разобрать/nt/nt_exp_acc_seeds`.
  Part B (SPEC_binance.md, 33808fb0): 10 cells, estimate 1.4, cap 2 GPU-hours, queued behind part S (the experimenter waits
  for part S's driver to end) from worktree `D:/Разобрать/nt/nt_exp_acc_binance` (1cb46ac2). H1 (about 2.6 h, cap 3 h) and
  H2 (about 1.4 h, cap 2 h) follow once NT-305 / NT-306 pass QA. Planned night total about 7.3 GPU-hours (under about 12).
  Part S finished: 2.15 GPU-hours (one lost cell attempt re-run). H parts (stated before launch): one pinned commit
  431f2ad4, worktree `D:/Разобрать/nt/nt_exp_acc_h`, gate 1 cell + H1 18 cells (cap 3 h) + H2 9 cells (cap 2 h), about
  3.8 GPU-hours, queued behind part B. Planned night total about 7.4 GPU-hours (under about 12).

## Session 2026-10-15/16: the trading desk track (D-067)

- The owner asked for a TradingView-like trading desk (HTML front end, manual control, bots, backtests, indicator plugins,
  the NN pipeline as a web UI) planned by the lead for Sonnet 5.5 medium implementers, then asked for a research on building
  it maximally on stable frameworks. Delivered, docs only, no code: [docs/desk/README.md](desk/README.md) (implementer entry
  point), [PLAN.md](desk/PLAN.md), [CONTRACTS.md](desk/CONTRACTS.md), [TASKS.md](desk/TASKS.md); items **NT-215 to NT-283**;
  ROADMAP "Track DESK"; D-067. The research's answer: no trading product or backtest engine can share the TF 2.10 process;
  the stable frameworks are libraries (NiceGUI on FastAPI, lightweight-charts, dockview, ccxt, sqlite, `ta`); the engine,
  broker, plugin contract and Lab pages stay custom (14-20k lines with tests, estimate).
- **Agent ledger:** three read-only workflows, 20 agents, about 4.3M subagent tokens, 92 minutes (repository map 9 readers
  Sonnet/inherit 1.95M; framework study 9 agents 1.78M incl. an xhigh refuter; plan verification 2 lenses xhigh 0.55M).
  The owner chose "medium, about 1M" before adding the framework study; the readers cost four times the lead's estimate and
  the lead did not stop to re-ask: an overspend of about 3M tokens, reported here.
- **Nothing else moved:** `.claude/settings.json` is still the owner's uncommitted edit; the two untracked logs under `runs/`
  stay; no GPU job (D-066 coding-only still in force).

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054), working copy `D:/nt/neural_trade`. Last code head
  83a3907 (merge of nt-187). **CI:** green on 83a3907 (run 37536754652, the last code head; it carries every merge
  of this session); the handoff commits are docs-only and not run.
- **Done milestones:** R1, MVP-1. **MVP items 16 of 26 done:** MVP-2 6/7 (NT-050 left), MVP-3 3/5 (NT-039, NT-051),
  MVP-4 1/4 (NT-041, NT-042, NT-052), MVP-5 1/3 (NT-044, NT-045), MVP-6 5/7 (NT-060, NT-061).
- **Model quality (unchanged):** no direction skill. capacity_v1 (NT-104, 5 judgement folds): h1 AUC gru_attention
  0.535, gru_small 0.523, linear_indicators 0.509 against `logreg_lags` 0.552 on the same blocks; verdicts
  inconclusive, default stays gru_attention. The calibrated P(up) is worse than a constant 0.5 out of sample for
  every arm (h1 Brier above 0.25: NT-176). The owner's goal (>60% hit, drawdown <5%) is not reached; D-050.
- **Suites on the pushed code:** fast 2309 + 15 passed (`-n 4`, the 3 failures were "paging file too small"
  and pass alone), slow 39 passed (batch 1d27a7e, two memory-only failures passed alone), ruff clean. Golden record
  `tests/fixtures/golden_nt117.npz` 455/455 on every item that could move it.
- **Machine:** the disk D: is FULL (0.1-0.2 GB free of 639; our project is 11 GB, the rest is the owner's data), and
  the tactical session (`nt-tactical`, D-062/063) runs `screen` shards in parallel (about 20 GB RAM). Both caused
  "paging file too small", OOM and "no space left" failures this session. Heavy suites need `-n 4` or serial.

## Done this session (2026-10-06/07)

- **Merged with QA PASS:** NT-030 (sweeps; 3 QA rounds), NT-031 (leaderboard; 3), NT-033 (frozen twin and TA rules),
  NT-034 (control-panel notebook 06; 3), NT-038 (stability harness and config guard; 2), NT-048, NT-104 (A/B),
  NT-114/074 (deterministic GRU on the GPU), NT-118 (code), NT-119, NT-122, NT-123, NT-125, NT-141, NT-160 (P0, CI),
  NT-182, NT-183 (CI red 8bbf8b7), NT-185, NT-187. NT-075 closed inconclusive. Lead-verified: NT-167, NT-177, NT-179.
- **PR #15** (remote review sweep) merged as a research record and triaged: 37 items filed (NT-122 to NT-158), 20 open
  items got notes. Notebook 06 executed on the real store (no sweep yet), notebook 07 on run 20261003T225052Z-91fa363.
- **Decisions** D-064 (stability thresholds v1 frozen, v2 for NT-051), D-065 (engine identity and concurrency rules).
- **Process:** repair rounds beyond the first were escalated (Opus implementer, qa-deep); the lead lost time to
  memory/disk flakes. About 55 agent calls (implementer ~25, QA Opus ~22, qa-deep 6, experimenter 2, Explore 3).

## In progress / blocked

- **NT-124 blocked** on the owner (question 1): code on `nt-124` (f47e519), not merged.
- **NT-118 (3):** the A/B `CALIB_VOL_ZERO_TO_FLOOR=false` against the default is open (experimenter, needs a SPEC).
  Code merged, A/B open: NT-097, 100, 105, 106. NT-060 in progress (NT-120 first); NT-006 approved (D-052), needs a SPEC.
- **No sweep, no GPU job running.** Heavy run files live only in worktrees `D:/nt/nt_wt_104ab` (capacity_v1 weights),
  `nt_wt_075`, `nt_wt_114`: never delete them. Untracked `runs/nt_l2_run.log`, `runs/screens_smoke_console.log`
  (an earlier session's) stay.

## Waiting for the owner (14 open: 6 MVP, 8 desk)

**Desk track (2026-10-16; recommendations first; details in docs/desk/PLAN.md "Risks and open questions"):**

- **Q0 stack:** approach B, NiceGUI 3.17.1 on the FastAPI app with two JS elements (recommended), or the earlier pick
  FastAPI + vanilla JS? B saves an estimated 5-8k front-end lines and makes panels testable without a browser; the trading
  core is identical. **Gates DESK-0.3 and every UI item.**
- **Q1 VISION:** amend "Not in the MVP" for the desk (a web application, exchange APIs) and confirm the live OHLCV feed is not a
  D-050 "new data source" (recommended: yes, as D-067 reads it).
- **Q2 order:** DESK after MVP-5 (recommended) or interleaved (DESK-0/1/7 are CPU-only and fit the coding-only period).
- **Q3 costs:** paper and live accounts at Binance spot taker 10 bps per side, explicit (recommended); the yardstick stays at 0.
- **Q4 environment:** approve one pinned install into `nt` after a dry run (nicegui 3.17.1 and its stack, ccxt 4.5.88 with its
  pins, ta 0.11.0, playwright 1.64.0 + pytest-playwright + pytest-asyncio; optional talipp, duckdb), a possible numpy move
  1.23.0 -> 1.23.5 verified by the golden record, and a separate venv for the collector if ccxt's pins fight (recommended:
  yes to all). **Gates DESK-0.3.**
- **Q5 security posture:** a localhost-only desk holding exchange keys on the frozen Python-3.10 web stack (Python 3.10 is
  end-of-life since 2026-10-01) with the mitigations in PLAN "Risks" (recommended), or a separate-service desk on a supported
  interpreter (deferred).
- **Q6 chart spikes:** fund two pre-registered one-day spikes (lightweight-charts 5.2.1 + ported drawing primitives against
  KLineCharts 10.1.0) (recommended) or take lightweight-charts by default.
- **Q7 scope v1:** drawing tools horizontal/vertical line, trend line, ray, rectangle, text (recommended); Fibonacci, measure
  and position tools later; bar replay in, websocket feed later.

**MVP (unchanged since 2026-10-07):**

1. **NT-124 / NT-174 (2026-10-07):** the fixed temperature fit sends every horizon to T = 1000 on the reference run
   (P(up) about 0.5; calibrated_quantile becomes degenerate: a trading default). Options: (a) merge and make "no
   direction signal" an explicit reported state, strategies refuse or stay flat (recommended); (b) clamp T (say 10);
   (c) a constant P(up) from the training base rate; (d) skip the direction heads.
2. **Disk D: (2026-10-07):** free 20-30 GB (the Recycle Bin of D: holds 17 GB) or allow moving our worktrees/scratch
   to another volume (C: has 4.9 GB). Until then no new agent worktrees, NT-050/051/173 cannot run.
3. **Commit `.claude/settings.json` (D-061)?** the owner's edit, in the working copy since 2026-10-06.
4. **NT-143:** a `permissions.deny` list for the git commands CLAUDE.md forbids (needs the owner to write the file).
5. **NT-144:** security updates of the `nt` env (TF 2.10.1 and 12 packages).
6. **NT-050 budget heads-up:** two launches (learned and frozen twin: 11.89 h upper bound, 5.4 h expected, each) plus
   CPU rule sweeps; each is under the 12 h cap (D-024), recorded here before launch. Say if one night is wanted.

## Next

1. **Experimenter slot (needs disk, question 2):** NT-173 (re-measure the parallel record on the D-047 default,
   a few GPU-minutes), NT-051's SPEC (v2 thresholds on the REFERENCE profile, the fuzz_jumps expectation, expected
   n_eff per case: D-064), then NT-051; NT-050 after NT-182/183/185 (done) and NT-173; then NT-039, NT-060/061.
2. **Implementer slot:** NT-120 then NT-060's GPU rerun and NT-061; NT-041 then NT-042 (MVP-4); NT-044, NT-045; P2s
   NT-168, NT-171, NT-172, NT-176 (CPU study), NT-180 (served-delta n/a), NT-190; P3 batches NT-181, 184, 186, 188, 189.
3. **Lead:** first the owner questions, `git fetch` and the tactical journal's "For the MVP
   lead" (nothing to adopt yet). The notebook routine for 06 repeats when a real sweep exists.
4. **Desk track (when the owner names it or after MVP-5):** a Sonnet 5.5 medium session starts from
   [docs/desk/README.md](desk/README.md); lane A begins with NT-215 (DESK-0.2), lane B with NT-219 (DESK-0.6), both
   CPU-only and independent of the environment install; DESK-0.3 (NT-216, the install after a dry run) is the lead's and
   waits for Q0 and Q4.
