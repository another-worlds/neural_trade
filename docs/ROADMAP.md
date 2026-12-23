# Roadmap

Milestones toward [VISION.md](VISION.md) "The MVP", foundations first (D-021). Items and their
acceptance criteria are in [BACKLOG.md](BACKLOG.md); the lead updates a milestone's status when it
moves (`/handoff`). A milestone that ends in a clear negative result is **closed with that result**,
recorded, and the owner decides what follows; it is not reopened by tuning. Names: MVP-1 to MVP-6
here; M1 to M4 are the remediation gates in [runs/gates/REPORT.md](../runs/gates/REPORT.md). The
sections below are in pick order ("Order").

## Done: the remediation (2026-09-22 to 2026-09-25)

Gates M1 (a gradient step), M2 (every loss term bounded) and M4 (conformal coverage 0.90-0.91 at a
0.90 target) pass; M3 (direction skill, price-head EV) is not met and continues in R2. Package, typed
config, nine strict registries, serving, evaluation with baselines, honest backtest, ablation harness,
notebooks on real runs, D-011, D-012: done. Physics ablation v1 (84 runs): no term reaches VALUE,
family inconclusive ([report](../runs/ablations/ablate_physics_v1-full/report.md);
[plan](archive/REMEDIATION_PLAN_2026-09.md)).

## R1: a trustworthy pipeline (done 2026-09-29)

- Items (nothing downstream counts while CI is red or a baseline is wrong): NT-001 (CI green),
  NT-002 (random null ignores position size), NT-010 (every cited number links to a tracked run),
  NT-025 (5 MB notebook limit enforced); NT-011 done.
- **Exit:** the `ci` workflow is green on the branch head; no open P0; the numbers in STATUS and
  README each link to a committed report or run summary.

## MVP-1: structure and the experiment engine (done 2026-09-29; VISION MVP point 1; D-023, D-029)

- Items: NT-026 (experiment engine: scenario and sweep spec, resumable runner, one run store with an
  index, one scorer; supersedes NT-024), NT-027 (layering: no circular imports, one metrics and
  statistics module, figures only draw), NT-028 (stale removal under D-029), NT-029 (config metadata
  for the panel and search spaces, generated config reference).
- **Exit:** NT-026 to NT-029 done; VISION point 1 holds on the merged head, with notebooks 00-05
  executed and checked on it (D-013, D-028).

## MVP-6: indicator catalogue (open: NT-060 and NT-061 remain; VISION "Also in the MVP"; D-027, D-031)

- Items (scope: [qa/2026-09-28-indicators.md](qa/2026-09-28-indicators.md)): NT-046 (indicators
  package and registry with today's four families: one entry per family, 3 instances each, the
  per-window shift with an off switch; the golden run shows no number changed), NT-047 (OHLCV input
  and the new families: range / volatility, volume, trend / channels; all learnable, all on by
  default), NT-048 (the discovered-indicators report: a self-contained interactive HTML report per
  run, the same figures in notebook 07).
- **The window (D-032, D-037, D-039):** the plan is approved; NT-047 is built in window mode. In this
  milestone only NT-059 (done), NT-060 (the kit on the GPU) and NT-061 (TF32 decision). The series engine
  build-up (NT-064 to NT-068) and every window-free A/B are research track R6, after the MVP (D-039).
  NT-054 (fixed costs and launches) sits in Continuous.
- **Exit:** NT-046 to NT-048, NT-053, NT-059, NT-060 and NT-061 done; VISION "Also in the MVP" holds with the
  design of D-031.

## MVP-2: control panel and model comparison (open: NT-050 remains; point 2, "The yardstick"; D-020, D-023 to D-025)

- Items: NT-030 (sweeps: quick and Optuna, `neural-trade sweep`), NT-031 (leaderboard by dev-fold net
  Sharpe after costs), NT-032 (paired comparator), NT-033 (manual-search baselines: frozen twin and
  classic TA rules), NT-034 (control-panel notebook 06), NT-035 (GPU measurements: concurrent-runs
  throughput, deterministic-mode speed; experimenter), NT-050 (the first real Optuna sweep on the
  reference setup for the learned model, the frozen twin and the TA rules, then the paired verdicts;
  experimenter).
- **Exit:** NT-030 to NT-035 and NT-050 done; VISION point 2 holds: NT-050's sweep appears on the
  leaderboard in notebook 06 and from the CLI, and its verdicts learned-vs-frozen and
  learned-vs-TA-rules are recorded (a negative verdict is a valid outcome).

## MVP-3: gradient stability (open: NT-051 blocked; point 3; D-026)

- Items: NT-036 (stability invariants in CI, strict mode), NT-037 (per-run gradient health, at most 2%
  of `sec_per_step`; absorbs NT-012), NT-038 (stability harness and config guard), NT-039
  (pre-registered A/B: gradient-based loss weighting against today's value calibration; experimenter),
  NT-051 (the first harness run on the reference setup; experimenter).
- **Exit:** NT-036 to NT-039 and NT-051 done: the harness passes its pre-registered thresholds on the
  reference setup (NT-051); NT-039 has the comparator's verdict (a negative one closes it).

## MVP-4: generality (open: NT-052 remains; point 4; D-022)

- Items: NT-040 (annualisation uses the bar size; P0 before any other bar size runs), NT-041 (dataset
  spec, wall-clock window and horizons, 7-day training block, walk-forward folds over the long
  history), NT-042 (variable number of horizons), NT-052 (harness runs for N = 2 and N = 4 horizons;
  experimenter).
- **Exit:** NT-040 to NT-042 and NT-052 done: N = 3 reproduces today's numbers in the golden run
  (NT-042), and the harness passes for N = 2 and N = 4 (NT-052); VISION point 4 holds. Only the
  reference setup is tested (VISION "Not in the MVP").

## MVP-5: visual comprehension (done 2026-12-23; point 5; D-014, D-027, D-028)

- Items: NT-043 (learned indicators on price against the textbook defaults, notebook 07; may run in
  parallel from the start), NT-044 (guides for the owner and reviewers, README landing page,
  ARCHITECTURE), NT-045 (notebook overlap: each figure has one home).
- **Exit:** NT-043 to NT-045 done; VISION point 5 holds: every notebook executed on real runs, checked
  and rendered, and every changed figure looked at (D-013, D-014).
- **Met 2026-12-23:** NT-045 was the last item. Notebooks 01 to 10 are executed on 56de4bed and checked by QA (47
  figures looked at, 40 printed values recomputed; CI run 51269720950). One printed statistic still misleads, the rank
  among random entries for a strategy that only buys: NT-516.

## Research tracks R2-R4: scenarios run through the engine

Pre-registered A/B studies (OPERATING_MODEL "Sweeps and pre-registered studies"), choices on dev folds, one verdict by
the paired comparator (D-021, D-025). R2 and R3 need NT-026, NT-031, NT-032; R4 needs NT-026, NT-032.

- **R2 direction and price heads:** NT-003 (the M3 direction clauses), NT-004 (served price EV > 0).
  **Exit:** each item's acceptance: a pass, or its complete negative report.
- **R3 edge after costs:** NT-005 (cost-aware trading; also needs NT-002 and the owner's NT-007).
  **Exit:** NT-005's acceptance (a), or its negative-result report (b).
- **R4 physics terms:** NT-006 (ablation re-run on the current trainer, pre-registered again under
  D-025; needs the owner's GPU approval, asked 2026-09-25). **Exit:** a verdict per term; a term that
  does not help is proposed to the owner for removal (D-003); the v1 grid stays the record.

## Research track R6: window-free (D-032, D-037)

After the MVP (D-039). The series engine build-up first: NT-064 (after NT-046), NT-065 (after NT-047),
NT-066, NT-067, NT-068. Then the pre-registered studies (they need NT-041's folds and NT-032's amendment):
NT-063 (engine options) and NT-062 (VAL_BATCH_SIZE) first; NT-069 (A/B-1, series engine against window
engine); NT-070 (A/B-1b, removing the clip; after an ADOPT); NT-071 (probe), NT-072 (per-bar model) and NT-073
(A/B-2) only if the probe says epoch-bound. GPU ceilings of D-037. **Exit:** each study's verdict recorded; an
ADOPT changes the default and the owner edits VISION's window wording.

How much the window costs, for a linear reader (`memory_s1`, 2026-12-23, stage 1): the same 19 indicators averaged over the
whole past call the direction better than inside the 60-minute window by +0.0024 AUC [+0.0011, +0.0040] on 160 Bitstamp
blocks since 2021 and by +0.0040 [+0.0012, +0.0067] on 23 Binance blocks. That is shown, and below the minimum effect of
+0.005.

## Track DESK: the trading desk (owner request 2026-10-15; D-067; after the MVP unless the owner interleaves it)

A TradingView-like trading desk on top of neural_trade as the subpackage `neural_trade/desk/`: plan
[desk/PLAN.md](desk/PLAN.md), contracts [desk/CONTRACTS.md](desk/CONTRACTS.md), tasks [desk/TASKS.md](desk/TASKS.md),
implementer entry point [desk/README.md](desk/README.md). Items NT-215 to NT-283.

- **DESK-0 foundations** (package skeleton, environment and CI, domain model, fills, store, importers, CLI);
  **DESK-1 engine and backtest** (portfolio, risk, execution, simulated broker, strategy API, engine loop, report,
  the model-signal adapter with its parity test against `strategy/backtest.py`); **DESK-7 plugin SDK and
  built-in indicators** (parallel to DESK-1); **DESK-2 market data and paper trading** (ccxt, collector, bots,
  manual paper trading, alerts); **DESK-3 web API**; **DESK-5 Model Lab backend**; **DESK-4 front end** (NiceGUI
  panels, chart and dock elements, drawing tools, backtest and replay pages, Lab pages); **DESK-6 live trading
  (guarded) and hardening**.
- **Exit per milestone:** the "Verification" section of [desk/TASKS.md](desk/TASKS.md) (a runnable increment the
  owner can open after each milestone).
- **Placement in the order:** after MVP-5 by default; the owner may interleave DESK-0, DESK-1 and DESK-7 (CPU-only)
  while the MVP waits for GPU time (STATUS question).
- **Gates before the first implementer item:** the owner's answers to questions 0 (stack) and 4 (environment
  install) in STATUS; DESK-0.3 is the lead's.

## Track SAFETY: training mathematics made safe (owner, D-074)

Errors in the training mathematics are made impossible or loud: a contract blocks a bad configuration before training,
detectors watch every run, and the learning rate comes from a measurement.

- **Done:**
  - NT-325 (contract, part 1), NT-327 (detectors), NT-328 (live panel), NT-340 (cheap probe), NT-332;
  - NT-333 (detector thresholds v2, the default by D-081), NT-334 (a per-run monitor switch), NT-342 and NT-345
    (follow-ups), NT-354 (the probe trains on the GPU) and NT-357 (overfitting thresholds per layout, v3
    opt-in), NT-370 (the monitor's rates out of sample; v2 stays the default, D-083), NT-338 (the census
    follow-ups) and NT-373 (the probe changes no state training reads), 2026-12-04;
  - NT-329 and NT-404 (the LR by measurement: the band of today's defaults is live), NT-337, NT-356 (thresholds of the
    gradient shares), NT-358, NT-365, NT-385, 2026-12-05 to 09;
  - NT-363, NT-366, NT-383, NT-386, NT-387, NT-391, NT-402, NT-429, NT-431, NT-440 and NT-481 (an epoch with a masked
    validation value is never served), 2026-12-23.
- **Open:**
  - NT-326 (contract, part 2): merged with the share check advisory, blocked on question K;
  - NT-382 (the detectors judge the served epochs): the code is merged, the thresholds wait for question B;
  - NT-380 (the clip norm in the census): the code is merged, the timing waits for a quiet machine;
  - NT-444 (the screen's clip rule), NT-448, NT-449 and NT-460 (non-finite steps), NT-456 (the calibration's memory),
    NT-359, and NT-355 (question G).
- **Exit:**
  - NT-326, NT-329 and NT-333 are done (NT-326 remains);
  - a run with any of the defects D-074 names is blocked before its first step or stopped by a detector, which tests
    show.

## Track ACCURACY: the networks' accuracy and predictive power (owner, D-069, D-072; D-070, D-073)

- **Done:**
  - the re-check (`acc_recheck_v1`, D-069) and the funnel night (`funnel_night_v1`, D-072);
  - the hygiene bundle as the default (NT-305 to NT-307, NT-311, NT-323, NT-330, NT-331);
  - the honest yardsticks (NT-309);
  - the indicator bank screen (NT-321).
- **Done 2026-12-04:** NT-310 (the scorer's alignment and leak guard), NT-322, NT-367 (checked stored readers),
  NT-312 (determinism measured, D-082, the wide golden record), NT-107 points 1-2 (the `window_sigma` switch).
- **Done 2026-12-05 to 09:** the screens NT-388, NT-398, NT-408 and NT-417 (no rule pays at 10 bps per side;
  `window_sigma` and 90 training days stay leads), NT-369.
- **Done 2026-12-23:**
  - code, off by default: NT-315 (seed ensembles), NT-320 (the unsigned target head), NT-438 (the served variance
    rescaled, or taken from HAR), NT-103 (which epoch to serve); NT-317, NT-324;
  - the second session's studies (D-089, `runs/experiments/hyp_night_v1/JOURNAL.md`): nothing found can be traded; two
    results repair the network;
  - NT-450 (the direction skip on 19 indicators): studied, not adopted, because the gain does not hold on other days.
- **Open:**
  - NT-308 (the data: question B), and what waits for it: NT-107 point 3, NT-319, NT-396, NT-452, NT-514, and HAR in the
    variance head's place;
  - NT-520 (inputs of the direction, on the CPU first), NT-451 and NT-482 (which epoch to serve), NT-457 (heavy tails),
    NT-484, NT-515;
  - NT-318, NT-344, NT-368, NT-371, NT-395.
  - The architecture path is question D.
- **Exit:**
  - the network beats the simple baselines (HAR, the logistic regression) on folds no choice used, under the D-025 rule;
  - or a recorded negative answer.

## Track HUB: the hub redesign (owner: G0 approved 2026-12-03, D-079; D-075, D-078)

The hub vision board's plan. **G0** (passed 2026-12-03, D-079) was the owner approving the board. One «да» covers P0
and P1; the owner decides again at G2.

- **P0, the data foundation:** NT-349 (schemas, the model generator, tolerances, the roles registry), NT-351 (role holders:
  the owner's delegate, the newcomer test). **G1:** the owner sees the desk on real project data.
- **P1, the desk and the relays:** NT-350 (the new hub page). **G2:** the owner walks the "owner's morning" journey on the
  real screens, and decides P2.
- **P2** (research, models, the full newcomer path) and **P3** (the portfolio) are not started before G2. NT-350 kept
  today's newcomer module, ported.
- **Exit of P0-P1:** NT-349, NT-350 and NT-351 are done, the hub is republished at its link, and the newcomer test is run.
- **Status (2026-12-04):** P0 and P1 are done, and so is NT-353 (P3 polish). **G2 is the owner's.**

## R5: merge and publish

- Items: NT-008 (owner: merge `remediation/plan` into `master`, after NT-001), NT-017 (licence: left
  open by the owner; P3 because the MVP audience does not need one, lead's reading, D-019).
- **Exit:** the owner has merged, and the nightly workflow runs from `master`.

## Continuous: evaluation depth and polish

Outside the milestones, taken when no milestone item of the same priority is actionable: NT-013 and NT-014 (the
evaluation report), NT-049 (training silently warm-starts from weights in the working directory), NT-054 (per-run fixed
costs and GPU launches), NT-018 (notebook UX) and NT-019 (the training-record figures). STATUS "Next" has the pick order
of the smaller items. Done: NT-074 (2026-10), and on 2026-12-23 NT-015, NT-016, NT-020 to NT-023, NT-055 to NT-058.

## Order

Pick rule 3(b) of OPERATING_MODEL "Picking the next item" uses this one total order:
**R1, MVP-1, MVP-6, MVP-2, MVP-3, MVP-4, MVP-5, then R2-R4 and R6 (research tracks); R5 whenever the owner
is ready, after R1.** Track HUB runs alongside, in the lead's and one implementer's slot, because the owner named it
(D-079; pick rule 1). Track SAFETY comes before MVP-2's last exit item NT-050, because the first big sweep should train
under the contract and the detectors. Track ACCURACY then follows STATUS "Next" and question D. MVP-6 right after MVP-1
is the lead's reading: the indicator catalogue is part of the structure, and the indicator Q&A did not place it.
Implementer and experimenter slots are picked separately by the same order (OPERATING_MODEL); never two GPU jobs at
once.

A milestone closes only when all its items are done. The MVP is done when VISION "The MVP" holds on the reference
setup; MVP-1 to MVP-6 map to its points. Open on 2026-12-23: MVP-2 (NT-050), MVP-3 (NT-051), MVP-4 (NT-052) and MVP-6
(NT-060, NT-061).
