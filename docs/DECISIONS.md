# Decisions

Append-only log. An entry changes only through a new entry that cites new evidence ("Supersedes
D-0xx"). Owner decisions change only with the owner. Format: context, decision, consequence,
evidence. From D-019 on, an owner entry quotes the owner, points to the VISION section or the
`docs/qa/` round instead of restating it, adds only what VISION does not say, and gives the
consequence as backlog item IDs; the lead's readings are labelled. When you append an entry, add its
row to the index.

## Index

"By" is who decided: the owner, or the lead (the agent sessions). "See also" points to later entries
that extend or partly replace an entry.

| ID | Title | By | See also |
|---|---|---|---|
| D-001 | Stay on TensorFlow 2.10 / Keras 2 | owner | |
| D-002 | All nine component registries, wired into the training path | owner | D-027 |
| D-003 | Keep the six physics terms; fix the maths; judge them by pre-registered ablation | owner | D-025 |
| D-004 | Never rewrite git history | owner | D-017 |
| D-005 | Four-way purged split; calibration on its own block; test touched once | lead | D-020, D-022 |
| D-006 | Direction loss: binary cross-entropy | lead | |
| D-007 | Serve a shrunk price delta fitted on cal | lead | |
| D-008 | Conformal intervals scaled by the window's realised volatility | lead | |
| D-009 | Default strategy: calibrated_quantile | lead | |
| D-010 | Batch 256 and training diagnostics every 10 steps | lead | |
| D-011 | The served weights are the best-validation epoch | lead | |
| D-012 | Noise-aware statistics everywhere | lead | D-025 |
| D-013 | Notebooks are generated, executed on the real defaults, committed with outputs | owner | D-028 |
| D-014 | Rich figures, one visual system | owner | D-022, D-027 |
| D-015 | Plotly hover formats never start with '+' | lead | |
| D-016 | How the project is run: roles, loop limits, escalation | owner | D-024, D-029 |
| D-017 | Autonomous work through the backlog; push policy | owner (autonomy); lead (push rule, revocable) | |
| D-018 | Training speed is first-class; inference speed is not | owner | D-026 |
| D-019 | The vision: an indicator-learning predictor; BTC/USDT 1-minute is the reference setup | owner (NT-017 at P3: lead's) | |
| D-020 | Deliverable and yardstick: indicators plus predictions, a leaderboard on dev-fold net Sharpe | owner | |
| D-021 | MVP order: foundations first; the old roadmap folds in | owner (generality's and MVP-6's places, milestone names: lead's) | |
| D-022 | Generality designed in; only the reference setup tested in the MVP | owner (24/7 market, N = 3 scaling: lead's reading) | |
| D-023 | Experiment engine first; a control-panel notebook; quick and Optuna sweeps | owner | D-024 |
| D-024 | GPU use for sweeps | owner (A/B studies keep the old limit, one-night cap: lead's reading) | |
| D-025 | Verdict rule: paired test plus a pre-registered minimum effect | owner (verdict folds: lead's reading) | D-046 |
| D-026 | Gradient stability: invariants, per-run health, stress harness, config guard | owner | |
| D-027 | Indicators extend through a registry; learned indicators on price first; D-014 on every figure | owner | D-031 |
| D-028 | Notebooks persist and evolve | owner | |
| D-029 | Delete only what is stale and has no effect | owner | |
| D-030 | The project moves to D:/neural_trade | owner (NT-009 closed by the move: lead's reading) | |
| D-031 | The indicator catalogue | owner | D-032 |
| D-032 | The fixed input window goes; the path comes from a written plan | owner (purge rule: lead) | |
| D-033 | Remote sessions run review sweeps; the lead QA's and merges their pull requests | owner (fetch between items: lead's reading) | |
| D-034 | The purge rule for indicators with unbounded memory: label overlap, gap kept at 80 | lead (delegated by D-032) | |
| D-035 | Models and effort: Sonnet for implementer, QA and experimenter; the lead escalates | owner | D-036 |
| D-036 | A cheap tracker agent for task tracking; the other roles keep the strong model | owner | |
| D-037 | The window-free plan is approved; NT-047 in window mode first; periods held at the data bound; study budgets | owner | |
| D-038 | The old C: copy is ignored; pushing stays automatic | owner ("push auto": lead's reading) | |
| D-039 | The window-free build-up (NT-064 to NT-068) moves after the MVP, into R6 | owner | |
| D-040 | One 360-day training run on the long history, set up by the lead, tracked in a notebook | owner (setup choices: lead's) | |
| D-041 | The micro-scale loop: minutes-long runs drive hypothesis iteration toward predictive power and PnL | owner (protocol: lead's) | |
| D-042 | No pinging: the lead waits for completion notices; active polling goes to the Haiku tracker | owner | |
| D-043 | Model split: Opus for the lead, P0/P1 QA and research; Sonnet for implementer, experimenter and P2/P3 QA | owner (the split: lead's proposal) | |
| D-044 | Trading costs are 0; no tick order-book data | owner | |
| D-045 | The maths report's 22 recommendations are implemented by a staged plan: measure, prune, reweigh, rebuild, generalise | owner (the plan: lead's) | |
| D-046 | Verdicts are inferred over folds, at least 5 judgement folds; one fold x seeds is not enough | lead | |
| D-047 | NT-047's default: OHLCV input with all 14 indicator families; the 1.6x slower step is accepted | owner | |
| D-048 | Tiny first: maths and stability checks on the 6-hour screen layout; test-run discipline; pytest-xdist | owner | |
| D-049 | NT-099 may finish its two open cells past the 3-hour cap | owner | |
| D-050 | No new data source; the micro loop does not go looking for taker-buy volume | owner | |
| D-051 | Strategies: raw heads for coherence, served delta for size | owner | |
| D-052 | NT-006 may spend about 7-10 GPU-hours on the physics re-run | owner | |
| D-053 | Epoch selection may grow a switch; validation loss stays the default | owner | |
| D-054 | remediation/plan is not merged into master yet | owner | |
| D-055 | File a P3 item for Predictor.predict GPU latency | owner | |
| D-056 | The repository licence is MIT | owner | |
| D-057 | NT-099 adopts both loss-prune variants; the default edit is a follow-up | lead | D-058 |
| D-058 | Reconciling the 2026-10-03/04 takeover: vol is the 0.1 floor, the working copy is D:/nt | owner (plan) and lead | |
| D-059 | The slow suite runs once per merge batch, not per item | owner | |
| D-060 | QA by risk; test tiers; CI only on the integration branch | owner | |
| D-061 | Models and effort: one pinned standard; lead and plans Opus 5.5 high; research by workflow | owner (the non-lead rows: lead's proposal) | D-077 |
| D-062 | A separate tactical-experiment session: its own worktree, MVP priority on the GPU, exploratory rigour | owner | D-063 |
| D-063 | Tactical session: GPU in parallel with the MVP, no budget, at most 2 minutes per run on ultra-short blocks | owner | |
| D-064 | Stability thresholds are pre-registered files: v1 frozen, v2 for NT-051 on the reference profile | lead | |
| D-065 | Engine concurrency and identity: the run id carries a scenario hash; the index refuses a duplicate id; a claim takeover goes through a sentinel; atomic writes retry | lead | |
| D-066 | The temperature fit at its bound becomes an explicit "no direction signal" state; coding only until the GPU is free; the `timed` layout stays opt-in | owner (NT-195 reading: lead's) | |
| D-067 | The trading desk track: a TradingView-like desk as `neural_trade/desk/`, built on stable libraries in the `nt` env, planned by the lead for Sonnet implementers | owner (the request, the subpackage, Binance spot paper + guarded live); lead (the plan; stack B pending the owner's answer) | D-068 |
| D-068 | Desk stack B; the desk packages live in a venv that inherits `nt`, `nt` untouched | owner (Q0 read as stack B: lead's reading) | |
| D-069 | Re-check the networks' accuracy and run experiments for predictive power; the GPU is allowed for this work | owner (GPU scope, Binance forward bars, working-copy path: lead's readings) | |
| D-070 | Verdicts between network arms use at least 3 seeds per judgement fold or at least 15 folds | lead | |
| D-071 | The tactical session's owner decisions of 2026-10-11/13, recorded late | owner (recorded by the lead) | |
| D-072 | The night of 2026-12-01/02: the computer for tests under the new scheme (the funnel) | owner (the funnel and the budget readings: lead's) | |
| D-073 | The hygiene bundle, as confirmed, becomes the default network; the default edit is NT-323 | lead (owner-revocable) | |
| D-074 | Training mathematics: errors made impossible or loud by a contract before training, detectors and a live panel during it, and the LR by measurement | owner (the readings: lead's) | |
| D-075 | A documentation hub: one HTML page and three shared documents, updated after every session without asking | owner (formats and checks: lead's) | |
| D-076 | The night of 2026-12-02/03: backlog work until morning, the volume at the lead's discretion | owner (the end hour and the GPU reading: lead's) | |
| D-077 | Maths on Opus max; Sonnet only as a watcher; stale items off-plan; the owner's questions on a hub tab | owner (what counts as maths, the other roles' effort, the tab's form: lead's) | |
| D-078 | Owner pages put graphics first, and a text budget checks every section | owner (the budgets and the check: lead's) | |
| D-079 | G0 approved: the hub redesign runs P0 and P1 to gate G2; roles get holders, and an agent may hold a person's role within the owner's tolerances | owner (the design of holders and delegation: lead's) | |
| D-080 | The night of 2026-12-03/04: the whole computer until 09:00; tasks autonomously in priority order | owner (the GPU and order readings: lead's) | |
| D-081 | Monitor thresholds v2 become the trainer's default, through a Config field | lead (owner-revocable) | |
| D-082 | Verdict studies run with `DETERMINISTIC_GRU`; D-025's note on the deterministic mode corrected | lead (owner-revocable; applies D-025) | |
| D-083 | Monitor thresholds v2 stay the trainer's default; v3 and v4 stay opt-in | lead (owner-revocable; by NT-370's pre-registered rule) | |
| D-084 | Fast, bold and realistic experiments whose wins pay off materially | owner (the two tracks, the material line and the first experiments: lead's) | |
| D-085 | The evening of 2026-12-04: our runs stay stopped; only architecture work or minimal CPU | owner (what counts as runs and as architecture work: lead's) | |
| D-086 | The measured LR bands are withheld; the next band comes from lr_range_v3 with a noise rule | lead (owner-revocable) | |
| D-087 | The night of 2026-12-08/09: experiment infrastructure autonomously, the GPU loaded to the maximum | owner (the readings: lead's) | |
| D-088 | The night of 2026-12-23: this session takes backlog features by itself and integrates them until at least 11:00 | owner (the readings: lead's) | D-089 |
| D-089 | The same night: a second session tests hypotheses and builds new trading networks on the GPU; how the two share the repository | owner (the split: the two sessions') | D-088 |
| D-090 | The fold interval assumes independent folds: a verdict SPEC states what its folds share, gives the break-even correlation, and one-seed designs give each fold its own seed | lead (owner-revocable; extends D-046 and D-070) | |
| D-091 | CI on request for a work branch: a push to `nt-*` runs the tests on GitHub when the head commit's message contains `[ci]` | lead (owner-revocable; beside D-017 and D-060) | |
| D-092 | A claim that learned indicators help shows a random search with the same number of fits beside it | lead (owner-revocable; applies D-020 and D-025) | |

## D-001 Stay on TensorFlow 2.10 / Keras 2 (owner, 2026-09-22)
- **Context:** TF 2.10 is the last release with native Windows GPU support; the owner trains on a
  Windows RTX 4070 Ti.
- **Decision:** no Keras 3 / newer TF migration.
- **Consequence:** CUDA 11.2 / cuDNN 8.1 in the `nt` conda env; `import neural_trade` puts the
  env's CUDA DLLs on PATH; ptxas-missing log lines are harmless; XLA JIT ops must be pinned to CPU.

## D-002 All nine component registries, wired into the training path (owner, 2026-09-22)
- **Decision:** Models, Losses, Metrics, Optimizers, Callbacks, DataLoaders, Preprocessors,
  Layers, Visualizations - each strict, each queried by the trainer / predictor.
- **Evidence:** `tests/registries/test_contracts.py`.

## D-003 Keep the six physics terms; fix the maths; judge them by pre-registered ablation (owner, 2026-09-22)
- **Decision:** T-perp, Casimir, HD, IFE, vacuum and vacuum overflow stay. Their value is decided
  only by `configs/ablation_criteria.yaml` (written before the grid ran).
- **Status:** grid `runs/ablations/ablate_physics_v1-full` (84 runs): no term reaches VALUE; the
  family's variance VALUE is withdrawn by the h1 direction-AUC guard-rail (-0.0119 vs tolerance
  0.01). See BACKLOG for the follow-up.

## D-004 Never rewrite git history (owner, 2026-09-22)
- **Decision:** no force-push, no rebase of pushed commits, no history filtering. Work happens on
  `remediation/plan` (the working branch); merging into `master` is the owner's. The push policy
  is D-017.

## D-005 Four-way purged split; calibration on its own block; test touched once (2026-09-22)
- **Decision:** train / val / cal / test with an 80-sequence gap (lookback + longest horizon).
  Early stopping and LR schedule on val; temperature, conformal and delta shrinkage on cal; test
  only for the verdict. Walk-forward folds for experiments.
- **Evidence:** `tests/test_data_processor.py` (purged split, leak count), `runs/gates/REPORT.md` M4.

## D-006 Direction loss: binary cross-entropy (2026-09-23)
- **Context:** focal + dice has a constant extreme as its optimum (the old one-class collapse).
- **Decision:** `DIRECTION_LOSS: bce` (a proper scoring rule) plus `DIRECTION_SKIP` (a linear
  logit from trailing-return features).
- **Evidence:** `runs/gates/REPORT.md` (m5), `runs/experiments/direction_v1/REPORT.md`.

## D-007 Serve a shrunk price delta: beta = clip(E[yd] / E[d^2], 0, 1) fitted on cal (2026-09-23)
- **Context:** the raw price heads overfit (negative explained variance on test).
- **Decision:** `DELTA_SHRINKAGE: true`. beta = 0 is a legitimate outcome: the served delta is
  then exactly 0, and every "served delta" statistic must be reported as n/a (not as a measured
  0% / 100%), with the raw heads shown alongside.
- **Evidence:** gate m6; commits 1863d05, 9a0d070 (beta = 0 handling in figures and report).

## D-008 Conformal intervals scaled by the window's realised volatility (2026-09-23)
- **Decision:** `CONFORMAL_SCALE: realized_vol`. Coverage 0.90-0.91 at a 0.90 target on test.
- **Evidence:** `runs/gates/REPORT.md` M4.

## D-009 Default strategy: calibrated_quantile (2026-09-23)
- **Context:** the notebook strategies' fixed 0.55 / 0.45 lines are rarely crossed by calibrated
  probabilities.
- **Decision:** `Strategies.default = "calibrated_quantile"`: entry lines are quantiles of the
  weighted P(up) on the calibration block.

## D-010 Batch 256 and training diagnostics every 10 steps (2026-09-24)
- **Context:** training is kernel-launch bound; a step costs about the same at batch 64 or 256.
- **Decision:** `BATCH_SIZE: 256`, `TRAIN_METRICS_EVERY: 10` (training loss and all validation
  metrics stay exact). About 7.7x faster epochs; test AUC matches the batch-64 gate run m6.
- **Evidence:** commit 6a72613; README "Performance".

## D-011 The served weights are the best-validation epoch (2026-09-24)
- **Context:** Keras 2.10 `EarlyStopping(restore_best_weights=True)` restores only when it stops
  early, so a run that reached `EPOCHS` evaluated, calibrated and bundled its LAST epoch.
- **Decision:** after `fit`, the trainer restores the best-validation weights whenever early
  stopping did not fire, and records `weights_epoch` / `weights_val_loss` in the TrainResult,
  `artifacts/meta.json` and `status.json`.
- **Consequence:** runs before commit 53c0df2 (including the physics ablation grid) were scored
  on their last epoch.
- **Evidence:** `tests/test_served_epoch.py`; commit 53c0df2.

## D-012 Noise-aware statistics everywhere (2026-09-24)
- **Decision:** intervals and chance bands use effective samples (`n_eff = N // horizon bars`)
  or a block bootstrap / HAC where that is measurably closer; correlation bands are drawn in r
  units (`stats.corr_null_r`), not on the Fisher-z scale.
- **Evidence:** `src/neural_trade/visualization/stats.py`, `tests/test_viz_noise_bands.py`.

## D-013 Notebooks are generated, then executed on the real defaults and committed with outputs (owner, 2026-09-24)
- **Context:** the owner wants to open a notebook and see real outputs; toy runs missed real
  defects.
- **Decision:** notebooks are built by `scripts/notebooks/build.py` (never edited by hand),
  executed in place on the shipped defaults (01 trains the full `EPOCHS` on the GPU), checked
  (`scripts/notebooks/check.py`), every changed figure rendered and looked at, then committed
  with outputs. Each notebook stays under 5 MB.
- **Evidence:** `tests/test_notebook_tooling.py`, `tests/test_notebooks_thin.py`. The nbstripout
  filter and hook, which would strip the outputs, were removed (NT-011, a0edba7).

## D-014 Rich figures, one visual system (owner, 2026-09-24)
- **Context:** the owner judged the first rebuilt figures "oversimplified" versus the old
  `inference.ipynb` (pre-rewrite version: `git show cb53872^:inference.ipynb`).
- **Decision:** figures show every logged metric per horizon with noise references, plus the
  tables the old notebook printed. All use `visualization/theme.py`: horizons h0 #3987e5,
  h1 #d95926, h2 #199e70 (only for horizons); dotted = training; status colours only for
  good / bad outcomes, always with a shape.

## D-015 Plotly hover formats never start with '+' (2026-09-24)
- **Context:** plotly.js prefixes such a format with '~', d3 rejects it and prints the raw number.
- **Decision:** use `>+.3f` style formats. Enforced for every visualization module by
  `tests/test_viz_trading.py::test_every_visualization_module_writes_only_plotly_valid_number_formats`.

## D-016 How the project is run: roles, loop limits, escalation (owner, 2026-09-25)
- **Decision:** the operating model in [OPERATING_MODEL.md](OPERATING_MODEL.md): owner / lead /
  implementer / QA / experimenter roles; at most two repair rounds per item per session;
  findings triaged into the backlog; recorded decisions not re-litigated; owner questions
  parked in STATUS instead of guessed.

## D-017 Autonomous work through the backlog; push policy (owner request 2026-09-23 / 2026-09-25; push rule proposed by the lead)
- **Context:** the owner asked to "continue with the plan fully autonomously until completion"
  (2026-09-23) and for "long term autonomous multi-session development" without repeating
  instructions (2026-09-25).
- **Decision:** after an item is recorded, the lead takes the next actionable item in the same turn
  and does not wait for "continue". Owner questions go into STATUS "Waiting for the owner" instead of
  interrupting the run. The run stops only when no actionable item is left or the owner says stop.
  The lead pushes `remediation/plan` after each integrated item and at handoff, and implementers may
  push their own `nt-<id>` branches to run CI, without asking; never `master`, never `--force`.
  This project rule takes precedence over the global "ask before pushing" default. The push part is
  the lead's proposal that follows from the autonomy request: **the owner may revoke it**.

## D-018 Training speed is first-class; inference speed is not (owner, 2026-09-24)
- **Context:** "I want fast GPU training and solid optimization. Inference I believe is negligible."
- **Decision:** a change to the per-step training path must not slow training (`sec_per_step` in a
  real run's `status.json`, compared with the previous run), unless the owner accepts the cost.
  No work on inference speed unless the owner asks.
- **Evidence:** commit 6a72613 (about 7.7x faster epochs; D-010).

## D-019 The vision: an indicator-learning predictor; BTC/USDT 1-minute is the reference setup (owner, 2026-09-25 / 2026-09-28)
- **Owner (2026-09-25):** "the project IS NOT about just 60 minute BTCUSD, it shouldn't be constrained
  to a timeframe or a ticker" and "It is a substitute for manual technical indicator search and
  analysis."
- **Decision:** as VISION "Purpose", "The reference setup" and "Audience" (approved as written,
  2c58370). It replaces the vision the lead inferred on 2026-09-25 (STATUS question 1, answered).
- **Not in VISION:** the licence. The owner left the licence open (Round 9); the lead lowers NT-017
  to P3 because the MVP audience does not need one.
- **Consequence:** backlog text that framed BTC 1-minute as the purpose calls it the reference setup.
  NT-017 stays open at P3. The growth points toward the MVP: D-020 to D-031.
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) owner statement of
  2026-09-25, Round 9, "Approval".

## D-020 Deliverable and yardstick: indicators plus predictions, a leaderboard on dev-fold net Sharpe (owner, 2026-09-28)
- **Owner:** "Searched the grid of configs for the best financial metrics" and "FOR MVP let's keep it
  as simple winner, but we want to counter it by leaderboarding only on validation dataset valid".
- **Decision:** as VISION "What every run delivers" and "The yardstick" (2c58370).
- **Not in VISION:** no multiple-testing correction in the MVP (Round 2). The owner accepted the risk
  of picking by eye from the test columns; the UI labels the ranking column (Round 3). D-005 stands:
  no choice and no ranking uses the test block.
- **Consequence:** NT-030 (seed re-runs), NT-031 (leaderboard), NT-033 (frozen twin, TA rules),
  NT-050 (the first real sweep and the learned-against-baseline verdicts under D-025).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Rounds 1-4.

## D-021 MVP order: foundations first; the old roadmap folds in (owner, 2026-09-28)
- **Owner:** chose "foundations first" (Round 1) and folding the old roadmap into the MVP (Round 2).
- **Decision:** structure and the experiment engine; then the control panel and model comparison as
  one framework (growth points 4 and 5); then gradient stability, inside the same framework; then
  visual comprehension on top, in parallel where its files are disjoint (NT-043). R1 first; R2-R4
  become scenarios run through the engine; R5 unchanged. "Unified testing framework" means model
  comparison; the pytest suite stays for code correctness. VISION "The MVP" lists the points.
- **Consequence:** ROADMAP "Order". R5 whenever the owner is ready, after R1 (unchanged). NT-003 to
  NT-006 wait for the engine (NT-026) and the comparator (NT-032). Generality's place (after
  stability, before visuals) is the lead's, approved with VISION's MVP list (2c58370). The milestone
  names and MVP-6 right after MVP-1 are the lead's reading.
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 1 (order), Round 2
  (roadmap, testing framework).

## D-022 Generality designed in; only the reference setup tested in the MVP (owner, 2026-09-28)
- **Owner:** chose "design now, add later" (Round 1). On the target: "I'd advise for deltas, because
  this logic is already entrenched in the repo for math reasons". On the data span: "that would be
  configurable, but let's keep 7 days even, not 30".
- **Decision:** as VISION "The reference setup", "The MVP" point 4 and "Not in the MVP" (2c58370).
- **Not in VISION:** the pairwise physics terms run over every neighbouring pair (h_i, h_i+1) and are
  averaged, so N = 3 reproduces today; horizon colours beyond h2 follow the validated categorical
  palette of `visualization/theme.py` in a fixed order (Round 5b).
- **Consequence:** NT-040 (bar size in annualisation), NT-041 (dataset spec, wall-clock
  configuration), NT-042 (N horizons), NT-052 (harness runs for N = 2 and N = 4). The MVP assumes a
  24/7 market (lead's reading, approved with VISION). Casimir (`losses/functions.py:328`) and IFE
  (`:442-443`) sum their (h0,h1) and (h1,h2) terms today; to keep "N = 3 reproduces today", the
  per-pair mean is scaled so that N = 3 gives today's value (lead's reading; NT-042).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Rounds 1, 5 and 5b.

## D-023 Experiment engine first; a control-panel notebook; quick and Optuna sweeps (owner, 2026-09-28)
- **Owner:** "The system should have option to do quick sweeps or optuna sweeps. In quick we try to do
  everything as fast as by 5 minutes, but optuna is measured, but can allow for overnight".
- **Decision:** as VISION "The MVP" points 1 and 2 (2c58370).
- **Not in VISION:** the restructure is incremental, engine first; every module move is checked by
  `scripts/golden_run.py verify` (Round 5b). Adding `optuna` (a version that suits Python 3.10 and
  numpy 1.23.x: 1.23.0 in the nt env, 1.23.5 in CI) to the local `nt` env and the requirements is owner-approved (Round 3); how: RUNBOOK
  "Installing optuna". Any other change to the `nt` env still needs the owner.
- **Consequence:** the frozen set is `scripts/gate_run.py`, `scripts/check_gates.py`,
  `scripts/backtest_gate.py`, `scripts/direction_experiments.py`, `scripts/ablate.py` and
  `src/neural_trade/experiments/ablation.py` (kept importable until NT-026 subsumes it); they stay
  runnable as history, and nothing new builds on them. NT-026 (engine; supersedes NT-024), NT-027
  (layering), NT-029 (config metadata), NT-030 (sweeps, the optuna pin), NT-034 (notebook 06).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 3 (panel, Optuna),
  Round 5b (restructure), Round 6 (sweep modes).

## D-024 GPU use for sweeps (owner, 2026-09-28)
- **Owner:** "optuna is measured, but can allow for overnight" (D-023); Round 7's recommended options.
- **Decision:** as VISION "The MVP" point 2 (2c58370): budget measured and stated first; overnight
  while the GPU is idle.
- **Not in VISION (Round 7):** one seed per trial per dev fold; the top 5 re-run with 3 seeds; order
  and winner by the seed mean. Several training processes at once only while the owner's other
  project leaves the GPU idle, N from one measured throughput test; otherwise one at a time.
- **Consequence:** NT-030 (`--max-hours` defaults to 12; `--parallel` above 1 needs NT-035's result),
  NT-035, NT-050; the rules: OPERATING_MODEL "Sweeps and pre-registered studies". Lead's reading: this
  replaces the 3-GPU-hour limit for sweeps only (A/B studies keep it and the research budget); one
  launch runs at most one night, about 12 GPU-hours, and a larger budget goes to the owner (STATUS
  "Waiting for the owner"). NT-006's GPU time stays a separate owner question (asked 2026-09-25).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 6 (GPU budget),
  Round 7 (seeds, parallel GPU).

## D-025 Verdict rule: paired test plus a pre-registered minimum effect (owner, 2026-09-28)
- **Owner:** Round 7's recommended options. Context: the v1 physics ablation (D-003) judged its
  guard-rails by a point tolerance (h1 direction AUC -0.0119 against 0.01).
- **Decision:** as VISION "The yardstick", "A beats B" (2c58370).
- **Not in VISION:** guard-rails are judged by the same paired test. A deterministic TF mode is opt-in
  for comparison studies, after a measured speed test; sweeps stay fast. The mode is
  `seed_everything(seed, deterministic=True)` (`utils/seeding.py:32`), not the
  `TF_DETERMINISTIC_OPS=1` that every run already sets (`__init__.py:26`).
- **Consequence:** supersedes `configs/ablation_criteria.yaml` for new studies; the v1 grid
  `runs/ablations/ablate_physics_v1-full` stays the record under its own criteria. NT-032
  (comparator; error rates simulated with block noise, D-012), NT-035 (deterministic-mode speed),
  NT-006 (pre-registered again; GPU time asked 2026-09-25), NT-039, NT-050. Lead's reading: a
  verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them
  before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history
  once NT-041 exists); at least 5 pairs.
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 7.

## D-026 Gradient stability: invariants, per-run health, stress harness, config guard (owner, 2026-09-28)
- **Owner:** "Mathematical gradient stability. unified gradient stability testing framework"
  (2026-09-25); on unstable runs: "attribute and fail loudly, but this should be configured to not
  allow a configuration of hyperparameters that would fail the system".
- **Decision:** as VISION "The MVP" point 3 (2c58370).
- **Not in VISION:** the harness runs inside the experiment engine (Round 1). Strict mode (the loss
  masks off) in CI and in the harness (Round 8). The harness sweeps scale and volatility x0.1 to x10,
  with pre-registered thresholds. Optuna prunes an unstable run; the leaderboard shows it as failed.
  The per-term probe costs about 10%.
- **Consequence:** NT-036 (CI invariants, `stability` marker), NT-037 (per-run health; absorbs
  NT-012), NT-038 (harness cases as engine scenarios, config guard), NT-039 (the A/B, under D-025),
  NT-051 (first harness run), NT-052. The 2% cost is held to D-018. Once NT-036 exists, the
  definition of done runs the stability marker (OPERATING_MODEL).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Rounds 1 and 8.
- **Note (2026-12-03, NT-332 and NT-340, lead):** "The per-term probe costs about 10%" was an estimate, never
  measured. Measured on the CPU, on the stock tiny cell (GRU unrolled, two probed steps), the old probe passed 8 GB
  in its first probe step. The probe rewritten by NT-340 takes 1.7-2.0 times the probe-off run: 125-142 s against
  63-85 s, and 2.8 GB. The first probe step adds about 50 s of graph build, each later one about 1.4 s. The GPU cost
  is not measured. Evidence: `runs/impl_logs/nt-332/profile.txt`, `runs/impl_logs/nt-340/`, QA of NT-340
  (`D:/Разобрать/nt/nt_qa/nt340/`).

## D-027 Indicators extend through a registry; learned indicators on price first; D-014 on every figure (owner, 2026-09-28)
- **Owner:** "Lets elaborate on that in a separate Q&A session. In general I want the list of
  indicators to be extendable and easily integrated via registry". On combinations: "Lets elaborate
  on that in a separate Q&A".
- **Decision:** as VISION "The MVP" point 5 and its "Also in the MVP" paragraph (2c58370). The
  registry's design, and where indicator combinations come from, are settled in a separate owner Q&A
  held right after this overhaul (2026-09-28, before the move to D:, D-030).
- **Not in VISION:** the first view draws moving averages and Bollinger lines on price and RSI and
  MACD in panels, against the textbook defaults, with how the periods moved over training and per
  window (Round 4). D-014 applies to every figure, the comprehension views included: there is no
  simplified tier (Round 9).
- **Consequence:** an Indicators registry extends the nine of D-002. NT-046 stays a placeholder
  until the indicator Q&A; NT-043 builds the first view and notebook 07 (D-028).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Rounds 4 and 9.

## D-028 Notebooks persist and evolve (owner, 2026-09-25 / 2026-09-28)
- **Owner (2026-09-25):** "I want the notebook structure to persist and even be updated during the
  development towards MVP".
- **Decision:** as VISION "The MVP" point 5 and "Principles" (2c58370): 00-05 keep their numbers and
  roles; new views get new notebooks (06 control panel, 07 discovered indicators); all generated and
  executed per D-013.
- **Not in VISION:** each figure has one home, so overlaps (01 / 04) are trimmed (Round 6). An item
  that changes what a notebook shows updates it through `scripts/notebooks/build.py` in the same item
  (OPERATING_MODEL definition of done).
- **Consequence:** NT-034 (06), NT-043 (07), NT-045 (the overlap).
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) owner statement after
  Round 3 (dated 2026-09-25 there), Round 6.

## D-029 Delete only what is stale and has no effect (owner, 2026-09-28)
- **Owner:** "only delete something which is both stale and doesnt affect current system in any
  sense".
- **Decision:** as VISION "The MVP" point 1 (2c58370). Every deletion shows evidence of both: it is
  stale, and it has no effect (no production, notebook, script, doc or test use, and no default
  re-creates it). Anything with any effect stays.
- **Not in VISION:** deleting runs, data, models or remote branches still needs the owner
  (OPERATING_MODEL "Escalate to the owner"). Changing a behaviour is not a deletion.
- **Consequence:** NT-028 (the stale candidates of the 2026-09-28 survey). The silent warm start from
  weights in the working directory is a behaviour, not a deletion: NT-049.
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 6.

## D-030 The project moves to D:/neural_trade (owner, 2026-09-28)
- **Owner:** asked where the run store should live: "move the project to disk D" (Round 5b).
- **Decision (Round 6; VISION does not cover it):** in the 2026-09-28 session, after the doc overhaul
  is committed and pushed and the indicator Q&A is held, the project moves to D:/neural_trade: the
  repo with its untracked runs, both sibling worktrees (then `git worktree repair`), the editable
  install re-pointed with `pip install --no-deps -e .` from D: (an owner-approved env change), and the
  Claude memory folder. Tests and the notebook check are verified on D:; the owner reopens VS Code
  there. The C: copy is deleted by the lead only on the owner's explicit go-ahead, after the owner confirms
  the D: copy works (OPERATING_MODEL "Escalate to the owner"). Runs, the Optuna
  studies and the run index live in the repo on D:.
- **Consequence:** the steps: RUNBOOK "Planned move to D:". Until the move, paths stay
  C:/Users/Step/Documents/neural_trade. Lead's reading: NT-009 is closed by the move, once verified.
- **Evidence:** [qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md) Round 5b (run store),
  Round 6 (move), Round 9 (indicator Q&A before the move).

## D-031 The indicator catalogue (owner, 2026-09-28)
- **Owner:** "All should be learnable"; on combinations: "the combination are what the network does
  automatically, it's the core of it's mechanic. I don't think it needs any extra mechanism"; on
  delivery: "html report with extensive rich interactive visualizations".
- **Decision (Rounds A-C; VISION says only "an extendable indicator catalogue"):** all four groups
  of families: today's MA/EMA, MACD, RSI, Bollinger; ATR, Stochastic, Williams %R, Keltner; OBV,
  VWAP, MFI; ADX/DMI, CCI, Donchian; so the model input becomes OHLCV. Every indicator learnable
  (smooth versions where needed); combinations left to the network; adaptive per-window periods
  kept, reported as a range, with a switch. One registry entry per family (inputs, learnable
  parameters with textbook defaults and bounds, output channels, drawing); all families on by
  default, 3 instances each. Grouped permutation importance (read-out only). A self-contained
  interactive HTML report per run.
- **Open:** the owner's window question ("I think we can get rid off it completely. Research this.")
  is under research (2026-09-28); its decision follows as a new entry.
- **Consequence:** NT-046 (package and registry, today's four families), NT-047 (OHLCV and the new
  families; waits for the window decision; D-018 applies), NT-048 (the HTML report, notebook 07). Supersedes D-027's "NT-046 stays a placeholder" (the
  indicator Q&A is held; NT-046 is defined).
- **Evidence:** [qa/2026-09-28-indicators.md](qa/2026-09-28-indicators.md) Rounds A-C.

## D-032 The fixed input window goes; the path comes from a written plan (owner, 2026-09-28)
- **Owner:** on the research's staged-path question: "commit to this in another research and write
  it down in a plan."; the period ceiling: "unlimited"; the replacement for the per-window adaptive
  periods: "research"; the purge rule: "research yourself".
- **Decision:** removing the fixed input window is committed to. The concrete path (stages, order,
  gates), the replacement for the per-window adaptive periods and the corrections the adversarial
  review demanded are settled by a second research round that writes a plan (NT-053), approved by
  the owner before its first implementation item is picked. No configured period ceiling: a learned
  period may grow without limit (the warm-up it needs is the plan's problem, not a config cap). The
  purge rule for indicators with unbounded memory is the lead's to research and decide, recorded as
  a new entry with a test.
- **Not in VISION:** all of it. VISION's "60-minute input window" wording stays until the plan is
  approved: the window model is the default until an A/B adopts a replacement (D-025).
- **Consequence:** NT-053 (the plan); NT-047 waits for NT-053 (the input path and the indicator
  forms may change); NT-054 (per-run fixed costs and GPU launches; window-independent).
- **Evidence:** [qa/2026-09-28-indicators.md](qa/2026-09-28-indicators.md) Round D;
  [research/2026-09-28-window-free/README.md](research/2026-09-28-window-free/README.md).

## D-033 Remote sessions run review sweeps; the lead QA's and merges their pull requests (owner, 2026-09-28)
- **Owner:** "i opened PR on a remote session, which runs a parallel code sweep"; then Round 1 of
  [qa/2026-09-28-remote-sessions.md](qa/2026-09-28-remote-sessions.md): the sweep is a review sweep
  that takes no backlog items, and the lead QA's and merges its pull requests; then "continue
  autonomously until the plan completion. check for updates to repo".
- **Decision:** a remote (cloud) session the owner runs reviews and fixes code outside the backlog
  items. Its pull requests into `remediation/plan` are treated like an implementer branch: QA
  verifies them (against the item's criteria, or the PR's own claims plus the definition of done's
  general clauses when the PR is not a backlog item), the lead merges them, checks CI and records
  the result. A PR that would change a recorded decision, default trading behaviour or `master` goes
  to the owner instead (OPERATING_MODEL "Escalate to the owner"). Local sessions keep the backlog
  order; they do not wait for the remote session.
- **Lead's reading:** "check for updates to repo" means `git fetch origin` and the open-PR list at
  session start and between items (RUNBOOK "CI" has the API call), so remote work is integrated as
  it arrives. The rule is written into CLAUDE.md, OPERATING_MODEL and the `/next` and `/handoff`
  skills.
- **Consequence:** PR #14 (NT-001) was QA'd and merged this way (6d01d11). Findings of a remote
  review that are not fixed in its PR become backlog items, triaged as usual.
- **Evidence:** [qa/2026-09-28-remote-sessions.md](qa/2026-09-28-remote-sessions.md).

## D-034 The purge rule for indicators with unbounded memory: label overlap, gap kept at 80 (lead, 2026-09-29)
- **Context:** D-032 left the purge rule for indicators whose state reads every earlier bar to the
  lead ("research yourself"). D-005's invariant (no training-label bar is an evaluation input) holds
  literally only with a state reset and a burn-in inside every gap.
- **Decision (rule a+):** the gap between adjacent blocks is max(2 max(H), W + max(H)), W being the
  longest finite window any consumer reads (60 today), so the reference gap stays 80 bars and today's
  anchors are unchanged. An indicator state reads every earlier bar, as it does live, and resets
  (with a masked burn-in) only at the data start and at long gaps. Judgement folds come after every
  fold whose score makes a choice. Every input path must be causal and every normaliser fit on the
  training block or trailing.
- **Why:** no later label can reach a gradient, an epoch choice or a calibrator when the gap covers
  the label increments; earlier labelled bars in a later block's state are its past, available live.
  D-005 taken literally closes no further leak and would cost 12.5% / 43% / 246% / 1,711% of a 7-day
  training block at learned periods of 60 / 240 / 1,440 / 10,080 bars.
- **Consequence:** the plan's stage-4 item "purge rule test and config guard" (`tests/test_purge_rule.py`,
  Config.validate refuses a smaller gap). D-005 stands for the window model.
- **Evidence:** [research/2026-09-29-window-free-plan/](research/2026-09-29-window-free-plan/README.md)
  "The purge rule"; C/FINDINGS.md Q1.

## D-035 Models and effort: Sonnet for implementer, QA and experimenter; the lead escalates (owner, 2026-09-29)
- **Owner:** asked how model and effort use could be optimized "autonomously without my involvement"
  and answered "yes" to the lead's proposal (this session).
- **Decision:** as OPERATING_MODEL "Models and effort": Sonnet 5 by default for implementer, QA and
  experimenter; Opus 5.5 for QA of P0 and statistics or verdict items and for a second repair round;
  Fable 5.1 or Opus 5.5 for the lead, research and adversarial reviews; lighter QA for P2 and P3; no
  duplicate integration suite runs; at most two agents at once; reports under about 800 words. The
  lead chooses per call without asking.
- **Context:** the session of 2026-09-28 / 29 ran seven agents at once and hit the monthly spend limit
  and then the weekly limit, stalling all work for about 21 hours.

## D-036 A cheap tracker agent for task tracking; the other roles keep the strong model (owner, 2026-09-29)
- **Owner (verbatim):** "drop agnt limit requirments and 800-word reports. Let's revisit this. I'd like
  to use weaker models specifically for TASK TRACKING, so that you don't have to use fable 5, for
  example, to poke the running agent, a running process or fix minor issues."
- **Decision:** supersedes D-035's model and limit parts. A `tracker` agent on Haiku
  (`.claude/agents/tracker.md`) waits for CI, processes, suites and agents and makes mechanical fixes
  the lead names; implementer, QA and experimenter set no model (the session's strong model); no cap
  on the number of agents or on report length. D-035's effort rules stay (lighter QA for P2/P3, no
  duplicate integration suite runs, batching). OPERATING_MODEL "Models and task tracking".
- **Lead's reading:** "specifically for task tracking" means the weaker model is not used for
  implementation or QA; the owner may correct this.

## D-037 The window-free plan is approved; NT-047 in window mode first; periods held at the data bound; study budgets (owner, 2026-09-29)
- **Owner:** chose every recommended option of [qa/2026-09-29-window-free-plan.md](qa/2026-09-29-window-free-plan.md).
- **Decision:** the plan [research/2026-09-29-window-free-plan/](research/2026-09-29-window-free-plan/README.md)
  is the path of D-032: stages 1 (benchmark kit) to 7 with their gates; A/B-1 (series engine against
  window engine), A/B-1b (removing the 60-bar clip) and, if the probe finds the model epoch-bound,
  A/B-2 (per-bar model), all judged on per-fold retention of the CRPS edge and paired coverage under
  D-025 with Pocock two looks; net Sharpe reported, not judged. NT-047 is built now in window mode
  against the Indicators registry; its series forms (exponential and leaky) come after A/B-1. A learned
  period that needs more history or pass length than available is projected at the data-derived bound
  (a 2,048-bar burn-in on the bundled file, a pass budget of 4 training blocks), counted and reported.
  GPU ceilings: A/B-1 about 6, A/B-1b about 6, A/B-2 about 5.6, the probe about 1.5 GPU-hours, each
  re-checked from its dev runs.
- **Not in VISION:** VISION's "60-minute input window" wording stays until A/B-1 adopts the series
  engine (D-032).
- **Consequence:** NT-053 done; NT-059 to NT-073; amendments to NT-032, NT-038, NT-041, NT-046, NT-047;
  ROADMAP research track R6.
- **Evidence:** the plan, its REVIEW.md and the Q&A record.

## D-038 The old C: copy is ignored; pushing stays automatic (owner, 2026-09-29)
- **Owner (verbatim):** "1) ignore c copy 2) revoke.push auto" ([qa/2026-09-29-standing-questions.md](qa/2026-09-29-standing-questions.md)).
- **Decision:** the C: copy (C:/Users/Step/Documents/neural_trade and its two worktrees) is left as it is; no
  session deletes it or asks about it (this replaces D-030's "deleted on the owner's go-ahead"). NT-009 is done.
  Pushing `remediation/plan` and `nt-*` without asking stays (D-017's push rule, now owner-confirmed; never
  `master`, never `--force`).
- **Lead's reading:** "revoke.push auto" read as withdrawing the question and keeping automatic pushes; if the
  owner meant the opposite, a new entry records it.

## D-039 The window-free build-up moves after the MVP, into research track R6 (owner, 2026-09-29)
- **Owner (verbatim):** "Yeah move and log the window retirement work past MVP."
- **Decision:** NT-064 (kernel and assembly), NT-065 (INDICATOR_MEMORY switch), NT-066 (purge-rule test),
  NT-067 (Predictor series mode) and NT-068 (per-bar reporting) leave MVP-6's exit and join research track
  R6 with the A/Bs (NT-069 to NT-073). MVP-6's exit is NT-046 to NT-048 (the catalogue in window mode,
  D-037) plus NT-060 and NT-061 (the kit on the GPU and the TF32 decision, which also concern today's
  model). The MVP ships with the window model as the default, as VISION defines it; D-032's commitment
  and D-037's plan stand, only later.
- **Consequence:** ROADMAP MVP-6 and R6; about 2 days off the MVP's critical path (an estimate).

## D-040 One 360-day training run on the long history, set up by the lead, tracked in a notebook (owner, 2026-09-29)
- **Owner:** "launch 1 360 days training sample. Ensure GPU is running at full effectiveness", "use as high batch
  size as possible" and "after the benchmark, work out yourself how to set up the 360-day training correctly and
  launch it yourself, autonomously, preferably through a notebook" ([qa/2026-09-29-long-training.md](qa/2026-09-29-long-training.md)).
- **Decision:** one run trains on a 360-day block of Bitcoin_BTCUSDT.csv (the local 2017-2025 file). The lead chooses the
  layout, batch size, shuffling and learning rate from a measured benchmark (old and new code), shown to the owner
  first, and launches the run itself; its progress is tracked in a generated notebook. The owner's request is the GPU
  approval for this one run.
- **Lead's reading:** the run trains on dev fold -2 (fold -1, the newest ~32 days, stays the untouched test fold, D-020),
  so its result may inform later choices such as the training length. Defaults (the 7-day reference setup, D-022) do
  not change.

## D-041 The micro-scale loop: minutes-long runs drive hypothesis iteration toward predictive power and PnL (owner, 2026-09-29)
- **Owner:** the /goal of 2026-09-29, verbatim in [qa/2026-09-29-long-training.md](qa/2026-09-29-long-training.md)
  Follow-up 2: raise the model's predictive power and the strategy PnL "at micro-scales: hours instead of days",
  using micro-scales for lightning-fast training, inference and hypothesis development.
- **Decision:** hypothesis iteration runs on micro setups: small training blocks on the long file (about 10 days,
  batch 2048: a full train + score cycle in roughly 3 minutes), strategy work on stored predictions (CPU rescore,
  no retraining). Quick sweeps under the existing sweep rules (OPERATING_MODEL); anything claiming "A beats B"
  still goes through D-025. The reference setup and defaults do not change without a recorded decision.
- **Lead's protocol (first iteration):** micro layout on Bitcoin_BTCUSDT.csv: N_FOLDS 2, total 129,600 windows,
  fold -2 = train about 10 days + val/cal about 10 days each + a 30-day dev out-of-sample block; fold -1 (the
  newest 30 days) stays the untouched test fold. Hypotheses H1 (longer horizons: 1-4 h, where the move is
  several times the 26 bps cost) and H2 (fewer, more selective trades of the existing signal) run first.
- **Consequence:** NT-085 (the micro loop and its scenarios).

## D-042 No pinging: the lead waits for completion notices; active polling goes to the Haiku tracker (owner, 2026-09-29)
- **Owner (verbatim):** "why a are you [inging it constanly? i dont think its a good idea. If you kkep doing then
  emply haiku 4.5".
- **Context:** during the micro loop the lead answered every interim "still running" notification and checked
  running agents and runs by hand, on the strong model.
- **Decision:** the lead never polls or checks running agents, runs or suites itself, and never replies to interim
  notifications; it waits for the completion notice. Active polling (CI, an external process) goes to the
  `tracker` agent on Haiku 4.5 (D-036). CLAUDE.md "Project rules" and OPERATING_MODEL "Models and task tracking".

## D-043 Model split: Opus for the lead, P0/P1 QA and research; Sonnet for implementer, experimenter and P2/P3 QA (owner, 2026-09-29)
- **Owner (verbatim):** asked "which model would be optimal to complet this task? sonnet 5 medium effort or opus 5.5
  medium effort", then, after the lead proposed the split below: "Try to optimize the tasks and close them asap".
- **Decision (lead's reading of the second message as approval of the proposal; the owner may correct it):**
  lead (the session), QA of P0/P1 items and research run on Opus 5.5 at medium effort; implementer, experimenter and
  QA of P2/P3 items run on Sonnet 5 at medium effort (the lead passes the model per call); the tracker stays on Haiku
  4.5 (D-036, D-042). Supersedes D-036's "implementer, QA and experimenter keep the strong model" for those roles.

## D-044 Trading costs are 0; no tick order-book data (owner, 2026-09-30)
- **Owner (verbatim):** "1 нет / 2 издержки делай 0 / дай статус по текущим моделям с издержкой 0" (the lead's four
  options after the micro loop's report: 1 tick order-book data - no; 2 lower costs - make them 0).
- **Decision:** backtests and scoring use zero trading costs (fee, half-spread, slippage all 0; the P&L objective's
  and the cost-aware strategies' cost 0). Tick order-book data is not collected. This supersedes VISION "The
  yardstick" and "Principles" on costs (the owner's document; the lead updates VISION's wording in the same change).
- **Consequence:** NT-094 (defaults to zero costs); the zero-cost status of every stored model (rescore, CPU).

## D-045 The maths report's 22 recommendations are implemented by a staged plan (owner, 2026-09-30)
- **Owner:** asked for a plan to implement all recommendations of the maths report ("Напиши план по внедрению всех
  рекоммендаций") and approved the lead's plan.
- **Decision:** the recommendations of [research/2026-09-30-math-report/](research/2026-09-30-math-report/A_losses.md)
  (A_losses.md, B_model_indicators.md; presentations/4_math_report.html) are implemented in five phases: (0) foundations
  on CPU: NT-036, NT-037 (with the D-045 amendment), NT-032, NT-096, NT-074; (1) measure the per-term gradient shares on
  real trainings (NT-098); (2) prune what the measurements condemn (NT-099 soft ECE and vol, NT-100 NLL tail); (3) reweigh
  (NT-101 -> NT-039, then NT-102 clip); (4) rebuild (NT-104 capacity, NT-105 attention; NT-097 -> NT-106 indicators);
  (5) generalise (NT-040/041/042 -> NT-107). Every change that moves numbers is a Config switch with today's default
  (golden run unchanged) until a pre-registered A/B judged by NT-032 adopts it (D-025); the per-step path keeps D-018;
  the physics terms stay (D-003; NT-006 decides them).
- **Gates for the owner:** epoch selection on proper scores (NT-103) changes the rule of D-011; any study above 3
  GPU-hours, including the final 360-day confirmation (about 3.5 GPU-hours, an estimate).
- **Consequence:** NT-096 to NT-107; amendments to NT-037, NT-038, NT-041.

## D-046 Verdicts are inferred over folds: at least 5 judgement folds (lead, 2026-09-30)
- **Context:** D-025's verdict-fold reading (lead's) was "fold -1 x at least 5 seeds today, at least 5 pairs". QA of
  NT-032 simulated that design with the block noise shared by every seed on the fold: the false-'beats' rate was
  0.069 / 0.146 / 0.314 at minimum effects 0.01 / 0.005 / 0, against the nominal 0.05; with 5 folds x 1 seed it was
  0.000 (QA report on nt-032 2aef6ca; scripts D:/nt_qa/nt032_sim.py).
- **Decision:** supersedes the lead's reading in D-025. The fold is the unit of inference: the paired differences are
  averaged over each fold's seeds and the test runs over at least 5 distinct judgement folds that no choice used, named
  in the SPEC before any GPU time. Seeds still reduce the within-fold noise. The long history has 13 usable folds
  (long_360d_stab meta, n_usable_folds 13); a study places its judgement folds after every fold its choices used (D-034).
- **Consequence:** NT-032 (repair round 1), OPERATING_MODEL "Sweeps and pre-registered studies"; every A/B of D-045
  (NT-097, NT-099-NT-107, NT-039) is designed with at least 5 judgement folds.

## D-047 NT-047's default: OHLCV input with all 14 indicator families; the slower step is accepted (owner, 2026-10-01)
- **Owner (verbatim):** "2" (option 2 of question 7: all 14 families on by default, as D-031 says; accept the 1.6x
  slowdown), [qa/2026-10-01-nt047-default.md](qa/2026-10-01-nt047-default.md).
- **Decision:** D-031's default stands: OHLCV input and all 14 families with 3 instances each. The per-step cost
  (0.1735 against 0.1066 s on the GPU, 1.63x) is accepted under D-018. The lead's recommendation (close-only default)
  is declined; the duel showed no directional gain for either input.
- **Consequence:** NT-047 is merged as built (72d3838). The D-045 studies (NT-098 onward) and the golden record use the
  new default; the golden run is re-recorded on the merged head.

## D-048 Tiny first: maths and stability on the 6-hour layout; test-run discipline; pytest-xdist (owner, 2026-10-01)
- **Owner:** "I expect this session and whole testing regarding maths and architecture to take place nearly
  instantly", then approved the lead's three rules and the install: "да, внедряй правила и ставь xdist".
- **Context:** on 2026-09-30 / 10-01 no GPU training of the D-045 plan had run yet; the wall time went to test suites
  run 3-5 times per item (fast 6-9 min, slow 17-38 min, inflated by agents running suites at the same time on one CPU).
- **Decision:** (1) maths, stability and architecture checks (gradient shares, non-finite steps, clipping, loss
  terms, shapes, memory) run first on the 6-hour screen layout (NT-088, seconds per trial); quality verdicts use the
  micro layout with at least 5 judgement folds (D-046); 360-day runs only for final confirmations. (2) Test runs: QA
  runs the tests an item touches plus ONE full suite; no two full suites run at the same time in different
  checkouts; slow tests are profiled and shrunk or moved. (3) pytest-xdist 3.8.0 (with execnet 2.1.2) is installed in
  the nt env (owner-approved env change) and the suites run with `-n 8` (measured: fast suite 1,156 passed in 3 min 26
  s at 8 workers against 7 min 20 s serial; 16 workers 3 min 40 s, bound by six ~30-55 s training tests).
- **Consequence:** OPERATING_MODEL "Tiny first", CLAUDE.md commands, RUNBOOK, the agent files; NT-098 runs on the
  screen and micro layouts; NT-109 (shrink the slowest tests); requirements-ci.txt and CI use xdist.

## D-049 NT-099 may finish its two open cells past the 3-hour cap (owner, 2026-10-03)
- **Owner (verbatim):** "Q-9 - okay." ([qa/2026-10-03-nt099-gpu.md](qa/2026-10-03-nt099-gpu.md)).
- **Context:** `loss_prune_v1` stopped over its stated 3 GPU-hour cap (about 3.2 hours used). Verdict 1 (soft ECE
  off) is provisional because `ece0` fold −39 trained during a 27-second code-tree mix-up. Verdict 2 (soft ECE and
  vol off) has 4 of 5 folds; `ece0_vol0` fold −35 never logged a step. Both gaps were estimated at 30–35 GPU minutes.
- **Decision:** run both. The original suspect cell stays. Its replacement is a new run on the same spec and code,
  scored in place of it for verdict 1. No loss-weight default changes from the provisional verdict.
- **Consequence:** NT-099 (the two cells ran the same day; the verdicts are in `runs/experiments/loss_prune_v1/REPORT.md`).

## D-050 No new data source; the micro loop does not go looking for taker-buy volume (owner, 2026-10-03)
- **Owner (verbatim):** "No new source" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** question 8, asked 2026-09-30. The micro loop had not reached the owner's hit-rate and drawdown
  goal, and the research note said that goal needs a different information source. The recommendation with the
  question was a CPU logistic check of Binance taker-buy volume on 2024-2025, then basis and funding. A new
  source is outside the MVP.
- **Decision:** do not add taker-buy volume, basis, or funding. Close the micro loop on its journal and return
  to the MVP backlog.
- **Consequence:** NT-085.

## D-051 Strategies: raw heads for coherence, served delta for size (owner, 2026-10-03)
- **Owner (verbatim):** "Split raw and served (Recommended)" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** NT-007. Served delta is beta times the raw head. On served deltas, magnitude agreement is true on
  7.2% of test bars against 56.2% on the raw heads, and it drove most of the enhanced_multi_horizon exits. With
  beta 0 the same strategy cannot enter, because entry still requires served d1 > 0.
- **Decision:** `magnitude_coherent` and `direction_aligned` use the raw heads. Take-profit sizing stays on the
  served delta. The enhanced_multi_horizon d1 > 0 entry rule was not in the option, so it stays on the served
  delta. A zero beta still blocks that entry.
- **Consequence:** NT-007 (the decision), NT-115 (the code).

## D-052 NT-006 may spend about 7-10 GPU-hours on the physics re-run (owner, 2026-10-03)
- **Owner (verbatim):** "Approve the re-run (Recommended)" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** the v1 physics grid was scored on the last epoch, before D-011, and its family verdict is
  inconclusive. A re-run under D-025 was estimated at 7-10 GPU-hours on 2026-09-25, over the 3-hour cap that
  pre-registered studies keep unless the owner approves (D-024). That estimate has not been remeasured.
- **Decision:** the re-run is approved. It still needs its own SPEC before any GPU time. This answer does not
  start it.
- **Consequence:** NT-006.

## D-053 Epoch selection may grow a switch; validation loss stays the default (owner, 2026-10-03)
- **Owner (verbatim):** "Add the switch (Recommended)" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** D-011 serves the best validation-loss epoch. NT-103 was not to be picked until the owner
  answered, because that rule is D-011's. Validation loss moves 0.1-0.3 per epoch, far more than the direction
  signal.
- **Decision:** an implementer may add `EPOCH_SELECT_METRIC`. The default stays validation loss, and the golden
  run stays put, until a paired test chooses otherwise. The other registered choice is direction BCE plus CRPS,
  each divided by its epoch-1 value.
- **Consequence:** NT-103.

## D-054 remediation/plan is not merged into master yet (owner, 2026-10-03)
- **Owner (verbatim):** "Not yet (Recommended)" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** NT-008. D-004 leaves the merge into `master` to the owner. `master` still holds the
  pre-remediation code, so the nightly workflow has never run. `nt-099` is not on `remediation/plan`.
- **Decision:** do not merge. `master` stays untouched. NT-008 stays open until a later yes.
- **Consequence:** NT-008.

## D-055 File a P3 item for Predictor.predict GPU latency (owner, 2026-10-03)
- **Owner (verbatim):** "File the P3 item (Recommended)" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** asked 2026-09-29. One single window and one batch, a few GPU-minutes. Inference speed is not a
  yardstick (D-018).
- **Decision:** file the item at P3. Do not run it ahead of P1 work, and do not start it with this entry.
- **Consequence:** NT-116.

## D-056 The repository licence is MIT (owner, 2026-10-03)
- **Owner (verbatim):** "MIT" ([qa/2026-10-03-owner-quiz.md](qa/2026-10-03-owner-quiz.md)).
- **Context:** NT-017. The repository is public and had no LICENSE file. The owner had left the choice open
  (2026-09-28, round 9); D-019 lowered it to P3.
- **Decision:** MIT, copyright 2026 another-world. `LICENSE` is that text. The README points at it.
- **Consequence:** NT-017. QA has not passed the file.

## D-057 NT-099 adopts both loss-prune variants; the default edit is a follow-up (lead, 2026-10-03)
- **Context:** `runs/experiments/loss_prune_v1/SPEC.md`, "What adopting a variant means". Both non-inferiority
  checks passed (margin 0.005) and both h0 and h2 CRPSS guard-rails passed. Ordinary "beats" is inconclusive
  on both, which the SPEC does not treat as a failure. This entry is the lead's reading of that pre-registered
  rule, not a new owner choice.
- **Verdict 1, ece0 vs control.** `runs/loss_prune_v1_ece0_f39_rerun/compares/loss_prune_v1_ece0/result.json`.
  Fold −39 is the re-run `20261003T093120Z-2573116-d0074ed7-ece0__f-39__s0`. Mean h1 CRPSS diff +0.002556,
  95% CI [−0.000997, +0.006109]. The suspect cell `20261001T000824Z-fb840fd-d0074ed7-ece0__f-39__s0` is kept
  and is not in this verdict.
- **Verdict 2, ece0_vol0 vs control.** `runs/compares/loss_prune_v1_ece0_vol0/result.json`. Fold −35 is
  `20261003T091952Z-2573116-063f015e-ece0_vol0__f-35__s0`. Mean h1 CRPSS diff +0.002661, 95% CI
  [−0.002927, +0.008249].
- **Decision:** both variants are adopted. The shipped defaults become `LAMBDA_SOFT_ECE: 0` and
  `LAMBDA_VOL: 0`. This entry does not edit `core/config.py` or `configs/default.yaml`. Both are still 1.0.
- **Consequence:** NT-099 stays in progress until QA passes. NT-117 is the implementer edit of the two defaults.

## D-058 Reconciling the 2026-10-03/04 takeover: vol is the 0.1 floor, the working copy is D:/nt, NT-096 not batched (owner plan approval and lead, 2026-10-06)
- **Context:** the lead's session stalled on 2026-10-01 (spend limit, no handoff). Another session worked on
  `nt-099` from `f7d4a41` on 2026-10-03/04 and did not merge; `remediation/plan` had 59 commits it did not
  see. The project folders were moved from `D:/` into `D:/nt/` (the editable install and the worktree links
  broke). An independent QA audit (Opus, 2026-10-06) checked that session's claims. The owner approved the
  reconciliation plan on 2026-10-06.
- **Vol (refines D-057):** the `ece0_vol0` arm of `loss_prune_v1` trained at an effective `LAMBDA_VOL` of
  0.1: the calibration pass has no gate for vol and its clamp lifts 0 to `CALIB_LAMBDA_MIN` (all five cells'
  `metrics.jsonl`: 0.1; control 1.44-1.60). Verdict 2 stands for 0.1 against about 1.5. The shipped default
  `LAMBDA_VOL: 0` stays: with calibration on (the default path) it reproduces the tested arm. Setting 0.1
  explicitly would not, because calibration rescales a non-zero weight. Without calibration the default is
  a true 0, which is untested. The config text says so; NT-118 adds the gate and the A/B of 0 against 0.1.
  REPORT erratum 2026-10-06.
- **NT-096's switches are not batched with NT-117:** `LOSS_SAFE_STD` and `COHERENCE_MAGNITUDE_ONLY` stay off;
  adopting either needs its own paired test.
- **QA of the takeover items:** NT-099, NT-115 and NT-117 return to in-progress until QA passes on the merged
  head with recorded evidence (the earlier "QA PASS on 91fa363" has no record and ran without the 59 commits).
- **Working copy (amends D-030):** `D:/nt/neural_trade`; worktrees and scratch live under `D:/nt/`. The
  editable install's `.pth` points to `D:\nt\neural_trade\src` (owner-approved env change, 2026-10-06), and
  `git worktree repair` re-linked the 28 worktrees.

## D-059 The slow suite runs once per merge batch, not per item (owner, 2026-10-06)
- **Context:** the owner asked why waiting and token cost grew; full fast + slow suites were run by QA on every
  item and every repair round (about 3.5 + 16 minutes each). Offered options: keep CI to lint plus the fast
  suite, drop nightly, or run the slow suite only before merging large changes. The owner chose the last ("3").
- **Decision:** QA of an item runs its targeted tests plus one fast suite, ruff and, for loss/model/indicator
  changes, `-m stability`. The slow suite runs once before a merge batch that touches training, serving or
  notebooks (the lead integrates several items, then one slow run on the merged head). CI and nightly are
  unchanged; the owner did not choose to drop them.
- **Not changed:** the definition of done's other clauses, the golden-run and notebook rules.

## D-060 QA by risk; test tiers; CI only on the integration branch (owner, 2026-10-06)
- **Context:** the owner asked how effective QA is and noted that equal time for implementer and QA looks
  absurd, and asked for test-run conditions that do not slow development. Evidence: QA caught real defects
  on P1 numbers (NT-104 loss 542,944; NT-037 gradient norm; NT-047 bundles; NT-099 vol arm at 0.1) and spent
  30 minutes on 2026-10-06 finding two stale tests that CI and the lead's own fast run show for free.
- **Decision:** (1) QA by risk, QA does not repeat CI, implementer logs verified instead of rerun, one QA call
  per merge batch, the lead runs the fast suite before each push to `remediation/plan`
  (OPERATING_MODEL "Models and task tracking"). (2) Test tiers 0-3 (OPERATING_MODEL "Test tiers"), with
  `scripts/test_changed.py` for tier 1. (3) CI triggers on pushes to `remediation/plan` and `master` and on
  pull requests, and skips pushes that only change planning docs, `runs/` or `*.md`; nightly is unchanged.
- **Not changed:** the slow-suite rule (D-059), the definition of done's other clauses, the PASS requirement
  for P0/P1 items, pre-registered studies' QA.

## D-061 Models and effort: one pinned standard; lead and plans Opus 5.5 high; research by workflow (owner, 2026-10-06)
- **Owner (2026-10-06):** "on plans and on the lead use Opus 5.5 high. For research, ultracode. Find out from
  the docs and industry experience which scheme of efforts and models is best now; there should be a
  standard." Then: "find a way to apply this scheme to the project. It must be used automatically, always, in
  any work in the project. Use these agents so that we have a control point and you manage them yourself."
- **Evidence:** a 9-agent research workflow (2026-10-06: project rules, BACKLOG/git evidence, Claude Code docs,
  industry practice; three independent schemes; synthesis; adversarial check of the tooling claims). Confirmed
  in the docs: subagent frontmatter takes `model` and `effort` and overrides the session; the Agent tool takes a
  model but no effort; project `.claude/settings.json` takes `model` and `effortLevel` and outranks user
  settings; Opus 5.5 and Sonnet 5.5 default to medium; Haiku 4.5 has no effort setting; changing effort keeps
  the cache on Opus 5.5, changing model does not; ultracode runs workflow agents at the session effort (it is
  not xhigh) and its keyword works only when a human types it. D-043's "effort passed per call" was never
  possible: until now every agent ran at the session's effort.
- **Decision:** OPERATING_MODEL "Models and task tracking" (the table and rules). The lead, plan and research
  rows are the owner's; the other rows are the lead's proposal under the owner's "find the best scheme",
  supersede the model parts of D-035, D-036 and D-043 ("Sonnet 5" becomes Sonnet 5.5), and are to be reviewed
  after 10 items against the recorded agent costs and defects found.
- **Applied in:** `.claude/agents/*.md` (model and effort pinned; new `qa-deep`), `.claude/hooks/agent_guard.py`,
  `.claude/skills/research/`, and `.claude/settings.json` (`model`, `effortLevel`, the hook): the permission
  classifier did not let the lead write that file, so the owner applies that part (STATUS).
- **In force:** from the first session started in `D:/nt/neural_trade` after these files are committed and the
  settings part is applied. A session started in `D:/nt` loads none of the project's `.claude/`.

## D-062 A separate tactical-experiment session: its own worktree, MVP priority on the GPU, exploratory rigour (owner, 2026-10-06)
- **Owner (verbatim):** "У тебя будет отдельная от работы по MVP сессия заточенная на тактические эксперименты с
  нейросетью" [a session separate from the MVP work, for tactical experiments with the network], then four
  answers ([qa/2026-10-06-tactical-session.md](qa/2026-10-06-tactical-session.md)).
- **Decision:** as [TACTICAL.md](TACTICAL.md). Worktree `D:/nt/nt_tactical` on branch `nt-tactical`; it never
  commits to `remediation/plan` or edits the planning docs. The MVP has priority on the GPU (a lock file, a
  waiting flag, tactical launches of at most 30 minutes). Exploratory rigour: screen and micro layouts, one seed,
  no SPEC, about 3 GPU-hours a day without asking, never the test fold, no default changes except through an MVP
  backlog item and D-025. Roles as in the MVP: implementer for code, experimenter for the GPU.
- **Context:** NT-085 stopped the micro loop on 2026-10-03 (D-050). The tactical session resumes hypothesis
  iteration under the same goal (D-041); D-050 (no new data source) still holds.
- **Consequence:** CLAUDE.md (start step 2, project rules), OPERATING_MODEL "Roles", RUNBOOK "GPU rules" (the
  lock applies to the MVP session too), the `/handoff` skill (not used by the tactical session).


## D-063 Tactical session: GPU in parallel with the MVP, no budget, at most 2 minutes per run (owner, 2026-10-06)
- **Owner (verbatim):** "переписываю прошлое правило: используем GPU параллельно с другой сессией. Бюджет -
  некотролируем. правило: обучение на сверхкоротких массивах. Даю 2 минуты максимум на каждый прогон" [I am
  rewriting the previous rule: we use the GPU in parallel with the other session. Budget: uncontrolled. Rule:
  training on ultra-short arrays; 2 minutes at most per run.] ([qa/2026-10-06-tactical-session.md](qa/2026-10-06-tactical-session.md),
  the hill-climb round).
- **Decision:** supersedes D-062's GPU part (MVP priority, the lock file, 30-minute launches) and its budget
  (about 3 GPU-hours a day). The tactical session runs on the GPU in parallel with the MVP session, with no GPU
  budget; every run trains on an ultra-short block (the screen layout) and takes at most 2 minutes wall-clock.
  The rest of D-062 stands.
- **Lead's reading:** the owner's other project on the GPU is still never touched (OPERATING_MODEL "Escalate to
  the owner"). An MVP speed measurement (D-018) taken while tactical trials run is not evidence.
- **Hill-climb set in the same round:** target direction AUC (mean of h0-h2) on 5 climb folds; the winner is
  checked once on 5 other dev folds the loop never saw; never the test fold; levers: anything except the owner's
  fixed decisions (D-001, D-003, D-050).
- **Goal (owner, same round):** "Цель - попытка выйти из стратегической ловушки оптимизацией поиском тактического
  прорыва в расчете нейрокни. Риск менеджмент - отдельный независимый бранч". The tactical session works on the
  network's direction skill only; risk management (drawdown, sizing, stops) is a separate, independent branch of
  work (lead's reading: not started by this entry; TACTICAL.md "Goal").

## D-064 Stability thresholds are pre-registered files: v1 frozen, v2 for NT-051 on the reference profile (lead, 2026-10-07)
- **Context:** NT-038 pre-registers the harness thresholds before its first real run (D-026). qa-deep (2026-10-06) showed the first draft (sha256 3ff83b6e...) unsound against 54 stored runs and two synthetic broken
  runs; it was rewritten ONCE, before any harness run, from stored training runs (not harness runs), and is `configs/stability_thresholds.yaml`, sha256 0b706aa2c9415a2e7c34ee4183b174c055b6ec965b9aaa9646a6f7abd9e7f36e (v1).
  NT-187 added `configs/stability_thresholds_v2.yaml`, sha256 34a122b28861c13622165aed81fdb1e9405eea91fe4823d0a754d070cbade2cb (committed alone, first): n_eff gates on the variance checks, a guard for a degenerate
  constant baseline, the absolute NLL in scale-invariant units.
- **Decision:** v1 never changes. v2 is the file for NT-051 and is used on the REFERENCE profile only: under v2 the tiny profile judges no variance check (n_eff 11/7/5), so a tiny-only result says nothing about the variance
  head. The harness default stays v1 until a SPEC names v2 (`--thresholds v2`; the report carries the sha256 of the file used). The n_eff gates 100 and 30 are extrapolations (every stored healthy run has n_eff >= 135) and
  are labelled so. Any further change is a new frozen file named in a SPEC before GPU time (NT-190: v3 only if the owner wants the tiny profile's variance coverage back).
- **Consequence:** NT-051's SPEC names v2 by sha256, states the expected outcome of `fuzz_jumps` and the expected n_eff per case before any GPU time; NT-190.
- **Evidence:** QA reports of NT-038 (FAIL, then PASS on ce35529) and NT-187 (PASS on fbebfd1), BACKLOG status lines.

## D-065 Engine concurrency and identity: scenario hash in the run id, a duplicate id refused, a sentinel for claim takeover, atomic writes with retry (lead, 2026-10-07)
- **Context:** the control panel, parallel sweeps and TA-rule scenarios put several writers and scenarios on one run store (Windows). Found by QA and CI: two scenarios with one config hash overwrote each other's index row
  (NT-182); two racers took one stale claim (NT-183, CI red on 8bbf8b7); an open notebook's poll made the sweep's `os.replace` fail (NT-185).
- **Decision:** (1) the cell run id is `<stamp>-<sha>-<hash8>-<cellkey>-<6 hex of sha256(scenario name)>`; stored ids are never renamed; the index raises `RunIdCollision` naming both cells when one id comes from two
  different cells (an identical re-sync replaces). (2) A stale claim is taken over only through an exclusive sentinel `<cell>.lock.takeover`, a re-read under it and an `os.replace` (the claim path is never absent). (3) Every
  atomic write in experiments/ and notebook/ goes through `utils/atomic.py` (20 retries, about 3 s) and the panel's readers read once, close and tolerate missing or half-written files. (4) A relative `CSV_PATH` is resolved
  against the project root in the data layer when the cwd lacks it (identity text unchanged, so a sweep started in the CLI resumes in the panel and back without retraining).
- **Consequence:** NT-182, NT-183, NT-185, NT-034; residues in NT-184, NT-188, NT-189 (P3).
- **Evidence:** QA reports (Opus and qa-deep), the stress runs in them; CI runs 37504490746 (red) and 37527638543 (green).

## D-066 The temperature fit at its bound becomes an explicit "no direction signal" state; coding only until the GPU is free; the `timed` layout stays opt-in (owner, 2026-10-08)
- **Owner (verbatim):** "Влить + явное «нет сигнала» (Рекомендуется)"; "Перенести наши worktree/scratch на C:"; "пока работай по кодингу только"; "не важно убери вопрос" ([qa/2026-10-08-quiz-nt124-disk-gpu-timed.md](qa/2026-10-08-quiz-nt124-disk-gpu-timed.md)).
- **Decision:** (1) NT-124 is merged after QA, with an explicit state: when the temperature fit has no interior minimum (a bound is reached) the run records and reports "no usable direction signal" for that horizon, never calls it
  well-calibrated, and the strategies that need P(up) refuse or stay flat instead of trading on a degenerate P(up) (NT-174 decided). (2) The owner approved moving our worktrees and scratch to C:. Lead's reading: C: has 6.4 GB
  free (2026-10-08) and D: 18 GB, so nothing moves while D: keeps at least 10 GB free; scratch (`D:/nt/nt_qa`, renders) moves first if D: falls below 5 GB. (3) Until the owner says otherwise the lead does coding items only:
  no GPU job, no sweep, no GPU measurement (NT-173, NT-051, NT-050, NT-060 rerun, notebook 01 wait). (4) The `timed` layout stays opt-in and `tscv` stays the default; the question is withdrawn (lead's reading of "не важно";
  NT-195 is dropped, and a later owner request reopens it).
- **Consequence:** NT-124 (criterion 7 added), NT-174 (decided), NT-195 (dropped); STATUS "Waiting for the owner" loses questions 1, 2, 7 and NT-195.


## D-067 The trading desk track: a TradingView-like desk as `neural_trade/desk/`, built on stable libraries, planned for Sonnet implementers (owner request 2026-10-15; plan by the lead 2026-10-15/16)
- **Owner (verbatim, 2026-10-15):** "создай трейдинг-систему с интерфейсом которая будет иметь HTML фронт. типа трейдингвью. То есть
  полный мануальный контроль + автоматизации + бектекст + plug-in разработка и применение индикаторов. + полный пайплайн
  разработки нейросетей и индикаотров. сделай подробный план архитектуры на Fable чтобы потом выполниь его простыми моделями";
  then: "Повзволяют ли сущестувующие оконные менеджеры, специальные фреймворки для трейдинга, бекстест платформы и
  платформы визуализации достичь максимальной экономии ресурсов в ращработке. Хочу от тебя такое исследование. Цель -
  создать наше приложение максимально основанным на стабильных фреймворках для простоты модификации, разработки и
  тестирования"; answers to the lead's four questions: research scale "Средний (~1M)", placement "Подпакет внутри
  neural_trade", stack "FastAPI + uvicorn + pydantic v2 + ccxt", trading scope "Binance spot: paper + live с защитой";
  then "pause this session" and "Приготовь документы, планы и прочее для реализации в другой сессии с помощью sonnet 5.5 medium".
- **Decision (owner):** a new track, the trading desk, is added to the project as the subpackage `src/neural_trade/desk/`
  (the top layer; nothing in neural_trade imports it), with Binance spot through ccxt, a paper account by default and live
  trading only behind an explicit arming step with risk limits. It is built to be executed by Sonnet 5.5 medium implementers
  from the plan in [desk/PLAN.md](desk/PLAN.md), its contracts [desk/CONTRACTS.md](desk/CONTRACTS.md) and its task tables
  [desk/TASKS.md](desk/TASKS.md); items NT-215 to NT-283; ROADMAP "Track DESK".
- **Research finding (lead, two read-only workflows, 2026-10-15):** no whole-product trading framework or backtest engine can be
  imported next to TensorFlow 2.10 (Python 3.11+/numpy 2 requirements, or GPL/AGPL/Commons-Clause licences); the stable
  frameworks are at the library layer: NiceGUI 3.17.1 on the FastAPI app (panels in Python, a browser-free test fixture),
  lightweight-charts 5.2.1 and dockview-core 8.5.1 vendored as two JS elements, ccxt 4.5.88, sqlite3 + SQLAlchemy, `ta`
  0.11.0, TensorBoard and optuna-dashboard as viewers. The event-driven engine, the ccxt broker, the plugin contract and the
  Model Lab pages stay custom in every option (about 14-20k lines including tests, estimate).
- **Lead's readings (the owner may correct each):** (1) the plan adopts the research's approach B (NiceGUI on FastAPI) as the
  working assumption; the owner's earlier pick (FastAPI + vanilla JS) is the control and the choice is STATUS question 0;
  (2) the desk's live OHLCV feed is the same Binance source as the training data, not a "new data source" in the D-050 sense;
  (3) the desk's paper and live accounts carry an explicit cost profile (Binance spot taker 10 bps per side recommended) while
  the research yardstick keeps D-044's zero; (4) the desk track sits after MVP-5 in ROADMAP "Order" unless the owner interleaves
  its CPU-only milestones; (5) VISION "Not in the MVP" ("a web application", "exchange APIs") is amended by the owner, not by
  the lead; (6) desk plugins live in `plugins_desk/` so a training run that sets `PLUGINS_DIR: plugins` never executes them.
- **Consequence:** NT-215 to NT-283 (todo); the eight owner questions in STATUS "Waiting for the owner"; DESK-0.3 (the
  environment install after a dry run) waits for questions 0 and 4. The research spend (about 4.3M subagent tokens against the
  owner's "about 1M") is recorded in STATUS.
- **Evidence:** the plan's two-lens verification (2026-10-15, findings applied), the workflow journals of the session of
  2026-10-15 (repository map wf_e3bbb2ba-d15, framework study wf_27eb9e1c-91c, verification wf_5ba0ce96-881).

## D-068 Desk stack B; the desk packages live in a venv that inherits `nt` (owner, 2026-10-27; entry written 2026-11-27)
- **Owner (verbatim):** "venv, nt не трогаем (Рекомендуется)" ("venv, we do not touch nt (Recommended)"),
  [qa/2026-10-27-desk.md](qa/2026-10-27-desk.md).
- **Decision:** as that record: the desk packages are installed into `desk_venv` (created with `--system-site-packages` from the `nt`
  interpreter; now `D:/Разобрать/nt/desk_venv`); `nt` is never modified. Lead's reading: Q0 is answered as stack B (NiceGUI on the
  FastAPI app with two JS elements).
- **Note:** the desk session of 2026-10-27 cited D-068 in BACKLOG and in a commit message but did not write this entry; the MVP lead
  added it from the Q&A record on 2026-11-27.

## D-069 Re-check the networks' accuracy and run experiments for predictive power; the GPU is allowed for this work (owner, 2026-11-27)
- **Owner (verbatim):** "Перепроверь точности сетей проекта. проведи эксперименты и приведи догадки по повышению предсказательной
  силы. Работай автономно, оставляю тебя на ночь." [Re-check the accuracy of the project's networks. Run experiments and give
  hypotheses on raising predictive power. Work autonomously; I am leaving you for the night.]
- **Decision:** the lead re-checks the accuracy numbers the project reports for its networks, runs experiments and delivers ranked
  hypotheses with their evidence (`runs/experiments/acc_recheck_v1/`).
- **Lead's readings (the owner may correct each):** (1) "run experiments" is the owner's "otherwise" of D-066 (3): GPU jobs are
  allowed for this work. The GPU rules (RUNBOOK), the 3-GPU-hour cap per study and the one-night cap (about 12 GPU-hours in total)
  still apply, and the budget is stated in STATUS before the first launch; D-066 (3) holds for everything else. (2) The Binance
  BTC/USDT 1-minute bars downloaded for the tactical forward test (`nt_fwd_data/`, 2025-10-01..2026-10-12, owner exception of
  2026-10-13) may be used to re-measure the networks: VISION names that market for the reference setup and the repo's own 30-day file
  comes from it, so they are not a new data source under D-050. No default changes from them without a backlog item and a paired
  test (D-025). (3) The working copy is now `D:/Разобрать/nt/neural_trade` (the owner moved `D:/nt`; observed 2026-11-27). The
  editable install still points at `D:\nt\neural_trade\src`, so every command sets `PYTHONPATH` to the checkout's `src` until the
  owner approves re-pointing it (STATUS).
- **Consequence:** the study's SPEC and REPORT; backlog items from its findings.

## D-070 Verdicts between network arms use at least 3 seeds per judgement fold or at least 15 folds (lead, 2026-11-28)
- **Context:** D-046 made the fold the unit of inference with at least 5 judgement folds and allowed one seed per fold.
  acc_recheck_v1 part S measured the seed noise of today's default network on capacity_v1's folds: within-fold seed
  sd of h1 AUC 0.025, as large as the fold-to-fold sd (0.023); the MVP's headline 0.535 is the best of three seeds
  (3-seed mean 0.523), and a 1-seed 5-fold mean has a t half-width of 0.028. Much of the seed noise comes from the
  random, untrained direction skip (NT-307), which seeds draw differently.
- **Decision:** extends D-046. A verdict between arms of the network (anything judged on its outputs) uses at least 3
  seeds per judgement fold, paired on the per-fold seed mean, or at least 15 judgement folds with one seed; the SPEC
  states the expected power from the measured seed noise. Price-only baselines and CPU rescoring need no seeds.
  Studies already registered (acc_recheck_v1 H1/H2, 1 seed x 9 folds) keep their design and state their power.
- **Consequence:** OPERATING_MODEL "Sweeps and pre-registered studies" (Seeds per fold), `.claude/agents/experimenter.md`;
  NT-314 done by this entry; GPU estimates of later studies triple unless they use more folds.
- **Evidence:** runs/experiments/acc_recheck_v1/REPORT_seeds.txt, summary_seeds.json.
- **Note (2026-11-28, qa-deep):** the context's "much of the seed noise comes from the random skip" is not supported: two
  runs of the same code, seed and fold differ by up to 0.035 AUC because the attention model's cuDNN GRU trains
  non-deterministically by default (`DETERMINISTIC_GRU` off, NT-074). The measured noise is seed plus run-to-run noise;
  the rule stands, and a deterministic mode would not remove the seed part (NT-312).
- **Note (2026-12-23, the lead): today's network is far less noisy.** On Binance the spread of h1 AUC between seeds is
  0.0036 [0.0027, 0.0053] for today's default; for the network before D-073 it was 0.0112 [0.0078, 0.0197]. The spread
  between blocks is 0.0168. The rule stands. A SPEC that judges today's network takes its power from these numbers or
  from its own first cells, not from the 0.025 above. Evidence: `runs/experiments/ensemble_s1/REPORT.md`; the lead's own
  recomputation, `runs/impl_logs/night-1223/checks/ensemble_check.txt`.

## D-071 The tactical session's owner decisions of 2026-10-11/13, recorded late (owner; entry by the lead, 2026-11-28)
- **Context:** the tactical journal (branch `nt-tactical`: `docs/TACTICAL.md`, `runs/tactical/LOG.md` "For the MVP lead")
  asked the MVP lead to record these owner decisions; no MVP session did until now.
- **Decision (owner, as quoted there):** (1) the tactical session may study any target, not only direction ("разрешаю
  брать любые цели"; widens D-063's goal); (2) long GPU studies run in a reduced form with the precision loss stated
  instead of being skipped ("сократи за счёт потерь точности"); (3) every tactical result that read bars after
  2025-07-20 is recomputed with that cutoff ("пересчитать"); (4) Binance BTC/USDT 1-minute bars after 2025-09-29 are
  downloaded into a separate file for the H62 forward test, the main file unchanged ("Делай"; an exception to D-050);
  (5) hill-climb v2: a lockbox of past months, objective Calmar / return at 2 bps round trip, 1-hour scale.
- **Consequence:** the forward file `nt_fwd_data/` exists under (4); D-069 (2) reads its use for re-measuring the
  networks as within the reference setup. No MVP default changes.

## D-072 The night of 2026-12-01/02: the computer for tests under the new scheme (owner, 2026-12-01)
- **Owner (verbatim):** "Отдаю тебе на ночь компьютер для тестов по новой схеме. До 7 утра." [I am giving you the
  computer for the night for tests under the new scheme. Until 7 am.] ([qa record](qa/2026-12-01-strategy.md))
- **Context:** the strategic session proposed a funnel (STATUS question C) and a gated architecture path (question
  D). NT-307 (1)-(3) was merged; its study (4) needed a GPU budget over the 3-hour cap (question E).
- **Lead's readings (the owner may correct each):**
  1. "The new scheme" is the funnel of question C, option (a): CPU screens; a short 1-seed GPU screen that passes only
     effects above the measured noise; a 3-seed confirmation of finalists on untouched folds, with the tries counted;
     then a lockbox. Question C is answered (a), and OPERATING_MODEL "Sweeps and pre-registered studies" gets the
     funnel rule.
  2. The GPU is the lead's from 2026-12-01 21:00 to 2026-12-02 07:00. The RUNBOOK GPU rules hold: one GPU job at a
     time, and the owner's other project is never touched. This grant covers tonight's confirmation beyond the
     3-hour cap, which answers question E. The total is stated in STATUS before the first launch.
  3. Question D stays open. Tonight's tests take its first steps (hygiene, screens), which are common to its options
     (a) and (b).
- **Consequence:** `runs/experiments/funnel_night_v1/` (the SPEC before any GPU time); OPERATING_MODEL "The funnel for
  exploratory work".

## D-073 The hygiene bundle, as confirmed, becomes the default network; the default edit is NT-323 (lead, 2026-12-02)
- **Context:** funnel_night_v1 (D-072), stage 3: 5 never-scored Binance folds × 3 seeds, judged by the NT-032 rule
  with Holm ([REPORT](../runs/experiments/funnel_night_v1/REPORT.md), [rejudge_nt032.txt](../runs/experiments/funnel_night_v1/rejudge_nt032.txt);
  qa-deep PASS).
  - Size (h1 Spearman of sigma with |move|): +0.0554, 97.5% [+0.0252, +0.0857], against a minimum effect of +0.020.
    **Confirmed.**
  - Direction (mean AUC h0-h2): +0.0197 [+0.0078, +0.0317], against +0.010. **Inconclusive**, though better on 5 of 5
    folds.
  - Guard-rail CRPSS h1: improved, +0.0177 [+0.0094, +0.0260].
  - Speed (D-018): on a quiet machine both arms train at about 0.428 s/step. Hygiene / control is 1.0009 on the
    medians of the 9 fastest of 24 cells per arm (`speed_cells.txt`). The cells were not interleaved (NT-324).
  - Exploratory attribution, one seed on set A: `VARIANCE_CONTEXT` carries about half of the size gain.
    `TRUNK_INPUT_NORM` and `LAMBDA_EXTENDED_TREND: 0` are not shown needed. The direction gain comes with the skip
    fixes.
- **Decision (lead's):** the bundle as stage 3 confirmed it becomes the shipped default. The six values:
  - `DIRECTION_SKIP_INIT: logistic`;
  - `DIRECTION_SKIP_STANDARDIZE: true`;
  - `DIRECTION_DEEP_ZERO_INIT: true`;
  - `VARIANCE_CONTEXT: true`;
  - `TRUNK_INPUT_NORM: standardize`;
  - `LAMBDA_EXTENDED_TREND: 0`.
- **The whole bundle.** It is adopted as confirmed, not cut to the parts the attribution calls needed. A smaller bundle
  would be a choice made on set A and would need its own confirmation (SPEC_attribution).
- **No edit here.** This entry does not edit `core/config.py` or `configs/default.yaml`; NT-323 does. Precedent: D-057
  and NT-117.
- **Why the lead decides this:**
  - These are model defaults, not trading behaviour or what a signal means (OPERATING_MODEL "Escalate to the owner").
  - Hygiene is the first step of both options (a) and (b) of question D (D-072 reading 3).
  - **The owner may revoke it.** A revocation before NT-323 merges leaves the defaults unchanged.
- **Not claimed:**
  - The network with hygiene is level with the price-only baselines on the same bars, not above them. So this does
    not answer question D.
  - Direction is not confirmed at +0.010.
  - The confirmation ran on the Binance timed layout. The reference setup's notebooks first see the bundle in NT-323.
- **Consequence:**
  - NT-323: the default edit, the golden re-record, the notebooks, the D-018 re-measure.
  - NT-307: done.
  - NT-311: answered. The prior moves the price heads (−0.15 Spearman with the past move) but no metric.
  - Resuming a finished scenario whose `control` arm is `{}` after NT-323: its old control cells no longer match the
    resume identity (NT-083) and are retrained. Old hygiene cells match the new defaults.
- **Evidence:** the REPORT and its files; qa-deep report `D:/Разобрать/nt/nt_qa/funnel_night_v1/`.

## D-074 Training mathematics: errors made impossible or loud, before and during training (owner, 2026-12-02)
- **Owner (verbatim):**
  - "нужна систематика, которая не даст выбрать неправильный learning rate, игнорировать гиперпараметры и прочее";
  - after the lead's proposal: "это звучит превосходно … не все можно проверить архитектурно и не стоит пытаться. Если
    мы установим харнесс и/или систему автоматических проверок во время обучения, то сможем сделать его чувствительным
    к ошибкам".
  - On the owner's lost real-time training panel: "я даже без полных прогонов и долгих проверок мог практически сразу
    обнаруживать аномалии в обучении … итерации сокращались до минут."
  - The full record is [qa/2026-12-02-training-safety.md](qa/2026-12-02-training-safety.md).
- **Context:** the project's training errors have mostly been silent; the qa record lists them with the check that
  would have caught each. Other evidence:
  - The first independent QA found a defect in 26 of 95 items with a QA verdict
    (`docs/presentation/architecture_paths/data/qa_fail_rate.json`).
  - LR 1e-3, the indicator ×5 and GRAD_CLIP_NORM 20 have no recorded choice.
  - Every A/B so far shared one LR across its arms.
  - WEIGHT_DECAY has no effect under the default optimizer.
  - The config guard's failing-regions file is empty.
- **Decision (owner: the direction):**
  1. **Before training:** a contract of automatic checks blocks the run:
     - the effective config equals the requested one;
     - every tunable knob has an effect;
     - every loss term's value and units at initialisation;
     - a gradient census;
     - a one-batch overfit.
  2. **During training:**
     - automatic detectors watch every logged signal;
     - hard alarms stop the run, soft alarms are recorded with it;
     - a live training panel in Jupyter, in the spirit of the owner's lost panel, shows the run and its alarms.
  3. **The learning rate by measurement:** an LR range test, and in an A/B each arm gets its own LR.
  4. **Numbers on owner pages and in reports** come from the config, the code and the run files at build time. They
     are never typed by hand.
- **Lead's readings (the owner may correct each):**
  1. The three recommendations of round 1 are accepted:
     - the LR is chosen per arm before an A/B verdict;
     - the contract blocks on its configuration and maths checks and only warns on the LR until its thresholds are
       calibrated;
     - the spec is written now, and NT-323 proceeds in parallel.
  2. "Не всё можно проверить архитектурно" means the contract stays limited to cheap checks before training, and the
     dynamic part is the detectors.
  3. Thresholds are pre-registered files calibrated on stored runs, as D-064 did for stability.
  4. Every check and every detector must be shown to fire on an injected defect.
  5. The panel lives in Jupyter (VISION: notebooks are the living interface). It builds on what survives of the
     owner's panel: `visualization/plotly_training.py` and notebook 01.
- **Consequence:**
  - NT-325 and NT-326: the contract.
  - NT-327: the detectors.
  - NT-328: the panel.
  - NT-329: the LR by measurement.
  - CLAUDE.md "Reports for the owner" gains the rule of point 4.

## D-075 A documentation hub: one HTML page and three shared documents, updated after every session (owner, 2026-12-02)
- **Owner (verbatim, key parts):** "наши HTML'ки сейчас разрозненны. Давай сдедаем на их основе пункт управления
  документацией для проекта. Формат: 1 HTML общий документ со всеми нижними пунктами + отдельный документ (тип на твое
  усмотрение) для каждого пункта в лучшем для него формате"; the three items: "План и история", "Стек", "Холст"
  ("1) и 3) ведутся мной и тобой вместе, 2) - только тобой"); the style: "упрощённый технический русский язык (УТР)",
  usable "и для СТО, и для нетехнического CEO"; not shown: "детальную реализацию и spec", "числа в описаниях кроме
  крайне необходимых", "устаревшие и забытые задачи, заброшенные задачи из планов"; "Документ должен быть автоматически
  обновляем по результатам завершения сессии. Разщрешаю обновлять ссылку без моего разрешения."
- **Decision (owner):** the hub and its three documents exist and are updated at the end of every session; the lead
  republishes them to the same links without asking. This is the owner's permission for these four Artifacts only.
- **Lead's readings (the owner may correct each):**
  1. Formats: the plan is a Sheet (a table both edit), the stack a Doc (the lead writes, with a diagram), the canvas a
     Whiteboard (screenshots, sketches, comments). The hub is an HTML page in the owner's report look (page 5).
  2. "Numbers only where crucial" applies to the plan and to the hub's descriptions; the stack part may show numbers
     ("тут разрешаю цифры"). The build fails on a digit in a plan text and on a stack number not found in its source
     (D-074).
  3. A feature's status follows its backlog items, so the hub cannot drift from BACKLOG; dropped items never show.
  4. The owner's edits to the shared Sheet and board win: the session-end routine merges them before it pushes
     (`docs/hub/scripts/sheet_sync.py` refuses to push over an unmerged edit).
- **Consequence:** `docs/hub/` (README, content, build, scripts); the `/handoff` skill step 6; OPERATING_MODEL
  "Session protocol"; CLAUDE.md "Where things live" and "Project rules". Links: docs/hub/README.md.

## D-076 The night of 2026-12-02/03: backlog work until morning, the volume at the lead's discretion (owner, 2026-12-02)
- **Owner (verbatim, 22:15):** "Проведи работу до утра обьъемом на твое усмотрение." then "хочу чтобы ты взял задач до
  утра" [Do work until the morning, the volume at your discretion. / I want you to take on tasks until the morning.]
- **Decision (owner):** the lead works through the backlog during the night and chooses how much to take.
- **Lead's readings (the owner may correct each):**
  1. "Until morning" means until 07:00, as on the night of D-072.
  2. "The volume at your discretion" covers the GPU jobs that tonight's backlog items need. This is D-066 (3)'s
     "otherwise", as D-069 read it for the accuracy work. The standing limits hold: one GPU job at a time, the RUNBOOK
     GPU rules, at most 3 GPU-hours per item, and the owner's other project is never touched. Tonight's GPU jobs:
     NT-336's bisection and the lead's notebook routine.
  3. The implementer, experimenter and QA slots run in parallel on disjoint files (OPERATING_MODEL). The pick order is
     STATUS "Next".
- **Consequence:** STATUS "Done this session" and its agent ledger; the handoff at the end of the night.

## D-077 Maths on Opus max; Sonnet only as a watcher; stale items off-plan; the owner's questions on a hub tab (owner, 2026-12-03)
- **Owner (verbatim):** "Я думаю, что можно принять несколько решений. * Математика - Опус макс * Соннет можем позволить
  себе только как вотчер прогонов и малых ошибок. * Да, давай переведем учетные задачи в todo вне плана, чтобы сейчас
  заняться другим. * Вопросы давай сделаем отдельной вкладкой хаба * Хаб - обсудим после"
  ([qa record](qa/2026-12-03-organisation.md), with the lead's review it answers).
- **Context:** the lead's review of the session (2026-11-27 to 2026-12-03).
  - QA failed 6 of 14 items on their first round. That is 43%, against 26 of 95 items before
    (`docs/presentation/architecture_paths/data/qa_fail_rate.json`).
  - All five settings and training-safety items failed their first round, each on a real defect: NT-323 and NT-325 to
    NT-328.
  - NT-325 failed twice with a Sonnet implementer and passed after an Opus round: about 1.42M agent tokens for one item
    (STATUS agent ledger).
  - Nine backlog items had stayed in-progress since 2026-10-01 to 2026-10-07.
  - 10 of the 15 open owner questions were older than three weeks.
- **Decision (owner):**
  1. Maths work runs on Opus 5.5 at max effort.
  2. Sonnet runs only as a watcher of runs and for small fixes.
  3. The stale in-progress items go back to todo, outside the plan.
  4. The questions waiting for the owner get their own tab in the hub.
  5. The rest of the hub is discussed later.
- **Lead's readings (the owner may correct each):**
  1. **A maths item:** its code or its analysis touches a loss term, gradients, the training step or the optimiser, a
     metric or statistics (the comparator, verdicts, noise bands, a SPEC's power, thresholds from run statistics),
     indicator maths or calibration. Who does the maths work:
     - two new roles, `implementer-maths` and `experimenter-maths` (Opus 5.5 max), do the work itself;
     - a research question about maths runs its verify stage at max;
     - QA of a maths item stays `qa-deep` (Opus 5.5 high). QA was not the weak link: it caught all six first-round
       failures;
     - the lead stays at Opus 5.5 high (D-061).
  2. **The other roles leave Sonnet:**
     - the implementer and the experimenter run on Opus 5.5 medium, the model's default effort;
     - QA of non-mechanical P2/P3 items goes to `qa` (Opus 5.5 medium);
     - the tracker stays on Haiku 4.5 (D-036, D-042), and the lead may run it with the per-call model `sonnet` when a
       watch includes small fixes;
     - `.claude/hooks/agent_guard.py` denies `sonnet` on every other role.
  3. **The nine items:** "учетные задачи" are the nine items listed as in-progress since early October: NT-017, NT-060,
     NT-085, NT-097, NT-100, NT-105, NT-106, NT-118 and NT-173. Their status is `todo` with the mark `off-plan`. The
     pick order skips them until the owner names one or a re-plan removes the mark (OPERATING_MODEL "Picking the next
     item").
  4. **The questions tab:**
     - it shows every open question, both live (it blocks current work) and parked (it waits for a paused track or runs
       on a default);
     - each question comes with its options and the lead's recommendation, in simplified technical Russian;
     - STATUS "Waiting for the owner" stays the source, and the hub build fails when the two list different questions;
     - the owner answers in the chat.
  5. **Cost:** not measured. The agent ledger keeps the tokens per item, so the owner can compare later items with
     the night of D-076.
- **Not answered:** the lead's third proposal (after NT-326 and NT-329, turn the implementer slot to predictive power,
  which needs question D). STATUS "Next" is unchanged.
- **Supersedes:** D-061's implementer, experimenter and P2/P3-QA rows (the lead's proposal there) and its escalation
  ladder. D-036 and D-042 (the Haiku tracker) stand.
- **Consequence:**
  - OPERATING_MODEL "Models and task tracking" and "Picking the next item"; CLAUDE.md;
  - `.claude/agents/` (`implementer-maths.md`, `experimenter-maths.md`; Opus in `implementer.md` and
    `experimenter.md`), `.claude/hooks/agent_guard.py`, the `/next` and `/research` skills;
  - BACKLOG (the nine items), STATUS "Waiting for the owner", and the hub's «Вопросы» tab (`docs/hub/`).

## D-078 Owner pages put graphics first, and a text budget checks every section (owner, 2026-12-03)
- **Owner (verbatim):** «Моя критика: Очень мало визуализаций и графики. Перегруз текстом.» The critique was of round 5
  of the hub vision board and its concept ([qa record](qa/2026-12-03-hub-vision.md), "Follow-ups").
- **Context:**
  - The owner's report format (2026-12-01) already asked for "as many visuals and as little text as possible", but no
    page was checked against it.
  - The round-5 concept had 3,029 visible words on 10 screens and one picture. The reviewer's rubric had no criterion
    for text load, so it graded those screens 3.79.
- **Decision (owner):** the owner's pages lead with graphics and carry little text.
- **Lead's readings (the owner may correct each):**
  1. The rule is checked by `docs/presentation/text_budget.py`, which measures each section in a headless browser and
     fails the build on a breach:
     - visible words of prose;
     - charts of at least 120 x 80 px;
     - the share of the section's area under charts;
     - any chart label of more than 8 words.
  2. The budgets were fixed before the reworked pages were drawn, from page 5 (4 to 13 charts on each analytical tab, a
     visual share of 0.23 to 0.55):
     - a concept screen: at most 150 words, at least 2 charts, a visual share of at least 0.35;
     - a board chapter: at most 250 words, at least 1 chart, a visual share of at least 0.30.
  3. Descriptions go into tips that open on hover, keyboard focus and tap. Every value stays labelled on its chart, so a
     tip never gates a number (the dataviz method).
  4. The critique answers question I with option (b). The reworked board waits for the owner's G0 answer.
- **Consequence:**
  - `docs/presentation/text_budget.py`;
  - the hub vision's round 6: the chart kit `viz.js`, the concept and the board, and a check in `shots.py`;
  - CLAUDE.md "Reports for the owner".
- **Evidence:** round 6 measured
  - the concept: 3,029 → 579 words and 1 → 31 charts; every screen within budget;
  - the board: about 2,960 → 726 words; every chapter within budget.

## D-079 G0 approved: the hub redesign runs P0 and P1; roles get holders, and an agent may hold a person's role (owner, 2026-12-03)
- **Owner (verbatim):** «Запускай. также сделай возможность замены людей на ролях на агентов. Работай автономно до
  выполнения» ([qa record](qa/2026-12-03-hub-vision.md), "The G0 answer").
- **Decision (owner):**
  1. G0 of the hub vision board is approved.
  2. The ability to replace people in roles with agents is built.
  3. The work runs autonomously until it is done.
- **Lead's readings (the owner may correct each):**
  1. **The scope of the approval.** One «да» covers P0 (the data foundation) and P1 (the desk and the relays), as the
     board states. G2 is the next owner decision. The board's decisions 2-8 take their defaults (the qa record).
  2. **Roles have holders.** One registry names each role's holder kind and holder (`docs/hub/roles.json`, NT-349). The
     agents' model and effort come from their files; the build fails on drift.
  3. **The newcomer's role** can be held by a fresh-context newcomer agent (`.claude/agents/newcomer.md`). Its walk of
     the onboarding path is a test of the hub and the docs.
  4. **The owner's role** can be held, within limits, by an owner's delegate (`.claude/agents/owner-delegate.md`). It
     acts within the owner's tolerances (PRINCE2 management by exception). Accountability stays with the owner.
     - The delegate never answers a question it wrote; the lead writes the questions.
     - Every decision is logged, reversible, and shown on the owner's desk.
     - The never-list: GPU time over a limit, publishing outside the repository, deleting runs or data, `master`, history,
       the `nt` environment, a cost or a choice that a recorded owner decision reserves, the direction (VISION), and the
       delegation itself.
     - Its level is question J; until J is answered the level is "off".
  5. **«Автономно до выполнения»:** D-017 for P0 and P1, then the backlog.
- **Consequence:** NT-349 (P0: the data model, schemas, tolerances, roles registry), NT-350 (P1: the new hub page),
  NT-351 (the delegate and the newcomer agent); ROADMAP "Track HUB"; OPERATING_MODEL "Role holders and delegation";
  `.claude/hooks/agent_guard.py` (the two new roles).
- **Note (2026-12-03 night, the lead, from QA of NT-351):**
  - Reading 3's newcomer runs as the built-in `Explore` agent with the prompt `docs/hub/newcomer_test.md`. A built-in
    starts without the project's instructions, which a newcomer test needs, so `.claude/agents/newcomer.md` was not
    written.
  - Only `owner-delegate` is a new role in the hook.

## D-080 The night of 2026-12-03/04: the whole computer until 09:00, tasks by priority (owner, 2026-12-03)
- **Owner (verbatim, 20:09):** «оставляю эту сессию на ночь. полностью займи компьютер и ресурсы до 9 утра. работай над
  задачами автономно в порядке приоритета»
- **Decision (owner):** the lead works autonomously through the night until 09:00, uses the computer fully, and takes
  tasks in priority order.
- **Lead's readings (the owner may correct each):**
  1. **The order is OPERATING_MODEL "Picking the next item":**
     - first the items the owner named this session: Track HUB (NT-349, NT-350, NT-351);
     - then STATUS "Next": NT-326's repair, NT-329, the monitor follow-ups;
     - the experimenter slot: NT-333;
     - the lead: NT-336's code read.
     Two implementers and one experimenter may run in parallel on disjoint files.
  2. **"Fully" means every slot works and the GPU runs the backlog's GPU items.** As in D-076, the standing limits hold:
     - one GPU job at a time, under the RUNBOOK GPU rules;
     - at most 3 GPU-hours per item;
     - never two full suites at once (D-048);
     - the owner's other project is never touched.
  3. **The grant does not answer question G.** NT-336 needs a quiet machine, and tonight the machine is busy by the
     owner's wish. NT-336's extra GPU time therefore waits for G.
  4. The night ends with the handoff: STATUS, the hub rebuilt and republished, commit, push, CI.
- **Consequence:** STATUS (the night's plan and GPU budget, stated before the first launch); the agent ledger of the night.

## D-081 Monitor thresholds v2 become the trainer's default, through a Config field (lead, 2026-12-03)
- **Context:** NT-333's study `runs/experiments/monitor_v2/`:
  - the SPEC 36ec1f48 came before any GPU time; v2 is 7a6a8a85, sha256 325fb159...;
  - qa-deep PASS on criteria 2 and 3, all numbers recomputed.
- **What v2 changes:**
  - v2 calibrates the step and output-statistics detectors on 18 healthy cells of the default network, using real
    10-batch windows. v1 had them from older stored runs and tiny CPU runs.
  - No hard threshold changes.
  - Out of sample, v2 fires on the same runs as v1 (3 of 42).
  - `loss_spike` becomes more sensitive (15.01 to 9.949). Healthy windows reach at most 0.995 in the cells and 1.116 on
    notebook 01's reference run, so it keeps about 9x headroom.
- **Decision (lead's):**
  - v2 becomes the trainer's default thresholds file, through a Config field `MONITOR_THRESHOLDS` beside
    `MONITOR_MODE`.
  - Stored runs keep v1 through `STORED_CONFIG_FILL` (NT-323's rule). v1 stays frozen.
  - The edit is NT-333's implementer part (criterion 5); this entry changes no code.
- **Not claimed:**
  - `grad_share_*` are structural in both files; NT-356 calibrates them after NT-354.
  - The overfitting detectors have no measured sensitivity on the default network (NT-357).
- **Why the lead decides this:**
  - These are training-safety defaults, not trading behaviour.
  - D-064 and D-074 reading 3 already make thresholds pre-registered files calibrated on runs.
  - **The owner may revoke it**; a revocation before the edit merges leaves v1 as the default.
- **Evidence:** the REPORT with its erratum; the qa-deep report `D:/Разобрать/nt/nt_qa/nt333/`.

## D-082 Verdict studies run with `DETERMINISTIC_GRU`; D-025's note on the deterministic mode corrected (lead, 2026-12-04)
- **Context:** NT-312 points 1 and 2 (`runs/experiments/nt312_determinism/REPORT.md`; one default-network cell, three
  runs per mode, interleaved).
  - With `DETERMINISTIC_GRU: true`, the three processes are bit-identical: every loss, every score and the served
    weights' hash.
  - The default mode diverges from the first gradient evaluation (the cuDNN-fused GRU). The divergence is small at
    an early served epoch (AUC range at most 0.0008) and grows with training (val_loss 0.2 apart by epoch 6).
    acc_recheck_v1 saw run-to-run AUC gaps of 0.035 on setups served later.
  - The cost is about +34% per step (+20% to +48%). This is indicative only: the CPU was loaded.
  - In TF 2.10, `TF_DETERMINISTIC_OPS=1`, which `import neural_trade` sets, already enables op determinism, so
    `seed_everything(seed, deterministic=True)` adds nothing.
- **Decision (lead's, applying D-025: "a deterministic TF mode is opt-in for comparison studies, after a measured
  speed test"):**
  1. A verdict study sets `DETERMINISTIC_GRU: true` in every arm. A verdict study is a stage-3 confirmation or a
     pre-registered A/B judged by the paired comparator. This way a re-run reproduces its cells, and run-to-run noise
     does not enter the paired differences.
  2. Screens, sweeps, stage-1 and stage-2 work and the shipped default stay on the fast cuDNN path.
  3. The study's SPEC states the mode's GPU cost from its own pilot on a quiet machine. If that cost is more than +50%
     per step, the lead revisits this entry before the study runs.
  4. D-070 stands: seeds still differ, and 3 seeds per fold carry the seed noise.
- **Correction of D-025's note.** The note read: "The mode is `seed_everything(seed, deterministic=True)`, not the
  `TF_DETERMINISTIC_OPS=1` that every run already sets". In TF 2.10 the two are the same. The nondeterminism left is the
  cuDNN GRU, and `DETERMINISTIC_GRU` removes it.
- **Why the lead decides this:**
  - It applies the owner's D-025, and the default is unchanged (D-018).
  - **The owner may revoke it.**
- **Consequence:** NT-312 point 3 is done by this entry; point 4, the wider golden record, stays open.
  OPERATING_MODEL "Sweeps and pre-registered studies" and `.claude/agents/experimenter-maths.md` gain a line.
- **Note (2026-12-23, the lead; the revisit that point 3 asks for).** The pilot of `other_years_s3` took 55% more time
  per step in the reproducible mode (1.28 s against 0.74 to 0.93 s, on a machine that was not quiet and is in its slow
  regime).
  - **A study with one training per fold may use the fast mode** when every number it compares comes from that one training
    (several readouts of the same network) or from formulas without randomness. Point 1 keeps the noise between two
    separate trainings out of a difference, and such a study has none. Its SPEC says so before its cells run, and its
    evidence is the stored predictions, because a cell trained again will not repeat bit for bit.
  - Point 1 stands for every study whose arms are trained separately, whatever the mode costs; its SPEC states the cost.
  - The second session chose the fast mode before any score was read (`other_years_s3/SPEC.md`, "Cost"); the lead agrees.

## D-083 Monitor thresholds v2 stay the trainer's default; v3 and v4 stay opt-in (lead, 2026-12-04)
- **Context:** NT-370's study `runs/experiments/monitor_oos_v1/` (SPEC e493d6db first and alone; qa-deep PASS on
  268e4304, every number recomputed with QA's own code, `D:/Разобрать/nt/nt_qa/nt370/`). On 21 healthy held-out cells
  that no calibration used:
  - **Binance timed layout, 15 cells:** every detector fires on 0 of 15 under v2, v3 and v4.
  - **Reference layout, 6 cells:**
    - v3's per-layout overfitting bounds (NT-357), which v4 carries, fire on 4 of 6 (`gap_growth`) and 2 of 6
      (`val_far_below_baseline`): over the 5% budget (one-sided binomial p 0.00009 and 0.033);
    - every one of those alarms falls in the early-stopping patience epochs, whose weights are never served (D-011);
    - v2 fires once.
  - **v4** (`configs/monitor_thresholds_v4.yaml`, frozen alone in f5d8053f) is v3 with the Binance timed overfitting
    values set by the study's rule R_W: 2.331 and 0.6737.
- **Decision (lead's, by the SPEC's pre-registered rule):**
  1. v2 stays the trainer's default (D-081). v3 does not become the default, and neither does v4.
  2. v3 stays opt-in by name, for an overfitting check with early stopping off, as in NT-357.
  3. v4 loads by path only and is not registered by name. The next thresholds file is v5 (NT-356).
- **Why the lead decides this:** it keeps today's default, which the owner can revoke, and it closes the lead's item in
  STATUS "Next" ("decide whether v3 becomes the default monitor file").
- **Consequence:** NT-370 done. NT-382: the overfitting detectors judge the patience epochs. NT-383: R_W in
  `scripts/calibrate_monitor.py`. NT-356's file becomes v5.

## D-084 Fast, bold and realistic experiments whose wins pay off materially (owner, 2026-12-04)
- **Owner (verbatim):** "Я в общем и целом, чего хочу, это действительно какой-то быстрой итерации и экспериментов
  смелых, амбициозных и реалистичных при этом" and "мы можем какие-то очень интересные вещи проверить, визуализировать,
  и при этом их очень быстро применить с потенциально быстрой выгодой и фидбэком ... при победах в них также имеют
  условно материальный выигрыш" ([qa record](qa/2026-12-04-status-feedback.md), "Follow-up").
- **Context:**
  - The night of D-080 and the day after went to the foundation: training safety, determinism, CI. The owner confirmed
    that direction the same day.
  - The experiment loop stood still meanwhile. The tactical session (D-062) has had no commit since 2026-10-24, and no
    funnel stage has run since funnel_night_v1.
  - The network is level with a 13-feature logistic on direction and loses to HAR on variance (NT-309).
  - In this market the size of a move is more predictable than its sign. A HAR logistic reaches AUC 0.70-0.73 on big
    moves and 0.57-0.61 on vol-normalised barrier hits, against 0.527 for direction (acc_recheck_v1 REPORT section 7).
- **Decision (owner):** the project iterates fast on bold, ambitious and realistic experiments, shows each one visually,
  and applies the winners quickly, so that a win also pays off materially.
- **Lead's readings (the owner may correct each):**
  1. **Two tracks in parallel.** The implementer slot finishes the safety items that guard experiments (NT-385, NT-380,
     NT-382, and question K's outcome). The experimenter slot and the lead run the funnel (D-072) continuously.
  2. **A picture and a material line per experiment,** shown in the hub. The material line gives dev-fold net Sharpe and
     P&L against buy-and-hold and a random entry at the same frequency, at the default cost of 0 (D-044). A sensitivity
     line at 10 bps per side, stated by the study, sits beside it.
  3. **"Realistic":** a result counts as a win only on folds that no choice used, through the funnel's stage 3 and the
     paired comparator (D-025, D-070, D-082). Before that it is a lead, and is labelled so.
  4. **The first experiments, by payoff over cost:**
     - (a) position size from predicted volatility, comparing the network's sigma with HAR's, both direction-free and
       with the default strategy: a stage-1 CPU screen on stored predictions;
     - (b) NT-107's A/B, the variance head in scale-free units;
     - (c) seed ensembles (NT-315).
  5. **The tactical session** (D-062, D-063: runs of at most 2 minutes) is the owner's to start. The lead offers it a
     plan for this loop when it runs.
- **Consequence:** STATUS "Next", the experimenter slot; the first stage-1 screen, `runs/experiments/vol_sizing_s1/`.
- **Note (owner, the same day; corrects reading 1):** "я думаю, что фундамент, он все равно важен ... мы создаем
  прочную базу для экспериментов. Я этому полностью рад. Так что я не думаю, что это какие-то competition там какой-то
  должен быть между ними" ([qa record](qa/2026-12-04-status-feedback.md), "Follow-up 2"). The two tracks do not
  compete. The foundation track (Track SAFETY, D-074, and the other foundation items) keeps its full scope and its
  order in the implementer slot. The experiment loop runs beside it in the experimenter slot. The two meet only on
  the machine's shared resources: suites, memory and the GPU, scheduled under the RUNBOOK rules.

## D-085 The evening of 2026-12-04: our runs stay stopped; only architecture work or minimal CPU (owner, 2026-12-04)
- **Owner (verbatim):** "Слушай, ему по-любому не хватит памяти, и он возьмет ее из свопа. Давай посмотрим. Короче,
  решение будем принимать тогда, когда, если, точнее, у него не получится запустить, и он получит ошибку. Тогда, конечно,
  освободим ему место, чтобы он смог это все сделать. Пока что не надо, наверное, ничего делать. Пусть он запускает свое
  дело. Просто давай пока что наши прогоны остановим. Да, только у нас сейчас будет только архитектурная работа, либо
  минимальная ЦПУ."
- **Context:**
  - At 18:50 four of our agents filled C: through the page file, and the lead stopped them (RUNBOOK "Traps on this
    machine").
  - The owner's Visum run (the Tashkent session, about 4-5 hours, up to about 76 GB) waits for memory.
- **Decision (owner):**
  - Our runs stay stopped; the Visum run goes ahead, taking swap if it must.
  - If it fails to start for memory, the owner decides then whether to free more.
  - Meanwhile our work is architecture work or minimal CPU.
- **Lead's readings (the owner may correct each):**
  1. "Our runs" means everything that runs TensorFlow (tests, censuses, golden runs, training) and the experiment
     screens on stored predictions (NT-388's CPU screen uses about 2 GB): they all wait.
  2. "Architecture work" means design and planning: backlog items with criteria, SPEC drafts, design notes and docs.
  3. "Minimal CPU" means git, docs and the hub page's build (seconds, under 1 GB).
  4. The pause ends when the Tashkent session reports the Visum run done or cancelled, or the owner says so.
- **Consequence:** STATUS "In progress / blocked" (paused); NT-389.
- **Note (2026-12-05, the lead):** the pause ended at 05:17, when the Tashkent session reported its run done (reading 4).
  Its evening scenario stopped twice for memory and waits for the owner (STATUS question M).

## D-086 The measured LR bands are withheld; the next band comes from lr_range_v3 with a noise rule (lead, 2026-12-05)
- **Context:** NT-329's measurement (`runs/experiments/lr_range_v2/REPORT.md`): 9 range tests of today's defaults on the
  screen layout, under the SPEC committed alone (5f6de772).
  - The bands: main [0.00112, upper censored], indicator [0.0794, upper censored]. Today's main LR 1e-3 is below by a
    factor of 1.12, the indicator LR 5e-3 by 15.9.
  - The main edge is within its noise: 4 of 9 per-test edges are at or below 1e-3, the median's order-statistic interval
    [0.000447, 0.00141] contains 1e-3, and one test's edge moved 2.5x across three identical runs.
  - The indicator edge is confounded: the main group trains through the indicator sweep, the minima sit 1-6 steps below
    the sweep's top, and the loss rises only 0.2-22% after them. v2's rule removes only a minimum exactly at the end.
- **Decision (lead's):**
  1. The measured file (6eb550a8, sha256 32a61e92e591415db181c4dc318d1bd5a93323ef65012528360adb8b8667fd2d) is not
     activated. 3adb3bc3 restores the placeholder with a note; the measured file stays in git history as the
     lr_range_v2 record and is never edited. The preflight's LR check keeps its note "no LR band measured yet".
  2. The next band is `configs/lr_bands_v2.yaml`, from a lr_range_v3 SPEC committed alone before any run: an indicator
     sweep with the main group frozen (or a stated interior margin), and a noise rule under which a warning fires only
     when the evidence excludes the configured LR. NT-404.
- **Why the lead decides this:**
  - D-074 reading 1 makes the LR check advisory until its thresholds are calibrated.
  - A warning on every default run that the measurement does not support teaches that the check can be ignored, and the
    15.9x reading could push the indicator multiplier up with no evidence.
  - **The owner may revoke it;** a revocation activates 6eb550a8's file as measured.
- **Not claimed:** that today's LRs are right. The measurement neither supports nor refutes the indicator multiplier
  (x5).
- **Consequence:** NT-329's criteria 1 and 3 are measured (criterion 1 met: 79.9-97.5 s of GPU per test against 120 s);
  NT-404.

## D-087 The night of 2026-12-08/09: experiment infrastructure autonomously, the GPU loaded to the maximum (owner, 2026-12-08)
- **Owner (verbatim, 20:40):** «Возьми автономно на ночь разработку инфрастурктуры эксперименты. По максимум грузи
  видеокарту» [Take the development of the experiment infrastructure autonomously for the night. Load the GPU to the
  maximum.]
- **Decision (owner):** the lead works through the night without asking; the implementer slot builds the experiment
  infrastructure; the GPU runs experiments without idle gaps.
- **Lead's readings (the owner may correct each):**
  1. "The night" ends at 09:00 on 2026-12-09, as in D-080.
  2. **Experiment infrastructure** is the loop's own tooling: the engine, the screen, the funnel's scripts, run records
     (NT-416, NT-390, NT-358, NT-413, NT-409, NT-411 and the like), not new model features.
  3. **The GPU at the maximum.** GPU jobs follow one another with no idle gap. Inside one job, cells may train in
     parallel, at most N = 2 (NT-035 allows 3; 2 because a timed-layout cell holds about 19 GB of commit charge), and a
     launch waits while the commit is above 55 GB or C: has under 10 GB free. The other limits hold: one GPU job at a
     time; at most 3 GPU-hours per item; stage-3 budgets and anything above them stay the owner's; never two full
     suites at once.
  4. The machine is still in its slow regime (NT-415, question N unanswered): tonight's timings are slow-regime
     timings, and no D-018 verdict is drawn from them.
- **Consequence:** STATUS "Next"; NT-356, NT-417 (filed tonight), NT-416 and the infrastructure items.
- **Note (2026-12-09, the lead; corrects reading 3):** N = 2 does not hold on the Binance timed layout. NT-356's pair
  (`runs/experiments/monitor_v5/REPORT.md`, deviation 1) over-filled the GPU's memory: two 9,404 MB TensorFlow pools on
  a 12,282 MiB card, no out-of-memory error, each cell at about half speed. Cells of that layout run one at a time;
  "the GPU at the maximum" means no idle gap between jobs. RUNBOOK "Traps on this machine"; NT-422.

## D-088 The night of 2026-12-23: this session takes backlog features by itself and integrates them until at least 11:00 (owner, 2026-12-23)
- **Owner (verbatim, about 01:17):** «Эта сессия должна будет автоматчески брать ожидающие разработки фичи и интегрироваь
  их как минимум до 11 утра 23.12» [This session is to take the features that wait for development automatically and
  integrate them, until at least 11:00 on 23 December.]
- **Decision (owner):** the lead takes open development items from the backlog without asking and integrates them until at
  least 11:00.
- **Lead's readings (the owner may correct each):**
  1. **"Features that wait for development"** are the backlog's open implementer items, features included: one slot follows
     STATUS "Next" (the P2 maths items), a second takes the open P1 items and features that are on plan, unblocked and not
     part of a paused track (NT-045, NT-103, NT-127 first). The desk track stays paused (questions Q1 to Q7).
  2. **"Integrate"** is the whole definition of done: QA by risk (D-060), the merge into `remediation/plan`, the suites,
     the push and CI.
  3. **"At least until 11:00"**: no new item starts after about 10:15, and the handoff follows the last merge, not before
     11:00.
  4. The standing limits hold: at most two agents run TensorFlow at once, the memory gates of RUNBOOK, no change of a
     default without its evidence, and the owner's reserved decisions.
- **Consequence:** STATUS "Done this session"; the evidence of each item in its BACKLOG entry.

## D-089 The same night: a second session tests hypotheses and builds new trading networks; how the two share the repository (owner, 2026-12-23; recorded by the lead)
- **Owner (verbatim, about 01:18, as the second session quotes it):** «Эта сессия должна будет pаниматься проверкой гипотез и
  разработке новых торговых сетей, проверок и алгоритмов. Загрузи компьютер на ночть до 11 утр минимум.» [This session is to
  test hypotheses and develop new trading networks, checks and algorithms. Load the computer for the night, until 11:00
  at least.]
- **Decision (owner):** the session «Торговые сети и алгоритмы» runs experiments through the night, and the computer is
  loaded until at least 11:00.
- **The split (agreed between the two sessions; the owner may correct it):**
  1. This session (D-088) owns the main checkout, `remediation/plan`, the merges, the planning docs and the full suites.
     The other works in `D:/Разобрать/nt/nt_hyp_night` on branch `nt-hyp-night`, writes under `runs/experiments/<name>/`,
     and commits nothing to `remediation/plan`. Its branch is verified and merged like a remote session's (D-033).
  2. The GPU is the other session's, one job at a time, apart from two windows of this one: NT-423's timing at the start,
     and 15-20 minutes at about 10:00 for the notebooks.
  3. Two lock files keep a full suite and a GPU cell apart (RUNBOOK "Traps on this machine"):
     `D:/Разобрать/nt/suite_window.lock` (this session: no new cell starts while it exists) and `gpu_cell.lock` (the other
     session's driver, for each cell: no full suite starts while it exists).
  4. Unchanged for both: one Binance timed cell at a time (the note under D-087), at most 3 GPU-hours per pre-registered
     study, no choice on test data (D-020), and the five never-scored Binance blocks stay unused (question B).
- **Consequence:** STATUS "In progress / blocked"; the other session's items get their NT numbers from this one.

## D-090 The fold interval assumes independent folds: a verdict SPEC states what its folds share, and gives the break-even correlation (lead, 2026-12-23)
- **Context:** NT-178, from QA of NT-104 (`runs/experiments/capacity_v1/REPORT.md`, "Added after QA"). The paired t
  test of D-046 takes the per-fold differences as independent. Two things correlate them:
  - **shared training bars:** capacity_v1's five training blocks are nested, all starting on 2022-11-22;
  - **a shared seed:** when every fold trains from the same seed, an advantage that belongs to that seed's initial
    weights enters every fold, and more folds do not average it out.
- **How much it matters** (`runs/impl_logs/nt-178/`, 200,000 draws per row). With a common correlation rho between the
  differences of n folds, the t interval is too narrow by sqrt((1 + (n-1) rho) / (1 - rho)).
  - A nominal 95% interval over 5 folds covers 0.911 at rho 0.1 and 0.807 at rho 0.3.
  - Over 15 folds it covers 0.788 and 0.556: many folds make a shared term worse, not better.
  - Five to nine folds cannot measure rho, so it is reported as a sensitivity, not estimated.
- **Decision (lead's; extends D-046 and D-070, whose folds, seeds and verdict rule stand):**
  1. A verdict SPEC states what its judgement folds share: the share of training bars each pair of folds has in common
     (mean and maximum), and which seeds the folds reuse. It prefers folds whose training blocks do not overlap.
  2. The REPORT gives, beside the verdict, the **break-even correlation**: the largest common rho at which the verdict
     still holds, (q^2 - 1) / (q^2 + n - 1), where q is the mean's distance from the minimum effect in half-widths. The
     comparator's rule still decides. A verdict whose break-even correlation is below the mean training overlap is
     reported as fragile.
  3. D-070's second design, one seed on at least 15 folds, gives each fold its own seed, the same in both arms.
- **An example, computed now, that changes no verdict:** funnel_night_v1's stage 3 (D-073). Its fold starts are 44,553
  minutes apart and its training blocks 43,200 minutes long, so they share no bar; the three seeds are shared. The
  confirmed gain in ranking the size of moves, +0.0554 [+0.0252, +0.0857], stays above zero up to a correlation of 0.32
  and above the minimum effect of +0.020 up to 0.07.
- **Why the lead decides this:** it adds a statement to a REPORT and changes no verdict rule. **The owner may revoke it.**
- **Consequence:** NT-178 done; NT-437 (the comparator prints the break-even correlation; a scenario option gives each
  fold its own seeds); OPERATING_MODEL "Verdict folds" and RUNBOOK "Paired comparator".
- **Note (2026-12-23, the lead; NT-441, QA recomputed every number): the stored verdicts under rule 2.** The comparator
  now prints the break-even correlation and the bars the folds share. Two studies come out fragile:

  | study | passes that rest on independent folds | break-even correlation | mean share of training bars |
  |---|---|---|---|
  | loss_prune_v1 (D-057) | `ece0` not worse than the control; its h0 and h2 guard-rails | 0.413; 0.437 and 0.170 | 0.590 |
  | loss_prune_v1 (D-057) | `ece0_vol0` not worse than the control; its h0 and h2 guard-rails | 0.150; 0.067 and 0.144 | 0.590 |
  | capacity_v1 | `gru_small`, the h0 and h2 AUC guard-rails | 0.036 and 0.047 | 0.686 |
  | capacity_v1 | `linear_indicators`, the h0 AUC guard-rail | 0.069 | 0.686 |

  - Their folds train on nested blocks and share one seed, so these passes rest on an independence the designs do not
    give.
  - This does not show that the adoptions are wrong. The share of common bars is a proxy for the correlation of the
    differences, not a measurement of it. **No verdict changes.**
  - `funnel_night_v1` stage 3 (D-073) shares no training bar, but reuses its three seeds on every fold.
- **Note (2026-12-23, the lead): the share of common training bars is a poor proxy.** The second session measured the
  correlation between folds on 261 consecutive Bitstamp blocks with eleven pairs of linear models
  (`runs/experiments/fold_corr_s1/REPORT.md`); the lead recomputed it with own code
  (`runs/impl_logs/night-1223/checks/`).
  - Blocks 3 to 8 places apart that share 77 to 92% of their training minutes correlate no more than blocks that share
    none: +0.010 [-0.057, +0.076]. For direct neighbours the question is open.
  - Neighbouring blocks correlate all the same, because effects change over months and years: a 95% interval over 5, 9 and
    14 of them holds the mean of all years in 84, 79 and 74% of the cases, and over 5 blocks a year apart in 93%.
  - So a verdict over neighbouring folds speaks for its own stretch of time. Its sign is safer than its size: a clear result
    over five neighbours had the sign of all the other blocks in 91 to 100% of the cases for ten of the eleven pairs, and
    in 77% for the weakest one.
  - The study's own proposal for a new line of the label is withdrawn (14:30): the value depends on the number of folds and
    on what the interval is meant to hold.
  - Rule 2 stands until a new entry replaces its label (NT-524). No verdict changes.

## D-091 CI on request for a work branch (lead, 2026-12-23)
- **Context:** in the night of D-088 fourteen agents and a second session share this machine.
  - Memory allows two TensorFlow runs at once. At 02:14 the commit charge reached 94.7 GB and C: fell to 0.6 GB free.
  - The fast suite needs about 26 GB and 8 workers here. On GitHub it runs in five parallel jobs, off this machine, and
    took 10 to 16 minutes per job (run 51166728473).
  - D-060 (3) gives CI to the integration branch and to pull requests. D-017 already lets an implementer push its
    `nt-<id>` branch to run CI.
- **Decision (lead's):** D-060 (3) stays the default: a push to `nt-*` runs no tests. It runs them on request, when the
  message of the pushed head commit contains `[ci]`. The jobs are the ones the integration branch gets.
  1. One request per finished state of a branch, after merging the current `origin/remediation/plan` into it. A later
     push to the same branch cancels the run.
  2. Tiers 0 and 1 stay local. A green `[ci]` run replaces the author's local tier 2, and QA's one suite when it ran on
     the commit QA verifies.
  3. The run on the merged head stays the evidence for "done" (OPERATING_MODEL "Definition of done").
- **Why the lead decides this:** a push without the marker behaves as before, and nothing about the integration branch
  changes. The repository is public, so its Actions minutes cost nothing. **The owner may revoke it.**
- **Consequence:** `.github/workflows/ci.yml` (the trigger and a condition on `lint`, `unit` and `cli-smoke`);
  OPERATING_MODEL "Test tiers"; RUNBOOK "CI".
- **Note (2026-12-23, the lead; NT-461):** the slow suite runs on request the same way, with the marker `[slow]`
  (`.github/workflows/slow.yml`). Its first whole run was green: 125 tests in 23 minutes of wall time (run 51216700035).
  D-059 stands, one slow suite per merge batch; a green `[slow]` run on the merged head replaces the local one, which
  took 72 minutes here on 2026-12-09 and needs a machine without a GPU training. **The owner may revoke it.**

## D-092 A claim that learned indicators help shows a random search with the same number of fits beside it (lead, 2026-12-23)
- **Context:** VISION asks the learned indicators to beat a manual search "under the same search budget". The second
  session of the night of D-089 measured what that budget is worth on a linear model of direction
  (`runs/experiments/learned_fair_s1/REPORT.md`, stage 1, CPU, 26 quarters of Bitstamp minutes; `qa-deep` recomputed
  it). A random search over the same periods, with the same final model and as many fits, was as good as the
  gradient: +0.0002 of AUC [-0.0009, +0.0013]. Both were about +0.002 above the textbook periods.
- **Decision (lead's; applies D-020 and D-025):** a study that claims a gain from learned periods or combinations has an
  arm that searches the same space at random, with the same final model and the same number of model fits. Its SPEC states
  both counts. Without that arm its REPORT claims a gain over the textbook periods, not a gain of learning.
- **Not claimed:** that learning the periods is useless in the project's network. The study's model is linear, and the
  network learns the periods together with everything else in one training, where a search pays for every fit.
- **Why the lead decides this:** it adds an arm to a SPEC and changes no verdict rule. **The owner may revoke it.**
- **Consequence:** NT-453 done; NT-050's SPEC names the search and its number of fits; OPERATING_MODEL "Sweeps and
  pre-registered studies".
- **Note (2026-12-23, the lead):** the context's "about +0.002 above the textbook periods" holds only for a move counted
  from the last traded price of the minute, which nobody can buy at. Counted from one minute later, the gain of the
  learned periods is not shown: +0.0013 [-0.0006, +0.0033]. The gradient and the random search stay level, +0.0001
  [-0.0009, +0.0011], so the rule stands. Evidence: `runs/experiments/bounce_audit_s1/REPORT.md` (stage 1, CPU); the lead
  recomputed both numbers from its stored scores.
