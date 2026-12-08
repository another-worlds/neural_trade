# Backlog

All open work, prioritised. The lead picks by OPERATING_MODEL "Picking the next item". IDs are stable:
never renumber; new items take the next free number. Done items stay (status `done`, with the
evidence) until the next milestone review, then move to the log at the bottom.

Priorities: **P0** wrong numbers or broken behaviour; **P1** the milestone path and owner decisions
that block it; **P2** useful features, logging, infra; **P3** polish (batched per module).

Status values: `todo`, `in-progress`, `blocked` (with the reason), `done` (with the evidence),
`dropped` (with the reason and date; lead only, never P0 or owner-decision items).

The pick order is in [OPERATING_MODEL.md](OPERATING_MODEL.md) "Picking the next item": priority, then
the earliest open milestone in the one total order of [ROADMAP.md](ROADMAP.md) "Order", then table
order; implementer and experimenter slots are picked separately by that order. ROADMAP says which
milestone each item belongs to (R1, MVP-1 to MVP-6, the research tracks R2-R4, R5). Every milestone
exit criterion is P1. NT-043 may be taken by a second implementer in parallel, next to NT-026 or NT-029
(not next to NT-027 or NT-028: shared visualization/ and build.py). NT-047 is built in window mode (D-037, 2026-09-29).
Acceptance criteria are checkable at QA time; the lead's STATUS / DECISIONS / ROADMAP updates are not
criteria.

Reference setup: numbers in the items are measured on the reference setup (BTC/USDT 1-minute bars, a
60-minute window, horizons of 10, 15 and 20 minutes; [VISION.md](VISION.md), D-019) unless an item
says otherwise. The project is not about that setup; it is the one the MVP tests.

Provenance: `source:` lines that name `integration_todo.md`, `fix_results.json`, `final_findings.json`,
'finding N' or 'verifier' refer to the review rounds of 2026-09-24 (artefacts not kept). 'owner Q&A
2026-09-28' is [docs/qa/2026-09-28-vision-mvp.md](qa/2026-09-28-vision-mvp.md); 'indicator Q&A
2026-09-28' is [docs/qa/2026-09-28-indicators.md](qa/2026-09-28-indicators.md); 'survey 2026-09-28' is
the lead's code survey for the MVP plan. Every item is self-contained; code references (file:line)
were verified on 2026-09-25 (NT-001 to NT-025) and 2026-09-28 (NT-026 to NT-054 and that day's
changes).

| ID | P | type | role | status | title |
|---|---|---|---|---|---|
| [NT-001](#nt-001) | P0 | bug | implementer | done | CI unit job green again (red since fe4ba85) |
| [NT-002](#nt-002) | P0 | bug | implementer | done | Engine random null ignores position size (sized strategies are ranked against a costlier null) |
| [NT-003](#nt-003) | P1 | research | experimenter | todo | Direction skill: pass the M3 direction clauses (AUC h1 > 0.52, val MCC h1 > 0.02, Gaussian readout MCC > 0) |
| [NT-004](#nt-004) | P1 | research | experimenter | todo | Price heads: a served delta with positive EV (M3 EV clause) |
| [NT-005](#nt-005) | P1 | research | experimenter | done | Cost-aware trading: an edge per trade above the 26 bps round trip |
| [NT-006](#nt-006) | P1 | research | experimenter | todo | Physics-term ablation re-run on the current trainer, pre-registered under D-025 |
| [NT-007](#nt-007) | P1 | owner-decision | owner | done | Owner decision: which delta the strategies read (served beta-shrunk vs raw heads) |
| [NT-008](#nt-008) | P1 | owner-decision | owner | todo | Owner decision: merge remediation/plan into master |
| [NT-009](#nt-009) | P1 | owner-decision | owner | done | Disk: C: nearly full; resolved by moving the project to D: (D-030) |
| [NT-010](#nt-010) | P1 | infra | implementer | done | Every cited number links to a tracked run (run-tracking policy, clean git status) |
| [NT-011](#nt-011) | P2 | infra | implementer | done | Notebook output policy: remove nbstripout (it contradicts D-013) |
| [NT-012](#nt-012) | P2 | feature | implementer | dropped | Training logging: per-term loss contributions, gradient max and clip counts, deadband sample counts |
| [NT-013](#nt-013) | P2 | feature | implementer | todo | Evaluation report: realised-vol variance baseline and honest baseline verdicts |
| [NT-014](#nt-014) | P2 | feature | implementer | todo | Evaluation report: stored bootstrap intervals, n/a for constant readouts, low-memory confidence gap |
| [NT-015](#nt-015) | P2 | feature | implementer | todo | One overlap-aware interval toolkit in the shared statistics module (reliability bands, PIT band per bin) |
| [NT-016](#nt-016) | P2 | feature | implementer | todo | Backtest data: trade info columns, entry tiers, per-side summary statistics |
| [NT-017](#nt-017) | P3 | owner-decision | owner | in-progress | Owner decision: licence |
| [NT-018](#nt-018) | P3 | feature | implementer | todo | Notebook package UX: explorer window slider with presets, widget-state policy, stable saved outputs |
| [NT-019](#nt-019) | P3 | polish | implementer | todo | Training-record figures polish (training_dashboard.py, indicator_evolution.py) |
| [NT-020](#nt-020) | P3 | polish | implementer | todo | Head-analytics figures polish at notebook widths (analytics_direction/delta/confidence, analytics_tables) |
| [NT-021](#nt-021) | P3 | polish | implementer | todo | Trading figures polish (trading_dashboard.py, trade_analytics.py) |
| [NT-022](#nt-022) | P3 | polish | implementer | todo | Run-comparison and calibration-explorer figures polish (comparison.py, calibration_plots.py) |
| [NT-023](#nt-023) | P3 | polish | implementer | todo | Theme: one reference dash, a strategy palette, legend fixes (theme.py) |
| [NT-024](#nt-024) | P1 | infra | implementer | dropped | Multi-seed gate runs and judge: gate_run.py --seed and no silent overwrite; check_gates.py judges named runs averaged over seeds |
| [NT-025](#nt-025) | P1 | infra | implementer | done | check.py enforces the 5 MB per-notebook limit of D-013 |
| [NT-026](#nt-026) | P1 | infra | implementer | done | Experiment engine: one scenario and sweep spec, a resumable runner, one run store with an index, one scorer |
| [NT-027](#nt-027) | P1 | refactor | implementer | done | Layering: no circular subpackage imports, one metrics and statistics module, figures only draw |
| [NT-028](#nt-028) | P1 | infra | implementer | done | Stale removal under D-029: every deletion shows evidence of stale and of no effect |
| [NT-029](#nt-029) | P1 | infra | implementer | done | Config metadata for the control panel and search spaces, and a generated config reference |
| [NT-030](#nt-030) | P1 | feature | implementer | done | Sweeps: quick mode (about 5 minutes) and Optuna mode (measured budget, resumable), `neural-trade sweep` |
| [NT-031](#nt-031) | P1 | feature | implementer | done | Leaderboard ranked by dev-fold net Sharpe after costs, with guard-rails and test columns that never rank |
| [NT-032](#nt-032) | P1 | feature | implementer | done | Paired comparator for "A beats B" verdicts (D-025) |
| [NT-033](#nt-033) | P1 | feature | implementer | done | Manual-search baselines: frozen-period twin and classic TA rules tuned by the same search |
| [NT-034](#nt-034) | P1 | feature | implementer | done | Control-panel notebook 06 (ipywidgets + plotly) |
| [NT-035](#nt-035) | P1 | infra | experimenter | done | GPU measurements: concurrent-runs throughput and deterministic-mode speed |
| [NT-036](#nt-036) | P1 | feature | implementer | done | Stability invariants in CI (strict mode, masks off) |
| [NT-037](#nt-037) | P1 | feature | implementer | done | Per-run gradient health at most 2% of sec_per_step, per-term probe behind a flag (absorbs NT-012) |
| [NT-038](#nt-038) | P1 | feature | implementer | done | Stability harness and config guard (refuse hyperparameter regions known to fail) |
| [NT-039](#nt-039) | P1 | research | experimenter | todo | Pre-registered A/B: gradient-based loss weighting against today's value calibration |
| [NT-040](#nt-040) | P1 | bug | implementer | done | Annualisation ignores the bar size (Sharpe and Sortino overstated by sqrt(k) at k-minute bars) |
| [NT-041](#nt-041) | P1 | feature | implementer | done | Dataset spec and wall-clock configuration (window, horizons, blocks, costs, fingerprint, gaps) |
| [NT-042](#nt-042) | P1 | feature | implementer | done | Variable number of horizons |
| [NT-043](#nt-043) | P1 | feature | implementer | done | Learned indicators on price against the textbook defaults (notebook 07) |
| [NT-044](#nt-044) | P1 | docs | implementer | done | Guides for the owner and reviewers, README landing page, ARCHITECTURE |
| [NT-045](#nt-045) | P1 | feature | implementer | todo | Notebook overlap: each figure gets one home |
| [NT-046](#nt-046) | P1 | feature | implementer | done | Indicators package and registry with today's four families |
| [NT-047](#nt-047) | P1 | feature | implementer | done | OHLCV input and the new indicator families, all learnable and on by default |
| [NT-048](#nt-048) | P1 | feature | implementer | done | Discovered-indicators report: a self-contained interactive HTML report per run |
| [NT-049](#nt-049) | P2 | bug | implementer | todo | Training silently warm-starts from weights in the working directory |
| [NT-050](#nt-050) | P1 | research | experimenter | todo | First real Optuna sweep on the reference setup (learned, frozen twin, TA rules) and the paired verdicts |
| [NT-051](#nt-051) | P1 | research | experimenter | blocked | First stability-harness run on the reference setup against its pre-registered thresholds |
| [NT-052](#nt-052) | P1 | research | experimenter | todo | Stability-harness runs for N = 2 and N = 4 horizons on the reference data |
| [NT-053](#nt-053) | P1 | research | lead | done | Window-free plan: a second research round that writes the path, gates and A/B specifications |
| [NT-054](#nt-054) | P2 | performance | implementer | todo | Per-run fixed costs and GPU launches (independent of the window) |
| [NT-055](#nt-055) | P2 | infra | implementer | todo | CI failure annotations: every failed test name readable, right paths for class tests and collection errors |
| [NT-056](#nt-056) | P3 | infra | implementer | todo | CI and packaging hygiene: CI lints tests, actions off Node 20, the viz extra and jinja2 |
| [NT-057](#nt-057) | P3 | polish | implementer | todo | Random-null follow-ups: one mean-size definition, labels with the size, the CLI prints the matched null |
| [NT-058](#nt-058) | P2 | polish | implementer | todo | Indicator views: which period is 'learned', RSI smoothing named, no private cross-module helpers |
| [NT-059](#nt-059) | P1 | infra | implementer | done | Window-free benchmark kit in scripts/bench/ (kernel V1, assembly D6b, the A2 and today's layers, op census, TF32 check) |
| [NT-060](#nt-060) | P1 | infra | experimenter | in-progress | GPU run of the window-free benchmark kit (G-A2) |
| [NT-061](#nt-061) | P1 | decision | lead | todo | TF32 decision for the indicator layer (plan stage 1b) |
| [NT-062](#nt-062) | P2 | feature | implementer | todo | VAL_BATCH_SIZE key (validation grouping independent of the training batch) |
| [NT-063](#nt-063) | P1 | feature | implementer | todo | Engine options for pre-registered studies: lambdas once per study, per-arm EPOCHS, cap-extension re-runs, contention records |
| [NT-064](#nt-064) | P1 | feature | implementer | todo | Series kernel V1 and assembly D6b in the indicators package (plan stage 3) |
| [NT-065](#nt-065) | P1 | feature | implementer | todo | INDICATOR_MEMORY switch: the series engine with per-bar adaptation, M_run, burn-in, history bound and pass budget (plan stage 4a) |
| [NT-066](#nt-066) | P1 | feature | implementer | todo | Purge-rule test and config guard (D-034) |
| [NT-067](#nt-067) | P1 | feature | implementer | todo | Predictor series mode and bundle metadata |
| [NT-068](#nt-068) | P1 | feature | implementer | todo | Reporting of per-bar periods and bound counts |
| [NT-069](#nt-069) | P1 | research | experimenter | todo | A/B-1: the series engine against the window engine (pre-registered) |
| [NT-070](#nt-070) | P1 | research | experimenter | todo | A/B-1b: removing the 60-bar clip in series mode (pre-registered) |
| [NT-071](#nt-071) | P2 | research | experimenter | todo | GPU probe: epoch- or update-bound on 7-day blocks with the adopted engine |
| [NT-072](#nt-072) | P2 | feature | implementer | todo | Per-bar causal model as a Models registry entry (option B) |
| [NT-073](#nt-073) | P2 | research | experimenter | todo | A/B-2: the per-bar model against the default (pre-registered) |
| [NT-074](#nt-074) | P1 | bug | implementer | done | Same-seed runs differ at epoch 0 with op determinism on: find and fix the source |
| [NT-075](#nt-075) | P1 | performance | experimenter | done | Did sec_per_step regress on the MVP-1 head? (0.1066 vs 0.0984, one run each) |
| [NT-076](#nt-076) | P1 | feature | implementer | done | Engine: store each cell's predictions; `scenario rescore` compares strategies on stored cells (CPU) |
| [NT-077](#nt-077) | P1 | feature | implementer | done | Target-exposure backtest mode and the shortlisted variance-driven strategies with EWMA twins |
| [NT-078](#nt-078) | P1 | research | implementer | todo | EWMA and HAR-RV variance baselines in the evaluation report, same block, with the DM test |
| [NT-079](#nt-079) | P3 | bug | implementer | todo | Strategy study spec: values of cal-fitted strategies are not checked at load |
| [NT-080](#nt-080) | P2 | feature | implementer | todo | Exposure-aware backtest views; explorer hides fitted knobs; YAML loading of cal-fitted strategies |
| [NT-081](#nt-081) | P2 | bug | implementer | todo | Timing null replay micro-rebalances after a capped fill; a full target leaves cash negative by the costs |
| [NT-082](#nt-082) | P1 | feature | implementer | done | Long-history run: SHUFFLE_BUFFER setting and notebook 08 (launch and live progress of an engine run) |
| [NT-083](#nt-083) | P1 | bug | implementer | done | Adding a Config field changes every engine cell's config_hash: finished cells re-run and rescore skips them |
| [NT-084](#nt-084) | P3 | polish | implementer | todo | Notebook 08 / longrun.py edge cases; the notebook kernel's PYTHONPATH in worktrees |
| [NT-085](#nt-085) | P1 | research | lead+experimenter | in-progress | The micro loop (D-041): minutes-long runs iterating toward predictive power and PnL |
| [NT-086](#nt-086) | P1 | bug | implementer | todo | The slow notebook test runs the main checkout's src/ from a worktree (false passes) |
| [NT-087](#nt-087) | P1 | feature | implementer | done | pnl_utility objective: net P&L after costs on the direction heads (P&L plan E2) |
| [NT-088](#nt-088) | P1 | feature | implementer | done | Screen mode: mass ultra-small runs (6-hour training block) for maths, hyperparameters and losses |
| [NT-089](#nt-089) | P2 | bug | implementer | todo | HD physics term: a +inf bar in x_window sends NaN gradients to the variance heads even at LAMBDA_HD 0 |
| [NT-090](#nt-090) | P2 | bug | implementer | todo | pnl_utility: sigma floor 1e-6 makes flat windows a 2600x cost; config guard; test pins |
| [NT-091](#nt-091) | P2 | bug | implementer | todo | DATA_END protection: floor for short files and outside screen mode; screen resume across shard counts; first-trial windowing of the whole file |
| [NT-092](#nt-092) | P1 | feature | implementer | done | Screen phase 2: reuse the traced graph across trials (trace is 73% of a 6-hour trial); clip rule skips the first epoch |
| [NT-093](#nt-093) | P2 | bug | implementer | todo | Identity follow-ups: notebook 08 launch guard trusts the recorded hash; screen trial keys moved once; config_identity docs |
| [NT-094](#nt-094) | P1 | feature | implementer | done | Trading costs default to 0 (D-044) |
| [NT-095](#nt-095) | P2 | feature | implementer | done | Notebook 09: the candidate run (training, fit, backtest) |
| [NT-096](#nt-096) | P1 | bug | implementer | done | Loss hygiene: epsilon inside every batch std, coherence without its zero-gradient parts and logged, stale comments |
| [NT-097](#nt-097) | P2 | feature | implementer | in-progress | Indicator hygiene: bound the applied period, no meta bias, LR schedule for both optimizers, GRAD_MULT 1, applied-period report |
| [NT-098](#nt-098) | P1 | research | experimenter | dropped | Per-term gradient shares measured on real trainings (the probe of NT-037) |
| [NT-099](#nt-099) | P1 | research | experimenter | done | Pre-registered A/B: soft ECE off, and soft ECE plus the vol penalty off |
| [NT-100](#nt-100) | P2 | research | experimenter | in-progress | Pre-registered A/B: the NLL tail (lower variance weight, Student-t NLL) |
| [NT-101](#nt-101) | P1 | feature | implementer | done | Gradient-norm loss-weight calibration mode (CALIB_MODE: gradient), default off |
| [NT-102](#nt-102) | P1 | research | experimenter | todo | Re-choose GRAD_CLIP_NORM and the max_clipped_share rule on the cleaned loss |
| [NT-103](#nt-103) | P1 | feature | implementer | todo | Epoch selection on proper scores (EPOCH_SELECT_METRIC); owner allowed the switch (D-053) |
| [NT-104](#nt-104) | P1 | feature | implementer | done | Capacity variants through the Models registry, deep direction logit zero-initialised; then the capacity A/B |
| [NT-105](#nt-105) | P2 | feature | implementer | in-progress | Attention across the indicator channels and pooling instead of Flatten; then an A/B |
| [NT-106](#nt-106) | P3 | feature | implementer | in-progress | MACD parametrised as fast = r x slow; a fast leg may reach the price; then an A/B |
| [NT-107](#nt-107) | P2 | feature | implementer-maths | in-progress | Scale-free inputs: each window normalised by its own sigma, the dollar target rescaled at the output; then an A/B |
| [NT-108](#nt-108) | P2 | bug | implementer | done | Stochastic-layer reset seeds derived from model.submodules position: any new tf.Module attribute silently changes screen-mode numbers |
| [NT-109](#nt-109) | P2 | performance | implementer | done | Shrink the six slowest fast-suite tests (28-55 s default-config trainings) |
| [NT-110](#nt-110) | P2 | bug | implementer | done | One DIRECTION_SKIP share helper, defined as a true decomposition (cov(skip, logit) / var(logit)) |
| [NT-111](#nt-111) | P2 | bug | implementer | done | Loss-weight calibration fails loudly in gradient mode; a steadier slow-test tolerance |
| [NT-112](#nt-112) | P2 | bug | implementer | done | The screen layout surfaces a failed loss-weight calibration |
| [NT-113](#nt-113) | P2 | bug | implementer | done | No silent annualisation defaults: minutes_per_year and fit_and_backtest's bar_minutes |
| [NT-114](#nt-114) | P1 | feature | implementer | done | A deterministic GRU path for comparison studies (DETERMINISTIC_GRU) |
| [NT-115](#nt-115) | P1 | feature | implementer | done | Strategies: raw heads for coherence, served delta for size |
| [NT-116](#nt-116) | P3 | research | experimenter | todo | Measure Predictor.predict latency on the GPU |
| [NT-117](#nt-117) | P1 | feature | implementer | done | Shipped defaults: LAMBDA_SOFT_ECE 0 and LAMBDA_VOL 0 (D-057) |
| [NT-118](#nt-118) | P2 | bug | implementer | in-progress | Calibration keeps a configured LAMBDA_VOL of 0 at 0 (as for soft ECE); then an A/B of 0 against the 0.1 floor |
| [NT-119](#nt-119) | P2 | bug | implementer | done | The Predictor path carries the raw heads to SignalFrame (D-051 on cli backtest and serving); NT-115 (4) on the reference run |
| [NT-120](#nt-120) | P3 | bug | implementer | done | NT-060 kit: seed today's layer for the bitwise check; repeat the 1.10x gate with a stable denominator |
| [NT-121](#nt-121) | P3 | performance | implementer | todo | Measure the fast suite's slowest tests on an idle machine; shrink or mark slow any test over 15 s |
| [NT-122](#nt-122) | P1 | bug | implementer | done | golden_run verify fails when a value turns NaN or an inf changes |
| [NT-123](#nt-123) | P1 | test-gap | implementer | done | assert_no_lookahead catches one-bar peeks in decide, exit_signal and the TP/SL level |
| [NT-124](#nt-124) | P1 | bug | implementer | done | Temperature scaling reaches the NLL minimum (bounded scalar search) |
| [NT-125](#nt-125) | P1 | bug | implementer | done | The learned-period ceiling follows LOOKBACK on every override path; default.yaml stops pinning 60 |
| [NT-126](#nt-126) | P1 | bug | implementer | todo | vac_overflow: a reachable target and an autodiff gradient whose sign matches finite differences |
| [NT-127](#nt-127) | P1 | bug | implementer | todo | DM cells of the report: a HAC bandwidth that holds up under persistent volatility regimes |
| [NT-128](#nt-128) | P2 | infra | implementer | todo | A training-free scoring golden tier (report, backtest, null, temperatures, betas) in CI |
| [NT-129](#nt-129) | P2 | test-gap | implementer | todo | Pin the scorer's numbers: performance metrics, backtest engine rules, report variance block |
| [NT-130](#nt-130) | P2 | test-gap | implementer | todo | Pin the served numbers: calibration pipeline, extended-trend features, purge gap for window_step > 1 |
| [NT-131](#nt-131) | P2 | infra | implementer | todo | A fast TF-free health tier: tf marker from fixtures, TF-free read_metrics, data pin, a TF-free CI job |
| [NT-132](#nt-132) | P2 | infra | implementer | todo | check_coverage fails on a missing gated package and gates every package |
| [NT-133](#nt-133) | P2 | bug | implementer | todo | Plugins load in the shared startup of training and serving |
| [NT-134](#nt-134) | P2 | bug | implementer | todo | Loss-weight calibration samples the whole training block, not its oldest windows |
| [NT-135](#nt-135) | P2 | bug | implementer | todo | The HD term ranks sigma by realised volatility, not by the window's price-level spread |
| [NT-136](#nt-136) | P2 | bug | implementer | todo | Indicator families declare their output range; channels on a 0-100 scale stop entering the GRU unscaled |
| [NT-137](#nt-137) | P2 | bug | implementer | todo | Per-epoch indicator periods are logged before EarlyStopping restores the best weights |
| [NT-138](#nt-138) | P2 | bug | implementer | todo | Notebook tooling: check.py misses a vanished figure; a TrainingSession can train twice into one run; the slow test passes unknown parameters |
| [NT-139](#nt-139) | P2 | bug | implementer | todo | The variance figure crashes when a conformal interval covers every sample |
| [NT-140](#nt-140) | P2 | bug | implementer | todo | A CalibrationPipeline failure is swallowed and the engine still scores the run |
| [NT-141](#nt-141) | P2 | bug | implementer | done | Config.validate gaps: period bounds, schedules, LAYERS, coercion |
| [NT-142](#nt-142) | P2 | bug | implementer | todo | A non-finite step still moves the weights, and a norm overflow passes the guard |
| [NT-143](#nt-143) | P2 | infra | owner | todo | A deny list in .claude/settings.json for the git commands CLAUDE.md forbids |
| [NT-144](#nt-144) | P3 | owner-decision | owner | todo | Local env security updates (tensorflow 2.10.1 and 12 non-TF packages) |
| [NT-145](#nt-145) | P3 | bug | implementer | todo | The gross book of the backtest does not depend on the cost setting |
| [NT-146](#nt-146) | P3 | bug | implementer | todo | BacktestConfig.max_hold: a real cap, or no control |
| [NT-147](#nt-147) | P3 | bug | implementer | todo | predict --last on close-only bundles uses the preprocessed frame |
| [NT-148](#nt-148) | P3 | bug | implementer | todo | A refused Config.override leaves the config half-changed; train_and_evaluate changes the caller's Config |
| [NT-149](#nt-149) | P3 | performance | implementer | todo | Backtest loop about 2x faster with bitwise-identical results |
| [NT-150](#nt-150) | P3 | bug | implementer | todo | Stop and take-profit fills follow the bar's price order; close-mode exits fill at the next open |
| [NT-151](#nt-151) | P3 | bug | implementer | todo | Strategy parameters: refuse derived thresholds, YAML params only for their own strategy, YAML random_seeds respected |
| [NT-152](#nt-152) | P3 | bug | implementer | todo | Calibration and serving edge cases: conformal rank clamp, interval names that follow alpha, n/a coverage, one pipeline constructor |
| [NT-153](#nt-153) | P3 | bug | implementer | todo | The scorer and the delta-shrinkage fit handle a non-finite head |
| [NT-154](#nt-154) | P3 | docs | implementer | todo | Loss documentation numbers: Casimir bound, effective L2 coefficient, LAMBDA_DIR yaml comment, soft-ECE scale |
| [NT-155](#nt-155) | P3 | polish | implementer | todo | CLI and logging polish: invalid log level, one-line user errors, the `loss` alias, plugins README matches the code |
| [NT-156](#nt-156) | P3 | test-gap | implementer | todo | The layering test misses cycles longer than two packages |
| [NT-157](#nt-157) | P3 | cleanup | implementer | todo | Stale removal, round 2 (D-029) |
| [NT-158](#nt-158) | P3 | bug | implementer | todo | Run-record hygiene: dirty flag, run order, strict JSON, recorded CLI flags, same-second ids |
| [NT-159](#nt-159) | P3 | bug | implementer | todo | NT-119 follow-ups: warn once on a frame without raw heads; drop the redundant second prediction in backtest_ui; INCOH on a real run |
| [NT-160](#nt-160) | P0 | infra | implementer | done | Run-evidence check: external runs (the remote sweep's cloud runs) are declared, not missing |
| [NT-161](#nt-161) | P3 | bug | implementer | todo | check_run_evidence reads only the id column of runs/EXTERNAL_RUNS.md and requires the file tracked |
| [NT-162](#nt-162) | P3 | bug | implementer | todo | NT-118 follow-ups: a 0 = off gate for the other calibrated weights, the switch text, a 0.05 test, a stale comment |
| [NT-163](#nt-163) | P2 | bug | implementer | todo | status.json sec_per_step is the last epoch's step time only; report a median over epochs >= 1 |
| [NT-164](#nt-164) | P3 | bug | implementer | todo | A run directory records the deterministic mode |
| [NT-165](#nt-165) | P3 | polish | implementer | todo | NT-048 follow-ups: permutation variance in the importance band, a multiple-comparison note, readable MACD/Stoch/Keltner period panels, importance cost on CPU |
| [NT-166](#nt-166) | P3 | performance | experimenter | todo | Quiet-machine step micro-benchmark: 1aeff1c against 426de4f (only if D-018 needs NT-075's answer) |
| [NT-167](#nt-167) | P2 | bug | implementer | done | Notebooks pick the newest notebook/CLI run, never a study run under runs/experiments or runs/ablations |
| [NT-168](#nt-168) | P2 | feature | implementer | todo | Leaderboard: superseded cells and duplicate (fold, seed) pairs |
| [NT-169](#nt-169) | P3 | infra | implementer | todo | A suite lock: no two full pytest suites at once, enforced instead of checked by eye |
| [NT-170](#nt-170) | P3 | test-gap | implementer | todo | Look-ahead guard: probe every order bar; NaN-safe trace comparison; trace Order.info |
| [NT-171](#nt-171) | P2 | feature | implementer | todo | Leaderboard: read a recorded zero-cost rescore; stored-spec fallback independent of file mtime |
| [NT-172](#nt-172) | P2 | bug | implementer | todo | Stored cells of most scenarios no longer match their spec cell (rescore skips them, resume would retrain) |
| [NT-173](#nt-173) | P1 | research | experimenter | in-progress | Re-measure the GPU parallel-trials record (NT-035) on the D-047 default before any sweep with --parallel above 1 |
| [NT-174](#nt-174) | P2 | decision | owner | done | Direction heads with no usable signal: what the calibrated P(up) and the strategies do when the temperature fit has no interior minimum (NT-124) |
| [NT-175](#nt-175) | P3 | bug | implementer | todo | Sweep: a clear 'no eligible trial' outcome; tests for a missing status.json, an empty metrics.jsonl, the quick leader; deterministic mode in the setup match |
| [NT-176](#nt-176) | P2 | research | experimenter | todo | Does the calibrated P(up) transfer out of sample? Brier above 0.25 for every arm in capacity_v1 |
| [NT-177](#nt-177) | P2 | bug | implementer | done | split_arrays windows the whole file before MAX_SEQUENCE_COUNT: a 5.14 GiB array, host MemoryError in the scorer |
| [NT-178](#nt-178) | P3 | docs | lead | todo | D-046 note: nested walk-forward training blocks and one seed make per-fold differences correlated; future SPECs state it |
| [NT-179](#nt-179) | P2 | feature | implementer | done | Leaderboard CLI: several scenarios on one board (the learned / frozen twin / TA comparison NT-050 needs) |
| [NT-180](#nt-180) | P2 | bug | implementer | todo | The scorer stores zeros, not n/a, for served-delta statistics when beta is 0 (D-007) |
| [NT-181](#nt-181) | P3 | polish | implementer | todo | Config validate: log the above-ceiling period warning once per distinct message; one source for the schedulable lambda keys; test hygiene |
| [NT-182](#nt-182) | P1 | bug | implementer | done | Run-store run_id collision: two cells with the same config hash that start in the same second overwrite each other's index row |
| [NT-183](#nt-183) | P1 | bug | implementer | done | Claim lock: a stale takeover can give two racers the claim (CI red on remediation/plan) |
| [NT-184](#nt-184) | P3 | polish | implementer | todo | Run-id follow-ups: docs describe the new shape; a collision leaves a directory that breaks plan() and rebuild_index(); presentation scripts parse the directory name; check_run_evidence keys on the prefix only; claims release() ownership |
| [NT-185](#nt-185) | P1 | bug | implementer | done | A sweep can be killed by an open notebook: sweep.json is replaced without retry while the panel's poller reads it (Windows) |
| [NT-186](#nt-186) | P3 | polish | implementer | todo | Control-panel and data-path follow-ups from the NT-034 qa-deep |
| [NT-187](#nt-187) | P2 | bug | implementer | done | Stability harness before NT-051: fuzz_constant block size, n_eff gating of the variance checks, a degenerate constant baseline, and a v2 thresholds file |
| [NT-188](#nt-188) | P3 | polish | implementer | todo | Claim lock residues: two ordering seams for the tests, an atomic sentinel write, release() ownership and retry, crash leftovers, docstring |
| [NT-189](#nt-189) | P3 | polish | implementer | todo | Atomic-write follow-ups: the cross-process tests import the installed package; rebuild_index retry untested; _read_summary drops the recorded budget on a transient read error |
| [NT-190](#nt-190) | P2 | polish | implementer | todo | Stability harness v2 follow-ups: fuzz_jumps expected outcome, the tiny profile's variance-head blind spot, two test gaps, the baseline bound, dry-run n_eff |
| [NT-191](#nt-191) | P1 | feature | implementer | done | Stability harness before NT-051: a probe-off default with probe-on re-runs of failing cells, a non-verdict class, dry-run and CSV fixes |
| [NT-192](#nt-192) | P2 | bug | implementer | todo | The per-term probe fires once per 6-step cell and its epoch mean divides the shares by the number of epochs |
| [NT-193](#nt-193) | P2 | bug | implementer | todo | The purge gap ignores past-delta lags that reach beyond LOOKBACK (D-034's W must be the longest lag, not LOOKBACK) |
| [NT-194](#nt-194) | P3 | polish | implementer | todo | Remaining '$' and 'dollars' labels outside the visualization package |
| [NT-195](#nt-195) | P2 | decision | owner | dropped | Make the `timed` layout (7/2/2/5 days, folds at dates or spacing) the default? |
| [NT-196](#nt-196) | P3 | polish | implementer | todo | NT-041 residues: hole exits get their own reason, rescore skips an exposure configuration over a break, a test for the engine's break, SKIP_LAGS in minutes, fold roles |
| [NT-197](#nt-197) | P2 | bug | implementer | done | The stability harness reads a relative CSV_PATH from the working directory in `write_case_data` |
| [NT-198](#nt-198) | P2 | polish | implementer | done | A test for the first run's own verdict file and index row after a passing probe re-run |
| [NT-199](#nt-199) | P3 | polish | implementer | done | The runner records the winerror; AtomicReplaceError and deterministic WinError 5 are classified |
| [NT-200](#nt-200) | P3 | bug | implementer | todo | Audit of hard-coded or platform-default integer dtypes (int32 on Windows, int64 on Linux) |
| [NT-201](#nt-201) | P3 | polish | implementer | done | NT-191 doc and test residues |
| [NT-202](#nt-202) | P2 | bug | implementer | done | tests/test_eval_metrics.py::test_direction_skip_share_matches_a_direct_numpy_computation fails alone on CPU (rel 1e-5 on a value of 3.6e-4) |
| [NT-203](#nt-203) | P2 | decision | owner | todo | Lower-bound temperature fits: flag as 'no usable direction signal' (D-066 literally) or as their own state, not gated? |
| [NT-204](#nt-204) | P3 | polish | implementer | done | Residues of NT-124: no-signal marker in predict_last/predict_frame/CLI predict output; the online calibrator warm start |
| [NT-205](#nt-205) | P2 | bug | implementer | done | The calibration explorer says a refit 'reproduces the served pipeline' and hides the saved curve when the refit and the saved pipeline differ (runs calibrated before NT-124) |
| [NT-206](#nt-206) | P2 | bug | implementer | todo | A passing probe re-run still blames a loss term for the first run's FAIL |
| [NT-207](#nt-207) | P3 | polish | implementer | todo | Stability harness residues from the NT-051 SPEC review |
| [NT-208](#nt-208) | P3 | polish | implementer | todo | Write each stability verdict as its cell finishes (verdicts.json and the REPORT only after all cells today) |
| [NT-209](#nt-209) | P2 | feature | implementer | todo | The stability harness takes no dataset spec: window, horizons and bar size of a new setup cannot be run through it |
| [NT-210](#nt-210) | P2 | feature | implementer | todo | Indicator periods in wall-clock minutes (NT-046 criterion 2 residue) |
| [NT-211](#nt-211) | P2 | polish | implementer | todo | Docs tests: Config keys and CLI flags named in the guides exist; notebook 09 title says 'whole test block' while its analytics say 'dev block' |
| [NT-212](#nt-212) | P2 | polish | implementer | todo | Tests for the N-horizon rules that only run when N is not 3 (7 of 22 QA mutants survive) |
| [NT-213](#nt-213) | P2 | bug | implementer | todo | `model_analytics.variance_analytics` raises ZeroDivisionError on some configurations (also on the base commit) |
| [NT-214](#nt-214) | P3 | polish | implementer | todo | N-horizon residues: labels, defaults and unused constants still say h0/h1/h2 |
| [NT-215](#nt-215) | P1 | infra | implementer | done | DESK-0.2: Package skeleton and guards |
| [NT-216](#nt-216) | P1 | infra | implementer | todo | DESK-0.3: Environment and CI (blocked until questions 0 and 4 are answered; lead installs, implementer writes the files) |
| [NT-217](#nt-217) | P1 | feature | implementer | done | DESK-0.4: Domain model, bus, clock, params |
| [NT-218](#nt-218) | P1 | feature | implementer | done | DESK-0.5: Cost profiles and pure fill functions |
| [NT-219](#nt-219) | P1 | feature | implementer | done | DESK-0.6: Desk database |
| [NT-220](#nt-220) | P1 | feature | implementer | done | DESK-0.7: Market store |
| [NT-221](#nt-221) | P1 | feature | implementer | done | DESK-0.8: Importers and CLI |
| [NT-222](#nt-222) | P1 | feature | implementer | done | DESK-1.1: Portfolio |
| [NT-223](#nt-223) | P1 | feature | implementer | done | DESK-1.2: Risk guard |
| [NT-224](#nt-224) | P1 | feature | implementer | done | DESK-1.3: Execution engine |
| [NT-225](#nt-225) | P1 | feature | implementer | done | DESK-1.4: Simulated broker |
| [NT-226](#nt-226) | P1 | feature | implementer | done | DESK-1.5: Data sources |
| [NT-227](#nt-227) | P1 | feature | implementer | done | DESK-1.6: Strategy API and built-ins |
| [NT-228](#nt-228) | P1 | feature | implementer | todo | DESK-1.7: Engine loop and journal |
| [NT-229](#nt-229) | P1 | feature | implementer | todo | DESK-1.8: Backtest report |
| [NT-230](#nt-230) | P1 | feature | implementer | todo | DESK-1.9: Model-signal adapter and the parity test (P1, `qa`) |
| [NT-231](#nt-231) | P1 | feature | implementer | todo | DESK-1.10: Backtest CLI |
| [NT-232](#nt-232) | P1 | feature | implementer | todo | DESK-1.11: Causality harness for desk strategies |
| [NT-233](#nt-233) | P1 | feature | implementer | todo | DESK-1.12: Exposure-strategy adapter (after DESK-1) |
| [NT-234](#nt-234) | P2 | feature | implementer | todo | DESK-2.1: Exchange client |
| [NT-235](#nt-235) | P2 | feature | implementer | todo | DESK-2.2: Backfill |
| [NT-236](#nt-236) | P2 | feature | implementer | todo | DESK-2.3: Collector |
| [NT-237](#nt-237) | P2 | feature | implementer | todo | DESK-2.4: Live source and bar-close scheduler |
| [NT-238](#nt-238) | P1 | feature | implementer | todo | DESK-2.5: Bot runner |
| [NT-239](#nt-239) | P1 | feature | implementer | todo | DESK-2.6: Manual paper trading |
| [NT-240](#nt-240) | P2 | feature | implementer | todo | DESK-2.7: Alerts |
| [NT-241](#nt-241) | P2 | infra | implementer | todo | DESK-3.1: App factory |
| [NT-242](#nt-242) | P2 | infra | implementer | todo | DESK-3.2: Schemas and OpenAPI snapshot |
| [NT-243](#nt-243) | P2 | feature | implementer | todo | DESK-3.3: Bars and symbols routers |
| [NT-244](#nt-244) | P2 | feature | implementer | todo | DESK-3.4: Indicators and plugins routers (catalogue from `ChartIndicators`, compute with caching key (id, version, param |
| [NT-245](#nt-245) | P1 | feature | implementer | todo | DESK-3.5: Accounts, orders, positions, fills routers (paper by default; LIVE requires armed account) |
| [NT-246](#nt-246) | P2 | feature | implementer | todo | DESK-3.6: Bots and alerts routers |
| [NT-247](#nt-247) | P2 | feature | implementer | todo | DESK-3.7: Backtests and replay routers (replay session in-process |
| [NT-248](#nt-248) | P2 | feature | implementer | todo | DESK-3.8: Layouts and drawings routers |
| [NT-249](#nt-249) | P1 | feature | implementer | todo | DESK-3.9: Job runner and jobs router |
| [NT-250](#nt-250) | P2 | feature | implementer | todo | DESK-3.10: WebSocket hub |
| [NT-251](#nt-251) | P2 | research | experimenter | todo | DESK-4.0: Chart spikes (pre-registered, one day each, experimenter or escalated implementer): a throwaway page with (a) |
| [NT-252](#nt-252) | P2 | feature | implementer | todo | DESK-4.1: App shell, conventions and the dock element |
| [NT-253](#nt-253) | P2 | feature | implementer | todo | DESK-4.2: Chart element (escalated implementer) |
| [NT-254](#nt-254) | P2 | feature | implementer | todo | DESK-4.3: Indicator panels (NiceGUI) |
| [NT-255](#nt-255) | P2 | feature | implementer | todo | DESK-4.4: Trading panels (NiceGUI + chart lines) |
| [NT-256](#nt-256) | P2 | feature | implementer | todo | DESK-4.5: Drawing tools (escalated implementer) |
| [NT-257](#nt-257) | P2 | feature | implementer | todo | DESK-4.6: Layouts, watchlist, symbol search (NiceGUI) |
| [NT-258](#nt-258) | P2 | feature | implementer | todo | DESK-4.7: Bots, alerts and jobs panels (NiceGUI) |
| [NT-259](#nt-259) | P2 | feature | implementer | todo | DESK-4.8: Backtest page |
| [NT-260](#nt-260) | P2 | feature | implementer | todo | DESK-4.9: Replay controls (start at bar or date, play/pause, step, speed, manual orders during replay with A5.6 fills, j |
| [NT-261](#nt-261) | P2 | feature | implementer | todo | DESK-4.10: Lab pages (NiceGUI) |
| [NT-262](#nt-262) | P2 | feature | implementer | todo | DESK-4.11: Smoke suite and the look routine |
| [NT-263](#nt-263) | P2 | feature | implementer | done | DESK-5.1: Datasets |
| [NT-264](#nt-264) | P2 | feature | implementer | done | DESK-5.2: Scenarios |
| [NT-265](#nt-265) | P2 | feature | implementer | done | DESK-5.3: Runs |
| [NT-266](#nt-266) | P2 | feature | implementer | done | DESK-5.4: Figures and theme |
| [NT-267](#nt-267) | P2 | feature | implementer | done | DESK-5.5: Leaderboard JSON |
| [NT-268](#nt-268) | P2 | feature | implementer | done | DESK-5.6: Model registry and predictions |
| [NT-269](#nt-269) | P2 | feature | implementer | todo | DESK-5.7: GPU and CLI job kinds |
| [NT-270](#nt-270) | P2 | feature | implementer | todo | DESK-5.8: Indicator-development chain |
| [NT-271](#nt-271) | P1 | feature | implementer | todo | DESK-6.1: ccxt broker (P1, `qa`) |
| [NT-272](#nt-272) | P1 | feature | implementer | todo | DESK-6.2: Live arming and audit (P1) |
| [NT-273](#nt-273) | P2 | feature | implementer | todo | DESK-6.4: Chart performance at one year of 1-minute bars (windowed loading, data conflation setting, server-side downsam |
| [NT-274](#nt-274) | P2 | docs | implementer | todo | DESK-6.5: Docs and inventory |
| [NT-275](#nt-275) | P2 | feature | implementer | todo | DESK-6.6: Security pass (lead + `qa`) |
| [NT-276](#nt-276) | P2 | feature | implementer | todo | DESK-7.1: Indicator contract and registry |
| [NT-277](#nt-277) | P2 | feature | implementer | todo | DESK-7.2: Built-in indicators, batch 1 (trend and bands) as thin adapters over `ta` 0.11.0 where it has the indicator (s |
| [NT-278](#nt-278) | P2 | feature | implementer | todo | DESK-7.3: Built-in indicators, batch 2 (momentum and volume) |
| [NT-279](#nt-279) | P2 | feature | implementer | todo | DESK-7.4: Strategy plugins |
| [NT-280](#nt-280) | P2 | feature | implementer | todo | DESK-7.5: Plugin reload |
| [NT-281](#nt-281) | P3 | feature | implementer | todo | DESK-L.1: Websocket collector (v2) |
| [NT-282](#nt-282) | P3 | feature | implementer | todo | DESK-L.2: Streaming indicators for bots (`desk-stream` extra) |
| [NT-283](#nt-283) | P3 | feature | implementer | todo | DESK-L.3: Predictor subprocess over a pipe (about 200 lines) if TensorFlow in the server process costs too much memory o |
| [NT-284](#nt-284) | P3 | infra | implementer | todo | DESK-0.2 follow-ups from QA: loopback-only host guard, error names, hygiene subprocess PYTHONPATH |
| [NT-285](#nt-285) | P3 | infra | implementer | todo | DESK-0.4/0.5 follow-ups from QA: bracket boundary tests, Alert dataclass, bus exception policy, contract wording |
| [NT-286](#nt-286) | P2 | feature | implementer | done | DESK-1.1 completion before DESK-1.2/1.3: read-only account state, restart from stored positions, bracket storage, NaN/dust guards |
| [NT-287](#nt-287) | P2 | feature | implementer | todo | Market store scaling: incremental `sources` update, resample cache invalidation by range, a shared sqlite retry helper |
| [NT-288](#nt-288) | P2 | feature | implementer | todo | DESK-0.8/1.5 follow-ups from QA: importer validation, history column names, ms-exact live test |
| [NT-289](#nt-289) | P1 | feature | implementer | done | DESK-1.2 completion before DESK-1.3: Portfolio.realised_equity and size_frac sizing, flip limits test, pending reduce orders, bracket offsets, fees in the cash check |
| [NT-290](#nt-290) | P2 | bug | implementer | done | Lab datasets: refuse Windows reserved device names in export; size-only cache test |
| [NT-291](#nt-291) | P1 | infra | implementer | done | `import neural_trade.notebook.<module>` must not load TensorFlow: lazy package `__init__` (blocks every desk module that calls longrun) |
| [NT-292](#nt-292) | P1 | feature | implementer | done | RiskGuard hardening from the QA of NT-289: slippage in the cash clip, no silent BACKTEST/zero-cost defaults, gross exposure cap, dust and closing rules |
| [NT-293](#nt-293) | P1 | feature | implementer | done | RiskGuard: gross cap on margin only, relative epsilon in the cash check, committed opening notional of resting orders |
| [NT-294](#nt-294) | P1 | bug | implementer | done | EventBus.publish must deliver to every subscriber even when one raises |
| [NT-295](#nt-295) | P1 | feature | implementer | done | ExecutionEngine passes committed_open_notional (with fees and slip) and re-checks stop fills; RiskGuard per-position commitment |
| [NT-296](#nt-296) | P1 | feature | implementer | todo | ExecutionEngine.adopt, BarBroker.fill_at_close protocol, tags no longer honoured (CONTRACTS A5 items 15-16) |
| [NT-299](#nt-299) | P1 | feature | implementer | done | NT-295 continuation (Opus, new approach): size_frac fill sizing per A5.1, max_position hole, modify cumulative notional, unbooked LIVE venue fills, precheck excess journalled once |
| [NT-300](#nt-300) | P3 | bug | implementer | todo | Portfolio DUST 1e-12 is absolute: quantities at or below it vanish at prices above 1e15 |
| [NT-301](#nt-301) | P1 | feature | implementer | todo | Engine performance and memory for long backtests and live bots: prune/index orders, O(live) commitments, ctx.bars fast path, bounded bookkeeping |
| [NT-302](#nt-302) | P2 | bug | implementer | todo | Lab scenarios: copy_with_edits must create exclusively (concurrent copies of one name overwrite each other) |
| [NT-303](#nt-303) | P3 | polish | implementer | todo | Small follow-ups of the engine, strategy and Lab QA rounds of 2026-10-27 |
| [NT-304](#nt-304) | P1 | feature | implementer | todo | LIVE venue-fact rules in the engine before DESK-6.1: explicit-qty excess booked in full, order events on REJECTED orders journalled, record quantities |
| [NT-305](#nt-305) | P1 | feature | implementer | done | `TRUNK_INPUT_NORM`: per-channel standardisation of the recurrent trunk's input (opt-in; acc_recheck_v1 H1) |
| [NT-306](#nt-306) | P1 | feature | implementer | done | `VARIANCE_CONTEXT`: HAR information for the variance heads (opt-in; acc_recheck_v1 H2) |
| [NT-307](#nt-307) | P1 | bug | implementer | done | The direction skip is never trained: give it standardised features and a fitted start |
| [NT-308](#nt-308) | P1 | owner-decision | owner | todo | The long history file is not the reference market (owner decision) |
| [NT-309](#nt-309) | P2 | feature | implementer | done | Honest yardsticks in every report: rv_gauss and HAR references, unmasked AUC, a contrarian baseline, paired baseline gaps |
| [NT-310](#nt-310) | P2 | feature | implementer | done | Prediction-alignment guard in the scorer |
| [NT-311](#nt-311) | P2 | research | experimenter | done | The momentum prior contradicts the data's reversal signal: ablate LAMBDA_EXTENDED_TREND |
| [NT-312](#nt-312) | P2 | bug | implementer | done | Runs are not reproducible run-to-run in the default training mode: measure, decide, and widen the golden record |
| [NT-313](#nt-313) | P3 | bug | implementer | done | `scripts/check_run_evidence.py` breaks under a non-ASCII working-copy path |
| [NT-314](#nt-314) | P2 | process | lead | done | Verdicts on network arms need several seeds per fold |
| [NT-315](#nt-315) | P2 | research | implementer then experimenter | todo | Seed ensembles as a serving option |
| [NT-317](#nt-317) | P3 | test | implementer | todo | TRUNK_INPUT_NORM: a leak test for the screen path |
| [NT-318](#nt-318) | P3 | feature | implementer | todo | VARIANCE_CONTEXT follow-ups (serving and consumers) |
| [NT-319](#nt-319) | P2 | feature then research | lead | todo | Adopt the HAR conformal scale (`CONFORMAL_SCALE: har`, branch nt-tactical-harscale) through QA and a paired study |
| [NT-320](#nt-320) | P2 | research | implementer then experimenter | todo | An unsigned target head: barrier-hit and big-move probabilities |
| [NT-321](#nt-321) | P2 | research then feature | experimenter | done | A precomputed indicator bank: EMAs on a log grid of periods, computed once per dataset; learned periods by interpolation |
| [NT-322](#nt-322) | P2 | bug (tests) | implementer | done | NT-307 follow-ups: the logistic start without a zero deep kernel, and three test gaps |
| [NT-323](#nt-323) | P1 | feature | implementer | done | Shipped defaults: the hygiene bundle (D-073) |
| [NT-324](#nt-324) | P3 | feature | implementer | todo | Scenario runs interleave arms within each fold, so per-step speed can be compared inside a study |
| [NT-325](#nt-325) | P1 | feature | implementer | done | Training contract, part 1: the configuration (the effective config equals the requested one; every knob has an effect) |
| [NT-326](#nt-326) | P1 | feature | implementer-maths | blocked | Training contract, part 2: the maths at initialisation (loss values and units, gradient census, one-batch overfit) |
| [NT-327](#nt-327) | P1 | feature | implementer | done | Detectors during training: the machine watches every logged signal and raises alarms |
| [NT-328](#nt-328) | P1 | feature | implementer | done | A live training panel in Jupyter: the owner's lost panel, rebuilt on today's signals and NT-327's alarms |
| [NT-329](#nt-329) | P1 | feature | implementer-maths | done | The learning rate by measurement: an LR range test, and each arm's own LR in an A/B |
| [NT-330](#nt-330) | P1 | bug | implementer | done | Stored run configs load as the network they trained |
| [NT-331](#nt-331) | P2 | feature | implementer | done | The screen trains the default network: the variance context in the screen's window cache |
| [NT-332](#nt-332) | P1 | test | implementer | done | The probe stability test takes 19 GB and 18 minutes |
| [NT-333](#nt-333) | P2 | research | implementer-maths | done | Monitor thresholds v2 on hygiene-default runs, with the gradient probe on |
| [NT-334](#nt-334) | P2 | feature | implementer | done | A per-run switch for the training monitor |
| [NT-335](#nt-335) | P3 | test | implementer | blocked | Two identical compiled CPU runs in one process differ by about 4e-6 |
| [NT-336](#nt-336) | P1 | bug | experimenter | blocked | The reference training step is slower than on 2026-10-04 (4.1% first measured, 4.7% on a quiet machine): find the change (D-018) |
| [NT-337](#nt-337) | P2 | bug | implementer-maths | done | `val_loss` takes one of two float32 values from process to process: fix the summation order of the validation total |
| [NT-338](#nt-338) | P2 | feature | implementer-maths | done | NT-325 follow-ups: declared knobs at every stage, the hinge knobs, a census per sweep structure, the screen |
| [NT-339](#nt-339) | P3 | test | implementer | todo | `test_served_epoch` depends on an earlier test's seed state |
| [NT-340](#nt-340) | P2 | bug | implementer | done | The gradient probe builds up to 54 backward graphs: one gradient per term, split by variable group |
| [NT-341](#nt-341) | P3 | bug | implementer | todo | The applied-period report fails on `linear_indicators`: the meta-adjust layer has no name |
| [NT-342](#nt-342) | P2 | bug | implementer | done | NT-328 follow-ups: a Stop during evaluation, the alarm-stop state, and small figure and doc fixes |
| [NT-343](#nt-343) | P2 | test | implementer | todo | The notebook generator: a check for undefined names in generated code |
| [NT-344](#nt-344) | P3 | bug | implementer | todo | rv_gauss gives sigma 1e-12 on a bar with zero trailing variance |
| [NT-345](#nt-345) | P2 | bug | implementer | done | A resumed screen mixes rows with and without the variance context under one stale record |
| [NT-346](#nt-346) | P3 | test | implementer | todo | The probe-value test compares against a Windows fixture: compute the old probe in the test instead |
| [NT-347](#nt-347) | P2 | bug | lead | todo | The hub's live defects found by its critique (recs 7 and 8, and the question ages) |
| [NT-348](#nt-348) | P2 | test infrastructure | implementer | todo | CI's `unit` job takes 40-53 minutes, against about 18 in OPERATING_MODEL: the 30-minute clause trips on every push |
| [NT-349](#nt-349) | P1 | feature | implementer | done | The hub's data model (phase P0): standard schemas, one generator from repository files, tolerances, the roles registry |
| [NT-350](#nt-350) | P1 | feature | implementer | done | The new hub page (phase P1): the owner's desk, the task relay, decisions, goals and milestones, health and resources, and the team with role holders |
| [NT-351](#nt-351) | P1 | governance | lead | done | Role holders: the owner's delegate and the newcomer test (D-079) |
| [NT-352](#nt-352) | P3 | docs | lead | done | Docs drift the newcomer test found: the BACKLOG index rows for NT-305 onward, and ROADMAP tracks for the training safety and accuracy work |
| [NT-353](#nt-353) | P3 | polish | implementer | done | Hub page follow-ups from NT-350's QA (P3) |
| [NT-354](#nt-354) | P1 | bug | implementer-maths | done | The gradient probe cannot train on the GPU: its int64 FloorMod is not pinned to the CPU |
| [NT-355](#nt-355) | P1 | performance | implementer-maths | in-progress | Cut nt-037's per-step overhead in the training step without changing a number (D-018) |
| [NT-356](#nt-356) | P2 | research | experimenter-maths | done | Monitor thresholds v3: `grad_share_*` calibrated on probe-on runs (after NT-354) |
| [NT-357](#nt-357) | P2 | feature | implementer-maths | done | The overfitting detectors must be able to fire on the default network |
| [NT-358](#nt-358) | P2 | feature | implementer | done | The screen checks each trial's output statistics with the monitor's thresholds |
| [NT-359](#nt-359) | P3 | feature | implementer | todo | The preflight compiles one training step on the run's device |
| [NT-360](#nt-360) | P2 | bug | implementer | done | A screen refused for its stored variance context: the advice to pin cannot work for records made before NT-323 |
| [NT-361](#nt-361) | P3 | docs | implementer | todo | Stale texts after D-073 and NT-322, and one stored scenario that no longer validates |
| [NT-362](#nt-362) | P3 | polish | implementer | todo | Live panel polish from NT-342's QA (P3) |
| [NT-363](#nt-363) | P3 | bug | implementer | todo | The preflight's census key includes the monitor's fields, which change no census result |
| [NT-364](#nt-364) | P3 | feature | implementer | todo | The leaderboard's alarms column names the thresholds file that watched each cell |
| [NT-365](#nt-365) | P2 | bug | implementer | done | The preflight census dies under host memory pressure, and with `PREFLIGHT: block` that kills the run |
| [NT-366](#nt-366) | P3 | bug | implementer | todo | MONITOR_THRESHOLDS follow-ups from NT-333's QA (P3) |
| [NT-367](#nt-367) | P2 | bug | implementer | done | The rescore, the run report and the notebooks read stored predictions without the alignment and leak checks |
| [NT-368](#nt-368) | P3 | feature | implementer-maths | todo | The future-information guard catches only gross leaks; the alignment message hides the differing field (P3) |
| [NT-369](#nt-369) | P2 | bug | implementer-maths | done | The indicator layer turns 1e-6 input noise into jumps of about 100 on two channels |
| [NT-370](#nt-370) | P2 | bug | experimenter-maths | done | Monitor v2's false-alarm rate out of sample: `p_up_collapsed` on the reference layout, and the k = 0 rule on held-out cells |
| [NT-371](#nt-371) | P3 | bug | implementer | todo | Checked readers: name the run when the data file is missing; the remaining unchecked readers (P3) |
| [NT-372](#nt-372) | P3 | test | implementer-maths | todo | LR range test: three boundary tests, a non-numeric edge, the median's definition (P3) |
| [NT-373](#nt-373) | P2 | bug | implementer-maths | done | With the probe on, gru_attention's training leaves the probe-off trajectory after the first probed step |
| [NT-374](#nt-374) | P1 | infra | implementer | in-progress | CI's unit job runs close to its 60-minute limit: one push was cancelled by the timeout |
| [NT-375](#nt-375) | P3 | polish | implementer | todo | The shard table's refresh tool lives in a run folder and does not write the workflow's format; the coverage job does not count its data files |
| [NT-376](#nt-376) | P2 | bug | implementer | todo | Some tests use TF random ops before any seed and pass only after another test has seeded their worker |
| [NT-377](#nt-377) | P2 | performance | implementer-maths | todo | The finite-gradient guard runs one IsFinite and one All per gradient each step; one check over all gradients gives the same answer |
| [NT-378](#nt-378) | P2 | performance | implementer-maths | todo | A sweep trial's preflight still takes about 37 seconds: the maths check runs for every configuration |
| [NT-379](#nt-379) | P3 | test | implementer | todo | CI's per-push suite never makes a mask counter fire: the golden record has every `masked_*` at 0 |
| [NT-380](#nt-380) | P2 | bug | implementer-maths | todo | GRAD_CLIP_NORM is swept but is not a census knob: a dead clip would go unreported |
| [NT-381](#nt-381) | P3 | bug | implementer | done | A screen in several shards starts census subprocesses in every process, and a census killed for memory blocks the trial |
| [NT-382](#nt-382) | P2 | bug | implementer-maths | todo | The overfitting detectors judge the early-stopping patience epochs, whose weights are never served |
| [NT-383](#nt-383) | P3 | feature | implementer | todo | `scripts/calibrate_monitor.py` has only v1's in-sample rule, which overstates its own rate out of sample |
| [NT-384](#nt-384) | P3 | research | implementer-maths | todo | The attention layers' key biases have zero gradient in exact arithmetic, and Adam drives them with rounding noise |
| [NT-385](#nt-385) | P2 | bug | implementer-maths | done | After one masked step, an epoch's `probe_*` and `contrib_*` means are NaN |
| [NT-386](#nt-386) | P3 | bug | implementer-maths | todo | The census reads a loss weight of about 1e-6 as `no_effect` |
| [NT-387](#nt-387) | P2 | bug | implementer-maths | todo | The step-mean diagnostics `crps_h*` and `soft_ece_h*` are still NaN for an epoch with a masked step |
| [NT-388](#nt-388) | P1 | research | experimenter-maths | done | A trading rule with an edge of tens of bps per trade: fewer trades, on large predicted moves (D-084) |
| [NT-389](#nt-389) | P2 | feature | implementer | done | The hub shows each experiment as a card: one picture and its material line (D-084 reading 2) |
| [NT-390](#nt-390) | P2 | bug | implementer | done | A screen's verdict on a masked CRPS or soft-ECE training step depends on `TRAIN_METRICS_EVERY` |
| [NT-391](#nt-391) | P3 | bug | implementer | todo | An epoch with every step masked gives the value-share detectors a misleading skip reason |
| [NT-392](#nt-392) | P2 | bug | implementer-maths | todo | The indicator EWMAs start at zero in every window: at bar 1 CCI is ±1/(0.015α) whatever the first move |
| [NT-393](#nt-393) | P3 | bug | implementer | todo | `Config.override` mutates in place, and the indicator layer reads `EWMA_IMPL` at call time |
| [NT-394](#nt-394) | P3 | bug | implementer-maths | todo | MFI and VWAP divide zero by zero on zero-volume stretches |
| [NT-395](#nt-395) | P2 | research | experimenter-maths | todo | A/B: `INDICATOR_RATIO_FLOOR` 1e-4 against 0 (NT-369) |
| [NT-396](#nt-396) | P3 | research | experimenter-maths | todo | Long BTC in predicted-volatile hours, on 2022-2025 Binance minutes (NT-388's one pattern near the bar) |
| [NT-397](#nt-397) | P3 | research | experimenter-maths | todo | A gate set by a calibration-block quantile does not hold its rate: 0.5-24% by block at a 5% target |
| [NT-398](#nt-398) | P1 | research | experimenter-maths | done | Holds of hours: does any side signal clear 20 bps per round trip at 1-4 hour holds? (D-084 experiment 3) |
| [NT-399](#nt-399) | P2 | bug | implementer | done | A real census finding next to a persistent machine failure is dropped, and the run is called the machine's |
| [NT-400](#nt-400) | P2 | bug | implementer | done | The stability harness counts a case the machine stopped as a verdict |
| [NT-401](#nt-401) | P2 | bug | implementer | done | A screen trial the machine blocked stays recorded, so a resume never re-runs it |
| [NT-402](#nt-402) | P3 | bug | implementer | todo | Preflight infrastructure follow-ups from NT-365's QA (P3) |
| [NT-403](#nt-403) | P2 | bug | implementer-maths | todo | The discovered-indicators view draws ADX, DMI, MFI and OBV with the soft gates' sharpness in the wrong units |
| [NT-404](#nt-404) | P2 | research | experimenter-maths | done | lr_range_v3: an indicator sweep with the main group frozen and a noise rule, before any LR band warns (D-086) |
| [NT-405](#nt-405) | P3 | polish | implementer | todo | The hub's experiment cards: follow-ups from NT-389's QA (P3) |
| [NT-406](#nt-406) | P3 | polish | implementer | done | NT-369's bound wording: state the float32 term at a non-zero input level (P3) |
| [NT-407](#nt-407) | P2 | feature | implementer-maths | done | lr-range: the other group frozen, an inference-mode curve and the v3 band rule; a band identity that survives new Config fields (NT-404's code) |
| [NT-408](#nt-408) | P2 | research | experimenter-maths | done | The Binance timed layout serves epoch 1-3 of 14 in every arm: each arm's LR there, before NT-107's stage 3 |
| [NT-409](#nt-409) | P3 | polish | implementer | todo | The backtest's gross figures at a nonzero fee are not the zero-cost results: say so |
| [NT-410](#nt-410) | P3 | bug | implementer-maths | todo | Close-only configs keep Grappler's arithmetic rewrite on: turn it off for every config, or pin the remaining sums (NT-337's findings) |
| [NT-411](#nt-411) | P2 | bug | implementer-maths | todo | The engine test's two trainings of one scenario differ under load: cause not found (NT-337 criterion 4) |
| [NT-412](#nt-412) | P3 | polish | implementer-maths | todo | lr-range v3 follow-ups: an inactive field in the band identity, a frozen weight at -0.0, accumulators across sweeps (NT-407's report) |
| [NT-415](#nt-415) | P1 | bug | experimenter | done | The Binance timed layout's epoch takes about 30-40% longer than on 2026-12-01: attribute it (D-018) |
| [NT-417](#nt-417) | P2 | research | experimenter-maths | in-progress | The timed layout serves epoch 1-3: does more training data or a capacity or regularisation change lift the forecast? (funnel stage 2) |
| [NT-418](#nt-418) | P2 | bug | implementer-maths | todo | A stored CRPSS against `const_var` moves with the training block: comparisons across block lengths need a fixed reference |
| [NT-421](#nt-421) | P2 | research | experimenter-maths | in-progress | `grad_share_low` on the default network measures how far the zero-initialised direction kernel has grown by step 50: judge it from a later probe, and widen v5's held-out set |
| [NT-422](#nt-422) | P2 | infra | implementer | done | Parallel GPU cells: refuse or cap a pair whose TensorFlow pools exceed the card, and stop on a step-rate collapse, not only on error signatures |
| [NT-423](#nt-423) | P2 | bug | implementer | todo | Screen output checks: their GPU cost per trial, a probe forward pass that is not repeatable on the CPU, and the thresholds file's off switches (NT-358's QA) |
| [NT-424](#nt-424) | P2 | bug | implementer | in-progress | The parallel-cell guards under a real default sweep: the lone-cell baseline, a searched BATCH_SIZE, today's reference cell memory, and the 1/N line (NT-422's QA) |
| [NT-425](#nt-425) | P2 | bug | implementer | in-progress | Sweep baselines: a resumed pre-NT-424 sweep's old trials read as lone, study drivers' parallel cells leave no mark, baselines across GPU regimes (NT-424's QA) |
| [NT-419](#nt-419) | P2 | bug | implementer | todo | The GPU regime record says `ok` when both samples found the GPU idle: flag an unloaded reading, and check on the real GPU that the warm-up reaches P0-P2 |
| [NT-420](#nt-420) | P3 | bug | implementer | todo | GPU regime record follow-ups: a warm-up failure aborts the link reading, `describe()` drops a top-level error, price-only cells pay the reading, a default bound at definition |
| [NT-416](#nt-416) | P2 | infra | implementer | done | Record the machine's GPU regime with every GPU run: the PCIe link under load and a synced-call latency (NT-415) |
| [NT-414](#nt-414) | P2 | bug | implementer-maths | done | The lr-range frozen check counts a metric's counter as a frozen variable: a sweep with a guard-zeroed step reads `frozen_moved` |
| [NT-413](#nt-413) | P3 | bug | implementer | todo | Machine-stopped runs: a signal for a configuration the machine stops every time, one row per trial for raw readers, the runner's flag, a resume log (NT-399 batch follow-ups) |

## Items

### NT-001

**CI unit job green again (red since fe4ba85)**

- **status:** done
- **priority / type / role:** P0 / bug / implementer
- **area:** .github/workflows/ci.yml, requirements-ci.txt, tests/, plotly/pandas-version-sensitive code in src/neural_trade/visualization and src/neural_trade/notebook
- **why:** The GitHub Actions 'ci' workflow fails on be93193 (run 36043324055) and fe4ba85 (run 36032011043), in the step 'Unit tests (CPU, no slow/gpu)'; lint passes; the last green run was 609d19e. Reproduced locally (2026-09-25) by emulating CI's plotly 5.24.1, which writes figure arrays as JSON lists (RUNBOOK 'CI': the `plotly5_lists` pytest plugin): `tests/test_viz_delta.py::test_no_empty_panel_and_size_budget_on_a_full_size_block` (1,295,932 > 600,000 chars) and `tests/test_viz_trading.py::test_size_budget_x0_dx_and_float32` (760,043 over its budget) fail; both pass under the local plotly 6.7.0. Other pins drift too (pandas 2.0.3 vs 2.3.3, scikit-learn 1.3.2 vs 1.7.2) and may hide further failures. Every item's definition of done needs CI green.
- **acceptance:** (1) The unit step writes junit XML and a failure step turns failed tests into `::error` annotations, so failing test names are readable without auth (checks API). (2) `requirements-ci.txt` matches the tested local env for plotly, pandas, scikit-learn and scipy (preferred: CI tests what the owner runs; TF stays 2.10.x), or the size budgets are measured version-independently; RUNBOOK 'CI' says which. (3) The `ci` workflow is green (lint, unit incl. coverage gates and CLI smoke) on the pushed head of `nt-001` and, after the merge, of `remediation/plan`. (4) Local fast suite and ruff still pass.
- **source:** GitHub Actions API (runs 36043324055, 36032011043); plan 'Definition of done' (CI + nightly green); requirements-ci.txt vs local plotly 6.7.0 / pandas 2.3.3
- **evidence (done 2026-09-28):** implemented by a remote session (PR #14, e3fd63e; D-033), merged as 6d01d11. The cause was wider than the 'why' says: 11 failures at 7785ec9 (8 jinja2 missing for `DataFrame.style`, 1 plotly 5 unable to load the plotly-6 notebooks, 2 size budgets). requirements-ci.txt now pins plotly 6.7.0, narwhals 2.20.0, pandas 2.3.3, scikit-learn 1.7.2, scipy 1.9.3 and jinja2 3.1.6 as the nt env (TF 2.10.1, numpy 1.23.5); the unit step writes junit.xml and failed tests become `::error` annotations; RUNBOOK 'CI' updated. QA PASS (all 4 criteria; annotation step simulated on a real junit file; local fast suite 697 passed, ruff clean). CI green: branch push run 36360621477, pull_request run 36362670048, and remediation/plan 6d01d11 run 36375717146 (lint, unit incl. coverage gates and CLI smoke). Follow-ups: NT-055, NT-056.

### NT-002

**Engine random null ignores position size (sized strategies are ranked against a costlier null)**

- **status:** done
- **priority / type / role:** P0 / bug / implementer
- **area:** src/neural_trade/strategy/strategies.py (RandomSignal), src/neural_trade/strategy/backtest.py (random_same_frequency, backtest), src/neural_trade/notebook/backtest_ui.py (matched_random_null), src/neural_trade/cli.py cmd_backtest, scripts/backtest_gate.py
- **why:** random_same_frequency (backtest.py:271-293) runs RandomSignal, which hard-codes Order size 1.0 (strategies.py:326). enhanced_multi_horizon sizes each position between 0.1 and 1.0 (strategies.py:147-148). After costs, return is mostly cost x size x trade count. So the 'random percentile' printed by 'neural-trade backtest' (cli.py:125-141) and by scripts/backtest_gate.py puts a sized strategy against a null that pays more costs. That number is wrong. The notebooks use the size-matched matched_random_null (backtest_ui.py:196-236), so the CLI and notebook paths give different ranks for the same run.
- **acceptance:** (1) RandomSignal has a field size_frac: float = 1.0 and uses it in its Order. (2) random_same_frequency passes size_frac = the mean decision size. It returns size_frac, random_p05_total_return, random_p95_total_return, random_mean_gross_return and percentile_gross_return. (3) matched_random_null is a thin wrapper over it. (4) New test: for a strategy with sizes < 1, every null trade's size equals the mean size, and the engine and notebook paths give an identical percentile_total_return on the same seeds. (5) The existing backtest and strategy tests pass, including assert_no_lookahead for all strategies.
- **source:** integration_todo.md trade_analytics requests (RandomSignal size_frac, random_same_frequency size_frac: carried over); verified in code 2026-09-25
- **evidence (done 2026-09-28):** branch nt-002, b0fd0cf, merged as a0fcc8e. `RandomSignal.size_frac`; `random_same_frequency` sizes the null by `_mean_fill_size` (mean of the clipped sizes of the opened positions) and returns size_frac, random_p05/p95_total_return, random_mean_gross_return, percentile_gross_return; `matched_random_null` is a one-call wrapper (`_Sized` removed: stale after the change, no effect: notebook outputs bit-identical on 147 probes and on notebook 02's run; D-029 evidence in QA's report); cli.py and scripts/backtest_gate.py unchanged (they call `backtest()`). tests/test_random_null.py (5 tests; 4 fail on ffb1b67). Synthetic no-edge fixture (800 bars, enhanced_multi_horizon, 207 trades, mean size 0.724): engine-path percentile 100 -> 23.3, equal to the notebook path. Full-size strategies' numbers unchanged (gate m6 test block: calibrated_quantile 120 trades, 95th percentile = runs/gates/m6/backtest.json). QA PASS (fast 702 passed, slow 13 passed, ruff clean). CI green on a0fcc8e (run 36377389290). Follow-ups: NT-057.

### NT-003

**Direction skill: pass the M3 direction clauses (AUC h1 > 0.52, val MCC h1 > 0.02, Gaussian readout MCC > 0)**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** The engine scorer's `direction_block` stores only the deadband-masked AUC (evaluation/report.py:123-137); m6 reads 0.5015 on all rows and 0.5239 masked, so (3) flips with the definition. Before the SPEC: add `auc_all_rows` to `direction_block` or reword (3) to the masked AUC and re-baseline; the SPEC names the metric key.
- **priority / type / role:** P1 / research / experimenter
- **area:** configs/default.yaml, src/neural_trade/models/gru_attention.py (direction heads and skip), src/neural_trade/losses/functions.py, an engine scenario spec (NT-026), runs/experiments/direction_v2/
- **depends on:** NT-026 (experiment engine), NT-031 (leaderboard), NT-032 (paired comparator)
- **why:** M3 fails on the final code (runs/gates/REPORT.md, m6): test AUC h1 0.5015 (0.5239 with the deadband mask), best-epoch val_dir_mcc_h1 0.0175 against the 0.02 threshold, and val_gauss_dir_mcc_h1 -0.0219. The latest default run (runs/20260924T182915Z-1aeff1c-dirty-af67ee43, batch 256, served epoch 19) scores test AUC h1 0.478 and MCC -0.034. The logreg_lags baseline scores 0.523 on the same block, and a logistic regression on trailing returns reaches about 0.56 on fold -1 (direction_v1 REPORT section 1). Identical GPU runs differ by 0.01-0.05 AUC, so no single run can decide. D-010's claim that batch 256 matches the batch-64 run m6 rests on one run. The research tracks run as scenarios through the engine (D-021), so this item waits for the engine, the leaderboard and the comparator instead of the frozen gate scripts (D-023).
- **acceptance:** (1) A pre-registered spec in runs/experiments/direction_v2/: one hypothesis and at most 3 variants, all within gru_attention (new architectures are out of scope), run as an engine scenario (NT-026). Batch 64 vs 256 is a candidate variant. (2) Variants are chosen on dev folds -3/-2 only, with at least 3 seeds each. (3) One judgement on fold -1 by the engine's scorer over the scenario's runs: averaged over the judgement seeds of (4) (at least 5), test AUC h1 > 0.52 on all 7,236 test rows, best-epoch log_val_dir_mcc_h1 > 0.02 and best-epoch log_val_gauss_dir_mcc_h1 > 0 (the M3 clauses). The mean AUC h1 is also >= the logreg_lags baseline on the same block (the M3 point-estimate clause). (4) Whether the model beats logreg_lags beyond the noise is the paired comparator's verdict (NT-032, D-025), with the minimum effect fixed in the spec. A verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history once NT-041 exists); at least 5 pairs (lead's reading of D-025, OPERATING_MODEL "Sweeps and pre-registered studies"). (5) REPORT.md lists per-seed, per-fold AUC with 80-bar block-bootstrap CIs, and the variants appear on the leaderboard (NT-031). A negative verdict meets the criteria when the report holds all of this. The Gaussian-readout clause depends on the price heads (NT-004): the SPEC may spend one variant on it, or state that the clause is judged with NT-004.
- **source:** runs/gates/REPORT.md (M3 FAIL); runs/experiments/direction_v1/REPORT.md sections 1, 4, 5; eval_report_test.json of 20260924T182915Z-1aeff1c-dirty-af67ee43; docs/DECISIONS.md D-010, D-021, D-025; owner Q&A 2026-09-28 (round 2: R2-R4 become engine scenarios)

### NT-004

**Price heads: a served delta with positive EV (M3 EV clause)**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** val_loss is evaluated on contiguous unshuffled val batches (data/datasets.py:29-38) and about 30% of it is batch-statistic terms, so they drive the served epoch (m6: epoch 14 served, epoch 6 without them): evidence for the checkpoint variant and NT-103. LOSS-10 is moot while LAMBDA_VOL is 0 (NT-117).
- **priority / type / role:** P1 / research / experimenter
- **area:** src/neural_trade/calibration/pipeline.py (delta shrinkage fit), src/neural_trade/training/trainer.py / callbacks (checkpoint criterion), src/neural_trade/models/gru_attention.py (price towers), an engine scenario spec (NT-026), runs/experiments/price_heads_v1/
- **depends on:** NT-026 (experiment engine), NT-031 (leaderboard), NT-032 (paired comparator)
- **why:** The M3 clause EV(delta) h1 > 0 (served) cannot pass while delta shrinkage sets beta_h1 = 0: the served delta is then exactly 0. In m6, served EV was 0.0000 (beta 0) and raw EV -0.6555. The latest run has betas h0 0.123 / h1 0.000 / h2 0.069, with raw EV h1 -0.061. The raw heads overfit. Early stopping watches the total val loss, which keeps improving through the direction and variance terms, so it cannot catch this (direction_v1 section 6). The beta fit is plain OLS clipped to [0, 1] (pipeline.py:222), and a few high-leverage points drive it: on cal, h0 beta goes from 0.212 to 0.155 without the top 0.5% |pred|, and h1 from 0.023 to negative.
- **acceptance:** (1) A pre-registered spec with at most 3 variants, run as an engine scenario (NT-026), for example early stopping / checkpoint on per-head val point loss, stronger tower regularisation, or a robust (trimmed or Huber) beta fit. Variants are chosen on folds -3/-2 x at least 3 seeds. (2) Judged once on fold -1: served EV(delta) h1 > 0 with beta_h1 > 0, on the mean over the judgement seeds (at least 5) and on every one of them, with the raw EV reported alongside. Any 'A beats B' claim in the report is the paired comparator's verdict (NT-032, D-025). A verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history once NT-041 exists); at least 5 pairs (lead's reading of D-025, OPERATING_MODEL "Sweeps and pre-registered studies"). (3) CalibrationPipeline records both the OLS beta and any robust beta in pipeline_meta.json (unit test). (4) Report at runs/experiments/price_heads_v1/REPORT.md, and the variants appear on the leaderboard (NT-031). A negative result meets the criteria when the report is complete.
- **source:** runs/gates/REPORT.md (M3, m6: EV served 0.0000, raw -0.6555); runs/experiments/direction_v1/REPORT.md section 6; integration_todo.md delta 'calibration/pipeline.py (finding 4)'; owner Q&A 2026-09-28 (round 2)

### NT-005

**Cost-aware trading: an edge per trade above the 26 bps round trip**

- **status:** done (2026-09-29), acceptance (b), the negative result: runs/experiments/strategy_study_v1/REPORT.md (SPEC e2b0b74 before scoring; 9 reference-scenario cells at 82a848f, 0.56 GPU-hours; rescore runs/scenarios/reference_default/rescore/strategy_study_v1-20260929T095605Z at 6aa7aaf). 12 candidates (volatility targeting, regime stand-aside, net-edge Kelly, edge over cost, variance-gated TA, the incumbent) and 8 EWMA twins: none passes the guard-rails, all 12 lose on dev; winner always_flat. Every discrete candidate's gross edge per trade has its 80-bar block-bootstrap 95% CI below 26 bps (largest mean +4.4 bps); the incumbent calibrated_quantile is the worst of 20 (-62% per dev block, +0.47 bps gross per trade on 2,357 trades). The EWMA twin beats the model's sigma for vt and rs. QA PASS on 981cc1e (rescore bit-identical on rebuild, guard-rails recomputed independently). The default strategy is left to the owner (STATUS). Leaderboard and comparator: NT-076's rescore leaderboard stood in for NT-031; no A-beats-B claim is made, so NT-032 was not needed. Research: docs/research/2026-09-29-strategy-architectures/.
- **priority / type / role:** P1 / research / experimenter
- **area:** src/neural_trade/strategy/strategies.py (new or re-knobbed strategy), configs/strategies/, an engine scenario spec (NT-026), runs/experiments/trading_costs_v1/
- **depends on:** NT-002, NT-007, NT-026 (experiment engine), NT-031 (leaderboard), NT-032 (paired comparator)
- **why:** No strategy has made money after costs. In gate m6, calibrated_quantile made 120 trades: gross +4.1% (the same as buy-and-hold), net -23.4% after 26 bps per round trip (the reference setup's default costs, 13 bps per side). In the latest notebook run, calibrated_quantile made 147 trades, liberal 58 and enhanced_multi_horizon 0. Trades almost never move in their favour by more than the 0.26% round-trip cost, and on the reference setup a 15-minute move has a standard deviation of about 21 bps (direction_v1 REPORT section 5).
- **acceptance:** Either (a) a registered strategy whose knobs are fixed on the cal block or dev folds only, with all of these on test: net total return > 0 after the default costs (fee 10 + half-spread 1 + slippage 2 bps per side) on fold -1; size-matched random-null percentile (after costs) >= 95; and net > 0 on at least 2 of 3 walk-forward folds. Or (b) a negative-result report at runs/experiments/trading_costs_v1/REPORT.md with, per strategy and horizon, the mean gross edge per trade in bps and its 80-bar block-bootstrap 95% CI against the 26 bps cost, and the break-even round-trip cost. In both cases: a pre-registered spec with at most 3 variants (for example: enter only when |expected move| > cost + k x sigma; longer holds; fewer trades), run as an engine scenario (NT-026) and shown on the leaderboard (NT-031); any 'A beats B' claim in the report is the paired comparator's verdict (NT-032, D-025).
- **source:** runs/gates/REPORT.md 'Reading' (Trading); README status; notebooks/02_backtest.ipynb saved outputs; runs/experiments/direction_v1/REPORT.md section 5; owner Q&A 2026-09-28 (round 2)

### NT-006

**Physics-term ablation re-run on the current trainer, pre-registered under D-025**

- **status:** todo (2026-10-03): the owner approved the re-run, about 7-10 GPU-hours at the 2026-09-25 estimate (D-052). Not started. It still needs a SPEC before any GPU time.
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Depends also on NT-126 (vac_overflow gradient) and NT-135 (HD statistic). vacuum_overflow divides by residual^2 + 1e-8 (losses/functions.py:574-592); unreachable on BTC (residual about 0.7 scaled), sits at about lambda in the gate runs and is 0 at eval; the v2 SPEC states this.
- **priority / type / role:** P1 / research / experimenter
- **area:** an engine scenario spec (NT-026), a new v2 criteria file under configs/, runs/ablations/ablate_physics_v2-full/, notebooks/05_compare_runs.ipynb (ABLATION_DIR)
- **depends on:** NT-026 (experiment engine), NT-032 (paired comparator); owner approval of the GPU time, given 2026-10-03 (D-052; the 2026-09-25 estimate was 7-10 GPU-hours, over the 3-hour cap, and has not been remeasured); NT-009 (disk); soft: NT-037 (so the grid logs per-term contributions and gradient health; it absorbed NT-012)
- **why:** ablate_physics_v1-full ran at commit 6dec27a, before 53c0df2 (D-011), so every cell was scored on its last epoch, not the best-validation one. It also ran before the batch-256 default. The family verdict is INCONCLUSIVE: its variance VALUE (CRPSS +0.0056, var/err^2 Spearman +0.0364) is withdrawn by the h1 direction-AUC guard-rail breach (-0.0119 against tolerance 0.01). No single term reaches VALUE. The pre-registered rule for INCONCLUSIVE is 'add seeds'. D-025 supersedes v1's verdict rule for new studies: a paired test over (seed, fold) pairs plus a pre-registered minimum effect, with guard-rails judged by the same test instead of a point tolerance. v1 stays the record under its own criteria (D-003).
- **acceptance:** (1) A SPEC committed before any GPU time: per term and for the family, the metrics, the minimum effects and the guard-rails, all judged by the paired comparator (NT-032); one condition per term plus the family (the ablation exception to 'at most three variants', OPERATING_MODEL "Sweeps and pre-registered studies"; D-003); the GPU-time estimate. A verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history once NT-041 exists); at least 5 pairs (lead's reading of D-025). configs/ablation_criteria.yaml (v1's criteria) is unchanged; v2's criteria are a new file. (2) The grid runs as an engine scenario (NT-026); every cell completed, and each run's status.json has weights_epoch (trained at a commit >= 53c0df2). (3) runs/ablations/ablate_physics_v2-full/ is committed with report.md and the summary files the engine writes (per NT-010's policy). (4) report.md gives per-term and family verdicts from the paired comparator, the guard-rail results by the same test, and v1's verdicts beside them for reference. (5) Notebook 05 points ABLATION_DIR at v2 and is re-executed per D-013.
- **source:** runs/ablations/ablate_physics_v1-full/report.md; docs/DECISIONS.md D-003, D-011, D-024, D-025; computed task thread (3); owner Q&A 2026-09-28 (round 7)

### NT-007

**Owner decision: which delta the strategies read (served beta-shrunk vs raw heads)**

- **status:** done (2026-10-03): the owner chose raw heads for coherence and the served delta for size (D-051). The d1 > 0 entry rule stays on the served delta. The code is NT-115, not this item.
- **priority / type / role:** P1 / owner-decision / owner
- **area:** src/neural_trade/strategy/signals.py (SignalFrame.build: magnitude_coherent, direction_aligned), src/neural_trade/strategy/strategies.py (EnhancedMultiHorizonStrategy entry d1 > 0, INCOH exit, TP sizing; LiberalStrategy TP sizing)
- **why:** SignalFrame.build (signals.py:90-92) computes magnitude_coherent and direction_aligned on the served deltas, where served = beta x raw. The served ordering therefore mostly reflects the beta ratio: magnitude_coherent is true on 7.2% of test bars on served deltas vs 56.2% on the raw heads, and it drove INCOH exits on 42 of 53 enhanced_multi_horizon trades. A verifier estimated 209 trades and 110 INCOH exits on the raw heads. With beta_h1 = 0 (the latest run), enhanced_multi_horizon needs served d1 > 0 to enter (strategies.py:147), so it cannot trade at all (notebook 02: 0 trades). direction_aligned then only means 'P(up) <= 0.5'. Changing this changes trading behaviour, which the operating model escalates to the owner.
- **acceptance:** (1) docs/DECISIONS.md has an entry with the choice (served, raw heads, or served / beta) and its scope: magnitude_coherent, direction_aligned, the enhanced_multi_horizon d1 entry rule and take-profit sizing, and liberal take-profit sizing. (2) If behaviour changes, an implementer item exists whose acceptance includes a test in tests/ pinning the new rule, and before/after trade and INCOH counts on the reference run.
- **source:** integration_todo.md (delta, confidence, tables: finding 23 / 23d owner decision); fix_results.json tables finding 5; final session message 'Decisions for you: Strategy exits'

### NT-008

**Owner decision: merge remediation/plan into master**

- **status:** todo (2026-10-03): the owner said not yet (D-054). master stays untouched.
- **priority / type / role:** P1 / owner-decision / owner
- **area:** git (master), .github/workflows/nightly.yml
- **depends on:** NT-001
- **why:** master still holds the pre-remediation code. GitHub runs scheduled workflows only from the default branch, so nightly.yml (slow, data and notebook tests plus the smoke ablation) has never run: the Actions API lists 0 scheduled runs, and nightly is not even registered as a workflow. The Definition of Done's 'nightly green' therefore cannot be met. D-004: merging into master is the owner's decision.
- **acceptance:** (1) The owner's answer is recorded in docs/DECISIONS.md. (2) If yes: master contains the remediation/plan HEAD through a merge with no history rewrite, and the nightly workflow has at least 1 completed run on master. Its failures, if any, are filed as backlog items.
- **source:** plan 'Definition of done' (CI + nightly green); GitHub Actions API (workflows list, scheduled runs = 0); docs/DECISIONS.md D-004

### NT-009

**Disk: C: nearly full; resolved by moving the project to D: (D-030)**

- **status:** done (2026-09-29): moved to D:/neural_trade and verified (acceptance 1-4, 2026-09-28); the owner closed (5): "ignore c copy" (D-038): the C: copy is left as it is and not deleted. The local 2017-2025 data file stays (VISION "The reference setup").
- **priority / type / role:** P1 / owner-decision / owner
- **area:** machine: C: and D: drives; the repo, its untracked runs/, the sibling worktrees neural_trade_gates and neural_trade_ablation, the editable install in the nt env, the Claude memory folder; docs/RUNBOOK.md, CLAUDE.md
- **why:** C: had 6.0 GB free (98% used) on 2026-09-25. The Docker WSL image (C:\Users\Step\AppData\Local\Docker\wsl\disk\docker_data.vhdx) is about 116-119 GB and belongs to the owner's other project. During the review, C: reached 0 bytes, and pytest, git index writes and figure renders all failed. GPU grids, Optuna studies, notebook executions and renders need headroom. The owner's answer (owner Q&A 2026-09-28, rounds 5b and 6): move the whole project to D: (repo with its untracked runs, both sibling worktrees, the editable install re-pointed with `pip install --no-deps -e .`, the Claude memory carried); runs, the Optuna studies and the run index live in the repo on D:; after the owner confirms the D: copy works, the lead deletes the C: copy (repo and both worktrees) only on the owner's explicit go-ahead. The local 2017-2025 file stays: Bitcoin_BTCUSDT.csv (291 MB, git-ignored, 2017-01-01 to 2025-09-29), used for walk-forward folds over months (NT-041).
- **acceptance:** (1) The repo (with its untracked runs), the two sibling worktrees and the Claude memory folder are on D:, and `git worktree list` run in D:/neural_trade shows every worktree at an existing D: path. (2) In the nt env, `python -c "import neural_trade; print(neural_trade.__file__)"` prints a path under D:/neural_trade/src. (3) On D:, the fast suite passes and scripts/notebooks/check.py passes. (4) docs/RUNBOOK.md and CLAUDE.md give the D: paths. (5) The C: copy is kept: after the owner confirms the D: copy works, the lead deletes the C: copy (repo and both worktrees) only on the owner's explicit go-ahead.
- **source:** integration_todo.md (ENVIRONMENT notes in training, misc, tables); memory neural-trade-env; df on 2026-09-25; owner Q&A 2026-09-28 (rounds 5b, 6); docs/DECISIONS.md D-030

### NT-010

**Every cited number links to a tracked run (run-tracking policy, clean git status)**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** .gitignore, runs/, a checker script or test, docs/RUNBOOK.md
- **why:** git status is never clean after a session. 7 notebook run dirs, the ablation's cells/, logs/ and runs/, and direction_v1's logs/ and runs/ are untracked, while the session protocol requires a clean tree. The saved notebook outputs and docs/STATUS.md cite runs, for example 20260924T182915Z-1aeff1c-dirty-af67ee43 (4.5 MB), whose directories exist only on this machine. The status numbers now live in docs/STATUS.md (the README links to it, README.md:25), and nothing checks that each of them cites a run id. This is a Definition of Done gap: 'every reported number links to a run'.
- **acceptance** (tightened 2026-09-28 by the lead: every non-heavy run file is tracked, so one rule keeps git status clean; measured on the 2026-09-28 tree: 1,060 light files, 48 MB raw, about 15 MB compressed, one-off; all 91 cited run ids resolve to a directory): (1) docs/RUNBOOK.md states the run-tracking policy: in a run directory (a directory under runs/, at any depth, whose name starts with a run id `YYYYMMDDTHHMMSSZ-<sha7>[-dirty]-<hash8>`), every file is tracked except the ignored heavy artefacts (weights `*.h5`, `*.joblib`, `*.pkl`, `*.npz`, `*.parquet`, `tb/`) and the experiment log folders (`runs/ablations/*/cells/`, `runs/ablations/*/logs/`, `runs/experiments/*/logs/`); it names the tracked files (config.yaml, meta.json, status.json, env.json, metrics.jsonl, eval_report_*.json/md, training_log.csv, indicator_params_history.csv, period_init.json, artifacts/meta.json, artifacts/config.yaml, artifacts/calibration/*.json, result.json) and says how a new run's light files are staged (the checker's list mode, explicit paths; never `git add runs`). (2) .gitignore implements it: a test copies the repo's .gitignore into a tmp git repo with a fake run directory holding each heavy kind and each light kind, and `git status --porcelain --untracked-files=all` there lists exactly the light files. (3) `scripts/check_run_evidence.py` finds every run id cited in docs/**/*.md, README.md, runs/**/REPORT.md, runs/**/report.md, runs/**/summary.md and the saved notebook outputs (notebooks/*.ipynb), resolves each to its run directory, and exits 0 only when, for each: git tracks at least config.yaml and meta.json in that directory, and, if the directory exists on disk, no light file in it is untracked. Otherwise it exits 1 and names each failing run id, a file that cites it and the missing paths; a cited id with no directory in git or on disk fails. `--list-untracked` prints the untracked light files of the cited runs, one repo-relative path per line. (4) Tests with fixture git repos in tmp_path: a fixture docs/STATUS.md citing a run whose light files are untracked fails, one citing a tracked run passes; citations in a notebook output and in a runs/**/report.md are found; a cited id without a directory fails; heavy files never count as missing. (5) A fast-suite test runs the checker on the real repo, so CI enforces it; it fails on `nt-010` until the lead stages the light files after the merge (git refuses a merge that would overwrite the main checkout's untracked run files), and passes locally and in CI after that commit. (6) The fast suite (apart from (5) on the branch) and ruff pass. (That every STATUS number cites a run id is ROADMAP R1's exit, which the lead ensures in step 7.)
- **source:** plan 'Definition of done' (every reported number links to a run); git status at session start; docs/OPERATING_MODEL.md session protocol (clean tree)
- **evidence (done 2026-09-29):** branch nt-010, b0be1d1, merged as 4e679cf; the lead staged the light files in 349b168 (1,060 files, 48.3 MB raw, 14.9 MB on disk in git) and updated the docs in b59eafb. scripts/check_run_evidence.py: 112 cited run ids in 10 files (not 91: runs/experiments/direction_v1/summary.md cites 21 more), all tracked; 9 tests in tests/test_run_evidence.py, including the real-repo test (failed on b0be1d1 in CI run 36377609475, passes at b59eafb). Main checkout: git status empty; 1,612 files under runs/ = 1,122 tracked + 490 ignored (h5, joblib, npz, cells/, logs/). QA PASS (fast 714 passed, ruff clean; shallow-clone check passes). Follow-ups fixed by the lead: CLAUDE.md step 2 (uncited runs), RUNBOOK (result.json location). Not enforced (P3, for the backlog): partial citations such as '20260924T182915Z' alone.

### NT-011

**Notebook output policy: remove nbstripout (it contradicts D-013)**

- **status:** done (2026-09-25, lead edit in a0edba7; checked by the setup QA pass): `git check-attr filter notebooks/01_train_and_monitor.ipynb` reports unspecified; no nbstripout hook; the pre-commit header no longer mentions it; D-013 cites NT-011.
- **priority / type / role:** P2 / infra / implementer
- **area:** .gitattributes, .pre-commit-config.yaml, docs/DECISIONS.md D-013
- **why:** .gitattributes marks *.ipynb with filter=nbstripout, and .pre-commit-config.yaml runs the nbstripout hook. Its header tells every clone to run 'nbstripout --install'. D-013 (owner) requires notebooks to be committed with real outputs, and tests check the saved outputs (tests/test_notebooks_thin.py::test_saved_training_dashboards_mark_each_chance_band_edge_in_its_horizon_colour, tests/test_viz_variance.py::test_saved_notebook_outputs_carry_the_current_encoding). A future session that follows the pre-commit instructions would strip every output on its next commit.
- **acceptance:** (1) 'git check-attr filter notebooks/01_train_and_monitor.ipynb' reports 'unspecified'. (2) .pre-commit-config.yaml has no nbstripout hook, or its hook excludes notebooks/. (3) The install comment in its header no longer mentions nbstripout. (4) D-013 cites the change.
- **source:** .gitattributes line '*.ipynb text eol=lf filter=nbstripout'; .pre-commit-config.yaml; docs/DECISIONS.md D-013; plan B7 (superseded by D-013)

### NT-012

**Training logging: per-term loss contributions, gradient max and clip counts, deadband sample counts**

- **status:** dropped (2026-09-28): absorbed into NT-037 (per-run gradient health), whose acceptance carries these criteria.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/training/custom_model.py (_update_diagnostics, train_step), src/neural_trade/core/outputs.py (LossComponents), src/neural_trade/losses/functions.py, src/neural_trade/metrics/tf_direction.py, src/neural_trade/telemetry/epoch_logger.py, src/neural_trade/visualization/training_dashboard.py
- **why:** (1) coherence_penalty is computed (losses/functions.py:593) but not logged. The loss stack therefore draws an inferred 'other: coherence (not logged)' band (training_dashboard.py:98), and it repeats the 0.1 factors of custom_loss by hand. (2) Only the epoch mean of the pre-clip global gradient norm is logged (custom_model.py:475; tf_direction.py:92-94). There is no per-group maximum and no count of steps clipped at GRAD_CLIP_NORM. (3) The direction chance bands use n_val // steps, although 11-17% of validation samples (19-26% on test) sit inside the deadband and are not scored (training_dashboard.py:1133 says so).
- **acceptance:** A 1-epoch smoke run's metrics.jsonl rows contain: (1) contrib_point, contrib_trend, contrib_dir, contrib_nll, contrib_crps, contrib_soft_ece, contrib_vol, contrib_reg and coherence_penalty, for train and val_. Their sum equals loss / val_loss within 1e-4 relative (test). (2) Train-only grad_norm_max_main, grad_norm_max_indicator, grad_clip_steps_main and grad_clip_steps_indicator. (3) val_dir_n_h0/h1/h2, equal to DirectionStats.mask_sum. For such a run, the training dashboard has no 'other: coherence (not logged)' trace, the gradient panel draws the maximum with the clip count in the hover, and the direction chance bands use val_dir_n // steps (tests in tests/test_viz_training.py). Older runs without these keys still render. tests/test_custom_loss.py and tests/test_telemetry.py pass.
- **source:** integration_todo.md training requests (findings 38, 106b, NEW val_dir_n); fix_results.json training findings 2/3 declined; grep 'not logged' in src

### NT-013

**Evaluation report: realised-vol variance baseline and honest baseline verdicts**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** The var/err^2 Spearman boot_z (BLOCK 80; report.py:370-381, metrics/statistics.py:230) gives 27-31% false 'beats' at a nominal 5% under persistent sigma. Add: batch means over K=10 contiguous chunks against t9, a seeded test of >= 200 draws (h 15) with false rejections <= 0.08. No realized_vol baseline exists (evaluation/baselines.py:26).
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/evaluation/baselines.py, src/neural_trade/evaluation/report.py (variance_block, beats_baseline, to_markdown _md_baselines), src/neural_trade/visualization/analytics_tables.py (baseline_table caption)
- **why:** (1) The only variance baseline is const_var. For a constant sigma its var/err^2 Spearman is stored as 0.0000 (report.py:188-189), so every report prints 'beats (boot z +6.96)' for it by construction (eval_report_test.md of 20260924T182915Z, line 133). (2) The variance figure already compares against a trailing realised-vol baseline that the report does not have (finding 41, report half). (3) The report tests 78 baseline cells at 5% each with no multiplicity note, so about 4 pass by chance. The only 'significantly worse' cell (logreg_lags Brier h2, z -2.07) depends on the lag choice.
- **acceptance:** (1) RELEVANT['realized_vol'] = ('variance',). BaselineSet.fit fits k_h = sqrt(mean(err^2 / u^2)) on train, with u from calibration.conformal.interval_scale('realized_vol'), and predict gives a per-sample sigma = k_h x u_h (pf accepts per-sample sigma arrays). Reports on a frame with X_raw carry realized_vol rows for crps, nll, pit_ks, coverage90 and the Spearman (test). (2) const_var's Spearman cell prints n/a and is left out of beats_baseline (test). (3) to_markdown and the baseline_table caption state how many cells were tested and how many false passes to expect at 5%, or add a Holm/BH-adjusted flag (test on the text).
- **source:** integration_todo.md variance requests (finding 41, report half) and tables verifier remaining (multiplicity); fix_results.json variance finding 41 partial

### NT-014

**Evaluation report: stored bootstrap intervals, n/a for constant readouts, low-memory confidence gap**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** crpss_ci at BLOCK 80 is about 1.5x too narrow: use NT-013's batch-means method; confidence_gap still builds [n_boot, n] indexes (report.py:193-205). coverage90_ci at 80 is conservative and can stay.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/evaluation/report.py (direction_block, variance_block, confidence_gap, gauss_direction at beta = 0), src/neural_trade/experiments/compare.py (_flat), src/neural_trade/visualization/comparison.py
- **why:** (1) eval_report_test.json stores no intervals (no *_ci keys), so runs_comparison_figure falls back to N/steps analytic intervals, which a verifier measured as about 1.6-1.75x wider than a block bootstrap. CRPSS has no interval at all. (2) At beta = 0 the JSON keeps gauss_direction auc 0.5 and pred_up_rate 0, and compare._flat reads gauss_direction rather than gauss_direction_raw. A run comparison of gauss_direction/auc therefore shows a constant as a measured 0.5 with an interval. comparison.py flags only delta metrics with '0 (β=0)'. (3) report.confidence_gap builds [n_boot, n] index arrays (report.py:199-211), about 1 GB at a month of 1-minute bars.
- **acceptance:** (1) direction_block stores auc_ci and mcc_ci, and variance_block stores coverage90_ci and crpss_ci, each as [lo, hi] from the moving-block bootstrap (BLOCK = 80). runs_comparison_figure draws them (test). (2) At beta = 0, gauss_direction metrics are null in the JSON, compare._flat exposes gauss_direction_raw, and the comparison figure shows n/a with the reason (test). (3) confidence_gap gives the same gaps and CIs as the current code on a fixed seed with O(n_boot x n / block) memory, for example by reusing analytics_confidence._boot_plan / _resample_sums (test).
- **source:** integration_todo.md misc (report.py block-bootstrap CIs, finding 16), confidence (confidence_gap memory), direction (auc_ci); fix2_results.json report_tables requests (gauss_direction at beta = 0)

### NT-015

**One overlap-aware interval toolkit in the shared statistics module (reliability bands, PIT band per bin)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** the shared statistics module of NT-027 (today src/neural_trade/visualization/stats.py), analytics_direction.py, calibration_plots.py, analytics_variance.py, analytics_delta.py, analytics_confidence.py, analytics_common.py
- **depends on:** NT-027 (one metrics and statistics module)
- **why:** D-012 sets the convention, but the figures implement it differently. (1) Reliability bands are HAC with lag = horizon in the calibration explorer (calibration_plots.py:6) and 80-bar clusters in the direction figure; on the same notebook 04 h1 bins the half-widths differ by up to about 25%. (2) The direction figure's AUC CI, chance band and DeLong test use n/steps (1.4-1.9x wider than a block bootstrap), while its reliability bars use clustered SEs. (3) The variance figure's PIT noise band uses the mean overlap factor over all bins (analytics_variance.py:473). For the edge bins, where a U-shape is read, that is too narrow: the edge bins need about ±0.22-0.30, the drawn band is ±0.15-0.18. (4) The helpers (lrv_factor, circular block bootstrap, Newey-West variance of a mean, skill_half_width, design_effect, cluster_mean_ci) live in figure modules. (5) analytics_common._binned (i.i.d. SE) has no caller left. NT-027 creates the one statistics module these helpers move into.
- **acceptance:** (1) Those helpers live in the shared statistics module of NT-027 with unit tests, and the figure modules import them from there. (2) calibration_plots.reliability_table and the direction figure's reliability rows call one function and give identical half-widths on the same input (test). (3) Variance row 2 draws a per-bin PIT band as step lines, and a test asserts that the edge-bin half-width is >= the centre-bin one on overlapping heavy-tailed data. (4) Each figure's subtitle names its interval method. (5) analytics_common._binned is removed. (6) Notebooks re-executed and changed figures rendered, per D-013.
- **source:** integration_todo.md direction (convention decision, stats.py helper), delta (promote helpers), variance (noise-band convention; verifier remaining: PIT per bin), misc (shared reliability-band helper); fix_results.json variance new_problems

### NT-016

**Backtest data: trade info columns, entry tiers, per-side summary statistics**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Correction to (2): Liberal's low tier never trades: the low-tier `else` (strategy/strategies.py:270-271) is followed by an early return under the same conditions (:272-273). Remove `low_quality_threshold_increase` under D-029 before any search space includes it.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/strategy/backtest.py (BacktestResult.trades_frame), src/neural_trade/strategy/strategies.py (LiberalStrategy, EnhancedMultiHorizonStrategy), src/neural_trade/strategy/performance.py (summarize), src/neural_trade/notebook/backtest_ui.py (trade_stats)
- **why:** (1) trades_frame drops Trade.info (backtest.py:146), so tp1_offset and the entry confidence of each trade are lost to analysis. (2) Liberal's entry tier (high / standard / low quality, strategies.py:201-207) is not recorded, so there is no per-tier breakdown. (3) summarize() lacks avg_win, avg_loss, expectancy, n_long, n_short and gross/net long/short. backtest_ui.trade_stats recomputes them for the notebooks only, so CLI and ablation summaries do not have them.
- **acceptance:** (1) trades_frame has info_<key> columns (e.g. info_tp1_offset, info_confidence). An optional signals= argument joins the decision-bar context: conviction, strength, avg_confidence, agreement, delta_h1, sigma_h1. (2) Order.info['tier'] is one of 'high', 'standard', 'low' for liberal and enhanced_multi_horizon entries (test). (3) summarize() returns the 9 keys, equal to trade_stats on a reference backtest (test), and trade_stats becomes a thin wrapper. (4) The existing strategy and backtest tests pass, including assert_no_lookahead for every registered strategy.
- **source:** integration_todo.md trade_analytics requests (finding 25: trades_frame info_*, liberal tier, summarize keys); fix_results.json trade_analytics finding 25 partial

### NT-017

**Owner decision: licence**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-03): the owner chose MIT (D-056). LICENSE is that text and the README points at it. QA has not passed the file, so the item is not done.
- **priority / type / role:** P3 / owner-decision / owner
- **area:** LICENSE, README.md 'Licence' section
- **why:** There is no LICENSE file. README 'Licence' says the choice belongs to the repository owner, and the plan's B16 lists a LICENSE. Nothing is blocked by it, but the repository is public on GitHub without terms. The owner left the licence open (owner Q&A 2026-09-28, round 9); the lead lowered it to P3 because the MVP audience, the owner and a few reviewers, does not need one (D-019).
- **acceptance:** A LICENSE file exists at the repo root, or docs/DECISIONS.md records 'no licence (all rights reserved)'. The README 'Licence' section matches.
- **source:** README.md 'Licence'; plan B16 / layout (LICENSE); owner Q&A 2026-09-28 (round 9)

### NT-018

**Notebook package UX: explorer window slider with presets, widget-state policy, stable saved outputs**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** The explorers fit knobs and calibration only on the test block (notebook/backtest_ui.py:192-221, :262; calibration_ui.py:55, :127). Add a block argument ('val' now, dev folds via the engine), default the widgets to it, label test views as NT-031 (5). Before NT-034.
- **priority / type / role:** P3 / feature / implementer
- **area:** src/neural_trade/notebook/backtest_ui.py (widget, summary_frame), src/neural_trade/notebook/calibration_ui.py (refit table), src/neural_trade/notebook/_display.py, scripts/notebooks/execute.py, docs/RUNBOOK.md
- **why:** (1) The backtest widget has no window control: detail views exist only as static cells (notebook 02 cell 4, notebook 03). (2) Saved notebooks carry ipywidgets state (01: 157 kB, 02: 627 kB, 04: 96 kB), because execute.py stores it by default. The interactive controls do not work without a kernel, and old state once reopened as 20 px slivers. (3) summary_frame puts the random null's mean Sharpe next to the strategy's; with negative returns Sharpe rewards variance (liberal read as the 100th Sharpe percentile against the 24th return percentile). (4) calibration_ui.refit's 'ECE raw' / 'ECE calibrated' columns use different bins than the reliability plot. (5) _display.mime_bundle's text/plain for a Styler is repr() with a memory address (line 24), so saved outputs differ between runs.
- **acceptance:** (1) BacktestExplorer.widget() has an IntRangeSlider window plus a preset Dropdown ('whole block', 'steepest fall', 'worst trade', 'last 600') that calls trading_dashboard.detail_window, with no plotly rangeslider (headless test). (2) The widget-state policy is decided and written in docs/RUNBOOK.md, and execute.py implements it: either metadata.widgets is stripped, or a check confirms the saved views reopen correctly and hold no figure payload that is already a cell output. (3) summary_frame drops or explicitly labels the null's mean Sharpe (test). (4) The refit table's ECE columns name their binning, or equal-count ECE columns are added (test). (5) text/plain for a Styler contains no memory address (test).
- **source:** integration_todo.md trading_dashboard (#28 IntRangeSlider with presets, store_widget_state), trade_analytics verifier remaining (summary_frame Sharpe), direction requests (calibration_ui ECE columns); fix2_results.json trades requests (_display.py); computed task thread (8)

### NT-019

**Training-record figures polish (training_dashboard.py, indicator_evolution.py)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/training_dashboard.py, src/neural_trade/visualization/indicator_evolution.py
- **why:** Verifier leftovers the fix rounds did not address; each was confirmed in the current code. The static headings still say '(shade: …)' where no band is drawn (training_dashboard.py:73-75). _ECE95 = 2.47 is about 5-7% tight for 2.7-3.0 effective bins (line 138). The live overfitting flag uses an i.i.d. OLS t, so about 11% of pure-noise runs raise it at some epoch. HD and vac overflow are told apart by lightness only. A weights_epoch beyond the logged rows is clipped silently (line 283). indicator_evolution prints 'key = copy: start' even when no start is known (line 764), and empty panels keep plotly's default heading style.
- **acceptance:** (1) The Brier, ECE and PIT-KS headings drop '(shade: …)' when no horizon has a chance range (test with n_val = 90). (2) The ECE 95% level is derived from the effective bin count or the logged P(up) spread (test). (3) The overfitting flag gives <= 5% false alarms in a 300-run pure-noise simulation (test), for example by requiring 2 consecutive epochs or using a HAC standard error. (4) vac overflow and HD use different marker symbols. (5) A weights_epoch beyond the logged rows gives a warning tile instead of being clipped. (6) The indicator subtitle leaves out 'key = copy: start' without a start, and empty panels use the drawn panels' bold left-aligned heading. Tests in tests/test_viz_training.py and tests/test_viz_indicators.py.
- **source:** integration_todo.md training verifier remaining (minor items), indicators verifier remaining (optional polish); fix_results.json training/indicators new_problems

### NT-020

**Head-analytics figures polish at notebook widths (analytics_direction/delta/confidence, analytics_tables)**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Widen (4): the confidence and coherence subtitles always say 'calibrated P(up)' (analytics_confidence.py:554, :859; use `calibration_applied`, analytics_direction.py:114); the delta and variance figures ignore `frame.meta['delta_raw']` (analytics_delta.py:320-321, analytics_variance.py:201), not only `analytics_tables._raw_or` (:107-108). One resolver for all.
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/analytics_direction.py, analytics_delta.py, analytics_confidence.py, analytics_tables.py, evaluation/frame.py (optional times)
- **why:** Verifier leftovers, confirmed in the current code. Direction figure: at 900 px the row-2/3 titles overlap and the scorecard's last row is cut, because _WRAP_PX = 40 is fixed (analytics_direction.py:53); the cal block's extreme y tick sits in the panel corner. Delta figure: the table's last row label clips below about 1,050 px (analytics_delta.py:804); ticks fall inside the shaded clip margins; the no-raw footer asserts β unconditionally (line 850). Confidence figure: the NEUTRAL reference ticks on MUTED bars have about 1.2:1 contrast (TICK, analytics_confidence.py:43); the 'same sign' swatch matches only the 'all 3' bar; the majority line is not labelled as this block's hindsight rate; at 1100 px subtitle line 3 and the row-3 heading clip. analytics_tables._raw_or ignores frame.meta['delta_raw'] (line 107), unlike report._resolve_raw. The rolling x axes are 'hours into the block' because PredictionFrame has no timestamps.
- **acceptance:** Rendered at 900 and 1000 px (scripts/notebooks/render.py): (1) direction: no overlapping titles, the scorecard's last row fully visible, no y tick in the row-2 corner on the cal block. (2) delta: the last table row label is not clipped; no tick or gridline inside a shaded margin; the footer is hedged ('if these are the served deltas…'). (3) confidence: reference ticks with contrast >= 3:1 against their bars; the 'same sign' swatch removed or relabelled; the majority line labelled 'this block's majority (hindsight)'; nothing clipped at 1100 px. (4) analytics_tables._raw_or falls back to frame.meta['delta_raw'] / delta_scale (test). (5) Optional: rolling rows show dates when the frame carries times. Notebooks re-executed per D-013.
- **source:** integration_todo.md direction/delta/confidence verifier remaining; tables verifier remaining (_raw_or); fix2_results.json confidence requests (1100 px clipping); delta requests (PredictionFrame timestamps)

### NT-021

**Trading figures polish (trading_dashboard.py, trade_analytics.py)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/trading_dashboard.py, src/neural_trade/visualization/trade_analytics.py
- **why:** Verifier leftovers, confirmed in the current code. The long-view P(up) band key is about 60 characters (trading_dashboard.py:455-456), which pushes the legend left and cuts 'decided short' at 1000 px. TP/stop text labels overlap each other and the markers when trades cluster (lines 384-399), and there is no collision rule. The P(up) panel does not say whether the values are calibrated. The entry hover has no TP1 (_levels_text, lines 139-142), although liberal and enhanced store info['tp1_offset']. 'avg confidence' is not named as mean exp(-var_h / var_scale) (line 485). The trade-analytics 'sign right' readout has no chance CI (line 524). The cumulative 'gross' line uses the reference-line dash (line 364). A single-trade figure draws an empty cumulative panel (mode='lines'). The comparison titles run together at 900 px (line 656).
- **acceptance:** (1) The full-block P(up) legend fits at 1000 px, checked by a legend-text-length test. (2) TP/stop labels never overlap another label or marker, with a test on the liberal bars 6850-6870 of the reference run. (3) The panel title reads 'Calibrated P(up)' when calibrated=True. (4) The entry hover shows TP1 (entry ± tp1_offset), and TP1 is drawn as a level. (5) The confidence trace is named 'mean over h of exp(-var_h / var_scale)', with var_scale in the hover. (6) 'sign right' carries a Wilson 95% CI on n_eff. (7) 'gross' uses a dash that no reference line uses. (8) With n == 1 the cumulative panel shows the point. (9) The strategy_comparison titles and subtitle are not cut at 900 px (render).
- **source:** integration_todo.md trading_dashboard verifier remaining (#123, #124, #125, #98), trade_analytics verifier remaining, confidence request (finding 24 label); fix2_results.json trades requests (single trade)

### NT-022

**Run-comparison and calibration-explorer figures polish (comparison.py, calibration_plots.py)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/comparison.py, src/neural_trade/visualization/calibration_plots.py
- **why:** Verifier leftovers, confirmed in the current code. With long run labels (the 12 VAC_OVERFLOW ablation runs), the panel sub-headings overlap at 900-990 px. In the no-report fallback, MIN_HALF_SPAN (AUC 0.03, MCC 0.05; comparison.py:53) is about half of one run's 95% interval, so noise fills the axis. The non-horizon legend entry is named 'value' (line 493), and headings read 'dashed: no skill 0' (line 436), including on empty panels. coverage_over_time_figure draws no line at the saved pipeline's target when it differs from the refit's.
- **acceptance:** (1) With the VAC_OVERFLOW glob, no headings overlap at 900 and 990 px (render). (2) The fallback axis spans at least a typical 95% half-width at about 380 n_eff (AUC >= 0.06, MCC >= 0.10), or a shaded 'typical noise' band is drawn (test). (3) The non-horizon legend entry carries the metric name. (4) Headings read 'dashed: 0 (no skill)', and an empty panel promises no dashed line (test). (5) When saved_target != target, a 'saved target' reference line is drawn (test).
- **source:** integration_todo.md misc verifier remaining; fix_results.json misc new_problems

### NT-023

**Theme: one reference dash, a strategy palette, legend fixes (theme.py)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/theme.py and the modules that define their own dash / strategy colours (analytics_confidence.py, analytics_direction.py, analytics_variance.py, calibration_plots.py, comparison.py, trade_analytics.py)
- **why:** (1) The reference-line dash has drifted: '6px,4px' in analytics_confidence.py:42 and trade_analytics.py:44, '5px,4px' in analytics_direction.py:55, analytics_variance.py:69 and calibration_plots.py:30, '6px,3px' in comparison.py:621. (2) trade_analytics._STRATEGY_COLORS = OTHER_SERIES[1, 3, 0] (line 38): pink (the same as the 'costs' line), violet (= LONG_COLOR) and amber (= SHORT_COLOR). OTHER_SERIES[0] == DOWN_COLOR and OTHER_SERIES[3] == UP_COLOR (theme.py:40-46). (3) panel_legend uses title side='left', whose width plotly.js ignores when it wraps keys, so the last keys are cut at 1000-1100 px (theme.py:169). (4) empty_panels does not treat a panel whose traces hold only non-finite y as empty.
- **acceptance:** (1) theme.T.REF_DASH is defined once, and a test scans visualization/ for any other dash literal used for reference lines. (2) T.STRATEGY_COLORS has at least 4 colours distinct from the horizon, status, LONG/SHORT and costs colours, and trade_analytics uses it (test). (3) No OTHER_SERIES slot equals UP_COLOR or DOWN_COLOR, or figures that show both are tested to avoid the overlap. (4) panel_legend puts its title on top (side='top'). (5) empty_panels treats an all-non-finite panel as empty (test).
- **source:** integration_todo.md trade_analytics requests (theme owner: strategy palette, legend bottom, REF_DASH), variance requests (panel_legend side-left), misc (empty_panels non-finite), confidence (OTHER_SERIES collisions); fix2_results.json variance requests (shared REF_DASH)

### NT-024

**Multi-seed gate runs and judge: gate_run.py --seed and no silent overwrite; check_gates.py judges named runs averaged over seeds**

- **status:** dropped (2026-09-28): superseded by NT-026. The engine runs seeds and folds as one scenario, scores every run with one scorer and never overwrites a run directory; gate_run.py and check_gates.py are frozen as history (D-023).
- **priority / type / role:** P1 / infra / implementer
- **area:** scripts/gate_run.py, scripts/check_gates.py, scripts/backtest_gate.py, tests/test_gate_scripts.py (new)
- **why:** NT-003 and NT-004 must be judged on fold -1 averaged over at least 3 seeds, but `check_gates.py` only knows the fixed runs m1a..m6 and judges single runs, and `gate_run.py` deletes an existing run directory without asking (gate_run.py:157-158), which can destroy evidence. The experimenter may not write this code (it never edits src/ or tests/; scripts it may extend only via an implementer item).
- **acceptance:** (1) `gate_run.py` refuses an existing non-empty run directory unless `--overwrite` is given (test). (2) `gate_run.py --seed N` sets SEED and records it in meta.json (test). (3) `check_gates.py --runs NAME ...` (or `--glob`) judges the M3/M4 clauses per named run and prints the per-run values and their mean and sd; the mean decides the exit code; with no arguments its output is unchanged (test on small fixture run directories). (4) The logreg_lags baseline AUC h1 on the same test block is written to each run's analytics and shown next to the model's. (5) Fast suite and ruff pass.
- **source:** setup QA 2026-09-25 (cold-start research probe): NT-003's criteria could not be met with the existing scripts.

### NT-025

**check.py enforces the 5 MB per-notebook limit of D-013**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** scripts/notebooks/check.py, tests/test_notebook_tooling.py
- **why:** D-013 says each notebook stays under 5 MB (the repo's large-file limit), but nothing enforces it; a figure change could silently push a notebook over it (02 was 6.6 MB once).
- **acceptance:** (1) `check.py` exits 1 and names the notebook when a saved notebook exceeds 5 MB (test with a synthetic notebook in tmp_path). (2) The committed notebooks pass. (3) scripts/notebooks/README.md mentions the limit.
- **source:** setup QA 2026-09-25 (fact check of D-013).
- **evidence (done 2026-09-28):** branch nt-025, 66c57c8, merged as 7579e0b. `scripts/notebooks/check.py`: `MAX_BYTES = 5_000_000` (decimal, as check.py prints sizes); a notebook over it fails with `TOO LARGE` and its name, at or under passes; other problems are still reported. Three tests in tests/test_notebook_tooling.py (each shown necessary by a mutation check); the committed notebooks (0.14-1.9 MB) pass; scripts/notebooks/README.md and CLAUDE.md name the limit. Sizes are bytes on disk, equal to the blob size (`*.ipynb eol=lf`). QA PASS (fast 700 passed on the branch; 705 on the merged head 7579e0b, ruff clean). CI green on 330ba2f (run 36378359175).

### NT-026

**Experiment engine: one scenario and sweep spec, a resumable runner, one run store with an index, one scorer**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** src/neural_trade/experiments/ (new engine modules next to run_context.py and compare.py), src/neural_trade/cli.py, src/neural_trade/notebook/runs.py (pick_run), a folder of scenario specs (for example configs/scenarios/), the frozen set (D-023; a header note only), docs/RUNBOOK.md and scripts/notebooks/README.md (which run notebooks 02-05 read), tests/
- **depends on:** soft: NT-010 (which run files are tracked)
- **why:** Four experiment paths exist, each with its own run layout, scorer and resume logic: scripts/gate_run.py and its judge scripts/check_gates.py (the gates, fixed run names m1a..m6), scripts/direction_experiments.py (direction_v1), and scripts/ablate.py with experiments/ablation.py (the physics grid); CLI and notebook runs use RunContext. AUC alone is computed separately in scripts/gate_run.py:85, scripts/direction_experiments.py:55 and evaluation/report.py:116. There is no index across runs, no run records the data file it used, and gate_run.py deletes an existing run directory without asking (gate_run.py:157-158). The yardstick (VISION; D-020) needs every run scored the same way on the dev folds and the test fold, and the sweeps, leaderboard and comparator (NT-030 to NT-032) need one store to read. D-023: incremental restructure, engine first; the old paths are frozen as history (the frozen set, D-023). Supersedes NT-024. notebook/runs.py pick_run takes the newest run anywhere under runs/ (rglob, runs.py:15), so without a guard notebooks 02-05 would load an engine cell (a quick-mode or frozen-twin trial) as 'the latest run'.
- **acceptance:** (1) A scenario and sweep spec in YAML: a base config, overrides, variants, sweep axes, folds and seeds; unknown keys and invalid Config values are refused before any run starts (test). An example spec for the reference setup is committed. (2) A resumable runner: each (variant, fold, seed) cell is one run directory in one run store (default runs/), recorded in an sqlite index with at least the run id, scenario, cell key, status, commit, config hash, dataset fingerprint and scores. A test stops a tiny CPU scenario (2 folds x 2 seeds) after its first cell and resumes it: finished cells are not re-run, and the index equals that of an uninterrupted run. (3) The runner never overwrites or deletes a non-empty run directory (test). (4) One scorer: every run gets an eval report for the out-of-sample block of its fold, labelled dev (the earlier folds) or test (the last fold), with the metrics of evaluation/report.py plus the backtest numbers the leaderboard needs: net Sharpe after costs, max drawdown, trade count, buy-and-hold and the size-matched random null (test on the tiny scenario). The backtest uses the scenario's strategy (default Strategies.default = calibrated_quantile, D-009), its knobs fitted on the fold's cal block only, next-open fills and the default cost profile (test). (5) Each run's meta.json records the dataset fingerprint (file sha256, first and last timestamp, bar count) and the setup as configured today (bar minutes from RESAMPLE_MINUTES, LOOKBACK and HORIZON_STEPS; NT-041 adds the symbol and wall-clock units) (test). (6) The frozen set (D-023) carries a header note naming the engine as its replacement and is otherwise unchanged, and its existing tests pass. No new code imports it; experiments/ablation.py stays importable (visualization/comparison.py:653 reads its analysis for notebook 05) until the engine subsumes it. (7) The CLI runs and resumes a scenario (test through neural_trade.cli.main). (8) scripts/golden_run.py verify passes against a recording made on the base commit (train_and_evaluate unchanged). (9) Engine runs live in their own subtree (runs/scenarios/<scenario>/...) or are marked in the index, and notebook/runs.py pick_run's default ignores them (test: after a tiny scenario, pick_run still returns the notebook/CLI run).
- **source:** owner Q&A 2026-09-28 (rounds 2, 5b); docs/DECISIONS.md D-020, D-023; survey 2026-09-28
- **evidence (done 2026-09-29):** branch nt-026, 4c72070, merged as aa0753d (+ fd960cd: `runs/index.sqlite*` ignored, RUNBOOK). experiments/{scenario,runner,store,scorer,dataset}.py, `neural-trade scenario run|plan|reindex`, configs/scenarios/reference.yaml; 39 fast + 1 slow tests. QA PASS: 26 bad specs refused before any run; a stopped scenario resumes without retraining and its index equals an uninterrupted run's (also after a doc-only Config change, since identity hashes values only); never overwrites; dev/test scoring with cal-only knobs, next-open fills, default costs and the size-matched null; dataset fingerprint in meta.json; pick_run ignores engine runs; golden run equal (273 arrays); fast 741, slow 14, ruff clean; a tiny real CLI scenario run, stopped, resumed and reindexed by QA. Merged head fd960cd: fast 795 passed. CI green on c5b8a64 (run 36519610045), which contains it. Findings: NT-030 note (cell locking before --parallel), NT-040 note.

### NT-027

**Layering: no circular subpackage imports, one metrics and statistics module, figures only draw**

- **status:** done
- **priority / type / role:** P1 / refactor / implementer
- **area:** src/neural_trade/ (every subpackage), a layering test (for example tests/test_layering.py); scripts/golden_run.py is used, not changed
- **why:** Counting imports inside functions, the subpackages import each other in 10 mutual pairs (2026-09-28): data and registries, data and visualization, evaluation and experiments, evaluation and registries, evaluation and training, losses and registries, metrics and registries, models and registries, registries and training, serving and training; all 12 subpackages with package imports form one import cycle. evaluation/walk_forward.py launches training (it imports experiments.run_context at :47 and training.trainer at :48), and data/processor.py imports figure code (visualization.matplotlib_splits at :109). AUC is computed in five places (evaluation/report.py:116, visualization/analytics_common.py:28 roc_curve, the DeLong placements in visualization/analytics_direction.py:91, scripts/gate_run.py:85, scripts/direction_experiments.py:55). The statistics are split between visualization/stats.py (n_eff, Wilson, AUC CI) and evaluation/report.py (long-run variance, DM test, block bootstrap: report.py:331-419). D-023: module moves one at a time, each checked by `scripts/golden_run.py verify`, with the notebooks working at every step.
- **acceptance:** (1) A layering test builds the subpackage import graph from the source, including imports inside functions, and fails on any mutual import between two subpackages; it passes. (2) evaluation/ imports neither training/ nor experiments/, and data/ does not import visualization/ (covered by the same test). (3) One metrics and statistics module holds the AUC (with its DeLong variance), the effective-sample helpers, the block bootstrap and the long-run variance; evaluation/report.py and the figure modules call it, and a test finds no other AUC implementation in src/neural_trade (roc_auc_score or a rank-based AUC). The frozen set (D-023) is exempt. (4) Figures only draw: no module in visualization/ computes a score that the evaluation report provides; they read it from the report or the statistics module. The overlap-aware interval helpers still in figure modules move in NT-015. (5) `scripts/golden_run.py verify` passes at the item's head against a recording made on the base commit, and the implementer's report lists one verify run per module move. (6) scripts/notebooks/build.py regenerates the notebooks with no drift other than import lines, and the notebook tests pass (tests/test_notebooks_thin.py, tests/test_notebook_tooling.py).
- **source:** owner Q&A 2026-09-28 (round 5b: incremental restructure, golden-run check); docs/DECISIONS.md D-023; survey 2026-09-28 (import graph re-computed from the source on 2026-09-28)
- **evidence (done 2026-09-29; CI on the merged head pending at record time):** branch nt-027, 6a897e3 (10 commits), merged as 968ef51. tests/test_layering.py (fails on fd960cd with the 10 mutual pairs, passes at 6a897e3; QA's independent AST check agrees); src/neural_trade/metrics/statistics.py holds AUC with DeLong, effective-sample helpers, block bootstrap, long-run variance (QA: bit-identical to the old functions); evaluation/plots.py moved to visualization/eval_report.py; callbacks self-register (registry identical). Deletions (D-029 evidence in QA's report): DataProcessor.plot_splits, evaluation.walk_forward.walk_forward. Golden run equal after each of 8 moves. QA PASS (fast 803, slow 14, ruff clean; branch CI 36526346935 green). Merged head 968ef51: fast 807 passed, kit smoke G-A1 PASS. Findings (P3): analytics_direction._horizon_stats computes its own deadband MCC/ECE (NT-015); metrics/evaluate.py hardcodes h0-h2 (NT-042).

### NT-028

**Stale removal under D-029: every deletion shows evidence of stale and of no effect**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** src/neural_trade/compat.py, src/neural_trade/models/facade.py, src/neural_trade/training/trainer.py (train_model), src/neural_trade/training/callbacks.py, src/neural_trade/registries/callbacks.py, src/neural_trade/registries/{data_loaders,layers,models}.py (docstrings), src/neural_trade/core/config.py, src/neural_trade/visualization/, REGISTRY_SPECIFICATIONS.md, nt.yml, indicator_params_history.csv (repo root), docs/archive/, tests/
- **why:** The owner's rule (D-029): "only delete something which is both stale and doesn't affect current system in any sense". Candidates from the 2026-09-28 survey: compat.py (the pre-package model.py API; only the two tests that check it use it, tests/registries/test_visualizations.py:40 and tests/test_config.py:108); the PricePredictor facade (models/facade.py; re-exported by compat, and tests/test_train_smoke.py uses it as a helper); train_model() (training/trainer.py:530-578, a legacy wrapper with no caller in src, scripts or notebooks except the compat re-export); figure modules without a production caller; the interactive_plot callback (registries/callbacks.py:60, training/callbacks.py:394; not in the default CALLBACKS, configs/default.yaml:128); the root outputs (the weights file, the scaler and training_log.csv, git-ignored) and the defaults that re-create them: Config.MODEL_PATH and SCALER_PATH (core/config.py:182-183) and RunContext.path's working-directory fallback (training/callbacks.py:288), which the CSV logger uses (training/callbacks.py:331). A run without a RunContext also loads or warm-starts from MODEL_PATH when that file exists (training/trainer.py:365-377), so the root weights file still affects a run started at the repo root: that is a behaviour, not a deletion, and NT-049 handles it. Further candidates: the root indicator_params_history.csv (tracked; cited as evidence by docs/archive/REMEDIATION_PLAN_2026-09.md:7, 37; the per-run copy written by ParamsLogger stays); nt.yml (tracked; referenced only by the archived remediation plan, docs/archive/REMEDIATION_PLAN_2026-09.md:27 (history), and its prefix line 189 carries another machine's path, C:\Users\aegorshev); REGISTRY_SPECIFICATIONS.md (the pre-remediation registry design, cited by the docstrings of registries/data_loaders.py:6, registries/layers.py:8 and registries/models.py:8, and by docs/archive); legacy Config fields (for example DAMPING, core/config.py:88; LAMBDA_LOCAL_TREND, :110; USE_HUBER, :161).
- **acceptance:** (1) For every removed file, function, class, registry entry or config default, the implementer's report gives evidence of both D-029 conditions: a search of src, scripts, scripts/notebooks/build.py, notebooks, tests, docs, configs and pyproject.toml finds no remaining use, and no default re-creates it. A candidate with any effect stays, with the reason in the report. (2) Tests that exist only to check a removed item go with it; a test that uses a removed item as a helper (for example tests/test_train_smoke.py and PricePredictor) is first ported to the current API and passes. (3) With the default Config, a 1-epoch CPU train_and_evaluate without a RunContext creates no file in its working directory that nothing reads (for example training_log.csv) (test in a temporary directory). Files that something reads stay: the MODEL_PATH weights, which the warm start reads (NT-049). (4) REGISTRY_SPECIFICATIONS.md is moved to docs/archive/ with git mv, and the three registry docstrings point there. (5) Legacy Config fields with no effect warn (DeprecationWarning) when set to a non-default value (test); none is removed, so old config files still load. (6) Nothing untracked is deleted: the root weights, scaler and training_log.csv, and anything under runs/, are listed in the report for the owner (models and data need the owner, D-029). Remote branches are out of scope. (7) Fast and slow suites pass, ruff is clean, `scripts/golden_run.py verify` passes, and the notebooks build with no drift.
- **source:** owner Q&A 2026-09-28 (round 6: deletion rule); docs/DECISIONS.md D-029; survey 2026-09-28
- **evidence (done 2026-09-29):** branch nt-028, aab9da4 + repair round 1 (32ec09e), merged as f4dd5e7. Deleted with D-029 evidence (QA re-grepped): src/neural_trade/compat.py, models/facade.py (PricePredictor), trainer.train_model, nt.yml, the DAMPING fallback in lambda_calibration.py (and 3 tests that only checked removed items; test_train_smoke ported). REGISTRY_SPECIFICATIONS.md moved to docs/archive (git mv). Deprecated Config fields warn when set (8, HUBER_DELTA added: no effect). A default-Config run without a RunContext writes only the MODEL_PATH weights (no CSVs, no scaler; test asserts the full file list). Kept: the root indicator_params_history.csv (cited evidence; restored in the repair round), interactive_plot callback, registered figure modules, legacy fields. scripts/gate_run.py (frozen) passes a run_context so its CSV evidence is still written (now also metrics.jsonl, status.json, period_init.json). Also fixed: tests/test_viz_confidence reference made integer-exact (red on CI's BLAS). QA PASS (round 2): golden run equal (273 arrays), fast 806, slow 14, ruff clean, CI 36537956908 green. Findings (P3): deprecation warnings invisible outside pytest (config.py:572-578); SCALER_PATH doc wording; the inert calibration_scaler override in experiments/ablation.py:209; CustomTrainModel.huber dead.
- **note (2026-09-29, NT-029):** further candidates found by NT-029: `HUBER_DELTA` (no caller of `CustomTrainModel.huber` in src, tests or scripts) and the `DAMPING` fallback branch in `lambda_calibration.py:46-48` (dead for a real Config, which always has CALIB_DAMPING). Seven fields are now flagged `deprecated` in the Config metadata (DAMPING, LAMBDA_LOCAL_TREND, LAMBDA_GLOBAL_TREND, LAMBDA_QUANTILE, TANH_SCALE, SIGMOID_SCALE, USE_HUBER).

### NT-029

**Config metadata for the control panel and search spaces, and a generated config reference**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** src/neural_trade/core/config.py, a generator script (for example under scripts/), docs/guide/config-reference.md (new, generated), tests/test_config.py
- **why:** The control panel (NT-034) and the search spaces (NT-030, NT-038) need to know, for every Config field, its valid range or choices, its unit, whether a sweep may tune it and whether it is deprecated. Today a field carries only a group and a one-line doc (`_f`, core/config.py:36-41), the valid ranges live in code inside Config.validate (core/config.py:234 onward), and 26 of the 112 fields have no doc at all (2026-09-28): EPOCHS, CALIB_LAMBDA_MIN/MAX, the six CALIB_DAMPING_* fields, LAMBDA_TREND_OUTER, LAMBDA_DIR_OUTER, LAMBDA_COHERENCE, LAMBDA_NLL_OUTER, LAMBDA_CRPS, LAMBDA_SOFT_ECE, MA_SPANS, MACD_SETTINGS, RSI_PERIODS, BB_PERIODS, FOCAL_GAMMA, MODEL_PATH, SCALER_PATH, ADAM_BETA1, ADAM_BETA2, SGD_MOMENTUM, SGD_NESTEROV. D-022 moves the window and horizons to wall-clock time, so units must be explicit.
- **acceptance:** (1) Every Config field declares in its metadata a unit (the vocabulary includes bars and wall-clock minutes, so NT-041 can declare time-based fields), a range or a set of choices where one applies, a `tunable` flag and a `deprecated` flag. A test fails on a field without a doc or a unit, and on a default outside its own range or choices. RESAMPLE_MINUTES (core/config.py:68) is marked not tunable until NT-040 is done, because the annualisation ignores the bar size until then (test; NT-040 lifts it). (2) Config.validate enforces the declared ranges and choices: a test sets one out-of-range value per numeric type and one invalid choice, and each is refused with the field name in the message. (3) The 26 fields listed above have a doc (same test). (4) docs/guide/config-reference.md is generated from the metadata (group, name, default, unit, range or choices, tunable, deprecated, doc), and a test fails when the committed file differs from a fresh generation. (5) configs/default.yaml loads unchanged, and `scripts/golden_run.py verify` passes (no behaviour change).
- **source:** owner Q&A 2026-09-28 (rounds 3, 5, 8); docs/DECISIONS.md D-022, D-023, D-026; survey 2026-09-28 (field count re-checked with dataclasses.fields on 2026-09-28)
- **evidence (done 2026-09-29):** branch nt-029, 013772b, merged as 3845767. Config metadata on all 112 fields (unit, range or choices, tunable (35), deprecated (7)), `Config.field_specs()`, validate enforces the ranges with the field name, 26 docs added, docs/guide/config-reference.md generated by scripts/gen_config_reference.py (staleness test). No committed config refused. QA PASS (own golden recording: equal, 273 arrays; fast 730, slow 13, ruff clean). Merged head 3845767: fast 756 passed. CI green on c5b8a64 (run 36519610045). Findings: NT-028, NT-030, NT-034 notes.

### NT-030

**Sweeps: quick mode (about 5 minutes) and Optuna mode (measured budget, resumable), `neural-trade sweep`**

- **status:** done (2026-10-06): nt-030 (implementer Sonnet, repair 2 on Opus), merged as the nt-030 merge commit on remediation/plan. Quick mode (<= 5 min estimate, labelled quick), resumable Optuna studies in sqlite, GPU budget printed and recorded before the first trial and refused above --max-hours (default 12), parallel trials in batches with a cell-claim lock and the GPU-free check, one seed per trial on the dev folds, top-5 re-run with 3 seeds ranked by the dev seed mean through the leaderboard (winner must pass the guard-rails), test columns never rank, RESAMPLE_MINUTES refused. QA history: Opus FAIL on 62cd446 (4 P1: GPU-free check read the wrong dmon column; parallel trials imported the main checkout's code; non-finite loss counted COMPLETE; sec_per_step from a different setup); repair 1 e8b985d, qa-deep FAIL (a null loss, which is what the real writers store for NaN, stayed COMPLETE; old close-only runs accepted as the same setup); repair 2 7ea5a06 (Opus), qa-deep PASS on all 9 criteria with real artefacts (budget by hand: reference.yaml, 7 trials, sps 0.1735: upper bound 8.80 h, 17 trials fit; 78 real runs pass run_health; scenario identity of all 10 committed scenarios unchanged). Fast 2098 passed (lead, merged head), ruff clean. CI on the merge push is the evidence for the pins. Follow-ups: NT-175 (P3), and NT-173 BEFORE any --parallel above 1 (the parallel record is pre-D-047).
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Correction to (7): environment.yml installs pip deps via `-r requirements.txt` (:25-26): pin optuna in pyproject (extra), requirements.txt and requirements-ci.txt only; never `optuna[optional]` (protobuf conflict with TF 2.10). The sweep's tested pin set: optuna 5.0.0, sqlalchemy 2.0.54, alembic 1.20.0, mako 1.4.3, colorlog 6.12.0, greenlet 3.5.6.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/ (sweep module), src/neural_trade/cli.py, pyproject.toml, requirements.txt, requirements-ci.txt, environment.yml, scenario specs, tests/
- **depends on:** NT-026 (experiment engine), NT-029 (config metadata)
- **why:** The yardstick is a search over configurations (VISION; D-020). The owner chose two modes (owner Q&A 2026-09-28, round 6; D-023): quick, the whole sweep in about 5 minutes, and Optuna, a Bayesian search whose GPU budget is measured and stated before it starts and which may run overnight while the owner's other project leaves the GPU idle (D-024). One seed per trial per dev fold; the top 5 are re-run with 3 seeds and ranked by the seed mean (D-020, D-024). The sweep limits (the one-night cap, parallel trials) are in OPERATING_MODEL "Sweeps and pre-registered studies"; this item implements them. Adding optuna to the nt env and the requirements is approved (D-023); the Q&A asks to check compatibility with Python 3.10 and numpy 1.23.5. The implementer never changes the nt env: the lead installs the pinned optuna once, as part of this item's integration, with a `pip install --dry-run` first, and stops and asks the owner if any installed package would change version (numpy stays at the env's 1.23.x, TF at 2.10.x; RUNBOOK "Environment", "Installing optuna").
- **acceptance:** (1) Quick mode: from a scenario and a search space, the sweep sizes the trials, epochs and data so that its estimate from the measured sec_per_step is at most 5 minutes of wall-clock for the whole sweep, prints the estimate before it starts, and labels every result quick (test with a stubbed runner and a given sec_per_step). (2) Optuna mode: a resumable Optuna study stored in sqlite in the run store; a test stops a CPU study after 2 trials and resumes it to 4 without repeating a finished trial. (3) Before an Optuna sweep starts, it prints and records its GPU budget (trials x dev folds x steps x the measured sec_per_step of the latest real run of the same setup, plus the top-5 x 3-seed re-run), and refuses to start when the budget exceeds --max-hours, which defaults to 12 (one night, the lead's reading of D-024; a larger budget goes to the owner) (test). (4) Parallel trials (`--parallel N`, default 1): trials launch in batches of N. The GPU-free check of RUNBOOK "GPU rules" runs only when none of the sweep's own trials is running, before each batch; when the GPU is busy the batch does not start, and the sweep waits or stops as configured. While a batch runs, the sweep watches the GPU utilisation and stops launching new batches if it exceeds the level NT-035 recorded for N own processes. `--parallel` above 1 is refused unless NT-035's recorded result allows that N (a small result file whose path the sweep config names; no file means N = 1). Tests with a stubbed check, a stubbed utilisation monitor and a stubbed record. (5) Trials rank on dev folds only (D-020). Failed or unstable trials (non-finite loss, and the stability guard of NT-036 and NT-038 once present) are pruned and recorded as failed, never dropped (test). (6) After the search, the top 5 are re-run with 3 seeds each and ranked by the seed mean, and the winner is recorded (test with a stubbed runner). (7) optuna is pinned in pyproject.toml, requirements.txt, requirements-ci.txt and environment.yml at a version that installs with Python 3.10, numpy 1.23.x (1.23.0 in the nt env, 1.23.5 in CI) and TF 2.10.x; the CI unit job installs it and passes. Tests that need optuna skip when it is not installed (pytest.importorskip), so the local suite passes before the lead's install. (8) `neural-trade sweep SCENARIO --mode quick|optuna [--resume]` works, and --help describes both modes (test through neural_trade.cli.main). (9) Until NT-040 is done, a sweep refuses a bar size other than 1 minute (RESAMPLE_MINUTES != 1 in the scenario or the search space) with a clear error (test; NT-040 lifts it).
- **source:** owner Q&A 2026-09-28 (rounds 3, 6, 7); docs/DECISIONS.md D-020, D-023, D-024
- **note (2026-09-29, NT-035):** `--parallel` may use N = 3 (runs/experiments/gpu_measurements_v1/parallel_n.json); never 4 (crash). The desktop alone showed a median sm of about 40% during a GPU-free check, so the watch level should rest on fb (memory) rather than sm.
- **note (2026-09-29, NT-026 QA):** the engine runs cells one at a time per process and has no locking around the index sync or the pending-cell choice, so `--parallel` above 1 needs a cell-claiming (lock) mechanism first, or two processes can train the same cell twice (no overwrite, but wasted GPU time); add it to this item's criteria when it is specified. `EARLY` (EarlyStopping patience) is not `tunable` while `PATIENCE` is (NT-029 QA): decide when the search space is written.

### NT-031

**Leaderboard ranked by dev-fold net Sharpe after costs, with guard-rails and test columns that never rank**

- **status:** done (2026-10-06): nt-031 (WIP 7ef905d rescued, then 3a490c3, repair 9cfae84, lead fix e80e0f7), merged as 5da4549. Round 1 QA (Opus): logic and every number right, figure FAIL; round 2 (implementer on Opus, qa-deep): PASS on everything except one dotted zero line (D-014: dotted = training), fixed by the lead (dashed, test, boards re-rendered). Verified: dev means, fold and seed spreads recomputed from result.json for loss_prune_v1 (ece0 +1.5967, control +0.5846, ece0_vol0 -1.1241) and reference_default (-155.9749); test columns cannot rank (mutations); 23 mutations killed; cost profile per row (13 bps rows are not comparable and cannot win); fold-coverage rail; scenario spec found by name; scenario identity unchanged for all 10 committed scenarios. Real boards: no winner anywhere today (13 of 14 boards are pre-NT-094 13 bps/side; loss_prune_v1 fails buy-and-hold). Follow-ups: NT-168 (supersede), a zero-cost rescore reader for the boards (NT-171), stored-spec fallback by mtime (P3 in NT-171).
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** At QA check that the WIP's min_trades default (nt-031 experiments/leaderboard.py:63) disqualifies zero-trade rows (enhanced_multi_horizon yields one that tops net Sharpe) and that a non-finite guard-rail value disqualifies with a stated reason. After NT-042 each row names its traded (primary) horizon.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/ (leaderboard), src/neural_trade/visualization/ (a leaderboard table and figure, registered in Visualizations), src/neural_trade/cli.py, tests/
- **depends on:** NT-026 (experiment engine)
- **why:** D-020: the leaderboard ranks configurations by net Sharpe after costs on the dev folds only; guard-rails (max drawdown, the number of trades, beating buy-and-hold, beating the random null at the same frequency) sit beside it and can disqualify a row; every row also shows its test-fold numbers, which never rank. The owner accepted the pick-by-eye risk and asked that the UI make the ranking column explicit (owner Q&A 2026-09-28, round 3).
- **note (2026-09-29, QA of NT-076):** the rescore leaderboard ranks a 0-trade row (net Sharpe 0) above every losing row; the leaderboard's activity guard-rail must disqualify it.
- **acceptance:** (1) A leaderboard function reads the run index and returns one row per configuration: the dev-fold net Sharpe after costs (mean over the dev folds, and over seeds for re-runs, with the counts and the spread), the guard-rail columns and the test-fold columns (test). (2) Rows sort by the dev-fold net Sharpe only: a test builds an index whose test-fold order differs from its dev order and checks that the order follows dev. (3) A row that breaks a guard-rail (thresholds from the scenario) is marked disqualified, names the failing guard-rail and is not eligible as the winner (test). (4) Every row shows the dataset fingerprint, the bar size, the horizon lengths and the strategy name (test). (5) The ranking column is labelled as the ranking column, and the test-fold columns are labelled 'test, not used for ranking' in the table and the figure (test on the text). (6) Failed runs appear as failed rows (test). (7) `neural-trade leaderboard [SCENARIO]` prints the table (test through neural_trade.cli.main), and the figure follows theme.py and D-014, with each dev Sharpe drawn with its spread over folds and seeds (test: no empty panel).
- **source:** owner Q&A 2026-09-28 (rounds 2, 3, 7); docs/DECISIONS.md D-020, D-014

### NT-032

**Paired comparator for "A beats B" verdicts (D-025)**

- **status:** done (2026-09-30): 11296af, merged 89c9443; QA (Opus) FAIL on 2aef6ca (pair-level inference anti-conservative for one fold x seeds: false-'beats' 0.069-0.314; string-compared registration times; blocks not fingerprinted; configurations mixed) -> D-046 (fold is the unit of inference, >= 5 judgement folds) -> repair 1 (27da376, PASS on the criteria, one P1) -> repair 2 (285a64c) -> the lead's one-line fix (11296af: an uncommitted spec edit counts as registered at compare time) -> PASS. `neural-trade compare SPEC`, src/neural_trade/experiments/comparator.py, 59 tests; fast suite 1097 passed on 285a64c; RUNBOOK 'Paired comparator'. Deferred with reasons (module docstring): GPU-contention metadata, A/B-1's literal retention metric, infinite pairs kept in the ranks.
- **priority / type / role:** P1 / feature / implementer
- **area:** the statistics module (NT-027) or src/neural_trade/experiments/ (comparator), tests/
- **depends on:** NT-026 (experiment engine)
- **why:** D-025: "A beats B" (learned against frozen, a loss term on against off, any two scenarios) rests on a paired test over (seed, fold) pairs on the same blocks plus a minimum effect fixed before the runs, and guard-rails are judged by the same test, not by a point tolerance. The v1 ablation withdrew a family VALUE on a point tolerance (h1 AUC -0.0119 against 0.01, D-003), and identical GPU runs differ by 0.01-0.05 AUC (NT-003), so single-run comparisons cannot decide.
- **acceptance:** (1) A compare function pairs the runs of A and B by (seed, fold), refuses pairs whose blocks or dataset fingerprints differ (test), and returns the mean paired difference, its 95% interval, the test statistic, the number of pairs and the verdict (A beats B, B beats A, or inconclusive) against the minimum effect. A verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history once NT-041 exists); at least 5 pairs (lead's reading of D-025). The comparator refuses fewer than 5 pairs and pairs on a fold the spec does not name as a judgement fold (test). (2) The minimum effect and the guard-rails come from a pre-registered spec; the output records the spec's hash, and the comparator refuses a spec that changed after the first compared run started (test). (3) Guard-rails are judged by the same paired test: a breach is a paired interval beyond the allowed degradation (test). (4) Error rates are checked by simulation, including 80-bar block noise within runs and seed noise between them: with a fixed seed and at least 1,000 simulated null comparisons, the false 'beats' rate is at most 5% plus its Monte Carlo error; the power at twice the minimum effect is reported (test). (5) The output is JSON plus a markdown paragraph that names the pairs, the metric, the minimum effect and the verdict.
- **source:** owner Q&A 2026-09-28 (round 7); docs/DECISIONS.md D-025, D-003
- **amendment (2026-09-29, D-037):** the comparator must support the plan's designs: per-fold retention r_f = d_f - E_A,f / 3 with one-sided bounds; non-inferiority with pass, breach or undecided per criterion; log-ratio metrics; paired coverage; Hodges-Lehmann with Wilcoxon bounds, infinite and inconclusive pairs, contention and re-time metadata; intersection-union verdicts with the owner route for D-018; Pocock two looks; anchor hashes per block; fold-placement refusal; a pre-registered pair count (no peeking); a simulation calibrated to the measured variance components that reports size and power (the gaps listed in C/ Q4 of the plan's evidence).

### NT-033

**Manual-search baselines: frozen-period twin and classic TA rules tuned by the same search**

- **status:** done (2026-10-06): nt-033 2290266/af6d5d1/5a7990c (implementer, Sonnet medium), merged as cf30d7d; QA (Opus medium) PASS on 5a7990c: (1) FREEZE_INDICATOR_PERIODS (reuses NT-046's ADAPTIVE_INDICATORS switch): the frozen twin is the same network, QA built it in separate processes: all 160 initial tensors bit-identical, after 10 steps every non-logit weight and the predictions equal a static-learned twin, the 54 logits non-trainable, no L2, meta_adjust gets no gradient; golden_nt117 455/455 with the switch off (QA's own run); the one-line `if ind_gvs:` guard in custom_model.py (outside the file list, justified: apply_gradients([]) raises) leaves the default graph identical (15,964 ops) and CPU step time unchanged. (2) ta_ma_cross, ta_rsi (Wilder, documented: EMA span = 2n-1), ta_bollinger: 27 independent recomputes of the trade lists equal exactly, RSI seeding checked, assert_no_lookahead passes and one-bar-peek mutants are caught. (3) run: {train: false} scenarios: 9 cells without weights, same fold blocks and costs as a trained cell, numbers equal a direct run_backtest (rtol 1e-9); pre-existing scenario hashes unchanged (37 of 37). (4) learned, twin and rule reach the leaderboard with the same dev net Sharpe column at the same 0 bps cost profile. Fast 2135 passed, stability 11, ruff clean. Warm-up loss on a 7236-bar OOS block: 0.2-0.4% at default parameters, up to 3.3% at the top of the ranges. Follow-ups: NT-179 (one board across scenarios, needed by NT-050).
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** The RSI 'textbook' periods 9/14/21 are EMA spans, alpha = 2/(p+1) (indicators/families.py:223-233), equal to Wilder RSI 5/7.5/11. The SPEC says whether the frozen twin and the TA RSI rule use EMA-span or Wilder periods.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/models/layers/learnable_indicators.py, src/neural_trade/models/gru_attention.py, src/neural_trade/training/optim.py, src/neural_trade/core/config.py, src/neural_trade/strategy/strategies.py, scenario specs, tests/
- **depends on:** NT-026 (experiment engine), NT-031 (leaderboard)
- **why:** VISION "The yardstick": the learned indicators must beat, under the same search budget and the same dev-fold net Sharpe, (a) the same network with the periods frozen at the textbook values and (b) classic technical-analysis rules whose parameters the same search tunes (D-020). No switch freezes the periods today: the period logits are trainable weights (learnable_indicators.py:49-101) with their own optimizer (training/optim.py:24), and every window shifts each logit by meta_adjust x meta_scale (learnable_indicators.py:115 in the batched path, :195-252 in the scan path; meta_scale 0.5 at :33; meta_adjust is a tanh Dense of the window's statistics, gru_attention.py:56). The Strategies registry holds only model-signal strategies and baselines (strategies.py:64-309).
- **acceptance:** (1) A Config switch freezes the period logits at their configured (textbook) values and removes the per-window meta_adjust shift (the shift's off switch is the one NT-046 defines; whichever item lands first creates it, the other reuses it): after a 1-epoch CPU run with it on, every applied period in every window equals its configured value to float32 precision (test). With it off, `scripts/golden_run.py verify` passes (the default is unchanged). (2) MA cross, RSI threshold and Bollinger breakout strategies are registered in Strategies with parameters (periods, thresholds) declared with ranges the sweep can read; they use only prices up to the decision bar and pass assert_no_lookahead (strategy/backtest.py:339); each has a test on a hand-made price series with known entries. (3) A TA-rule scenario runs through the engine without training a network. (4) Both baselines appear on the leaderboard (NT-031) with the same dev-fold net Sharpe column as the learned model (test on a tiny CPU scenario).
- **source:** owner Q&A 2026-09-28 (round 4: frozen twin + classic TA); docs/DECISIONS.md D-020; survey 2026-09-28

### NT-034

**Control-panel notebook 06 (ipywidgets + plotly)**

- **status:** done (2026-10-06): nt-034 (implementer Sonnet; repair 2 on Opus), merged as b5127e3. Notebook 06 (generated by build.py, drift-tested): widgets choose scenario/search space/mode (quick, Optuna) and launch or resume through the same Sweep code as `neural-trade sweep` (budget estimate first, a Confirm button above a threshold, the sweep's own refusals), a leaderboard that refreshes while a sweep runs (NT-031's figure, ranking and test columns labelled), comparison figures per metric group with fold and seed spreads and the stored NT-032 verdict shown in full (read-only; 'no verdict yet' otherwise), D-007 n/a at beta 0 (the report's own rule); executing the notebook top to bottom launches nothing; check.py now reads widget state; TrainingSession.wait() re-emits the thread's warnings; a relative CSV_PATH resolves against the project root in the data layer when the cwd lacks it (identity unchanged). QA history: Opus FAIL on 027be49 (cwd: relative CSV_PATH refused from notebooks/), Opus FAIL on eef0fd6 (resume across CLI and panel retrained cells because the panel wrote an absolute CSV_PATH; stored verdicts looked up by spec name, not file stem), qa-deep PASS on 6b99ebe: 13 resume cases CLI<->panel from root and notebooks/ (quick, Optuna, stopped mid-sweep): 0 retrained, 0 duplicates, same spec_hash; all 4 stored verdicts shown in full; golden_nt117 455/455; scenario hashes byte-identical; report markdown byte-identical on 24 of 24 real reports; fast 2217 passed. STILL TO DO by the lead: the notebook routine for 06 on the real store (execute.py 06, check.py, render.py, look at the figures). Follow-ups: NT-185 (P1, before NT-050), NT-186 (P3).
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Correction to (5): scripts/notebooks/check.py:103-135 does not read `metadata.widgets` outputs, and the TrainingSession thread's warnings and `traceback.print_exc()` (trainer.py:520) never reach the cell, so a failed calibration passes the routine. `wait()` re-emits WARNING+ records; check.py reads widget state.
- **priority / type / role:** P1 / feature / implementer
- **area:** scripts/notebooks/build.py, scripts/notebooks/README.md, notebooks/06_control_panel.ipynb (new), src/neural_trade/notebook/ (a panel module), tests/test_notebooks_thin.py
- **depends on:** NT-030 (sweeps), NT-031 (leaderboard)
- **why:** D-023: the control panel is a Jupyter notebook (ipywidgets + plotly); the same engine is behind a CLI for long unattended runs. D-028: the notebooks persist and grow; new notebooks are added (06 control panel), generated by build.py and executed with outputs (D-013).
- **acceptance:** (1) notebooks/06_control_panel.ipynb is generated by scripts/notebooks/build.py, and the drift test covers it. (2) Its widgets choose a scenario, a search space and a mode (quick or Optuna), and launch or resume a sweep through the same engine code path as the CLI (a headless test drives the widget callbacks with a stubbed runner). (3) A leaderboard view refreshes while a sweep runs and labels the ranking and test columns as NT-031 does. (4) Comparison figures for two or more selected rows show every logged metric per horizon with its spread over folds and seeds (D-014, theme.py); when NT-032 is done, its paired verdict is shown. (5) A headless execution on a tiny CPU scenario runs without errors, and scripts/notebooks/check.py finds no error, stderr or empty panel in it. The real execution on the reference setup is the notebook routine of the definition of done. (6) Executing the notebook top to bottom (as the notebook routine does) launches nothing: it reads the run store and shows the latest real sweep's leaderboard and comparisons; only a widget callback launches a sweep (test: a top-to-bottom execution with a stubbed runner records no launch). (7) scripts/notebooks/README.md lists notebook 06.
- **source:** owner Q&A 2026-09-28 (rounds 3, 6; statement on notebooks); docs/DECISIONS.md D-013, D-014, D-023, D-028
- **note (2026-09-29, NT-029):** the panel reads ranges from `Config.field_specs()`; FOLD_INDEX's range is dynamic ([-N_FOLDS, N_FOLDS-1], kept in validate) and registry-key choices come from the registries (plugins make them dynamic); the cross-field rule CALIB_LAMBDA_MIN <= CALIB_LAMBDA_MAX is not checked anywhere yet.

### NT-035

**GPU measurements: concurrent-runs throughput and deterministic-mode speed**

- **status:** done (2026-09-29): runs/experiments/gpu_measurements_v1/REPORT.md (426de4f, text fixed 07d6e49); QA (Opus) reproduced every headline number and failed only the text; after the lead's fixes, re-QA (Sonnet) PASS on all 6 checks with the N = 4 throughput recomputed. Accepted deviations stated in the REPORT: GPU-free checks not recorded for Part A (one for Part B's 6 runs); N = 4 has 1 repeat (a crash is decisive for the refusal). Result: parallel N = 3 allowed, 4 refused; op determinism costs nothing; same-seed runs differ at epoch 0 (NT-074).
- **priority / type / role:** P1 / infra / experimenter
- **area:** runs/experiments/gpu_measurements_v1/ (SPEC.md, REPORT.md)
- **depends on:** NT-026 (experiment engine)
- **why:** D-024: several training processes at once only while the GPU is otherwise idle, with N set by one measured throughput test. D-025: a deterministic TF mode is opt-in for comparison studies after a measured speed test. Training is kernel-launch bound (D-010), so concurrent processes may raise the total throughput; nobody has measured it or the cost of determinism.
- **acceptance:** (1) A SPEC committed before any run: the reference setup's default config, N = 1, 2, 3 and 4 concurrent training processes with fixed epochs and steps, at least 3 repeats each, the metric (total training steps per second across processes, and sec_per_step per process), the pre-registered rule that picks N, and a GPU-time estimate within 3 hours. (2) Every measurement starts only when the RUNBOOK GPU-free check passes, and the check is recorded. (3) REPORT.md gives, per N, the total steps per second and the per-process sec_per_step with their spread, the peak GPU memory, the GPU utilisation that N own processes produce (the watch level of NT-030 (4)), and the N the rule picks; the allowed N and the per-N utilisation level are also written to the result file that NT-030's `--parallel` reads. (4) The deterministic mode of D-025 is `seed_everything(seed, deterministic=True)`, which calls `tf.config.experimental.enable_op_determinism()` (src/neural_trade/utils/seeding.py:31-32). `import neural_trade` already sets TF_DETERMINISTIC_OPS=1 for every run (src/neural_trade/__init__.py:26), and that does not make GPU runs reproducible (RUNBOOK "Traps on this machine"). With TF_DETERMINISTIC_OPS=1 in both arms: sec_per_step with and without enable_op_determinism (at least 3 repeats each); whether two deterministic GPU runs give identical val_loss per epoch; and a list of any op that raises for lack of a deterministic GPU kernel. Note (window research review, 2026-09-28): with only TF_DETERMINISTIC_OPS=1 (set by `import neural_trade`), `tensorflow.python.util._pywrap_determinism.is_enabled()` already reports True in TF 2.10, so the 'without' arm must unset TF_DETERMINISTIC_OPS before the import, and the report states which switch actually changes results (docs/research/2026-09-28-window-free/README.md, Challenge).
- **source:** owner Q&A 2026-09-28 (round 7); docs/DECISIONS.md D-010, D-024, D-025
- **where it stands (2026-09-29):** SPEC 8f35053 (pinned), results 7ee2916, REPORT 426de4f (runs/experiments/gpu_measurements_v1/). The SPEC's rule allows N = 3 (1.24x total steps/s; N = 2 1.33x; N = 4 0.68x and one of its processes crashed with 0xC00000FD, so N = 4 has 1 repeat, not 3); determinism costs nothing (det_on / det_off 0.996) but same-seed runs differ at epoch 0 and no op raised; TF_DETERMINISTIC_OPS=1 already enables op determinism. parallel_n.json written. 0.47 GPU-hours. **Open:** QA of the REPORT against the SPEC (and the SPEC itself was not QA-checked before GPU time, a deviation the experimenter reported); then done. Follow-ups: NT-074; NT-030 note; RUNBOOK traps.

### NT-036

**Stability invariants in CI (strict mode, masks off)**

- **status:** done (2026-10-01): merged with NT-037 (nt-037 18b3479; QA Opus FAIL 541dee0 -> repair 1 -> FAIL on A4 only (2ffb6b4) -> repair 2 -> PASS on 18b3479). Strict mode lifts all 46 loss guards with per-guard counters (STRICT_LOSS_MASKS, default off, golden bit-for-bit); stability marker 11 tests in CI; NaN injection in input, gradient and loss term; post-clip norm of both groups tested; short run on the bundled CSV with per-epoch invariants.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/losses/functions.py, src/neural_trade/training/custom_model.py, src/neural_trade/core/config.py, pyproject.toml (marker), .github/workflows/ci.yml, tests/ (new stability tests)
- **why:** D-026: hard invariants in CI, with a strict mode that turns the masks off. The loss replaces non-finite values by 0 in 38 places (`tf.where(tf.math.is_finite(...))` in losses/functions.py), including the total loss itself (losses/functions.py:790). The total-loss part of the finite-step guard (custom_model.py:476) can therefore never fire: a NaN in any term becomes a silent 0, the step proceeds, and nothing counts how often it happened. Only non-finite gradients are counted (nonfinite_grad_steps, custom_model.py:132, 482).
- **acceptance:** (1) A `stability` pytest marker, registered in pyproject.toml and run by the CI unit job. (2) A strict mode (a Config switch, on in the stability tests) turns the per-term masks off, so a non-finite term makes the total non-finite and the step guard fires (test: an injected non-finite term counts one non-finite step). With strict mode off, `scripts/golden_run.py verify` passes (default unchanged). (3) Per-loss-term mask counters: each masked term counts its masked steps into metrics.jsonl, and a test that injects a NaN into one term sees that term's counter rise and no other. (4) On a short CPU run of the default config on the bundled data, the stability tests assert 0 non-finite steps; finite weights, head outputs and learned periods after every epoch; and that no gradient group is clipped on every step, no variance head sits at VAR_FLOOR for every sample and no learned period sits at its bound, for N consecutive epochs (N and the levels stated in the test). (5) NaN injection proves the guard: a NaN in the input window, in one gradient and in one loss term each leave the weights finite and raise the right counter, and the per-group clip (custom_model.py:498-507) keeps each group's post-clip norm at or below GRAD_CLIP_NORM (test).
- **source:** owner Q&A 2026-09-28 (round 8); docs/DECISIONS.md D-026; survey 2026-09-28

### NT-037

**Per-run gradient health at most 2% of sec_per_step, per-term probe behind a flag (absorbs NT-012)**

- **status:** done (2026-10-01): nt-037 18b3479 (see NT-036). Per-group grad norm max and clip counts, dead zones, contrib_* for every term summing to loss and val_loss (train and val, 1e-4), report 'Training health' with a per-epoch table, the probe (PROBE_GRADIENTS) per group trunk/head/indicator with value and gradient shares, cosine with the total and pairwise conflicts, verified against QA's own GradientTape to 7.4e-6; A4: DIRECTION_SKIP variance ratio per horizon on the default OHLCV config (definition to revisit, NT-110). Golden bit-for-bit; CPU cost within noise; model.submodules unchanged (168).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/training/custom_model.py (_update_diagnostics, train_step), src/neural_trade/core/outputs.py (LossComponents), src/neural_trade/losses/functions.py, src/neural_trade/metrics/tf_direction.py, src/neural_trade/telemetry/epoch_logger.py, src/neural_trade/evaluation/report.py (health section), src/neural_trade/visualization/training_dashboard.py, tests/
- **why:** D-026: health numbers in every run at no more than 2% of the training step's time, and a detailed per-loss-term probe (about 10%) behind a flag, so an unstable run can be attributed to its loss term. Only the epoch mean of the pre-clip global gradient norm is logged (custom_model.py:475, 286); there is no per-group maximum and no count of clipped steps (the clip is at custom_model.py:498-507). From NT-012 (absorbed): coherence_penalty is computed (losses/functions.py:593) but not logged, so the training dashboard draws an inferred 'other: coherence (not logged)' band (training_dashboard.py:98) and repeats the 0.1 factors of custom_loss by hand; the direction chance bands use n_val // steps although 11-17% of validation samples (19-26% on test) sit inside the deadband and are not scored (training_dashboard.py:1133).
- **acceptance:** (1) Per group (main, indicator), train only: grad_norm_max_main, grad_norm_max_indicator, grad_clip_steps_main and grad_clip_steps_indicator (steps whose pre-clip norm exceeded GRAD_CLIP_NORM) in metrics.jsonl (test on a 1-epoch CPU smoke run). (2) Dead-zone counters: val_dir_n_h0/h1/h2, equal to DirectionStats.mask_sum, and the counts of variance outputs at VAR_FLOOR and of learned periods at their bounds (test). (3) Per-term contributions for train and val_: contrib_* for every term of the total (losses/functions.py:770-788) with coherence_penalty among them; their sum equals loss / val_loss within 1e-4 relative (test). (4) The run's report shows the health numbers per group and per epoch: maximum norm against the clip, the share of clipped steps, non-finite steps and dead-zone counts (test on the text). (5) Cost: a micro-benchmark with the health numbers on and off (same seed, at least 5 repeats) shows at most 2% more time per step; the implementer reports the numbers, and the GPU check is the definition of done's sec_per_step comparison (D-018). (6) A probe behind a flag, off by default: per loss term, its share of the gradient norm and the cosine conflict between term gradients, per group, every K steps; with the flag on, a 1-epoch CPU smoke run has the probe keys and the shares sum to 1 within 1e-4; with it off, no probe key is written (test). (7) The training dashboard has no 'other: coherence (not logged)' trace for runs with these keys, the gradient panel draws the maximum with the clip count in the hover, and the direction chance bands use val_dir_n // steps; older runs without these keys still render (tests in tests/test_viz_training.py). (8) tests/test_custom_loss.py and tests/test_telemetry.py pass.
- **source:** owner Q&A 2026-09-28 (round 8); docs/DECISIONS.md D-018, D-026; NT-012 (integration_todo.md training requests: findings 38, 106b, NEW val_dir_n); survey 2026-09-28
- **amendment (2026-09-30, D-045):** the probe (6) also records, per term, the gradient norm on the shared trunk and the cosine with the total gradient, and the value share beside it (recommendation L7: every run reports both shares); the report shows the DIRECTION_SKIP logit's share of the direction logit variance (A4). Evidence: soft ECE 97% of the gradient direction in the CPU probe (A_losses.md section 7).

### NT-038

**Stability harness and config guard (refuse hyperparameter regions known to fail)**

- **status:** done (2026-10-07): nt-038 (implementer Sonnet), merged as e766d57. Harness (experiments/stability.py: scale and volatility x0.1/x10, extreme-input fuzzing, fault injection in input/loss term/gradient, wide-span horizons 5/60/240, a slow-periods CPU proxy; 3 seeds; strict mode; cases as engine scenarios, verdicts indexed as stability/*, REPORT with the thresholds hash), config guard (core/guard.py: Config.validate refuses a config inside a failing region naming region/case/reason/report; the sweep spaces trim or prune regions), StabilityGuard (training/stability_guard.py: strict mode stops on a non-finite term and names it; a NaN gradient with finite losses stops unattributed, the documented limit), `neural-trade stability [--dry-run]`, the BATCH_SIZE x LOOKBACK^2 memory warning (close-only evidence, unvalidated for OHLCV). Thresholds `configs/stability_thresholds.yaml` sha256 0b706aa2c9415a2e7c34ee4183b174c055b6ec965b9aaa9646a6f7abd9e7f36e: written once before any real harness run (committed alone in 8448523, after qa-deep's evidence from 54 stored runs showed the first draft (sha 3ff83b6e...) unsound: coverage did not read the variance head and ignored n_eff, periods-at-bound 0 failed 8 of 16 healthy cells, two synthetic broken runs passed), from stored training runs and not from harness runs; FROZEN from here: any change is a new file stability_thresholds_v2.yaml named in NT-051's SPEC before GPU time. QA history: qa-deep FAIL on 9514bd9 (fuzz transforms outside the used bars so fuzz_constant/jumps tested nothing; the reference profile could not plan its cases; calibration off; thresholds unsound), repair 1, qa-deep PASS on ce35529: fuzz cases now change the metrics, 15 cases plan under both profiles, 48 of 54 stored runs pass (the 6 failures are runs that never completed), both synthetic broken runs fail, 10 of 10 mutations caught, golden 455/455, scenario identity unchanged for 17 scenarios. Fast 2199 passed + 2 memory-only failures that pass alone; stability marker 16 passed. Follow-up before NT-051: NT-187.
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Builds on NT-141 (the static validate gaps). Add a wide-span horizon case (5/60/240) to the harness: with a pooled scaler the scaled variances are 0.054/0.586/2.359 against v_ref 1 and VAR_FLOOR 1e-4.
- **priority / type / role:** P1 / feature / implementer
- **area:** a harness module in src/neural_trade/experiments/ whose cases run through the engine (NT-026), a pre-registered thresholds file under configs/, src/neural_trade/core/config.py (validate), the sweep search spaces (NT-030), tests/
- **depends on:** NT-026 (experiment engine), NT-029 (config metadata), NT-030 (sweeps and search spaces), NT-036 (invariants and strict mode), NT-037 (health numbers and the per-term probe)
- **why:** D-026: an on-demand stress harness (scale and volatility sweeps, extreme inputs, fault injection, three seeds) that every new setup must pass, with thresholds pre-registered, inside the experiment engine (owner Q&A 2026-09-28, round 1) and in strict mode in CI and in the harness (round 8). The owner added: "this should be configured to not allow a configuration of hyperparameters that would fail the system", so Config.validate and the sweep search spaces refuse regions the harness shows to fail, before a run starts. An unstable run is attributed to its loss term and fails loudly; Optuna prunes it and the leaderboard shows it as failed. The first real run on the reference setup is NT-051; the runs for N = 2 and N = 4 horizons are NT-052.
- **acceptance:** (1) The thresholds file is committed before the harness's first real run and not changed afterwards; its hash appears in every harness report. (2) The harness runs on demand: input scale and volatility x0.1 to x10, extreme-input fuzzing (constant windows, jumps, very large and very small prices), fault injection (a NaN in the input, in one loss term and in one gradient), 3 seeds each. The harness runs in strict mode (NT-036). Its cases run as engine scenarios, and their runs and verdicts are recorded in the run store and its index (test on a tiny CPU case). It writes a REPORT.md (for example runs/stability/<id>/REPORT.md) with pass or fail per case against the thresholds and, for a failure, the loss term the per-term probe blames. (3) A tiny CPU version runs under the `stability` marker. (4) An unstable run stops with an error that names the loss term (test by fault injection), and the sweep records it as failed (NT-030). (5) The harness writes the failing regions in a machine-readable file; Config.validate refuses a config inside one, naming the region and the report (test with a synthetic failing region), and the sweep search spaces exclude those regions (test). The first real run on the reference setup is NT-051 (experimenter).
- **note (2026-09-29, micro loop H4):** the config guard should refuse (or warn on) BATCH_SIZE x LOOKBACK^2 combinations that exceed GPU memory: at LOOKBACK 240, batch 2048 and 512 both OOM on the RTX 4070 Ti (attention softmax [B, 4, L, L]); measured in runs/scenarios/micro_lookback/ failed cells.
- **source:** owner Q&A 2026-09-28 (rounds 1, 8); docs/DECISIONS.md D-021, D-026
- **amendment (2026-09-29, D-037):** a named long-memory case: slow periods starting at 1,440 and 10,080 bars with INDICATOR_LR_MULT 5 and 1, plus the per-channel scale normalisation variant (B/ item 5 of the plan's evidence).
- **amendment (2026-09-30, D-045):** the memory guard counts both L^2 tensors: the batched EWMA weights [B, K, L, L] (K = 18 today; about 8.5 GB per float32 copy at B 2048, L 240, an estimate) and the attention scores [B, 8, L, L]; the threshold comes from a GPU memory profile the experimenter records (B_model_indicators.md 1.3).

### NT-039

**Pre-registered A/B: gradient-based loss weighting against today's value calibration**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** runs/experiments/loss_weighting_v1/ (SPEC.md, REPORT.md), an engine scenario spec (NT-026); code for the variants is an implementer item merged before the runs
- **depends on:** NT-032 (paired comparator), NT-037 (per-term gradient shares)
- **why:** D-026: measure first, then one pre-registered A/B of gradient-based loss weighting against today's value-based calibration of the loss weights (training/lambda_calibration.py). NT-037's per-term gradient shares and conflicts are the measurement.
- **acceptance:** (1) A SPEC committed before any GPU time: the hypothesis, at most 3 variants against today's calibration as the baseline, the dev folds and seeds for any choice, the judgement folds and seeds of (3), the metrics with their minimum effects, the guard-rails, and a GPU-time estimate within 3 hours (pre-registered A/B studies keep that limit, D-024) or the owner's approval. (2) The code for the variants is merged through an implementer item that the SPEC names. (3) One verdict by the paired comparator (NT-032). A verdict's pairs are (seed, fold) over judgement folds that no choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more held-out folds from the long history once NT-041 exists); at least 5 pairs (lead's reading of D-025, OPERATING_MODEL "Sweeps and pre-registered studies"). (4) REPORT.md gives the verdict, the numbers with their noise, every run id and NT-037's health numbers per variant. A negative or inconclusive verdict closes the item.
- **source:** owner Q&A 2026-09-28 (round 8: measure, then one pre-registered A/B); docs/DECISIONS.md D-024, D-025, D-026
- **amendment (2026-10-01, QA of NT-101):** today's value calibration (lambda_calibration.py:41-56) equalises the per-horizon AVERAGES of dir, NLL, CRPS and soft ECE and vol without its 0.1 factor, while the total uses horizon SUMS and 0.1 x vol: after value calibration these four terms weigh 3x a point term and vol 0.1x (QA script D:/nt_qa/nt101_check.py). The SPEC must state this for the baseline arm; the gradient arm (NT-101 after its repair) equalises the terms as they enter the total.
- **amendment (2026-10-01, re-QA of NT-101, PASS on 0a563e1):** the SPEC must also account for: (a) gradient-mode weights come from a 12-batch MEAN of heavy-tailed per-batch norms, relative SE 9-40% (ece and long worst; fresh-batch spread max/min 1.6-1.9); consider a median or more batches as a variant setting, not a silent change; (b) the reference scale differs between modes (gradient: mean of the 8 measured terms; value: all 13 active terms), so ext and the physics terms (unrescaled, damping 0) sit at a different relative weight per arm; (c) coherence (trunk norm 5.6, about 36% of an equalised term) is calibrated by neither mode; (d) the gradient pass costs x7-9 the value pass on CPU (GPU not measured); (e) an OOM inside calibrate_loss_weights falls back silently to the configured lambdas with only a warning: the SPEC's guard-rail must check meta.json calib_mode per run. Evidence: QA scripts D:/nt_qa/nt101r_check.py, nt101r_noise.py.
- **amendment (2026-12-02, NT-323):** with `DIRECTION_DEEP_ZERO_INIT` on (the default after D-073), the direction term's gradient into the trunk is exactly 0 at calibration time, so `CALIB_MODE=gradient` cannot rescale lambda_dir. The SPEC states how the gradient arm treats the direction term (calibrate after the head leaves zero, or leave the term out), and the variants' implementer item tests it.

### NT-040

**Annualisation ignores the bar size (Sharpe and Sortino overstated by sqrt(k) at k-minute bars)**

- **status:** done (2026-10-01): performance.periods_per_year(bar_minutes, calendar='24/7') is the one function; the CLI backtest, the notebook explorer (run, compare_strategies), the engine scorer, rescore and the frozen set (backtest_gate.py, ablation.py: fixed, not refused) set bar_minutes from RESAMPLE_MINUTES; RESAMPLE_MINUTES tunable. QA (Opus) PASS on 09bdbc3: its own RESAMPLE_MINUTES=5 run through CLI, explorer.run, explorer.compare, scorer and rescore gives sharpe_net = per-bar x sqrt(105,120) on all five; 1-minute rescore of runs/scenarios/reference_default (72 entries) byte-identical (sha256 fc1bad3f...66b6); golden equal; stability 11. Merged 571e5de (fast 1875, ruff clean). Follow-up: NT-113.
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py (BacktestConfig), src/neural_trade/strategy/performance.py, src/neural_trade/strategy/params.py (build_backtest_config), src/neural_trade/cli.py, src/neural_trade/notebook/backtest_ui.py, the frozen set (D-023; a bar-size guard only), the engine's scorer (NT-026), the tunable flag of RESAMPLE_MINUTES (NT-029) and the sweep's bar-size refusal (NT-030), tests/
- **depends on:** NT-026 (experiment engine: the scorer)
- **why:** BacktestConfig.bar_minutes (strategy/backtest.py:45) sets periods_per_year (:66-67), but no caller sets it from the Config: scripts/backtest_gate.py:53, experiments/ablation.py:162 (no BacktestConfig passed, so the default), cli.py:119 and :125, and notebook/backtest_ui.py:330 and :500 all keep the default 1.0. With RESAMPLE_MINUTES = k (core/config.py:68), Sharpe and Sortino are annualised with k times too many periods per year and overstated by sqrt(k). MINUTES_PER_YEAR = 525,600 (strategy/performance.py:9) assumes a 24/7 market, which the MVP assumes (VISION "Not in the MVP"; D-022). No effect on the 1-minute reference today (k = 1); it becomes P0 before any other bar size runs.
- **acceptance:** (1) Every live path that builds a BacktestConfig for a run sets bar_minutes from that run's Config (RESAMPLE_MINUTES today, the dataset spec after NT-041): the CLI backtest, the notebook explorer and the engine's scorer. The frozen set (D-023), which includes experiments/ablation.py and scripts/backtest_gate.py, either gets the same fix or refuses a bar size other than 1 minute with a clear error. (2) A test with RESAMPLE_MINUTES = 5 checks, through each live path, that the annualised Sharpe equals the per-bar Sharpe x sqrt(525,600 / 5). (3) Periods per year come from one function of the bar size and a named calendar assumption (24/7 by default), so a market with sessions can set it later (test: the default gives 525,600 / bar_minutes). (4) 1-minute numbers are unchanged: the existing backtest tests pass, and a reference backtest's summary is identical before and after. (5) The two guards that wait for this item are lifted where their items are done: RESAMPLE_MINUTES becomes tunable in NT-029's metadata, and the sweep's 1-minute refusal of NT-030 (9) goes (test).
- **source:** survey 2026-09-28 (callers re-checked in code on 2026-09-28); docs/DECISIONS.md D-022
- **note (2026-09-29, NT-026):** the experiment engine's scorer already passes `bar_minutes` from RESAMPLE_MINUTES to the backtest; the frozen `scripts/backtest_gate.py` and `experiments/ablation.py` still use the default.

### NT-041

**Dataset spec and wall-clock configuration (window, horizons, blocks, costs, fingerprint, gaps)**

- **status:** done (2026-10-07): nt-041 (implementer Sonnet; 4 stages + repair round 1), merged as e3bc0e4. Criteria (1)-(8) met, with these readings: (4) the cost profile defaults to 0 bps (D-044 supersedes the '13 bps' in the criterion's text: it is amended here); (6) the 7-day training block and the blocks in time are met for the `timed` layout (TRAIN 7 d, VAL 2 d, CAL 2 d, TEST 5 d, purge gap LOOKBACK + max(H)), which is NOT the default: the default stays `tscv` (NT-195, owner decision: making `timed` the default moves every run's blocks). Delivered: Config SYMBOL/QUOTE_CURRENCY/WINDOW_MINUTES/HORIZON_MINUTES/EXTENDED_TREND_MINUTES with DatasetSpec (minutes converted to bars on every Config path; a non-dividing length refused naming the field); dataset fingerprint (sha256, first/last timestamp, bar count, hole record) and setup in every run's meta and every leaderboard row (index migrated on every open, a read-only old index read with n/a); the effective cost profile on the board, in the setup and in rescore; labels from the spec (visualization/labels.py, 11 modules, 'USDT' not '$'); walk-forward folds at dates or spacing recorded in meta; GAP_POLICY drop (the cap, folds and purge gaps are cut on the UNDROPPED grid, so no block moves; hole-spanning windows are removed inside their blocks; a stored cell whose blocks lose windows to a hole and has no gap record is not matched as done) and a break marker at a hole inside the OOS block (the engine closes an open position at the last decision bar before the hole, no entries at a break; exposure mode refuses a block with a break); PR #15 sub-points (a)-(g) (bar-size check, verify_run_dataset in notebooks 02-04 and 07, zero/negative close refused, stable dedupe, epoch timestamps by magnitude, bootstrap block max(80, 4 x longest horizon), the first-anchor off-by-one in 7 places). QA history: qa-deep FAIL on d99ab26 (P1-A cost profile disqualified every leaderboard row; P1-B old index crashed read-only paths; P1-C the hole re-laid every fold of 6 long-file scenarios by 79 bars under an unchanged identity), repair round 1, qa-deep PASS on 8116227: at the reference nothing moves (golden_nt117 455/455; window arrays bit-equal for 5 configurations; the one intended difference is the zero-filled first sequence when a lag >= LOOKBACK); 0 block boundaries moved in 17 scenarios (12 data keys); the real stored-cell recount is unchanged (loss_prune_v1 6 of 18; h4h_360d, long_360d, long_360d_stab already did not match); the break semantic accepted (no change without a hole: 5 stored loss_prune_v1 cells rescore equal to the last field). Fast 2383 passed + the notebook check until the notebooks are executed; stability 17. Follow-ups: NT-193 (purge gap vs lags), NT-194 ('$' leftovers), NT-195 (owner: `timed` default), NT-196 (P3: hole exits reason, rescore skip, tests, SKIP_LAGS in minutes D-045, fold roles D-037).
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** (a) bar_minutes comes from RESAMPLE_MINUTES (experiments/dataset.py:50, scorer.py:306): compare the declared bar size with the measured median spacing and refuse a mismatch. (b) Notebooks 02-04 rebuild blocks from a hard-coded CSV (build.py:255/271, 325/340; backtest_ui.py:192-203): loaders check the fingerprint. (c) A zero/negative close passes `validate_ohlcv_frame` (data/loaders.py:32-41). (d) `sort_dedupe` uses an unstable sort (preprocessors.py:38). (e) epoch-ms timestamps parse as ns (:27). (f) Bootstrap BLOCK fixed at 80 (statistics.py:230): CIs 44% too narrow at h 240. (g) The window-start off-by-one (windowing.py:69, 129, 144, 165, 190) is live in micro scenarios with EXTENDED_TREND_PERIODS >= LOOKBACK. (h) max_hold fixed at 30 bars (strategies.py:50, 140, 189, 255).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/core/config.py, src/neural_trade/data/ (loaders, splits, windowing, processor), src/neural_trade/strategy/backtest.py (cost profile), src/neural_trade/evaluation/, src/neural_trade/visualization/ (labels), src/neural_trade/experiments/ (run meta), configs/, tests/
- **depends on:** NT-026 (experiment engine), NT-031 (leaderboard rows), NT-040 (annualisation)
- **why:** D-022: generality designed in now, only the reference setup tested in the MVP. Today the window and horizons are in bars (LOOKBACK, core/config.py:66; HORIZON_STEPS, :78), the val and cal blocks are fractions of the sequences (VAL_FRACTION and CAL_FRACTION, :70-71) inside N_FOLDS TimeSeriesSplit folds (:72), the data file is one CSV_PATH (:65), and costs are BacktestConfig defaults (fee 10, half-spread 1, slippage 2 bps per side; strategy/backtest.py:37-39). Figure labels are hard-coded: 'BTC' in visualization/matplotlib_splits.py:11, 26, 28, and '$' currency labels (in text and in d3 formats) in nine figure modules. Nothing checks for missing bars (the purge gap in data/splits.py is a gap between blocks, not a time gap in the data), and the local 2017-2025 file spans years of exchange history. The owner set the training block to 7 days, with the other blocks at their own configured lengths, and kept the long file for walk-forward folds over months (owner Q&A 2026-09-28, rounds 5, 5b).
- **acceptance:** (1) A dataset spec: symbol, quote currency, bar size and data file; the window and horizons in wall-clock minutes, converted to bars from the bar size; a length that does not divide exactly is refused (test). (2) The reference defaults give today's bars (a 60-minute window is 60 bars, horizons 10/15/20 minutes are 10/15/20 bars) and `scripts/golden_run.py verify` passes. (3) Every run's meta.json and every leaderboard row carry the dataset fingerprint (file sha256, first and last timestamp, bar count) and the setup (test). (4) Costs are a per-instrument profile (fee, half-spread, slippage per side) whose default equals today's 13 bps per side, and backtests read it from the spec (test). (5) Labels come from the spec: figure titles and axes name the symbol, the bar size and the quote currency, and a test finds no hard-coded 'BTC' label and no hard-coded '$' currency label (text or d3 format) left in src/neural_trade/visualization. (6) The training block is 7 days by default, and the val, cal and out-of-sample blocks have their own configured lengths in time; the purge gap stays (D-005) (test on the block lengths in bars). (7) Walk-forward folds over the long history: the data file is configurable, folds are placed at configured dates or spacing, and each fold records its dates in meta.json (test on a synthetic multi-month file: the folds fall in different months and their blocks never overlap). The bundled 30-day file stays the default for tests and CI. (8) Gap policy: missing bars are detected, no input window or target spans a gap, and the number of windows dropped is recorded in meta.json (test on a synthetic file with holes).
- **source:** owner Q&A 2026-09-28 (rounds 1, 5, 5b); VISION "The reference setup"; docs/DECISIONS.md D-022; survey 2026-09-28
- **amendment (2026-09-29, D-037):** from the window-free plan: detect forward-filled flat zero-volume runs; gaps and flat runs of 60 minutes or less are elapsed time, longer ones reset (series mode) and are counted in meta.json; do not drop anchors for short filled runs; fold roles (dev or judgement), a judgement fold's read range disjoint from every choice run's blocks (refused otherwise, test); a configurable out-of-sample length (5 days for the A/Bs); meta.json records each run's read range (A/ item 4 and C/ item 3 of the plan's evidence).
- **amendment (2026-09-30, D-045):** SKIP_LAGS (gru_attention.py:20, hard-coded bars) becomes a config field in wall-clock minutes, and learned periods are reported in minutes as well as bars (recommendation U4).

### NT-042

**Variable number of horizons**

- **status:** done (2026-10-09): merged as ea9fd5e (nt-042 6f82837, code d3b4da0; implementer Opus (loss/training code: escalated); qa-deep PASS). One source of horizon keys (core/horizons.py: h0..h{N-1}, primary index N // 2), pairwise physics terms averaged over every neighbouring pair and scaled 2/(N-1) (exactly 1 and no extra op at N = 3), point-loss weights by role (h0 LAMBDA_SHORT, last LAMBDA_LONG, between LAMBDA_POINT), per-term N rules (vacuum cross-horizon std, HD mean variance, overflow mean residual, sign disagreement mean over pairs, smoothness over interior horizons: 0 at N = 2), lambda calibration for role groups (value mode mean, gradient mode sum), ensure_predictive_outputs checks names, horizon colours extend by theme.HORIZON_EXTENSION (#17becf, #e7298a, #bcbd22), Config.validate requires N >= 2 (the pairwise terms need a pair; D-022 'any number' read as N >= 2: lead's reading, recorded here). qa-deep with its own evidence: N = 3 bit-identical (golden 461/461; three extra variants incl. gradient calibration, student_t NLL, pnl_utility, gru_small, linear_indicators: 697/507/495 arrays bit-equal incl. a sha256 of the weights after each of 38 batches; the traced train_step graph is identical: 15,960 ops, same ordered type+shape hash); 408 numpy recomputations of the N rules for N = 2..5 with 0 failures; N = 2 and N = 4 end to end on CPU (bundle, npz round trip, four strategies, figures looked at); stored three-horizon runs and the legacy bundle load bit-identically; CPU train_step base 0.3617 s vs new 0.3667 s (+1.4%, within the 5% round scatter, tactical shards running, graph identical). Merged head: fast and slow suites run on ea9fd5e (see STATUS). Follow-ups NT-212 (tests for 7 surviving mutants at N >= 4), NT-213, NT-214. Process note: the implementer ran `git stash push -u` once (forbidden by CLAUDE.md) and popped it at once; QA verified nothing was lost, the stash list is empty.
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Before relaxing validate, one source of horizon keys: three-horizon literals at signals.py:189, report.py:1030, analytics_tables.py:318. Add PRIMARY_HORIZON (index 1 hard-wired, e.g. strategies.py:275); a per-term N rule for coherence, vacuum, HD and overflow; a per-horizon loss wiring test (17 of 24 loss mutants survive); `ensure_predictive_outputs` checks count and shape, not names (models/registry.py:31-38).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/core/config.py (validate), src/neural_trade/core/outputs.py (LossComponents, PredictiveOutputs), src/neural_trade/models/gru_attention.py, src/neural_trade/losses/functions.py, src/neural_trade/training/custom_model.py, src/neural_trade/calibration/, src/neural_trade/serving/, src/neural_trade/evaluation/, src/neural_trade/strategy/signals.py, src/neural_trade/visualization/ (theme.py and every figure), tests/
- **depends on:** NT-038 (stability harness), NT-041 (dataset spec)
- **why:** D-022: a variable number of horizons now. Config.validate refuses anything but three ("the architecture has exactly three horizon towers", core/config.py:257-258). LossComponents is a fixed 34-element tuple with h0/h1/h2 fields (core/outputs.py:22-24), unpacked by position in train_step and test_step (custom_model.py:455-466, :564-575). The pairwise terms are written for two pairs: Casimir (losses/functions.py:328) and IFE (:442-443) sum the (h0, h1) and (h1, h2) terms, while the direction-disagreement part of the coherence penalty averages them (:572). Horizon colours are three fixed entries (theme.py:28-30).
- **acceptance:** (1) The model towers, the heads, LossComponents, calibration, serving, the evaluation report, the figures and the strategies' signal frame work for N horizons; tests run N = 2, 3 and 4 on CPU. (2) Pairwise physics terms run over every neighbouring pair (h_i, h_i+1) and are averaged, scaled so that N = 3 gives today's value exactly for each term (lead's reading of D-022, since Casimir and IFE sum their two pairs today; the golden run decides). (3) N = 3 reproduces today's numbers: `scripts/golden_run.py verify` passes against a recording made on the base commit. (4) Colours: h0 blue, h1 orange, h2 green; beyond three, theme.py extends in a fixed order with colours checked against the reserved status, LONG/SHORT and costs colours (test). (5) Saved runs with three horizons still load: serving bundles, metrics.jsonl and eval reports (test on fixtures). The stability-harness runs for N = 2 and N = 4 on the reference data are GPU work and belong to NT-052 (experimenter), not to this item.
- **source:** owner Q&A 2026-09-28 (rounds 5, 5b); docs/DECISIONS.md D-014, D-022; survey 2026-09-28

### NT-043

**Learned indicators on price against the textbook defaults (notebook 07)**

- **status:** done
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/visualization/ (a new figure module; indicator_evolution.py read, not rewritten), src/neural_trade/registries/visualizations.py, scripts/notebooks/build.py, scripts/notebooks/README.md, notebooks/07_discovered_indicators.ipynb (new), tests/test_viz_indicators.py
- **depends on:** none; may run in parallel with MVP-1 (files disjoint from NT-026 and NT-029; coordinate with NT-027 and NT-028 on visualization/)
- **why:** VISION "What every run delivers": the discovered indicators are the product, drawn on the price chart next to the textbook defaults. D-027: this is the first comprehension view, and D-014 applies to it in full (owner Q&A 2026-09-28, round 9: no simplified tier). Today indicator_evolution.py shows the periods over epochs and the periods applied per window (notebooks 01 and 04; build.py:228-229, :435-436), but no figure draws the indicators themselves on price. The configured starting periods are MA_SPANS, MACD_SETTINGS, RSI_PERIODS and BB_PERIODS (core/config.py:142-145).
- **acceptance:** (1) A figure draws, on the price of a chosen block and window, the learned moving averages and Bollinger lines, each next to the same indicator at its configured textbook period, with learned and textbook told apart by line style and named in the legend; horizon colours are not used for indicators (D-014). (2) RSI and MACD panels show learned against textbook on the same window. (3) Panels show how each period moved over training (from metrics.jsonl) and how it varies per window (the applied periods, including the meta_adjust shift), with a table of learned against textbook periods and their change. (4) Rich per D-014, theme.py throughout: every indicator family present, no empty panel (theme.empty_panels), and the figure within the size budget of the other figure tests (tests). (5) The figure is registered in Visualizations (D-002). (6) notebooks/07_discovered_indicators.ipynb is generated by build.py on a saved run and passes the notebook tests; its real execution is the notebook routine of the definition of done. scripts/notebooks/README.md lists notebook 07.
- **source:** owner Q&A 2026-09-28 (rounds 4, 9); VISION "What every run delivers"; docs/DECISIONS.md D-014, D-027, D-028
- **evidence (done 2026-09-29):** branch nt-043, c62d6f4, merged as 71fa02f; notebook 07 executed on run 20260924T182915Z-1aeff1c-dirty-af67ee43 (served epoch 19) in 31ac3ab: 1 figure, 199 traces, 0.3 MB, check clean; the lead looked at the render. visualization/discovered_indicators.py (registered as `discovered_indicators`): every family x 3 copies, learned solid against textbook dashed on price, RSI and MACD panels, periods over training with the per-window applied strip, and the table; the lines equal the served model's channels to float32 round-off (QA re-derived: MA <= 2.9e-6, MACD <= 4.3e-6, RSI <= 1.7e-5). 14 tests in tests/test_viz_indicators.py. QA PASS (fast 731 passed, slow 13 passed, ruff clean). Findings: NT-058.

### NT-044

**Guides for the owner and reviewers, README landing page, ARCHITECTURE**

- **status:** done (2026-10-08): merged (nt-044 ac16ca8; implementer Sonnet + repair 1; Opus QA FAIL on ba71e8f, repair 1 verified by the lead against the QA list by reading the delta and the docs tests: 50 passed). README landing page (no status numbers: qualitative statements and links to STATUS and capacity_v1/REPORT.md), docs/ARCHITECTURE.md (module map, layering rules, registries; the layer order labelled the author's reading; 7 subpackages on import cycles of 3 or more stated as debt), docs/guide/{concepts,reading-figures,experiments,own-data}.md; tests/test_docs_guides.py (30+ fast, 1 slow worked example on a tiny CPU scenario; links, backticked paths, every Visualizations key and notebook figure function, every subpackage, documented CLI commands with allow_abbrev=False, Config keys named in the guides). QA verified 34 claims (sweep budget numbers, CLI, import graph, registries). Fast 2503 passed + 1 skipped on ac16ca8 (-n 4). Follow-ups NT-209, NT-210, NT-211.
- **priority / type / role:** P1 / docs / implementer
- **area:** docs/guide/concepts.md, docs/guide/reading-figures.md, docs/guide/experiments.md, docs/guide/own-data.md (all new), README.md, docs/ARCHITECTURE.md (new), a docs test in tests/
- **depends on:** NT-026, NT-030, NT-031 and NT-034 for experiments.md and the README's sweep quick start; NT-041 for own-data.md; NT-027 for the layering rules in ARCHITECTURE.md. The other parts can be written earlier.
- **why:** The audience is the owner and a few reviewers, and the docs are in English (D-019). The owner asked for short guides (concepts, reading the figures, sweeps and the panel, own data) and for the README as a landing page with a quick start (owner Q&A 2026-09-28, round 9). The README (250 lines) mixes install, performance, CLI, API, evaluation, backtests, the ablation and layout; there is no architecture document (the registry design docs are in docs/archive).
- **acceptance:** (1) concepts.md explains the learned indicators, the horizons and heads, costs, dev folds against the test fold, and the yardstick, linking to VISION and DECISIONS instead of repeating them. (2) reading-figures.md covers every figure the notebooks draw: what it shows, its noise band or reference, and how to read it; a test checks that every Visualizations key and every figure function called in scripts/notebooks/build.py is named in it. (3) experiments.md covers scenarios, quick and Optuna sweeps and their GPU budget, the panel, the leaderboard (the ranking column against the test columns) and verdicts by the paired comparator, with a worked example on the reference setup whose commands a test runs on a tiny CPU scenario. (4) own-data.md covers the CSV format, the dataset spec, the wall-clock window and horizons, the cost profile and the stability harness a new setup must pass (D-026). (5) README.md is a landing page: what the project is, a quick start whose commands the CLI smoke test exercises, links to the guides and to docs/ARCHITECTURE.md, and a link to docs/STATUS.md for the status (the README carries no status numbers; NT-010 checks those in STATUS). (6) docs/ARCHITECTURE.md gives a module map (one line per subpackage), the layering rules that NT-027's test enforces, and the registries; a test checks that every subpackage of src/neural_trade is listed. (7) Every relative link in README.md, docs/ARCHITECTURE.md and docs/guide/*.md resolves (test).
- **source:** owner Q&A 2026-09-28 (round 9); docs/DECISIONS.md D-019

### NT-045

**Notebook overlap: each figure gets one home**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** scripts/notebooks/build.py, notebooks/ (00-07), tests/test_notebooks_thin.py
- **depends on:** soft: NT-043 (notebook 07 may become the home of the indicator figures)
- **why:** D-028: notebooks 00-05 keep their numbers and roles, new notebooks are added, and each figure gets one home. Today 01 and 04 draw the same 10 figures: the training dashboard, direction detail and loss terms (build.py:138-140 and :401-403), the direction, delta, variance, confidence and coherence analytics (:180-207 and :420-425), and the indicator evolution and applied periods (:228-229 and :435-436); they also print the same tables. 02 and 03 share 2: the trading dashboard and the trade analytics (:276-279 and :341, :351).
- **acceptance:** (1) Each figure is drawn in exactly one notebook; a test over the cells that build.py generates fails when a Visualizations key or figure function is called in two notebooks (any exception is listed in the test with its reason). (2) The notebooks keep their numbers and roles (D-028), and a notebook that gives up a figure links to its home in a markdown cell. (3) No figure is lost: the set of figures across the notebooks after the change contains every figure drawn before (test against a list taken from the base commit's build.py). (4) The notebooks are regenerated by build.py, and the notebook tests pass; their execution is the notebook routine of the definition of done.
- **source:** owner Q&A 2026-09-28 (round 6: keep 00-05, add new ones, trim the overlap); docs/DECISIONS.md D-028; survey 2026-09-28 (overlap re-counted in build.py on 2026-09-28)

### NT-046

**Indicators package and registry with today's four families**

- **status:** done (2026-09-29): c919338, merged into remediation/plan; QA PASS on every criterion, the decisive one reproduced independently (QA's own golden record at f5aee70, verify at c919338: golden_equal true, 273 arrays, max|diff| 0 - bit-for-bit); layer timing equal within noise (D-018); fast 948 / slow 14 / ruff clean. QA P2/P3 findings: configured_periods cannot list an omitted dict param's textbook default (documented); dead momentum_raw_vars branch in learnable_indicators.py (D-029 candidate for a later item).
- **priority / type / role:** P1 / feature / implementer
- **area:** a new indicators package (for example src/neural_trade/indicators/), a new Indicators registry next to the nine of D-002 (for example src/neural_trade/registries/indicators.py), src/neural_trade/models/layers/learnable_indicators.py, src/neural_trade/models/gru_attention.py, src/neural_trade/core/config.py, src/neural_trade/registries/layers.py, tests/
- **depends on:** NT-026 (experiment engine)
- **why:** D-027, owner: "I want the list of indicators to be extendable and easily integrated via registry". D-031 (indicator Q&A 2026-09-28): one registry entry per family, declaring its inputs, its learnable parameters with textbook defaults and bounds, its output channels and how it is drawn (round B); the config lists the instances, 3 per family (round C); the adaptive per-window periods stay, with a switch that turns them off (round A). Today the families are fixed: LearnableIndicators builds MA, MACD, RSI and Bollinger logits (learnable_indicators.py:49-101) from four Config lists (core/config.py:142-145), the meta_adjust width is computed from the same lists (gru_attention.py:52-56), and the Layers registry selects the whole layer by role (gru_attention.py:59; registered in registries/layers.py:58 as '18 learnable EWMA periods -> 31 MA/MACD/RSI/Bollinger channels'). This item moves today's four families into the registry with no number changed; NT-047 adds the OHLCV input and the new families.
- **acceptance:** (1) An Indicators registry, strict like the nine of D-002 and covered by the registry contract tests (tests/registries/test_contracts.py), holds one entry per family for today's four (MA/EMA, MACD, RSI, Bollinger). Each entry declares its inputs (the close today), its learnable parameters with textbook defaults and bounds, its output channels and its drawing spec (on price or in its own panel) (test). (2) The config lists each family's instances. The default is 3 per family with today's starting periods (MA 5/10/30; MACD 12/26/9, 5/35/5, 8/17/9; RSI 9/14/21; Bollinger 10/20/25), in bars today and in wall-clock time once NT-041 exists. Config files that set MA_SPANS, MACD_SETTINGS, RSI_PERIODS or BB_PERIODS still load and give the same instances (test). (3) The model builds its indicator channels from the registry entries the config lists (18 learnable periods -> 31 channels by default, as today). A family is added by one registry entry and a config line, without editing the model or the training pipeline (test with a toy family registered in the test). (4) The adaptive per-window shift (meta_adjust) is kept, with one switch that turns it off: with it off, every applied period in every window equals the family's learned global value (test). NT-033's frozen twin uses the same switch (whichever item lands first creates it; the other reuses it). (5) No number changed: `scripts/golden_run.py verify` passes against a recording made on the base commit, saved serving bundles still load and predict identically (test on a fixture), and the notebooks build with no drift other than import lines.
- **source:** owner Q&A 2026-09-28 (round 4); indicator Q&A 2026-09-28 (rounds A-C); VISION "Also in the MVP"; docs/DECISIONS.md D-002, D-027, D-031
- **amendment (2026-09-29, D-037):** each family's registry entry also declares M(eps), the bars after which its state's dependence on the start is below eps (for a single EWMA ceil(ln eps / ln(1 - alpha_min)) after the maximal shift), with a per-family test that it is at least the empirical offset-invariance value (the plan's 'Warm-up' section).

### NT-047

**OHLCV input and the new indicator families, all learnable and on by default**

- **status:** done (2026-10-01): QA PASS on 72d3838 (after repair round 1); merged 7b1a8ae on the owner's answer to question 7 (D-047: OHLCV with all 14 families by default, the 1.6x step cost accepted). Merge resolution: build_windows(close, df) returns the model windows and prepare_datasets_from_windows takes them (NT-088's split), so the screen cache carries them; test_pnl_utility reads the close channel. Fast suite 1156 passed, slow suite 24 passed on the merge.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/data/ (sequence building: OHLCV windows), the indicators package and registry (NT-046), src/neural_trade/models/gru_attention.py, src/neural_trade/core/config.py, src/neural_trade/serving/ (input shape), tests/
- **depends on:** NT-046 (indicators registry); NT-053 (the window-free plan: the input path and the indicator forms may change; D-032)
- **why:** D-031 (indicator Q&A 2026-09-28): the MVP catalogue has all four groups of families: today's four; range / volatility (ATR, Stochastic, Williams %R, Keltner); volume (OBV, VWAP, MFI); trend strength / channels (ADX/DMI, CCI, Donchian). The model input therefore becomes OHLCV. Owner: "All should be learnable", with smooth (differentiable) versions where needed. All families are on by default, 3 instances each. Combinations are left to the network, owner: "the combination are what the network does automatically, it's the core of it's mechanic. I don't think it needs any extra mechanism", so this item adds no gate or selection layer. Today the sequences are built from the close only (data/processor.py:44-45), although both data files carry open, high, low, close and volume, and the preprocessors keep all five (data/preprocessors.py:16-17). The owner also asked to research removing the fixed input window (round B: "I think we can get rid off it completely. Research this."); the input path may change with that decision, so this item waits for it.
- **acceptance:** (1) The model input carries open, high, low, close and volume; sequence building and serving read OHLCV (test on the bundled data: shapes, and the window ends at the decision bar). (2) The ten new families (ATR, Stochastic, Williams %R, Keltner, OBV, VWAP, MFI, ADX/DMI, CCI, Donchian) are registered in the Indicators registry (NT-046), each with learnable parameters that have textbook defaults and bounds. Where the textbook form is not differentiable (rolling max or min, for example), a smooth version is used, and at the textbook parameters it stays within a tolerance stated in the test of the textbook indicator on a hand-made series (test per family). Every channel at bar t depends only on bars up to t (test: changing later bars leaves it unchanged). (3) Gradients are finite with respect to every learnable parameter of every family, on the bundled data and on extreme inputs (constant windows, zero volume, jumps) (test). (4) All families are on by default with 3 instances each; more or fewer is a config change (test). (5) Speed: a CPU micro-benchmark of the train step before and after (same seed, at least 5 repeats) is in the implementer's report; the GPU check is the definition of done's sec_per_step comparison on a real run (D-018: a slower step needs the owner's acceptance, recorded in STATUS). (6) The `stability` tests (NT-036, once present), the fast and slow suites and ruff pass.
- **source:** indicator Q&A 2026-09-28 (rounds A-C); docs/DECISIONS.md D-018, D-027, D-031; survey 2026-09-28 (input path checked in code on 2026-09-28)
- **amendment (2026-09-29, D-037):** no longer waits for the window decision: built now in window mode against the Indicators registry interface (NT-046); each family declares its M(eps) in its registry entry (the plan's 'Warm-up' section); the series forms (exponential and leaky: decayed soft max/min, leaky OBV, VWAP as a ratio of EWMAs) come after A/B-1 (NT-069), drawn next to the textbook values. NT-065 runs after this item (shared files).

### NT-048

**Discovered-indicators report: a self-contained interactive HTML report per run**

- **status:** done (2026-10-06): nt-048 2c772de + repair 0a24847 (implementer, Sonnet medium), merged as 4a82919; QA (Opus medium) PASS on 2c772de (AUC drop recomputed with sklearn: 2.2e-16 on the package's scores, 8.9e-5 against an independent forward pass; bands within Monte-Carlo noise of QA's own block bootstrap; mutation caught) and re-QA PASS on 0a24847 (baseline AUC per horizon, hit drop over labelled windows, CSV fallback; AUC values unchanged). Notebook 07 executed on CPU on run 20261003T225052Z-91fa363-11993eec (4ad77cf; check.py all clean; the three figures looked at: 42 instances, baseline AUC 0.493/0.555/0.444). A first execution picked a study run (NT-167) and was discarded. To refresh 07 on a new notebook-01 run once the GPU is free. Follow-ups: NT-165.
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Label the RSI parameter as an EMA span (Wilder about (n+1)/2) in the report; Bollinger bands are +-2 sqrt(1-alpha) sigma_EW (families.py:263-272).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/visualization/ (the report figures, reusing NT-043's figure module), src/neural_trade/evaluation/ (grouped permutation importance), src/neural_trade/registries/visualizations.py, src/neural_trade/cli.py, scripts/notebooks/build.py, notebooks/07_discovered_indicators.ipynb, tests/
- **depends on:** NT-043 (learned indicators on price, notebook 07), NT-046 (indicators registry)
- **why:** VISION "What every run delivers": the discovered indicators are the product. D-031 (indicator Q&A 2026-09-28): owner: "html report with extensive rich interactive visualizations", so each run gets a self-contained HTML report (plotly, D-014-rich), not a YAML or Pine export (round C); the importance read-out is grouped permutation importance after training, a read-out only and not a model mechanism (round B); the adaptive periods are reported as a global value plus a per-window range (round A).
- **acceptance:** (1) Grouped permutation importance: for each family and each instance, the loss of skill on the validation block when that group's channels are permuted (at least the validation loss and the per-horizon direction AUC), with a noise band from effective samples or a block bootstrap (D-012). Nothing in training reads it (test on a synthetic setup where one family carries the signal: it ranks first, and a pure-noise family's importance lies inside its band). (2) A self-contained HTML report per run (plotly, with the plotly library embedded, so it opens offline) shows: the learned indicators drawn on price against the textbook defaults; the learned parameters in wall-clock time with their global value and per-window range; how they moved during training; and the importance of (1) with its noise bands (test: the file loads no external script, holds every panel, and has no empty panel by theme.empty_panels). (3) Rich per D-014, theme.py throughout: every family and instance present, and horizon colours not used for indicators (test). (4) Every CLI or notebook training run writes the report into its run directory, and a CLI command writes it for an existing run (test through neural_trade.cli.main). Engine trials write it only when the scenario asks (lead's reading, to save disk). (5) The figures are registered in Visualizations (D-002), and notebook 07 (build.py) shows the same figures next to NT-043's view; the notebook tests pass, and the real execution is the notebook routine of the definition of done.
- **note (2026-09-30, QA of NT-047):** the learned-period figures (notebook 01 cell 25, 04 cell 11, 07 cell 4; visualization/indicator_evolution.py, discovered_indicators.py) draw only ma/macd/rsi/bb: 18 of the default 54 periods; the ten new families' 36 periods are logged but never drawn. This item's 'every family and instance present' covers them.
- **source:** indicator Q&A 2026-09-28 (rounds A-C); VISION "What every run delivers"; docs/DECISIONS.md D-012, D-014, D-027, D-031

### NT-049

**Training silently warm-starts from weights in the working directory**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Line refs moved to trainer.py:394-406. Add to (2): an explicit load that fails raises; today force=True silently trains from scratch (:401-406) and force=False continues (:394-398).
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/trainer.py (train_and_evaluate, train_model), src/neural_trade/core/config.py (MODEL_PATH), tests/
- **why:** train_and_evaluate (training/trainer.py:259) loads cfg.MODEL_PATH whenever that file exists (trainer.py:365-377). The default MODEL_PATH is a bare file name (core/config.py:182), so a run without a RunContext reads it from its working directory. With force off (the default, trainer.py:266) it loads those weights and skips training; with force on it warm-starts from them. Both are logged at INFO only. The CLI (cli.py:65) and the notebook session (notebook/session.py:137) pass a RunContext, which points MODEL_PATH at a fresh run directory (experiments/run_context.py:53), so they are not affected; any other caller started at the repo root, where an old weights file exists, evaluates or continues stale weights. Under D-029 removing the load is not a deletion (it has an effect), so it is a behaviour fix with its own test; NT-028 leaves it alone. The lead notes the behaviour change in STATUS when it lands.
- **acceptance:** (1) In a temporary working directory that holds a planted weights file at the default MODEL_PATH, a 1-epoch CPU train_and_evaluate with the default Config and no RunContext trains from its seeded initial weights, with force off and with force on: its val_loss equals that of the same seeded run in an empty directory (test). (2) Loading or warm-starting from existing weights stays possible only through an explicit option that names the file (an argument or a Config field, off by default); when used, the path is logged at WARNING and recorded in the run's meta.json and status.json (test). (3) The implementer's report lists every caller that relied on the implicit load (a search of src, scripts, scripts/notebooks/build.py, notebooks and tests), and none is left relying on it. (4) The fast and slow suites pass, ruff is clean, and `scripts/golden_run.py verify` passes.
- **source:** doc review 2026-09-28 (NT-028 criterion (3) would have removed a behaviour under D-029); training/trainer.py:365-377 checked in code on 2026-09-28; docs/DECISIONS.md D-029

### NT-050

**First real Optuna sweep on the reference setup (learned, frozen twin, TA rules) and the paired verdicts**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** a sweep spec for the reference setup (NT-026, NT-030), the engine's run store, runs/experiments/yardstick_v1/ (SPEC.md, REPORT.md)
- **depends on:** NT-030 (sweeps), NT-031 (leaderboard), NT-032 (paired comparator), NT-033 (manual-search baselines), NT-034 (control-panel notebook 06)
- **why:** VISION "The yardstick" and MVP point 2 (D-020, D-025): the learned indicators must beat, under the same search budget and the same dev-fold net Sharpe, the frozen-period twin and the classic TA rules; "A beats B" is a paired verdict. NT-030 to NT-034 build the tools, but no item ran them on the reference setup (doc review 2026-09-28). It is GPU work, so it belongs to the experimenter. GPU rules: the sweep is an Optuna sweep under D-024 (budget stated before it starts, within the one-night cap of OPERATING_MODEL "Sweeps and pre-registered studies"); the verdict runs are a pre-registered study (3 GPU-hours, or the owner's approval).
- **acceptance:** (1) Before the first trial, a sweep spec is committed with its stated budget (NT-030's formula). The learned model, the frozen twin and the TA rules each get the same number of trials on the same dev folds, and the scenario states the budget (checked in the run index: equal trial counts and folds per arm). (2) The sweep runs through the engine in Optuna mode (NT-030); every trial, failed ones included, is in the run index; the top 5 of each arm are re-run with 3 seeds and ranked by the seed mean, and each arm's winner is recorded. (3) The leaderboard (NT-031) shows the three arms: REPORT.md includes the `neural-trade leaderboard` output. (Showing it in notebook 06 is the lead's notebook routine after this item; 06 reads the run store, NT-034 (6).) (4) Before any verdict run, a study SPEC is committed: the metric (net Sharpe after costs), the minimum effect, the guard-rails, the judgement folds and seeds under the verdict-fold rule of OPERATING_MODEL "Sweeps and pre-registered studies" (at least 5 (seed, fold) pairs on folds no choice used), and a GPU-time estimate within 3 hours or the owner's approval. (5) Two verdicts by the paired comparator (NT-032), each judged once: the learned winner against the frozen-twin winner, and the learned winner against the TA-rules winner. REPORT.md gives the verdicts, the numbers with their noise, the dataset fingerprint and every run id. A negative or inconclusive verdict is a valid outcome (VISION "The yardstick"): it is recorded and closes the item.
- **source:** doc review 2026-09-28 (no item owned the MVP-2 exit's GPU runs); VISION "The yardstick"; docs/DECISIONS.md D-020, D-024, D-025
- **note (lead, 2026-11-27, acc_recheck_v1):** before this sweep: (1) word the learned-vs-frozen verdict as 'learned vs textbook periods, both computed on a 60-bar window that restarts every EWMA at its first bar' (REPORT C3); (2) fix the random direction skip first (NT-307), or every arm carries its random draw; (3) the long file is not Binance (NT-308): judge on the reference market's data or state the venue.

### NT-051

**First stability-harness run on the reference setup against its pre-registered thresholds**

- **status:** blocked (2026-10-08): the SPEC (runs/experiments/stability_ref_v1/SPEC.md on nt-051-spec; commits 87ab07d, 9e640f5, 7a1d241, e29f481) failed three qa-deep reviews; two repair rounds are used. No GPU ran and no result exists. Review 3 (e29f481) found the budget rule sound for ordinary cells (an independent simulation: with actual = estimates the total never exceeds 9,720 s and all 15 cases run up to t_cell about 168 s) and the `timeout` command working in Git Bash, but needs 3 P1 edits (a horizons re-run weighs 5 x t_rerun; the exact GNU `/usr/bin/timeout` spelling; a launch killed after the primary phase keeps its primary verdicts), 5 P2 and 7 P3, listed with exact wording in docs/research/2026-10-08-nt051-spec-review.md. New approach for the next session: the lead applies those mechanical edits itself, then ONE narrow qa-deep review; then merge nt-051-spec into remediation/plan and run the pilot when the GPU is free (owner: coding only until said otherwise, D-066; GPU-free rule fb < 2000 MB). Depends on NT-206/NT-208 only for nicer reports, not for the run.
- **priority / type / role:** P1 / research / experimenter
- **area:** the stability harness of NT-038 (run as engine scenarios), its reports (for example runs/stability/<id>/), a SPEC (for example runs/experiments/stability_ref_v1/SPEC.md)
- **depends on:** NT-038 (stability harness and config guard)
- **why:** D-026: every setup must pass the on-demand stress harness against pre-registered thresholds, and the MVP-3 exit needs that on the reference setup. NT-038 builds the harness and commits its thresholds file; its first real run is GPU work, so it belongs to the experimenter (doc review 2026-09-28). It is a pre-registered study: the 3-GPU-hour limit applies (OPERATING_MODEL "Sweeps and pre-registered studies").
- **acceptance:** (1) A SPEC committed before any GPU time: the harness cases and seeds (NT-038 (2)), the thresholds file by its hash (unchanged since NT-038 committed it), and a GPU-time estimate within 3 hours or the owner's approval. (2) Every GPU run starts only when the GPU-free check of RUNBOOK "GPU rules" passes, and the check is recorded. (3) The harness report gives pass or fail per case against the thresholds, the thresholds file's hash and every run id; for a failure, it names the loss term the per-term probe blames and the failing region written for Config.validate (NT-038 (5)). (4) A failure is a valid outcome: it is recorded in the report, each fix becomes a new backlog item, and the item closes with the report.
- **source:** doc review 2026-09-28 (no item owned the MVP-3 exit's GPU run); owner Q&A 2026-09-28 (round 8); docs/DECISIONS.md D-026

### NT-052

**Stability-harness runs for N = 2 and N = 4 horizons on the reference data**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** the stability harness of NT-038 (run as engine scenarios), its reports (for example runs/stability/<id>/), a SPEC (for example runs/experiments/stability_horizons_v1/SPEC.md)
- **depends on:** NT-042 (variable number of horizons), NT-051 (first harness run)
- **why:** D-022: any number of horizons; D-026: every new setup must pass the harness. NT-042 makes N horizons work in code, with tests on CPU; the harness runs for N = 2 and N = 4 on the reference data are GPU work, so they moved out of NT-042's acceptance into this experimenter item (doc review 2026-09-28). Same GPU rule as NT-051 (a pre-registered study).
- **acceptance:** (1) A SPEC committed before any GPU time: the horizon sets for N = 2 and N = 4 in wall-clock minutes, the harness cases and seeds, the same thresholds file as NT-051 (hash unchanged), and a GPU-time estimate within 3 hours or the owner's approval. (2) Every GPU run starts only when the GPU-free check of RUNBOOK "GPU rules" passes, and the check is recorded. (3) One harness report per N with pass or fail per case, the thresholds file's hash and every run id; for a failure, the blamed loss term and the failing region. (4) A failure is recorded; each fix becomes a new backlog item, and the item closes with the reports.
- **source:** doc review 2026-09-28 (NT-042's GPU criterion moved here); owner Q&A 2026-09-28 (rounds 5, 5b, 8); docs/DECISIONS.md D-022, D-026

### NT-053

**Window-free plan: a second research round that writes the path, gates and A/B specifications**

- **status:** done
- **priority / type / role:** P1 / research / lead
- **area:** docs/research/2026-09-28-window-free/ (input); a new docs/research/<date>-window-free-plan/ (output; CPU prototypes only); docs/DECISIONS.md (the purge rule); docs/BACKLOG.md and docs/ROADMAP.md (the items the plan creates)
- **depends on:** none (no GPU; the lead writes it, with subagents for the prototypes and an adversarial review)
- **why:** D-032, owner: "commit to this in another research and write it down in a plan." The first round (docs/research/2026-09-28-window-free/README.md) measured on CPU that the 60-bar window caps the learned periods (the slow MACD period reaches the ceiling in 3 of 7 local runs), cold-starts every indicator at the window's first bar, and grows quadratically in memory with the window; that the GPU step is launch-bound (about 4,200 ops per step, an estimate), so the window's speed cost is uncertain; and that a per-bar model could train much faster only if the model learns per epoch rather than per update. Its adversarial review found must-fix problems in the proposed specifications: A/B margins that would let an arm lose most of the model's edge (h1 CRPSS vs constant variance is 0.0167), a batch-size probe judged on losses recalibrated per arm, a window gather whose backward is a segment sum with no deterministic GPU kernel (op determinism is already on in every run), precision tolerances the prototype does not meet in the specified increment form, a speed primary that epoch caps could produce, and a coverage band that a block can fail whatever the arms do. The owner left the period ceiling unlimited, and the adaptive-period replacement and the purge rule to research.
- **acceptance:** (1) A plan document that fixes the stages and their order with an objective gate each (candidates: fixed-cost and launch cuts (NT-054); a GPU probe of epoch- vs update-boundness with a lambda-free, batch-size-free judging metric; indicators computed over the series feeding today's network; the per-bar model), the design of each stage in TF 2.10 (no window gather whose backward is a segment sum; a causal indicator recurrence with tolerances stated relative to the state's magnitude and met by a CPU prototype at 43k bars; state handling at data gaps and at the data start, identical in training and serving), and the corrected A/B specifications (margins as a stated fraction of arm A's measured edge with pair counts that power them; a speed primary that caps cannot produce; coverage judged paired; one change per arm). (2) The replacement for the per-window adaptive periods (D-031: reported as a range), with a CPU prototype, its cost measured, and how the discovered set reports it. (3) The purge rule for indicators with unbounded memory: the leakage argument, the cost of each candidate rule on a 7-day training block, the lead's decision, and the test that will pin it (the DECISIONS entry is the lead's step 7, not a criterion). (4) With no period ceiling (D-032): how the warm-up is derived from the learned periods at run time, what refuses a run whose warm-up exceeds the block, and what the Predictor needs. (5) Every claim labelled measurement (CPU, command given) or estimate; every GPU number an estimate until measured. (6) Proposed backlog items for each stage with acceptance criteria checkable at QA time and the owning role, and a ROADMAP placement that respects the pick order and the disjoint-files rule. (7) The plan is presented to the owner for approval (D-032); implementation items are picked only after it.
- **source:** owner Q&A 2026-09-28 (indicator Q&A Round D); docs/research/2026-09-28-window-free/README.md (synthesis and Challenge)
- **evidence (done 2026-09-29):** the plan docs/research/2026-09-29-window-free-plan/README.md (three CPU investigations A, B and C; an adversarial review, REVIEW.md, with 7 must-fix and 15 should-fix findings, all answered in the revision with the numbers of rev/); the lead's purge-rule decision D-034; approved by the owner as written (docs/qa/2026-09-29-window-free-plan.md, D-037). Items NT-059 to NT-073; amendments to NT-032, NT-038, NT-041, NT-046, NT-047.

### NT-054

**Per-run fixed costs and GPU launches (independent of the window)**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Name the run path in (1)/(4): the reference run is a notebook run whose gaps include the session's live redraw (about 2 s per epoch on CPU); add notebook/session.py to the area. Coordinate (2) with NT-142 (finiteness from the per-group norms).
- **priority / type / role:** P2 / performance / implementer
- **area:** src/neural_trade/training/custom_model.py (train_step: per-group norms, finite guards), src/neural_trade/training/callbacks.py and src/neural_trade/telemetry/epoch_logger.py (epoch-end work), src/neural_trade/training/trainer.py (setup, tracing), tests/
- **depends on:** NT-027 (layering), NT-046 (the indicator logits move into per-family entries; a one-vector logit variable belongs there); coordinate with NT-037 (health diagnostics in the same train step)
- **why:** Measured on the newest run (runs/20260924T182915Z-1aeff1c-dirty-af67ee43, local only): about 59 of about 296 s per run are fixed or outside the timed epochs (about 13 s of tracing and warm-up in epoch 0, about 30 s between the timed epochs, about 17 s before and after training), and the step is launch-bound: the graph op census has 296 L2Loss (per-variable norms), 312 SelectV2 and 172 IsFinite nodes (docs/research/2026-09-28-window-free/README.md, compute investigation). Quick sweeps of about 5 minutes (D-023) and 7-day training blocks (about 4 s per epoch, an estimate) need both reduced, whatever happens to the window.
- **acceptance:** (1) A per-run timeline from a real run in the implementer's report: setup, tracing, each epoch, the time between epochs, evaluation. (2) One global-norm computation per optimizer group and fused finite guards; the graph op count before and after is reported. (3) `scripts/golden_run.py verify` passes; any change that cannot pass it is left out and listed. (4) At least 3 interleaved real GPU runs per side (before / after, same data, RUNBOOK GPU-free check): the median epoch time of epochs 1 and later and the total run wall-clock are both lower, reported with their spread (D-012, D-018). (5) Fast and slow suites and ruff pass.
- **source:** docs/research/2026-09-28-window-free/README.md (synthesis item P; the Challenge's correction on noise-aware timing)

### NT-055

**CI failure annotations: every failed test name readable, right paths for class tests and collection errors**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **area:** .github/workflows/ci.yml (the "Annotate failed tests" step)
- **why:** QA of NT-001 (2026-09-28, e3fd63e): GitHub documents a cap of about 10 error annotations per step (not verified here), and the red run at 7785ec9 had 11 failures, so some names would stay hidden. The `file=` path taken from the junit classname is wrong for class-based tests (`tests/<module>/<Class>.py`; 3 classes in tests/test_qbox_losses.py and tests/test_registry_base.py) and for collection errors (`file=.py`), whose cause is lost ("collection failure"). The step has never run end to end in CI (both runs since NT-001 were green).
- **acceptance:** (1) Besides the per-test annotations, the step writes every failed test id to the job summary (`$GITHUB_STEP_SUMMARY`), so all names are readable however many fail. (2) For class-based tests `file=` is the module path (tests/<module>.py); a collection error names its module path and the first line of its cause (a local simulation on a real pytest junit file with a class test, a parametrised test and a collection error shows it). (3) Proven in CI: on `nt-055`, a temporary commit adds at least 11 failing tests (including a class test and a collection error), its CI run's annotations API and job summary list them, and the next commit reverts it (history keeps both; nothing is deleted). (4) With no failures the step is skipped and the job is green.
- **source:** QA report for NT-001 (2026-09-28)

### NT-056

**CI and packaging hygiene: CI lints tests, actions off Node 20, the viz extra and jinja2**

- **status:** todo
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Add `permissions: contents: read` to both workflows; remove the dead package-data `configs/*.yaml` (pyproject.toml:41-42); a missing TF prints 'install the tf extra' and exits 2. The pip-cache point was refuted.
- **priority / type / role:** P3 / infra / implementer
- **area:** .github/workflows/ci.yml, .github/workflows/nightly.yml, pyproject.toml, requirements-ci.txt
- **why:** QA of NT-001 (2026-09-28): CI lints `ruff check src scripts` (ruff 0.6.9) while the local rule lints `src tests scripts`, so CI never lints tests; the actions target Node 20 and are forced onto Node 24 (a deprecation warning on every job); pyproject.toml's `viz` extra allows `plotly>=5.24`, but plotly 5 cannot load the committed notebooks, and `DataFrame.style` (visualization/analytics_tables.py:815, notebook/backtest_ui.py:163) needs jinja2, which no extra declares.
- **acceptance:** (1) CI lints `src tests scripts` and passes. (2) No Node 20 deprecation annotation on the `ci` jobs (action versions bumped). (3) The `viz` extra requires a plotly the committed notebooks load (>= 6.7) and declares jinja2. (4) CI is green on the pushed head; nightly.yml installs the same pins (it runs only after NT-008).
- **source:** QA report for NT-001 (2026-09-28)

### NT-057

**Random-null follow-ups: one mean-size definition, labels with the size, the CLI prints the matched null**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/visualization/trade_analytics.py (`_mean_size`, `_usable_null`, `_default_label`), src/neural_trade/cli.py (cmd_backtest output), src/neural_trade/strategy/backtest.py (the baselines' own null), tests/
- **why:** Found by NT-002's implementer and QA (2026-09-28, b0fd0cf): trade_analytics.py:595-598 `_mean_size` (an unclipped mean over all decisions) is a second definition of the null's size next to `backtest._mean_fill_size` (clipped, size-0 orders left out); `_default_label` describes a `random_signal` run by rate and hold but not by its new `size_frac` knob; `neural-trade backtest` prints only `random_percentile_return` (the matched size, the 5-95% band and the gross percentile are only in `--out backtest.json`); `backtest()` also computes a null for the baselines themselves (backtest.py:339), so on engine results `buy_and_hold` shows "beats 100% of random" (trade rate 1.0), visible in the trade-analytics comparison figure (not in the notebooks).
- **acceptance:** (1) trade_analytics uses `backtest._mean_fill_size` (or the null's own `size_frac`), with no second definition (test). (2) A `random_signal` run's default label names its size (test). (3) `neural-trade backtest` prints the matched size, the 5-95% band and the gross percentile next to the net percentile (test through cli.main). (4) The baselines' own null is dropped from the comparison figure or labelled as not meaningful for buy-and-hold; the figure is rendered on a real run and looked at (D-014). (5) Fast suite and ruff pass.
- **source:** NT-002 implementer and QA reports (2026-09-28)

### NT-058

**Indicator views: which period is 'learned', RSI smoothing named, no private cross-module helpers**

- **status:** todo
- **priority / type / role:** P2 / polish / implementer
- **area:** src/neural_trade/visualization/indicator_evolution.py, src/neural_trade/visualization/discovered_indicators.py, notebooks 01, 04, 07 (through build.py)
- **why:** Found by NT-043's implementer and QA (2026-09-29). (1) Some base periods are never applied: MACD #0 slow has base 32.3 but applied 22.2-29.8 (5-95%), and MACD #1 slow has base 58.9 (at the 60 ceiling) but applied median 73.0, with 81% of test windows applied above the 60-bar lookback (not warmed up); the "base period" framing of notebooks 01 and 04 can mislead, and NT-048's "global value" needs a choice. (2) The model's RSI smooths with an EWMA (alpha 2/(p+1)), not Wilder's 1/p, so "textbook RSI 14" is the model's definition at period 14; figures and NT-033's classic RSI rule must say which. (3) discovered_indicators.py imports 8+ underscore-private helpers of indicator_evolution.py.
- **acceptance:** (1) The period panels and tables of 01, 04 and 07 show the median applied period next to the base, labelled, and flag instances whose applied periods exceed the window. (2) The RSI smoothing is named in the figures' notes. (3) The shared helpers become public (no leading underscore) or move to a shared module; no module imports another's private names (test). (4) Notebooks rebuilt through build.py and executed; the changed figures looked at (D-014); fast suite and ruff pass.
- **source:** NT-043 implementer and QA reports (2026-09-29)

### NT-059

**Window-free benchmark kit in scripts/bench/ (kernel V1, assembly D6b, the A2 and today's layers, op census, TF32 check)**

- **status:** done
- **priority / type / role:** P1 / infra / implementer
- **area:** scripts/bench/ (new), tests/ (a CPU smoke test)
- **depends on:** none (plan stage 1)
- **why:** Every GPU number of the window-free plan is an estimate; the kit measures them (plan stages 1 and 1g).
- **acceptance:** (1) The kit measures forward and backward time (median of at least 5 interleaved repeats) and op counts for kernel V1, assembly D6b, the whole A2 indicator layer (meta-shift included, written elementwise) and today's LearnableIndicators, at the plan's sizes, and writes JSON with the device and TF version. (2) G-A1 (docs/research/2026-09-29-window-free-plan/README.md, stages table): the census of the whole A2 layer, forward and backward, contains no MatMul, BatchMatMul or Einsum and nothing from the determinism RAISE or host-round-trip lists; CPU precision within 1e-5 x max|state| and 3e-5 x RMS per channel at 43,008 bars. (3) A CPU smoke test in the fast suite; the kit runs on the CPU in 2 minutes or less. (4) No change under src/. (5) Fast suite and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)
- **evidence (done 2026-09-29; CI green on bc42e9f, run 36525413777):** branch nt-059, eec1ce9 + 7fa0fe6 (MACD precision added on the lead's review), merged as 5ea8eb5. scripts/bench/{common,kernel_v1,assembly_d6b,a2_layer,window_free}.py, `window_free.py --device {cpu,gpu} --out JSON`; tests/test_bench_window_free.py. CPU: A2 layer 62 ms / 726 ops / 0.62 GB static at the 7-day block against today's layer 190-265 ms / 588 ops / 2.0 GB; worst precision 1.2e-6 of max|state| (every channel, MACD included). QA PASS (census proven to catch an injected MatMul and a densified gather; own float64 recomputation; full kit 27 s; fast 799 passed, ruff clean). Backlog notes: the census does not see a differentiable tf.gather whose IndexedSlices gradient is never densified (NT-064 note); `--reps` floor not enforced (P3).

### NT-060

**GPU run of the window-free benchmark kit (G-A2)**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-04): the kit records `fwd_sha256` and calls `enable_op_determinism` on `--device gpu` (`d1f6fa9`). The two GPU runs are `runs/experiments/window_free_kit_v1/run_a.json` and `run_b.json`; the write-up is `runs/experiments/window_free_kit_v1/REPORT.md`. Precision passes, and the ten window-free forwards match. Today's layer hash does not: its meta Dense is a new draw in each process. The A2 layer at 30,720 bars is 1.128 times today's layer on run B, above the 1.10 gate. That failure is recorded in the report and the kit was not changed. QA has not passed this item, so it is not done.
- **priority / type / role:** P1 / infra / experimenter
- **area:** runs/experiments/window_free_kit_v1/
- **depends on:** NT-059
- **why:** Plan stage 1g: measure TF32's effect, launch cost and determinism on the RTX 4070 Ti.
- **acceptance:** (1) The kit on the GPU after the RUNBOOK GPU-free check, TF32 at its default and op determinism on. (2) G-A2: no error; precision within 1e-5 x max|state| and 3e-5 x RMS; two runs bitwise identical; the A2 layer's forward+backward time at most 1.10x today's layer's (median of at least 5 interleaved repeats), else reported as a failed gate. (3) REPORT.md with the JSON; GPU time under 0.5 hour.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-061

**TF32 decision for the indicator layer (plan stage 1b)**

- **status:** todo
- **priority / type / role:** P1 / decision / lead
- **area:** docs/DECISIONS.md, tests/ (the census rule if kept)
- **depends on:** NT-060
- **why:** TF32 is enabled for matmul in this env; the plan's layer avoids matmul, but the rest of the model uses it.
- **acceptance:** (1) A DECISIONS entry citing NT-060's numbers: keep TF32 with the indicator layer's no-matmul rule enforced by the census test, or turn it off. (2) If turning it off slows training (D-018), the owner decides first.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-062

**VAL_BATCH_SIZE key (validation grouping independent of the training batch)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/core/config.py, src/neural_trade/data/datasets.py, tests/
- **depends on:** none
- **why:** val_loss moves 8-11% with the validation grouping (C/ Q3 of the plan's evidence), so arms with different BATCH_SIZE compare different functions.
- **acceptance:** (1) VAL_BATCH_SIZE, default = BATCH_SIZE, with Config metadata (NT-029). (2) At BATCH_SIZE 1024 with VAL_BATCH_SIZE 256, val_loss equals the batch-256 value within 1e-6 relative for the same weights (test). (3) golden_run verify passes; fast suite and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-063

**Engine options for pre-registered studies: lambdas once per study, per-arm EPOCHS, cap-extension re-runs, contention records**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/, tests/
- **depends on:** NT-026 (done)
- **why:** The plan's designs (docs/research/2026-09-29-window-free-plan/README.md, 'Pre-registered designs') need them.
- **acceptance:** (1) A spec option `lambda_calibration: once` calibrates on a named dev fold and passes the same frozen LAMBDA_* with calibrate=False to every cell (test: identical lambdas in both arms). (2) Per-arm EPOCHS and early stopping on or off. (3) A cell capped at EPOCHS is re-run with the same seed at 2 x EPOCHS when the spec asks, both recorded (test). (4) Each run records its GPU-free check, its epoch times and whether it was re-timed. (5) Fast suite and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-064

**Series kernel V1 and assembly D6b in the indicators package (plan stage 3)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** the indicators package (NT-046), tests/
- **depends on:** NT-046, NT-061
- **why:** docs/research/2026-09-29-window-free-plan/README.md, 'Kernel V1' and 'Window assembly D6b'.
- **acceptance:** Items 1-2 of A/ in the plan's evidence, with the plan's tolerances (1e-5 x max|state| and 3e-5 x RMS per channel, at 30,720 and 43,008 bars, periods 2 to 1e6, constant and per-bar alpha, C = 16 and 64): split invariance; causality bitwise with a zero future Jacobian; gradients within 1e-3 of float64 finite differences and finite at logits +-13.8, +-30 and -40; outputs after a reset independent of earlier inputs; non-finite input refused at data load; a clean op census; utils/math.py unchanged; fast suite and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)
- **placement (2026-09-29, D-039):** research track R6, after the MVP.
- **note (2026-09-29, NT-059 QA):** the kit's op census flags a gather backward only once its IndexedSlices gradient is densified in the traced graph; the series engine's tests must census the full training step (variables, optimizer update), not a function returning IndexedSlices, and keep the D6b custom gradient.

### NT-065

**INDICATOR_MEMORY switch: the series engine with per-bar adaptation, M_run, burn-in, history bound and pass budget (plan stage 4a)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** the indicators package, src/neural_trade/models/, src/neural_trade/core/config.py, src/neural_trade/data/, tests/
- **depends on:** NT-064; NT-047 (runs after it: shared files)
- **why:** docs/research/2026-09-29-window-free-plan/README.md, 'Per-bar adaptive periods' and 'Warm-up, history bound and pass budget'; D-037.
- **acceptance:** (1) Window mode is the default and `golden_run.py verify` passes. (2) Series mode: G-B1 of B/ in the plan's evidence, including the context mirror at the anchors (<= 1e-6) and the off switch = V1 with a zero shift; M(eps) per family from the registry; M_run with a 3 x lr per-step margin, geometric growth and per-step projection; a burn-in of M_run + L - 1 fixed at run start; the history bound and the pass budget (default 4 training blocks) project logits and are counted per epoch (tests with a forced drift). (3) An end-to-end causality test from the raw frame through every normaliser. (4) The plan's D-018 check (3 interleaved GPU runs per mode, by the experimenter) within 5%, else the owner decides. (5) Fast and slow suites and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)
- **placement (2026-09-29, D-039):** research track R6, after the MVP.

### NT-066

**Purge-rule test and config guard (D-034)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/data/splits.py, src/neural_trade/core/config.py, tests/test_purge_rule.py
- **depends on:** none
- **why:** D-034 records the rule; this item pins it.
- **acceptance:** Item 1 of C/ in the plan's evidence: tests/test_purge_rule.py for W in (60, 30, 0) and two horizon sets; the reference gap stays 80 (golden run passes); Config.validate refuses a gap below max(2 max(H), W + max(H)), naming the field; the formula documented in splits.py; fast suite and ruff pass.
- **source:** the window-free plan and D-037 (2026-09-29)
- **placement (2026-09-29, D-039):** research track R6, after the MVP.

### NT-067

**Predictor series mode and bundle metadata**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/serving/, tests/
- **depends on:** NT-065
- **why:** docs/research/2026-09-29-window-free-plan/README.md, 'Data gaps and the data start'.
- **acceptance:** G-B3 of B/ in the plan's evidence: the Predictor refuses a history since the last reset shorter than M_run + L - 1; its predictions equal the trainer's on the same block (bitwise, same pass-start rule); it takes timestamps; the bundle stores the kernel spec, eps, the M rule, M_run, the reset threshold, the bar size and the normalisation constants, with a format version bump (round-trip test); window-mode bundles still load and predict identically.
- **source:** the window-free plan and D-037 (2026-09-29)
- **placement (2026-09-29, D-039):** research track R6, after the MVP.

### NT-068

**Reporting of per-bar periods and bound counts**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/visualization/indicator_evolution.py, discovered_indicators.py, scripts/notebooks/build.py, tests/
- **depends on:** NT-065
- **why:** docs/research/2026-09-29-window-free-plan/README.md, 'Reporting'.
- **acceptance:** G-B4: base, instantaneous and effective p5/p50/p95 per instance; the effective period equals p for a fixed alpha (test); in series mode no 'lookback' line but a history-bound line and the bound counts; the D-014 figure tests pass; notebooks rebuilt through build.py and executed, every changed figure looked at.
- **source:** the window-free plan and D-037 (2026-09-29)
- **placement (2026-09-29, D-039):** research track R6, after the MVP.

### NT-069

**A/B-1: the series engine against the window engine (pre-registered)**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** runs/experiments/series_engine_v1/
- **depends on:** NT-065, NT-066, NT-067, NT-041 (with its amendment), NT-032 (with its amendment), NT-063
- **why:** docs/research/2026-09-29-window-free-plan/README.md, spec (1); D-025, D-037.
- **acceptance:** (1) A SPEC equal to spec (1) or stricter, committed before any GPU time, with F and EPOCHS fixed from the dev runs before any judged run. (2) The comparator's verdict with every bound, the joint power, the contention log and every run id. (3) The recomputed worst-case budget within D-037's ceiling (about 6 GPU-hours), else the owner. (4) No choice uses a judgement or test fold.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-070

**A/B-1b: removing the 60-bar clip in series mode (pre-registered)**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** the clip switch (an implementer part), runs/experiments/series_no_clip_v1/
- **depends on:** NT-069 ADOPT
- **why:** docs/research/2026-09-29-window-free-plan/README.md, spec (1b): the only study that delivers D-032's unlimited periods.
- **acceptance:** (1) An implementer part adds the switch that removes the clip in series mode (tests; golden run unchanged in window mode). (2) A SPEC as spec (1b); the verdict, the secondaries (drift of the slow periods, bound counts) and a budget within D-037's ceiling.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-071

**GPU probe: epoch- or update-bound on 7-day blocks with the adopted engine**

- **status:** todo
- **priority / type / role:** P2 / research / experimenter
- **area:** runs/experiments/window_free_probe_v0/
- **depends on:** NT-069 ADOPT, NT-041, NT-062, NT-063
- **why:** docs/research/2026-09-29-window-free-plan/README.md, spec (0).
- **acceptance:** A SPEC as spec (0) (reach at 50% of each run's own span, geometric mean, the quality guard, B1024 capped at 4x A's epochs, 4 seeds per arm); the classification; a budget within about 1.5 GPU-hours.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-072

**Per-bar causal model as a Models registry entry (option B)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/models/, a chunk sampler, tests/
- **depends on:** NT-071 epoch-bound (or the owner overrides), NT-042
- **why:** docs/research/2026-09-29-window-free-plan/README.md, stage 7; the first round's item.
- **acceptance:** The first round's item criteria (gates T1-T6 on CPU; per-position towers for N horizons; strided physics terms; val_loss with A's function at identical anchors; status.json records fit_seconds and optimizer steps); one GPU sanity run at least 4x faster per epoch, else the item stops with a record.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-073

**A/B-2: the per-bar model against the default (pre-registered)**

- **status:** todo
- **priority / type / role:** P2 / research / experimenter
- **area:** runs/experiments/per_bar_model_v1/
- **depends on:** NT-072, NT-032
- **why:** docs/research/2026-09-29-window-free-plan/README.md, spec (2).
- **acceptance:** A SPEC as spec (2) (time to the served epoch, lower bound at ln 2, guard-rails as A/B-1, two looks of 12); the verdict; a budget within about 5.6 GPU-hours.
- **source:** the window-free plan and D-037 (2026-09-29)

### NT-074

**Same-seed runs differ at epoch 0 with op determinism on: find and fix the source**

- **status:** done (2026-10-06): closed by NT-114's GPU check (runs/experiments/nt114_gpu_check/REPORT.md, QA PASS): with DETERMINISTIC_GRU on, same-seed GPU runs are bit-equal across processes; D-025 deterministic studies cost about 1.5x per step. History: in-progress (2026-10-01): CPU part merged (d71e3b4; screen-mode RNG keyed on Keras auto-names + arithmetic rewrite). GPU check done (runs/experiments/nt074_gpu_check/REPORT.md, 0.26 GPU-hours, merged): with seed 777 and the deterministic mode, 3 separate processes give val_loss 9.5906 / 9.7052 / 9.6122 at epoch 0 (SEEDED_STOCHASTIC_LAYERS on: still different); with the GRU forced off cuDNN (unroll=True, the same maths) 9.57204818725586 x3, bit for bit. Source: TF 2.10's enable_op_determinism does not cover the cuDNN-fused GRU kernel. (3): full GPU reproducibility is possible off cuDNN, at an estimated 1.2-1.4x step cost (rough). The fix is NT-114; this item closes when NT-114 is merged and its GPU check passes.
- **area:** src/neural_trade/utils/seeding.py, the data pipeline (tf.data shuffle and map), models/layers/vacuum_saturation_noise.py, training/trainer.py, tests/
- **why:** NT-035 (2026-09-29): three runs with seed 777 and op determinism on (TF_DETERMINISTIC_OPS=1 plus enable_op_determinism) gave val_loss 9.5673 / 9.6394 / 9.6603 at epoch 0 on the GPU; no op raised. D-025 assumes a deterministic mode makes comparison studies reproducible; it does not yet, so paired studies must use several seeds. Candidates: PYTHONHASHSEED unset on this path, the tf.data shuffle or parallel map order, the vacuum-noise layer's random numbers, CPU-pinned ops.
- **acceptance:** (1) The source is identified with evidence (a CPU test and, by the experimenter, a short GPU check). (2) Two same-seed runs in the deterministic mode give identical val_loss per epoch on the CPU (test) and, if the source is fixable on the GPU, on the GPU (3 runs, recorded). (3) If full GPU reproducibility is impossible in TF 2.10, the item records why and DECISIONS gets a corrected reading of D-025. (4) Speed unchanged (D-018); fast suite and ruff pass.
- **source:** NT-035 REPORT (2026-09-29)
- **note (2026-10-01, QA of NT-096):** tests/test_screen.py::test_reused_first_trial_matches_a_fresh_trial_of_the_same_config_and_seed also fails under `-m slow -n 8` load (12.9853 vs 13.1904) and passes alone, on be63e6e and 4d63f31: likely the same CPU nondeterminism.
- **note (2026-10-01):** tests/test_screen.py::test_reused_later_trial_matches_an_independent_fresh_run_with_default_dropout_and_noise fails deterministically in the slow suite on this machine at f7d4a41 and af1cbce (7.4939 != 7.7375, 3/3 on each; QA of NT-108), and CPU training of the same config differs run to run (NT-108 implementer: final_train_loss 10.050 vs 10.259). The slow suite has this one red test until NT-074 is fixed.

### NT-075

**Did sec_per_step regress on the MVP-1 head? (0.1066 vs 0.0984, one run each)**

- **status:** done (2026-10-06), verdict INCONCLUSIVE per the pre-registered rule: runs/experiments/speed_check_mvp1/ (SPEC aeb7c90 before the runs, REPORT, 8 interleaved runs, 0.79 GPU-hours). sec_per_step 426de4f / 1aeff1c = 1.053 (A 0.1247, B 0.1313, n 4 each, ranges overlap); epoch time 1.064. QA (Opus medium) PASS, numbers recomputed; sensitivity on the median over epochs >= 1: r 1.065, still overlapping. A regression is neither shown nor excluded at 5%: NT-163 (a sounder sec_per_step), NT-166 (a quiet-machine micro-benchmark if D-018 needs the answer). History: in-progress (2026-10-06): experimenter, sides 426de4f vs 1aeff1c (the item's commits, not today's head: D-047 changed the step), branch nt-075
- **priority / type / role:** P1 / performance / experimenter
- **area:** runs/experiments/speed_check_mvp1/ (SPEC, REPORT)
- **why:** The notebook run on the MVP-1 head (runs/20260929T081632Z-426de4f-dirty-aba344d6) logged sec_per_step 0.1066 against 0.0984 for the previous notebook run (runs/20260924T182915Z-1aeff1c-dirty-af67ee43), +8%. The session touched callbacks (NT-028) and moved modules (NT-027) but not the per-step path; golden runs are equal. One run per side is not noise-aware (D-012), and the desktop alone showed about 40% GPU utilisation at times (NT-035). D-018: the per-step path must not get slower.
- **acceptance:** (1) At least 3 interleaved real runs per side (the MVP-1 head against 1aeff1c's commit or fd960cd, same data and config), each after the RUNBOOK GPU-free check; the median epoch time of epochs 1 and later and sec_per_step, with their spread. (2) A verdict: no regression within noise, or a regression with its size; in the latter case an implementer item that finds the cause. (3) GPU time under 1 hour.
- **source:** handoff 2026-09-29

### NT-076

**Engine: store each cell's predictions; `scenario rescore` compares strategies on stored cells (CPU)**

- **status:** done (2026-09-29): 82a848f, merged into nt-005-strategy-study as df9a202; QA PASS on every criterion (score_result byte-identical to f8b4253 on 12 settings x 358 scores; rescore of the scenario's own strategy 0 mismatches on 342 keys; fit on cal only checked by perturbing the OOS frame); fast suite 836 passed; ruff clean. QA findings: a 0-trade row ranks first (NT-031 note), spec values of cal-fitted strategies unchecked (NT-079).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/ (scorer.py, runner.py, new rescore.py), src/neural_trade/evaluation/frame.py, src/neural_trade/cli.py, configs/strategy_studies/, tests/, docs/RUNBOOK.md
- **depends on:** NT-026
- **why:** The strategy study (NT-005, owner request 2026-09-29) compares many strategy configurations on the reference scenario's dev folds. The engine scores each cell with one strategy and keeps no predictions, so every comparison would retrain (about 5 GPU-minutes per cell).
- **acceptance:** (1) Each scored cell writes predictions_cal.npz and predictions_oos.npz (served and raw deltas, probabilities, variance, intervals, scales, OHLC at the anchor bars); a backtest from the loaded files equals the scorer's in-memory one on every summary key (test). (2) A strategy study spec (entries with optional grids; unknown keys, strategies and params refused). (3) `neural-trade scenario rescore SPEC --study STUDY` fits every configuration on each cell's cal block and backtests its OOS block with the scorer's rules and baselines, writing a new rescore directory with cells.csv, leaderboard.csv/.md ranked by the mean dev-cell net Sharpe (test columns shown, never ranking; test), study.yaml, meta.json. (4) Cells without predictions are skipped and listed; no dev cell with predictions exits non-zero. (5) Rescoring the scenario's own strategy reproduces each cell's result.json backtest scores (test). (6) Fast suite, ruff, TESTING_DOCUMENTATION.md, RUNBOOK.
- **source:** owner request 2026-09-29

### NT-077

**Target-exposure backtest mode and the shortlisted variance-driven strategies with EWMA twins**

- **status:** done (2026-09-29): 4b31c7a, merged into nt-005-strategy-study as 6aa7aaf; QA PASS on every criterion (independent exposure simulator matches the engine to 8.7e-19 on 8 configurations; causality bit-identical on 20 cases x 5 probes; existing strategies' numbers identical to 560fc8c on 843 values); fast suite 870 passed at 4b31c7a; ruff clean. Declared deviations accepted: horizon default -1 (h2 here, D-022), SignalFrame.horizon_bars, a 3-line exposure branch in tests/test_notebook_ui.py. Findings: NT-080, NT-081.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/strategy/ (signals.py, backtest.py, strategies.py, performance.py), tests/
- **depends on:** none (runs beside NT-076 on disjoint files)
- **why:** The strategy research (docs/research/2026-09-29-strategy-architectures/) finds directional trading of this model cannot break even at 26 bps; its shortlist uses the variance forecast, and two architectures need a continuous target exposure with a rebalancing band, which the one-position engine cannot express. Each variance-driven strategy needs a model-free EWMA twin to show whether the model's sigma adds anything.
- **acceptance:** (1) SignalFrame gains sigma_ret, mu_gauss and a causal sigma_ewma (half-life 60, 240-bar warm-up). (2) ExposureStrategy and run_exposure_backtest (decide at close, band, fill at next open, drift, per-rebalance costs); hand-computed unit tests. (3) Discrete summaries add traded_notional, breakeven_cost_bps, gross_edge_per_trade_bps. (4) A circular-shift timing null for exposure strategies under the random null's keys. (5) Registered vol_target, net_edge_kelly, edge_over_cost, vol_regime_long, gated_ta, fitted on cal only, sigma_source model or ewma. (6) assert_no_lookahead covers every registered strategy, both sigma sources; fit reads cal only (test). (7) Existing numbers unchanged; fast suite, ruff, TESTING_DOCUMENTATION.md.
- **source:** owner request 2026-09-29; the research note sections 3 and 5

### NT-078

**EWMA and HAR-RV variance baselines in the evaluation report, same block, with the DM test**

- **status:** todo
- **priority / type / role:** P1 / research / implementer
- **area:** src/neural_trade/evaluation/ (baselines, report), tests/
- **why:** The strategy research (docs/research/2026-09-29-strategy-architectures/ section 2.0) measured an EWMA of squared 1-minute returns (half-life 60) at CRPSS +0.06 to +0.07 against a constant variance on the reference file before the test block, against the model's +0.009 to +0.020 on its test block: different blocks, so a warning, not a verdict. If a free volatility forecast beats the model's sigma, the model's only measured edge is not an edge; this bears on the indicator-learning purpose (VISION) too.
- **acceptance:** (1) The evaluation report's variance section carries EWMA (half-life 60, fitted scale on the train block) and HAR-RV (Corsi 2009, fitted on the train block) baselines on the same block, with CRPSS, the var/err^2 Spearman and the Diebold-Mariano test it already runs against const_var (noise-aware, D-012). (2) Tests on synthetic data with known variance. (3) The notebook that shows the variance baselines is updated through build.py (D-028).
- **source:** the strategy research note 2026-09-29, section 2.0 and follow-up 1

### NT-079

**Strategy study spec: values of cal-fitted strategies are not checked at load**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/experiments/rescore.py (spec load, about lines 215-220), tests/test_rescore.py
- **why:** QA of NT-076: `grid: {entry_quantile: [0.9, 1.5]}` or a string value is accepted at load for a from_calibration strategy and fails only during the rescore, probably with a traceback (only InvalidConfigurationError and RescoreError are caught).
- **acceptance:** Such values are refused at load with exit 2 and nothing written (test).
- **source:** QA of NT-076, 2026-09-29

### NT-080

**Exposure-aware backtest views; explorer hides fitted knobs; YAML loading of cal-fitted strategies**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/visualization/ (trade_analytics, the trading dashboard), src/neural_trade/notebook/backtest_ui.py (BacktestExplorer), src/neural_trade/strategy/params.py (from_file), scripts/notebooks/build.py (notebook 05), tests/
- **why:** NT-077 (implementer report, 2026-09-29): the exposure strategies (vol_target, net_edge_kelly) have rebalances, not trades. The trade-analytics view then says "placed N orders but none became a trade", and the dashboard draws buys and sells as long and short markers. BacktestExplorer.widget shows fitted fields (sigma_star, in_below, out_above, gate) as knobs that do nothing. params.from_file passes no calibration, so it cannot build the five cal-fitted strategies. Notebook 05's compare_strategies() builds every registered strategy, so its next execution shows the new strategies through these views.
- **acceptance:** (1) An exposure result gets an exposure view (the target and held exposure paths, rebalances, cost drag, break-even cost) instead of the trade views (test, figure looked at, D-014). (2) The explorer skips fitted_fields (test). (3) from_file accepts a calibration (or a documented refusal) and configs/strategies/ gets an example for a cal-fitted strategy (test). (4) Notebook 05 re-executed through the routine (D-013, D-028).
- **source:** NT-077 implementer report, 2026-09-29

### NT-081

**Timing null replay micro-rebalances after a capped fill; a full target leaves cash negative by the costs**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py (_ReplayFills.target, about line 432; fill()), tests/test_exposure_backtest.py
- **why:** QA of NT-077: on bars without an event `_ReplayFills.target` returns `current` instead of NaN. After a fill to the 1.0 cap the costs leave cash slightly negative, the exposure drifts above 1, the engine clips `current` back to 1.0 and, with band 0, re-trades on following bars. On real data (vol_target, ewma) the unshifted replay's equity differs from the strategy's by $0.0078 on $10,000 and shifted copies make 14-16 rebalances against the strategy's 10. The effect on the null's returns is about 1e-6 of equity. P3 part: a target of 1.0 holds about 1.00015 exposure after an entry (implicit leverage on spot).
- **acceptance:** (1) The replay returns NaN (no decision) on bars without an event; the unshifted replay of a path that hits the cap reproduces the strategy's equity to 1e-9 and its rebalance count (test). (2) A full target never holds more than max_abs_exposure after costs, or the docstring states the tolerance (test).
- **source:** QA of NT-077, 2026-09-29

### NT-082

**Long-history run: SHUFFLE_BUFFER setting and notebook 08 (launch and live progress of an engine run)**

- **status:** done (2026-09-29): f029e39, merged into remediation/plan; QA PASS on every criterion (default shuffle order identical to 99891f8; SHUFFLE_BUFFER 0 permutes the whole block each epoch; fold -2 train 518,432 windows = 360.02 days, 2024-06-01 to 2025-05-28, dev OOS 2025-07-27 to 2025-08-28, fold -1 untouched; a detached dummy process outlived its parent; figures rendered and inspected); fast suite 928 passed; ruff clean. Findings: NT-083, NT-084.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/core/config.py, src/neural_trade/data/datasets.py, a new src/neural_trade/notebook/longrun.py, scripts/notebooks/build.py (notebook 08), configs/scenarios/long_360d.yaml, tests/, docs (config reference, RUNBOOK)
- **why:** D-040: one 360-day training run on Bitcoin_BTCUSDT.csv, launched and tracked through a notebook. The training shuffle buffer is fixed at 2,048 windows (datasets.py:21), about 1.4 days of consecutive windows: on a 360-day block every batch would come from one narrow time slice.
- **acceptance:** see the implementer brief (2026-09-29); in short: (1) Config SHUFFLE_BUFFER (default 2048 = today's numbers unchanged; 0 = the whole training block), wired into create_datasets, with its metadata and the generated reference; (2) notebook 08 generated by build.py: a guarded launch cell (off unless set) that starts the scenario as a detached background process, and monitor cells reading status.json / metrics.jsonl / training_log.csv of the newest cell (progress, ETA, loss and metric curves per epoch in the theme, GPU utilisation) and the scored result once it exists; (3) the scenario spec for the run; (4) tests, fast suite, ruff.
- **source:** D-040, owner Q&A 2026-09-29 (long training)

### NT-083

**Adding a Config field changes every engine cell's config_hash: finished cells re-run and rescore skips them**

- **status:** done (2026-09-30): e293778, merged; QA (Opus) PASS: identity = non-default fields minus run-directory fields (no collision in 3,953 random Configs; injective by construction); every committed scenario's cells show done again (58 cells pending at base -> done); strategy_study_v1 rescore reproduces the committed cells.csv exactly (180 x 87); a stale recorded hash is ignored, a changed non-default field retrains; fast 1022 / ruff; training untouched. Findings: NT-093.
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/experiments/scenario.py (config_hash), src/neural_trade/experiments/runner.py, src/neural_trade/experiments/rescore.py (select_cells), tests/
- **why:** NT-082's implementer found that the new SHUFFLE_BUFFER field changes config_hash for every existing cell: `scenario plan configs/scenarios/reference.yaml` shows the 9 reference_default cells as pending again (a re-run would retrain them, about 0.6 GPU-hours), and `scenario rescore` skips them as an older spec, so the NT-005 study (runs/experiments/strategy_study_v1) can no longer be re-scored at the merged head. Every future Config field repeats this.
- **acceptance:** (1) A cell's resume/rescore identity ignores Config fields that did not exist when the cell ran and are at their default (for example: hash only the fields recorded in the cell's config.yaml, or hash the non-default values); a field added later with a non-default value still changes the identity (tests). (2) At the merged head, `scenario plan configs/scenarios/reference.yaml` lists the 9 reference_default cells as done and the NT-005 rescore reproduces its cells.csv (CPU). (3) Fast suite, ruff.
- **source:** NT-082 implementer report, 2026-09-29

### NT-084

**Notebook 08 / longrun.py edge cases; the notebook kernel's PYTHONPATH in worktrees**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/notebook/longrun.py, tests/test_notebooks_thin.py, tests/test_longrun.py
- **why:** QA of NT-082 (2026-09-29): (1) tests/test_notebooks_thin.py:57 `_run`: the notebook kernel does not get <repo>/src on PYTHONPATH, so from a worktree it imports the main checkout and fails on new modules. (2) longrun.py:531: progress shows the newest cell directory whatever its config hash, while launch uses the runner's hash rule (DONE shown while launch would start a new run). (3) longrun.py:520-567: while a fresh launch is still loading data, progress shows an older incomplete cell as running. (4) longrun.py:232: psutil AccessDenied makes pid_alive False; a reused pid can block launch. (5) longrun.py:736: the subtitle's elapsed is wall clock while panel 5's is the sum of epoch times, unlabelled. (6) longrun.py:399: two launches in the same UTC second share log and pid names. (7) The training dashboard reused in notebook 08 says "~38 min left" on a run that early stopping ended (epoch 12 of 40).
- **acceptance:** each of (1)-(6) fixed or documented as accepted, with a test where behaviour changes.
- **source:** QA of NT-082, 2026-09-29

### NT-085

**The micro loop (D-041): minutes-long runs iterating toward predictive power and PnL**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-03): the owner declined a new data source (D-050). No taker-buy volume, basis, or funding. The loop stops; close it on the existing journal. No further hypotheses.
- **priority / type / role:** P1 / research / lead+experimenter
- **area:** runs/experiments/micro_loop_v1/LOG.md (the journal), configs/scenarios/micro_*.yaml, configs/strategy_studies/
- **why:** D-041. The 360-day run showed data volume is not the limit; the zero-cost re-score showed a real but tiny timing signal. The loop tests one hypothesis at a time on micro setups (~10-day train, batch 2048, ~4 min per cell; CPU rescore where no retraining is needed) and records each in the journal.
- **acceptance:** Each hypothesis gets a journal row with its method, cost and result, and evidence committed (rescore dirs, scenario cells' light files). Quick sweeps stay within OPERATING_MODEL's sweep rules; a claimed improvement to the reference setup goes through D-025 before any default changes.
- **source:** owner /goal 2026-09-29 (D-041)

### NT-086

**The slow notebook test runs the main checkout's src/ from a worktree (false passes)**

- **status:** todo (folded into NT-047's repair round 1; closes with it if QA confirms)
- **priority / type / role:** P1 / bug / implementer
- **area:** tests/test_notebooks_thin.py (`_run`)
- **why:** QA of NT-047: the Jupyter kernel of `test_all_notebooks_execute` does not get the checkout's own src/ on PYTHONPATH, so in any worktree it imports D:/neural_trade/src and passes on the main checkout's code (NT-047's notebook crash was hidden this way). CI does not run the slow suite, so nothing else catches it. Same root as NT-084 item (1).
- **acceptance:** the kernel imports the checkout under test (as scripts/notebooks/execute.py:98 sets it); a test proves it from a worktree.
- **source:** QA of NT-047, 2026-09-29

### NT-087

**pnl_utility objective: net P&L after costs on the direction heads (P&L plan E2)**

- **status:** done (2026-09-30): 50c0b3e, merged into remediation/plan; re-QA (Opus) PASS after repair round 1: realized_vol sigma equals the raw-close value (max |ratio-1| 2.4e-7; median |r~| 0.60, c~ 1.2-1.7 on the intended scale), the cost and risk probes through pnl_utility reproduce their expected values, planted-edge / no-edge behaviour, finite pnl gradients on 36 extreme cases, golden bit-for-bit (LOSS_NAME custom_loss unchanged; LAMBDA_PNL defaults to 0), fast 977 / ruff. QA note for E2: in the full loss at LAMBDA_PNL 0.25/0.50 a realistic 60-100 bps edge in a toy acts mainly as cost shrinkage (confounded toy). Findings: NT-090 (sigma floor on flat windows), P3s listed there.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/losses/functions.py, src/neural_trade/core/config.py, src/neural_trade/training/lambda_calibration.py, src/neural_trade/training/custom_model.py (only if logging requires), tests/
- **why:** The owner's point 3 ("absence of the PnL in the models' targets") and the /goal; docs/research/2026-09-29-pnl-target/README.md section 1.1 option A and section 3 "E2". E1 (cost-sensitive labels) failed its signal gate.
- **acceptance:** (1) synthetic data with a planted edge above cost: mean |2p - 1| grows and the utility rises; (2) synthetic data without an edge: positions go to 0 (the flat solution); (3) finite gradients on the stability cases (D-026); (4) sec_per_step not slower than custom_loss within noise (D-018); (5) `LOSS_NAME: custom_loss` runs bit-identical (golden verify); (6) fast suite, ruff, TESTING_DOCUMENTATION, config reference.
- **source:** the P&L research note (a9f296f), E2

### NT-088

**Screen mode: mass ultra-small runs (6-hour training block) for maths, hyperparameters and losses**

- **status:** done (2026-09-30): 6c156da, merged into remediation/plan (3e1528d; lead fix 11c2897: pnl_val joins the term shares); final re-QA (Opus) PASS after two repair rounds: term shares re-derived from custom_loss (residual 1.2e-6 with coherence off), calibrated and ablated lambdas read from the trained model, windows built once per data key (prep_s 0.007 s after the first trial), non-finite trials recorded as failed, D-020 pre-flight on the long file, 360-window example, per-shard result files, timings with epoch_s (trace ~13-14 s of a ~20 s CPU trial), golden bit-for-bit; fast suite on the merged head 1011 passed, ruff clean. Findings: NT-091.
- **priority / type / role:** P1 / feature / implementer
- **area:** a new src/neural_trade/experiments/screen.py, src/neural_trade/cli.py (`screen` command), src/neural_trade/core/config.py (DATA_END), src/neural_trade/data/processor.py (the slice), tests/, docs/RUNBOOK.md
- **why:** owner request 2026-09-29: plan runs on 6-hour training blocks of minute data (very small runs) to mass-test maths, hyperparameters and losses; approved plan docs/research/2026-09-29-screen-plan.md. Today a cell's cost is the harness, not training: on Bitcoin_BTCUSDT.csv every cell reads and windows the whole file twice (trainer.py:292, scorer.py:265), traces the graph, fits baselines, runs 100 null backtests and writes npz files (scoring alone 56-104 s).
- **acceptance:** (1) `neural-trade screen SPEC [--shard i/N] [--store runs]`: windows built once per data key per process and passed to training and scoring; no baselines, backtest, null, npz, checkpoints, bundle; calibrate switchable. (2) Config DATA_END (timestamp) selects the slice's end anywhere in the file; a slice overlapping the long file's dev/test period is refused (D-020) (test). (3) Trials from grid axes plus random/LHS sampling over Config.field_specs() with explicit bounds in the spec; x slices x seeds. (4) One row per trial in results.jsonl (health: finite checks, nonfinite_grad_steps, max grad norm, clipped-step share, train-loss drop, val loss, per-term shares, timings split into load / build+trace / train / score); resumable (finished trials are skipped) (test). (5) Pre-registered screen rules in the spec mark a trial pass/fail; a known-bad config (LR 1.0, a lambda of 1e6) fails (test). (6) Disjoint shards whose union is all trials (test). (7) scenario run and the golden run unchanged (bit-for-bit); fast suite, ruff, TESTING_DOCUMENTATION, config reference, RUNBOOK section.
- **source:** owner request 2026-09-29; docs/research/2026-09-29-screen-plan.md

### NT-089

**HD physics term: a +inf bar in x_window sends NaN gradients to the variance heads even at LAMBDA_HD 0**

- **scope note (2026-09-30, re-QA of NT-087):** -inf, NaN and 1e30 bars reproduce it too (at base 268379d under custom_loss); the fix covers all of them.

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/losses/functions.py (hyper_decoherence_coupling_loss: local_vol / log_vol via an unguarded tf.math.reduce_std, _z), tests/
- **why:** NT-087 repair round 1 (2026-09-30): with a +inf bar in x_window the gradient of out.total into the variance heads is NaN under plain custom_loss, even with LAMBDA_HD 0; the term's forward value is zeroed by its tf.where guard, but the chain rule multiplies the zeroed upstream gradient by an internally NaN local Jacobian (0 x NaN). The train step zeroes and counts such steps (custom_model.py:478-486), so a step is skipped, not corrupted. D-026 stability gap; relevant to NT-036/NT-038.
- **acceptance:** sanitise local_vol / log_vol before use (as NT-087 did for sigma); a test with a +inf bar at LAMBDA_HD 0 and > 0 gives finite gradients into every head; golden run bit-for-bit.
- **source:** NT-087 implementer report, 2026-09-30

### NT-090

**pnl_utility: sigma floor 1e-6 makes flat windows a 2600x cost; config guard; test pins**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/losses/functions.py (pnl_utility _one_horizon), src/neural_trade/core/config.py (validate), tests/test_pnl_utility.py
- **why:** re-QA of NT-087 (2026-09-30): on Bitcoin_BTCUSDT.csv 0.017% of 60-bar windows are flat (sd 0) and 0.39% have c~ > 10; the floor sigma = max(sigma, 1e-6) makes c~ = 2600 there and the per-sample direction gradient ~80x typical (only GRAD_CLIP_NORM bounds it). Nothing refuses LOSS_NAME pnl_utility + realized_vol with WINDOW_NORMALIZER per_lag_standard (sigma silently wrong). realized_vol sanitising is inconsistent (a +-inf/NaN bar makes the term vanish; an overflowing sd hits the floor = maximum cost). The data test test_realized_vol_sigma_matches_raw_close_scale_on_the_bundled_csv never calls pnl_utility (passes on the buggy code).
- **acceptance:** a floor relative to the typical sigma (or flat windows masked), test on a flat window; Config.validate refuses the per_lag_standard combination; consistent sanitising (test); the data test evaluates pnl_utility (e.g. the cost probe) so it pins production.
- **source:** re-QA of NT-087, 2026-09-30

### NT-091

**DATA_END protection: floor for short files and outside screen mode; screen resume across shard counts; first-trial windowing of the whole file**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/screen.py, src/neural_trade/data/processor.py, src/neural_trade/core/config.py, tests/
- **why:** re-QA of NT-088 (2026-09-30): (1) on files shorter than 64 days DATA_END_PROTECTED_DAYS can be lowered to 0, so a screen on the bundled CSV can train on its test block (the one notebooks 02-05 report); (2) outside screen mode any Config can set DATA_END_PROTECTED_DAYS 0 with a late DATA_END on the long file (only the screen pre-flight enforces the floor); (3) resume only sees shard files with the same N (a plain run after --shard 0/3 re-runs 22 duplicates); (4) the first trial of each data key windows the whole file up to DATA_END (10-20 s) and each slice reloads the CSV (6-7 s).
- **acceptance:** a floor for short files (e.g. the default fold's test start) and the same protection in Config.validate / processor for every path (tests); resume across shard counts (test); window only the needed tail before windowing (timing before/after).
- **source:** re-QA of NT-088, 2026-09-30

### NT-092

**Screen phase 2: reuse the traced graph across trials (trace is 73% of a 6-hour trial); clip rule skips the first epoch**

- **status:** done (2026-09-30): 57768cb, merged (7a1b8b0); re-QA (Opus) PASS after repair round 1: later reused trials equal independent fresh runs bit-for-bit (4- and 6-trial groups, calibrate on, ablation group), Keras RNG flag restored on exit and on error, a normal run after screen trials in one process equals the golden record, default path unchanged (SEEDED_STOCHASTIC_LAYERS off; CPU step ratio 0.984; checkpoints and pre-NT-092 bundles predict identically), per-trial clip_skip_epochs; fast 1018 / ruff. Speed-up ~2.0-2.6x on CPU after the first trial of a group; GPU per-trial time an estimate until the campaign measures it.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/screen.py, src/neural_trade/training/ (only what trace reuse strictly needs), tests/test_screen.py, docs/RUNBOOK.md
- **why:** the approved screen plan (docs/research/2026-09-29-screen-plan.md, step 3 / "phase 2"): build phase 2 if tracing exceeds 50% of a trial. GPU measurement (runs/experiments/micro_loop_v1/LOG.md, 2026-09-30): trace 12.2 s of a 16.7 s trial (73%). Also: at LR 1e-4 every 2-epoch trial fails max_clipped_share because the initial pre-clip norm exceeds the clip.
- **acceptance:** (1) Trials that differ only in continuous values (LR, LAMBDA_*, ADAM betas, GRAD_CLIP_NORM, INDICATOR_LR_MULT / GRAD_MULT, loss weights) reuse one traced train/test step per structural key (model architecture, BATCH_SIZE, horizons, window, loss name, input series...); between trials weights, optimizer state and all lambda / LR variables are reset to the trial's seeded initial values. (2) A reused-graph trial equals a fresh-graph trial of the same config and seed (bit-for-bit, or within a stated float tolerance with the reason) - test. (3) Structural changes retrace (test). (4) Measured median trial wall on the GPU-free CPU path and a stated GPU estimate; target <= 5 s per trial after the first per structural key. (5) Rules: `clip_skip_epochs` (default 1) excludes the first epoch's logged steps from clipped_share; `min_epochs` guard. (6) scenario run and the golden run unchanged; fast suite, ruff, TESTING_DOCUMENTATION, RUNBOOK.
- **source:** screen plan phase 2; NT-088 GPU measurement 2026-09-30

### NT-093

**Identity follow-ups: notebook 08 launch guard trusts the recorded hash; screen trial keys moved once; config_identity docs**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/notebook/longrun.py (_cells_of_spec, ~319-326), src/neural_trade/experiments/screen.py (resume keys), src/neural_trade/experiments/scenario.py (config_identity docstring), docs/RUNBOOK.md, tests/
- **why:** QA of NT-083 (2026-09-30): (1) longrun._cells_of_spec still compares the recorded meta.json config_hash, so notebook 08's "already done" guard no longer fires (micro_l2 shows 0 of 15 done) and a relaunch starts a runner that then skips every cell (no retraining, a wasted launch). (2) The new identity moved every recorded screen trial_key (0 of 960 match in runs/screens/l1_*): re-launching a finished screen would re-run all trials and append duplicates; one-time, later field additions no longer move keys. (3) By design a new field whose default changes behaviour leaves old cells marked done, and a removed or tightened field makes from_yaml fail so old cells rerun: undocumented.
- **acceptance:** (1) _cells_of_spec uses config_hash_of_dir (test: an old cell with a stale recorded hash counts as done); (2) screen resume recognises finished rows by recomputing the identity from each row's config diff (or a documented one-time note plus a refusal to append duplicates) (test); (3) config_identity docstring and RUNBOOK state both caveats.
- **source:** QA of NT-083, 2026-09-30

### NT-094

**Trading costs default to 0 (D-044)**

- **status:** done (2026-09-30): 69972e0, merged; QA (Opus) PASS: every default cost 0 at runtime (BacktestConfig, build_backtest_config, scorer / rescore / CLI / notebook UI, cost-aware strategies, PNL_COST_BPS), explicit 13 bps reproduces the base numbers byte-for-byte, arithmetic tests pass explicit costs, golden bit-for-bit, fast 1022 / ruff. Lead fixed the reference.yaml comment. Open: notebook 02's prose 'After costs the return is mostly cost x trade count' (scripts/notebooks/build.py:285) is rewritten at the next notebook routine; notebooks 02/03/05 show zero-cost numbers once executed.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/strategy/ (BacktestConfig, cost-aware strategies), src/neural_trade/core/config.py (PNL_COST_BPS), configs/, README, RUNBOOK, docs/VISION.md (cost wording), tests/
- **why:** owner decision D-044 (2026-09-30): "издержки делай 0" (make the costs 0).
- **acceptance:** every default trading cost is 0 (fee, half-spread, slippage, the cost-aware strategies' cost, PNL_COST_BPS), the cost fields stay settable; tests pinning cost arithmetic pass explicit costs; docs and VISION wording updated; golden run bit-for-bit; fast suite, ruff, TESTING_DOCUMENTATION, config reference.
- **source:** D-044

### NT-095

**Notebook 09: the candidate run (training, fit, backtest)**

- **status:** done (2026-09-30): 228e52d, merged; QA (Sonnet, P2) PASS: build --check and check.py clean (09: 3.9 MB, 8 figures), notebooks 00-08 untouched; the backtest reproduces manifest C1 f-2/s0 exactly (+16.71%, 1,968 trades, 54.7% wins, max DD 4.66%, buy-and-hold -4.85%) and the key-numbers table matches eval_report_dev.json; `max_line_points=None` default byte-identical (02/03 unaffected); logic in notebook/run_report.py (11 tests); fast 1038 / ruff / TESTING_DOCUMENTATION.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/notebook/run_report.py (new), notebook/backtest_ui.py, visualization/trading_dashboard.py (optional line thinning for the 5 MB limit), scripts/notebooks/build.py, notebooks/09_candidate_run.ipynb, tests/
- **why:** owner 2026-09-30: "Загрузи прогон с лучшей стратегиией в ноутбук. Я хочу суммаризацию с графиками ее трейна, оценки фита, бэктест" (load the run with the best strategy into a notebook: training, fit evaluation, backtest).
- **acceptance:** a generated, executed notebook 09 under 5 MB on candidate C1's run (long_360d_stab f-2/s0, calibrated_quantile 0.9, zero cost); its numbers match the manifest and the run's dev report; figure defaults of 02/03 unchanged; logic outside the notebook with tests; suites.
- **source:** the owner request above; configs/candidates/ (C1)

### NT-096

**Loss hygiene: epsilon inside every batch std, coherence without its zero-gradient parts and logged, stale comments**

- **status:** done (2026-10-01): (1) eps guard behind LOSS_SAFE_STD (default off: at eps 0 the restructured graph alone moves the CPU trajectory; on: vol NaN gone, IFE near-degenerate gradient bounded ~100x); (2) coherence magnitude-only behind COHERENCE_MAGNITUDE_ONLY (default off: the removed dir_disagree part has zero gradient but a weight-dependent value that can move the served epoch), gradient bit-exact between settings (eager); (3) golden fully equal on 4345464 vs 53ce28c (455/455); (4) horizon comments fixed; the 'no-op' direction clips stay (removing them breaks legacy weight loading: test_legacy_bundle, test_indicator_families; D-029). QA (Opus) PASS on 4d63f31 then re-QA PASS on 4345464 (fast 1842, stability 11, ruff clean); merged. Adopting either switch as default is batched with NT-099's default change. P3 note: the switch docstring's 'gradient unchanged' holds for the coherence term, not bit-for-bit for the total under tf.function (~1e-6).
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/losses/functions.py, src/neural_trade/models/gru_attention.py (comments), src/neural_trade/core/outputs.py, tests/
- **depends on:** none
- **why:** A_losses.md sections 3, 8, 10: `reduce_std` of a batch-constant head differentiates sqrt(0) and gives a NaN gradient in vol, HD, IFE and vacuum (hidden by the step guard, never observed); coherence has two parts with zero gradient (tf.sign, a label-only constant) and a live magnitude-ordering part with gradient norm about 0.9 that is not logged; gru_attention.py:183, 214, 235 call the towers 1-, 5- and 15-minute and :198-201 is a no-op clip.
- **acceptance:** (1) sqrt(var + eps) (or an equivalent guard) in every batch std of the loss; a test feeds a batch-constant head and gets finite gradients for vol, HD, IFE and vacuum. (2) Coherence keeps only the magnitude-ordering part; the logged contrib of coherence equals it (test); the dead parts' removal is shown not to change any gradient (test comparing gradients before and after on a fixed batch). (3) `scripts/golden_run.py verify` passes on the weights, or the implementer shows the only difference is the val_loss offset of the removed constant and the served epoch is unchanged on the golden config. (4) Comments name the configured horizons; the no-op clip is removed with D-029 evidence. (5) Fast suite, ruff, TESTING_DOCUMENTATION.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-097

**Indicator hygiene: bound the applied period, no meta bias, LR schedule for both optimizers, GRAD_MULT 1, applied-period report**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-01): criteria (1)-(6) met, QA PASS on 1812682 (golden run equal, 455 arrays; fast 1198 passed); merged be63e6e with all switches at today's values; (4) kept default 5 by the lead's ruling (no-op under Adam, documented), the change goes to the A/B; (7) the A/B is open.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/models/layers/learnable_indicators.py, src/neural_trade/models/gru_attention.py (meta_adjust), src/neural_trade/training/callbacks.py, src/neural_trade/training/optim.py, src/neural_trade/core/config.py, src/neural_trade/evaluation/, tests/
- **depends on:** NT-032 (comparator, for the A/B)
- **why:** B_model_indicators.md 2.2, 4.2, 7 items 5, 6, 7, 9, 10: the per-window shift lets applied periods reach 1.6 and 74.7 bars outside [2, 60]; the base logit and the meta Dense bias are one unidentifiable direction trained by two optimizers; ReduceLROnPlateau never lowers the indicator LR (0.005 while the main one falls to 0.000125); INDICATOR_GRAD_MULT is a no-op under Adam apart from clipping; the logged period is the base value only.
- **acceptance:** (1) The applied period is bounded to [MOMENTUM_CLIP_MIN, MOMENTUM_CLIP_MAX] (test on extreme meta inputs). (2) meta_adjust has no bias (config switch, new default after the A/B). (3) The plateau schedule scales both optimizers (config switch; test that both LRs fall). (4) INDICATOR_GRAD_MULT default 1 (config change, documented). (5) Each run reports p5 / p50 / p95 of every applied period on the evaluation block (test). (6) Each change is a Config switch; with all switches at today's values `scripts/golden_run.py verify` passes. (7) A pre-registered A/B (SPEC before GPU, at most 3 variants: today / all four fixes / fixes without the bias change) judged by NT-032 decides the new defaults; D-018 sec_per_step check.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-098

**Per-term gradient shares measured on real trainings (the probe of NT-037)**

- **status:** dropped (2026-12-04, the lead): folded into NT-356.
  - Its gate (3) for NT-099 is moot: NT-099 adopted the soft-ECE prune by its own A/B (D-057), and the default changed
    (NT-117).
  - Its measurement, per-term gradient shares during real trainings, is what NT-356's probe-on runs of today's default
    network record. NT-356's REPORT gives table (2) below for that network.
  - The 360-day run and the micro runs of the pre-D-073 network are not worth their GPU time now.
- **priority / type / role:** P1 / research / experimenter
- **area:** runs/experiments/grad_shares_v1/ (SPEC, REPORT), no code
- **depends on:** NT-037 (probe)
- **why:** A_losses.md section 7: soft ECE carried 97% of the gradient direction on three CPU batches of the served model; a sample, not a distribution over training. The A/Bs of D-045 phase 2 are gated on this being true during training.
- **acceptance:** (1) The probe of NT-037 on, on one 360-day run (fold -2, seed 0, the long_360d_stab config) and three micro-layout runs; GPU budget stated in the SPEC (estimate about 0.7 GPU-hours). (2) REPORT: per term, the gradient-norm share and the cosine with the total per epoch (median and range), and the value share beside it. (3) The gate for NT-099 is written in the SPEC before the runs: soft ECE's gradient share above 50% in most epochs.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045
- **amendment (2026-10-01, D-048):** run on the 6-hour screen layout first (at least 20 trials: 4 volatility slices x 5 seeds, seconds each) and three micro-layout runs; the 360-day run only if the two disagree.

### NT-099

**Pre-registered A/B: soft ECE off, and soft ECE plus the vol penalty off**

- **status:** done (2026-10-06): QA (Opus) PASS on the merge 7a20a4d: REPORT numbers equal both result.json files; erratum accurate (ece0_vol0 lambda_vol 0.1 in all 5 cells, control 1.436-1.599); check_run_evidence 150 cited runs tracked. Adoption per D-057 as refined by D-058. History: was done (2026-10-04); reopened until QA on the merged head (D-058). The `ece0_vol0` arm trained at an effective LAMBDA_VOL of 0.1 (the calibration floor), not 0: REPORT erratum 2026-10-06. Earlier record: QA PASS on 91fa363 (fast suite 1163 passed, ruff clean). Both verdicts recomputed from the cell scores match the stored estimates. Verdict 1 mean h1 CRPSS +0.002556, 95% CI [-0.000997, +0.006109]; verdict 2 mean +0.002661, 95% CI [-0.002927, +0.008249]. Both non-inferiority checks pass; the ordinary beats verdicts stay inconclusive. Guard-rails pass. Suspect cell `20261001T000824Z-fb840fd-d0074ed7-ece0__f-39__s0` is kept and is not in verdict 1. D-057 cites both verdicts and adopts both variants. This entry does not edit the defaults; that edit is NT-117. Report: `runs/experiments/loss_prune_v1/REPORT.md`.
- **priority / type / role:** P1 / research / experimenter
- **area:** runs/experiments/loss_prune_v1/ (SPEC, REPORT), an engine scenario; no code beyond config
- **depends on:** NT-032 (comparator), NT-098 (the gate)
- **why:** A_losses.md sections 7-8 and recommendations 1, 3: soft ECE is improper and its |.| kink gives an O(1) gradient that does not vanish at calibration; the vol term demands std(mu) = std(y) against every proper score and is always active in the leader.
- **acceptance:** (1) SPEC committed before any GPU time: variants control / LAMBDA_SOFT_ECE 0 / LAMBDA_SOFT_ECE 0 and LAMBDA_VOL 0; the micro layout; judgement folds and at least 5 (seed, fold) pairs named; primary metric CRPSS non-inferiority (margin -0.005); secondary direction BCE and AUC against logreg_lags; guard-rails clipped_share, 90% coverage, 0 non-finite steps; minimum effects; GPU estimate within 3 hours (about 1.5, an estimate). (2) One verdict per variant by NT-032. (3) REPORT with every run id and NT-037 health numbers. (4) An adopted variant becomes the default through a DECISIONS entry citing the verdict.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-100

**Pre-registered A/B: the NLL tail (lower variance weight, Student-t NLL)**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-01): (1) code merged a24f52f: NLL_KIND gaussian|student_t, NLL_STUDENT_DOF (default 5, > 2); the variance head keeps Var[Y|x] (scale^2 = var (dof-2)/dof), so served variance, conformal and CRPS are unchanged; QA PASS on 0a0e17b (scipy t.logpdf match to 1.6e-7; at |e| = 1e3 sigma the gradient is 9.4e-5 vs gaussian 15.6; dof 1e6 = gaussian; golden equal); integration: fast 1879, slow 30, stability 11, ruff clean. (2)-(3) the SPEC and A/B wait for NT-099's verdict (owner question 9). SPEC note: the student_t arm with dof 4-7.
- **priority / type / role:** P2 / research / experimenter
- **area:** runs/experiments/nll_tail_v1/; src/neural_trade/losses/functions.py (NLL_KIND option), src/neural_trade/core/config.py, tests/ (through an implementer sub-item)
- **depends on:** NT-099
- **why:** A_losses.md section 5 and recommendation 7: the NLL mean gradient e/v and variance gradient e^2/v are bounded only by the variance floor and the +-100 clip; NLL was the most batch-sensitive term (norm 0.63-4.61); LAMBDA_VAR correlates +0.58 with the screen's mean gradient norm.
- **acceptance:** (1) Code: NLL_KIND gaussian (default, golden run unchanged) or student_t with fixed dof (test: finite, bounded gradients on large residuals). (2) SPEC before GPU: control (NT-099's winner) / LAMBDA_VAR x 0.3 / student_t; metrics CRPSS and coverage, guard-rails as NT-099; within 3 GPU-hours. (3) Verdict by NT-032; adoption through DECISIONS.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-101

**Gradient-norm loss-weight calibration mode (CALIB_MODE: gradient), default off**

- **status:** done (2026-10-01): criteria (1)-(3) met, re-QA (Opus) PASS on 0a563e1 (equal weighted trunk norms 15.467 on the calibration batches, residual vs total 1.9e-6; golden run equal, 455 arrays; gradient pass x7-9 the value pass on CPU); merged b0d2afa; criterion (4) is NT-039. Fast suite 1216 passed, ruff clean, slow suite 28 passed + 1 known failure (NT-074 note) on be63e6e. Follow-ups: NT-111, NT-039 amendment.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/training/lambda_calibration.py, src/neural_trade/core/config.py, tests/
- **depends on:** NT-037 (per-term gradients), NT-099 (the cleaned objective)
- **why:** A_losses.md recommendation 2: the calibration pass equalises loss values (lambda_calibration.py:207-210), so soft ECE went 1 -> 2.907 because its value is small while its gradient was already the largest.
- **acceptance:** (1) CALIB_MODE value (default, golden run unchanged) or gradient: weights set so each term's gradient norm on the shared trunk is equal (GradNorm-style, measured over the same calibration steps), clipped to [0.1, 20] (test on a synthetic two-term loss: equal gradient norms after calibration). (2) The chosen weights and each term's gradient share are written to meta.json (test). (3) Cost of the calibration pass reported. (4) NT-039 (the existing A/B) runs this mode against value calibration.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-102

**Re-choose GRAD_CLIP_NORM and the max_clipped_share rule on the cleaned loss**

- **status:** todo
- **priority / type / role:** P1 / research / experimenter
- **area:** configs/screens/ (a spec), runs/screens/, docs/DECISIONS.md (the lead records the choice)
- **depends on:** NT-101 and NT-039 (the objective the clip is chosen for)
- **why:** A_losses.md recommendation 10 and B_model_indicators.md 6: the mean gradient norm (about 20) sat at the clip (20); 44% of screen trials failed only the clipped-share rule; Adam bounds each step by 7.27 x lr regardless of the clip.
- **acceptance:** (1) A quick screen of GRAD_CLIP_NORM x LR on the cleaned objective (rules fixed in the spec before it runs; within 1 GPU-hour, an estimate). (2) The report gives the gradient-norm distribution and the pass rates. (3) The new GRAD_CLIP_NORM and max_clipped_share are chosen from the dev slices and recorded in DECISIONS with the evidence.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045
- **amendment (2026-10-01, D-047/D-048):** on the new default (OHLCV + 14 families, D-047) the NT-037 implementer reported a pre-clip norm of about 900; QA of NT-037 did not reproduce it: in the short-run test config (batch 64) the pre-clip maximum was 171 (main) / 235 (indicator) and the main group clipped on 17/30, 26/30 and 30/30 steps of epochs 1-3; at the default batch size 5-13% of steps clipped (identical on af07d11, so it is the new default, not a regression). Before the loss-pruning A/Bs, measure the norm distribution on the 6-hour screen layout (D-048) with the new default, and decide the clip (or accept clipping as the operating regime, since Adam bounds each step anyway: A_losses.md) with the evidence in DECISIONS.

### NT-103

**Epoch selection on proper scores (EPOCH_SELECT_METRIC); waits for the owner (D-011)**

- **status:** todo (2026-10-03): the owner allowed the switch (D-053). The default stays validation loss until a paired test. Not started.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/training/callbacks.py (EarlyStopping / best-epoch restore), src/neural_trade/training/trainer.py, src/neural_trade/core/config.py, tests/
- **depends on:** the owner decision, given 2026-10-03 (D-053); NT-032
- **why:** A_losses.md solvability: epoch-to-epoch swings of the combined val_loss (0.1-0.3) are 100-200x the whole achievable direction gain (about 1.4e-3 weighted), so the served epoch is blind to direction.
- **acceptance:** (1) Not picked before the owner answers (STATUS question). (2) EPOCH_SELECT_METRIC: val_loss (default, golden run unchanged) or a pre-registered sum of proper scores (val direction BCE + val CRPS, each normalised by its epoch-1 value) (test: the restored epoch is the argmin of the chosen metric). (3) An A/B through NT-032 decides the default.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045
- **note (lead, 2026-11-27, acc_recheck_v1):** evidence for selecting on direction: in 105 stored cells the best-epoch validation direction BCE is below ln 2 in only 16 / 29 / 19 cells (h0 / h1 / h2), and the served-epoch value in 9 / 19 / 14 (cpu_recheck/critic/epochs_out.txt).

### NT-104

**Capacity variants through the Models registry, deep direction logit zero-initialised; then the capacity A/B**

- **status:** done (2026-10-06): (3) the capacity A/B `capacity_v1`, experimenter (Sonnet medium) on nt-104-ab, merged: SPEC 0557e20 before any scored cell, 15 cells on the micro layout (N_FOLDS 100, judgement folds -96..-92, 5 pairs, seed 0), 2.35 GPU-hours of 3, runs/experiments/capacity_v1/REPORT.md. Verdicts by the pre-registered rule: gru_small h1 AUC -0.0121 CI [-0.0241, -0.0001], linear_indicators -0.0262 CI [-0.0551, +0.0027]: INCONCLUSIVE for both; nothing supports changing MODEL_NAME (default stays gru_attention). QA (Opus medium) PASS: every number recomputed from predictions_oos.npz to 4 decimals, pre-registration order proven, retried cell checked (bit-identical training), code identity 61014d0 without dirty; REPORT corrected for two stale numbers. Read with: epoch cap 14 probably under-trains the small arms (control stopped early in 3 of 5 cells, the small arms ran to the cap); the paired-t interval is probably too narrow (nested training blocks, one seed); every arm's calibrated h1 Brier is above 0.25 (worse than a constant). One re-run is allowed by the SPEC (more folds, EPOCHS 20, within 3 GPU-hours, a new SPEC) if the owner wants a decision. Follow-ups: NT-176, NT-177, NT-178. Earlier history: in-progress (2026-10-01): (1) and (2) done, QA (Opus) FAIL on a68d72b (linear_indicators unnormalised: loss 542,944, 50% saturated P(up); share not reported) -> repair 1 e15e4f6 -> PASS; merged. gru_small 77,138 params and linear_indicators 7,610 (default LOOKBACK 60) vs gru_attention 316,751; DIRECTION_DEEP_ZERO_INIT; one covariance-share helper (NT-110). Open: (3) the capacity A/B. SPEC notes from QA: linear_indicators applies a per-sample LayerNormalization over its 246 pooled+last-bar features (a nonlinear readout; per-feature standardisation fit on the training block is the strictly linear alternative); the report should print tower_share beside skip_share (a covariance share can leave [0, 1]: gru_small h0 skip 1.074, tower -0.074).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/models/ (new registered variants), src/neural_trade/core/config.py, tests/; runs/experiments/capacity_v1/
- **depends on:** NT-099 or NT-101 (the objective), NT-032
- **why:** B_model_indicators.md 1.1 and 7 item 2: 296,591 parameters, 44.6% in one attention; the network is never above a 3-lag logistic regression and significantly below it at 1 h (LOG.md L2, z -3.3..-3.5). The direction head already holds a logistic skip (DIRECTION_SKIP).
- **acceptance:** (1) Registered model variants (D-002): gru_small (indicators -> GRU(32) -> heads) and linear_indicators (indicators -> linear heads), same heads and losses; default unchanged (golden run). (2) A config switch zero-initialises the deep direction logit, and the run reports the skip's share of the logit variance (test). (3) SPEC and A/B (at most 3 variants: today / gru_small / linear_indicators) through NT-032 on direction AUC, BCE and CRPSS; within 3 GPU-hours or the owner.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045
- **note (lead, 2026-11-27, acc_recheck_v1):** the capacity verdict is confounded: every arm carried its own random, untrained direction-skip draw (NT-307), the smaller arms hit the 14-epoch cap (linear_indicators reached its minimum validation direction BCE at the last epoch in 5 of 5 folds), and today's code no longer reproduces the stored control cells (NT-312). Re-judge capacity only after NT-307, with several seeds per fold (NT-314).

### NT-105

**Attention across the indicator channels and pooling instead of Flatten; then an A/B**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-01): (1)-(2) met: ATTENTION_MODE time|channels|none (channels = attention across the 82 indicator channels of the OHLCV 14-family default, scores [B, heads, 82, 82], before the GRU) and HEAD_POOL flatten|mean|attention; parameters independent of L under the new switches (channels/mean 255,876 at L 60 and 120; default 316,751 / 378,371); golden equal 455/455; QA PASS on 0f10e08 (QA timing: default 0.062, channels/mean 0.044, none/mean 0.044 s/step on a tiny CPU setup; the implementer's none-slower ordering did not reproduce); merged b5cd772 (fast 1866, ruff clean, slow 27 + the two known NT-074 screen failures). (3) the A/B is open.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/models/gru_attention.py, tests/
- **depends on:** NT-104
- **why:** B_model_indicators.md 1.4 and 7 item 1: the block commented 'attend across indicators' (gru_attention.py:69-73) attends across the 128 GRU units with the 60 time positions as features (513L + 384 parameters); Flatten -> Dense adds 512L + 32; both tie the model to the window length.
- **acceptance:** (1) A config switch: attention across the 31 indicator channels before the GRU (tokens = channels) or no block; pooling instead of Flatten. (2) Default unchanged (golden run); a test builds the model at L = 60 and L = 120 with the new switches and the parameter count does not depend on L. (3) An A/B through NT-032 decides.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-106

**MACD parametrised as fast = r x slow; a fast leg may reach the price; then an A/B**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-01): criteria (1)-(2) met; repair round 1 (the ratio logit was period-clipped to r in [0.033, 0.667], fast >= 1.82; now ParamSpec.kind='ratio' is clipped as a fraction [1e-3, 1-2e-4]); re-QA PASS on 76bea90 (fast reaches 1.016-1.034 at slow 17-35; golden 455/455 equal; fast 1835, stability 11 passed, ruff clean); merged. (3) the A/B is open.
- **priority / type / role:** P3 / feature / implementer
- **area:** src/neural_trade/indicators/families.py, src/neural_trade/models/layers/learnable_indicators.py, tests/
- **depends on:** NT-097
- **why:** B_model_indicators.md 4.1 and 7 item 8: macd_1_fast sits at the floor of 2 in 5 of 6 runs, ma_period_0 and macd_2_fast in 2 of 6; fast < slow is not enforced (a mirror symmetry).
- **acceptance:** (1) A MACD parametrisation switch: fast = r x slow with r in (0, 1) learned as a logit; the floor lets a fast leg reach p = 1 explicitly. (2) Default unchanged (golden run); a test shows fast < slow always holds under the switch. (3) An A/B through NT-032 on the identified periods and direction AUC.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045

### NT-107

**Scale-free inputs: each window normalised by its own sigma, the dollar target rescaled at the output; then an A/B**

- **status:** in-progress (2026-12-05 about 23:35, the lead): **no stage 3 is specified now.** Point (3) passed funnel
  stage 2 (`nt107_nt395_s2`), and NT-408 keeps both arms at LR 1e-3.
  - **Why no stage 3.** At those LRs window_sigma's effect over control is h1 CRPSS +0.0102 to +0.0106, the pre-registered
    minimum effect itself (+0.010). A stage 3 confirms only when its interval's lower bound reaches that minimum. So a
    5-fold x 3-seed stage 3 succeeds with probability 0.029-0.039, and more folds help little unless the true effect is
    larger.
  - **The consequence.** The last 5 never-scored Binance blocks stay unused, and window_sigma stays an opt-in switch, a
    lead and not a win.
  - **What could reopen it:** a larger effect from another change, or the fresh folds of question B (c), with a stage 3 at
    a power stated in its SPEC.
  - (2026-12-04) Points (1)-(2) done, CI green on 5d45614d; point (3), the A/B, remains. Started (2026-12-04 01:45, D-080): points (1)-(2) by `implementer-maths` (Opus max, the lead's
  reading of D-077: input and output maths) on `nt-107` from af6a22ce. Point (3), the A/B, waits for NT-329's per-arm
  LR (D-074) and a GPU budget.
  - **Points (1)-(2) implemented** (Opus max, ~598k tokens, ~115 min; head f6c7f808, source 7c0d3ba9, local):
    - `WINDOW_NORMALIZER: window_sigma` (default `window_relative`; `WINDOW_SIGMA_FLOOR` 0.05) normalises in the model
      graph, so losses and serving are unchanged.
    - u is the window's RMS one-bar move × sqrt(mean horizon), with stop_gradient. Price × u and variance × u² at the
      output; direction is unchanged.
    - A level-free sigma feature, log(u / last close), feeds the trunk, meta_adjust and the skip.
    - Doubling every price gives bit-identical inputs and P(up), and a doubled delta and sigma.
    - CPU check on capacity_v1's folds -96..-92: test/train input std 1.46-2.62 today, 0.88-0.94 with the switch.
    - Default byte-identical: golden equal (atol 0), the same traced graph. Fast suite 3960 passed; `-m stability` 33;
      ruff clean.
    - Found: the window's 60-bar scale overstates near-term variance in volatile windows (a head must learn it; the
      A/B checks); volume levels still shift.
  - **qa-deep PASS** (Opus high, ~243k tokens, ~29 min; `D:/Разобрать/nt/nt_qa/nt107/`):
    - u, the feature, the division and the output rescale were recomputed in QA's own numpy, bit for bit where
      expected;
    - an independent trained switch-on bundle, served from raw bars, matches its reported predictions;
    - the default is unchanged: QA's own golden record and the same traced graph;
    - the validation and composition cases all build or refuse as stated;
    - QA's own CPU scale check matches: test/train std 2.08-2.62 today against 0.88-0.94 with the switch.
    - **Under the switch, `hyper_decoherence_coupling_loss` is mostly satisfied by the u² factor** (Pearson 0.83
      pooled, 0.66 per batch). The A/B's SPEC must read that term with this in mind.
    - P2, older than NT-107: the indicator layer amplifies 1e-6 input noise into jumps of about 100 on two channels
      (NT-369).
  - **Merged** as 00454b4b. The batch's suites on 5d45614d: fast 4036 passed, slow 64 passed plus 30 census tests, ruff clean (`D:/Разобрать/nt/nt_qa/night_1204/`). **CI green on 5d45614d** (run 47237805130): **points (1)-(2) are done.** Point (3), the A/B,
    stays open: it needs NT-329 and a GPU budget.
  - **Point (3), funnel stage 2 started** (2026-12-05 about 10:05; D-072, stages 1-2 need no owner budget): one screen with
    NT-395, `runs/experiments/nt107_nt395_s2/` (see NT-395). NT-329's measurement is done, but its band is withheld
    (D-086), so the arms share today's LR and the screen says so; a stage 3 needs each arm's LR (NT-404 or a 3-value
    sweep per arm).
  - **Point (3), funnel stage 2 done** (2026-12-05, `runs/experiments/nt107_nt395_s2/REPORT.md`, merge c3cab1f1, CI green
    on 44332dfe, run 47504944822; 7 folds
    of the Binance timed layout, 1 seed, 2.41 GPU-h of 2.5; experimenter-maths 576k tokens, about 3 h 9 min): **a lead**,
    not a win (D-084 reading 3).
    - h1 CRPSS +0.0102 [+0.0027, +0.0178] against the +0.010 minimum effect, 6/7 folds (the lead recomputed it from the
      cells at full precision: +0.010228). h0 (+0.0115) and h2 (+0.0121) improve too; the size ranking does not
      (+0.0008); the direction guard holds (+0.0070).
    - The variance head still trails rv_gauss (-0.0046) and HAR (-0.0097) at h1. window_sigma served epoch 1 in 6 of 7
      folds.
    - **No stage 3 yet (lead).** At the measured effect a 5-fold x 3-seed stage 3 confirms with probability 0.029
      (`stage3_power.json`; 0.875 if the true effect is +0.020), and it would spend the last 5 never-scored blocks of the
      Binance file. First each arm's own LR (NT-408); then one stage-3 SPEC with NT-395 (shared control cells, Holm),
      whose GPU estimate (about 4-5 GPU-h, an estimate) goes to the owner.
    - The scale shift window_sigma was built for is small on this layout (E[r^2]/E[v] 0.71-1.80 by fold, against 2.2-4.2
      on the long file's folds), so 2022-2025 Binance (question B) is where its motivation is.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/data/scaling.py, src/neural_trade/data/processor.py, src/neural_trade/models/gru_attention.py (a sigma input), src/neural_trade/training/trainer.py, tests/
- **depends on:** NT-041 (units), NT-032
- **why:** B_model_indicators.md 5.2 and 7 item 14: inputs are dollars / one scale per block, so a 16.0 -> 14.1 bps volatility reads as $105.6 -> $148.4 a year later; the variance head must learn the price level.
- **acceptance:** (1) An input-normalisation switch: each window divided by its own realised sigma, sigma fed as a separate feature; the target stays in dollars (D-022) and is rescaled at the output (test: served predictions in dollars match the old path's units). (2) Default unchanged (golden run). (3) An A/B through NT-032 on CRPSS and direction.
- **source:** docs/research/2026-09-30-math-report/ (A_losses.md, B_model_indicators.md); presentations/4_math_report.html; D-045
- **note (lead, 2026-11-27, acc_recheck_v1):** verified evidence for this item: the inputs and targets are dollars over one train-fit scale; on capacity_v1's judgement folds the test/train std ratio is 1.52-2.64 (bps 1.13-1.86); it is the main cause of the variance head's out-of-sample under-dispersion (test E[r^2]/E[v] 2.2-4.2; matching the scale, a diagnostic oracle, gives about 1.3) and about 36% of the h1 BCE excess over ln 2 (REPORT C1, cpu_recheck/verify-dollar-scale/). A fixed rolling training block (FOLD_LAYOUT timed) reduces but does not remove the shift.

### NT-108

**Stochastic-layer reset seeds derived from model.submodules position: any new tf.Module attribute silently changes screen-mode numbers**

- **status:** done (2026-10-01): af1cbce, QA (Sonnet) PASS, merged 4bbbf1b: seeds from a sha256 of the layer name (tests/test_reset.py); the old formula's shift pinned in test_screen.py; default path golden bit-for-bit.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/reset.py, tests/
- **depends on:** none
- **why:** found by the NT-037 implementer (2026-09-30): `reset_stateful_rngs` derives each stochastic layer's seed from its position in `model.submodules`; adding tf.keras Metric counters to CustomTrainModel (a Metric is a tf.Module) shifted every later layer's seed and changed SEEDED_STOCHASTIC_LAYERS screen numbers (caught by tests/test_screen.py, e.g. lambda_t_perp 1.29 vs 0.89). NT-037 at 541dee0 did not avoid it after all: its 18 contrib_* Mean metrics still shift the positions (QA: model.submodules 168 -> 186 entries); NT-037's repair round 1 must keep the positions unchanged. The mechanism stays fragile to any future Metric, Layer or nested Model attribute.
- **acceptance:** (1) Seeds derive from a stable identity (the layer's name or path), not its enumeration position (test: adding an unrelated tf.Module attribute to the model leaves every stochastic layer's derived seed unchanged). (2) A golden screen record made before the change is reproduced or the difference is documented and a new record committed (the derived seeds change once). (3) Fast and slow suites, ruff.
- **source:** NT-037 implementer report (nt-037 541dee0)

### NT-109

**Shrink the six slowest fast-suite tests (28-55 s default-config trainings)**

- **status:** done (2026-10-01): af1cbce, QA PASS, merged 4bbbf1b: the shrunk tests run in 4-8 s (base 48-148 s on QA's machine), assertions unchanged; two full-default tests marked slow; fast suite -n 8: 71 s (implementer), 113-129 s (QA), 280 s on the merged tree under load.
- **priority / type / role:** P2 / performance / implementer
- **area:** tests/test_served_epoch.py, tests/registries/test_contracts.py, tests/test_train_smoke.py, tests/conftest.py
- **depends on:** none
- **why:** D-048: with `-n 8` the fast suite takes 3 min 26 s and is bound by six tests that train the default config (OHLCV, 14 families since D-047) for 28-55 s each (test_served_epoch 55 s, test_training_and_reporting_query_all_ten_registries 49 s, three test_train_smoke tests 43-48 s, test_training_diagnostics_are_subsampled 29 s; `--durations` of 2026-10-01).
- **acceptance:** (1) Each of the six keeps what it asserts, on a smaller config (fewer windows or families, a short lookback, fewer steps) or a shared session fixture, and runs in under 10 s on CPU (report before/after). (2) At least one test still trains the full default config, marked slow. (3) The fast suite with `-n 8` runs in under 2 minutes on an idle machine (report). (4) Fast suite, ruff, TESTING_DOCUMENTATION.
- **source:** D-048

### NT-110

**One DIRECTION_SKIP share helper, defined as a true decomposition (cov(skip, logit) / var(logit))**

- **status:** done (2026-10-01): folded into NT-104 repair 1 (e15e4f6), QA PASS: one helper (models/direction_diagnostics.py::direction_logit_decomposition), report label 'covariance share', hand recomputation matches to 6 decimals for gru_attention, gru_small, linear_indicators; a scored gru_small run prints it.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/evaluation/report.py (direction_skip_share), src/neural_trade/models/direction_diagnostics.py (NT-104's direction_skip_variance_share), tests/
- **depends on:** NT-104 merged
- **why:** QA of NT-037 (18b3479): var(skip)/var(skip + tower) is not bounded by 1 and read 2.0 / 5.95 / 3.53 on a real default run because the skip and tower logits are anti-correlated (corr -0.76 / -0.92 / -0.91), yet the report calls it a share. NT-104 added a second helper with the same definition.
- **acceptance:** (1) One helper, used by the report and by NT-104's diagnostics, returning per horizon cov(skip, logit)/var(logit) (skip and tower shares sum to 1) plus the correlation of skip and tower; (2) the report labels it as such; (3) tests against a numpy computation on OHLCV; (4) fast suite, ruff.
- **source:** QA of NT-037; NT-104 implementer report

### NT-111

**Loss-weight calibration fails loudly in gradient mode; a steadier slow-test tolerance**

- **status:** done (2026-10-01): records calib_failed / calib_mode / calib_error (gradient mode always; value mode behind CALIB_FAIL_LOUD, default off) in meta.json and status.json; the scorer raises ScoringError so the engine marks the run failed (QA's own engine-level OOM injection: result.json failed). Slow test: all 3 batches, 12 verification samples, tolerance 0.9 from a 10-seed measurement (max 0.770); QA: an unequalised weighting gives spread 3.08, still rejected. Golden equal (455/455). QA PASS on d846e1c (fast 1222, ruff clean); merged 02b4c14; integration run on the merged head: fast 1847 passed + 1 failure under machine load (tests/test_experiment_engine.py::test_an_interrupted_cell_is_kept_indexed_incomplete_and_trained_again: uses FakeTrainer, not NT-111's code; passes alone and 3/3 under -n 8), ruff clean, slow 28 passed + the known NT-074 failure. The implementer's push of nt-111 was refused by the permission classifier; the commit reached origin through the remediation/plan merge. Follow-up: NT-112.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/lambda_calibration.py, tests/test_calib_gradient_mode.py
- **depends on:** NT-101 (merged)
- **why:** re-QA of NT-101 (2026-10-01): an error inside calibrate_loss_weights (QA saw a CPU OOM in the backward pass on the default model, shape [256,57,60,60], on a loaded machine) is caught and the configured lambdas are restored with only a warning, so a run can silently train with uncalibrated weights; the slow test's 0.5 relative-spread tolerance on 3 fresh batches sits at the measured noise (0.58 on 12 fresh real batches).
- **acceptance:** (1) When CALIB_MODE is gradient (and, behind a switch, value), a failed calibration raises (or records `calib_failed: true` with the error in meta.json and status.json, and the scorer marks the run failed); test with an injected error. (2) The slow test's tolerance is derived from the measured per-batch noise (or uses more batches) so it does not flake; 10 repeated runs with different seeds pass. (3) Fast suite, ruff.
- **source:** NT-101 re-QA report (D:/nt_qa/nt101r_check.log, nt101r_noise.log)

### NT-112

**The screen layout surfaces a failed loss-weight calibration**

- **status:** done (2026-10-06, lead-verified per D-060, no QA agent): merged 26d8819; fast suite on the merged tree 1924 passed (3:00), ruff clean, config reference current. The nt-112/nt-113 QA worktrees of 2026-10-01 never produced a verdict.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/screen.py, tests/test_screen.py
- **depends on:** NT-111 (merged)
- **why:** QA of NT-111 (2026-10-01): screen.py:974 and :1105 call calibrate_loss_weights and discard the return value, so a screen trial whose calibration fails trains and scores with restored, uncalibrated lambdas and no record, even in gradient mode or with CALIB_FAIL_LOUD; D-048 made the screen layout the first venue for maths and stability checks.
- **acceptance:** (1) A screen trial whose calibration returns calib_failed is recorded as failed (or carries calib_failed with the error in its JSONL row and is excluded from rankings), test by injection. (2) Default screen numbers unchanged (a trial with a successful calibration gives the same row). (3) A direct unit test that _term_multiplier(key, cfg, model) uses model.lambda_* when a model is given: since NT-074's stream change the total_share sum check in tests/test_screen.py (~588) no longer detects NT-088's cfg-lambdas bug (bug-A sums 0.84-1.11 on seeds 0-4; QA of NT-074). (4) Fast suite, ruff.
- **source:** QA of NT-111 (d846e1c)

### NT-113

**No silent annualisation defaults: minutes_per_year and fit_and_backtest's bar_minutes**

- **status:** done (2026-10-06, lead-verified per D-060, no QA agent): merged 9ffc1d5; fast suite on the merged tree 1924 passed (3:00), ruff clean, config reference current. The nt-112/nt-113 QA worktrees of 2026-10-01 never produced a verdict.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py, src/neural_trade/strategy/params.py, src/neural_trade/experiments/scorer.py, scripts/presentation/extract.py, scripts/presentation/extract_candidate.py, configs/candidates/save_candidates.py, tests/
- **depends on:** NT-040 (merged)
- **why:** QA of NT-040 (09bdbc3): BacktestConfig.minutes_per_year is still accepted by build_backtest_config (CLI --params, explorer costs) but ignored since NT-040 (a silent change; no stored run or config ever set it: 90/90 stored values are 525,600), and scorer.py:144 prints it as the annualisation basis; fit_and_backtest(bar_minutes=1.0) has a silent 1-minute default that the presentation extractors, save_candidates.py and several runs/experiments scripts rely on (correct today on 1-minute runs, sqrt(k) too high on a k-minute run).
- **acceptance:** (1) minutes_per_year is refused with a clear error naming periods_per_year and the calendar (or removed with D-029 evidence; its asdict key in stored backtest.json files stays readable). (2) fit_and_backtest has no bar_minutes default: every caller passes it, the live ones from the run's stored bar_minutes (load_block); test. (3) The CLI and explorer tests assert the Sharpe identity, not only bar_minutes == 5. (4) 1-minute outputs byte-identical (the QA's before/after rescore of runs/scenarios/reference_default, sha256 fc1bad3f...66b6); fast suite, ruff.
- **source:** QA of NT-040 (D:/nt_qa/nt040/)

### NT-114

**A deterministic GRU path for comparison studies (DETERMINISTIC_GRU)**

- **status:** done (2026-10-06): (4) GPU part by the experimenter (Sonnet medium, 0.2 GPU-hours), runs/experiments/nt114_gpu_check/REPORT.md, merged: 3 separate processes at f9b60eb, seed 777, deterministic mode + DETERMINISTIC_GRU: val_loss bit-equal at every epoch (8.898392677307129, 8.846050262451172, 8.74549388885498); GPU step about 1.5x the cuDNN path (0.3171 median vs 0.2106, one reference run). QA (Opus medium) PASS: float-hex recomputation, configs and shas checked, timings recomputed; two REPORT wording errors corrected. History: in-progress (2026-10-06): code merged (nt-114 b37e337); QA (Opus) PASS on 928d6a1 for (1)-(3) and (5): every recurrent layer (gru_attention, gru_small) follows the switch, golden 455/455 equal against a record on 7a20a4d, 9 tests, fast 1916 (+ the one stale test fixed by NT-117), stability 11. CPU part of (4): the reported 1.04-1.12 was load noise; QA's quiet rerun gives 0.94-0.98, claim withdrawn in the REPORT and the config text. Open: the experimenter's GPU check (3 separate-process runs, seed 777, deterministic mode + DETERMINISTIC_GRU, bit-equal val_loss per epoch, GPU sec_per_step); NT-074 closes with it. Earlier: implementer
- **priority / type / role:** P1 / feature / implementer, then experimenter
- **area:** src/neural_trade/core/config.py, src/neural_trade/models/gru_attention.py, src/neural_trade/models/gru_small.py (and any other recurrent builder), src/neural_trade/training/trainer.py (only if a hook is needed), tests/
- **depends on:** NT-074 (GPU check)
- **why:** NT-074's GPU check: the cuDNN-fused GRU kernel is the only source of same-seed GPU divergence in the deterministic mode; unroll=True gives bit-equal runs across processes. D-025's deterministic mode for comparison studies needs it.
- **acceptance:** (1) Config DETERMINISTIC_GRU (default False): every recurrent layer built off cuDNN with the same maths and weights layout (test). (2) Default unchanged (golden run; legacy bundles load). (3) Switch on vs off with identical weights: the same forward outputs within float tolerance (test). (4) CPU step time off vs on reported; then the experimenter: 3 separate-process GPU runs, seed 777, deterministic mode + DETERMINISTIC_GRU, 3 epochs, bit-equal val_loss per epoch, and the GPU sec_per_step cost (D-018: an opt-in path, reported, not gated). (5) Fast suite, stability, ruff.
- **source:** runs/experiments/nt074_gpu_check/REPORT.md

### NT-115

**Strategies: raw heads for coherence, served delta for size**

- **status:** done (2026-10-06): QA (Opus) PASS on 7a20a4d for (1)-(3) (tests/test_signal_raw_coherence.py 5 passed); acceptance (4) moved to NT-119 by the lead (D-058), together with the Predictor-path gap. History: was done (2026-10-04): QA PASS on 91fa363 (fast suite 1163 passed, ruff clean). Acceptance (4) is the hand-built frame, N=8: before, enhanced 8, liberal 8, INCOH 0; after the first 4 bars break the raw magnitude order and the served h1 is unchanged, enhanced 8, liberal 8, INCOH 4. Notebooks 01-04 executed on run `20261003T225052Z-91fa363-11993eec` (served epoch 8). check.py: 29 figures, 0 errors, 0 empty panels. The coherence panels name the raw heads; a served delta of 0 does not decide those flags. On that run enhanced_multi_horizon takes no trades, because the served h1 beta is 0. sec_per_step 0.1724 is a record, not a gate. **Reopened 2026-10-06 (lead):** the QA claim above has no recorded evidence and ran on a tree without the 59 remediation/plan commits of 2026-10-01; QA re-runs on the merged head (D-058). Open: acceptance (4) on the reference run, not the hand-built frame (NT-119).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/strategy/signals.py, src/neural_trade/strategy/strategies.py, tests/
- **depends on:** NT-007 (D-051)
- **why:** D-051. `magnitude_coherent` and `direction_aligned` were computed on the served delta, so they mostly reflected the beta ratio. The owner moved those two checks to the raw heads. Take-profit sizing stays on the served delta. The enhanced_multi_horizon `d1 > 0` entry rule was not part of the choice and stays on the served delta, so a zero beta still blocks that entry.
- **acceptance:** (1) `magnitude_coherent` and `direction_aligned` are computed on the raw heads (test). (2) Take-profit sizing for enhanced_multi_horizon and liberal stays on the served delta (test). (3) The `d1 > 0` entry rule stays on the served delta (test: beta 0 still produces no entry from that rule). (4) Before/after trade and INCOH counts on the reference run. (5) Fast suite, ruff.
- **source:** D-051; NT-007

### NT-116

**Measure Predictor.predict latency on the GPU**

- **status:** todo
- **priority / type / role:** P3 / research / experimenter
- **area:** a short measured note under runs/; src/neural_trade/prediction/ (read only)
- **depends on:** none
- **why:** D-055. Asked 2026-09-29: one single window and one batch, a few GPU-minutes. Inference speed is not a yardstick (D-018). Filed because the owner said to file it, not to run it ahead of P1 work.
- **acceptance:** (1) One single-window latency and one batched latency of `Predictor.predict` on the GPU, with the batch size, the commit, and the device recorded. (2) GPU time within a few minutes. (3) No default change.
- **source:** D-055; docs/STATUS.md question of 2026-09-29

### NT-117

**Shipped defaults: LAMBDA_SOFT_ECE 0 and LAMBDA_VOL 0**

- **status:** done (2026-10-06): re-QA (Opus) PASS on 9aad6c5: 10 calibration tests incl. slow, golden 455/455 equal (fixture re-recorded, equals an independent record on 7a20a4d), fast 1908, slow 31, stability 11, ruff clean; logs D:/nt/nt_qa/nt117r_*_9aad6c5.log. Gap kept in NT-118: no test pins the shipped calibration behaviour (vol 0 -> 0.1, ece 0 stays 0). History: QA (Opus) of the merge 7a20a4d: NT-117 FAIL: fast 1907 passed + 1 failed, slow 30 + 1 failed, both tests/test_calib_gradient_mode.py (NT-101 tests assumed soft ECE and vol active by default; pass on 9b215dd); stability 11, ruff clean; golden 455/455 equal against 9b215dd with both defaults forced. Lead repair 2026-10-06: the two tests set LAMBDA_SOFT_ECE (and the slow one LAMBDA_VOL) to 1.0, file 10 passed; golden_nt117.npz re-recorded on the merged head (455 arrays, equal to QA's record). Re-QA pending. Earlier record: was done (2026-10-04): QA PASS on 91fa363 (fast suite 1163 passed, ruff clean). Both defaults are 0 in config.py, configs/default.yaml, and docs/guide/config-reference.md. The golden note is tests/fixtures/golden_nt117.md (39 arrays equal, 272 differ). Configured LAMBDA_VOL 0 is lifted to the calibration floor 0.1, and LAMBDA_SOFT_ECE 0 stays 0. The notebook run `20261003T225052Z-91fa363-11993eec` (served epoch 8) records the same pair at epoch 0: lambda_vol 0.1, lambda_soft_ece 0.0. check.py: 29 figures, 0 errors, 0 empty panels. sec_per_step 0.1724 is a record, not a gate. Does not start NT-100. **Reopened 2026-10-06 (lead):** the QA claim above has no recorded evidence and ran on a tree without the 59 remediation/plan commits of 2026-10-01; QA re-runs on the merged head (D-058). The config text '0 = off' is wrong for LAMBDA_VOL: 0 means the calibration floor 0.1 (D-058); the golden record is re-made on the merged head (311 arrays here vs 455).
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/core/config.py, configs/default.yaml, docs/guide/config-reference.md, the golden-run record, tests that pin the two defaults
- **depends on:** NT-099 (D-057)
- **why:** D-057. Both `loss_prune_v1` non-inferiority checks and both guard-rails passed. The SPEC says the shipped defaults become `LAMBDA_SOFT_ECE: 0` and `LAMBDA_VOL: 0`, and that the study itself does not edit them.
- **acceptance:** (1) Both defaults are 0 in `core/config.py` and `configs/default.yaml`, and `docs/guide/config-reference.md` matches. (2) A test pins both. (3) The golden run is re-recorded, or the difference from the previous record is documented and a new record is committed. (4) Fast suite, ruff. (5) Does not start NT-100 and does not change any other default.
- **source:** D-057; runs/experiments/loss_prune_v1/SPEC.md; runs/experiments/loss_prune_v1/REPORT.md

### NT-118

**Calibration keeps a configured LAMBDA_VOL of 0 at 0; then an A/B of 0 against the 0.1 floor**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-06): (1), (2), (4) done: nt-118 2bb9f8d (implementer, Sonnet medium), merged as ba3f2dd; QA (Opus medium) PASS on 2bb9f8d: golden_nt117 455/455 equal (QA's own run); the 13 calibrated lambdas identical to the last digit against the base 96e761a in value AND gradient mode; switch off gives lambda_vol 0.0 in metrics.jsonl and vol unmeasured in gradient mode; damping-0 defaults all 0.1 (= the floor), so no default moves; tests/test_calib_zero_weights.py (11), stability 11, ruff clean; mutations (clamp back for damping 0; switch default flipped) caught. Open: (3), the experimenter A/B of CALIB_VOL_ZERO_TO_FLOOR=false (vol 0) against the default (0.1 floor). Follow-ups: NT-162.
- **note (2026-10-06, PR #15 review sweep, re-checked on f9b60eb):** Widened by the sweep's CPU-05: `rescale_weight` (training/lambda_calibration.py:111-122) clips every measured weight, also those with damping 0 that config.py:299, :311 document as 'not rescaled'. Add to (1): with calibrate on, LAMBDA_HD 0.03, LAMBDA_T_PERP 0.02, LAMBDA_CASIMIR 25 and LAMBDA_EXTENDED_TREND 0.05 come out unchanged; LAMBDA_EXTENDED_TREND 0 stays 0; damping > 0 weights still respect [CALIB_LAMBDA_MIN, CALIB_LAMBDA_MAX] and a binding clip logs a WARNING; the golden diff is confined to the affected weights.
- **priority / type / role:** P2 / bug / implementer, then experimenter
- **area:** src/neural_trade/training/lambda_calibration.py, src/neural_trade/core/config.py, configs/default.yaml, tests/
- **depends on:** NT-117 (merged)
- **why:** QA audit of nt-099 (2026-10-06): lambda_calibration.py rescales vol with no active gate (unlike crps, ece and the physics terms), and `rescale_weight` clips a 0 weight up to CALIB_LAMBDA_MIN 0.1. Every `ece0_vol0` cell of loss_prune_v1 shows `lambda_vol` 0.1 in metrics.jsonl (control 1.44-1.60), so NT-099 tested the 0.1 floor, not vol off. With calibration off (screen, ablation, `calibrate: false`, a value-mode failure under NT-111) the same default gives a true 0, which nothing has tested. NT-101's docstring says 0-weight terms are skipped; vol is not, in either mode.
- **acceptance:** (1) A vol_active gate like ece_active: a configured LAMBDA_VOL of 0 stays 0 through value and gradient calibration (test both modes). (2) The default path does not change silently: either the default becomes an explicit setting that reproduces the 0.1 floor under calibration, or the change waits for (3); golden run documented. (3) A pre-registered A/B (experimenter, <= 3 GPU-hours, >= 5 judgement folds, D-046): vol 0 against the 0.1 floor, non-inferiority on h1 CRPSS as in loss_prune_v1. (4) Fast suite, stability, ruff.
- **source:** QA audit of nt-099 (2026-10-06); D-058

### NT-119

**The Predictor path carries the raw heads to SignalFrame; NT-115 (4) on the reference run**

- **status:** done (2026-10-06): nt-119 3872722 (implementer, Sonnet medium), merged into remediation/plan; QA (Sonnet medium) PASS on 3872722: (1) serving/predictor.py:43/:60/:137 raw pre-shrink heads on the frame, tests/test_predictor_raw_heads.py; (2) warning + fallback at strategy/signals.py:203; (3) runs/experiments/nt119_predictor_raw/result.json on 20261003T225052Z-91fa363-11993eec (all betas 0), recomputed identical by QA: magnitude-coherent 43441 -> 27923, direction-aligned 4616 -> 11809, liberal trades 660 -> 1095, calibrated_quantile 885 -> 885, enhanced_multi_horizon 0 -> 0, INCOH 0 -> 0 (vacuous: no trades at beta 0; NT-159); (4) fast 1928 passed, ruff clean; mutation (frame without delta_raw) caught by 2 tests. Slow suite with the merge batch (D-059).
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/prediction/ (Predictor.to_prediction_frame), src/neural_trade/strategy/signals.py, tests/
- **depends on:** NT-115 (merged)
- **why:** QA audit of nt-099 (2026-10-06): `Predictor.to_prediction_frame`, used by `cli backtest` and serving, has no `delta_raw` column, and `SignalFrame.build` silently falls back to the served delta, so D-051 does not hold on that path. NT-115's acceptance (4) was met on a hand-built 8-bar frame, not on the reference run.
- **acceptance:** (1) The prediction frame carries the raw heads; coherence flags on the cli backtest path use them (test). (2) A missing raw column is an error or a logged warning, not a silent fallback (test). (3) Before/after trade and INCOH counts on the reference run. (4) Fast suite, ruff.
- **source:** QA audit of nt-099 (2026-10-06); D-051

### NT-120

**NT-060 kit: seed today's layer for the bitwise check; repeat the 1.10x gate with a stable denominator**

- **status:** done (2026-10-07): nt-120 a04cbe7 (implementer Sonnet), merged as 76e6563; lead-verified (D-060: P3, scripts and tests only, no numbers of the product change): scripts/bench/window_free.py seeds today's Dense layer (GlorotUniform(seed)) so `check_bitwise` passes on CPU (fails with the seed reverted: assert False is True); `common.stable_ratio_gate` (warm-up dropped, A/B interleaved, >= 20 repeats else ValueError, median and IQR of both arms, a statistic definition string) gates the A2 layer's forward+backward at 1.10x today's layer's; synthetic timings with the recorded 3.4-30.8 ms denominator noise: ratio 1.05 PASS in 20 of 20 seeds, 1.20 FAIL in 20 of 20; fast 2316 passed (-n 4), ruff clean. Caveat: the 20-of-20 result assumes outlier-type noise; the GPU IQR (13-19 ms in the old record) may exceed the model: NT-060's GPU rerun (experimenter, `--device gpu`, reps >= 20, quote g_a2.ratio.*.statistic, both IQRs and g_a2.bitwise; two runs must agree on PASS/FAIL) decides.
- **priority / type / role:** P3 / bug / implementer, then experimenter
- **area:** scripts/ (the window-free benchmark kit), runs/experiments/ (the NT-060 record)
- **depends on:** NT-060
- **why:** QA audit of nt-099 (2026-10-06): the kit's bitwise check on today's layer fails because its Dense layer is not seeded (a kit defect, not a determinism result); the 1.10x gate is FAIL on run B (1.128) and PASS on run A (1.072) with a denominator spread of 3.4-30.8 ms, so the gate call is noise-dominated. The kit code (d1f6fa9) was written by the session that ran the experiment, outside the implementer role.
- **acceptance:** (1) Today's layer seeded; the bitwise check passes on CPU (test). (2) The gate uses a stable statistic (median of >= 20 repeats, warm-up excluded) and is repeated on the GPU; both runs agree on PASS or FAIL. (3) Fast suite, ruff.
- **source:** QA audit of nt-099 (2026-10-06)

### NT-121

**Measure the fast suite's slowest tests on an idle machine; shrink or mark slow any test over 15 s**

- **status:** todo
- **priority / type / role:** P3 / performance / implementer
- **area:** tests/ (the slowest files), pyproject.toml markers only if needed
- **depends on:** none
- **why:** D-060 (2026-10-06): the owner asked that tests not slow development. The fast suite takes about 3 min
  at `-n 8` (1924 tests on 9b9999d); NT-109 shrank six tests on 2026-10-01 but no `--durations` profile exists
  since 14 indicator families became the default.
- **acceptance:** (1) `--durations=30` of the fast suite on an idle machine, reported. (2) Each test over 15 s
  keeps its assertions on a smaller config, or is marked slow with a fast twin (report before/after). (3) Fast
  suite wall-clock at `-n 8` reported before and after. (4) Fast suite, ruff, TESTING_DOCUMENTATION.
- **source:** D-060; owner 2026-10-06

### NT-122

**golden_run verify fails when a value turns NaN or an inf changes**

- **status:** done (2026-10-06): nt-122 a0dfa01 (implementer, Sonnet medium), merged as e2c2b4a; QA (Opus medium) PASS on a0dfa01: 21 tests (tests/test_golden_run.py), QA's own edge cases (0-d, float32 vs 64, -0.0, int/bool, 1.7e308 overflow), the old version reproduced wrongly passing 7 NaN/inf cases, mutation (one-sided NaN equal) caught by 6 tests, real verify vs golden_nt117 455/455 and exit 0. P3 left (complex arrays cast to float64; the TF assertion is weak under xdist): not filed, no recorded dtype reaches them.
- **priority / type / role:** P1 / bug / implementer
- **area:** scripts/golden_run.py, tests/test_golden_run.py (new)
- **depends on:** none
- **why:** scripts/golden_run.py:95-101 (`both_nan`, `nanmax`) and :110 (`ok`) pass a refactor that makes a number non-finite; NT-041, NT-042, NT-049, NT-054, NT-030, NT-033 and NT-006 rely on verify.
- **acceptance:** (1) With `run()` monkeypatched, verify exits 1 for: NaN on one side only, a whole array NaN, a recorded NaN that becomes finite, +inf to finite, +inf to -inf, a shape change, a missing key. (2) Exits 0 for identical arrays (NaN at the same positions included), an extra key, a change within atol/rtol. (3) Per-key and by-prefix lines agree with `golden_equal`. (4) No TF import, under 5 s; fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-01

### NT-123

**assert_no_lookahead catches one-bar peeks in decide, exit_signal and the TP/SL level**

- **status:** done (2026-10-06): nt-123 f1f100a/4517ac6 (implementer, Sonnet medium), merged; QA (Opus medium) PASS on 4517ac6: the three one-bar peeks caught under default probes (97-100/100 over 100 seeds), both parts of the change needed (mutations), 72 before/after results over 12 strategies x 3 blocks x 2 cost configs with 0 differing fields, no false positives, test 0.74 s, README matches the code; fast 1979 passed, ruff clean. Follow-up: NT-170 (a sparse peek among many orders is missed).
- **priority / type / role:** P1 / test-gap / implementer
- **area:** src/neural_trade/strategy/backtest.py, tests/test_backtest.py, README.md
- **depends on:** none
- **why:** strategy/backtest.py:598-625 probes 3 bars by default (:610); the trade-mode decision dict (:268-270) has no tp/sl/max_hold and the exit_signal result (:264) is not recorded; tests/test_backtest.py:141 uses probes=(120,250,380) and its Peek test looks 5 bars ahead; README.md:192 overclaims. NT-033's TA rules rely on this guard.
- **acceptance:** (1) Three strategies that read bar t+1 (in `decide`, in `exit_signal`, in the TP level) each raise 'look-ahead' under the default probes (test). (2) `test_no_lookahead_all_strategies` uses the default probes and runs in <= 30 s. (3) The public `decisions` dicts are unchanged. (4) README states what is compared. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-03

### NT-124

**Temperature scaling reaches the NLL minimum (bounded scalar search)**

- **status:** done (2026-10-08): merged as 174b628 (nt-124; implementer Sonnet, repair 1 Sonnet, repair 2 Opus; QA Opus FAIL on d50505f, Opus FAIL on 8ef27b9 (a text column made the calibration table object dtype: a slow test failed and the notebook table lost its rounding), qa-deep PASS on 186839d). Delivered: a bounded scalar search on log T in [0.01, 1000] (NLL(fit) within 3.4e-14 of a 20,001-point log-grid on 36 blocks; sd 0.1 / T* 0.33 gives T 0.306-0.368 against the old 0.888; SHARPEN=3 within 1.24%); a fit at ANY bound is flagged `direction_signal: none` (D-066 literal; NT-203 asks the owner about the lower bound) in pipeline_meta.json, the report, the settings table, PredictionFrame.meta (from_result, the served path, npz; format version unchanged, old npz loads); SignalFrame.build sets a flagged horizon's P(up) to 0.5 and its weight to 0 when calibrated P(up) is used, so calibrated_quantile, enhanced_multi_horizon, liberal and threshold_spike stay flat; the notebook 04 explorer shows the state (n/a calibrated ECE, caption, subtitle). Golden re-recorded (tests/fixtures/golden_nt124.npz, own commit 1ebb927): only temperature/* and calibrated/direction_prob/* differ, 6 of 461 arrays; h0 T 1.543 -> 1.645, h1 4.139 -> 1000 (upper bound), h2 2.644 -> 4.309. Reference run 20261003T225052Z-91fa363-11993eec test block, trades calibrated_quantile / enhanced_multi_horizon / liberal / threshold_spike: old stored T 144/0/145/0; new fit (all three horizons at T = 1000) ungated 143/0/0/0; gated 0/0/0/0 (recomputed by QA). Merged head: fast 2453 passed + 1 skipped (-n 4), slow 41 passed (-n 4, batch with NT-191 and NT-197), ruff clean; notebook 04 executed and looked at (883606c); notebook 01 still shows the old text until the GPU run. Follow-ups: NT-202, NT-203 (owner), NT-204, NT-205.
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/calibration/temperature_scaling.py, calibration/pipeline.py, tests/test_calibration.py, scripts/golden_run.py
- **depends on:** NT-122
- **why:** calibration/temperature_scaling.py:62-106: 500 steps x lr 0.05, no bound, no convergence check; on weak heads the fit stops far from the minimum and pipeline.py:462 prints 'well-calibrated (T ~ 1)'. The calibrated P(up) feeds evaluation and every strategy.
- **acceptance:** (1) Synthetic blocks (logit sd {0.1, 1, 3} x T* {0.33, 0.5, 2, 5}): NLL(fit) <= min over a dense log-grid on [1e-2, 1e3] + 1e-9. (2) sd 0.1, T* 0.33, n 20k gives T < 0.45. (3) T is bounded; a fit at a bound is flagged, never labelled well-calibrated. (4) The SHARPEN=3 fixture recovers T within 5%. (5) The golden run records temperature/{h} and the calibrated P(up), re-recorded in its own numbers-change commit. (6) Fast suite, ruff. (7) (D-066) When the fit ends at a bound (no interior minimum), `pipeline_meta.json` records `direction_signal: none` per horizon, the report and the figures say 'no usable direction signal' (never 'well-calibrated'), and a strategy that needs P(up) (calibrated_quantile and the others that read it) refuses or stays flat for that horizon, with a test on the reference-like fixture (h1 at the upper bound); a golden change is recorded in its own commit; the strategies' behaviour with a normal fit is unchanged (golden equality). Role for QA: Opus medium, a number and a trading default change.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-04

### NT-125

**The learned-period ceiling follows LOOKBACK on every override path; default.yaml stops pinning 60**

- **status:** done (2026-10-06): nt-125 46ff086/aae39f3 (implementer, Sonnet medium) + repair de4e8f0, merged as 9557745. QA (Opus medium) PASS on all 6 criteria (every override path, golden 455/455 at LOOKBACK 60, 6 mutations caught) and found a P2 regression, fixed in the repair: config_identity treats a stored ceiling equal to LOOKBACK as unset (loss_prune_v1 matches 6 of 18 stored dirs again; spec_hash/settings_hash of all 10 scenarios equal; lead reviewed the diff). Caveat for NT-085: the micro_lookback H4 cells (LOOKBACK 240) ran with a ceiling of 60; re-running them now gives 240. Other scenarios already matched 0 stored cells before NT-125 (reference_default, micro_l2, micro_horizons, long_360d_stab, ...): cause not investigated, see NT-172.
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/core/config.py, configs/default.yaml, training/custom_model.py, models/layers/learnable_indicators.py, tests/test_config.py
- **depends on:** none
- **why:** core/config.py:730-732 derives MOMENTUM_CLIP_MAX once in `__post_init__`; `override`/`copy` (:882-899) never re-derive it, and configs/default.yaml:84 pins 60. The micro_lookback H4 cells ran LOOKBACK 240 with a ceiling of 60 (runs/scenarios/micro_lookback/20260929T130027Z-f5aee70-79715274-h_15m_L240__f-2__s0/config.yaml:5, :87; micro_lookback_h4b likewise).
- **acceptance:** (1) `Config().override(LOOKBACK=120)`, `.copy(LOOKBACK=120)`, `Config.from_yaml('configs/default.yaml').override(LOOKBACK=120)` and `cli._load_config(...)` all give a ceiling of 120; an explicit 20 survives each path (test). (2) The value passed to `clip_learned_periods` equals the resolved ceiling. (3) default.yaml has MOMENTUM_CLIP_MAX null, and a drift test fails on any default.yaml value that differs from Config(). (4) Golden run unchanged at LOOKBACK 60. (5) No new ceiling key (D-032). (6) Fast suite, ruff. The lead notes the H4 impact on NT-085.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-06 + residual of NT-029

### NT-126

**vac_overflow: a reachable target and an autodiff gradient whose sign matches finite differences**

- **status:** todo Note 2026-12-03 (NT-326 and its qa-deep): in the `training=False` forward that the census and NT-037's probe use, vac_overflow is exactly 0 (tanh^2 below E_max), so the probe cannot see it. In the `training=True` forward of `train_step` (vacuum noise on) it is live: value 0.063-0.073, gradient trunk 0.22-0.33, indicator 0.03-0.48 (`D:/Разобрать/nt/nt_qa/nt326/vac_overflow.py`). It is not a dead term.
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/losses/functions.py, models/layers/vacuum_saturation_noise.py, models/gru_attention.py, tests/
- **depends on:** none
- **why:** losses/functions.py:574-612 targets `mean_ov == mean_res`, which the overflow relu (gru_attention.py:218-229) cannot reach; the noise std sits under `stop_gradient` (vacuum_saturation_noise.py:60-70). D-003 keeps the term, so NT-006 must not judge a broken one.
- **acceptance:** (1) For h = tanh(a z), a in {0.3, 1, 2, 4}, the sign of autodiff dL/da equals the finite-difference sign under the same seeds (test). (2) For a residual of 0.5 the term can be pushed below 0.1 (test). (3) The docstring states the reachable range. (4) Golden change recorded under D-003. (5) Fast suite, stability, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-07

### NT-127

**DM cells of the report: a HAC bandwidth that holds up under persistent volatility regimes**

- **status:** todo
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/metrics/statistics.py, evaluation/report.py, visualization/analytics_tables.py, tests/test_eval_metrics.py, tests/test_statistics_module.py
- **depends on:** none
- **why:** metrics/statistics.py:192-223 fix the DM lag at 2h (`DM_LAG_PER_STEP = 2`); under persistent sigma this over-rejects (D-012). evaluation/report.py:54, :93, :884 describe the fixed lag.
- **acceptance:** (1) Seeded test: 400 draws, n 7,236, overlapping 15-bar SV random-walk targets, two independent AR(1) phi 0.995 log-sigma forecasts: CRPS/NLL false rejections <= 0.08. (2) An oracle sigma beats a constant with z >= 1.96 in >= 80% of draws. (3) Markdown and caption name the rule from `meta['noise_tests']`; old reports keep their label. (4) The latest run re-scored, old and new z reported. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-08

### NT-128

**A training-free scoring golden tier (report, backtest, null, temperatures, betas) in CI**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **area:** scripts/golden_run.py, tests/fixtures/, .github/workflows/ci.yml
- **depends on:** NT-122
- **why:** golden_run.py:49-63 records only hist/pred/calib_lambda/period/coverage and always trains; NT-041/042 rewrite evaluation and strategy code the golden run never imports.
- **acceptance:** (1) `--tier scoring` records in under a minute without importing tensorflow: `EvalReport.flat()`, per strategy n_trades (exact), sharpe_net, max_drawdown, total_return, null percentile, and the temperatures, betas and conformal quantiles. (2) Mutating `performance.sharpe` x1.001 or delta_scale x1.01 makes verify exit 1. (3) The training tier also stores `predictions_calibrated` and the temperatures. (4) CI runs the scoring tier. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-02

### NT-129

**Pin the scorer's numbers: performance metrics, backtest engine rules, report variance block**

- **status:** todo
- **priority / type / role:** P2 / test-gap / implementer
- **area:** tests/test_performance.py (new), tests/test_backtest.py, tests/test_eval_metrics.py
- **depends on:** none
- **why:** strategy/performance.py:31-107 has no hand-computed pins; evaluation/report.py:168-189 (`gaussian_nll`, `variance_block`) has no reference-value test. NT-031 ranks on sharpe_net.
- **acceptance:** (1) Hand-computed series pin sharpe (ddof 0; 0 when flat), sortino, max_drawdown, profit_factor, hit_rate, turnover, avg_hold. (2) Short-side stops, gap fills and the null-percentile direction pinned. (3) gaussian_nll, coverage90, width90, sigma_dispersion pinned. (4) A scripted mutant run kills the listed mutants (report). numpy only, under 5 s; ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-09

### NT-130

**Pin the served numbers: calibration pipeline, extended-trend features, purge gap for window_step > 1**

- **status:** todo
- **priority / type / role:** P2 / test-gap / implementer
- **area:** tests/test_calibration.py, tests/test_data_processor.py, tests/ (purge-gap property)
- **depends on:** none
- **why:** tests/test_calibration.py:135 joins two assert_allclose with `and`, so the h2 check never runs; the shrinkage test (:205-216) cannot see a 0.5 clip at pipeline.py:222; the temperature deadband mask (pipeline.py:208-213), small-N conformal, extended-trend features (test_data_processor.py:39 ignores `_ext`) and the purge gap for window_step > 1 (data/splits.py:37) are untested.
- **acceptance:** (1) numpy-only tests fail if the temperature fit ignores the deadband mask, if the beta clip drops to 0.5, or if the conformal (N+1) correction, a one-rank shift or the scale floor change; small-N behaviour documented and tested. (2) test_calibration.py:135 split in two and fails under an h2 x1.3 or k-instead-of-sqrt(k) mutant. (3) Extended-trend values and sign pinned. (4) Property test: no earlier-block label bar is a later-block input bar for window_step in {2, 3} (coordinate with NT-066). (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-31

### NT-131

**A fast TF-free health tier: tf marker from fixtures, TF-free read_metrics, data pin, a TF-free CI job**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **area:** tests/conftest.py, src/neural_trade/telemetry/epoch_logger.py, tests/test_data_integrity.py (new), .github/workflows/ci.yml, docs/RUNBOOK.md
- **depends on:** none
- **why:** tests/conftest.py:34-64 sets the tf marker from module text only; telemetry/epoch_logger.py:23 imports tensorflow at top level though `read_metrics` (:154) does not need it; no CSV integrity test; no TF-free CI job. Lint of tests/ is NT-056.
- **acceptance:** (1) In a TF-free venv `pytest -m "not gpu and not slow and not tf"` has 0 failed, 0 errors. (2) Importing `read_metrics` leaves tensorflow out of sys.modules (test). (3) sha256 pin of binance_btcusdt_1min_ccxt.csv (test). (4) The CI health job is green; RUNBOOK records its time.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-12

### NT-132

**check_coverage fails on a missing gated package and gates every package**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **area:** scripts/check_coverage.py, tests/, tests/test_predictor_round_trip.py
- **depends on:** none
- **why:** scripts/check_coverage.py:16-19 (GATES) and :41-46 loop only over packages found in the report; indicators/, metrics/, experiments/ and serving/ are ungated. tests/test_predictor_round_trip.py:74-75 checks only `lo < hi`.
- **acceptance:** (1) A report with no losses/ files exits 1 and names it. (2) A package in neither GATES nor an explicit UNGATED list exits 1. (3) A gated package below its gate exits 1. (4) Gates for serving, indicators, metrics, experiments; the CI coverage step passes. (5) The round-trip test asserts the served intervals equal `result.predictions_calibrated['intervals']`.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-13, CPU-14

### NT-133

**Plugins load in the shared startup of training and serving**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/trainer.py, training/artifacts.py, serving/predictor.py, cli.py, notebook/session.py, tests/test_cli.py
- **depends on:** none
- **why:** `load_all` with PLUGINS_DIR runs only in cli.py:94 (cmd_train) and experiments/runner.py:161-165; never in serving/predictor.py:91, cmd_predict, cmd_backtest, `train_and_evaluate` or the notebook session.
- **acceptance:** (1) A tmp plugin preprocessor named in a bundle's config lets `neural-trade predict` run in a subprocess. (2) A fresh process with `Config(PLUGINS_DIR=tmp, PREPROCESSORS=[..., plugin])` preprocesses without an explicit `load_all`. (3) A missing PLUGINS_DIR fails naming it. (4) A relative PLUGINS_DIR is resolved when the bundle is saved. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-16

### NT-134

**Loss-weight calibration samples the whole training block, not its oldest windows**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/lambda_calibration.py, data/datasets.py, tests/test_calibration_pass.py
- **depends on:** none (lands before NT-039 fixes its baseline)
- **why:** lambda_calibration.py:258, :304, :348 draw `train_ds.take(n)` from a stream shuffled only locally (data/datasets.py:16-37, buffer 2048), so value and gradient calibration see the oldest windows. NT-082's SHUFFLE_BUFFER exists; its default stays 2048.
- **acceptance:** (1) On 30,213 time-ordered rows the calibration sample covers > 90% of the block and its mean index is within 10% of the middle; the same seed gives the same sample (test). (2) Recorded as a deliberate numbers change (golden re-record commit). (3) Changing the default SHUFFLE_BUFFER is NOT part of this item (it needs a paired A/B). (4) Fast suite, stability, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-18

### NT-135

**The HD term ranks sigma by realised volatility, not by the window's price-level spread**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/losses/functions.py (hyper_decoherence_coupling_loss), tests/test_physics_terms_bounded.py
- **depends on:** none (lands before NT-006)
- **why:** losses/functions.py:513 `local_vol = _std(model, x, axis=1)` is the spread of price levels; the docstring (:497) says realised volatility. D-003: fix the maths of the physics terms.
- **acceptance:** (1) A steady-trend window and a choppy flat window: the choppy one gets the larger local_vol (std of 1-bar changes), and a variance ordering that follows it gives the lower HD loss (test). (2) HD stays in [0, 2], no gradient into local_vol. (3) The docstring names the statistic. (4) Golden change recorded under D-003. (5) Fast suite, stability, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-19

### NT-136

**Indicator families declare their output range; channels on a 0-100 scale stop entering the GRU unscaled**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/indicators/base.py (ChannelSpec), indicators/families.py, indicators/families_ohlcv.py, tests/
- **depends on:** none
- **why:** RSI (families.py:238-240), stoch, Williams %R, MFI, ADX/DI, CCI (families_ohlcv.py:111, :138, :249, :280-282) feed `Bidirectional(GRU(64))` (gru_attention.py:149) on +-100 scales; `ChannelSpec` (base.py:86-90) declares no range; the channel-attention gate only multiplies by 0..1.
- **acceptance:** (1) Each registered family declares its output range or normalisation (test). (2) With normalisation on, every channel has RMS <= 5 on 256 seeded windows of the bundled CSV, and < 5% of the Bi-GRU z/r pre-activations have |pre| > 4 (test). (3) Matrix/scan equivalence tests pass. (4) Normalisation is a Config switch, default off (golden unchanged); adopting it is a paired A/B (D-025). (5) Fast suite, stability, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-20

### NT-137

**Per-epoch indicator periods are logged before EarlyStopping restores the best weights**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/core/config.py, configs/default.yaml, training/trainer.py (_with_epoch_logger), tests/
- **depends on:** none
- **why:** config.py:703-705 and default.yaml:128 run early_stopping before params_logger; trainer.py:238-249 puts jsonl_epoch_logger after early_stopping; both read `get_learned_parameters()` in on_epoch_end, so the last logged row is the restored epoch. Early stopping fires on reference runs (NT-048's run stopped at 16, served 10); NT-043/NT-048 read these periods.
- **acceptance:** (1) When EarlyStopping stops at epoch e, the last row of indicator_params_history.csv and metrics.jsonl holds the weights epoch e ended with (test). (2) test_served_epoch.py passes. (3) A test asserts params_logger and jsonl_epoch_logger come before early_stopping. (4) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-28

### NT-138

**Notebook tooling: check.py misses a vanished figure; a TrainingSession can train twice into one run; the slow test passes unknown parameters**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** scripts/notebooks/check.py, src/neural_trade/notebook/session.py, tests/test_notebooks_thin.py, tests/test_notebook_tooling.py
- **depends on:** none
- **why:** check.py:103-135 counts only saved figures; session.py:103-115 `start()` resets neither `_done` nor `result`; test_notebooks_thin.py:90-91 passes RANDOM_SEEDS to 02 and WINDOW to 03, which those notebooks do not have (build.py:250-257, :322-328). Empty no-trace panels are NT-023 (5).
- **acceptance:** (1) A cell with N `.show()` calls must hold >= N saved figures; a synthetic notebook that breaks this fails check.py; committed notebooks still pass. (2) A second `start()` on a finished session raises or trains fresh; `wait()` never returns the earlier result. (3) A session on a RunContext that already has metrics.jsonl raises. (4) Parameter names passed to `_run` are checked against each notebook's parameters cell; the 02/03 mismatches fixed. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-32

### NT-139

**The variance figure crashes when a conformal interval covers every sample**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/visualization/analytics_variance.py, tests/test_viz_variance.py
- **depends on:** none
- **why:** analytics_variance.py:512-515 adds miss/0.10 with no `> 0` filter (the Wilson bounds at :507-508 have one); `lo_r` can be 0 (:581) and `_log_ticks` divides by zero (:302); :385-389 divide by first-half means that can be 0.
- **acceptance:** (1) A 3000-sample frame with full h2 coverage builds; row 3's y range is finite with a positive lower end. (2) Frames of 1, 2 and 7 samples build or give a 'too few samples' figure. (3) A first-half mean width of 0 prints n/a. (4) All-NaN intervals show no conformal coverage. (5) Existing variance tests, fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-33

### NT-140

**A CalibrationPipeline failure is swallowed and the engine still scores the run**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/trainer.py, experiments/scorer.py, cli.py, tests/
- **depends on:** none
- **why:** trainer.py:496-522 only logs a WARNING when the calibration fit fails; `predictions_cal` is set at :499 before the fit, so the scorer's check (scorer.py:297-313) passes and the cell is ranked on raw P(up) and an unshrunk delta. NT-112 covers the loss-weight calibration, not this one.
- **acceptance:** (1) status.json and meta.json record `calibration: fitted | off | failed: <msg>`. (2) The engine marks the cell failed when calibration was requested and failed (a flag keeps the old behaviour). (3) `neural-trade train` exits non-zero. (4) A fast test monkeypatches `fit_from_arrays` to raise and asserts (1)-(3). (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS A (NT-026 residual)

### NT-141

**Config.validate gaps: period bounds, schedules, LAYERS, coercion**

- **status:** done (2026-10-06): nt-141 711d5ca (implementer, Sonnet medium), merged; QA (Sonnet medium) PASS on 711d5ca/cd3cec1: every new refusal checked with valid edges and invalid values (period floor, MACD fast >= slow, MOMENTUM_CLIP_MIN > 1, LOSS_WEIGHT_SCHEDULE names and epochs, strictly increasing HORIZON_STEPS, RHO_MAX < 1, CALIB_LAMBDA_MIN <= MAX, partial LAYERS, int coercion of '1.5' and None for a str field; VAR_FLOOR warning through logging; INDICATOR_L2 tunable=False; LambdaScheduleCallback KeyError); NO valid config newly refused: 390 configs (stored runs, bundles, configs/, scenarios, screen specs, legacy bundle) load at the base and at the head, 0 newly refused; `--set` parsing unchanged except CSV_PATH=null (was silently 'None'); golden_nt117 455/455; 10 of 10 mutations caught. Deviation accepted by the lead: a configured period ABOVE the ceiling logs a warning instead of being refused (the ceiling is resolved at use and the clip moves the period; refusing broke ~16 small-LOOKBACK configs and tests; 0 of 364 stored configs trigger it). Follow-up: NT-181 (P3: dedupe that warning, 15 lines per validate and 30 per copy() at a small LOOKBACK; move the schedulable-keys tuple into core).
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/core/config.py, indicators/base.py, training/callbacks.py, models/layers_registry.py, tests/test_config.py
- **depends on:** none (NT-038 builds on it)
- **why:** validate (config.py:761-857) misses: configured periods outside the clip and MACD fast >= slow (indicators/base.py:236-249); MOMENTUM_CLIP_MIN <= 1 (:480, :832); LOSS_WEIGHT_SCHEDULE typos silently ignored (callbacks.py:309-317); HORIZON_STEPS ties (:787); RHO_MAX >= 1 (:404); CALIB_LAMBDA_MIN > MAX; partial LAYERS dicts (layers_registry.py:47); `_coerce` accepting '1.5' for an int (:992-999); INDICATOR_L2 tunable though it pulls every period toward 3 (:468-469, learnable_indicators.py:115).
- **acceptance:** (1) One refusal test per case listed in 'why'. (2) The hidden VAR_FLOOR DeprecationWarning (:791) becomes a logged warning. (3) INDICATOR_L2 becomes `tunable=False` (or regularises toward the initial logit behind a switch, default off). (4) Golden run unchanged. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS C (NT-029/NT-046 residuals)

### NT-142

**A non-finite step still moves the weights, and a norm overflow passes the guard**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/custom_model.py, tests/
- **depends on:** none (coordinate with NT-054 (2))
- **why:** custom_model.py:717-731, :768-777: a guarded step zeroes the gradients but still runs both Adam updates (moments and iterations move); finiteness is taken per element, so a finite gradient whose group norm overflows float32 passes.
- **acceptance:** (1) After an injected non-finite gradient the weights, m/v slots and iterations of both optimizers (adam, adamw) are bitwise unchanged, and nonfinite_grad_steps == 1 (test). (2) A finite gradient whose group norm overflows counts as non-finite and writes no NaN (test). (3) Golden equal; sec_per_step reported (D-018). (4) Fast suite, stability, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS D (NT-036 residual)

### NT-143

**A deny list in .claude/settings.json for the git commands CLAUDE.md forbids**

- **status:** todo
- **priority / type / role:** P2 / infra / owner
- **area:** .claude/settings.json (owner-applied: the permission classifier does not let the lead write it), CLAUDE.md
- **depends on:** none
- **why:** settings.json has no `permissions.deny`; its allow list pre-approves `git add *`, `git worktree *`, `git branch *`; CLAUDE.md step 2 forbids `git add -A/.`, `git clean`, `git stash -u` in text only.
- **acceptance:** (1) `permissions.deny` holds at least: `git add -A*`, `git add --all*`, `git add .`, `git add runs*`, `git clean*`, `git stash -u*`, `git stash --include-untracked*`, `git worktree remove --force*`, `git worktree remove -f*`, `git branch -D*`, `git push --force*`, `git push -f*`. (2) A manual refusal check recorded in STATUS. (3) CLAUDE.md step 2 points to the deny list.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-22

### NT-144

**Local env security updates (tensorflow 2.10.1 and 12 non-TF packages)**

- **status:** todo
- **priority / type / role:** P3 / owner-decision / owner
- **area:** the nt env, requirements.txt
- **depends on:** none
- **why:** requirements.txt pins tensorflow==2.10.0 (:111), scipy 1.9.3, pillow 12.2.0, mistune 3.2.0, jupyter-server 2.17.0, jupyterlab 4.5.7; the sweep counted 50 of 94 TF advisories fixed in 2.10.1 and fixes for 12 non-TF packages (anyio, bleach, cryptography, idna, jupyter-server, jupyterlab, mistune, pillow, pyasn1, scipy 1.10.x, soupsieve, urllib3). D-001 keeps TF 2.10.x; env changes are the owner's.
- **acceptance:** The owner's answer recorded in docs/qa/ and DECISIONS; if yes, an implementer item with a dry run, the update, fast + slow suites and a golden verify.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-30

### NT-145

**The gross book of the backtest does not depend on the cost setting**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py, notebook/backtest_ui.py, scripts/backtest_gate.py
- **depends on:** none
- **why:** backtest.py:226 sizes from `equity_cash`; gross series (:209, :275) come from net-sized positions; no `gross_return` key. No bias at the zero-cost default (D-044).
- **acceptance:** (1) `summary['gross_return']` and `sharpe_gross` equal (rel 1e-12) at fee_bps 0, 13 and 30, and equal a zero-cost run's net. (2) Net keys, trades and n_trades unchanged. (3) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-10

### NT-146

**BacktestConfig.max_hold: a real cap, or no control**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py, notebook/backtest_ui.py, configs/strategies/enhanced_default.yaml, README.md
- **depends on:** none
- **why:** backtest.py:51 `max_hold = 30`; the :235 fallback is never reached because every strategy sets max_hold on its Order; the dead knob is shown in backtest_ui.py:24, :462 and set in enhanced_default.yaml:12; README.md:187 says 'capped at 30 bars'.
- **acceptance:** Either (a) holds are capped at min(order, config): with max_hold 2 every non-end-of-window trade has bars_held <= 2 and the defaults reproduce today's summaries, or (b) the knob leaves the cost panel and a YAML `backtest.max_hold` is refused or warned about. README states the per-strategy caps. Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-11

### NT-147

**predict --last on close-only bundles uses the preprocessed frame**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/cli.py, serving/predictor.py, tests/test_cli.py
- **depends on:** none
- **why:** Fixed for OHLCV bundles (NT-047, 8132f99); the close-only branch (cli.py:144-145, predictor.py:153-158) still takes raw `close[-LOOKBACK:]`.
- **acceptance:** For a close-only bundle, `--last` equals the last row of `predict_frame` for an ascending CSV, the same rows newest-first, a duplicated last minute and RESAMPLE_MINUTES 5; a non-finite close is refused; strict JSON output (fake model is fine). Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-15

### NT-148

**A refused Config.override leaves the config half-changed; train_and_evaluate changes the caller's Config**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/core/config.py, training/trainer.py, training/lambdas.py, tests/test_config.py
- **depends on:** none
- **why:** config.py:882-895 sets each value, then validates; trainer.py:305-307 and lambdas.py:101-102 write to the caller's object. Callers pass copies today, so latent.
- **acceptance:** (1) After a refused override `cfg.to_dict()` is unchanged and later copy/override work. (2) `train_and_evaluate(config=base, ...)` with a missing CSV leaves `base` unchanged. (3) `ABLATE_LAMBDAS=[LAMBDA_VAC]` leaves the caller's config unchanged. (4) Golden verify passes; fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-17

### NT-149

**Backtest loop about 2x faster with bitwise-identical results**

- **status:** todo
- **priority / type / role:** P3 / performance / implementer
- **area:** src/neural_trade/strategy/backtest.py, tests/test_backtest.py
- **depends on:** none
- **why:** backtest.py:217-218 index numpy per bar; :226 calls np.clip on a Python scalar; the 100-seed random null multiplies the cost.
- **acceptance:** (1) Every registered strategy gives bitwise-identical results against a stored fixture. (2) calibrated_quantile on 7,236 bars >= 1.8x faster (best of 3, interleaved). (3) assert_no_lookahead passes. (4) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-21

### NT-150

**Stop and take-profit fills follow the bar's price order; close-mode exits fill at the next open**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/strategy/backtest.py, tests/test_backtest.py
- **depends on:** none
- **why:** backtest.py:240 (close mode), :247-249 (fixed tiebreak), :252/:255 (fill at the level or the open). This changes fills in non-default modes only; the high_low default must not move (escalate if it would).
- **acceptance:** (1) sl_first with an open above TP exits TP at the open; tp_first with an open below SL exits SL at the open. (2) In close mode SL/TP seen at the close fill at the next open, long and short. (3) high_low results and assert_no_lookahead unchanged. (4) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-23

### NT-151

**Strategy parameters: refuse derived thresholds, YAML params only for their own strategy, YAML random_seeds respected**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/strategy/params.py, cli.py (cmd_backtest), tests/
- **depends on:** none
- **why:** params.py:33-35 drops long_above/short_below/median/fitted_fields silently; cli.py:166-167 applies another strategy's YAML params; cli.py:169, :381 (`--random-seeds` default 100) always override the YAML.
- **acceptance:** (1) `build_strategy('calibrated_quantile', {'long_above': 0.7}, calibration=t)` raises naming the key. (2) `--strategy liberal --params enhanced_default.yaml` raises or warns (test on a helper). (3) A YAML `backtest.random_seeds: 7` reaches BacktestConfig when the flag is absent. (4) Existing strategy tests, fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-24 (b)-(d); (a) is NT-080 (3)

### NT-152

**Calibration and serving edge cases: conformal rank clamp, interval names that follow alpha, n/a coverage, one pipeline constructor**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/calibration/conformal.py, calibration/pipeline.py, serving/predictor.py, evaluation/report.py, training/trainer.py, tests/
- **depends on:** none
- **why:** conformal.py:20 (docstring formula), :173-174, :190 (rank clamped, alpha unchecked); predictor.py:67-68 (`lo90/hi90` whatever alpha), :129-131; report.py:186-188 (coverage90 0.0 for NaN intervals); pipeline.py:92 has no `from_config` while trainer.py:500-501 builds it by hand.
- **acceptance:** (1) N 5, alpha 0.1 gives infinite bounds or a clear error; N 9 unchanged; alpha in {0, 1, -0.1, 1.5} raises. (2) alpha 0.05 gives `h*_lo95/hi95`. (3) Without a pipeline or with all-NaN intervals: no calibrated/interval columns (or flagged) and coverage90 None, never 0.0. (4) `CalibrationPipeline.from_config(cfg)` used by the trainer; golden passes. (5) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-25

### NT-153

**The scorer and the delta-shrinkage fit handle a non-finite head**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/evaluation/report.py, core/postprocess.py, calibration/pipeline.py, tests/
- **depends on:** none (before NT-038's fault injection)
- **why:** postprocess.py:41-47 leaves NaN in the price heads; report.py:131 (roc_auc_score) and :153 raise on NaN; pipeline.py:222 `dd > 0` is False for NaN, so beta silently becomes 0.
- **acceptance:** (1) `evaluate()` with one NaN each in delta h1, direction_prob h0 and variance h2 returns an EvalReport with `meta['nonfinite']` counts, and `to_markdown()` renders. (2) `fit_from_arrays` with one NaN in cal delta h1 gives the finite-sample beta (1e-9) or raises; never 0 silently. (3) Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-26

### NT-154

**Loss documentation numbers: Casimir bound, effective L2 coefficient, LAMBDA_DIR yaml comment, soft-ECE scale**

- **status:** todo
- **priority / type / role:** P3 / docs / implementer
- **area:** src/neural_trade/losses/functions.py, core/config.py, configs/default.yaml, tests/test_physics_terms_bounded.py
- **depends on:** none
- **why:** functions.py:433 states the Casimir bound 9.2 (true 18.4) and the test (:93) checks log(1e4); :965 `0.1 * inter_reg` described as indicator correlation; :973 'weight via Lambda_vac'; config.py:351 omits the 0.1 factor; default.yaml:51 still says 'focal + dice'.
- **acceptance:** (1) The test asserts casimir <= 2 log(1/VAR_FLOOR) with a worst case above 9.21. (2) No 'focal + dice' or 'weight via Lambda_vac' remains. (3) LAMBDA_INTER and the L2 texts state 0.1 x LAMBDA_INTER, pinned by a test. (4) The soft_ece docstring states its scale against hard ECE. (5) Golden unchanged; fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-27

### NT-155

**CLI and logging polish: invalid log level, one-line user errors, the `loss` alias, plugins README matches the code**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/core/logging.py, cli.py, plugins/README.md
- **depends on:** none
- **why:** logging.py:39-40 sets an unchecked env level at import; cli.py:343 free-text `--log-level`; cli.py:441-449 catches nothing; cli.py:326 aliases `loss` to `los`; cli.py:298 loads ./plugins while plugins/README.md:5 says nothing is imported automatically.
- **acceptance:** (1) `NEURAL_TRADE_LOG_LEVEL=verbose python -c 'import neural_trade'` exits 0 with a warning. (2) `--log-level foo` exits 2 with choices. (3) An unknown --set key, a missing CSV and a missing artifacts dir each print one line, no traceback, non-zero exit. (4) `registry list loss` works. (5) README and --help agree. Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): CPU-29

### NT-156

**The layering test misses cycles longer than two packages**

- **status:** todo
- **priority / type / role:** P3 / test-gap / implementer
- **area:** tests/test_layering.py, registries/visualizations.py, visualization/analytics_confidence.py, evaluation/walk_forward.py
- **depends on:** none
- **why:** tests/test_layering.py:73-95 checks mutual pairs only; registries/visualizations.py:30 -> visualization/analytics_confidence.py:34 -> evaluation/walk_forward.py:39 -> registries is a 3-cycle; an AST SCC gives one 7-package component.
- **acceptance:** (1) The test fails on any strongly connected component of > 1 subpackage, function-level imports included; a synthetic 3-cycle fixture proves it. (2) Cycles broken, or each remaining edge listed with a reason. (3) Golden verify, fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS E (NT-027 residual)

### NT-157

**Stale removal, round 2 (D-029)**

- **status:** todo
- **priority / type / role:** P3 / cleanup / implementer
- **area:** src/neural_trade/ (the listed definitions), tests/
- **depends on:** none
- **why:** Definitions with no use left: numpy_metrics `pit_uniformity` (:130) and `mask_by_min_abs_y`; utils/math `to_scaled`, `to_unscaled`, `safe_reduce_mean`, `safe_clip_finite`; `core/logging.get_logger`, `ensure_hash_seed`, `Predictor.as_predictions_dict`, `Trade.is_win`, callbacks `prev_epoch`, `RunContext.write_json`, backtest_ui `COST_FIELDS`; DataProcessor `clean_numeric` (:113) and `compute_extended_trend_features` (:146); analytics_common `_wilson` (:20), `_diag` (:74); data_overview `BLOCK_COLORS`; indicator_evolution `INDEX_COLORS`; `OnlineTemperatureCalibrator`; Config.METRICS / VISUALIZATION selectors with no caller (metrics/evaluate.py:195).
- **acceptance:** Per removal, NT-028's D-029 evidence (no production, notebook, script, doc or test use; not re-created by a default) in the item; anything with an effect stays. Fast and slow suites, ruff, golden pass.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS F (NT-028 residual)

### NT-158

**Run-record hygiene: dirty flag, run order, strict JSON, recorded CLI flags, same-second ids**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/utils/env.py, notebook/runs.py, cli.py, experiments/runner.py, core/run_context.py, tests/
- **depends on:** none
- **why:** utils/env.py:15-23 ignores untracked/staged source files; notebook/runs.py:34 orders by mtime; cli.py:180 and runner.py:112 write NaN into JSON; cli.py:95-98 `--epochs`/`--no-calibrate` are not recorded; run_context.py:56-59 collides within one second outside the engine.
- **acceptance:** (1) `git_sha` marks dirty for untracked or staged files under src, scripts, configs, plugins (not runs/). (2) `pick_run` orders by `created_utc` or the run-id stamp. (3) backtest.json and result.json write null, allow_nan=False. (4) CLI `--epochs` and `--no-calibrate` recorded in config.yaml and meta.json. (5) A direct RunContext.create gets a same-second suffix. Fast suite, ruff.
- **source:** PR #15 review sweep (remote session, 2026-09-28; docs/research/2026-09-28-cpu-review-sweep/), re-checked against f9b60eb by the lead's read-only triage (2026-10-06): ITEM_ADDITIONS G (NT-026/NT-035 residuals)

### NT-159

**NT-119 follow-ups: warn once on a frame without raw heads; drop the redundant second prediction in backtest_ui; INCOH on a real run**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/strategy/signals.py, src/neural_trade/notebook/backtest_ui.py, tests/
- **depends on:** NT-119 (done)
- **why:** NT-119's implementer and QA (2026-10-06): `SignalFrame.build` warns on every call with a legacy frame (signals.py:203), so a sweep loop over hand-built frames repeats it; notebook/backtest_ui.py:216 sets `meta["delta_raw"]` from a second `calibrated=False` prediction that is now redundant; the INCOH before/after of NT-119 (3) is vacuous because every beta of the reference run is 0, so enhanced_multi_horizon never trades.
- **acceptance:** (1) The warning is logged once per process (test). (2) backtest_ui uses the served frame's raw heads and makes one prediction pass; its figures unchanged (test on the frame). (3) INCOH exit counts before/after on a stored run with a non-zero beta (or a scenario where enhanced_multi_horizon trades), reported. (4) Fast suite, ruff.
- **source:** NT-119 implementer and QA reports (2026-10-06)

### NT-160

**Run-evidence check: external runs (the remote sweep's cloud runs) are declared, not missing**

- **status:** done (2026-10-06, CI pending on the merge push): nt-160 0e3dff4 (implementer, Sonnet medium), merged; QA (Opus medium) PASS on 0e3dff4 for (1)-(4): 12 tests in tests/test_run_evidence.py, `check_run_evidence.py` 'all tracked, 8 external', its own tmp-repo edge cases (listed id with a local gap still fails; typo ids never whitelist; the external count always shows), mutation caught; fast 1931 passed (runs/experiments/nt160/fast_suite.log), ruff clean. CI before the fix: red on e822b2d (run 37424780995, only this test). Follow-ups: NT-161.
- **priority / type / role:** P0 / infra / implementer
- **area:** scripts/check_run_evidence.py, tests/test_run_evidence.py, runs/EXTERNAL_RUNS.md (new), docs/RUNBOOK.md
- **depends on:** none
- **why:** The lead merged PR #15 (7b9e87d) without running the fast suite (docs only), and its findings cite 8 run ids the remote session made on its cloud machine; `test_every_run_cited_in_this_repository_is_tracked` fails since then (found by NT-118's implementer). The record must not be edited to hide them.
- **acceptance:** (1) runs/EXTERNAL_RUNS.md lists the 8 ids with where they ran and why they are not here. (2) A listed id without a run directory passes and is counted as external; a listed id with a directory is checked normally; an unlisted id without one still fails (tests on tmp repos). (3) The repository-level test passes. (4) Docstring and RUNBOOK updated. (5) Fast suite, ruff, CI green on remediation/plan.
- **source:** NT-118 implementer report (2026-10-06)

### NT-161

**check_run_evidence reads only the id column of runs/EXTERNAL_RUNS.md and requires the file tracked**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** scripts/check_run_evidence.py, tests/test_run_evidence.py
- **depends on:** NT-160 (done)
- **why:** QA of NT-160 (2026-10-06): `external = cited_ids(top / EXTERNAL)` whitelists any id anywhere in the file, prose included, and an untracked local copy whitelists locally but not in CI. Acceptable today because the external count is always printed.
- **acceptance:** (1) Only ids in the first column of the table are declarations (test: an id in prose is not). (2) An untracked EXTERNAL_RUNS.md is reported and not used (test). (3) Fast suite, ruff.
- **source:** QA of NT-160 (2026-10-06)

### NT-162

**NT-118 follow-ups: a 0 = off gate for the other calibrated weights, the switch text, a 0.05 test, a stale comment**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/training/lambda_calibration.py, src/neural_trade/core/config.py, tests/test_calib_zero_weights.py
- **depends on:** NT-118 (code merged)
- **why:** QA of NT-118 (2026-10-06): (a) LAMBDA_SHORT, POINT, LONG, DIR, VAR or CRPS configured at 0 with damping > 0 is still lifted to CALIB_LAMBDA_MIN (now with a WARNING): only vol and soft ECE have a 0 = off gate, so these terms cannot be switched off while calibration is on. (b) The CALIB_VOL_ZERO_TO_FLOOR text (core/config.py:294) says a vol of 0 'is lifted', which is false with CALIB_DAMPING_VOL 0 or a global CALIB_DAMPING 0 (value mode used to lift it). (c) The widened case 'LAMBDA_EXTENDED_TREND 0.05 unchanged' is tested only at 0. (d) The comment above the post-calibration norms still cites the [0.1, 20] clamp for every weight.
- **acceptance:** (1) A configured 0 of any calibrated weight stays 0 with calibration on, value and gradient mode, excluded from the shared reference like soft ECE (tests); the shipped defaults unchanged (golden 455/455). (2) The switch text matches the damping-0 case (or the damping-0 case lifts as before; test either way). (3) A 0.05 test for LAMBDA_EXTENDED_TREND. (4) The comment corrected. (5) Fast suite, stability, ruff.
- **source:** QA of NT-118 (2026-10-06)

### NT-163

**status.json sec_per_step is the last epoch's step time only; report a median over epochs >= 1**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/telemetry/epoch_logger.py, src/neural_trade/experiments/runner.py, docs (RUNBOOK, the field's docs), tests/
- **depends on:** none
- **why:** QA of NT-075 (2026-10-06): `status.json` `sec_per_step` is the current (last) epoch's dt/steps (telemetry/epoch_logger.py:127, :136). D-018 speed gates and the runner's `_sec_per_step` (experiments/runner.py:286) compare single-epoch samples; NT-075's A r1 last epoch was 0.1997 against a 0.1075 median over its epochs.
- **acceptance:** (1) status.json and the runner report `sec_per_step_median` over epochs >= 1 (and keep the last-epoch value under an explicit name, or document it) (test). (2) D-018 comparisons in RUNBOOK and OPERATING_MODEL's definition of done name the median. (3) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-164

**A run directory records the deterministic mode**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/utils/seeding.py, the run record (meta.json / env.json writers), tests/
- **depends on:** none
- **why:** QA of NT-114 (2026-10-06): `seed_everything(..., deterministic=True)` is not recorded in config.yaml, meta.json or env.json, only in a harness's stdout, so a deterministic study's run directory cannot prove its mode.
- **acceptance:** (1) meta.json (or env.json) records the deterministic flag and DETERMINISTIC_GRU (test). (2) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-165

**NT-048 follow-ups: permutation variance in the importance band, a multiple-comparison note, readable MACD/Stoch/Keltner period panels, importance cost on CPU**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/evaluation/permutation_importance.py, src/neural_trade/visualization/ (importance and family-periods figures), tests/
- **depends on:** NT-048
- **why:** QA of NT-048 (2026-10-06): the band covers window resampling for one fixed permutation (no permutation variance) and the figure has 126 bars with no multiple-comparison note (stoch #2 h1's band lies entirely below 0); MACD, Stoch and Keltner panels draw three periods per instance in one colour on a squashed log axis; importance costs about 314 s on CPU for a 2,866-window validation block (43 forward passes), which affects the CPU-only `neural-trade indicators` path.
- **acceptance:** (1) The band includes permutation variance (several permutations per group) or the figure states it does not (test). (2) A visible note on the number of comparisons. (3) Fast/slow/signal legs distinguishable in the period panels (dash or marker), D-014. (4) CPU cost reported and, if > 2 min, batched. (5) `resolve_csv_path` compares a run's recorded `dataset.sha256` with the resolved file and raises on a mismatch; without a fingerprint the report names the file it drew from (test). (6) The hit-drop diamond whiskers and the bar whiskers are told apart (style or offset); a subtitle note when a baseline AUC is under 0.5 (a positive drop then does not mean the group helps). (7) Fast suite, ruff.
- **source:** QA reports of 2026-10-06 (NT-048 QA on 2c772de and re-QA on 0a24847: the CSV fallback picks a file by name with no fingerprint check; overlapping grey whiskers; baselines under 0.5)

### NT-166

**Quiet-machine step micro-benchmark: 1aeff1c against 426de4f (only if D-018 needs NT-075's answer)**

- **status:** todo
- **priority / type / role:** P3 / performance / experimenter
- **area:** runs/experiments/ (SPEC, REPORT)
- **depends on:** NT-163
- **why:** NT-075 was inconclusive (+5-6%, run-to-run noise up to 2x, host CPU 32-61% busy from other agents). Whole-run sec_per_step cannot resolve 5%.
- **acceptance:** (1) A SPEC first: a fixed-step micro-benchmark of the training step (median of >= 200 steps after warm-up), on a quiet machine (no other agents), GPU-side timing. (2) A verdict at 5%. (3) Under 0.5 GPU-hours. (4) If a regression shows, an implementer bisect item.
- **source:** QA reports of 2026-10-06

### NT-167

**Notebooks pick the newest notebook/CLI run, never a study run under runs/experiments or runs/ablations**

- **status:** done (2026-10-06): nt-167 b5e9847 (implementer, Sonnet medium), merged as 602b9f5; lead-verified (D-060, P2 mechanical): diff reviewed (study subtrees experiments/ and ablations/ excluded, include_study_runs flag, explicit RUN_DIR unchanged), 3 new tests in tests/test_notebook_ui.py, fast 1952 passed + the notebook-07 failure that 4ad77cf clears (runs/experiments/nt167/suite.log), ruff clean.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/notebook/runs.py, tests/, scripts/notebooks/README.md
- **depends on:** none
- **why:** The lead's notebook routine for NT-048 (2026-10-06): `servable_runs` searches runs/ recursively and excludes only engine runs, so notebook 07 loaded NT-075's speed-check run 20261006T070748Z-426de4f-cf562469 (old code, close-only, 4 families) as 'the newest run'. D-013: notebooks show the shipped defaults. The executed notebook was discarded, not committed.
- **acceptance:** (1) The default selection takes only runs directly under the runs root; study runs (runs/experiments/**, runs/ablations/**) and engine runs need a flag or an explicit RUN_DIR (tests a-d). (2) When only excluded runs exist, the error lists them and names RUN_DIR (test). (3) Docstring and scripts/notebooks/README.md updated. (4) Fast suite, ruff.
- **source:** lead, notebook routine of NT-048 (2026-10-06)

### NT-168

**Leaderboard: superseded cells and duplicate (fold, seed) pairs**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/experiments/leaderboard.py, the run index (experiments/store.py), tests/
- **depends on:** NT-031
- **why:** QA of NT-031 (2026-10-06): the aggregation cannot supersede a cell; loss_prune_v1 ece0 still uses the suspect f-39 cell D-057 excluded (+5.69 instead of the re-run's +5.17; ece0 mean 1.597 instead of 1.492, rank unchanged), and a duplicate (fold, seed) would be averaged as an extra seed.
- **acceptance:** (1) A recorded supersede (a small file in the scenario's store, or an index column) replaces a cell by its re-run; the board shows which (test). (2) A duplicate (fold, seed) is refused or flagged, never averaged as a seed (test). (3) loss_prune_v1's board uses the f-39 re-run. (4) Fast suite, ruff.
- **source:** lead and QA, 2026-10-06

### NT-169

**A suite lock: no two full pytest suites at once, enforced instead of checked by eye**

- **status:** todo
- **priority / type / role:** P3 / infra / implementer
- **area:** tests/conftest.py (or a pytest plugin in tests/), docs/RUNBOOK.md, .claude/agents/*.md (the lead edits these)
- **depends on:** none
- **why:** D-048 forbids two full suites at once. On 2026-10-06 agents ran overlapping fast suites at least three times (NT-122's implementer, NT-031's QA, NT-048's implementer) because the `wmic ... | grep` check returned empty or was chained past; timings were contaminated (NT-075's noise came partly from the same load).
- **acceptance:** (1) A full-suite run (`-n` with no file arguments, or `-m "not slow"`/`-m slow`) takes an OS file lock under D:/nt/ (path configurable) and waits, printing who holds it; targeted runs do not take it (test with two subprocesses). (2) RUNBOOK and the agent files point to it. (3) Fast suite, ruff.
- **source:** lead and QA, 2026-10-06

### NT-170

**Look-ahead guard: probe every order bar; NaN-safe trace comparison; trace Order.info**

- **status:** todo
- **priority / type / role:** P3 / test-gap / implementer
- **area:** src/neural_trade/strategy/backtest.py (`_default_probes`, the trace comparison), tests/test_backtest.py
- **depends on:** NT-123 (done)
- **why:** QA of NT-123 (2026-10-06): the 24 default probes are spread over every asked bar (mostly exit requests), so a peek confined to a few orders is missed deterministically (a sparse TP peek: 0/100); the trace is compared with dict `==`, so a NaN tp/sl would be a false positive; `Order.info` is not traced (metadata only).
- **acceptance:** (1) The default probes include every bar where an order was placed (cheap: the 12-strategy test takes 0.74 s); QA's sparse TP peek is caught (test). (2) NaN-equal trace comparison (test). (3) `test_no_lookahead_all_strategies` stays <= 30 s; public results unchanged. (4) Fast suite, ruff.
- **source:** QA of NT-123 (2026-10-06)

### NT-171

**Leaderboard: read a recorded zero-cost rescore; stored-spec fallback independent of file mtime**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/experiments/leaderboard.py, tests/
- **depends on:** NT-031, NT-168
- **why:** qa-deep on NT-031 (2026-10-06): zero-cost rescores exist under runs/scenarios/<s>/rescore/zero_cost_status-* for most scenarios, but the board ignores them, so 13 of 14 real boards (13 bps/side, pre-NT-094) can never crown a winner. Also experiments/leaderboard.py:~550 picks the newest stored spec by file mtime, which git checkout does not preserve (three scenarios have several stored specs; their folds and costs agree today).
- **acceptance:** (1) A recorded rescore can supply a cell's cost-profile numbers (shown as such in the row and the header) (test). (2) The stored-spec fallback is chosen by the spec's own stamp or hash order, not mtime (test). (3) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-172

**Stored cells of most scenarios no longer match their spec cell (rescore skips them, resume would retrain)**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/scenario.py, rescore.py, runner.py, tests/
- **depends on:** none
- **why:** QA of NT-125 (2026-10-06) measured: reference_default, micro_l2, micro_horizons, long_360d_stab, h4h_360d, long_360d, micro_pnl_e1 match 0 stored run dirs to a spec cell, loss_prune_v1 only 6 of 18; this predates NT-125 (probably NT-117's default changes and the NT-047 input layout). `config_hash_of_dir` promises that an old cell is recognised exactly when it should be; the micro loop's CPU rescores on stored predictions get nothing.
- **acceptance:** (1) A report per scenario: which fields differ between a stored dir's config.yaml and the spec cell (by field, counts). (2) Decide per field: a default that changed since the run (the old cell really is a different configuration, keep) or an identity artefact (normalise, as NT-125 did for the ceiling), with tests. (3) No change to the identity of cells that match today. (4) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-173

**Re-measure the GPU parallel-trials record (NT-035) on the D-047 default before any sweep with --parallel above 1**

- **status:** todo (off-plan: owner 2026-12-03, D-077; a stale in-progress returned to todo, not picked until the owner names it or a re-plan removes the mark). Before: in-progress (2026-10-07): the SPEC and the scripts are written on branch nt-173 (worktree D:/nt/nt_wt_173; SPEC commit 42ebd64: D-047 default, batch 256, N = 1, 2, 3 with 3 repeats each, N = 4 only if N = 3 leaves 2 GB; decision rule: allowed_n = the largest N with aggregate throughput >= 1.15x N = 1, peak fb <= 10746 MB and no crash; the record stores the raw measured peak because the sweep adds WATCH_FB_MARGIN_MB 1024 itself; about 0.35 GPU-hours), but the MEASUREMENT HAS NOT RUN: every GPU-free check failed on memory (fb 10,280-10,520 MB steady, sm 16-63%) because three concurrent `screen` shards of the tactical session (D-063: GPU in parallel, no budget) hold about 10 GB of the 12 GB card. A throughput measurement beside another trainer is not evidence. Needs the owner's decision on GPU sharing (STATUS question 7). To run: `bash D:/nt/nt_wt_173/runs/experiments/gpu_measurements_v2/run_v2.sh` (it waits up to 50 minutes for fb < 2000 MB and exits 3 otherwise); then build parallel_n.json and the REPORT; the sweep reads v2 after a one-line change (DEFAULT_PARALLEL_RECORD in experiments/sweep.py:89 and the --parallel-record default in cli.py:577).
- **priority / type / role:** P1 / research / experimenter
- **area:** runs/experiments/gpu_measurements_v1/ (a new parallel_n.json), docs/RUNBOOK.md "GPU rules"
- **depends on:** NT-030
- **why:** qa-deep on NT-030 (2026-10-06): runs/experiments/gpu_measurements_v1/parallel_n.json (N = 3 allowed, N = 4 crashed; peak 7821 MB at N = 3, watch level peak_fb + 1024 MB) was measured on 2026-09-29 on the pre-D-047 close-only model (0.1066 s/step). The default is now OHLCV with 14 families (0.1735 s/step, 1.63x), memory unmeasured on the 12 GB card. A plausible D-047 single-process peak of 5000 MB exceeds 3731 + 1024 and stopped an N = 1 sweep in a probe. Also NT-035 saw the desktop alone at a median sm of about 40%, so the RUNBOOK rule 'sm > 30% = busy' can stop sweeps spuriously: judge by fb (memory).
- **acceptance:** (1) A SPEC first (few GPU-minutes, under 0.5 GPU-hours): peak fb and sm of one process, then N = 2 and 3 concurrently, on the D-047 default and batch 256, with the GPU-free check before each launch. (2) A new parallel_n.json whose `setup` names the input layout, and the watch level from the measured peaks. (3) RUNBOOK 'GPU rules': the busy rule keys on fb (memory), with the desktop's sm baseline stated. (4) NT-030's sweep reads the new record.
- **source:** QA reports of 2026-10-06

### NT-174

**Direction heads with no usable signal: what the calibrated P(up) and the strategies do when the temperature fit has no interior minimum (NT-124)**

- **status:** done (2026-10-08): decided by the owner (D-066) and implemented by NT-124 (merged 174b628).
- **priority / type / role:** P2 / decision / owner
- **area:** docs/DECISIONS.md, then an implementer item
- **depends on:** NT-124
- **why:** NT-124's fix finds the true NLL minimum. On the reference run (20261003T225052Z-91fa363-11993eec, 2866 cal windows) every horizon's temperature goes to the upper bound (T = 1000): the heads carry no usable direction signal on the calibration block and the calibrated P(up) is about 0.5 for every window (cal NLL = ln 2, against 0.72 for the old fit, which stopped at a T worse than a constant 0.5). calibrated_quantile (D-009, the default strategy) and every strategy reading the calibrated P(up) become degenerate: a change of default trading behaviour, the owner's.
- **acceptance:** The owner chooses and a DECISIONS entry records one of: (a) merge NT-124 as is and make 'no direction signal' an explicit, reported state (strategies that need P(up) refuse or stay flat, the report says so); (b) clamp T to a configured maximum (e.g. 10); (c) fall back to a constant P(up) from the training base rate; (d) skip the direction heads in that case. Lead's recommendation: (a). Then an implementer item for the chosen option.
- **source:** QA reports of 2026-10-06

### NT-175

**Sweep: a clear 'no eligible trial' outcome; tests for a missing status.json, an empty metrics.jsonl, the quick leader; deterministic mode in the setup match**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/experiments/sweep.py, tests/test_sweep.py
- **depends on:** NT-030 (done)
- **why:** qa-deep on NT-030 (2026-10-06): (a) when every trial is failed or ineligible, an Optuna sweep ends `complete` with winner null, no stop_reason or note, and the CLI exits 0; quick mode gives a null leader the same way; (b) surviving mutants N5 (a missing status.json alone is not a failure), N13 (an empty metrics.jsonl is not a failure), N14 (status.json val_loss unchecked), N10 (the quick-leader assertion `leader is None or ...` cannot fail); (c) `seed_everything(deterministic=True)` is not a Config field, so a deterministic run of an otherwise identical setup counts as the same setup for sec_per_step (the NT-114 cuDNN reference ran 0.2106 s/step in that mode against 0.1735 for the default).
- **acceptance:** (1) sweep.json carries an explicit 'no eligible trial: no re-run, no winner' with the per-trial reasons, the CLI prints it and exits non-zero (tests, optuna and quick). (2) Tests kill N5, N10, N13, N14. (3) A run whose record says deterministic mode is not matched to a non-deterministic setup (needs NT-164 to record the mode). (4) Fast suite, ruff.
- **source:** qa-deep on NT-030 (2026-10-06)

### NT-176

**Does the calibrated P(up) transfer out of sample? Brier above 0.25 for every arm in capacity_v1**

- **status:** todo
- **priority / type / role:** P2 / research / experimenter
- **area:** runs/experiments/ (SPEC, REPORT); src/neural_trade/calibration/ only through a follow-up implementer item
- **depends on:** NT-124, NT-174
- **why:** QA of NT-104 (2026-10-06): in all 45 cell-horizons of capacity_v1 the calibrated h1 Brier is above 0.25 and BCE above ln 2 (control's lowest 0.2502 and 0.6968): the calibrated P(up) is worse out of sample than a constant 0.5 for every arm. Together with NT-124 (the fixed temperature fit goes to the upper bound on the reference run) the calibration of the direction head, and every strategy that reads it (D-009), has no demonstrated value.
- **acceptance:** (1) A SPEC (CPU on stored predictions, no GPU): for stored runs with predictions (capacity_v1, loss_prune_v1, the reference runs) compare, per fold and horizon, the out-of-sample Brier/BCE of raw P(up), temperature-scaled P(up) (old and NT-124's fit) and a constant (train base rate), with block-bootstrap intervals (D-012). (2) The verdict in a REPORT: does any calibration variant beat the constant out of sample. (3) A recommendation for NT-174 (the owner's decision) from the numbers.
- **source:** QA of NT-104 (2026-10-06)
- **note (lead, 2026-11-27, acc_recheck_v1):** answered for the stored cells: the Brier above 0.25 came from the pre-NT-124 gradient-descent temperature fit (under-converged at T = 1.6-3.2); refitting with today's bounded search gives 0.2500 pooled over 45 capacity_v1 cell-horizons, and Platt with an intercept adds nothing (+0.0002 to +0.0009, intervals include 0). Calibrated P(up) is at the constant level: no calibrated skill, not worse than a constant (REPORT 3.1, cpu_recheck/verify-calibration/). The item can close once the STATUS wording is restated.

### NT-177

**split_arrays windows the whole file before MAX_SEQUENCE_COUNT: a 5.14 GiB array, host MemoryError in the scorer**

- **status:** done (2026-10-06): nt-177 41690ab/6e5865f (implementer, Sonnet medium), merged; lead-verified (D-060: P2, output proven identical): diff reviewed (only the loop start moves, close stays whole so the leading extended-trend features are unchanged), tests/test_split_arrays_cap.py (13) keep the old window-all-then-cut path as the reference and compare X, X_model, y, last_close, extended trends, anchors, split slices, scaler stats with array_equal over cap/fold/series/step cases (they pass on the old source too), peak memory 15 MB against 572 MB on a 500k-bar frame, golden_nt117 455/455, fast 2111 passed. Not asserted: the scorer on the long file (the 5.14 GiB case); the NT-104 gru_small f-93 cell can be re-scored.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/data/processor.py (split_arrays ~86-90), tests/
- **depends on:** none
- **why:** QA of NT-104 (2026-10-06): `split_arrays` builds model windows for the whole long file (4,598,119 x 60 x 5 float32, 5.14 GiB) before applying MAX_SEQUENCE_COUNT; this caused the gru_small f-93 MemoryError in capacity_v1's scorer, and low-memory moments make fast-suite tests flaky (test_peak_memory_stays_small_on_a_month_of_bars failed once with an ArrayMemoryError today).
- **acceptance:** (1) Cut to the newest MAX_SEQUENCE_COUNT sequences, then window, with identical outputs: a test on a synthetic frame comparing old and new (same arrays) and a peak-memory test on a long frame. (2) Golden run unchanged (455/455 on the current record). (3) Fast suite, ruff.
- **source:** QA of NT-104 (2026-10-06)

### NT-178

**D-046 note: nested walk-forward training blocks and one seed make per-fold differences correlated; future SPECs state it**

- **status:** todo
- **priority / type / role:** P3 / docs / lead
- **area:** docs/DECISIONS.md (a new entry), OPERATING_MODEL if needed
- **depends on:** none
- **why:** QA of NT-104 (2026-10-06): the five judgement folds share nested training data and all cells use seed 0, so the paired-t interval over folds is probably anti-conservative; D-046's simulation did not model shared training data. No verdict of capacity_v1 depends on it (a wider interval is also inconclusive).
- **acceptance:** (1) A DECISIONS entry (the lead's reading, citing the QA report) says so and what a SPEC must state (training-block overlap, a sensitivity analysis with a wider interval). (2) NT-032's comparator docs mention it.
- **source:** QA of NT-104 (2026-10-06)

### NT-179

**Leaderboard CLI: several scenarios on one board (the learned / frozen twin / TA comparison NT-050 needs)**

- **status:** done (2026-10-07): nt-179 0fe560c (implementer Sonnet), merged as 507b597; lead-verified (D-060: P2, no numbers change; the board logic rests on NT-031's QA'd rails): `neural-trade leaderboard --scenario a,b,c` (repeatable, comma-separated, or several positional names) puts the configurations of several scenarios on one board, rows `scenario / configuration`, per-scenario thresholds with the header naming each source, the dev folds as the union (a scenario that ran other folds fails fold_coverage naming them), the first scenario's cost profile (another one is not comparable and cannot win), the winner across scenarios, `--out` writes `<out>/combined/leaderboard.{md,html,png}`; tested on copies of the real stored scenarios (light files only): the table is as expected, every row disqualified, no winner (13 bps scenarios, folds differ), the PNG looked at; the winner marker looked at on a synthetic store; the nt033 spec headers name `--n-trials 17` (11.89 h upper bound against the 12 h cap; 30 trials = 15.90 h is refused); a rule-only sweep reports a CPU budget (gpu_hours 0) and re-runs a deterministic rule once; `score_strategy_only` pinned to the block's own closes by a mutation test; fast 2301 passed (runs/experiments/nt179/fast_suite.log). Lead fix in the same batch: `_perturb_after` (strategy/backtest.py) now carries `meta['delta_raw']` perturbed after t, so assert_no_lookahead compares raw-head coherence in both runs and no longer logs the D-051 warning on every probe (test fails without the fix, passes with it; the 53 backtest tests pass). Open: MACrossStrategy.warmup() loses one bar (P3, harmless); the *_gpu_hours keys keep their names for a CPU budget.
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/cli.py (cmd_leaderboard), tests/
- **depends on:** NT-033
- **why:** QA of NT-033 (2026-10-06): `neural-trade leaderboard` builds one board per scenario; the multi-scenario branch of `leaderboard_markdown` (leaderboard.py ~678-696, rows named `scenario / configuration`) is reachable only through the Python API. The yardstick (VISION) compares the learned model against the frozen twin and the TA rules on ONE dev-fold net Sharpe column. Also: the nt033 spec headers suggest `--n-trials 30`, which the sweep refuses (15.90 h upper bound at 0.1735 s/step against the 12 h cap); a rule-only sweep's budget line says 'GPU budget 0.79 h' from the default overhead though no GPU is used, and its 3-seed re-run repeats identical deterministic cells; nothing pins that `score_strategy_only` feeds the block's own closes (only the alignment guard at scorer.py:~232); the perturbed frame in `_perturb_after` drops meta['delta_raw'], so every probe logs the D-051 warning; `MACrossStrategy.warmup()` loses one bar.
- **acceptance:** (1) `--scenario a,b,c` (or several positional scenarios) puts the configurations on one board with the cost-profile and fold-coverage rails applied across scenarios (test). (2) The spec header comments name a trial count that fits 12 h (or say it needs the owner). (3) A rule-only sweep reports a CPU budget and re-runs a deterministic rule once. (4) A test that pins `score_strategy_only`'s closes; the D-051 warning is not logged per probe. (5) Fast suite, ruff.
- **source:** QA of NT-033 (2026-10-06)

### NT-180

**The scorer stores zeros, not n/a, for served-delta statistics when beta is 0 (D-007)**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/scorer.py (and the report fields it reads), evaluation/report.py, tests/
- **depends on:** none
- **why:** QA of NT-034 (2026-10-06): for a cell with beta 0 the index holds `h0/delta/corr`, `mean_pred` and `share_pred_up` as 0.0 (cell t0005 of the tiny sweep). D-007: with beta 0 the served delta is exactly 0 and every served-delta statistic must be n/a (not a measured 0% / 100%), with the raw heads alongside. Every consumer of the index (the leaderboard, the comparison figures, the control panel) draws these as measured zeros unless it special-cases beta 0.
- **acceptance:** (1) The scorer stores NaN/None (and a `served_delta_na: true` flag) for the served-delta statistics when beta is 0; the raw-head statistics are stored beside them (test on a beta-0 cell). (2) The leaderboard and the NT-034 panel show n/a for them (tests). (3) Old stored cells are read through the same rule (beta from their report). (4) Fast suite, ruff.
- **source:** QA of NT-034 (2026-10-06)

### NT-181

**Config validate: log the above-ceiling period warning once per distinct message; one source for the schedulable lambda keys; test hygiene**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/core/config.py, training/lambdas.py, tests/test_nt033_baselines.py, tests/test_control_panel_repair.py
- **depends on:** NT-141
- **why:** QA of NT-141 and NT-034 (2026-10-06): `_validate_indicator_periods` logs the above-ceiling warning on every validate (15 lines per validate and 30 per `copy()` at LOOKBACK 20; a default train logs 0); `_SCHEDULABLE_LAMBDA_KEYS` in core/config.py duplicates training/lambdas._LAMBDA_VARIABLE_KEYS (layering forbids the import; a test pins them equal). Memory-pressure flakiness of heavy tests while a second session trains: tests/test_calib_gradient_mode.py::test_default_model_gradient_mode_equalises_terms_as_they_enter_total OOMs on CPU at -n 8 ([256,57,60,60] float); tests/test_nt033_baselines.py:133-134 uses `next()` without a default and hides the failing cell's error.
- **acceptance:** (1) The warning is deduplicated per distinct message per process (test). (2) The tuple lives in core and training imports it (the equality test becomes an identity check). (3) The heavy tests' memory use is bounded (smaller batch/sequence for the default-model gradient-mode test, keeping its assertion) and the nt033 test shows the underlying error. (4) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-182

**Run-store run_id collision: two cells with the same config hash that start in the same second overwrite each other's index row**

- **status:** done (2026-10-06): nt-182 603a327 (implementer Sonnet), merged; QA (Opus medium) PASS on 603a327/ce708ed: the collision reproduced on the base (one of two index rows lost, also on rebuild_index) and both rows kept on the head; run id `<stamp>-<sha>-<hash8>-<cellkey>-<6hex of sha256(scenario)>`; the index raises RunIdCollision naming both cells for one run id from two different cells (an identical re-sync still replaces its row); the real store copy (107 engine run dirs, kept index 88 rows): rebuilt 107, the 88 kept rows identical, no directory renamed, same as the old code; all 17 committed scenarios (105 cells) spec/settings/per-cell config hashes byte-identical; every run-id consumer checked (check_run_evidence, comparison.py, notebook/runs.py, rescore, store); the longest Windows path 176 chars; resume recognises old cells through cell key and config hash, not the run id; 3 mutations caught. Follow-ups: NT-184 (P3).
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/core/run_context.py (run_id, ~line 57), src/neural_trade/experiments/store.py (INSERT OR REPLACE on run_id), src/neural_trade/experiments/runner.py, tests/
- **depends on:** none (before NT-050)
- **why:** NT-034's implementer (2026-10-06): run_id = stamp (second) + sha + config hash + cell name, and the index's run_id is the PRIMARY KEY with INSERT OR REPLACE. Two scenarios whose cells share a config hash and finish a cell in the same second overwrite each other's index row. Reproduced deterministically by the old tests/test_nt033_baselines.py::test_a_rule_cell_scores_the_same_block_and_costs_as_a_trained_cell (a rule cell and a trained cell of one fold got the same run_id; the rule row was lost). Plausible in NT-050: the three TA-rule scenarios (nt033_ta_ma_cross, nt033_ta_rsi, nt033_ta_bollinger) have cells of about 0.1 s that differ only in their strategy, and the learned and frozen-twin scenarios run beside them. The engine already retries on a run-id collision for DIRECTORIES (runner.py ~248-254) but the index row is silently replaced.
- **acceptance:** (1) A test with two minimal scenarios in one store whose cells have the same config hash and start in the same second: both rows are in the index and both run directories exist. (2) The run_id includes the scenario name and/or a uniqueness suffix; existing run ids and stored cells keep resolving (the index rebuilt from the stored dirs equals the kept one; old ids unchanged). (3) INSERT OR REPLACE becomes a refusal that names both cells when the SAME run_id is inserted twice with different content (test). (4) Scenario identity (spec_hash/settings_hash/config hashes) unchanged. (5) Fast suite, ruff.
- **source:** NT-034 implementer (2026-10-06)

### NT-183

**Claim lock: a stale takeover can give two racers the claim (CI red on remediation/plan)**

- **status:** done (2026-10-07): nt-183 47afa42/1fd55b9 (implementer Sonnet), merged as 6837b06; QA (Opus medium) PASS: the deterministic barrier reproduction fails on the old claims.py (3 of 7 claim tests, `assert 2 == 1`) and passes on the head; 8 real processes x 200 rounds on a stale claim: one winner every round; chaos stress (random pauses at every step) 8 threads x 2000 rounds: one winner every round; mixed stress 8 processes x 90 s on 3 keys (11,016 claims, 3,248 takeovers of dead owners, 7,768 releases): double=0, stolen=0; the 7 claim tests green 50 of 50; the sweep and engine tests pass (97 + the slow real two-process sweep); Windows semantics tested here (a reader holding the stale claim); POSIX reasoned by reading (CI on the merge push is the check); mutations: no sentinel, no re-read, no sentinel age caught by tests; two ordering mutants (re-verify before the sentinel, sentinel removed before the replace) are caught only by the chaos stress. Follow-up: NT-188 (P3).
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/experiments/claims.py, tests/test_sweep.py
- **depends on:** NT-030 (done)
- **why:** CI run 37504490746 on 8bbf8b7 (Linux): tests/test_sweep.py::test_a_claim_file_being_written_is_held_not_stolen_and_a_stale_takeover_is_atomic fails with `assert 2 == 1` (two winners of one stale claim); it passed locally and on the previous CI run by timing luck. qa-deep's earlier P3 on NT-030 ('two takers of one stale claim: both claim') was not closed by repair 2. The race: A and B both decide the same claim is stale; A renames it away and creates its fresh claim; B then renames A's FRESH claim away and creates its own.
- **acceptance:** (1) A deterministic, barrier-driven reproduction of the interleaving fails on today's code. (2) The takeover protocol is correct on Windows and POSIX without timing assumptions (an exclusive takeover sentinel with its own stale rule, and a re-verification of the stale content before replacing it); the docstring states the proof sketch. (3) 8 racers x 100 rounds: exactly one winner each round; a live claim is never taken over; a dead-pid claim always is. (4) The test file loops 50 times without a failure. (5) Fast suite, ruff; CI green on the merge push.
- **source:** CI run 37504490746 (2026-10-06)

### NT-184

**Run-id follow-ups: docs describe the new shape; a collision leaves a directory that breaks plan() and rebuild_index(); presentation scripts parse the directory name; check_run_evidence keys on the prefix only; claims release() ownership**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** docs/RUNBOOK.md (~233, ~692), src/neural_trade/experiments/runner.py (docstring ~14, the collision path ~300), experiments/store.py (docstring ~8), scripts/presentation/extract*.py, scripts/check_run_evidence.py (~47-49, ~198), experiments/claims.py (release), tests/
- **depends on:** NT-182, NT-183
- **why:** QA of NT-182 and NT-183 (2026-10-06): (1) RUNBOOK, runner.py and store.py still describe the run directory without the scenario suffix; (2) after a RunIdCollision runner.py:~300 leaves the new directory without result.json, so that scenario's plan() and every rebuild_index() raise until it is moved by hand, and the message does not say how to repair it; (3) scripts/presentation/extract.py:229, extract_math.py:42, extract_candidate.py:183 read the seed as `d.name.split('__')[2]` or `[-1]`: for a new-shape directory that gives `s0-xxxxxx`; (4) check_run_evidence.py keys a citation on the `<stamp>-<sha>-<hash8>` prefix only, so a citation of one cell also checks every other cell that shares the prefix (now more likely); (5) CellClaims.release() unlinks without checking that the file is still ours: if a taker replaced a live-but-misjudged claim, the old owner's release deletes the new owner's claim.
- **acceptance:** (1) Docs updated. (2) The collision path removes (or marks) the directory it created and the error message names the repair; a test that plan() and rebuild_index() work after a collision. (3) The presentation scripts parse the seed with a regex. (4) A citation resolves by the full directory name when it carries a suffix (test). (5) release() verifies ownership (pid and start time) before unlinking (test). (6) Fast suite, ruff.
- **source:** QA reports of 2026-10-06

### NT-185

**A sweep can be killed by an open notebook: sweep.json is replaced without retry while the panel's poller reads it (Windows)**

- **status:** done (2026-10-07): nt-185 cd70196/1dd8a05 (implementer Sonnet), merged as e1fd914; QA (Opus medium) PASS: with the REAL panel reader (list_sweeps) and the REAL sweep writer in two processes the base fails 857/826/850 of 1000 writes with a tight reader, 233/213/203 with a 50 ms poll and 2/2/1 with a 10 s poll (4 reads); the head 0 in every setup, also 2 and 3 tight readers; new utils/atomic.py (replace_with_retry: 20 attempts, 10 ms to 200 ms, about 3.1 s, AtomicReplaceError naming the path, a unique temp file removed on failure), used by sweep._write_json (sweep.json and winner.json) and store.rebuild_index; the panel's readers read once, close, tolerate missing/half-written files; output byte-identical; sqlite polling cannot kill the engine's writes (0 of 1000 sync failures); AtomicReplaceError is a fatal but resumable sweep error and sweep.json stays the previous good version; 4 mutations caught. Follow-ups: NT-189 (P3).
- **priority / type / role:** P1 / bug / implementer
- **area:** src/neural_trade/experiments/sweep.py (`_write_json`, ~115-120, and any other atomic writer: store index, claims, run context), src/neural_trade/notebook/panel_data.py (list_sweeps), tests/
- **depends on:** none (before NT-050)
- **why:** qa-deep on NT-034 (2026-10-06): `PD.list_sweeps` reads every sweep.json on every poll (panel_data.py:~100-104, from `_refresh_board`); `sweep._write_json` does a bare `os.replace`; on Windows the replace fails with WinError 5 (PermissionError) while a reader holds the file open, and the sweep job DIES. Cross-process reproduction with the real reader and writer: 152 to 253 of 1000 tight writes failed; with realistic spacing the blocking window is about 0.8 ms per read, about 0.01% per write at a 10 s poll, roughly 1-2% per watched overnight sweep (an estimate). So an open control-panel notebook can kill the CLI sweep that NT-050 will run overnight; it also makes the board test load-flaky.
- **acceptance:** (1) A shared helper `atomic_write_text/json` retries `os.replace` on PermissionError/OSError with a short backoff (e.g. 20 attempts, 10-200 ms, total about 2 s) and raises a clear error after that; every atomic writer in experiments/ and notebook/ uses it (grep `os.replace`). (2) A cross-process test: a reader loop opening the file repeatedly while a writer replaces it 1000 times: 0 failures. (3) The panel's readers open files read-only and briefly (read the text once, close), and tolerate a missing or half-written file. (4) The board test no longer flakes (run it 20 times). (5) Fast suite, ruff.
- **source:** qa-deep on NT-034 (2026-10-06)

### NT-186

**Control-panel and data-path follow-ups from the NT-034 qa-deep**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/data/loaders.py (resolve_data_path), src/neural_trade/notebook/panel_compare.py, panel_data.py, runs/compares (a stored record), tests/
- **depends on:** NT-034
- **why:** qa-deep on NT-034 (2026-10-06), P3: (1) `resolve_data_path` breaks inputs `pd.read_csv` accepted: a StringIO now raises TypeError and a URL is mangled to `https:\example.com\...` (loaders.py:~28; no caller uses either); the missing-file error text uses Windows separators; (2) the suggested `neural-trade compare` command for a missing verdict (panel_compare.py:~503) works from neither cwd (`root: runs` resolves from the cwd); (3) the panel shows the provisional ece0 verdict (runs/compares/loss_prune_v1_ece0/result.json, estimate 0.002453, includes the suspect f-39 cell) although D-057 adopted the re-run (runs/loss_prune_v1_ece0_f39_rerun/compares/..., 0.002556): a stored-record issue (a supersede marker, with NT-168); (4) a configuration that is n/a on only some cells is averaged over the remaining folds and only the hover says so (the static PNG and the table do not); (5) without PYTHONPATH a worktree's notebooks/ opens the main checkout's data (the editable install's PROJECT_ROOT); the sha is still recorded.
- **acceptance:** (1) resolve_data_path leaves non-path inputs (file objects, URLs) and the error text separators alone (tests). (2) The suggested command runs from both cwds. (3) The panel prefers a recorded supersede/re-run verdict (with NT-168) or labels the provisional one. (4) The partial-n/a count is shown in the table and as a note on the figure. (5) PROJECT_ROOT is derived from the package location and documented. (6) Fast suite, ruff.
- **source:** qa-deep on NT-034 (2026-10-06)

### NT-187

**Stability harness before NT-051: fuzz_constant block size, n_eff gating of the variance checks, a degenerate constant baseline, and a v2 thresholds file**

- **status:** done (2026-10-07): nt-187 9e3548d (implementer Sonnet), merged as e55ed52; QA (Opus medium) PASS on fbebfd1: `configs/stability_thresholds_v2.yaml` (sha256 34a122b28861c13622165aed81fdb1e9405eea91fe4823d0a754d070cbade2cb) committed ALONE and first (ad3f590), never edited afterwards, no harness run before it; v1 (0b706aa2...) byte-identical and still the default; the harness takes `--thresholds v2` and the report carries the file's sha256; fuzz_constant is a 100-bar block (flat training windows 21 of 136 tiny and 21 of 360 reference, QA counted them itself; its metrics differ from control and the constant-baseline artefact is gone); the variance checks are not evaluated below the n_eff gates (100 for the NLL excess over the baseline, 30 for the CRPS ratio and the scaled NLL) and for a degenerate baseline; `max_variance_nll_scaled` 8.0 (NLL minus ln rmse_zero) is scale-invariant (identical to 6 digits at price x1, x1e4, x1e-4); expected n_eff per case and profile recomputed by QA through plan_cases and equal to the file; 96 of 96 healthy stored runs pass v1 and v2; QA's two synthetic broken runs and the cap run still fail; 14 of 17 mutations caught. Gates 100 and 30 are labelled extrapolations (all stored runs have n_eff >= 135). For NT-051's SPEC: use v2 on the REFERENCE profile (the tiny profile judges no variance check under v2: do not use tiny alone); name v2 by path or sha256; state the expected outcome of fuzz_jumps before GPU time (NT-190). Follow-ups: NT-190.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/stability.py (default_cases, _score_checks), configs/stability_thresholds_v2.yaml (new; v1 stays), tests/
- **depends on:** NT-038 (done)
- **why:** qa-deep on NT-038 (2026-10-07): (1) fuzz_constant's 400-bar constant block covers 126 of 136 tiny and 321 of 360 reference training windows completely, labels included: a constant TRAINING SET, not constant windows (dir_loss 0, var_at_floor 'not evaluated', the constant-variance baseline NLL about 1e28 so nll_over_const is -9.7e27); NT-051 would record a FAIL the case design guarantees. (2) The variance checks have no n_eff gate (coverage has): a healthy tiny control at h2 (n_eff 5) shows a CRPS ratio 1.145 against the limit 1.5, and round 0's healthy tiny control had an h2 NLL excess +3.79 against the limit 2.0. (3) A non-finite or absurd constant baseline must be 'not evaluated'. (4) max_variance_nll is in dollar units and shifts by ln k per price factor k (at x1e4 the healthy maximum is about 17.5 against the limit 20); the over-baseline checks are scale-invariant. The thresholds v1 are frozen (pre-registration, sha256 0b706aa2...): changes go into a v2 file named in NT-051's SPEC before any GPU time.
- **acceptance:** (1) fuzz_constant's block is about 60-120 bars (a minority of the training windows are flat); a test that fewer than half of the training windows are fully constant and that the case's metrics differ from control. (2) The variance checks are 'not evaluated' below an n_eff threshold (stated in v2) and when the baseline is non-finite or absurd (tests). (3) max_variance_nll is dropped or expressed in scaled units. (4) configs/stability_thresholds_v2.yaml with every change's rationale and the stored-run evidence, committed in its own commit BEFORE any real harness run; the harness takes the file by name; v1 stays unchanged and still loadable (a test that v1's sha256 is still 0b706aa2...). (5) The expected n_eff per case and profile is listed in the file or the REPORT. (6) Fast suite, ruff.
- **source:** qa-deep on NT-038 (2026-10-07)

### NT-188

**Claim lock residues: two ordering seams for the tests, an atomic sentinel write, release() ownership and retry, crash leftovers, docstring**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/experiments/claims.py, tests/test_sweep.py
- **depends on:** NT-183 (done)
- **why:** QA of NT-183 (2026-10-07), P3: (1) tests: add a seam between the stale verdict and the sentinel and one between the sentinel and the replace, so that the mutants 'remove the sentinel before the replace' (12 of 300 chaos rounds bad) and 'unlink and create instead of replace' (12 of 300 rounds with no winner) and 're-verify before taking the sentinel' (77 of 300) fail a TEST, not only the chaos stress; (2) `_sentinel_dead`: an empty, old sentinel of a LIVE taker (json.dump buffered, the file stays empty until close) is reaped as dead after 30 s: write the sentinel atomically (temp file plus os.link) or judge an unreadable sentinel by its pid; (3) release() checks no ownership and on Windows swallows PermissionError, so a live claim lingers until the process exits: retry briefly and unlink only when the content is still the caller's own pid and start time; (4) `.lock.new-*` and `.lock.takeover.dead-*` leftovers of a crash are never reaped (harmless: they do not match `<key>.lock`); (5) the module docstring says the run store rejects a duplicate run id (NT-182): wrong for a same-scenario duplicate, which the runner stores as `<name>-2`.
- **acceptance:** (1) The two seams and tests that fail on the three mutants. (2) The sentinel is written atomically or judged by pid (test). (3) release() verifies ownership and retries on PermissionError (tests). (4) Leftovers older than a stated age are cleaned on the next claim. (5) The docstring is corrected. (6) Fast suite, ruff, the claim tests looped 50 times.
- **source:** QA of NT-183 (2026-10-07)

### NT-189

**Atomic-write follow-ups: the cross-process tests import the installed package; rebuild_index retry untested; _read_summary drops the recorded budget on a transient read error**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** tests/test_atomic_write.py (~30-57), src/neural_trade/experiments/store.py (rebuild_index ~259), src/neural_trade/experiments/sweep.py (_read_summary ~1301-1305), tests/
- **depends on:** NT-185 (done)
- **why:** QA of NT-185 (2026-10-07), P3: (1) the writer subprocess of the cross-process tests imports `neural_trade` from the INSTALLED package (the main checkout's src/), not the tree under test: in a worktree without PYTHONPATH both tests fail with ModuleNotFoundError, and after the merge they would silently test the main checkout's code: pass `env` with PYTHONPATH like `sweep._launch_env`; (2) store.rebuild_index's retry (store.py:~259) has no test (the mutation survives) and with 3 tight readers it still failed 4 of 20 times (CLI-only, never during a sweep); (3) existing before the item: `sweep._read_summary` turns any OSError/ValueError into `{}`, and `_save_progress`/`_write_summary` then rewrite sweep.json WITHOUT `launches` (the recorded pre-launch budget), `space`, `mode`: a transient read failure would silently drop the budget record: keep the last good document in memory or raise.
- **acceptance:** (1) The cross-process tests set PYTHONPATH to the tree under test (a test that fails in a worktree without PYTHONPATH on the old code). (2) A test for rebuild_index's retry. (3) _read_summary keeps the last good document (or raises) and never rewrites sweep.json without launches/space/mode (a test with an injected read failure). (4) Fast suite, ruff.
- **source:** QA of NT-185 (2026-10-07)

### NT-190

**Stability harness v2 follow-ups: fuzz_jumps expected outcome, the tiny profile's variance-head blind spot, two test gaps, the baseline bound, dry-run n_eff**

- **status:** todo
- **priority / type / role:** P2 / polish / implementer
- **area:** src/neural_trade/experiments/stability.py, src/neural_trade/cli.py (stability --dry-run), configs/stability_thresholds_v3.yaml (only if the owner wants it), tests/test_stability_harness.py
- **depends on:** NT-187 (done)
- **why:** QA of NT-187 (2026-10-07): (1) P2, NT-051 risk (a forecast QA could not measure: a reference control + fuzz_jumps cell timed out on CPU in the per-term probe): `fuzz_jumps` on tiny already scores scaled NLL 7.19/6.80/6.27 against the limit 8 (the training spikes x4 and x0.25 inflate every sigma against the test block; its constant baseline is equally inflated, scaled about 6.9, near the 'absurd' bound 8): on reference (n_eff 150/100/75) it will be judged and may FAIL variance_nll by design or switch the over-baseline checks off: the kind of by-design outcome NT-187 removed for fuzz_constant: NT-051's SPEC states the expected outcome before GPU time, or the first GPU cell checks it; (2) under v2 the tiny profile judges NO variance check (the cap run and sigma x0.03-30 heads pass tiny under v2; v1 caught them): a lower scaled-NLL gate (healthy tiny scaled NLL is 1.4-2.0) would keep coverage: a v3 matter, v2 is frozen; on reference an h2-only break (sigma about x0.3, n_eff 75) is not judged; (3) tests: the scaled-NLL half of gate 9b is not pinned (mutation M3 survives), no v2 test with a NaN/inf variance head (M12: a NaN head mapped to -inf would pass); (4) `_variance_checks_v2` reports 'absurd baseline' before the n_eff reason, and a healthy 240-bar baseline reaches 8.33 scaled (tiny wide h2): the bound 8 sits only 2.3x above stored values; (5) `stability --dry-run` prints no n_eff per cell; (6) a flaky slow test (test_the_fuzz_cases_change_the_epoch_metrics_against_the_control_in_a_real_tiny_run) failed once under memory pressure.
- **acceptance:** (1) The SPEC of NT-051 (not this item) carries the fuzz_jumps expectation; this item adds a reference-profile dry n_eff/expectation table for every case to the REPORT template and the dry run (5). (2) Tests pinning the scaled-NLL n_eff gate and a NaN/inf head under v2. (3) The baseline-guard message order (n_eff first) and a documented bound rationale. (4) A v3 file ONLY if the owner decides the tiny blind spot matters (a new frozen file, named in a SPEC before GPU time). (5) Fast suite, ruff.
- **source:** QA of NT-187 (2026-10-07)

### NT-191

**Stability harness before NT-051: a probe-off default with probe-on re-runs of failing cells, a non-verdict class, dry-run and CSV fixes**

- **status:** done (2026-10-08): merged as 844c8fd (nt-191, implementer Sonnet + repair 1 Sonnet + repair 2 Opus). QA history: Opus qa FAIL on 29c0229 (the slow probe-invariance test failed: nll_loss differs by 1 float32 ULP), Opus qa FAIL on 35aaf64 (mutation M6 survived), qa-deep PASS on 3bbee26 (narrow re-QA of the repair-2 delta). Delivered: `neural-trade stability --probe off|on|failed` (default failed on the reference profile, off on tiny: failing cells are re-run once with the probe, the first run's verdict counts), `--max-probe-reruns` (default 10; the cost basis is the PROBE_EVERY 5 time, so NT-051's SPEC states its own measured cost), a NOT A VERDICT class (resource errors, Windows lock errors WinError 5/32/33; setup errors stay verdicts), `--retry-non-verdict`, exit codes 0 / 1 verdict failure / 2 non-verdict cells left / 64 refused, `--dry-run` honouring seeds and thresholds with n_eff per case, transformed data CSVs ignored by git, RUNBOOK numbers (probe off 58 s against 777 s per reference cell on CPU). Thresholds v1/v2 byte-identical; the per-step path untouched. Fast 2411 passed on the merged head (-n 4), ruff clean. Honest limits: the 1-ULP nll_loss gap's cause is NOT established (a later probe-on run was bitwise equal); the verdict-read keys are bitwise equal. Follow-ups: NT-197 to NT-201.
- **priority / type / role:** P1 / feature / implementer
- **area:** src/neural_trade/experiments/stability.py, src/neural_trade/cli.py (`stability` only), .gitignore (one line), tests/test_stability_harness.py, docs/RUNBOOK.md
- **depends on:** NT-187 (done)
- **why:** QA review of the NT-051 SPEC (2026-10-07): (1) the per-term gradient probe costs about 12x a reference-profile cell (CPU: 777 s with it, 58 s without, identical numbers; about 650 s is host-side graph tracing that a GPU run also pays), so 45 cells would be 3.8 / 7.5 / 10 GPU-hours (the SPEC said 2.7-5.1), over the 3 h cap at every point; (2) the harness fills `blamed` only from the UnstableTrainingError message, masked-term counters (0 in strict mode) or a failing `term_gradient_share` (which cannot fail: report-only in v2), so every score or variance failure shows '-'; (3) `neural-trade stability` has no `--retry-failed`, a crash (OOM, MemoryError) is recorded as an ordinary verdict FAIL (`run_completed`) and the command exits 1 when any case fails; (4) `--dry-run` silently ignores `--seeds` and `--thresholds`; (5) each data case writes a 3.2 MB transformed CSV under runs/stability/<id>/data/ that `.gitignore:57` (`!runs/**/*.csv`) tracks (8 data cases, about 26 MB).
- **acceptance:** (1) A harness option `--probe off|on|failed` (default `failed` for the reference profile): every cell runs with the per-term probe OFF; a cell that FAILS a verdict check is re-run once with the probe ON (PROBE_EVERY 1 on its first epochs) to attribute the blame; the REPORT lists both runs per such cell; the thresholds and every verdict check are unchanged and identical with the probe on or off (test: the same cell's verdict fields equal on both, the probe never changes training: assert bitwise-equal epoch metrics on the tiny profile). `on` = today's behaviour. (2) The REPORT's `blamed` for a failed cell comes from the probe re-run (the largest probe share of the epoch whose shares sum to 1, labelled 'probe sample') or the error text, else '-' with the reason; data and fault cases have no failing region by design: state it in the REPORT. (3) A non-verdict class: a cell whose error type is ResourceExhaustedError, MemoryError, OSError or a worker crash is `NOT A VERDICT` (reported as such, excluded from pass/fail counts), `--retry-non-verdict` re-runs only those cells as a new launch and the case verdict uses the re-run (both listed); UnstableTrainingError and any check failure stay verdicts; the exit code is 1 only for a verdict failure, 2 for non-verdict cells left, 0 otherwise. (4) `--dry-run` honours `--seeds`, `--thresholds` and prints the planned cells with n_eff per horizon and the probe mode and the profile's step count. (5) The transformed data CSVs are written under an ignored path (or `.gitignore` excludes `runs/stability/*/data/`), their sha256 stays in each cell's meta.json (test). (6) Measured numbers in the RUNBOOK section for the harness (CPU per-cell time with and without the probe: 58 s / 777 s). (7) Tests for each point; fast suite (`-n 4`), `-m stability` serial, ruff.
- **source:** QA review of the NT-051 SPEC (2026-10-07)

### NT-192

**The per-term probe fires once per 6-step cell and its epoch mean divides the shares by the number of epochs**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/training/custom_model.py (~776 vs ~808), src/neural_trade/experiments/stability.py (~431-439), tests/
- **depends on:** NT-191
- **why:** QA review of the NT-051 SPEC (2026-10-07): `optimizer.iterations` is incremented before the `tf.cond` (custom_model.py:776 vs :808), so with PROBE_EVERY 5 and 6 steps the probe fires once, at iteration 5, in epoch 3; epochs 1-2 log 0 (`_Accum` mean 0/max(0,1)) and `_probe_shares` averages over the epochs, so every share is divided by 3 and `term_gradient_share` can never exceed 1/3 on 14 of the 15 reference cases (horizons_5_60_240 has 24 steps and probes 4 times). It is report-only in v2, but NT-098 (gradient shares of the loss terms) and the harness's blame depend on it. Touches the per-step training path (D-018).
- **acceptance:** (1) The probe cadence counts steps of the CURRENT epoch (or fires at the first step of every epoch plus every PROBE_EVERY): every epoch with at least one step logs a probe sample; (2) `_probe_shares` averages over the epochs that probed, and a test with a 2-steps-per-epoch cell shows the shares sum to 1 in every epoch; (3) with PROBE_GRADIENTS off nothing changes: golden_nt117 455/455 and the same epoch metrics bitwise; with it on, the training is unchanged (probe is read-only: a bitwise test); (4) sec_per_step with the probe OFF is not worse (D-018: report a short CPU micro-timing before/after); (5) fast suite, `-m stability`, ruff.
- **source:** QA review of the NT-051 SPEC (2026-10-07)

### NT-193

**The purge gap ignores past-delta lags that reach beyond LOOKBACK (D-034's W must be the longest lag, not LOOKBACK)**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/data/splits.py, data/plan.py (the gap), core/config.py (validate), tests/test_purge_rule.py or tests/test_data_processor.py
- **depends on:** NT-041
- **why:** qa-deep on NT-041 (2026-10-07): the purge gap is `LOOKBACK + max(H)` bars (80 at the reference), but a past-delta feature with a lag >= LOOKBACK (SKIP_LAGS, EXTENDED_TREND periods >= LOOKBACK) reads bars before the window, so an input of a later block can read a training-label bar. D-034 defines the gap as max(2 max(H), W + max(H)) with W 'the longest finite window any consumer reads': W must be max(LOOKBACK, longest lag + 1). It predates NT-041 and is repeated in the `timed` layout. At the reference (lags below the window) nothing changes.
- **acceptance:** (1) W = the longest window or lag any consumer reads (a function used by both the `tscv` and the `timed` layouts); (2) the gap grows only when a lag exceeds LOOKBACK, so every reference scenario is unchanged (golden 455/455; spec/settings/config hashes of all committed scenarios and their block timestamps unchanged: a test); (3) a test with EXTENDED_TREND_PERIODS 120 and LOOKBACK 60: no later-block input bar reads a training-label bar (the purge-rule test pattern of NT-066/D-034), failing before the change; (4) `Config.validate` refuses a gap smaller than W + max(H). (5) Fast suite, ruff.
- **source:** qa-deep on NT-041 (2026-10-07)

### NT-194

**Remaining '$' and 'dollars' labels outside the visualization package**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/evaluation/report.py (~721-772), src/neural_trade/notebook/backtest_ui.py (~103-119, 391, 393), notebook/calibration_ui.py (~98), scripts/notebooks/build.py (~165), core/config.py (~730 help text), tests/
- **depends on:** NT-041
- **why:** qa-deep on NT-041 (2026-10-07): the markdown report's rows `RMSE ($)`, `MAE ($)`, `mean predicted/realised ($)`, `CRPS ($)`, `width ... ($)` and `## Price heads (dollars)`, the backtest explorer's `avg win ($)` labels, calibration_ui and notebook 01's markdown still say dollars while the figures now name the quote currency (USDT). The report has no Config in scope.
- **acceptance:** (1) The report takes the quote currency from the frame/meta (setup.quote_currency; default USDT) and prints it; golden/markdown tests updated; stored reports unchanged; (2) the explorers and the generator text name the quote currency; (3) a test finds no '$' currency label in these files (an AST scan like the visualization one); (4) notebooks regenerated through build.py and executed in the lead's routine. (5) Fast suite, ruff.
- **source:** qa-deep on NT-041 (2026-10-07)

### NT-195

**Make the `timed` layout (7/2/2/5 days, folds at dates or spacing) the default?**

- **status:** dropped (2026-10-08): the owner withdrew the question ('не важно убери вопрос'); `tscv` stays the default, `timed` stays opt-in (D-066, the lead's reading). A later owner request reopens it.
- **priority / type / role:** P2 / decision / owner
- **area:** docs/DECISIONS.md, then an implementer item
- **depends on:** NT-041
- **why:** NT-041 criterion (6) asks for a 7-day training block by default; today's default layout `tscv` cuts a capped sequence set into fractions (the train block is about 25 days on the bundled file). Making `timed` the default moves every run's blocks: a golden re-record, test churn in the data and engine tests, every stored scenario's identity changes (new defaults), and on the 30-day bundled file 30-day spacing gives ONE fold (7+2+2+5 days plus gaps = about 16 days), so CI loses its multi-fold layout unless N_FOLDS or the spacing changes.
- **acceptance:** The owner decides: (a) keep `tscv` the default and `timed` opt-in (recommended until NT-050 and NT-051 are through: no stored number moves); (b) switch the default after NT-050 with a golden re-record and a new identity epoch; (c) never. A DECISIONS entry records it; close NT-041 (6) as 'met for timed' with an amended text.
- **source:** qa-deep on NT-041 (2026-10-07)

### NT-196

**NT-041 residues: hole exits get their own reason, rescore skips an exposure configuration over a break, a test for the engine's break, SKIP_LAGS in minutes, fold roles**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/strategy/backtest.py (~284), experiments/rescore.py, experiments/leaderboard.py (~588-597), models/gru_attention.py (SKIP_LAGS ~24), data/plan.py, tests/
- **depends on:** NT-041 (done)
- **why:** qa-deep on NT-041 (2026-10-07), P2/P3: (1) no test that `run_backtest` closes a position at a break (the mutant 'break ignored in run_backtest' survives; tests/test_nt041_repair.py:~246 checks only Bars); (2) hole exits reuse the reason 'EOW': give them 'HOLE', and optionally fill at the next real bar's open to keep the next-open convention; (3) a strategy study that includes an exposure strategy (vol_target, net_edge_kelly) aborts the whole rescore with a ValueError when any cell's block has a break: skip that configuration x cell instead; (4) `_spec_config_profile` falls back to the `overrides:` only when a stored spec's base_config cannot be resolved, so costs set in a base_config YAML would read as 0 (leaderboard.py ~588-597), untested; (5) D-045 amendment not done: `SKIP_LAGS` is hard-coded in bars (gru_attention.py:24) and learned periods are not reported in minutes; (6) D-037 amendment not done: no dev/judgement fold roles and no refusal of overlapping judgement folds in the plan; (7) a `timed` spacing shorter than a fold gives overlapping folds without a warning, the screen-mode refusal message is generic (processor.py ~240); (8) no test of the fingerprint cache invalidation (the mutant survives; the code does invalidate); (9) analytics_direction CI_BLOCK and analytics_confidence's default BLOCK stay 80.
- **acceptance:** (1)-(4) a test per point; (5) SKIP_LAGS configured in minutes, converted by the bar size, with the reference unchanged (golden); (6) fold roles recorded in the plan and a refusal for an overlapping judgement fold (test); (7) a warning and a specific message; (8) a cache-invalidation test; (9) the two constants read the report's block. (10) Fast suite, ruff.
- **source:** qa-deep on NT-041 (2026-10-07)

### NT-197

**The stability harness reads a relative CSV_PATH from the working directory in `write_case_data`**

- **status:** done (2026-10-08): lead-verified (D-060), merged as e8a0cca (nt-197 e941bea, implementer Sonnet). write_case_data reads the CSV through resolve_data_path; a test runs a data case from a directory without the bars file; mutants M18b and the old reader both fail the new test. Fast 2413 passed + 1 skipped (-n 4, on the merge base 5ceda1c), ruff clean.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/stability.py (~452), tests/test_stability_harness.py
- **depends on:** NT-191 (done)
- **why:** qa-deep on NT-191 (2026-10-08): `write_case_data` calls `pd.read_csv(csv)` on the path as given; with a relative CSV_PATH and a working directory without the file every data-transform case crashes after the launch directory is created (an orphan `stability/<id>/`, an uncaught error through the CLI instead of exit 64). The new pre-check resolves the path, this reader does not.
- **acceptance:** (1) The reader uses `resolve_data_path` like the loader; (2) a test: run from a directory without the bars file with the default relative CSV_PATH, a data case runs; (3) M18b (the pre-check using is_file() without the project-root resolution) is killed by a test; (4) fast suite, ruff.
- **source:** qa-deep on NT-191 / the CI red of 99e5733 (2026-10-08)

### NT-198

**A test for the first run's own verdict file and index row after a passing probe re-run**

- **status:** done (2026-10-08): lead-verified, merged as e8a0cca. A test asserts the first run's own stability_verdict.json (passed false, primary) and index row (stability/passed 0) after a passing probe re-run; mutant M6e fails it.
- **priority / type / role:** P2 / polish / implementer
- **area:** tests/test_stability_harness.py
- **depends on:** NT-191 (done)
- **why:** qa-deep on NT-191 (2026-10-08): mutation M6e survives (the first run's `stability_verdict.json` overwritten with the re-run's verdict flips the index's `stability/passed` of that run to 1; 95 tests still pass). The code is correct (checked on the real tiny path).
- **acceptance:** (1) After a passing re-run the first run's `stability_verdict.json` says passed false, kind primary, and its index row `stability/passed` is 0; the re-run's says true, probe_rerun; (2) M6e is killed by the test; (3) ruff.
- **source:** qa-deep on NT-191 / the CI red of 99e5733 (2026-10-08)

### NT-199

**The runner records the winerror; AtomicReplaceError and deterministic WinError 5 are classified**

- **status:** done (2026-10-08): lead-verified, merged with NT-202. The runner stores `winerror`; AtomicReplaceError is a non-verdict; `replace_with_retry` raises ReadOnlyTargetError (a setup error: a verdict) at once for a read-only target; a setup-error cell gets no probe re-run and no blame and does not use the cap; RUNBOOK rewritten. Documented limit: an ACL denial still looks like a lock (AtomicReplaceError, non-verdict). Mutations killed. Follow-up thought: grep other tests for rel=1e-5 on tiny shares (the unseeded init makes them init-dependent).
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/experiments/runner.py (~338), experiments/stability.py (~145-165), utils/atomic.py, tests/
- **depends on:** NT-191 (done)
- **why:** qa-deep on NT-191 (2026-10-08): (a) a lock hit by `open()` gives PermissionError [Errno 13] with no WinError code and counts as a verdict; the runner stores only the type and message; (b) `AtomicReplaceError` (NT-185, after 20 retries) is classed as a verdict; (c) WinError 5 also covers deterministic denials (os.replace onto a read-only file), so a persistent setup error is NOT A VERDICT and every retry exits 2; (d) a setup-error cell (FileNotFoundError) still gets a probe re-run and a loss-term blame; (e) the RUNBOOK sentence about lock violations over-reaches.
- **acceptance:** (1) The runner's error dict carries `winerror` (getattr) and stability reads it; (2) AtomicReplaceError is non-verdict; (3) a deterministic denial is told apart (the message or a read-only check) or the RUNBOOK states the limit; (4) a setup-error cell gets no probe re-run and no blame; (5) the RUNBOOK wording corrected; tests for each; (6) fast suite, ruff.
- **source:** qa-deep on NT-191 / the CI red of 99e5733 (2026-10-08)

### NT-200

**Audit of hard-coded or platform-default integer dtypes (int32 on Windows, int64 on Linux)**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** src/neural_trade/data/, strategy/, experiments/ (grep np.arange, astype(int), dtype=int, np.int32), tests/
- **depends on:** NT-041 (done)
- **why:** CI was red on 99e5733 because NT-041 hard-coded anchor_bar as int32 while the reference path returns the platform int (5f696e3 fixed it). Local suites and QA ran on Windows only, so a platform-dtype difference is invisible there.
- **acceptance:** (1) The list of places where an array's integer dtype is hard-coded or the platform default and a stored artifact, a golden array or a test compares it; (2) each is made explicit (int64 for new code that is not stored on the Windows path) or documented, with the golden unchanged on Windows (455/455 + the stored arrays); (3) a test that runs a dtype-sensitive comparison with the other platform's default (monkeypatching np.arange is not enough: assert the dtype by construction); (4) fast suite, ruff.
- **source:** qa-deep on NT-191 / the CI red of 99e5733 (2026-10-08)

### NT-201

**NT-191 doc and test residues**

- **status:** done (2026-10-08): lead-verified, merged as e8a0cca, except (3): the cap default is recomputed from NT-051's measured per-re-run cost (NT-051's REPORT states it). Items (1) and (2) are the tolerance wording (2 to 4 float32 ULP) and the _winerror docstring.
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/experiments/stability.py (~1067-1082, `_winerror` docstring), tests/test_stability_harness.py (~1470), docs/RUNBOOK.md
- **depends on:** NT-191 (done)
- **why:** qa-deep on NT-191 (2026-10-08): (1) the RUNBOOK and test text say 'within 2 float32 ULP' but the tolerance 2*eps*max(|x|,1) is 2 to 4 ULP of x; (2) the `_winerror` docstring says the code is what str(OSError) starts with but the regex searches anywhere in the message; (3) the cap's default of 10 rests on the PROBE_EVERY 5 cost.
- **acceptance:** (1) the wording says what the tolerance is; (2) the docstring matches the regex; (3) when NT-051 has measured the per-re-run cost, the default is recomputed from it (NT-051's REPORT); (4) ruff.
- **source:** qa-deep on NT-191 / the CI red of 99e5733 (2026-10-08)

### NT-202

**tests/test_eval_metrics.py::test_direction_skip_share_matches_a_direct_numpy_computation fails alone on CPU (rel 1e-5 on a value of 3.6e-4)**

- **status:** done (2026-10-08): lead-verified (D-060), merged as the nt-202 merge (head 07594ed). The failure was an unseeded model initialisation: with some draws `tower_share` is tiny and the relative 1e-5 tolerance is below the float32 noise of the logits (seeds 69, 71, 158 fail the old check; 7 of 7 runs on this tree passed). The test now seeds 71 and compares with an absolute tolerance 1e-6; the code (float64 after predict) is right. Fast 2472 passed + 1 skipped on the merged head.
- **priority / type / role:** P2 / bug / implementer
- **area:** tests/test_eval_metrics.py (~699)
- **depends on:** -
- **why:** QA of NT-124 (2026-10-08): deterministic failure on remediation/plan d55f8a8 when run alone, on CPU; the fast suite and CI pass (order or float32 accumulation). The tolerance is relative 1e-5 on a share of 3.6e-4 (cancellation).
- **acceptance:** (1) Find why it passes in the suite and fails alone (a float32 sum order, a fixture, a default); (2) a tolerance by absolute error scaled to the sum's magnitude, or the numpy reference computed in float64 the same way as the code; (3) the test passes alone, in the suite and in a different order (-p no:randomly if used, then `pytest -n 4`); (4) ruff.
- **source:** QA of NT-124 (2026-10-08)

### NT-203

**Lower-bound temperature fits: flag as 'no usable direction signal' (D-066 literally) or as their own state, not gated?**

- **status:** todo
- **priority / type / role:** P2 / decision / owner
- **area:** docs/DECISIONS.md, calibration/temperature_scaling.py (~117-119), calibration/pipeline.py
- **depends on:** NT-124
- **why:** QA of NT-124 (2026-10-08): the NLL is convex in s = 1/T. At the upper bound (T = 1000) the head carries no positive information, so 'none' is right. At the lower bound (T = 0.01) the NLL is still falling: the head is more informative than its tiny logits say. A synthetic under-confident head with real signal (logit sd 0.002 / 0.003, held-out AUC 0.638 / 0.745) fits at the lower bound and would be switched off: the gate depends on the logit scale, not on the signal; the same signal at sd 0.01 fits T = 0.0203 and trades. No stored run is known to reach the lower bound (not surveyed). D-066 says 'a bound is reached', so NT-124 flags both bounds.
- **acceptance:** The owner decides: (a) keep both bounds 'none' (D-066 as written; simplest; may switch off a real under-confident signal); (b) only the upper bound is 'none', the lower bound is its own reported state ('under-confident, T capped'), not gated, with a possible-leak warning when the cal block is separable (recommended by QA); (c) (b) plus T_MIN lowered to 1e-4. A DECISIONS entry records the answer; an implementer item follows.
- **source:** QA of NT-124 (2026-10-08)

### NT-204

**Residues of NT-124: no-signal marker in predict_last/predict_frame/CLI predict output; the online calibrator warm start**

- **status:** done (2026-10-08): merged as 043c845 (QA Sonnet PASS). predict_last, PredictionBatch.to_frame/predict_frame/CSV and the CLI predict carry a per-horizon direction_signal (ok / none / n/a without a pipeline; columns only when a pipeline is applied) and the CLI warns on 'none' horizons; OnlineTemperatureCalibrator's warm start is clamped to [T_min, T_max] (T = 1000 starts at 10); tests/test_legacy_bundle.py drops the new columns before comparing with the base-commit reference (numbers unchanged). Fast 2466 passed + 1 skipped on 559269a.
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/serving/predictor.py (~159-179), cli.py (predict), calibration/pipeline.py (~243), calibration/online_calibrator.py
- **depends on:** NT-124
- **why:** QA of NT-124 (2026-10-08): (1) `predict_last`, `predict_frame` and the CLI `predict` JSON show the calibrated P(up) (about 0.5) with no no-signal marker; (2) the pipeline warm-starts the OnlineTemperatureCalibrator at T = 1000 while its own clamp is [0.1, 10] (the clamp applies only on update, the first update jumps to 10); nothing in src or scripts calls the online path today.
- **acceptance:** (1) the three outputs carry `direction_signal` per horizon and the CLI prints it; (2) the warm start is clamped or the status refuses to start at a bound; tests; (3) fast suite, ruff.
- **source:** QA of NT-124 (2026-10-08)

### NT-205

**The calibration explorer says a refit 'reproduces the served pipeline' and hides the saved curve when the refit and the saved pipeline differ (runs calibrated before NT-124)**

- **status:** done (2026-10-08): merged as 043c845 (nt-205 037a03a; implementer Sonnet; QA Sonnet PASS on the real pre-NT-124 reference run). `CalibrationExplorer.reproduces_saved()` (equal settings, equal direction_signal(), temperatures within 1e-3 relative); the saved curve is drawn whenever it is false; the status text says 'differs from the saved pipeline'. On run 20261003T225052Z-91fa363-11993eec the refit gives T = 1000 / none while the saved T is 1.94 / 2.06 / 1.75 / ok: the figure shows raw, calibrated and the saved dash-dot curve, the subtitle 'calibrated n/a (no direction signal), saved 0.034'. Notebook 04 executed and looked at (commit after the merge). 9 mutations killed.
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/notebook/calibration_ui.py (~213, ~228-254), tests/
- **depends on:** NT-124
- **why:** qa-deep on NT-124 (2026-10-08): on a run calibrated before NT-124 (the reference run) a refit with the saved settings gives T = 1000 ('none') while the saved T is about 1.9-2.1 ('ok'). The status text still says 'the run's saved settings (reproduces the served pipeline)' and, because the settings match, the saved curve is not drawn in the reliability figure, so the figure hides a saved P(up) that does differ from the refit; the comparison table shows the mismatch, so figure and table contradict each other. Also (P3) the 'saved' branch of `ece_na` in `figures()` has no explorer-level test (mutation X2 survives).
- **acceptance:** (1) The status text and the figure compare the refit and the saved pipeline by their fitted temperatures and signal states, not by the settings alone: when they differ the saved curve is drawn and the text says they differ; (2) a test with a saved pipeline at T ~ 2 and a refit at the bound; (3) a test for the saved branch of ece_na; (4) notebook 04 is regenerated through build.py and executed by the lead; fast suite, ruff.
- **source:** qa-deep on NT-124 (2026-10-08)

### NT-206

**A passing probe re-run still blames a loss term for the first run's FAIL**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/experiments/stability.py (~1157, `_attribute`), tests/test_stability_harness.py, docs/RUNBOOK.md
- **depends on:** NT-191 (done)
- **why:** qa-deep on the NT-051 SPEC (2026-10-08): `_attribute` takes the re-run's probe sample whether or not the re-run passed. With HarnessFake({'control': 'probe_fixes'}) and `--probe failed` the first run FAILs and the re-run PASSes, yet REPORT.md, the failures list and verdicts.json name 'crps (probe sample, one batch)'. The blame of a failure that was not reproduced is not evidence. The NT-051 SPEC overrides it in its own REPORT until this is fixed.
- **acceptance:** (1) When the re-run passes, no term is blamed: the REPORT row says 'failure not reproduced on the re-run; no blame', verdicts.json carries `blamed: null` and a reason; (2) a test with the probe_fixes fake (fails before the change); (3) a re-run that also fails still blames its probe sample; (4) fast suite, ruff.
- **source:** qa-deep review of the NT-051 SPEC (2026-10-08)

### NT-207

**Stability harness residues from the NT-051 SPEC review**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/experiments/stability.py (~663-664), run_context.py (~64), training/callbacks.py (~372), cli.py (~402-404), configs/stability_thresholds_v2.yaml header (frozen: document elsewhere), docs/RUNBOOK.md
- **depends on:** NT-191 (done)
- **why:** qa-deep on the NT-051 SPEC (2026-10-08): (1) a re-run verdict's blame taken from the report-only `term_gradient_share` epoch mean is labelled 'probe sample, one batch'; (2) harness cells write weights.h5 (2.9 MB per cell, git-ignored) although `save_artifacts` is false, on a nearly full D:; (3) any ValueError raised mid-run (for example RunIdCollision at index sync, store.py ~208) exits 64 'nothing ran' after cells trained; (4) the v2 thresholds header names 5 scenarios but its 96 runs and 288 scores come from all 15 stored scenarios (the file is frozen: record the correction in RUNBOOK or the SPEC, not in the file); (5) nothing stops a second `--cases X` launch giving a second primary verdict for a seed (a check or a warning).
- **acceptance:** (1) the label says what the number is; (2) harness cells write no weights (or a documented switch), golden and stability tests unchanged; (3) 64 only when nothing trained, a mid-run error has its own exit code and message; (4) the correction recorded; (5) a launch that repeats a (case, seed) already holding a primary verdict in the store is refused or warns, with a test; (6) fast suite, `-m stability` serial, ruff.
- **source:** qa-deep review of the NT-051 SPEC (2026-10-08)

### NT-208

**Write each stability verdict as its cell finishes (verdicts.json and the REPORT only after all cells today)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** src/neural_trade/experiments/stability.py (~981, ~1117), docs/RUNBOOK.md, tests/test_stability_harness.py
- **depends on:** NT-191 (done)
- **why:** qa-deep on the NT-051 SPEC (2026-10-08): `_judge(_run_spec(...))` judges a launch only after all its cells; a killed or timed-out launch loses `verdicts.json` and REPORT.md although every primary cell already has `stability_verdict.json` (written at ~981 before any probe re-run). Writing each case's verdict as its cell finishes makes the budget kill rule of the NT-051 SPEC cheap and a crash recoverable.
- **acceptance:** (1) after each primary cell finishes, an append-only `verdicts_partial.json` (or the same file updated atomically) holds the verdicts so far; (2) a launch killed after the primary phase can be reported from it (`--report-only <id>` or the retry reads it); (3) tests with a fake trainer killed mid-launch; (4) fast suite, `-m stability`, ruff.
- **source:** qa-deep review of the NT-051 SPEC (2026-10-08)

### NT-209

**The stability harness takes no dataset spec: window, horizons and bar size of a new setup cannot be run through it**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/experiments/stability.py, cli.py (stability), tests/
- **depends on:** NT-041 (done), NT-191 (done)
- **why:** QA of NT-044 (2026-10-08): `neural-trade stability --csv` on a 5-minute file is refused ('declared bar size is 1 minutes ...'); the harness has no --set or config flag and uses the Config defaults. D-026 says every new setup must pass the harness: unreachable for any non-1-minute setup. NT-052 covers the horizons only (through NT-042).
- **acceptance:** (1) the harness reads a dataset spec (a scenario/config YAML or --set KEY=VALUE for SYMBOL, BAR_MINUTES, WINDOW_MINUTES, HORIZON_MINUTES) and builds its profile cases on it; (2) the thresholds file is unchanged; the n_eff gates are computed from the spec; (3) a test on a 5-minute CSV with a 12-bar window runs the tiny profile (CPU) and the dry-run shows the spec; (4) the SPEC for any later setup names the spec; (5) fast suite, `-m stability`, ruff.
- **source:** QA of NT-044 (2026-10-08)

### NT-210

**Indicator periods in wall-clock minutes (NT-046 criterion 2 residue)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** src/neural_trade/core/config.py, indicators/, models/, tests/
- **depends on:** NT-041 (done), NT-046 (done)
- **why:** QA of NT-044 (2026-10-08): the indicator periods (MA_SPANS, MACD_SETTINGS, INDICATOR_FAMILIES and the rest) are still in bars. On 5-minute bars with a 60-minute window (12 bars) nearly every textbook period triggers 'above the period ceiling, the clip will move it' (8 warnings). NT-046's criterion 2 promised wall-clock periods once NT-041 exists, and NT-041 is done.
- **acceptance:** (1) The periods are configured in minutes (textbook periods stay as bars-at-1-minute defaults) and converted by the bar size like the window and horizons (DatasetSpec); (2) at the reference setup every period equals today's: golden 461/461 and the stored bundles unchanged; (3) on 5-minute bars the converted periods and their warnings are right (test); (4) a non-dividing conversion is refused naming the field; (5) fast suite, ruff.
- **source:** QA of NT-044 (2026-10-08)

### NT-211

**Docs tests: Config keys and CLI flags named in the guides exist; notebook 09 title says 'whole test block' while its analytics say 'dev block'**

- **status:** todo
- **priority / type / role:** P2 / polish / implementer
- **area:** tests/test_docs_guides.py, scripts/notebooks/build.py (notebook 09 title)
- **depends on:** NT-044
- **why:** QA of NT-044 (2026-10-08): mutations `Config.ADAPTIVE_INDICATORZ` and `--n-trial` (argparse accepts a prefix) survive test_docs_guides.py; and the executed 09_candidate_run.ipynb's trading dashboard title says 'whole test block' while its analytics say 'dev block' (not caused by NT-044). NT-044 repair 1 covers the two test mutations; this item is the notebook 09 label.
- **acceptance:** (1) the title and the analytics name the same block (the dev block when the ranking is on dev folds; the test block only where the test fold is meant); (2) notebook 09 regenerated through build.py and executed by the lead; (3) a test on the title text; (4) fast suite, ruff.
- **source:** QA of NT-044 (2026-10-08)

### NT-212

**Tests for the N-horizon rules that only run when N is not 3 (7 of 22 QA mutants survive)**

- **status:** todo
- **priority / type / role:** P2 / polish / implementer
- **area:** tests/test_horizons_n.py, losses/functions.py (~763-776 smoothness, ~1061 pnl_utility), training/lambda_calibration.py (52-72 `_role_value`, `_horizon_mean`)
- **depends on:** NT-042 (done)
- **why:** qa-deep on NT-042 (2026-10-09): the code is correct (408 numpy recomputations, 0 failures) but no test protects: target smoothness at N >= 4 (mutants: interior limited to h1, summed instead of averaged, wrong neighbour index), the calibration role mean/sum swap and the fixed /3 mean at N != 3, the gradient-mode role sum turned into a mean, and pnl_utility ignoring the configured HORIZON_STEPS. NT-052 will depend on them. The QA's numpy recomputation script is D:/nt/nt_qa/nt042_math.py and the mutants D:/nt/nt_qa/nt042_mutate.py (scratch, not in the repo).
- **acceptance:** (1) A numpy reference test per rule for N = 2, 3, 4, 5 (smoothness, role value/mean/sum in value and gradient modes, pnl_utility with HORIZON_STEPS other than the reference); (2) each of the 7 mutants is killed by a repo test (apply the mutants, show the failures, revert); (3) fast suite, ruff.
- **source:** qa-deep on NT-042 (2026-10-09)

### NT-213

**`model_analytics.variance_analytics` raises ZeroDivisionError on some configurations (also on the base commit)**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** src/neural_trade/visualization/ or evaluation/ (find `variance_analytics`), tests/
- **depends on:** -
- **why:** qa-deep on NT-042 (2026-10-09): the function raised ZeroDivisionError on the configurations of variants A (LAMBDA_VAC 0.05, soft-ECE, dir-align, vol, gradient calibration, probe, TRAIN_METRICS_EVERY 1, all physics lambdas 0.5) and C (linear_indicators, focal_dice, DIRECTION_SKIP off) in D:/nt/nt_qa/nt042_exact.py, on the base too. The traceback was not captured.
- **acceptance:** (1) Reproduce with those two configurations (the script is scratch: rebuild them from the description), capture the traceback; (2) fix the division (a guard that reports n/a, never a made-up number); (3) a test that fails before the change; (4) fast suite, ruff.
- **source:** qa-deep on NT-042 (2026-10-09)

### NT-214

**N-horizon residues: labels, defaults and unused constants still say h0/h1/h2**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** core/config.py (~316, ~408-410 field descriptions: regenerate configs/default.yaml and docs/guide/config-reference.md), visualization/analytics_tables.py (~717, ~720 row labels), visualization/aliases.py (~36), visualization/plotly_training.py (~135), training/callbacks.py (~471), notebook/control_panel.py (~54 DEFAULT_METRICS), experiments/screen.py (~93 HORIZONS), experiments/comparison.py (horizon rows sorted as strings), compare.py docstring, visualization/theme.py (~41), evaluation/leaderboard.py
- **depends on:** NT-042 (done)
- **why:** NT-042 author and qa-deep: (1) help text of LAMBDA_SHORT, LAMBDA_POINT, LAMBDA_LONG says h0/h1/h2 and LAMBDA_POINT has no effect at N = 2 without a warning; (2) 'delta shrink beta h0 / h1 / h2' and 'temperature h0 / h1 / h2' rows stay fixed at any N; (3) the live plot aliases h1 at N = 4 because the callback does not pass the primary (h2); (4) the control panel's DEFAULT_METRICS list h0-h2; (5) screen.HORIZONS unused; (6) comparison rows sort h10 before h2; (7) the h4 colour #e7298a is delta E 20.3 from OTHER_SERIES[1] #d55181 (matters at N >= 5); (8) NT-031's note 'each leaderboard row names its traded (primary) horizon' is not implemented.
- **acceptance:** Each point fixed with a test where it is behaviour (3, 4, 6, 8) and a docs regeneration (1; `scripts/` for config-reference); the golden unchanged; notebooks only if a figure text changes (the lead executes); fast suite, ruff.
- **source:** qa-deep on NT-042 (2026-10-09)

### NT-215

**DESK-0.2: Package skeleton and guards** (the full task text: docs/desk/TASKS.md row 0.2)

- **status:** done 2026-10-16 (merged c716c289; implementer Sonnet 5.5 medium, 1 session, 82fa004; QA Opus 5.5 medium: FAIL round 1 on one test-harness defect (the import guard's subprocess imported the editable install, not the worktree; fixed in b0f77cc8 with PYTHONPATH), all behavioural criteria met by QA's own evidence (10 planted-import mutations, precedence script, collect-id diff = exactly +9 tests); the repair is lead-verified (44 desk/layering/docs tests passed, ruff clean). Also changed by the lead after QA: the default paper account uses `research_zero` (QA: `binance_spot_taker` pre-decided open owner question 3; D-044). Full fast suite on the merged head: see STATUS. Follow-ups: NT-284.)
- **priority / type / role:** P1 / infra / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `src/neural_trade/desk/__init__.py`, `desk/config.py`, `pyproject.toml`, `.gitignore`, `docs/ARCHITECTURE.md`, `tests/test_layering.py`, `tests/conftest.py`, `tests/desk/conftest.py`, `tests/desk/e2e/conftest.py`, `tests/desk/network/conftest.py`
- **depends on:** none (the lead's step 0, this landing, is done); first item of lane A
- **why:** task DESK-0.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `python -c "import neural_trade.desk"` with `sys.modules` checked: no `tensorflow`, `fastapi`, `nicegui`, `ccxt` loaded (test); (2) `DeskSettings.load()` precedence env > yaml > defaults (test); (3) `test_nothing_imports_desk` passes and fails on a planted import (mutation shown in the report); (4) `test_docs_guides` passes with the new ARCHITECTURE row (format `| desk/ | ... |`, naming no path that does not exist yet); (5) the standard fast-suite command and `scripts/test_changed.py --run` stay green with the e2e and network directories skipped; (6) fast suite count unchanged except the new tests. Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-216

**DESK-0.3: Environment and CI (blocked until questions 0 and 4 are answered; lead installs, implementer writes the files): `requirements-desk.txt` = the A11 `desk` extra verbatim with the exact transitive versions the dry run resolves (nicegui==3.17.1, fastapi==0.143.2, starlette==1.7.0, uvicorn[standard]==0.54.0, pydantic==2.14.1, pydantic-core==2.50.1, python-socketio, python-engineio, aiohttp 3.14.x, orjson, ccxt==4.5.88 and its pins, ta==0.11.0, httpx==0.28.1; `desk-test`: playwright==1.64.0, pytest-playwright==0.10.0, pytest-asyncio) and `requirements-desk-ci.txt` (Linux CI pins); `.github/workflows/ci.yml` job `desk` as in A11 (changed-files guard, pytest with `--cov=neural_trade.desk`, `check_coverage.py --only desk`, Playwright step from DESK-4.2 on with `NT_DESK_E2E=1`); `unit` gets `--ignore=tests/desk` and `check_coverage.py coverage.json --skip desk`; `scripts/check_coverage.py` gains `--only`/`--skip` and `GATES["desk"] = 70`; RUNBOOK "Desk" section (install, dry run, run, traps)**

- **status:** todo
- **priority / type / role:** P1 / infra / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files named
- **depends on:** NT-215 (DESK-0.2)
- **why:** task DESK-0.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `pip install --dry-run -r requirements-desk.txt` output committed to `docs/desk/env_dry_run.txt` shows no change to numpy, protobuf, tensorflow, keras, h5py; (2) `python -c "import neural_trade, nicegui, fastapi, ccxt, ta, tensorflow"` succeeds in `nt` and `scripts/golden_run.py verify` against the current golden record passes (lead's log in the item); (3) CI `desk` and `unit` jobs green on the pushed head; `unit` wall time within noise of the previous run Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-27):** unblocked by D-068 (2026-10-27): the install is DONE in `D:/nt/desk_venv` (created with --system-site-packages from the nt interpreter; nt untouched); the exact local pins are `pip list --local` of that venv (a copy: `docs/desk/env_dry_run.txt` has the dry-run) ; the item writes requirements-desk.txt and requirements-desk-ci.txt, the pyproject extras, the CI jobs, check_coverage --only/--skip and the RUNBOOK 'Desk' section; every desk test that needs fastapi, nicegui or ccxt runs with the venv python and uses importorskip so it skips in `nt`.

### NT-217

**DESK-0.4: Domain model, bus, clock, params: `desk/core/model.py` (A4 dataclasses, enums, the complete status-edge list, `is_closed`, JSON (de)serialisation helpers), `desk/core/params.py` (C1 `ParamSpec`, `params_schema`, `validate_params`), `desk/core/bus.py`, `desk/core/clock.py`**

- **status:** done 2026-10-16 (merged 75c70cfd; implementer Sonnet 5.5 medium 591db3c then repair 02ba438; QA Opus 5.5 medium: FAIL round 1 on tests that did not pin the contract (a swapped status edge and dropped JSON fields survived); repair lead-verified by re-running the swap mutation, 5 tests fail now; fast suite on the merged head 2818 passed, 1 skipped, 7 min 54 s. Follow-ups: NT-285.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/{model,params,bus,clock}.py`, `tests/desk/test_core_model.py`, `test_params.py`, `test_bus.py`
- **depends on:** NT-215 (DESK-0.2)
- **why:** task DESK-0.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) the A4 status-edge list tested exhaustively (every listed edge accepted, every other edge raises `IllegalTransition`, the `late_fill` exception edge included); (2) `Order/Fill/Position/AccountState` round-trip through `to_json/from_json`; (3) bus delivers in subscription order and unsubscribe works; (4) `SimClock.set` monotonic check raises on going back; (5) `validate_params` fills defaults and names the violated bound in its `ValueError` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-218

**DESK-0.5: Cost profiles and pure fill functions: `desk/core/costs.py` (`CostProfile` with `research_zero` and `binance_spot_taker` presets, per-side maths identical to `BacktestConfig.slip_rate/fee_rate`), `desk/core/fills.py` (C1)**

- **status:** done 2026-10-16 (merged after qa PASS on 6518c47: 24 own oracle cases against run_backtest bit-identical on prices, costs within 3.6e-15; 98,354 property fills inside the bar; 14 of 16 own mutants killed. Follow-ups: NT-285. Fast suite on the merged head: see STATUS.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/{costs,fills}.py`, `tests/desk/test_fills.py`
- **depends on:** NT-217 (DESK-0.4)
- **why:** task DESK-0.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) market fill price and costs equal `strategy/backtest.py` single-trade arithmetic for long and short at 0 and at 10/1/2 bps (numbers in the test); (2) limit touch/gap cases, stop trigger/gap cases, bracket tie `sl_first`/`tp_first`, all with hand-computed expected prices; (3) property test: fills never outside the bar's [low, high] except gap fills at the open Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-219

**DESK-0.6: Desk database: `desk/store/db.py` (sqlite, WAL, versioned migrations, repositories for every C4 table, read-once helpers)**

- **status:** done 2026-10-16 (merged 374fcb79; implementer Sonnet 5.5 medium 572a6cf then repair fccd2ec; QA Opus 5.5 medium: FAIL round 1 on a 'database is locked' race when processes open a fresh file together (10/10 trials) and a journal INSERT OR REPLACE bypass; repair lead-verified: racing test 5/5, the mutation without the retry fails it; fast suite on the merged head 2858 passed, 1 skipped, 11 min 31 s.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-0; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/store/db.py`, `tests/desk/test_db.py`
- **depends on:** NT-217 (DESK-0.4)
- **why:** task DESK-0.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) schema version 1 creates every C4 table; a second open is a no-op; (2) each repository round-trips its dataclass; (3) two processes (a subprocess in the test) write orders concurrently without error (WAL + busy timeout); (4) journal is append-only (update raises) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-220

**DESK-0.7: Market store: `desk/data/store.py` (A6: `write_bars`, `read_bars(symbol, tf, start, end, limit)`, `last_ts`, `ranges`, `resample`, `export_csv`, `gaps`)**

- **status:** done 2026-10-16 (merged after qa PASS on c237e5b: resample equal to resample_bars at 5/15/60 min on the bundled 43,500 bars with holes and a partial last bin; export fingerprint sha256 equal; 6 and 16 processes racing on a fresh file, 30 rounds, 0 failures; 7 of 8 own mutants killed. Follow-ups: NT-287; the provenance point is added to NT-221.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/data/store.py`, `tests/desk/test_market_store.py`
- **depends on:** NT-219 (DESK-0.6)
- **why:** task DESK-0.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) 5-minute resample of `synthetic_bars` equals `resample_bars(standardize_ohlcv(synthetic_bars, cfg), cfg)` with `cfg = Config(); cfg.RESAMPLE_MINUTES = 5` (same OHLCV values, same timestamps); (2) `export_csv` output passes `run_preprocessors(df, Config())` + `validate_ohlcv_frame(bar_minutes=1)` and `dataset_fingerprint` facts match (rows, first, last); (3) duplicate writes are idempotent; (4) gap detection matches `data.gaps.gap_flags` on a frame with holes Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-221

**DESK-0.8: Importers and CLI: `desk/data/importers.py` (repo CSV import through the neural_trade preprocessors, labelled source), `desk/cli.py` with `init`, `import-csv`, registered as `neural-trade desk` in `cli.py` through a lazy import inside the subparser builder**

- **status:** done 2026-10-16 (merged 1624bebe after qa PASS on 72e39de: real CLI import of the bundled CSV 43,500 bars, idempotent; token 256 bits, never overwritten; bad CSV cases exit 2 with nothing written; the long file (4.6M bars) imports in 26 s; 3 of 4 own mutants killed. Follow-ups: NT-288.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-0; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/data/importers.py`, `desk/cli.py`, `src/neural_trade/cli.py` (one subparser hook), `tests/desk/test_importers.py`, `tests/desk/test_cli.py` (lead 2026-10-16, QA of NT-220: also `desk/data/store.py` for provenance only: `sources` is deleted and re-derived on every write, so the provenance text of criterion 4 needs its own column or table that writes do not rebuild; keep the 569-line store otherwise unchanged and its 333 tests green)
- **depends on:** NT-220 (DESK-0.7)
- **why:** task DESK-0.8 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) importing the bundled CSV yields 43,500 bars with `src='repo:binance_btcusdt_1min_ccxt.csv'` (marker `data`); (2) `neural-trade desk init --home TMP` creates both sqlite files and the token; (3) `cli.build_parser` parses `neural-trade desk import-csv FILE` (docs test contract); (4) the `sources` row of an imported file carries the provenance text given in the item (default: the file name and span); (5) a subprocess test runs `build_parser()` with `sys.modules` guards for fastapi, nicegui and ccxt and asserts none loaded (the CI `unit` job has no desk extra) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-222

**DESK-1.1: Portfolio: `desk/core/portfolio.py` (NETTING positions, cash, fees, realised/unrealised, equity mark per bar, drawdown; spot rule: no negative base balance)**

- **status:** done 2026-10-16 (merged after qa PASS on 580e559: own 36-bar scenario with 12 trades equal to run_backtest equity within 1.3e-11 at three cost settings; 6 own mutants killed. Follow-ups: NT-286.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/portfolio.py`, `tests/desk/test_portfolio.py`
- **depends on:** NT-218 (DESK-0.5)
- **why:** task DESK-1.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a long round trip at 10/1/2 bps reproduces `Trade.gross_pnl/costs/net_pnl` of the oracle for the same prices; (2) a fill crossing zero closes and opens positions (two `PositionEvent`s); (3) equity series equals the oracle's `equity` on a scripted 20-bar scenario Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-223

**DESK-1.2: Risk guard: `desk/core/risk.py` (`RiskLimits`, rounding to `price_increment`/`size_increment`, min/max notional, max position, max orders per minute, daily loss limit, trading state ACTIVE/REDUCING/HALTED, spot no-short)**

- **status:** done 2026-10-16 (merged 43d64ea6; implementer Sonnet 5.5 medium 235aa23, repair 06ed288; QA Opus 5.5 medium: FAIL round 1 on bypasses (a flip evaded the daily-loss limit; exits blocked by the notional and rate limits; stop and bracket orders not valued at the trigger; size_frac on the wrong equity), repair re-QA'd: PASS on F1, F2, F4; F3 settled by the lead (see CONTRACTS A5.1) and implemented in NT-289. Open items in NT-289.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/risk.py`, `tests/desk/test_risk.py`
- **depends on:** NT-222 (DESK-1.1)
- **why:** task DESK-1.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each limit has a passing and a denying test with the `reason` string; (2) REDUCING allows only position-reducing orders; (3) HALTED denies everything and `halt` is idempotent Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-224

**DESK-1.3: Execution engine: `desk/core/execution.py` (commands -> RiskGuard -> Broker; events -> state machine -> Portfolio -> bus; idempotent client ids; overfill check)**

- **status:** done 2026-10-16 (merged bfb3dc84; implementer Sonnet 5.5 medium 23c6be2, repair 1 dd5b05d (Sonnet), repair 2 1fb9059 (escalated: Opus 5.5 medium); QA Opus medium: FAIL x2 (crash ordering and broker/late-fill states; then a cancel-acked order blocked closing the position), qa-deep high: PASS on 34e84eb: 200 seeds x 400 steps x margin/spot x PAPER/BACKTEST with journal replay equal to the live engine, 12 of 14 own mutants killed (2 equivalent). Size 537 + 849 lines exceeds L: process note. Follow-ups merged into NT-295.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/execution.py`, `tests/desk/test_execution.py`
- **depends on:** NT-223 (DESK-1.2)
- **why:** task DESK-1.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) scripted event sequences (accept, partial, fill, cancel, reject, late fill after cancel) end in the states of the A4 machine; (2) a duplicate `trade_id` is ignored; (3) every state change is journalled with `ts_event` and `ts_init` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** depends also on NT-289. From the QA of NT-223: the engine passes `committed_reduce_qty` to RiskGuard.check; RiskGuard denies the engine's own TIME/EOW exits when HALTED, which is intended (HALTED denies everything); a user's explicit close goes through the force_reduce path of NT-272.

### NT-225

**DESK-1.4: Simulated broker: `desk/broker/sim.py` (A5 rules on closed bars: next-open market, limit/stop in bar, brackets with tiebreak, `max_hold` TIME, EOW on breaks)**

- **status:** done 2026-10-16 (merged after qa PASS on b7837b6: own parity fuzz of 800 random series (0 and 10/1/2 bps, gaps, ties, breaks, brackets, size_frac, TIME and EOW) against run_backtest: 0 divergences on 10,168 trades; 10 of 10 own mutants killed; size about 864 lines, one coherent class. Follow-ups: NT-296 and the CONTRACTS A5 items 14-17 written by the lead.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/broker/{base,sim}.py`, `tests/desk/test_sim_broker.py`
- **depends on:** NT-224 (DESK-1.3)
- **why:** task DESK-1.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each A5 rule has a scripted test with expected fill bar and price; (2) same-bar entry-fill then bracket check on that bar (oracle order of operations) tested; (3) no fill ever precedes the order's bar Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** the binding check at the fill for stop fills that gap above the trigger is specified in NT-295 point 3; SimBroker must fill stops at max(trigger, open) per A5.2 and report the fill price so the engine can re-check.

### NT-226

**DESK-1.5: Data sources: `desk/data/sources.py` (`HistoricalSource`, `ReplaySource` with step and seek, `history(n)` as a DataFrame; `seek(ts)` rebuilds the source position and the replay session (3.7) creates a new Engine and SimClock on a backward seek)**

- **status:** done 2026-10-16 (merged 90929c35 after qa PASS on 40b7a19: own causality checker, 0 mismatches over every position, step 1/2/3/7, seeks, and a trap value never seen early; 900 random ranges equal to read_bars; LiveSource close boundary swept at ms level. Follow-ups: NT-288; LiveSource findings noted in NT-237.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/data/sources.py`, `tests/desk/test_sources.py`
- **depends on:** NT-220 (DESK-0.7)
- **why:** task DESK-1.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) iteration yields closed bars in order with `is_closed=True`; (2) `history(n)` never includes a bar after the current one (causality) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-227

**DESK-1.6: Strategy API and built-ins: `desk/core/strategy.py` (C1 `DeskStrategy`, `StrategyContext`, `DeskStrategies` registry; `ParamSpec` imported from `core/params.py`; `ctx.indicator(name, **params)` raises `IndicatorsUnavailable` until 7.1 wires it to `ChartIndicators`), built-ins `desk/strategies/{ma_cross,rsi_threshold,bollinger_breakout,buy_and_hold,always_flat,random_entries}.py`; the three TA built-ins compute their arrays with `neural_trade.strategy.ta_rules.sma`, `rolling_std` and `wilder_rsi` on `ctx.bars(n)["close"]` (reuse, not re-implementation) and copy the entry and exit rules of `ta_rules.py` (enter while flat on the sign, exit on CROSS / RSI_MID / BB_MID, `allow_short`, `max_hold` 1440, warm-up = slow or period)**

- **status:** done 2026-10-27 (merged 1e11c76c; implementer Sonnet 5.5 medium c19bfda, repair 1 a778a7e (Sonnet), repair 2 39d538b (escalated: Opus 5.5 medium); QA Opus medium PASS-with-divergence, FAIL on ma_cross exactness, qa-deep PASS on 39d538b: kernels bit-equal to ta_rules on 5,000 own series (12.4M values), ma_cross/bollinger/rsi decisions equal to the oracle on 2,880 + 60 own series (30k+ trades) and 10 parameter sets on the 43,500-bar CSV. Accepted deviation from the item text: the TA built-ins use ported pandas 2.3.3 online rolling kernels plus Wilder's recursion instead of calling ta_rules.sma/rolling_std/wilder_rsi, guarded by bit-equality tests and a pandas-version test. Follow-ups: NT-301, NT-303.)
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files named, `tests/desk/test_strategy_api.py`
- **depends on:** NT-225 (DESK-1.4), NT-226 (DESK-1.5)
- **why:** task DESK-1.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `params_schema()` lists every `ParamSpec` with bounds; constructing with an out-of-range param raises; (2) each built-in runs on `synthetic_bars` and the three TA rules place the same entry bars as neural_trade's `ta_ma_cross/ta_rsi/ta_bollinger` with the same parameters (bar indices compared); (3) `ctx.indicator` raises `IndicatorsUnavailable` with a message naming 7.1 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-228

**DESK-1.7: Engine loop and journal: `desk/core/engine.py` (backtest `run`, `step`, halt; exactly the A5.9 order per bar: fill_exits, fill_entries on the post-exit cash, intrabar, close-of-bar precedence EOW > TIME > strategy, mark and journal; the Engine schedules TIME and EOW); `desk/core/journal.py` (C1 `Journal` with `ts_init` from the engine's Clock, atomic finalisation; `EngineRun` summary)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/engine.py`, `desk/core/journal.py`, `tests/desk/test_engine.py`, `test_journal.py`
- **depends on:** NT-227 (DESK-1.6)
- **why:** task DESK-1.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) two runs of the same backtest produce byte-identical journals (SimClock timestamps); (2) a strategy exception halts the run with reason and leaves the journal readable; (3) events per bar appear in the A5.9 order (test reads the journal); (4) a `size_frac` entry at an open where an exit also fills is sized on the post-exit cash (scripted test) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-229

**DESK-1.8: Backtest report: `desk/core/report.py` (Strategy-Tester fields: net/gross profit and loss, commissions, buy-and-hold return, max run-up/drawdown with durations, total/winning/losing trades, percent profitable, avg trade, avg win/loss and ratio, largest win/loss, avg bars, max consecutive wins/losses, profit factor, Sharpe/Sortino via `strategy/performance.py`, exposure, turnover; gross on `Fill.mid`, costs = qty x |price - mid| + fee; baselines buy-and-hold, always-flat, matched random entries (engine re-run with `random_entries` at the strategy's rate/hold/size; seeds default 100 up to 100k bars, 20 above, configurable; the report records `n_seeds` and the null's wall time); n_eff bands via `metrics.statistics`)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/core/report.py`, `tests/desk/test_report.py`
- **depends on:** NT-228 (DESK-1.7)
- **why:** task DESK-1.8 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) on a scripted journal every field equals a hand-computed value; (2) Sharpe equals `performance.sharpe(returns, periods_per_year(tf))`; (3) the random-null percentile fields follow `random_same_frequency`'s key names; (4) report JSON schema committed and snapshot-tested; (5) the null on the bundled 43,500 bars with 100 seeds finishes under 60 s on CPU Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-230

**DESK-1.9: Model-signal adapter and the parity test (P1, `qa`): `desk/strategies/model_signal.py` (C2, settings A5.13)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/strategies/model_signal.py`, `tests/desk/test_parity.py`
- **depends on:** NT-229 (DESK-1.8)
- **why:** task DESK-1.9 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) parity within 1e-9 on `synthetic_bars` for `ta_ma_cross`, `ta_rsi`, `ta_bollinger`, `random_signal` (trades, reasons, equity) against `strategy.backtest.run_backtest` at zero cost and at 10/1/2 bps; (2) parity for `calibrated_quantile` on a stored engine cell's `predictions_cal/oos.npz` (marker `data`, skipped when absent); (3) `assert_no_lookahead`-style perturbation test passes for the adapter; (4) an `ExposureStrategy` raises `UnsupportedStrategy` naming DESK-1.12 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-231

**DESK-1.10: Backtest CLI: `neural-trade desk backtest --strategy --symbol --tf --start --end --cost` runs the engine in-process and writes `var/desk/backtests/<id>/{journal.jsonl,report.json,trades.csv,equity.csv}`; the subprocess job kind `backtest` is added in 3.9's kinds list**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/cli.py`, `desk/core/backtest_run.py`, `tests/desk/test_backtest_cli.py`
- **depends on:** NT-229 (DESK-1.8)
- **why:** task DESK-1.10 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) the CLI run on the bundled CSV produces the four files and exit 0; (2) the four files are written atomically (no half-written report after an injected failure); (3) the DESK-1 milestone command in 'Verification' works as written Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-232

**DESK-1.11: Causality harness for desk strategies: `desk/testing/causality.py` (perturb bars after probe t, re-run, compare decisions up to t) applied to every registered built-in (1.6)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/testing/causality.py`, `tests/desk/test_causality.py`
- **depends on:** NT-228 (DESK-1.7)
- **why:** task DESK-1.11 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a planted look-ahead strategy (reads `bars(n+1)`) is caught; (2) every built-in passes with 12 probes Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-233

**DESK-1.12: Exposure-strategy adapter (after DESK-1): `target(s, t, current)` -> `ctx.rebalance_to(exposure)` with the band and `decide_every` rules of `run_exposure_backtest`; parity test against `run_exposure_backtest` on `synthetic_bars` for `vol_target` with an EWMA sigma**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-1; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/strategies/model_signal.py`, `desk/core/engine.py` (rebalance path), tests
- **depends on:** NT-230 (DESK-1.9)
- **why:** task DESK-1.12 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) rebalances, costs and equity equal the oracle within 1e-9; (2) the discrete parity test (1.9) is unchanged Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-234

**DESK-2.1: Exchange client: `desk/data/exchange.py` (`ExchangeClient` protocol; `FakeExchange` for tests: scripted bars, orders, fills, balances; `CcxtBinanceSpot`: `load_markets` -> `Instrument`, `fetch_ohlcv` paging, balances, create/cancel/fetch orders, `set_sandbox_mode` first, rate limiter on)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-2; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/data/exchange.py`, `tests/desk/test_exchange.py` (+ `tests/desk/network/test_binance_sandbox.py` marked `network`)
- **depends on:** NT-217 (DESK-0.4)
- **why:** task DESK-2.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `Instrument` fields from a recorded `load_markets` fixture (precision, min notional); (2) paging stops at `since` and never duplicates; (3) the network test (sandbox keys from env, skipped otherwise) places and cancels one limit order far from the market Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-235

**DESK-2.2: Backfill: `desk/data/backfill.py` with `backfill(exchange, store, symbol, since, progress: Callable[[int, int], None]) -> int` (paginated REST into the store, a resumable cursor in `sources`); the 10-line job kind wrapper comes with 3.9**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-2; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the file, `tests/desk/test_backfill.py`
- **depends on:** NT-234 (DESK-2.1)
- **why:** task DESK-2.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) 3,500 fake bars arrive in 4 pages, store has 3,500, `sources` updated; (2) resumable after an interruption (cursor test) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-236

**DESK-2.3: Collector: `desk/data/collector.py` + `neural-trade desk collector` (REST polling every N s; closed-bar rule A3; reconcile the last two candles after errors; heartbeat file)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-2; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/data/collector.py`, `desk/cli.py`, `tests/desk/test_collector.py`
- **depends on:** NT-234 (DESK-2.1)
- **why:** task DESK-2.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) with `FakeExchange` and a fake clock the forming candle is never written as closed; (2) a candle is written exactly once when the next open time appears; (3) after a simulated outage the gap is backfilled; (4) heartbeat file updated each loop Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-237

**DESK-2.4: Live source and bar-close scheduler: `desk/data/sources.py::LiveSource` (store watcher by `last_ts`), `desk/bots/scheduler.py` (ticks on each new closed bar per (symbol, tf))**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-2; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `tests/desk/test_live_source.py`
- **depends on:** NT-236 (DESK-2.3)
- **why:** task DESK-2.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a bar inserted into the store surfaces exactly once; (2) 5-minute consumers tick only when a 5-minute bar completes Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** QA of NT-226 on the LiveSource written there ahead of this item: (a) at resampled tf it delivers an incomplete bin (minute 9 missing: the 5-minute bin is emitted with the partial close and never re-emitted), contradicting criterion 2 (tick only when a 5-minute bar completes): add the completeness check used by HistoricalSource; (b) a late or out-of-order bin is never delivered; (c) `next_closed_bar` reads without a limit, so a catch-up of 2,000 bars took 202 s (O(N^2)): add a limit; (d) a restart without `after_ts` silently skips bars closed while stopped, and a rewrite of a delivered bar is not surfaced: decide for the bots and the journal; (e) the existing tests do not pin the ms-exact boundary (NT-288 point 6).

### NT-238

**DESK-2.5: Bot runner: `desk/bots/runner.py` (one `Engine` per bot in paper or live mode; start/stop/kill; status, heartbeat, last bar, error; persisted in `bots`; restart recovery re-creates running bots)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-2; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/bots/runner.py`, `tests/desk/test_bot_runner.py`
- **depends on:** NT-237 (DESK-2.4), NT-228 (DESK-1.7)
- **why:** task DESK-2.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a bot on `FakeExchange` bars trades on paper and its orders/fills appear in the DB; (2) `kill_all` cancels open orders and halts every bot within one tick; (3) after a simulated restart the bot resumes from its last bar without duplicate orders (client ids) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-239

**DESK-2.6: Manual paper trading: `desk/trading/manual.py` (manual orders through the ExecutionEngine with the paper account's SimBroker on live closed bars; modify/cancel; account summary)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-2; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/trading/manual.py`, `tests/desk/test_manual_trading.py`
- **depends on:** NT-238 (DESK-2.5)
- **why:** task DESK-2.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a market order placed between bars fills at the next closed bar's open (A5.6) and the position/P&L update; (2) modify of a resting limit changes price without a new client id; (3) summary fields equal the Portfolio's Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-240

**DESK-2.7: Alerts: `desk/bots/alerts.py` (conditions price/indicator/prediction/strategy-event with operators crossing up/down, above, below; frequency once, every bar close, once per bar; log; WS event)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-2; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/bots/alerts.py`, `tests/desk/test_alerts.py`
- **depends on:** NT-237 (DESK-2.4)
- **why:** task DESK-2.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each operator and frequency has a scripted test; (2) alerts evaluate only on closed bars; (3) the log row carries the triggering values Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-241

**DESK-3.1: App factory: `desk/api/app.py` (FastAPI, lifespan starting/stopping the store watcher, bot runner, job runner; token middleware; static mount; `/system/health`, `/system/theme` from `visualization/theme.py` tokens) + `neural-trade desk serve`**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/api/{app,auth,system}.py`, `desk/cli.py`, `tests/desk/test_app.py`
- **depends on:** NT-219 (DESK-0.6)
- **why:** task DESK-3.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `TestClient(app).get('/api/v1/system/health')` 200 with the documented keys; (2) a mutating call without the token is 401; (3) `serve` binds 127.0.0.1 only (config test); (4) the server process has `CUDA_VISIBLE_DEVICES=-1` set before any import (test on the env of the CLI entry) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** from QA of NT-266: the server entry point sets CUDA_VISIBLE_DEVICES=-1 before the first TensorFlow import (nothing in neural_trade/__init__ or desk does it); figure builders load TensorFlow at call time; the two backtest figures (trading_dashboard 8.6 s, trade_analytics 10.1 s) must run in a worker, not on the event loop.

### NT-242

**DESK-3.2: Schemas and OpenAPI snapshot: `desk/api/schemas.py` (every C5 request/response), `docs/desk/openapi.json`, drift test**

- **status:** todo
- **priority / type / role:** P2 / infra / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `tests/desk/test_openapi.py`
- **depends on:** NT-241 (DESK-3.1)
- **why:** task DESK-3.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `app.openapi()` equals the committed file (test prints the diff); (2) every schema round-trips the matching `core/model.py` dataclass Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-243

**DESK-3.3: Bars and symbols routers**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/api/routers/bars.py`, tests
- **depends on:** NT-242 (DESK-3.2), NT-220 (DESK-0.7)
- **why:** task DESK-3.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) typed arrays with UTC ms; `limit` and ranges honoured; (2) `tf` not in the allowed list is 422 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-244

**DESK-3.4: Indicators and plugins routers (catalogue from `ChartIndicators`, compute with caching key (id, version, params, symbol, tf, range), lens endpoint, plugin list/reload/new/test)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/api/routers/{indicators,plugins}.py`, tests
- **depends on:** NT-242 (DESK-3.2); also: 7.x (plugins milestone
- **why:** task DESK-3.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) compute output keys equal the DRAW figure keys; (2) bad params 422 with the bound in the message; (3) reload picks up a newly written plugin file in the tmp plugin dir; (4) `new` writes from the template and `test` returns `check_indicator` results Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-245

**DESK-3.5: Accounts, orders, positions, fills routers (paper by default; LIVE requires armed account)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/api/routers/{accounts,orders,positions}.py`, tests
- **depends on:** NT-242 (DESK-3.2), NT-239 (DESK-2.6)
- **why:** task DESK-3.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) full manual cycle through the API on `FakeExchange` bars (place, modify, cancel, fill, close); (2) LIVE account order without arming is 403 with reason; (3) `/system/kill` cancels and halts (DB state asserted) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-246

**DESK-3.6: Bots and alerts routers**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** routers, tests
- **depends on:** NT-242 (DESK-3.2), NT-238 (DESK-2.5), NT-240 (DESK-2.7)
- **why:** task DESK-3.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) create/start/stop/log cycle; (2) alert create/fire/log cycle with a scripted bar Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-247

**DESK-3.7: Backtests and replay routers (replay session in-process: start, step n, manual order inside replay, state)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** routers, `desk/trading/replay.py`, tests
- **depends on:** NT-242 (DESK-3.2), NT-231 (DESK-1.10)
- **why:** task DESK-3.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a backtest job through the API ends DONE and the report endpoint returns the C-report schema; (2) replay step returns the next closed bar and applies A5 fills to replay orders Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-248

**DESK-3.8: Layouts and drawings routers**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** routers, tests
- **depends on:** NT-242 (DESK-3.2)
- **why:** task DESK-3.8 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) CRUD round-trips; (2) drawings are per layout and instrument; points carry `{time_ms, price}` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-249

**DESK-3.9: Job runner and jobs router: `desk/jobs/{model,runner,gpu_gate,__main__}.py` (subprocess launcher with the `longrun.launch` pattern and `longrun.pid_alive`, log files, cancel via taskkill/`terminate`, a `gpu` queue of size 1 gated by the desk's own gate: `nvidia-smi dmon -s um -c 10` run by `subprocess.run` and judged by `experiments.sweep.gpu_status_from_dmon`, never `nvidia_smi_gpu_check()`), kinds registry including `backtest` (1.10's runner as a subprocess) and `backfill` (2.2)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-3; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `desk/api/routers/jobs.py`, `tests/desk/test_jobs.py`
- **depends on:** NT-219 (DESK-0.6), NT-231 (DESK-1.10), NT-235 (DESK-2.2)
- **why:** task DESK-3.9 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a `sleep` test kind runs, logs, finishes DONE; cancel ends CANCELLED and the pid is dead; (2) two GPU kinds queue (second waits); the gate test feeds a recorded busy `dmon` text while the test process has `CUDA_VISIBLE_DEVICES=-1` and asserts PENDING with reason (so the short-circuit cannot hide behind a mock); (3) the server restart re-attaches to a running job by pid; (4) the `backtest` kind produces 1.10's four files and the job row's `result.report_path` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-250

**DESK-3.10: WebSocket hub: `desk/api/ws.py` (topics C5; fan-out from the bus and the store watcher; forming-candle updates from the collector's heartbeat)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-3; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the file, `tests/desk/test_ws.py`
- **depends on:** NT-241 (DESK-3.1), NT-237 (DESK-2.4)
- **why:** task DESK-3.10 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `websocket_connect` subscribe/receive for each topic with a scripted event; (2) unsubscribed topics are not delivered; (3) a slow client is dropped, not blocking others (queue bound test) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-251

**DESK-4.0: Chart spikes (pre-registered, one day each, experimenter or escalated implementer): a throwaway page with (a) lightweight-charts 5.2.1 + the ported rectangle/trend-line/user-price-line primitives and (b) KLineCharts 10.1.0 built-ins, each loading 525,600 bars in 20k windows**

- **status:** todo
- **priority / type / role:** P2 / research / experimenter
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `D:/nt/scratch` only; a report in `docs/desk/spikes/chart_spike.md`
- **depends on:** NT-243 (DESK-3.3)
- **why:** task DESK-4.0 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) criteria fixed before the spike: a draggable order line whose drop price reaches Python, a trend line persisted and restored, a one-year scroll with no freeze over 200 ms per window; (2) the report states the winner and the measured numbers; (3) the default (lightweight-charts) stands unless KLineCharts wins all three Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-252

**DESK-4.1: App shell, conventions and the dock element: `desk/ui/conventions.md`, `desk/ui/theme.py` (CSS variables from theme tokens plus candle up/down and order side tokens), `pages/desk.py` skeleton, `elements/dock.js` + `dock.py` (dockview-core 8.5.1 vendored from `https://unpkg.com/dockview-core@8.5.1/dist/dockview-core.min.js` and `dist/styles/dockview.css`, sha256 recorded and tested, `toJSON`/`fromJSON`), the `user`-fixture test skeleton (`async def test_...(user: User)`), `THIRD_PARTY_NOTICES.md`**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `tests/desk/test_ui_shell.py`
- **depends on:** NT-241 (DESK-3.1)
- **why:** task DESK-4.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `user` fixture opens `/` and sees the account-context banner and an empty dock; (2) a dock layout round-trips through `layouts`; (3) the test proves or disproves that `run_method` calls on a custom element are observable in the `user` simulation and records the answer in conventions.md (the panels' acceptance relies on the Python-side call log of 4.2, not on this) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-253

**DESK-4.2: Chart element (escalated implementer): `elements/lwc_chart.js` + `chart.py` (`ChartElement`: every outgoing call recorded as `(method, args)` in `self.calls` when `settings.testing` is true, with `last_call(method)`, so panel tests assert the call log without a browser): candles and volume, v5 panes, timeframe switch keeping the visible range, windowed history fetched from `/api/v1/bars` on scroll-left, forming candle `series.update`, last-price line, crosshair legend, UTC axis, markers API, `createPriceLine` API, click/crosshair events to Python; v5 cheat sheet in the header; vendored from `https://unpkg.com/lightweight-charts@5.2.1/dist/lightweight-charts.standalone.production.js` with LICENSE and NOTICE, sha256 recorded in `THIRD_PARTY_NOTICES.md` and checked by a test, `attributionLogo` on**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `tests/desk/e2e/test_chart.py`
- **depends on:** NT-252 (DESK-4.1), NT-243 (DESK-3.3), NT-250 (DESK-3.10), NT-251 (DESK-4.0)
- **why:** task DESK-4.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) Playwright: one year of 1-minute bars scrolls in windows with no single window blocking longer than 200 ms (measured); (2) the forming candle updates in place; (3) the element's documented props/methods/events all have a Playwright assertion; evidence = the CI run id of the `desk` job with the e2e step green and the uploaded trace and screenshot (a local Windows 10 run is additional, never the only evidence) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** from QA of NT-266: the candle up/down colours (#5ab4ac / #c26a8a, deuteranopia delta E 12.1) need a non-colour cue: hollow versus solid candle bodies (or a border pattern); the desk theme_css tokens are in desk/lab/theme_css.py.

### NT-254

**DESK-4.3: Indicator panels (NiceGUI): catalogue with search, parameter dialog generated from `PARAMS` with bounds and the server's refusal text, style tab from `DRAW`, overlay vs new pane via the element's pane API, remove and move, indicator set in the layout**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/ui/panels/indicators.py`, tests
- **depends on:** NT-253 (DESK-4.2), NT-244 (DESK-3.4)
- **why:** task DESK-4.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `user` fixture: adding `my_rsi` leaves `(add_pane, {... levels (30, 70) ...})` in the ChartElement call log; (2) an out-of-bound value shows the server's message and sends nothing; (3) the indicator set persists in the layout Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-255

**DESK-4.4: Trading panels (NiceGUI + chart lines): order ticket (market/limit/stop, qty or size fraction presets, TP/SL), orders/positions/fills/account tables, account-context banner, arming dialog (typed account id), kill-switch button; order and position lines through the element's price-line API with drag-to-modify confirm**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/ui/panels/{ticket,orders,positions,account,arming}.py`, tests
- **depends on:** NT-253 (DESK-4.2), NT-245 (DESK-3.5)
- **why:** task DESK-4.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `user` fixture on paper: place, see the order row, modify, cancel, fill after a scripted bar, close the position; (2) kill switch empties open orders and halts bots; (3) LIVE requires the typed id and shows a red banner; (4) Playwright: dragging an order line lands the new price in sqlite (evidence = CI run id as in 4.2) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-256

**DESK-4.5: Drawing tools (escalated implementer): horizontal line, trend line, ray, rectangle, text as series primitives in `lwc_chart.js`; select, drag handles, delete, lock; persistence through `/layouts/{id}/drawings` with `{time_ms, price}` points**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `elements/lwc_chart.js`, `desk/ui/panels/drawings.py`, e2e tests
- **depends on:** NT-253 (DESK-4.2), NT-248 (DESK-3.8)
- **why:** task DESK-4.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each tool creates, moves and persists (Playwright); (2) drawings survive a timeframe switch; (3) Esc cancels, Delete removes; evidence = CI run id as in 4.2 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-257

**DESK-4.6: Layouts, watchlist, symbol search (NiceGUI)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** panels, tests
- **depends on:** NT-254 (DESK-4.3)
- **why:** task DESK-4.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) save/load/apply restores symbol, tf, dock layout, indicators, drawings; (2) the watchlist shows last prices pushed by the store watcher Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-258

**DESK-4.7: Bots, alerts and jobs panels (NiceGUI)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** panels, tests
- **depends on:** NT-252 (DESK-4.1), NT-246 (DESK-3.6), NT-249 (DESK-3.9)
- **why:** task DESK-4.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) create/start/stop a bot, see its log and its trade markers on the chart; (2) an alert fires as `ui.notify` and a log row; (3) the job list shows a live log tail and cancels Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-259

**DESK-4.8: Backtest page: form from the strategy's `params_schema()`, cost profile, range; run as a job; report with every C-report field; equity and drawdown panes; trades on the chart; trades table; baselines and n_eff band; the existing plotly figures through `ui.plotly`**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/ui/pages/backtests.py`, tests
- **depends on:** NT-253 (DESK-4.2), NT-247 (DESK-3.7)
- **why:** task DESK-4.8 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `user` fixture runs `ma_cross` on the bundled data (job in-process for the test) and the report fields equal `report.json`; (2) selecting a trade leaves `(center_on, trade.ts)` in the ChartElement call log Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-260

**DESK-4.9: Replay controls (start at bar or date, play/pause, step, speed, manual orders during replay with A5.6 fills, jump to live)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** panel, tests
- **depends on:** NT-255 (DESK-4.4), NT-247 (DESK-3.7)
- **why:** task DESK-4.9 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) stepping advances one bar and the ChartElement call log shows the indicator recompute; (2) a replay order fills at the next stepped bar's open by A5.6 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-261

**DESK-4.10: Lab pages (NiceGUI): datasets, scenarios (spec, plan table, copy with edits), runs (list, progress, log tail, figures via `ui.plotly`), sweeps (estimate, confirm above one GPU-hour, launch), leaderboard (test columns labelled, never sortable), compare (stored verdicts), models (promote, activate), predictions overlay toggle, TensorBoard and optuna-dashboard links; plugin page (list, reload, new from template, test)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/ui/pages/{lab,plugins}.py`, tests
- **depends on:** NT-252 (DESK-4.1), NT-244 (DESK-3.4); also: 5.x
- **why:** task DESK-4.10 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) every page opens in the `user` fixture against fixture runs; (2) a figure renders (element present with the figure JSON); (3) the leaderboard table has no sortable test columns (test on the column definitions) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-262

**DESK-4.11: Smoke suite and the look routine: `tests/desk/e2e/` (5-10 Playwright tests: chart window and scroll, order-line drag, drawing persistence, dock round-trip, Lab progress), the "open it and look" checklist in `docs/desk/GUIDE.md`, the CI step enabled, screenshots as artifacts**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-4; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** tests, CI
- **depends on:** NT-252 (DESK-4.1), NT-261 (DESK-4.10); also: -
- **why:** task DESK-4.11 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) CI `desk` job green with the suite; (2) a screenshot per page uploaded; (3) the local run on Windows 10 is recorded as working or not (Playwright lists Windows 11+) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-263

**DESK-5.1: Datasets: `desk/lab/datasets.py` (list repo CSVs; fingerprints computed on demand per file through `dataset_fingerprint(Config(CSV_PATH=path))`, cached in `settings` by (path, size, mtime), the list returning the cached value or `fingerprint_pending`; export from the store; specs with `DatasetSpec` facts)**

- **status:** done 2026-10-16 (merged after qa PASS (Sonnet medium) on 5632874: bundled CSV exported through the store and planned by the engine; a 300 MB sparse file lists in 0.0 s as fingerprint_pending; cache invalidates on mtime and append; hostile names refused. Defect found: Windows reserved device names (NUL, AUX, COM1, CON) are not refused cleanly: NT-290.)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests
- **depends on:** NT-220 (DESK-0.7)
- **why:** task DESK-5.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) an export passes `Runner.from_spec(...).plan()` on a copied tiny scenario pointing at it (CPU, marker `slow` if needed); (2) the list endpoint never computes a fingerprint synchronously for a file over 50 MB Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-264

**DESK-5.2: Scenarios: `desk/lab/scenarios.py` (discover, read, validate, plan table, copy-with-edits into `configs/scenarios/desk/`)**

- **status:** done 2026-10-27 (merged f80356f7; qa Sonnet medium PASS on 3554a08: discover parity on 17 real specs, invalid edits write nothing, all 17 real scenarios copy and validate; defect found: concurrent copies of one name are not exclusive: NT-302)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests
- **depends on:** NT-263 (DESK-5.1)
- **why:** task DESK-5.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `discover_scenarios` parity; (2) an invalid edit returns the `ScenarioError` text, nothing written; (3) a copy is a valid spec with a new name Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-265

**DESK-5.3: Runs: `desk/lab/runs.py` (index rows, scores, run detail from the light files, progress via `longrun`-style readers, servable run list)**

- **status:** done 2026-10-16 (merged c12ca9bf; implementer Sonnet 5.5 medium ba6dc76 then repair da6adfa; QA Sonnet 5.5 medium: FAIL round 1 (meta-only cells disagreed with longrun's states; a half-written meta.json made a run vanish; `import neural_trade.notebook.longrun` loaded TensorFlow, fixed by NT-291); repair lead-verified; the guard test tests/desk/test_import_guard.py now imports every desk module outside api/ui/exchange in one interpreter. Private longrun helpers used: coupling noted in the module docstring.)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests on `tests/fixtures` run dirs
- **depends on:** NT-215 (DESK-0.2)
- **why:** task DESK-5.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) detail of a fixture run equals its files; (2) progress states not started/running/stalled/done/failed reproduced with mtimes Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-266

**DESK-5.4: Figures and theme: `desk/lab/figures.py` (`Visualizations.build(key, ...)` -> `pio.to_json(validate=False)` dict with `config.responsive`; inputs from `run_report.load_saved_blocks`/`scorer.load_block`; plotly.js served from `plotly.offline.get_plotlyjs()`), `/system/theme` CSS**

- **status:** done 2026-10-16 (code merged without the router (fastapi is owner-gated): `figure_json`, `NeedsArtifacts`, `plotlyjs_bundle`, `theme_css`; qa PASS (Sonnet medium) on 5f627ca: all 13 keys on a real dev run, plotly.js 3.5.0 equal, theme tokens equal theme.py; the router, which maps NeedsArtifacts to 409, stays in NT-266's scope and is built with the API items. Findings: M2 mutant (meta strategy ignored) survives: add a test; the dev-run dashboard title says 'whole test block' (P3); candle up/down needs a non-colour cue (hollow vs solid bodies) in NT-253; the server must set CUDA_VISIBLE_DEVICES=-1 before the first TF import (NT-241) and build the two backtest figures (8.6 s and 10.1 s) off the event loop.)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, router, tests
- **depends on:** NT-265 (DESK-5.3)
- **why:** task DESK-5.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each listed key returns JSON for the fixture run or a documented "needs artifacts/npz" 409; (2) the served plotly.js version string equals the python package's Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-267

**DESK-5.5: Leaderboard JSON: `desk/lab/leaderboard.py` (serialiser for `LeaderboardRow` trees; `build_board` read-only path; ETag from `store_fingerprint`)**

- **status:** done 2026-10-16 (merged bb717753 after qa PASS (Sonnet medium) on bafc048: payloads from five real scenarios equal build_board field by field, runs/ tree hash unchanged, no ranking in the module; the test board only catches a reversing sort (P3, tests/desk/test_lab_leaderboard.py:93: make ascending and descending test sorts both disagree with the dev order); the ETag is bare hex, the API layer must quote it)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests
- **depends on:** NT-265 (DESK-5.3)
- **why:** task DESK-5.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) every `LeaderboardRow` field present; int-keyed `fold_values` become lists; (2) test columns flagged `rank_eligible=false` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-268

**DESK-5.6: Model registry and predictions: `desk/lab/models.py` (promote `runs/<id>/artifacts`, config facts, dev scores from the index, activate per (symbol, tf)); `desk/indicators/predictions.py` (overlay arrays from `Predictor.predict_frame` over the last n bars: per-horizon price path, lo90/hi90, P(up) with `direction_signal`); Predictor cache**

- **status:** done 2026-10-27 (merged 58641830; qa Opus medium PASS on 1841ba4: real bundle overlay n=1/100/500 rows equal to predict_frame (lo90/hi90 exact, sigma within 6e-5), format_version refusals, direction_signal none flagged; follow-ups NT-303)
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests (a tiny bundle built once in a `slow` test with `tiny_config`)
- **depends on:** NT-265 (DESK-5.3), NT-220 (DESK-0.7)
- **why:** task DESK-5.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) promote refuses a dir whose `artifacts/meta.json` lacks `format_version == 1`; (2) overlay arrays have one row per bar and `direction_signal` per horizon; (3) with `direction_signal == 'none'` the P(up) series is flagged and not drawn as a forecast (test on the payload) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-269

**DESK-5.7: GPU and CLI job kinds: `desk/jobs/kinds/{train,scenario,sweep,compare,screen,stability,indicator_report,export_dataset}.py` (`scenario`: `longrun.launch(spec, store)` verbatim with `longrun.progress`; `train` and the others: the launch pattern of A3 with `launch_env(root)`, the run dir from the last stdout line; progress for a bare run through `longrun.read_jsonl`, `tail`, `pid_alive` and the stall rule; the desk's GPU gate (3.9); budget announce for sweeps with the 1-GPU-hour confirm rule)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests with a fake `neural-trade` executable
- **depends on:** NT-249 (DESK-3.9), NT-264 (DESK-5.2)
- **why:** task DESK-5.7 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) each kind builds the documented command line (snapshot test); (2) `train` returns the run dir from the last stdout line; (3) a sweep over 1 GPU-hour stays PENDING until confirmed; (4) GPU kinds refuse when the gate reads a recorded busy `dmon` text Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-270

**DESK-5.8: Indicator-development chain: `docs/desk/GUIDE.md` section plus `desk/lab/indicator_dev.py` (learned periods table from `metrics.jsonl` and `period_init.json` vs textbook; lens inputs) and the `/indicators/learned` endpoint**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-5; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests
- **depends on:** NT-268 (DESK-5.6), NT-278 (DESK-7.3)
- **why:** task DESK-5.8 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) the lens output for a fixture run reproduces `discovered_table` numbers for ma/rsi/bb/macd; (2) a plugin family listed in `INDICATOR_FAMILIES` appears in the table Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-271

**DESK-6.1: ccxt broker (P1, `qa`): `desk/broker/ccxt_broker.py` (submit/modify/cancel with idempotent client ids, poll fills by trade id, `sync` reconciliation at start and periodically, sandbox first)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-6; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests on `FakeExchange`, `network` test on the sandbox
- **depends on:** NT-234 (DESK-2.1), NT-224 (DESK-1.3)
- **why:** task DESK-6.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) scripted venue sequences (partial fills, late fill, reject) produce the A4 states; (2) restart reconciliation adopts open venue orders and positions without duplicates; (3) sandbox round trip (skipped without keys) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-272

**DESK-6.2: Live arming and audit (P1): `NT_DESK_LIVE=1` + arm request with typed id + session expiry; risk limits enforced in LIVE; every live command journalled with the token's session id; kill switch covers live orders**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **milestone:** DESK-6; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests
- **depends on:** NT-271 (DESK-6.1), NT-245 (DESK-3.5)
- **why:** task DESK-6.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) without the env var the LIVE account cannot be armed (403); (2) an expired arming denies orders; (3) audit rows for every live command Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.
- **note (lead, 2026-10-16):** from QA of NT-223 (NT-289 point 7): the kill switch and HALTED deny all orders including bot exits; a manual explicit `force_reduce` close-position command, journalled, may bypass HALTED for reducing orders only; specify it in CONTRACTS before building it.

### NT-273

**DESK-6.4: Chart performance at one year of 1-minute bars (windowed loading, data conflation setting, server-side downsampling for the overview)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-6; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** js, router
- **depends on:** NT-253 (DESK-4.2)
- **why:** task DESK-6.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) the DESK-4.2 timing test passes with the long file; memory of the tab stays under 1 GB (measured in the E2E log); evidence = CI run id as in 4.2 Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-274

**DESK-6.5: Docs and inventory: `docs/desk/GUIDE.md` (open it and look routine, pages, plugins, live safety), README pointer, RUNBOOK "Desk", `TESTING_DOCUMENTATION.md` regenerated; desk environment variables named in README or a guide are added to `_NOT_CONFIG_KEYS` in `tests/test_docs_guides.py` in the same item**

- **status:** todo
- **priority / type / role:** P2 / docs / implementer
- **milestone:** DESK-6; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** docs
- **depends on:** none; also: all
- **why:** task DESK-6.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `test_docs_guides` passes; (2) the inventory lists `tests/desk` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-275

**DESK-6.6: Security pass (lead + `qa`): token handling, secrets never logged, arming, CORS/origin check on the WebSocket, static path traversal**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-6; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** review
- **depends on:** NT-272 (DESK-6.2)
- **why:** task DESK-6.6 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) a checklist in the item with evidence per line Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-276

**DESK-7.1: Indicator contract and registry: `desk/indicators/api.py` (C1/C3: `IndicatorMeta`, `Figure`, `DrawSpec`, `ChartIndicators`, `register_indicator`, `check_indicator` with the golden-fixture convention; `ParamSpec` from `core/params.py`), `desk/plugins_api.py` (re-exports, `DeskParamSpec`), discovery through `load_plugins(d)` for `settings.plugin_dirs` (default `plugins_desk/`), the indicator template `plugins/templates/desk_indicator_template.py`, and the wiring of `StrategyContext.indicator` to `ChartIndicators.get(name).compute` (replacing 1.6's `IndicatorsUnavailable`)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-7; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** the files, `tests/desk/test_indicator_api.py`
- **depends on:** NT-217 (DESK-0.4), NT-227 (DESK-1.6)
- **why:** task DESK-7.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) `check_indicator` catches a planted non-causal indicator, a wrong warm-up and an output key mismatch (three mutation tests); (2) the template is skipped by the loader and loads when copied to `plugins_desk/indicators/`; (3) duplicate id raises `DuplicateRegistrationError`; (4) `ctx.indicator` is cached per bar (call count test) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-277

**DESK-7.2: Built-in indicators, batch 1 (trend and bands) as thin adapters over `ta` 0.11.0 where it has the indicator (sma, ema, wma, bollinger, keltner, donchian, ichimoku, psar) plus hand-written vwma, supertrend, heikin_ashi; one file per indicator with META/PARAMS/DRAW**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-7; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** `desk/indicators/builtin/*.py`, `tests/desk/test_builtin_indicators.py`, `tests/desk/fixtures/indicators/*.npz`
- **depends on:** NT-276 (DESK-7.1)
- **why:** task DESK-7.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) every indicator passes `check_indicator`; (2) regression fixtures (values on `synthetic_bars`, committed by `scripts/desk/make_indicator_fixtures.py`) match within 1e-8; (3) each DRAW spec renders in the chart (DESK-4.3 smoke) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-278

**DESK-7.3: Built-in indicators, batch 2 (momentum and volume): `rsi` equals `neural_trade.strategy.ta_rules.wilder_rsi` within 1e-12 (SMA-seeded Wilder; `ta`'s EWM-seeded RSI is registered as `rsi_ewm` if kept), macd, stochastic, willr, cci, adx, atr, obv, mfi, vwap (ta's volume-weighted plus a rolling variant), volume over `ta` where it matches; and `learned_bridge.py` (the lens: `compute_reference`/`indicator_lines` on one LOOKBACK window at textbook vs learned periods)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-7; size L (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests
- **depends on:** NT-276 (DESK-7.1)
- **why:** task DESK-7.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) as 7.2; (2) the lens reproduces `discovered_indicators.indicator_lines` values for ma/rsi/bb/macd on a fixture window; (3) the documented difference "classic RSI (Wilder) vs learnable RSI (EWMA span)" is shown in the lens legend text; (4) the `rsi` equality test against `wilder_rsi` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-279

**DESK-7.4: Strategy plugins: `DeskStrategies` discovery from `plugins_desk/strategies/`, the strategy template `plugins/templates/desk_strategy_template.py` (subclasses `DeskStrategy` from 1.6), `check_strategy` (causality harness + params schema) and the plugin page's test action**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-7; size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests
- **depends on:** NT-276 (DESK-7.1), NT-232 (DESK-1.11)
- **why:** task DESK-7.4 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) the template strategy loads, passes `check_strategy` and runs a backtest; (2) a planted look-ahead strategy fails `check_strategy` Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-280

**DESK-7.5: Plugin reload: `desk/plugins_api.reload()` (remove every plugin-registered name from `ChartIndicators`/`DeskStrategies`, drop `neural_trade_plugins.*` modules from `sys.modules`, re-run `load_plugins`; errors reported per file)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **milestone:** DESK-7; size S (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests
- **depends on:** NT-279 (DESK-7.4)
- **why:** task DESK-7.5 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) editing a plugin file and reloading changes the computed output; (2) a broken file reports its error and the others load Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-281

**DESK-L.1: Websocket collector (v2): ccxt.pro `watch_ohlcv` with the closed-bar rule and REST reconciliation; falls back to polling**

- **status:** todo
- **priority / type / role:** P3 / feature / implementer
- **milestone:** Later (not required by R1-R6); size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests with a fake stream
- **depends on:** NT-236 (DESK-2.3)
- **why:** task DESK-L.1 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) identical store contents from the stream and from polling on a recorded session Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-282

**DESK-L.2: Streaming indicators for bots (`desk-stream` extra): `talipp` adapters behind the same contract with `update(state, bar)`; batch-vs-stream equality test**

- **status:** todo
- **priority / type / role:** P3 / feature / implementer
- **milestone:** Later (not required by R1-R6); size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** files, tests
- **depends on:** NT-278 (DESK-7.3), NT-238 (DESK-2.5)
- **why:** task DESK-L.2 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) streaming output equals batch output on `synthetic_bars` for every adapted indicator; (2) a bot using a streaming indicator ticks under 5 ms per bar (measured) Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-283

**DESK-L.3: Predictor subprocess over a pipe (about 200 lines) if TensorFlow in the server process costs too much memory or latency**

- **status:** todo
- **priority / type / role:** P3 / feature / implementer
- **milestone:** Later (not required by R1-R6); size M (S under 150 lines incl. tests, M 150-400, L 400-800; larger stops and reports)
- **area:** file, tests
- **depends on:** NT-268 (DESK-5.6)
- **why:** task DESK-L.3 of the trading-desk plan ([docs/desk/PLAN.md](desk/PLAN.md)); the interfaces, fields, fill rules and API it implements are in [docs/desk/CONTRACTS.md](desk/CONTRACTS.md) and must be written verbatim; the implementer session starts from [docs/desk/README.md](desk/README.md).
- **acceptance:** (1) same outputs as the in-process path on a fixture bundle Standing checks for every desk item: tests under `tests/desk/` pass with `-n 8`, ruff clean, `import neural_trade.desk` loads no TensorFlow/fastapi/nicegui/ccxt, the fast suite is unchanged, CI `desk` and `unit` green; UI items cite `desk/ui/conventions.md`.
- **source:** owner request 2026-10-15 (trading desk), D-067; the plan's two-lens verification of 2026-10-15.

### NT-284

**DESK-0.2 follow-ups from QA of NT-215**

- **status:** todo
- **priority / type / role:** P3 / infra / implementer
- **area:** `src/neural_trade/desk/config.py`, `tests/test_hygiene.py`, `tests/desk/conftest.py`, `pyproject.toml`
- **depends on:** NT-215 (done)
- **why:** QA of NT-215: (1) `NT_DESK_HOST` accepts a non-loopback host while PLAN says bind 127.0.0.1 only (DESK-3.1 must enforce; add a refusing check in `DeskSettings.load` unless an explicit override); (2) a YAML `home:` with an empty value raises a bare TypeError; (3) `PROJECT_ROOT = parents[3]` assumes a source or editable install; (4) `tests/test_hygiene.py:60` runs a subprocess without the checkout's `src` on PYTHONPATH (tests the main checkout from a worktree); (5) `tests/desk/conftest.py` marks any path with a directory named `desk`; (6) `asyncio_mode` warns until pytest-asyncio is installed (DESK-0.3); (7) account `kind` is lowercase `paper` and the key `quote`, while CONTRACTS has `PAPER` and `quote_currency` (align in DESK-0.4); `exchange` and `risk limits` settings of PLAN A2 are absent (add when DESK-2/6 need them).
- **acceptance:** each point fixed with a test where it is behaviour; ruff; fast suite unchanged.
- **source:** QA of NT-215 (2026-10-16)

### NT-285

**DESK-0.4/0.5 follow-ups from QA of NT-217 and NT-218**

- **status:** todo
- **priority / type / role:** P3 / infra / implementer
- **area:** `tests/desk/test_fills.py`, `src/neural_trade/desk/core/{model,bus,costs,fills}.py`, `docs/desk/CONTRACTS.md` (lead edits the contract wording)
- **depends on:** NT-217, NT-218 (done)
- **why:** (1) no bracket test puts a stop or target exactly on the bar's low or high (two `<=` to `<` mutants survive); (2) `Alert` is listed in PLAN A2 but has no field list in A4; (3) the bus lets one handler's exception stop delivery to the rest, the policy is undefined (decide in DESK-1.3); (4) `position_id` defaults to `i-None` when `strategy_id` is None; (5) CONTRACTS A5.1 says bit for bit but `size_frac` entry costs differ by about 1 ulp (oracle charges on notional, desk on qty*mid): state the 1e-9 tolerance; (6) A5.3 should say a gap through the take-profit fills at the open, as the oracle does; (7) `bracket_exit` returns the mid, C1's 'price' is ambiguous; (8) NaN bps values and NaN prices or qty <= 0 are not rejected in costs.py and fills.py; (9) no STOP_LIMIT second-stage function in C1 (build it in the SimBroker, DESK-1.x).
- **acceptance:** each code point fixed with a test that fails on its mutant; contract wording edits made by the lead.
- **source:** QA of NT-217 and NT-218 (2026-10-16)

### NT-286

**DESK-1.1 completion from QA of NT-222 (needed before DESK-1.2 RiskGuard and DESK-1.3 ExecutionEngine)**

- **status:** done 2026-10-16 (merged a836464d; implementer Sonnet 5.5 medium b0c0d86, 10 own mutants each killed by exactly one new test; lead-verified: 38 portfolio tests pass and the mutation 'account_state calls mark' fails one; no QA agent, P2 completion of a QA-passed module. Open question for DESK-1.2: should RiskGuard refuse a SHORT for a strategy with no long of its own on spot?)
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/desk/core/portfolio.py`, `tests/desk/test_portfolio.py`
- **depends on:** NT-222 (done)
- **why:** QA of NT-222: (1) `mark()` is the only way to get an `AccountState` and it mutates (equity curve, drawdown): add a read-only `account_state(marks)` that changes nothing, for RiskGuard and the strategy context; (2) positions restored from sqlite raise KeyError on close because `_entry_costs` has no entry: add a restore path (`Portfolio.restore(positions, cash, ...)`) with a test that a restored position closes with correct P&L; (3) A5.3 says the Portfolio stores the active bracket per position, it has none: add `set_bracket/get_bracket` cleared on close, per CONTRACTS A5.3; (4) NaN/inf price or qty accepted silently (cash NaN): refuse with ValueError; a NaN mark must not leave the drawdown at 0; (5) dust: a sell 1e-14 above the held quantity opens a 1e-14 SHORT: apply the close tolerance consistently; (6) `allow_short` should derive from `Instrument.is_spot` or be documented; one strategy's position can go SHORT on a spot account while the netted base balance stays >= 0: decide against RiskGuard's per-strategy rule (report the decision); `AccountEvent` is built by the ExecutionEngine (note only).
- **acceptance:** each point with a test that fails on its mutant; the existing 23 portfolio tests unchanged; ruff; `import neural_trade.desk` imports stay light.
- **source:** QA of NT-222 (2026-10-16)

### NT-287

**Market store scaling and shared retry helper (QA of NT-220)**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/desk/data/store.py`, `src/neural_trade/desk/store/db.py` (or a new `desk/store/sqlite_util.py`), `tests/desk/test_market_store.py`, `tests/desk/test_db.py`
- **depends on:** NT-220 (done), NT-221
- **why:** (1) `store.py:164-168` rebuilds `sources` with a GROUP BY over every bar on each write: a 1-bar write on a 1M-bar store takes 0.25 s, and the resample cache re-reads the whole base series after any write (1.43 s at 1M bars); the live collector (DESK-2.3) and LiveSource (2.4) write every few seconds on the long file (about 4M bars): make the `sources` update incremental and invalidate the cache by range; (2) `store.py` calls the private `DeskDb._retry`: move it to a shared helper; (3) the store loads sklearn on first write or export through the preprocessors' imports (note).
- **acceptance:** a 1-bar write on a 1M-bar store under 50 ms and a cached read after it under 100 ms (numbers in a test with a smaller store and a ratio check); outputs byte-identical to today on the existing tests; the race tests unchanged and green.
- **source:** QA of NT-220 (2026-10-16)

### NT-288

**DESK-0.8/1.5 follow-ups from QA of NT-221 and NT-226**

- **status:** todo
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/desk/data/{importers,sources}.py`, `src/neural_trade/desk/cli.py`, `tests/desk/test_importers.py`, `tests/desk/test_sources.py`
- **depends on:** NT-221, NT-226 (done)
- **why:** (1) the importer lets through what `validate_ohlcv_frame` does not check: an inf high, high below low, off-grid timestamps (00:00:30 at tf=1), conflicting duplicate rows (the last wins silently): refuse or warn with a count; (2) the bar-size check is skipped below 3 bars; (3) two concurrent `desk init` runs can both create a token (use exclusive create); (4) a relative `--home` resolves against the project root, not the cwd (decide and document); (5) `HistoricalSource.history()` returns columns ts,o,h,l,c,v while CONTRACTS `StrategyContext.bars` promises ts,open,high,low,close,volume: decide with DESK-1.6 (rename in the source, or adapt in the context); (6) no test pins the ms-exact close boundary on the causality side (mutation 'close + 2' survives): add the test; (7) the default `--symbol BTC/USDT` would mislabel the long Bitstamp file: the import docs must say to pass `--symbol` and `--provenance`.
- **acceptance:** each point fixed or decided with a test that fails on its mutant; ruff; existing tests unchanged.
- **source:** QA of NT-221 and NT-226 (2026-10-16)

### NT-289

**DESK-1.2 completion from the re-QA of NT-223 (must land before DESK-1.3 relies on RiskGuard)**

- **status:** done 2026-10-16 (merged abe61fee; implementer Sonnet 5.5 medium 001075f + lead decision efa9001 (size_frac clipped to cash on PAPER/LIVE, cash check off on BACKTEST, dust close); QA Opus 5.5 medium: PASS: realised_equity equals the oracle's equity_cash within 2e-12 over a 6-fill sequence with fees and slippage; 49 of 50 duplicate reduce orders denied; 7 of 8 own mutants killed; fast suite on the merged head: see STATUS. Follow-ups: NT-292.)
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/portfolio.py`, `src/neural_trade/desk/core/risk.py`, `tests/desk/test_portfolio.py`, `tests/desk/test_risk.py`
- **depends on:** NT-223, NT-286 (done)
- **why:** (1) lead's decision (CONTRACTS A5.1/A5.9 now say so): size_frac resolves on realised equity = `Portfolio.realised_equity()` = cash + sum of signed_qty x avg_price over open positions (equals the oracle's equity_cash when flat; a margin short must not size at 1.5x leverage): add the method to Portfolio, use it in RiskGuard (the binding check) and document it for the SimBroker; the QA cases: another strategy long 25 at 200, cash 5000: BUY size_frac 0.5 = 25 (not 12.5); margin short 25 at 200: size_frac 1.0 = 50 (not 75); (2) mutation M6 survived: add a test that a flip order in ACTIVE keeps the notional and rate limits (only the closing part is exempt); (3) orders waiting to fill are unknown to the guard: 50 separate SELL 10 against a long of 10 are all allowed: add a `committed_reduce_qty` argument to `check` (the ExecutionEngine passes the quantity already committed to open reduce orders of that position) and a test; (4) offset bracket legs get no side check (a BUY with take-profit offset -50 passes): check the sign per CONTRACTS tp_is_offset; (5) clipping to the size step leaves an unsellable remainder below min_qty (0.0015 -> 0.001): report in the decision, clip UP to the whole position when the remainder is below min_qty and the position is being closed (reduce_only or exit), tested; (6) `insufficient_cash` ignores fees: include the fee of the account's cost profile at the order price; (7) NOT decided here, owner-facing for DESK-6.2: HALTED denies the engine's own TIME and EOW exits and bot exits; the kill switch must keep a manual explicit close-position path (a `force_reduce` command that bypasses HALTED for reducing orders only, journalled): note it in NT-272.
- **acceptance:** each point with a test that fails on its mutant (do the mutation); existing tests for NT-222, NT-286 and NT-223 unchanged in meaning; ruff; qa checks the five QA cases of point 1 with its own numbers.
- **source:** re-QA of NT-223 (2026-10-16)

### NT-290

**Lab datasets: reserved Windows device names and a size-only cache test (QA of NT-263)**

- **status:** done 2026-10-16 (merged after lead verification of 59d766b: 64 dataset tests pass; the 31 reserved names in 8 spellings, trailing dots and spaces and the superscript variants are refused before any filesystem call, which I re-checked with 8 names; two mutants fail the new tests)
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/desk/lab/datasets.py`, `tests/desk/test_lab_datasets.py`
- **depends on:** NT-263 (done)
- **why:** `export_dataset` accepts `NUL`/`NUL.csv` (fabricated path and sha, writes nothing), fails with a raw FileNotFoundError for `aux`, `COM1`, `LPT1.csv`, and refuses `CON` only by the exists() accident (with overwrite it would write to the device). Add the reserved names CON, PRN, AUX, NUL, COM1-9, LPT1-9 (with or without an extension, any case) to the refusal in `_target` (`datasets.py` about line 128) and a test for each; add a test that a size-only change invalidates the cache (the mutant without size survives).
- **acceptance:** the listed names raise DatasetError (tested, parametrized); the size-only mutant fails a test; existing tests unchanged; ruff.
- **source:** QA of NT-263 (2026-10-16)

### NT-291

**Lazy `neural_trade.notebook` package: importing a submodule such as `longrun` must not load TensorFlow or pandas**

- **status:** done 2026-10-16 (merged a0b74dc0; implementer Sonnet 5.5 medium 26d529c; lead-verified: PEP 562 lazy exports, 553 targeted tests passed incl. the notebook and control-panel suites, the eager-import mutant fails the new tests; pandas, TensorFlow and ipywidgets no longer load for `import neural_trade.notebook.longrun`).
- **priority / type / role:** P1 / infra / implementer
- **area:** `src/neural_trade/notebook/__init__.py`, `tests/test_notebook_lazy_import.py` (new), `TESTING_DOCUMENTATION.md`
- **depends on:** none
- **why:** QA of NT-265 found that `import neural_trade.notebook.longrun` loads tensorflow and pandas because `notebook/__init__.py` eagerly imports `session`, `backtest_ui`, `calibration_ui` and `runs`; the package docstring claims 'Nothing here imports TensorFlow at import time'. The desk server must never hold TensorFlow (PLAN A1.4, A3) and every desk module that reuses `longrun` (NT-265 runs, NT-249 job runner, NT-269) imports it. Fix without changing behaviour: PEP 562 module `__getattr__` (and `__dir__`) in `__init__.py` that resolves the exported names `BacktestExplorer`, `CalibrationExplorer`, `TrainingSession`, `load_run_blocks`, `pick_run`, `servable_runs` lazily on first access; `__all__` unchanged; `from neural_trade.notebook import TrainingSession` still works (the notebooks and `tests/test_control_panel.py` use it).
- **acceptance:** (1) a subprocess test: `python -I`-style fresh interpreter with this checkout's PYTHONPATH, `import neural_trade.notebook.longrun` and `import neural_trade.notebook.run_report`... loads none of tensorflow, keras, pandas? (pandas only if the submodule itself needs it: state which), ipywidgets; (2) `from neural_trade.notebook import TrainingSession, BacktestExplorer, CalibrationExplorer, load_run_blocks, pick_run, servable_runs` still works and returns the same objects as before (identity with the submodule attributes); `dir(neural_trade.notebook)` lists `__all__`; (3) the existing tests that touch the notebook package pass (tests/test_control_panel.py, tests/test_atomic_write.py, tests/test_notebooks_thin.py, tests/test_notebook_tooling.py) and `scripts/notebooks/check.py` is not needed; (4) ruff; fast suite by the lead; a mutation (restore the eager import) fails the new test.
- **source:** QA of NT-265 (2026-10-16)

### NT-292

**RiskGuard hardening from the QA of NT-289 (runs in parallel with DESK-1.3; additive: no signature may break)**

- **status:** done 2026-10-16 (merged b7179f12 after qa PASS on 76e9eb7: fuzz of 20,000 spot orders, final cash never below -1.2e-10 (one ULP); gross cap, whole-position close, committed capacity, bools; 7 of 7 own mutants killed. Follow-ups: NT-293)
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/risk.py`, `src/neural_trade/desk/core/portfolio.py`, `tests/desk/test_risk.py`, `tests/desk/test_portfolio.py`
- **depends on:** NT-289 (done)
- **why:** (1) lead's decision: the cash clip must include the slip rate (half_spread + slippage) as well as the fee, so a PAPER account never overdrafts (QA: fee 10 bps + slippage 5 bps, size_frac 1 -> cash -4.985); (2) `Portfolio(kind=BACKTEST)` and `RiskGuard(costs=RESEARCH_ZERO)` are silent defaults that switch the cash check and the fee off for a mis-built PAPER/LIVE account: `costs` default becomes None, allowed (meaning research_zero) only when `portfolio.kind` is BACKTEST, otherwise `RiskGuard` raises ValueError at construction; `Portfolio` keeps its default (DESK-1.3's factory passes the kind explicitly, tested there) but `RiskGuard` logs nothing silently: add a read-only property `cash_check_active`; (3) account-level gross exposure: new `RiskLimits.max_gross_exposure_frac` (default 1.0 for non-margin... use `None` = off for BACKTEST; for PAPER/LIVE default 1.0 of realised equity, margin instruments included) so that N strategies cannot lever the account (QA: two strategies each long 100 at 100 leave cash -10000 and a third still sizes 100): deny `max_gross_exposure` for orders that raise gross exposure above the cap, reducing orders exempt; (4) a position at or above min_qty but below min_notional cannot be closed (reduce_only denied `min_notional`): a closing order of the whole position is exempt from min_notional (and min_qty for the dust case); (5) `dust_close` compares the uncommitted capacity, not the position: with committed 9.9995 on a long of 10, SELL 1 is allowed at qty 0.0005000000000006111 (below min_qty, float noise): the snap applies only when the order closes the WHOLE position (committed = 0) and the result is rounded to the size step otherwise or denied `reduce_exceeds_position`; add the test that kills QA mutant C (dust close only when the whole position is dust); (6) a spot size_frac SELL exit of a long smaller than equity is denied `spot_sell_exceeds_balance` instead of clipped to the holding: clip reducing size_frac SELLs on spot to the holding; (7) `True` accepted as an offset (bool is an int): reject bools.
- **acceptance:** each point with a test that fails on its mutant (do the mutation); NT-223/NT-289 tests unchanged in meaning except where a point changes a documented behaviour (comment citing this item); ruff; qa re-checks the QA cases with its own numbers.
- **source:** QA of NT-289 (2026-10-16)

### NT-293

**RiskGuard follow-ups from the QA of NT-292**

- **status:** done 2026-10-16 (merged after qa PASS on 57f26a4: 24,000-case fuzz against exact Fraction arithmetic, worst final cash -4.7e-11 up to 1e6 (about one ULP), 8 of 9 own mutants killed; the survivor (step-down with committed > 0) is safe and noted as P3)
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/risk.py`, `tests/desk/test_risk.py`
- **depends on:** NT-292 (done)
- **why:** (1) lead's decision: the gross exposure cap applies to MARGIN instruments only; on spot the cash check binds (QA: spot long 50 at average price 100, mark 200, cash 5000: a BUY of 10 was denied `max_gross_exposure` because gross is valued at marks while equity is at average prices; and the cap stopped spending cash after a rally); keep `max_gross_exposure_frac` semantics for margin and document it; (2) the cash comparison has no relative epsilon: cash can end one ULP negative (-1.16e-10 at cash 1e6 with a 1e-8 step): compare with a relative epsilon of 1e-12 of the order cost in the clip and the explicit-qty check; (3) resting opening orders are counted by neither the cash check nor the gross cap (two resting LIMIT BUYs each sized to all the cash both pass): add an optional `committed_open_notional=0.0` argument to `check` (additive; the ExecutionEngine passes the notional of its live opening orders, per strategy-agnostic account total) used by the cash check (spot) and the gross cap (margin) and the max-position check; test; (4) record in the docstring that cross-strategy hedges do not net (an engine decision, unchanged).
- **acceptance:** each point with a test that fails on its mutant; existing tests unchanged in meaning; ruff; qa re-checks with its own numbers.
- **source:** QA of NT-292 (2026-10-16)

### NT-294

**EventBus: isolate handler exceptions (found by QA of NT-224)**

- **status:** done 2026-10-16 (merged after lead verification of 5a37446: 11 bus tests pass, ruff clean, three mutants fail tests as reported by the implementer; no QA agent: a small module with literal-sequence tests)
- **priority / type / role:** P1 / bug / implementer
- **area:** `src/neural_trade/desk/core/bus.py`, `tests/desk/test_bus.py`, `TESTING_DOCUMENTATION.md`
- **depends on:** NT-217 (done)
- **why:** `EventBus.publish` stops at the first raising handler, so a crashing bot or panel handler makes every later subscriber (journal mirrors, UI, alerts) miss that event. NT-224 isolates its own publishes but the bus is shared (alerts, bots, UI, websocket hub). Lead's decision: publish delivers to EVERY subscriber in subscription order; handler exceptions are caught, logged (logging module) and kept in `bus.errors` (bounded, last 100, each with topic, handler repr, exception) and reported to an optional `on_error(topic, handler, exc)` callback given to the constructor; `publish` returns normally. A `strict=True` constructor flag keeps the old fail-fast behaviour for tests. Subscription order, unsubscribe-during-publish snapshot semantics and idempotent unsubscribe stay as they are (tests unchanged in meaning).
- **acceptance:** tests with literal sequences: handler 2 of 3 raises, handlers 1 and 3 receive the event, errors recorded with topic and exception, on_error called once; the old fail-fast test becomes the `strict=True` test; a handler that unsubscribes itself while raising; a subscriber added during publish does not get the current event; mutation (catch removed) fails; ruff; existing desk tests green (the engine tests in tests/desk/test_execution.py must pass unchanged).
- **source:** QA of NT-224 (2026-10-16)

### NT-295

**ExecutionEngine integration of the RiskGuard commitments (from the QA of NT-293)**

- **status:** done 2026-10-27 through NT-299 (the blocked branch nt-295 is an ancestor of the merged nt-299; its acceptance is met there, see NT-299)
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/execution.py`, `src/neural_trade/desk/core/risk.py`, `tests/desk/test_execution.py`, `tests/desk/test_risk.py`
- **depends on:** NT-224, NT-293, NT-294
- **why:** lead's decisions: (1) the engine computes `committed_open_notional` from its live OPENING orders (not reduce orders) as notional x (1 + taker_or_maker_fee + slip), the QA showed that fees and slip of resting orders are otherwise not reserved (cash short by up to committed x (fee + slip)), and passes it to `RiskGuard.check`; (2) `committed_open_notional` is an account total but max-position is per position: add a second optional keyword `committed_position_notional` (the live opening notional of the same strategy and instrument) used by max-position only; the engine passes both; the account total stays for cash and the gross cap (over-strict reading removed); (3) a stop buy can gap above its trigger (`stop_fill` fills at max(trigger, open)): the binding check at the fill (CONTRACTS A5.1: RiskGuard checks at submit on an estimate and at the fill on the resolved quantity) must exist: the engine re-runs RiskGuard.check(record=False) with the fill price for orders whose fill price differs from the checked price by more than the tolerance, and the SimBroker (NT-225) rejects or clips with the reason; define the minimal behaviour (REJECT the fill as `fill_price_check_failed` for an explicit-qty stop; clip size_frac) in CONTRACTS A5.1 first (lead edits), then implement; (4) P3 from QA: with `size_increment` 0 a size_frac order is denied instead of clipped when cash / unit rounds up; add the test that kills the step-down-with-committed mutant.
- **acceptance:** each point with a test that fails on its mutant; qa checks with its own numbers; existing tests unchanged in meaning.
- **source:** QA of NT-293 (2026-10-16)
- **note (lead, 2026-10-16):** also from the qa-deep of NT-224 (the engine is merged): (a) `submit` sends an unrounded trigger_price (STOP_LIMIT at tick 0.01 sends price 100.0 but trigger 100.004): round it in submit as modify does; (b) journal overflow gaps: wrap `on_overflow`/RiskGuard.halt in try/except so a fill is never left half-written, re-assert the halt while pending is above the limit (the engine stayed ACTIVE after outage-halt-resume-outage), journal the `journal_unavailable` halt itself; (c) re-entrancy: a bus subscriber that calls `engine.apply` during a publish reorders the journal (fill b journalled before fill a): the engine must refuse re-entrant mutation with a clear error (a `_publishing` flag) or queue commands issued from handlers until the publish ends (choose queueing; DESK-1.7 relies on it); (d) `_IDENTITY` lacks tif, bot_id, account_id; (e) a single `cancel()` broker failure should be journalled and wrapped in BrokerError like modify; (f) a late fill that flips a position (margin) or breaks the spot balance (the Portfolio raises OverfillError and nothing is journalled): journal a `late_fill_refused` / `late_fill_flip` record and halt via RiskGuard; engine/UI code must use `engine.is_live` / `open_orders()`, never `order.is_closed`; (g) the 2nd and later late fills are journalled `order_partially_filled`, not `late_fill`.

### NT-296

**Engine adoption of broker-originated exits and the BarBroker protocol (from the QA of NT-225)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/execution.py`, `src/neural_trade/desk/broker/base.py`, `src/neural_trade/desk/broker/sim.py`, `tests/desk/test_execution.py`, `tests/desk/test_sim_broker.py`
- **depends on:** NT-225, NT-295
- **why:** CONTRACTS A5 items 14-17 (lead 2026-10-16): (1) `ExecutionEngine.adopt(order)` as item 16 defines it, so the SimBroker's synthetic bracket exits stop raising UnknownOrder and the test harness stops writing into `eng._orders`; (2) `BarBroker` protocol (fill_exits, fill_entries, on_bar_intrabar, sync, fill_at_close) typed in `broker/base.py`, EOW fills requested by the engine through `fill_at_close(order)`; the free-form tag `fill_at='close'` is removed from sim.py (a manual or bot order must not be able to request a close fill) and the tests change accordingly; (3) QA P3s: `_bases` pruned when the position closes; a reducing fill with an equal bracket dict must not overwrite the remainder's offset base; a size_frac resting order filled in the same intrabar call as a bracket exit is sized on equity after that exit.
- **acceptance:** the 12-bar parity harness in test_sim_broker.py runs through `adopt` with no private access (a test greps the test file for `_orders` to make sure); adopt: tests for each rule of item 16 (HALTED still works, idempotent, refuses non-reduce-only and non-SUBMITTED orders, journals order_adopted, replay of the journal equals the live engine); tags['fill_at'] ignored (test); the 800-series parity fuzz of the QA (D:/nt/nt_qa/nt225_parity.py) still 0 divergences; mutation per point; ruff.
- **source:** QA of NT-225 (2026-10-16)
- **note (lead, 2026-10-27):** also (lead 2026-10-27): the SimBroker integration must call `ExecutionEngine.precheck_fill` before every fill and drop refused orders (see NT-304 point 5).

### NT-299

**NT-295 continuation with corrected decisions (branch nt-299 from nt-295 537071b4)**

- **status:** done 2026-10-27 (merged 9a4eb53d; Opus 5.5 medium implementer, repair 1 2fc5f85; qa-deep FAIL narrowly on 8c2513e (tests missed 7 of 14 mutants, a contract clause, gross cap at submit), then PASS on 6b31b1d: K1-K14 killed or equivalent, parity 640 own + 800 series 0 divergent, LIVE never loses a venue fact. Follow-ups: NT-304, NT-303.)
- **priority / type / role:** P1 / feature / implementer (Opus 5.5 medium, escalated)
- **area:** `src/neural_trade/desk/core/execution.py`, `src/neural_trade/desk/core/risk.py`, `tests/desk/test_execution.py`, `tests/desk/test_risk.py`, `docs/desk/CONTRACTS.md` (A5.1 rules (a)-(f) wording), `TESTING_DOCUMENTATION.md`
- **depends on:** NT-295 (blocked; its branch is the base), NT-225
- **why (new approach):** (1) CORRECTED decision F: a size_frac fill is NOT capped at the quantity reserved at submit; it is sized at the fill bar's open on `Portfolio.realised_equity()` as A5.1 says (equity x frac / mid), clipped by cash (PAPER/LIVE) and by the RiskGuard re-check; the reserved quantity serves commitments only; the parity probe D:/nt/nt_qa/nt295c_parity.py (OP[1]=99.5, OP[6]=104.5) must match the oracle exactly again and the existing parity test gets those entries (opens below the previous close) as a regression; (2) the max_position hole: RiskGuard's `after` position must subtract the committed reduce quantity, and a non-reducing fill of an order that was opposite the position at submit is re-checked even in ACTIVE; probes C1a, C1b, C2, C3 (spot variant must not raise OverfillError unjournalled) become tests; (3) `modify` passes `prior_order_notional` (probe E1: BUY 10 at 100 with max_order 1000, 9 filled, modify to 18, must be denied); (4) `precheck_fill` journals the refused excess once per order (probe A2 showed four records); the fee of a clipped fill is scaled to the applied part (QA mutant Q2), the precheck limit counts the filled quantity (Q3), a clipped late fill flagged not-dead adds no spurious `order_canceled` (Q11); (5) LIVE must never lose a venue fact: every LIVE fill the engine cannot apply (spot with no balance, a second fill of an unresolved size_frac order, a fill on an EXPIRED order, a fill before the accept event, an unknown client_id) is journalled as `venue_fill_unbooked` with the fill and an order snapshot, RiskGuard is halted, and only then may the call raise; `resolved_qty` is mandatory on LIVE size_frac accepts (REJECT the accept otherwise and halt); (6) CONTRACTS A5.1 rules (a)-(f): fix (a) vs (d) conflict (a reducing size_frac fill is sized at the fill, never refused for exceeding the submit reservation), (b) says late fills are always re-checked but LIVE skips the check (state it), (f) journals once.
- **acceptance:** each point a test with literal numbers that fails on its mutant (the implementer does the mutation); the QA fuzzers D:/nt/nt_qa/nt295c_qfuzz.py and the six-patch nt224c variant stay green; the parity harness of NT-225 (D:/nt/nt_qa/nt225_parity.py, 800 series, 0 divergences) is re-run on the merged tree; qa-deep verifies.
- **source:** qa-deep of NT-295 (2026-10-16)

### NT-300

**Portfolio DUST is absolute (found by QA of NT-227, series 160)**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/desk/core/portfolio.py`, `tests/desk/test_portfolio.py`
- **depends on:** none
- **why:** `DUST = 1e-12` is an absolute quantity: at prices above 1e15 with equity near 10 the quantity is below it and the position vanishes (parity series 160 of the NT-227 QA). Make the dust threshold relative to the instrument (`size_increment`, else a fraction of the position notional) and document; a test with price 1e17.
- **acceptance:** the series-160 case matches the oracle; the existing portfolio tests unchanged; ruff.
- **source:** QA of NT-227 (2026-10-27)

### NT-301

**Engine performance and memory for long backtests and live bots (blocks DESK-1.7 long runs)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/desk/core/execution.py`, `src/neural_trade/desk/core/risk.py`, `src/neural_trade/desk/core/portfolio.py`, `src/neural_trade/desk/broker/sim.py`, `src/neural_trade/desk/core/strategy.py`, their tests, `TESTING_DOCUMENTATION.md`
- **depends on:** NT-299 (done)
- **why:** qa-deep of NT-227 measured: (1) `ExecutionEngine._orders`/`_originals` are never pruned and `_committed_reduce`, `open_orders` and `_resting` loop over every order ever submitted: on the 43,500-bar CSV with 43k orders a backtest slows from 1.46 s to 8.61 s per 1000 bars (flat 1.25 s when closed orders are pruned), 193 s in total; (2) memory-only growth: `SimBroker._closed`/`resolved`, the engine's `_trades`, `RiskGuard._sent` (never popped when max_orders_per_minute is None), `Portfolio._seen`, `StrategyContext._mine` (RSS 145 to 304 MB over 200k bars and 100k trades); (3) about 95% of a TA strategy's per-bar time is `ctx.bars(2)` in pandas (`_cut`): a desk backtest of the CSV takes about 60 s against 2.3 s for the oracle. Lead decisions: closed orders are archived out of `_orders` into a bounded ring (default 10,000, configurable; the journal remains the record) keeping every public lookup working (`order(client_id)` falls back to the archive; duplicate trade_id and client_id protection survives through compact id sets bounded by an LRU of the last 1M ids); live orders are indexed by (instrument, strategy); `RiskGuard._sent`, `Portfolio._seen`, `SimBroker._closed`, `StrategyContext._mine` get bounds; `StrategyContext.bars(n)` and `CloseFeed` get a fast path that uses the cached current bar when the last seen bar is the immediate predecessor (no pandas cut), with exactly the same values.
- **acceptance:** time per 1000 bars flat (within 20%) from 10k to 43.5k bars with 43k orders, asserted in a test with a counter instead of wall time plus one measured run logged; RSS growth under 50 MB over 200k bars and 100k trades (logged); every existing engine, risk, broker and strategy test unchanged in meaning; the 800-series SimBroker parity, the strategy parity drivers and the journal-replay fuzz stay green; qa-deep verifies.
- **source:** qa-deep of NT-227 (2026-10-27)

### NT-302

**Lab scenarios: exclusive create (found by QA of NT-264)**

- **status:** todo
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/desk/lab/scenarios.py`, `tests/desk/test_lab_scenarios.py`
- **depends on:** NT-264 (done)
- **why:** `copy_with_edits` checks `target.exists()` then `atomic_write_text` (`os.replace`), so with 8 threads copying one name 1 to 4 callers returned ok and the file kept one writer's content. Use an exclusive create (`os.link` of the temp file, or a lock sentinel as in D-065); the loser gets FileExistsError.
- **acceptance:** the 8-thread, 5-round race test: exactly one ok per round; a mutation fails the test.
- **source:** QA of NT-264 (2026-10-27)

### NT-303

**Small follow-ups of the QA rounds of 2026-10-27 (batch)**

- **status:** todo
- **priority / type / role:** P3 / polish / implementer
- **area:** `src/neural_trade/desk/**`, `tests/desk/**` (each point names its file)
- **depends on:** NT-299, NT-227, NT-268 (done)
- **why:** (1) `strategies/__init__.py:1-9` docstring stale after repair 2; (2) `tests/desk/test_online_kernels.py` hard_series misses sign-mixed near-zero values and -0.0 and all-NaN windows (mutants K4, K6); (3) the Bollinger search space has dead regions (period 5-9 with k >= sqrt(period-1) never trades): note in the ParamSpec docs; (4) pyproject pins `pandas>=2.0` while the kernels are bit-exact for pandas 2.3.3: log a warning at import of `strategies/_online.py` when the version differs; (5) `PredictorCache._key` ignores the calibration files (a recalibrated bundle keeps serving the stale Predictor): include them and evict on promote; (6) `overlay()` raises ValueError below 60 bars while its docstring promises null rows: return null rows (lead decision) and fix the docstring; (7) `ModelRegistry._scores` uses private `LabRuns._row/_item`: add public accessors; (8) test gaps O9 (a gap landing exactly on an absolute bracket level) and O3 (resolved_qty_exceeded label when the check also denies); (9) mutant runners must require a FAILED line, not any non-zero exit; (10) `copy_with_edits` drops YAML comments (cosmetic: note it); (11) CONTRACTS A5.1 (d) wording: narrow to 'a fill that crosses resolved_qty' (a fill on an already FILLED order follows A4).
- **acceptance:** each point fixed or recorded; ruff; tests green.
- **source:** QA rounds of NT-227, NT-299, NT-264, NT-268 (2026-10-27)

### NT-304

**LIVE venue-fact rules in the engine, before DESK-6.1 (from the qa-deep of NT-299)**

- **status:** todo
- **priority / type / role:** P1 / feature / implementer (Opus 5.5 medium: engine code)
- **area:** `src/neural_trade/desk/core/execution.py`, `tests/desk/test_execution.py`, `docs/desk/CONTRACTS.md` (A4 journal kinds, A5.1, A5.9)
- **depends on:** NT-299 (done), NT-301
- **why:** lead decisions on the qa-deep questions: (1) on LIVE a fill beyond an explicit-qty order's quantity is booked in FULL (the books equal the venue) with an applied `fill_refused` record and a halt, exactly like a resolved size_frac order; `venue_fill_unbooked` stays for fills the Portfolio cannot hold; (2) any venue order event on a REJECTED order (including the cancel acknowledgement the engine requested after `resolved_qty_missing` and a venue accept after a timed-out submit) is journalled as `venue_order_event_on_rejected` and ignored without raising; (3) a re-check denial of a LIVE resolved fill still records the quantities (fill_qty, allowed_qty, refused_qty); (4) an operator reconciliation record: after a halt caused by `venue_fill_unbooked` records the engine exposes `engine.unreconciled()` (the list of those records) and a journalled `reconciled` command clears them; (5) the SimBroker calls `precheck_fill` before every fill and drops refused orders (BarBroker contract, NT-296): write it into CONTRACTS A5.9; (6) several strategies' size_frac entries at the same open are all sized on the equity after the exits and BEFORE any entry (the engine's bound uses the same equity), so normal multi-strategy backtests do not journal fill_refused; RiskGuard cash and gross checks still bind.
- **acceptance:** tests with literal numbers for each point, mutation per point, the journal replay fuzz unchanged, the 800-series parity unchanged; qa-deep.
- **source:** qa-deep of NT-299 (2026-10-27)

### NT-305

**`TRUNK_INPUT_NORM`: per-channel standardisation of the recurrent trunk's input (opt-in; acc_recheck_v1 H1)**

- **status:** done (2026-11-28): merged as fa099807; merge batch with NT-306 on the merged head: fast suite 3556 passed + 1 pre-existing local failure (NT-313), slow suite 44 passed (35 min), golden 455/455, ruff clean; CI green on the pushed head 7aaab0a3 (run 46052696422). Implementer (Opus 5.5 per call, medium; 222k tokens, 61 min): a3855610 code + tests, f26cb24c evidence (golden 455/455, train-step graph hash identical, CPU smoke cells, stability 18 passed; fast suite: 6 subprocess failures from the broken editable install and the pre-existing NT-313 failure). QA (Opus 5.5 medium; 148k tokens, 38 min): PASS on all five criteria with its own evidence (golden, graph hash, mutation caught by the no-leak test, statistics survive calibration / best-epoch restore / save-load on a timed CPU cell, fast suite 1 pre-existing failure, stability 18 passed); extra: all 159 shared initial weights bit-identical between 'none' and 'standardize' (seeds 0 and 42). QA findings filed: NT-317 (screen-path leak test, P3); notes: the statistics are fixed at the initial indicator periods; a warm start from MODEL_PATH replaces them.
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/core/config.py`, `src/neural_trade/models/gru_attention.py` (and `gru_small.py` if the same block exists), the trainer hook that measures the statistics before the first step, a new test file, `docs/guide/config-reference.md` (generated)
- **depends on:** -
- **why:** the lead's re-check (D-069, acc_recheck_v1 SPEC_binance.md): the 82 indicator channels reach the Bi-GRU with standard deviations 0.06-229 (27 above 10, absolute values up to 1,466; the test/train std ratio has median 2.2), which can saturate the GRU gates; the network loses the linear direction signal its own skip carries.
- **acceptance:** (1) `TRUNK_INPUT_NORM: none` (default) is bit-identical to today: `scripts/golden_run.py verify` passes against `tests/fixtures/golden_nt117.npz`, and the traced train-step graph is unchanged. (2) `standardize`: each channel of the tensor entering the first recurrent layer of `gru_attention` is (x - mean_c) / std_c with mean_c, std_c measured on training-block windows only (up to 8,192 windows, indicators at their initial periods) before the first training step, frozen (non-trainable), saved and loaded with the weights, identical at train and inference (no batch statistics); a test shows the statistics never read validation, calibration or out-of-sample windows (planted values in those blocks do not move them). (3) A test shows that on standardised input every channel's training-sample mean is about 0 and std about 1 (tolerances stated), and that std_c has a floor (no division by ~0 for a constant channel). (4) The engine trains and scores a CPU smoke cell with the switch on (screen or tiny layout), the stored predictions load, and `scenario plan` accepts the override. (5) Tier 1 tests, `-m stability` for the model tests, ruff clean; the fast suite on the branch; `TESTING_DOCUMENTATION.md` regenerated if tests were added.
- **source:** acc_recheck_v1 (2026-11-27), input-audit finding F3; tactical AUDIT C3 on nt-tactical.
- **note (lead, 2026-11-28, acc_recheck_v1 H1):** arm `chan_norm` on 9 Binance folds, 1 seed: h1 AUC +0.0009 [-0.0118, +0.0137], inconclusive; every guard-rail passed with small positive effects (AUC h0 +0.009, h2 +0.010; CRPSS +0.007 to +0.011), none significant. Carry it into a multi-seed confirmation (D-070) with NT-307.
- **note (lead, 2026-12-02, funnel_night_v1):** part of the `hygiene` bundle that stage 3 confirmed on size; the default from NT-323 (D-073). Attribution screen (exploratory, 1 seed, set A): dropping it from the bundle loses size +0.0078 [−0.0022, +0.0177] (7/9 folds), direction +0.0016 [−0.0035, +0.0067]: not shown needed.

### NT-306

**`VARIANCE_CONTEXT`: HAR information for the variance heads (opt-in; acc_recheck_v1 H2)**

- **status:** done (2026-11-28): merged as b562ce05 (only TESTING_DOCUMENTATION.md conflicted, regenerated; the merged head re-verified by the lead: golden 455/455 equal, the two new test files 29 passed, ruff clean); merge batch: fast suite 3556 passed + 1 pre-existing local failure (NT-313), slow suite 44 passed, CI green on 7aaab0a3 (run 46052696422). Implementer (Opus 5.5 per call, medium; 307k tokens, 80 min): 2aba2f06 (the 7 features as constant extra window channels, WindowNormalizer statistics on training anchors only, zero-initialised context term in each variance head, Predictor support; golden 455/455, switch-off graph sha identical, CPU smoke cell). QA (Opus 5.5 medium; 168k tokens, 28 min): PASS on all five criteria (features recomputed on the real Binance file to 1.6e-10, alignment and causality checked, 6 mutations each caught, all shared initial weights identical including the skip kernels, engine plan and a CPU cell on the H2 layout, fast suite 1 pre-existing failure). QA findings filed: NT-318 (P3).
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/core/config.py`, the data path that builds windows and their per-anchor arrays (`src/neural_trade/data/`), the model's variance heads (`src/neural_trade/models/gru_attention.py`, `head_kit.py`), the trainer and the scorer's inference path as needed, a new test file, the generated config reference
- **depends on:** -
- **why:** the lead's re-check (D-069): the network's variance head loses to a HAR forecast in all 30 stored control cells (h1 Spearman -0.067 [-0.103, -0.031]) and to a trailing 60-bar realised-volatility Gaussian on CRPS; the head sees only the 60-bar window, while HAR uses realised variance over up to 1,440 bars and the time of day (tactical H53, H77, P2).
- **acceptance:** (1) `VARIANCE_CONTEXT: false` (default) is bit-identical to today (golden verify passes; traced train-step graph unchanged). (2) `true`: per decision bar t, from bars up to t only: log of the trailing mean squared 1-minute log return over 15, 60, 240 and 1,440 bars, sin and cos of the UTC time of day, a UTC weekend flag (7 features); standardised with training-block anchor statistics only; a causality test (changing any bar after t leaves the features at t unchanged) and a no-leak test (planted values outside the training block do not move the standardisation statistics). Missing history at the data start is filled with the training mean (0 after standardisation) and counted in the run's meta. (3) The features enter each horizon's variance head as a linear term added to its pre-activation, initialised at exactly zero (a test: at initialisation the model's outputs equal the switch-off model's with the same seed). (4) The engine trains and scores a CPU smoke cell with the switch on, stored predictions load, `scenario plan` accepts the override; the CLI `predict` path either supports the switch or refuses it with a clear error (stated). (5) Tier 1 tests, `-m stability` for the model tests, ruff clean; the fast suite on the branch; `TESTING_DOCUMENTATION.md` regenerated if tests were added.
- **source:** acc_recheck_v1 (2026-11-27), recompute and input-audit findings; tactical P2.
- **note (lead, 2026-11-28, acc_recheck_v1 H2):** arm `var_context` on 9 Binance folds, 1 seed: h1 CRPSS +0.0026 [-0.0064, +0.0117], inconclusive (guard-rails passed; CRPSS h0 +0.0109 [+0.0004, +0.0214]); pre-registered secondaries: Spearman of sigma with |move| +0.056 / +0.044 / +0.042 (all intervals above 0), QLIKE better at h0 and h2; it closes 40-65% of the gap to HAR. A confirmation study needs fresh folds (its inputs were chosen after HAR was measured on months overlapping fold -10) and several seeds; combine with NT-107.
- **note (lead, 2026-12-02, funnel_night_v1):** part of the `hygiene` bundle that stage 3 confirmed on size (+0.055 Spearman, 5/5 never-scored folds × 3 seeds); the default from NT-323 (D-073). Attribution screen (exploratory, 1 seed, set A): dropping it from the bundle loses size +0.0233 [+0.0061, +0.0404] (9/9 folds), about half of the bundle's size gain; direction unchanged. The only component the screen calls needed.

### NT-307

**The direction skip is never trained: give it standardised features and a fitted start**

- **status:** done (2026-12-02). (4) is `runs/experiments/funnel_night_v1/` (D-072), qa-deep PASS: the `hygiene`
  bundle (these fixes with `DIRECTION_DEEP_ZERO_INIT: true`, plus NT-305, NT-306, NT-311) against control on 5
  never-scored Binance folds × 3 seeds, NT-032 rule with Holm.
  - Size +0.0554 [+0.0252, +0.0857]: confirmed.
  - Direction +0.0197 [+0.0078, +0.0317] against +0.010: inconclusive, though 5/5 folds are positive.
  - CRPSS h1 +0.0177: improved.
  - Exploratory: `skipfix` alone screened direction +0.0163 [+0.0007, +0.0319] (stage 2, 1 seed). In the
    attribution screen every arm keeps about +0.02 direction, so the direction gain comes with these fixes.
  - The default follows in NT-323 (D-073). Follow-ups: NT-322.
- **history:** (1)-(3) were done and merged before (4) ran.
  - (1)-(3) merged in ca93a60a (branch `nt-307`, cf62fbfc, implementer Opus medium). **qa-deep PASS** on cf62fbfc:
    - golden recorded and verified by QA, 461/461 bit-equal;
    - the default graph is identical, down to the sha256 of the seeded initial weights, for 3 models;
    - the logistic start equals sklearn to 3e-7; the standardisation statistics are frozen, saved and restored;
    - both screen paths checked end to end;
    - 10 of 13 mutations killed. The 3 survivors are test gaps, not defects (NT-322).
    - Evidence: `runs/experiments/nt307/` (suite and golden logs), QA report `D:/Разобрать/nt/nt_qa/nt307q/QA_REPORT.md`.
  - (4), the GPU study: 2 arms × 3 seeds × 5 judgement folds that no choice used is about 30 cells at ~7 min, about
    3.5 GPU-h. That is over the 3-hour cap, so the owner decides (STATUS question E), unless the funnel (question C)
    runs a 1-seed screen first. The SPEC must set `DIRECTION_DEEP_ZERO_INIT: true` with `logistic`; otherwise the head
    does not start at the fit (QA finding 1: |P(up) - fit| up to 0.51).
  - Earlier note: the H1 arm `no_skip` of acc_recheck_v1 measured the cost of today's skip first.
- **priority / type / role:** P1 / bug / implementer
- **area:** `src/neural_trade/models/gru_attention.py` (skip features and Dense, lines ~26-36, 91-92), `models/head_kit.py:121`, the trainer hook pattern of NT-305, `core/config.py`, a new test file
- **depends on:** acc_recheck_v1 H1 result
- **why:** acc_recheck_v1 REPORT C0: the `DIRECTION_SKIP` kernel (glorot init, L2 1e-4, unstandardised scaled-dollar features with sd 0.4-5.3 plus the log of the window's 1-bar close-change volatility) moves about 0.1 in 150-800 steps; its logit has AUC 0.436-0.512 at every horizon of every capacity_v1 control fold and sd 2.3-4.9 logits at h0; the deep part alone has h0 AUC 0.538-0.566 against a served 0.471-0.533; seeds give unrelated skip kernels (within-fold seed sd of h1 AUC 0.025, part S).
- **acceptance:** (1) new switches with today's default (`DIRECTION_SKIP_INIT: glorot` | `zero` | `logistic`; `DIRECTION_SKIP_STANDARDIZE: false` | `true`), golden unchanged; (2) `standardize`: skip features standardised with training-block statistics, frozen and saved (as NT-305); `logistic`: before the first step the skip kernel and the head bias are set to an L2 logistic fit of the training-block labels (the loss's deadband mask) on the standardised features, so the initial P(up) equals that fit (test); (3) tests: no leak (planted values outside training do not move the fit), the fit's training-block AUC equals sklearn's; (4) a pre-registered study against control with at least 3 seeds per fold (NT-314).
- **source:** acc_recheck_v1 (2026-11-27), completeness critic of wf_559abf2b-323 (cpu_recheck/critic/).
- **note (lead, 2026-11-28, acc_recheck_v1):** H1 `no_skip` (skip removed before training) on 9 Binance folds: h1 AUC -0.0055 [-0.0181, +0.0071] (inconclusive), h0 +0.015 and h2 +0.013, heads coherent across horizons (Spearman of P(up) h0-h1 0.25 -> 0.73), but CRPSS h1 -0.014 and h2 -0.0095 (guard-rails failed). Post-hoc deletion of the trained skip lifts h0 +0.033, h2 +0.019. Removing the skip is not the fix; train it (this item).

### NT-308

**The long history file is not the reference market (owner decision)**

- **status:** todo (owner)
- **priority / type / role:** P1 / owner-decision / owner
- **area:** `Bitcoin_BTCUSDT.csv` (the owner's file), VISION "The reference setup", RUNBOOK "Data"
- **depends on:** -
- **why:** acc_recheck_v1 REPORT section 4 (tactical H91 confirmed independently): whole-dollar closes from 2022-08-11, 15.6x less volume than Binance (June 2025), a +4.4 bps premium, a file that starts before Binance BTC/USDT existed: likely Bitstamp BTC/USD; its clock is UTC+4/+5 (US DST) until a splice on 2024-09-13 (+51 bps jump), with DST seams (11 of 15 jumps above the 99th percentile) and a 1,160-minute gap ending 2025-03-15. Every MVP verdict so far was judged on its pre-splice 2023 folds, which overstate today's predictability by about 0.02 AUC.
- **acceptance (options for the owner; the lead recommends (c)):** (a) keep it, documented as Bitstamp-like history only; (b) re-stamp the pre-splice clock to UTC and mask windows that cross a seam, the splice or the gap; (c) replace the long history with Binance BTC/USDT 1-minute bars 2017-08..2025-09 (a download: an exception to D-050 that only the owner can grant).
- **source:** acc_recheck_v1 (2026-11-27), provenance agent of wf_f92848a3-26d.

### NT-309

**Honest yardsticks in every report: rv_gauss and HAR references, unmasked AUC, a contrarian baseline, paired baseline gaps**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974). Before: in-progress (2026-12-03 night, D-076): implementer (Sonnet medium) on `nt-309` from 0e834671. `scripts/notebooks/build.py` is also edited by NT-328 (notebook 10, in QA); NT-309 edits only the existing notebooks' table cells there. Implemented (Sonnet medium, ~237k tokens, ~1 h 36 min with waiting; `nt-309` 0dfe2509, code 4d4eb224, logs `runs/impl_logs/nt-309/`). It adds the baselines `rv_gauss`, `har` and `contrarian`, `auc_unmasked`, `baseline_gap/...` and `baseline_margin_z/...` (the report's own DM or bootstrap z), and the notebook 01 and 04 cells. The contrarian lag is each horizon's own (10/15/20), where acc_recheck used 15 for all; the lead accepts it (D-022: horizons are configuration). Golden equal. Fast suite: 3644 passed, 2 failed, both on the unexecuted notebooks 01 and 04. QA: qa-deep (statistics code). qa-deep (Opus high, ~247k tokens, ~17 min; `D:/Разобрать/nt/nt_qa/nt309/`) **FAIL on "the notebooks' tables updated"**: notebook 04's setup cell does not import `attach_reference_context`, so executing 04 raises a NameError. Every other part PASS, recomputed independently from raw bars on 4 stored cells, equal to every printed digit. rv_gauss CRPSS against `const_var` +0.037 on capacity_v1 f-95, acc_recheck's figure. The network's Spearman gap to HAR is -0.026 to -0.093 (z -3.2 to -4.8). Own Newey-West DM equals the code's z to 4 decimals. No leakage. Repair round 1 (same implementer): the import, executing 04 on the CPU as proof; the CLI and walk-forward reports on the same baseline definitions (their contrarian used lag 15 at every horizon under the same name); no future realised variance stored for a scored block; `to_markdown` prints the new numbers; a sign note in the guide; a known-answer test for HAR's OLS. Notebook 09 also shows the classification table, so the routine executes 01, 04, 09 and 10. Repair round 1 (same implementer, ~41k tokens; `nt-309` ba13deaf, code 2d9976e3): the import; the CLI and walk-forward reports on the same definitions, with the references; no future variance stored for a scored block; `to_markdown` rows; the sign note; a HAR known-answer test. Fast suite: 3649 passed, the 2 known notebook failures. Re-QA qa-deep (~174k tokens, ~22 min; `D:/Разобрать/nt/nt_qa/nt309r/`) **PASS on all eight parts**. Notebook 04 executes clean (15 figures); no unbound names in notebooks 00-09; 111 recomputed values bit-identical to round 1; walk-forward and scorer give the same 135 keys (max diff 0). Merged c6111b77, with TESTING_DOCUMENTATION regenerated; `build.py --check`, 135 tests and ruff on the merged tree. Left before done: the lead's notebook routine (01, 04, 09, 10). P3 findings: the alignment guard in NT-310, the rest in NT-344. Notebook routine (lead, 2026-12-03, on 0d2047cd): 01 executed on the GPU (run 20261202T223511Z-0d2047cd-dirty-09778eb4, 508 s), then 04, 09 and 10; `check.py`: 11 notebooks, 61 figures, all clean. The lead looked at notebook 10's 7 figures and a sample of 04's. The panel's "PROBE_GRADIENTS ... about 10% slower" note now gives NT-340's 1.7-2x. Notebooks 01 and 04 show the AUC-unmasked row and the rv_gauss, HAR and contrarian rows.
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/evaluation/baselines.py`, `evaluation/report.py`, `experiments/scorer.py`, notebooks that show the tables (through `scripts/notebooks/build.py`, D-028)
- **depends on:** -
- **why:** acc_recheck_v1 REPORT 3.2 and C6: the reported CRPSS uses `const_var`, which a trailing 60-bar realised-volatility Gaussian beats by +0.037; every network variance head loses to that reference (45 of 45) and to HAR (about -0.08 Spearman); the 5 bps evaluation mask raises AUC by 0.004-0.007; a one-feature reversal score beats the network on direction.
- **acceptance:** result.json and the eval report carry `baseline/rv_gauss/h*/variance/*` (scale fitted on cal), `baseline/har/h*/variance/*` (fitted on cal), `h*/direction/auc_unmasked`, `baseline/contrarian/h*/direction/auc`, and the network-minus-baseline differences; tests with literal numbers; the notebooks' tables updated; golden unchanged for the model outputs.
- **source:** acc_recheck_v1 (2026-11-27), eval-audit and verification.

### NT-310

**Prediction-alignment guard in the scorer**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 23:57, D-080): `implementer` (Opus medium) on `nt-310` from 9e414774. Implemented
  (~273k tokens, ~94 min; head e2e817c1, code b253daf0, local):
  - Stored predictions: anchors are checked against the rebuilt block's timestamps.
  - A TrainResult has no timestamps, so its rows are checked by content: last close and targets, within 1e-6 relative.
  - Lengths raise instead of truncating, at every site.
  - A future-information guard refuses a head with |AUC − 0.5| > max(0.25, 5 null SE on n_eff). The largest honest gap
    in 424 stored files and 1,323 report AUCs is 0.070.
  - Four stored runs rescore byte-identically; golden equal; fast suite 3867 passed; ruff clean.
  - Stated limit: a shift of the prediction arrays alone, against their own anchors, needs the trainer to stamp anchors.
  - Found, not done:
    - the TrainResult carries no anchors (`training/trainer.py`);
    - rescore, the desk lab and the run report load npz without the check;
    - `serving/predictor.py` still truncates `delta_raw`.
  - **QA PASS** (`qa`, Opus medium, ~156k tokens, ~18 min; `D:/Разобрать/nt/nt_qa/nt310q/`):
    - planted shifts on a real stored cell: anchors moved, the whole run moved, and the run moved with its anchors
      kept are each refused, naming the run and the row;
    - every length mismatch raises;
    - planted leaks trip the future guard;
    - QA's own scan of 424 files and 1,323 reports refuses none (max 0.070);
    - QA's rescore of four runs is identical;
    - 39 stored cells across 22 scenario groups pass the content match, with float32 round trips included.
    - The bound is sound under D-012 but loose: it catches only gross leaks, and a one-future-bar leak (AUC about
      0.6) passes.
  - **Merged** as 6b2109ae. The batch's suites on the merged tree (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite on 6f2635d5, 3960 passed; slow suite (D-059) on 03f3e033, 60 passed plus 30 census tests; ruff clean. **CI green on 03f3e033** (run 47208134644). **Done.**
  - Follow-ups: NT-367 (P2) and NT-368 (P3).
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/experiments/scorer.py:301-303`, `evaluation/frame.py:47-53`, `metrics/evaluate.py:85-89`, tests Also `cli.py:116-128` and `evaluation/walk_forward.py:25-34`, which attach the reference context to the test anchors without the scorer's length and `last_close` check (re-QA of NT-309, P3).
- **depends on:** -
- **why:** acc_recheck_v1 REPORT C7: a 1-bar shift of the predictions is not detected, PredictionFrame silently truncates, and P(up) built from the realised target scores AUC 1.0 without a warning. No stored number is wrong today.
- **acceptance:** the anchor timestamps stored with the predictions must equal the rebuilt block's (else the scorer fails loudly); length mismatches raise instead of truncating; a canary test plants future information and a 1-bar shift and expects failures.
- **source:** acc_recheck_v1 (2026-11-27), eval-audit.

### NT-311

**The momentum prior contradicts the data's reversal signal: ablate LAMBDA_EXTENDED_TREND**

- **status:** done (2026-12-02; lead's reading). `LAMBDA_EXTENDED_TREND: 0` is part of the `hygiene` bundle that
  funnel_night_v1 confirmed (qa-deep PASS) and D-073 adopts (NT-323). The item's own question was answered on the
  micro layout instead of the screen layout, exploratory, 1 seed, set A (REPORT "NT-311 on the stored predictions",
  `let_delta_raw.txt`; attribution screen `tables_attrib.txt`).
  - The prior does pull the price heads toward momentum. Spearman of `delta_raw` with the past move is −0.076 with the
    prior and −0.229 without it: −0.152 [−0.211, −0.094], 9/9 folds.
  - `delta_raw`'s direction AUC does not move: +0.0012 [−0.0061, +0.0085].
  - The bundle with and without the prior differs in no metric: size +0.0008, direction −0.0012, CRPSS −0.0033, none
    significant.
  - So the "if it moves, a pre-registered study" step is not needed. The deep part's own direction AUC is not stored,
    so it was not measured.
- **priority / type / role:** P2 / research / experimenter
- **area:** `losses/functions.py:322-358` (`extended_trend_loss`), `configs/default.yaml` (LAMBDA_EXTENDED_TREND 0.1)
- **depends on:** NT-314 (study design)
- **why:** acc_recheck_v1 REPORT C5: the term pulls each price head toward the past delta over the same 10/15/20 bars (momentum), while the only direction signal found anywhere is a 10-60-minute reversal; it has never been ablated.
- **acceptance:** a screen-layout check (D-048) of the deep part's direction AUC and of delta_raw's AUC, then, if it moves, a pre-registered study LAMBDA_EXTENDED_TREND 0 vs 0.1.
- **source:** acc_recheck_v1 (2026-11-27), completeness critic.

### NT-312

**Runs are not reproducible run-to-run in the default training mode: measure, decide, and widen the golden record**

- **status:** done (2026-12-04). Was: in-progress (2026-12-04, D-080). Points (1)-(3) are done; point (4) is open (implementer).
  - **Points (1)-(2):** `experimenter` (Opus medium, ~194k tokens, ~72 min, 39.5 of 60 GPU-minutes);
    `runs/experiments/nt312_determinism/REPORT.md`, written by the lead from the experimenter's text; evidence 55967e2e.
    - `DETERMINISTIC_GRU: true` is bit-identical in 3 processes, served weights included.
    - The default mode diverges from the calibration pass's first gradients (cuDNN GRU). The divergence is small at
      served epoch 2 (AUC range at most 0.0008) and grows with training.
    - The cost is about +34% per step, indicative only (CPU loaded).
    - `TF_DETERMINISTIC_OPS=1` already equals `enable_op_determinism()` in TF 2.10.
  - **Point (3):** D-082. Verdict studies set `DETERMINISTIC_GRU` in every arm, and the SPEC states its cost from a
    quiet pilot.
  - The experimenter wrote its stores in the main checkout, not in its pinned worktree. The light files were tracked
    by path (byte-identical to its branch), and nested store indexes are now ignored.
  - **Point (4) implemented** (`implementer`, Opus medium, ~226k tokens, ~87 min; head a6c4db9a, code 35694969, local):
    - `golden_run.py --setup wide` covers the shipped defaults (OHLCV, 14 families, the hygiene bundle) on a timed fold
      -2 with purge gaps. It takes 3-5 minutes on the loaded CPU.
    - Two processes give 466/466 byte-identical arrays.
    - The plants fail it: purge gap +1, an ATR default, and a 1-ULP Williams %R constant. The tiny record misses the gap
      plant.
    - New record `golden_nt312.npz`; the old records are kept; RUNBOOK names the wide record for refactors.
    - Fast suite 3964 passed; ruff clean.
    - **QA PASS** (`qa`, Opus medium, ~127k tokens, ~19 min; `D:/Разобрать/nt/nt_qa/nt312/`):
      - QA's own wide record, made in a separate process, is byte-identical to the committed one (467 of 467);
      - QA's four plants each fail verify: an instance count, the train block one bar shorter, a 1-ULP CCI constant, and
        LAMBDA_CRPS +0.001;
      - the tiny record still verifies;
      - an untagged record counts as tiny, and a mismatched `--setup` is refused.
    - **Merged** as ec456c4e. The batch's suites on 5d45614d: fast 4036 passed, slow 64 passed plus 30 census tests, ruff clean (`D:/Разобрать/nt/nt_qa/night_1204/`). **CI green on 5d45614d** (run 47237805130). **Done.**
- **priority / type / role:** P2 / bug / implementer
- **area:** `scripts/golden_run.py`, `tests/fixtures/`, the data and training path
- **depends on:** -
- **why:** acc_recheck_v1: part S R1 (a re-run of capacity_v1's control fold -92 seed 0 on 034e70ee differs from the stored cell: AUC h0 +0.012, h1 -0.0045, h2 +0.002; epoch-0 losses already differ) and the H parts' gate (the same code path, seed and fold, trained twice: AUC differences +0.035 / +0.011 / +0.020 at h0 / h1 / h2, all 44 stored arrays differ). R1 lies inside the gate's floor, so it is run-to-run noise, not evidence of a code change. The default mode is not the opt-in deterministic one (D-025); the noise is as large as the seed noise (part S) and as the effects studies look for. The golden record (tiny CPU setup) cannot see GPU nondeterminism.
- **acceptance:** (1) measure the run-to-run spread on the GPU in the default mode and in `seed_everything(seed, deterministic=True)` on one micro cell (3 runs each), with the step-time cost (D-018); (2) locate the nondeterministic op or data step if the deterministic mode does not remove it; (3) the lead decides (a decision entry) whether verdict studies run in the deterministic mode, given its cost and D-070; (4) extend the golden setup (OHLCV + 14 families, the micro layout's split path) so CPU-visible drift fails it.
- **source:** acc_recheck_v1 (2026-11-27), REPORT_seeds.txt.

### NT-313

**`scripts/check_run_evidence.py` breaks under a non-ASCII working-copy path**

- **status:** done 2026-12-01, lead-verified (P3 mechanical, D-060).
  - `toplevel()` now decodes git's bytes as UTF-8 (4c33efd2; merged in af41805c).
  - New test `test_a_repository_under_a_non_ascii_path_is_found_whatever_the_console_code_page`, under a `репо`
    directory with the code page forced to cp1251. It fails on the old code.
  - `tests/test_run_evidence.py`: 13 passed, including `test_every_run_cited_in_this_repository_is_tracked`;
    `runs/experiments/nt313/tests.log`. Fast suite on the merged tree: `runs/experiments/nt307/merged_fast_suite.log`.
  - Agent: implementer (Sonnet medium), about 105k tokens, 1 min.
- **priority / type / role:** P3 / bug / implementer
- **area:** `scripts/check_run_evidence.py` (`toplevel()`, `_git_paths`), `tests/test_run_evidence.py`
- **depends on:** -
- **why:** it decodes git's output with the console code page (cp1251), which corrupts `D:/Разобрать/...`; `test_every_run_cited_in_this_repository_is_tracked` fails locally with NotADirectoryError (WinError 267) on every branch since the move (seen by the NT-305 and NT-306 QA runs); CI (Linux, ASCII path) is unaffected.
- **acceptance:** git output decoded as UTF-8; a test with a non-ASCII repository path; the local test passes.
- **source:** NT-306 implementer and QA (2026-11-27).

### NT-314

**Verdicts on network arms need several seeds per fold**

- **status:** done (2026-11-28): D-070; OPERATING_MODEL "Seeds per fold" and `.claude/agents/experimenter.md` updated (lead; a planning-doc change, no QA per OPERATING_MODEL "QA is for items, not for bookkeeping").
- **priority / type / role:** P2 / process / lead
- **area:** `docs/OPERATING_MODEL.md` "Sweeps and pre-registered studies", `.claude/agents/experimenter.md`, the `/next` skill if it cites the rule
- **depends on:** -
- **why:** acc_recheck_v1 part S: the within-fold seed sd of h1 AUC is 0.025, as large as the fold-to-fold sd (0.023); the MVP's headline 0.535 is seed 0's, the best of three seeds (3-seed mean 0.523); a 1-seed 5-fold design cannot separate 0.535 from 0.52 (t half-width 0.028). The noise is seed plus run-to-run noise (the default cuDNN GRU is non-deterministic, NT-312).
- **acceptance:** the rule written where the study rules live: an arm-vs-arm verdict on network outputs uses at least 3 seeds per judgement fold (paired on the per-fold seed mean) or at least 15 judgement folds, with the power stated in the SPEC.
- **source:** acc_recheck_v1 (2026-11-27).

### NT-315

**Seed ensembles as a serving option**

- **status:** todo
- **priority / type / role:** P2 / research / implementer then experimenter
- **area:** `serving/`, the engine's scoring of a k-seed mean
- **depends on:** NT-307 (measure again after the fix; an ensemble also averages the run-to-run noise away)
- **why:** acc_recheck_v1 part S R3, on capacity_v1's folds (already used by a verdict, so descriptive): the logit-mean of 3 seeds raises h1 AUC by +0.016 [+0.006, +0.026] and h2 by +0.013 [+0.006, +0.020] over the mean single seed; CRPSS +0.004 to +0.005 at every horizon; still below logreg_lags at h0 and h1.
- **acceptance:** an engine option that trains k seeds per cell and scores their mean; a pre-registered study on fresh folds; the cost (k x training) stated.
- **source:** acc_recheck_v1 (2026-11-27), REPORT_seeds.txt.

### NT-317

**TRUNK_INPUT_NORM: a leak test for the screen path**

- **status:** todo
- **priority / type / role:** P3 / test / implementer
- **area:** `tests/test_trunk_input_norm.py`, `experiments/screen.py` (`_fit_trunk_norm`)
- **depends on:** NT-305
- **why:** NT-305 QA: a mutation that measures the statistics on the screen trial's validation windows survived every test; the code is correct by reading.
- **acceptance:** a test that the screen path fits on training windows only (planted validation values do not move the statistics); the mutation is caught.
- **source:** NT-305 QA (2026-11-27).

### NT-318

**VARIANCE_CONTEXT follow-ups (serving and consumers)**

- **status:** todo
- **priority / type / role:** P3 / feature / implementer
- **area:** `serving/predictor.py`, `data/windowing.py:242-245`, `data/processor.py:95-98`, `data/variance_context.py:296-300`, the visualisers that read `X_model`
- **depends on:** NT-306
- **why:** NT-306 QA: on frames shorter than about 1,441 bars the Predictor fills rv_1440 with the training mean silently; `X_model` carries 7 raw context channels (with NaN) when the switch is on, which visualisers may misread; naive timestamps are read as UTC without localisation.
- **acceptance:** a warning (and a count in the output) for short frames; visualisers slice the series channels only; naive timestamps localised explicitly; tests.
- **source:** NT-306 QA (2026-11-27).

### NT-319

**Adopt the HAR conformal scale (`CONFORMAL_SCALE: har`, branch nt-tactical-harscale) through QA and a paired study**

- **status:** todo
- **priority / type / role:** P2 / feature then research / lead (QA and merge of the tactical PR, D-033) then experimenter
- **area:** branch `nt-tactical-harscale` (e84fea7, based on 6871e8e: `calibration/har_scale.py`, `conformal.py`, `pipeline.py`, `core/config.py`, `training/trainer.py`, `tests/test_har_scale.py`)
- **depends on:** -
- **why:** acc_recheck_v1 6.3: on the default network's own Binance predictions (9 dev folds), a HAR scale instead of the trailing realised vol (D-008) improves the 90% interval score by 2.0-2.3% at every horizon (7-9 of 9 folds), narrows the intervals by 4-5% at equal coverage and flattens coverage across volatility terciles; tactical H85/H87 found 2-4.5% on unseen months. The branch is opt-in (default unchanged, golden 455/455 on its base) and was never QA'd or merged by the MVP.
- **acceptance:** (1) merge `nt-tactical-harscale` into remediation/plan after QA (conflicts with 70+ later commits resolved; golden unchanged; the refusal of training spans under 2 days kept); (2) a pre-registered study `realized_vol` vs `har` on judgement folds no choice used (the Binance folds of acc_recheck_v1 were used descriptively here, so new folds or the forward months), primary the interval score; (3) a default change only by a decision after a "better" verdict.
- **source:** acc_recheck_v1 (2026-11-28), cpu-har-intervals; tactical H85/H87.

### NT-320

**An unsigned target head: barrier-hit and big-move probabilities**

- **status:** todo
- **priority / type / role:** P2 / research / implementer then experimenter
- **area:** a new head and loss term behind a switch (models, losses, evaluation), a CPU baseline first
- **depends on:** NT-306 (the context inputs), NT-307
- **why:** acc_recheck_v1 6.3: on Binance BTC/USDT the vol-normalised barrier hit P(|r_h| > k sigma sqrt(h)) is predictable at AUC 0.57-0.61 and big moves (> 20 bps) at 0.70-0.73 with a 4-feature HAR logistic, against a direction AUC of 0.527; the network's variance head ranks them worse than HAR. Unsigned targets serve sizing and risk (the owner's drawdown goal) where direction does not.
- **acceptance:** (1) a CPU baseline record (HAR logistic, per horizon and k) in the evaluation report; (2) an opt-in head with a proper scoring rule (BCE) per horizon and k; (3) a pre-registered study under D-070: does the network head beat the HAR logistic out of sample (minimum effect fixed in the SPEC)?
- **source:** acc_recheck_v1 (2026-11-28), cpu-unsigned; tactical T10/T12 (barrier hits H3).

### NT-321

**A precomputed indicator bank: EMAs on a log grid of periods, computed once per dataset; learned periods by interpolation**

- **status:** done 2026-12-01, negative at step 1. Warm long-period EMAs (64-3,500 bars) add nothing beyond the HAR
  base on the 9 Binance dev folds, for any of the 4 targets at h = 15 bars. Warm and cold long-period EMAs score the
  same. Short EMAs add +0.0092 [+0.0001, +0.0182] to direction: the rule passes, but not after Holm over 20 tries.
  An exploratory GBM addendum (12 tries) found no non-linear gain over the logistic HAR base.
  - Evidence: [runs/experiments/nt321_bank_screen/REPORT.md](../runs/experiments/nt321_bank_screen/REPORT.md). The
    base AUCs reproduce acc_recheck_v1 cpu-unsigned to 4 decimals, and the noise control is never positive.
  - Lead-verified (a CPU screen, P2, no default or code changed; D-060). Steps 2-4 are not started, as acceptance
    (1) requires.
  - The page view is presentations/6_architecture_paths.html section 4.9. The bank remains an engineering option
    (step time, no cold start), not a source of quality.
- **priority / type / role:** P2 / research then feature / experimenter (CPU screen) then implementer
- **area:** CPU screen scripts first. Only if they pass: the data layer (a cached bank per dataset) and the
  indicators layer (interpolation over the bank), behind a switch.
- **depends on:** none for the CPU screen; NT-107 for the scale-free units of the trained version.
- **why:** the owner's idea (2026-12-01, [qa record](qa/2026-12-01-strategy.md)): compute the EMAs the indicators are
  built from once, before training, and use them both for checks and for training.
  - Today's window EMAs restart in every window. A 240-bar EMA in a 60-bar window gives 61% of its weight to the
    start value (page 6, section 4.2).
  - A bank of fixed periods on a log grid is computed once over the whole history: causal and warm. Linear
    interpolation in log period between neighbouring periods reproduces an EMA of any period in between. The
    feature error, as a share of the feature's RMS, is 0.18% median and 0.35% max on a ×1.2 grid (43 periods,
    2-4,000 bars), and 0.45% / 0.75% on a ×1.3 grid
    ([check](presentation/architecture_paths/data/ema_bank_check.log), Binance 30-day file).
  - The learned period keeps a gradient through the interpolation weights, and training no longer computes EMAs.
  - The window-free plan rejected a different bank: one computed inside every training step around the current
    period, at 2.8-4.2× the step cost (research/2026-09-29-window-free-plan B/FINDINGS.md Q2). Computed once, the
    bank costs memory, not step time: for 40 periods of one series, 7 MB on the 30-day file and 0.67 GB on 4.2M bars.
- **acceptance:**
  1. A recorded CPU screen on the 9 Binance dev folds of acc_recheck_v1. Do warm long-period EMA features (240-4,000
     bars, scale-free) add to the HAR and lr13 baselines, for the size of the move and for direction? Paired over
     folds, with a threshold of +0.005 above the CPU noise.
  2. The precision table extended to the other families' building blocks: EMAs of gains and losses (RSI), true
     range (ATR), and rolling min/max grids (Stochastic, Williams %R, Donchian).
  3. Only if (1) passes: an opt-in switch that reads a bank cached once per dataset (causal, normalisers fit on the
     training block, D-034), with interpolated learnable periods. The default is unchanged (golden run), and the D-018
     step time is measured.
  4. Only then: a pre-registered A/B against the window engine (D-070).
- **source:** owner 2026-12-01; presentations/6_architecture_paths.html section 4.2; the bank check above; window-free
  plan B/FINDINGS.md Q2.
- **note:** a candidate alternative to the series engine (NT-064 to NT-068) for warm indicators. It does not replace
  the plan of D-037 unless (1)-(4) support it.

### NT-322

**NT-307 follow-ups: the logistic start without a zero deep kernel, and three test gaps**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 22:25, D-080): `implementer` (Opus medium) on `nt-322` from 76a932b1. Implemented
  (~223k tokens, ~45 min by the clock; head 93bb3cdd, code 545e31e8, local):
  - `validate` refuses `logistic` without the zero deep kernel; the default is unchanged;
  - a scan of 40 scenarios and 630 stored configs finds 0 refused;
  - golden equal (461 arrays);
  - the frozen-statistics test fails under mutation c2, and the leak and screen tests fail under a3 and a5.
  - Fast suite 3829 passed; `-m stability` 19 passed; ruff clean.
  - One edit outside the assigned files: `tests/test_calib_gradient_mode.py` (three tests now set `glorot` with the zero
    init off).
  - Found, not done: the help text and the `direction_skip.py` docstring are stale; `binance_capacity_v1.yaml` does not
    validate (pre-existing).
  - **QA PASS** (`qa`, Opus medium, ~126k tokens, ~15 min; `D:/Разобрать/nt/nt_qa/nt322/`):
    - the refusal fires, `Config()` validates, and the new test fails on the base `config.py`;
    - QA's re-run of the scan finds 42 scenarios and 648 configs with 0 refused; the three scenarios that turn the
      zero init off also pin `glorot`;
    - mutations c2, a3 and a5 each fail exactly the named test;
    - the out-of-list test edit is acceptable: those tests assert structure, not the skip's start.
  - **Merged** as db83267f. The code equals the QA'd 93bb3cdd; TESTING_DOCUMENTATION.md was regenerated. Lead's fast suite on the merged head a9544a4a: 3853 passed, with 1 memory failure that passes alone. **CI green on edf37d3e** (run 47182589002).
    **Done.**
- **priority / type / role:** P2 / bug (tests) / implementer
- **area:** `src/neural_trade/core/config.py` (validate), `src/neural_trade/models/layers/direction_skip.py`,
  `tests/test_direction_skip_init.py`
- **depends on:** NT-307 (1)-(3), merged in ca93a60a
- **why:** the qa-deep report on NT-307 (`D:/Разобрать/nt/nt_qa/nt307q/QA_REPORT.md`), two P2 findings and a P3.
  1. `DIRECTION_SKIP_INIT: logistic` with the default glorot deep kernel does not start at the fit. On the reference
     data, |initial P(up) - fitted P(up)| reaches 0.42 / 0.51 / 0.44 at h0 / h1 / h2. `validate` is silent; only the
     module docstring mentions it.
  2. No test pins the frozen statistics. A mutation that standardises with per-batch statistics passes all 22 tests,
     because every check applies the layer to the batch the statistics were measured on.
  3. (P3) The leak test does not compare the trainer's `last_close` argument, and the screen test checks only a
     passthrough (mutations a3 and a5 survive). The code is correct today.
- **acceptance:**
  1. `logistic` either implies a zero deep kernel or is refused without `DIRECTION_DEEP_ZERO_INIT`. Pick one; the
     default is unchanged and golden equal.
  2. A test that applies the fitted norm to a subset or to validation windows and checks (raw - stored mean) / stored
     std. It must fail under the per-batch mutation.
  3. The leak test and the screen test compare `last_close_train` with the training block's closes. Each must fail
     under its mutation.
- **source:** qa-deep on NT-307, 2026-12-01.

### NT-323

**Shipped defaults: the hygiene bundle (D-073)**

- **status:** done (2026-12-03). Implementer (Sonnet medium, ~457k tokens over two rounds); QA (Opus medium) FAIL on criterion 6 (stored configs read absent keys at the new defaults: 386 of 498 changed meaning), repair round 1 (`STORED_CONFIG_FILL`, `Config.from_stored_yaml` for every reader of runs and bundles), re-QA (Opus medium, ~158k) **PASS on ef1de52e**: all 498 stored configs read identical to the base commit, the pinned scenarios match their cells, the golden run with the six old values equals the base record. Merged in the batch da3ed147 (nt-327) + a2bd2126 (nt-323) + 55554c6f (integration: the attribution variants pin their removed key, the calibration script reads stored configs through `from_stored_yaml`, a DoD line) + 0af53830 (notebooks); pushed in 0e834671, CI run 46952032251 success. Fast suite on 55554c6f: 3639 passed, 1 skipped; the notebook tests on 0e834671: 68 passed. Slow suite on 55554c6f: 9 failed while the machine also rendered the notebook figures; 8 of them passed when re-run on a quiet machine (`D:/Разобрать/nt/nt_qa/merge_323_327/slow*.log`). The 9th, the probe test, failed on a per-process 2-ULP flip of `val_loss` that does not come from the probe (NT-335, blocked; NT-337); the test now allows it (5952752c). On 5a6372d7 (the batch plus NT-328) the slow suite gave 49 passed and the probe test's probe-on arm out of memory under `-n 8` (NT-332); run alone, the probe test passed in 1,106 s (`nt-328` `runs/impl_logs/nt-328/slow_suite.log`). Notebook routine: all ten executed on the new defaults (run 20261202T122410Z-55554c6f-dirty-09778eb4), check.py all clean, 57 figures looked at; the monitor raised no alarm on that run. D-018 (`runs/experiments/nt323_speed/REPORT.md`, 16 interleaved GPU runs): the six values cost +0.65% per step (NEW/OLD 1.0065, within noise), the monitor 0.9974 (nothing measurable). The older 4.1% slowdown since 2026-10-04 is not this batch's (NT-336).
- **priority / type / role:** P1 / feature / implementer
- **area:** `src/neural_trade/core/config.py`, `configs/default.yaml`, `docs/guide/config-reference.md` (generated by
  `scripts/gen_config_reference.py`), tests that pin these defaults or assume the old ones, the golden-run record
  (`tests/fixtures/golden_*.npz` and its `.md`), `TESTING_DOCUMENTATION.md` if tests are added
- **depends on:** D-073; NT-305, NT-306, NT-307 (1)-(3) (merged)
- **why:** D-073. funnel_night_v1 confirmed the bundle against control on size, and its CRPSS guard-rail improved
  (qa-deep PASS). Its quiet-machine step time equals control's.
- **acceptance:**
  1. The six defaults in `core/config.py`: `DIRECTION_SKIP_INIT: logistic`, `DIRECTION_SKIP_STANDARDIZE: true`,
     `DIRECTION_DEEP_ZERO_INIT: true`, `VARIANCE_CONTEXT: true`, `TRUNK_INPUT_NORM: standardize`,
     `LAMBDA_EXTENDED_TREND: 0`. `configs/default.yaml` agrees (today it sets `LAMBDA_EXTENDED_TREND: 0.1`). The field
     docs cite D-073, and `gen_config_reference.py --check` passes.
  2. A test pins the six defaults.
  3. **The old network stays reachable.** With the six old values set explicitly (`glorot`, `false`, `false`, `false`,
     `none`, `0.1`), `scripts/golden_run.py verify` passes against the record made before the change. QA checks this
     on its own record.
  4. A new golden record for the new defaults is committed, and the RUNBOOK or fixture note names it.
  5. Tests that assumed the old defaults set the old values explicitly where their subject needs them. No test is
     deleted or loosened to pass.
  6. **Resume identity (NT-083).** A test or QA check plans a finished scenario whose `control` arm is `{}`, for example
     `configs/scenarios/funnel_night_v1_screen.yaml`, against its stored cells. Its old control cells must show
     pending, not done; its hygiene cells must show done.
  7. Fast suite, `-m stability`, ruff clean. This touches training, so the slow suite runs once in the merge batch
     (D-059).
  8. **Lead, after the merge (work loop step 6):**
     - the notebook routine on the new defaults, notebook 01 included;
     - `sec_per_step` in notebook 01's `status.json` against the previous notebook 01 run (D-018), with
       `runs/experiments/funnel_night_v1/speed_cells.txt` as the night's evidence;
     - every changed figure looked at.
  9. No other default changes. NT-322 (1) stays its own item.
- **source:** D-073; `runs/experiments/funnel_night_v1/REPORT.md`.

### NT-324

**Scenario runs interleave arms within each fold, so per-step speed can be compared inside a study**

- **status:** todo
- **priority / type / role:** P3 / feature / implementer
- **area:** `src/neural_trade/experiments/` (the runner's cell order), its tests, RUNBOOK "Speed"
- **depends on:** -
- **why:** qa-deep on funnel_night_v1 (2026-12-02).
  - sec_per_step is bimodal with machine load: about 0.43 on a quiet machine, 0.46-0.66 under contention.
  - The engine ran every control cell first, then every hygiene cell, so arm and time of day are confounded. The
    paired per-step ratio came out 0.91 in stage 2 and 1.11 in stage 3, and neither number can be used.
  - D-018 needs a clean comparison before a default changes.
  - For the hygiene bundle, the lead compared quiet-machine floors instead (`speed_cells.txt`: 1.0009). NT-323
    re-measures on notebook 01. Later studies need this item.
- **acceptance:**
  1. `scenario run` orders cells fold-major, with the arms alternating inside each fold; a test pins the order.
  2. Resuming a scenario keeps its done cells; a test covers it.
  3. A small helper or CLI report gives the paired per-fold ratio of sec_per_step between two arms from adjacent cells.
- **source:** qa-deep report `D:/Разобрать/nt/nt_qa/funnel_night_v1/`, check 8.

### NT-325

**Training contract, part 1: the configuration (the effective config equals the requested one; every knob has an effect)**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974). Before: in-progress (2026-12-03): implemented (Sonnet medium, ~446k tokens, ~2 h 11 min; `nt-325` 017dfce5, logs `runs/impl_logs/nt-325/`): `training/preflight.py` (the effective-config check and a knob census in CPU subprocesses, cached by config values and source hashes), two hunks in `trainer.py`, `FieldSpec` `knob` / `inactive_when` / `census_exempt`, a new field `PREFLIGHT` (block or warn), the comparator's refusal of warn and census-skipped runs. The implementer reports criterion 5 at 26-27 s cold on a quiet machine and 41-44 s under load (cached 0.01 s), and criterion 8 not measurable under tonight's load; the full fast suite, golden and `-m stability` were not rerun on 017dfce5. QA: qa-deep (training code), told to judge 5 without competing load (as D-018 timings) and 8 by summed test durations, and to close the three gaps on 017dfce5. qa-deep (Opus high, ~261k tokens, ~35 min; `D:/Разобрать/nt/nt_qa/nt325/`) **FAIL on criterion 1**, PASS on 2-9. Criterion 5: cold census 22.4 and 20.7 s at 12-22% load, cached 0.004 s. Criterion 8: the new tests add 2.1% of the summed test time, the effective check milliseconds. Golden equal with the census running. Fast suite 3668 passed. `-m stability` 18 passed (probe test deselected). The FAIL: the effective check reads only the main optimizer's LR, betas and weight decay. A wrong epsilon, a wrong indicator optimizer, or SGD momentum or nesterov off pass with no finding. `preflight.json` rows cover only the 27-30 fields with a live reader. Only loss-weight findings name the code that changed them. Repair round 1 (same implementer) covers these, plus false blocks and small defects the item introduces: LAMBDA_INTER's rule misses DIRECTION_SKIP_L2 = 0, the census subprocess loads no plugins, the gate can block a run that does not train, the cache sits unpruned on C:, PATIENCE is dead without a plateau callback, Casimir's declaration is unnecessary, and the RUNBOOK's declared list is incomplete. The rest is NT-338. Repair round 1 (same implementer, ~121k tokens, ~63 min; `nt-325` e1957543, suites on 645c35a6, logs `runs/impl_logs/nt-325/round1/`): readers for both optimizers' class and hyperparameters; a row per used field (71 at the reference config); a `Config.__setattr__` tracer, with registry builders named; the LAMBDA_INTER rule; plugins in the census and its key; no gate block without training; the cache under `runs/preflight_cache` (git-ignored, pruned); PATIENCE inactive without the plateau callback; the RUNBOOK list. LAMBDA_CASIMIR's non-strict declaration kept, with evidence: without it, two shipped configs (capacity_v1 control, acc_recheck_h1 chan_norm) are blocked, because Casimir is 0 at initialisation there. Fast suite 3683 passed, `-m stability` 18 passed (probe test deselected), golden equal with the census running, cold census 26.4 s. Re-QA: qa-deep. Re-QA qa-deep (~202k tokens, ~23 min; `D:/Разобрать/nt/nt_qa/nt325r/`) **FAIL on criterion 1, narrowly**, PASS on 2-9. Q1-Q4 and M1a-d are caught, each naming the field and the code; repaired items 4-10 confirmed, Casimir's evidence holds. Cold census 22.6 s; fast suite 3683 passed; golden equal with the census running; new tests 2.7% of the summed time. The two gaps: no rows for 4 fields only the train step reads (MOMENTUM_CLIP_MIN/MAX, TRAIN_METRICS_EVERY, PROBE_GRADIENTS; changes to them are still caught), and a direct `.assign()` on a loss-weight variable names the constructor as its writer. **Repair round 2** (the last this session; implementer escalated to Opus medium) fixes exactly these and a wording nit. Repair round 2 (implementer escalated to Opus medium, ~224k tokens, ~47 min; `nt-325` e65b5de5, code 55cb75a7, logs `runs/impl_logs/nt-325/round2/`): the census runs one `train_step` and `test_step` in shard 0 and records the fields they read; a writer is named only when its value equals the live one, otherwise the holder; the optimizer wording; a flaky pruning test given explicit file ages. Fast suite 3689 passed, `-m stability` 18 passed (probe test deselected), golden equal with a fresh census. Re-QA 2 qa-deep (`D:/Разобрать/nt/nt_qa/nt325r2/`) **PASS on all criteria**. Only CALIB_LAMBDA_MIN/MAX lack a row: they are read during fit by the NT-327 monitor alone, as stated. The 39 census rows and the stage sets are identical with and without the step; M2a, M3a, M1a-e and Q1-Q9 are caught. Cold census 22.6-24.1 s quiet (31-37 s under a competing suite). The preflight test files, the 28 shipped configs included, give 78 passed. Merge after the lead's notebook routine; P3 findings in NT-338. Merged 841a2fba. The lead resolved the RUNBOOK conflict, keeping the live-panel and preflight sections, and the PROBE_GRADIENTS text in `core/config.py` now gives NT-340's measured cost, with the config reference regenerated. 259 targeted tests and ruff on the merged tree.
- **priority / type / role:** P1 / feature / implementer
- **area:**
  - a new `src/neural_trade/training/preflight.py`, hooked into `training/trainer.py` before the first step (engine and
    CLI runs alike);
  - `core/config.py` field metadata (a declared-inactive rule per field);
  - tests, RUNBOOK.
- **depends on:** D-074
- **why:** D-074. Settings have changed silently or done nothing:
  - the calibration clamp lifted LAMBDA_VOL from 0 to 0.1 (D-058);
  - WEIGHT_DECAY 0.004 has no effect under the default optimizer adam (`registries/optimizers.py`: adamw only);
  - the original's loss weights stuck at the clamp of 1000.
- **acceptance:**
  1. **The effective config.** Before the first training step the trainer writes `preflight.json` to the run
     directory. For every Config field the model, the losses and the optimizers use, it holds the requested value and
     the effective value after every override, calibration and clamp. A difference that no declared rule explains
     stops the run before training. The error names the field and the code that changed it.
  2. **Every knob has an effect.** On a fixed, seeded tiny batch on the CPU, each field with `tunable=True` metadata is
     moved (×1.5, or the next choice for a choice field). The move must change the initial loss, a gradient or the
     graph by more than a stated tolerance. A field that changes nothing fails, unless the config declares it inactive
     in this configuration with a reason (for example WEIGHT_DECAY while OPTIMIZER_NAME is adam).
  3. **Blocking by default.** `PREFLIGHT: warn` turns failures into warnings and is recorded in `status.json`. It is
     for exploration only; the comparator refuses a verdict on runs that used it.
  4. **Each check catches its defect.** Tests inject each defect below and show that its check fails the run:
     - a silent clamp of a loss weight;
     - a tunable field the code never reads;
     - WEIGHT_DECAY under adam without a declaration.
  5. **Cost:** at most 30 s on the CPU at the reference config, measured and logged. Nothing is added to the per-step
     path (D-018), and the golden run is unchanged.
  6. Fast suite, `-m stability`, ruff; TESTING_DOCUMENTATION regenerated; a RUNBOOK section on reading
     `preflight.json`.
- **source:** D-074; [qa/2026-12-02-training-safety.md](qa/2026-12-02-training-safety.md).

### NT-326

**Training contract, part 2: the maths at initialisation (loss values and units, gradient census, one-batch overfit)**

- **status:** blocked (2026-12-04, owner: question K; merged d89815d0 with the share check advisory). Was: in-progress (2026-12-03 ~04:25, D-076): implementer (Sonnet medium) on `nt-326` from 1f937b7f (NT-325 and NT-340 merged). The checks run in the census subprocesses; the thresholds file is committed alone before any check blocks (D-064). QA will be qa-deep (training code, statistics thresholds). Implemented (Sonnet medium, ~430k tokens, ~1 h 44 min; `nt-326` b2fa0809, logs `runs/impl_logs/nt-326/`). Commits in D-064 order: the measurements, the calibration on 42 configs, then `configs/preflight_thresholds_v1.yaml` alone (550a8d54; sha256 e49412bb..., LF; the commit message quotes the CRLF hash by mistake), then the wiring that blocks. Claimed:
  - loss at initialisation against `losses/expected_init.py`, worst relative error 6.9e-7;
  - units under prices x10, worst 1.6e-7;
  - a gradient census through NT-340's Jacobian;
  - a 10-step overfit at least 0.06 lower (worst 0.14);
  - all four injected defects caught;
  - cold census plus maths 26.2 s, golden equal; fast suite 3782 passed, `-m stability` 19 passed.
  The hinges: Casimir activates after the overfit in all 42 configs, IFE never (NT-338 point 2, part). QA: qa-deep, running at handoff; the merge and the slow suite are the next session's.
  qa-deep (Opus high, ~263k tokens, ~51 min; `D:/Разобрать/nt/nt_qa/nt326/`) **FAIL on criterion 3**, PASS on 1, 2 and 4-8.
  - 24 loss-at-init values recomputed independently agree within 1.4e-7; all four defects caught on the reference default.
  - The D-064 order holds (550a8d54 alone, sha256 e49412bb..., never changed). 0 healthy stored configs fall outside the 42, and 4 more configs give no false block.
  - Cold cost 26.7 s, golden equal, fast suite 3782 passed.
  - **The FAIL:** `GRADIENT_OPTIONAL` in `preflight_maths.py` exempts casimir, coherence, vac_overflow, inter_reg, ife and vac from the floor by name, whatever their weight or value. At the default, Casimir (weight 0.1, value 0.0037) and coherence (value 0.42) have live gradients, and a `dead_casimir` mutation gives 0 violations.
  - **Regression (P2):** any 4-horizon config is blocked: t_perp/indicator share 0.0954 against a bound of 0.0877, because all 42 calibration configs have 3 horizons. NT-052 runs N = 4.
  - **Repair round 1 (next session):**
    - calibrate floors and shares for casimir and coherence where they are non-zero;
    - exempt only terms that are exactly 0;
    - put the exemptions (and `declared_zero`, `CONSTANT_STD`) in a v2 thresholds file committed alone;
    - calibrate per horizon count or normalise the shares by N;
    - correct RUNBOOK's vac_overflow and coherence sentences and the calibration script's docstring;
    - the P3s: the training=True/False forward mismatch, a maths-subprocess error message, the point derivation, the lock's wording.
  - **Repair round 1 done** (2026-12-03 night; `implementer-maths`, Opus max, ~664k tokens, ~1 h 46 min; head 9272266a):
    - `GRADIENT_OPTIONAL` is gone: only exact zeros are exempt, and they are recorded. A dead Casimir and a detached
      coherence fail.
    - The 4-horizon block was NLL's norm varying about 6x between draws, not N. The fix calibrates on 5 seeds per
      config (210 draws).
    - Thresholds: v2 was committed alone (5d50d376) and failed its own out-of-sample check (2 of 24 healthy blocked, on
      the hinges' share bounds) before any code read it. v3 was committed alone (293d00fb; v2 plus `share_exempt` for
      the hinges) and is read by the preflight; v1 and v2 stay frozen.
    - v3 out of sample: 34 healthy cases pass; 26 defects caught.
    - Cost 23.0 s; golden equal; fast suite 3795 passed; `-m stability` 19 passed.
  - **Re-QA round 1: FAIL on criterion 3 again** (qa-deep, ~302k tokens, ~44 min; `D:/Разобрать/nt/nt_qa/nt326_r1/`).
    - The floors are fixed: a dead or detached Casimir and coherence fail, at N = 3 and 4.
    - **The share bounds fail.**
      - v3 dropped the hinges' upper bounds on a false rationale: Casimir ×1000 holds 56-70% of a group with 0
        violations.
      - About 2% of 98 fresh healthy draws are falsely blocked (95% CI 0.25-7.1%), the default architecture at k = 38
        among them (coherence trunk share 0.34 against 0.24).
      - The cause: the share denominator is dominated by NLL, whose norm varies up to about 300× between draws.
    - P2: the census judges the configured weights, while the calibration pass rescales 13 weights within [0.1, 20] and
      lifts LAMBDA_VOL to 0.1, so vol trains unchecked.
    - D-064's order held, but v3's written rationale is false.
    - Criteria 1, 2 and 4-8 pass.
  - **Blocked (2026-12-03 22:20; two failures at the same step), back to the lead. The lead's new approach, written before
    repair round 2:**
    1. **A share statistic robust to the initialisation draw.** For example, shares against a denominator without NLL, or
       log-space margins around the calibrated range, or a larger census batch, or a combination. The implementer picks
       by evidence.
    2. **Target, fixed now.** On at least 100 fresh draws (census seeds ≥ 61, never used, the default and five other
       configurations, N = 3 and 4): at most 1 false block. Every earlier injected defect is still caught, and so are
       Casimir ×1000 and vac_overflow ×1000.
    3. **Bounds.** Every term has an upper share bound. The hinges keep exempt lower bounds.
    4. **The weights that train are judged.** The census applies the calibration pass's rescaling, including vol's lift
       to 0.1, or judges both weightings, and vol gets its gradient check.
    5. **v4 committed alone** (D-064), with a correct rationale. v1-v3 stay frozen.
    6. **Fallback, decided now.** If no statistic meets the target, the share check records a warning and does not
       block. The floors keep blocking, and the owner is told.
  - **Repair round 2 (the second this session):** the same `implementer-maths`, then qa-deep. If it fails at the same
    step again, the item goes to the owner. Running since 2026-12-03 22:20 (the round-1 agent, resumed with the
    approach above; it first merges `origin/remediation/plan`).
  - **Repair round 2 done** (Opus max, ~570k tokens, ~4 h 18 min; head 87b9a1b5, pushed):
    - v4 committed alone at 868ff46c (sha256 4007f574...); v1-v3 frozen.
    - The statistic: the share on 128 census windows instead of 12. NLL's norm spread shrank from about 2 decades to
      about 1. Per-term upper margins.
    - **Target:** 108 fresh draws (k = 61..69, six configs, N = 3 and 4). 1 was blocked, by the overfit check: a spike
      at the last step, 0.1001 against 0.11. The share bounds blocked 0. All 96 required defect cases are caught,
      Casimir ×1000 and vac_overflow ×1000 among them.
    - The census judges the trained weights (vol at 0.1), and a test reads a real run's first-step weights.
    - Two calibration rules were changed on development draws before the commit: the default at N = 2, 4 and 5 joined
      the set, and the upper margin became per term.
    - Stated limit: an upper bound of 1 (no bound) for nll, vol and four single groups.
    - Cold cost 37-41 s under load; golden equal; fast suite 3977 passed; `-m stability` 32 passed.
  - **Re-QA round 2: FAIL on criterion 3, target points 2 and 3** (qa-deep, Opus high, ~299k tokens, ~83 min;
    `D:/Разобрать/nt/nt_qa/nt326_r2/`). Criteria 1, 2 and 4-8 pass.
    - **QA's own fresh draws:** k ≥ 70, configurations chosen before measuring, duplicates counted once. 3 of 78 were
      blocked, all by share bounds: 3.8%, 95% CI 0.8-10.8%.
      - funnel_attrib:hyg_noLET, trend share 0.129 against 0.106;
      - micro_pnl_e1:db26, inter_reg/head 1.0e-4 and 7.8e-5 against 5.3e-5.
      - Five calibration draws per configuration miss the tails.
    - **No upper bound for NLL or vol** (1 in every group). A vol over-weight up to ×1000 (weight 100) and NLL ×10 to
      ×100 pass with 0 violations. v4's commit message ("Every term has an upper share bound") is false.
    - The two rule changes were made on development data before the commit (timestamps verified).
    - The overfit's k = 67 block is a real fragility: NLL blows up as h1's sigma shrinks. A median of the last 3 steps
      would have avoided it.
  - **Two failures at the same step: the share-bound design goes to the owner (question K).**
  - **The fallback fixed before round 2 is applied** (the same `implementer-maths`, ~35 min; c409a66f, pushed):
    - share findings (`gradient_share`, `gradient_group`) are `warning`s, recorded with their values, and never block;
    - floors, loss at initialisation, units, overfit, families, indicator outputs and census errors still block;
    - v4 and every threshold are unchanged;
    - 9 new or changed tests fail on 87b9a1b5, and qa-deep's three draws are fixtures that now pass with warnings;
    - 88 targeted tests, 3 slow maths tests (two passed only on re-run, the cause not captured) and `-m stability`
      32 pass; ruff clean.
    - **The cost:** 3 of the 24 required defects (Casimir ×1000, vac_overflow ×1000, t_perp ×100) are caught only by
      share bounds, so now they only warn.
  - **Narrow re-QA of the fallback: PASS** (qa-deep, ~33k more tokens, ~14 min; `D:/Разобрать/nt/nt_qa/nt326_r2/`):
    - c409a66f implements the fallback exactly: only the share findings changed level; v4 is unchanged;
    - QA's 78 fresh draws give 0 violations and 4 warnings;
    - **the full cost, from QA's battery:** 27 of 47 defect cases now only warn and 20 still block. Among those that
      warn are a nearly dead NLL (×0.001) and any loss weight ×100 to ×1000. Dead terms, units, loss at init and the
      four criterion-5 defects still block.
  - **Merged** as d89815d0, with the share check advisory. The batch's suites on 5d45614d: fast 4036 passed, slow 64 passed plus 30 census tests, ruff clean (`D:/Разобрать/nt/nt_qa/night_1204/`).
  - **Status: blocked on the owner (question K)** for the share-bound design; the rest of the contract is in force.
- **priority / type / role:** P1 / feature / implementer-maths (D-077)
- **area:**
  - `src/neural_trade/training/preflight.py`;
  - a table of expected initial values per loss term next to `losses/functions.py`;
  - a thresholds file `configs/preflight_thresholds_v1.yaml`;
  - tests.
- **depends on:** NT-325 (the module and the hook)
- **note for option (c) of question K (2026-12-04, the NT-338 implementer):** `scripts/calibrate_preflight.py`
  tells configurations apart with `_NO_KEY`. NT-338 adds DATA_END, DATA_END_PROTECTED_DAYS and
  SEEDED_STOCHASTIC_LAYERS to it, so a re-run, such as a v5 round, would merge configurations that differ only in
  those three fields. The frozen thresholds files are untouched.
- **why:** D-074. Errors this would have caught before any GPU time:
  - the original's ×20 forward multiplier on the indicator logits, which made the indicators constant;
  - its trend term, computed from targets alone, so with zero gradient;
  - its trend term in USD²;
  - NT-104's unnormalised linear_indicators (loss 542,944);
  - the untrained direction skip (NT-307).
- **acceptance:**
  1. **Loss at initialisation.** On the tiny batch at initialisation, every active loss term is within a stated
     tolerance of its analytic expectation. One table lists them with the derivation, for example BCE at a zero logit
     = ln 2.
  2. **Units.** Every term is dimensionless: multiplying the prices by 10 changes no term by more than a tolerance.
  3. **Gradient census.**
     - Every term with a non-zero weight has a gradient above a stated floor to its declared parameter group.
     - The per-term gradient shares (NT-037's probe) lie inside declared bounds.
     - All of it is written to `preflight.json`.
  4. **One-batch overfit.** K steps on one fixed batch lower its training loss by at least a stated fraction.
  5. **Each check catches its defect.** Tests inject each defect below and show that its check fails:
     - a forward ×20 on the indicator logits;
     - a term computed from targets only;
     - a term in price units;
     - a `stop_gradient` on the direction skip.
  6. **Thresholds.** K, the fractions, the floors and the bounds are fixed in a pre-registered file before the check
     blocks anything (as D-064). They are calibrated on stored healthy runs: no healthy stored run fails.
  7. **Cost:** with NT-325, at most 60 s on the CPU at the reference config. The golden run is unchanged.
  8. Suites as NT-325.
- **source:** D-074.

### NT-327

**Detectors during training: the machine watches every logged signal and raises alarms**

- **status:** done (2026-12-03). Implementer (Sonnet medium, ~395k tokens over two rounds); qa-deep FAIL on criterion 3 (soft false alarms 8-10% over all healthy runs, a rounding defect), repair round 1 (recalibrated on all 166 healthy runs, rounded outward, thresholds sha256 98abc364...), re-QA qa-deep (~128k) **PASS on e3cf260e**. Merged in the batch da3ed147 (nt-327) + a2bd2126 (nt-323) + 55554c6f (integration: the attribution variants pin their removed key, the calibration script reads stored configs through `from_stored_yaml`, a DoD line) + 0af53830 (notebooks); pushed in 0e834671, CI run 46952032251 success. Fast suite on 55554c6f: 3639 passed, 1 skipped; the notebook tests on 0e834671: 68 passed. Slow suite on 55554c6f: 9 failed while the machine also rendered the notebook figures; 8 of them passed when re-run on a quiet machine (`D:/Разобрать/nt/nt_qa/merge_323_327/slow*.log`). The 9th, the probe test, failed on a per-process 2-ULP flip of `val_loss` that does not come from the probe (NT-335, blocked; NT-337); the test now allows it (5952752c). On 5a6372d7 (the batch plus NT-328) the slow suite gave 49 passed and the probe test's probe-on arm out of memory under `-n 8` (NT-332); run alone, the probe test passed in 1,106 s (`nt-328` `runs/impl_logs/nt-328/slow_suite.log`). Notebook routine: all ten executed on the new defaults (run 20261202T122410Z-55554c6f-dirty-09778eb4), check.py all clean, 57 figures looked at; the monitor raised no alarm on that run. D-018 (`runs/experiments/nt323_speed/REPORT.md`, 16 interleaved GPU runs): the six values cost +0.65% per step (NEW/OLD 1.0065, within noise), the monitor 0.9974 (nothing measurable). The older 4.1% slowdown since 2026-10-04 is not this batch's (NT-336).
- **priority / type / role:** P1 / feature / implementer
- **area:**
  - a new `src/neural_trade/training/monitor.py` (a Keras callback, registered in the Callbacks registry);
  - `telemetry/`;
  - `configs/monitor_thresholds_v1.yaml`;
  - reports and the leaderboard (alarm columns);
  - tests, RUNBOOK.
- **depends on:** D-074; NT-037 (the health fields)
- **why:** D-074. The owner's lost panel made iterations take minutes, but "я не мог видеть все". Today only non-finite
  values stop a run (StabilityGuard, NT-038). Spikes, plateaus, saturation, dead terms and overfitting stay unseen
  until the final numbers.
- **acceptance:**
  1. **Detectors.** Every N steps and at each epoch's end, a callback evaluates detectors on signals the run already
     logs: the losses per term and NT-037's gradient norms, clip counts, term shares and dead zones. Cheap output
     statistics are added. The detectors:
     - a loss spike;
     - divergence;
     - a flat loss from the start (the LR is too low, or a path is dead);
     - oscillation with a high clipped share (the LR is too high);
     - a term's gradient share near 0, or above its bound;
     - saturation: GRU gates, or P(up) collapsed to a constant;
     - sigma collapsing or exploding;
     - learned periods at their bounds;
     - loss weights at the calibration clamp;
     - a growing train-validation gap;
     - validation below the simple baseline after epoch 1, where the baseline is available.
  2. **Alarms.** Each alarm goes to `alarms.jsonl`: time, step, detector, value, threshold, likely cause and what to
     check.
     - Hard alarms stop the run with an error that names the detector.
     - Soft alarms do not stop it. They appear in the run's report and on the leaderboard.
  3. **Thresholds.** A pre-registered file holds them, calibrated on the stored runs.
     - On the stored healthy runs, the false-alarm rate stays at most the stated rate.
     - Every detector fires on an injected fault, in a test or a stability-harness case.
  4. **Cost:** at most 2% of `sec_per_step` (D-018, D-026), measured.
  5. Fast suite, `-m stability`, ruff; TESTING_DOCUMENTATION; RUNBOOK.
- **source:** D-074; [qa/2026-12-02-training-safety.md](qa/2026-12-02-training-safety.md).

### NT-328

**A live training panel in Jupyter: the owner's lost panel, rebuilt on today's signals and NT-327's alarms**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974). Before: in-progress (2026-12-03): implemented (Sonnet medium, ~402k tokens, ~1 h 57 min; `nt-328` 770eb9eb, code on 5a6372d7, logs `runs/impl_logs/nt-328/`): notebook 10 `10_live_training_panel`, `notebook/live_panel.py`, `telemetry/run_view.py`, `visualization/live_training.py`; the monitor writes `steps.jsonl` (every 10 batches) and `probe.jsonl` (per epoch); notebook 01 gains the alarm strip only. Fast suite 3683 passed, golden equal. QA: qa-deep (the item edits `training/monitor.py` and `notebook/session.py`, code that runs during training). After the merge the lead executes notebook 10 on a fresh notebook-01 run and adds notebook 10's row to the root README. qa-deep (Opus high, ~219k tokens, ~75 min wall; `D:/Разобрать/nt/nt_qa/nt328/`) **FAIL on criterion 3**, PASS on 1, 2 and 4. With no button pressed, training numbers are bitwise equal to the base. The FAIL: four D-014 defects in `visualization/live_training.py`. A cycled colour gives two pairs of loss terms one colour. `T.CRITICAL` colours a series. Reference lines are dotted, which means training. Two soft detectors are labelled "monitor stops". Findings: the poller never ends on a crashed launched run (P2); `probe.jsonl` drops a line with a NaN statistic; an empty probe batch drops later detector inputs (histograms share the detectors' `try`). Repair round 1 (same implementer) covers all of them, plus the minor ones: a status colour for "training", the collapse zones not from the thresholds file, fractional epoch ticks, colours by magnitude rank, a noisy failed-write log, the stop race and the RUNBOOK bin count. QA accepted "simple baselines" as the base-rate predictor and the 0.5 constant. Repair round 1 (same implementer, ~158k tokens; `nt-328` fc2ce9af): all items, plus legend groups with headings. Re-QA qa-deep (Opus high, ~284k tokens, ~36 min; `D:/Разобрать/nt/nt_qa/nt328r/`) **PASS on 1-4**: the four defects gone; no-button runs bitwise equal to base (`val_loss` included); about 5 µs per batch. Not confirmed: a Stop during the evaluation after fit is not shown (P2), and a hard alarm on a launched run reads "failed" (P3, from the repair); both are NT-342. Merged d707e74d, plus the lead's doc fix ddfd9be5 (collapse zones from the thresholds file); 177 targeted tests and ruff on the merged tree; pushed, CI pending. Left before done: the lead's notebook routine. Notebook 01 runs first, then notebook 10 on that run (`newest_notebook_run` picks by mtime, `runs/impl_logs` included), shared with NT-309's notebooks 01 and 04. Notebook routine (lead, 2026-12-03, on 0d2047cd): 01 executed on the GPU (run 20261202T223511Z-0d2047cd-dirty-09778eb4, 508 s), then 04, 09 and 10; `check.py`: 11 notebooks, 61 figures, all clean. The lead looked at notebook 10's 7 figures and a sample of 04's. The panel's "PROBE_GRADIENTS ... about 10% slower" note now gives NT-340's 1.7-2x. The figures are right. The run shows direction overfitting from epoch 5 (validation BCE above ln 2) and the max group gradient norm rising to about 1,000 by epoch 9, with no alarm fired. The saturation threshold line is NT-342 point 8.
- **priority / type / role:** P1 / feature / implementer
- **area:**
  - `src/neural_trade/notebook/` (a live-panel module);
  - `src/neural_trade/visualization/`;
  - `scripts/notebooks/build.py`: notebook 10, or notebook 01 extended (D-028 decides);
  - tests.
- **depends on:** NT-327
- **why:** D-074. The owner saw training status and anomalies live and iterated in minutes. What survives of that
  panel:
  - the 37e8d66f notebook cell: progress bar, Pause / Resume / Stop buttons, live loss and metric outputs;
  - master 7002a716's `make_interactive_plot_callback`, today `visualization/plotly_training.py`, used by notebook 01.
- **acceptance:**
  1. **Attach to any run.** The notebook attaches to any running or finished run directory, as notebook 08 does: an
     engine scenario cell (the funnel's screen runs) or notebook 01's own run.
  2. **Live views:**
     - the losses per term;
     - the gradient shares, the LR and the clipped share;
     - saturation;
     - the distributions of sigma and P(up);
     - the validation metrics against the simple baselines;
     - the alarm strip with each alarm's hint;
     - Pause / Resume / Stop for runs started from the notebook.
  3. **Figures and notebooks.** Every figure follows D-014 (the theme, the horizon colours). The notebook is generated,
     executed on a real run and committed with its outputs (D-013, D-028). Every figure was looked at.
  4. No per-step cost beyond NT-327's.
- **source:** D-074; [qa/2026-12-02-training-safety.md](qa/2026-12-02-training-safety.md).

### NT-329

**The learning rate by measurement: an LR range test, and each arm's own LR in an A/B**

- **status:** done (2026-12-05: every criterion met; qa-deep PASS on the CPU part and on the measurement; the measured band withheld by D-086, NT-404 next; CI green on 9acca705, run 47473377930). Was: in-progress (2026-12-04 04:55, D-080): the CPU part (the command, the warning, the band's SPEC, tests)
  by `implementer-maths` on `nt-329` from e3c679a5. Then the `experimenter` measures criteria 1 (the GPU time) and 3; the
  lead writes criterion 4's rule.
  - **CPU part implemented** (Opus max, ~555k tokens, ~95 min; head 7cba576f, pushed):
    - SPEC `runs/experiments/lr_range_v1/SPEC.md` committed alone (a36abe1b) before the command existed;
    - `neural-trade lr-range` runs two sweeps from one state, the main LR and the indicator LR, with a bias-corrected
      EMA and the fastai-style divergence rule;
    - a never-blocking preflight `check_lr_band` reads a frozen band file (a placeholder until measured);
    - 39 tests; fast suite 4077 passed; slow 64 passed plus 30 census; `-m stability` 33; golden equal.
    - **The lead's decision (option b):** a confound, the main group training on through the indicator sweep, would
      put the indicator band's lower edge 20× above today's LR. So `lr_range_v2` is committed alone before any real
      run: a sweep whose minimum is at its end gives no lower edge. Being applied; then qa-deep; then the
      experimenter's measurement on a quiet machine.
    - Found (P3): adamw's `iterations` is not reset between reused screen trials; the census key includes
      SEEDED_STOCHASTIC_LAYERS.
  - **qa-deep PASS on the CPU part** (Opus high, ~233k tokens, ~21 min; `D:/Разобрать/nt/nt_qa/nt329/`):
    - the D-064 order holds: v1 alone, then v2 alone, each before code read it; the smoke run was only a pilot;
    - v2's reason is reproduced: with the main LR frozen, the indicator sweep has an interior minimum (corrected
      2026-12-05 from NT-404's SPEC, the lead checked it: that minimum is within the curve's batch noise, a 4.0%
      detrended sd against a 3.1% descent; NT-404's status line);
    - an independent implementation of SPEC sections 3-4 agrees on 20,001 curves and 5,000 aggregations;
    - both sweeps start from bit-identical states (adam, adamw);
    - the warning never blocks, end to end; golden equal.
    - Estimates for the measurement (CPU, one seed): the main upper edge may come out censored, and the default's main
      lower edge (0.00316) sits about 3× above the configured 1e-3.
    - P3s: NT-372.
  - **Merged** as aae65a16 (the code equals 868ae82a). **Criterion 4 is done by the lead:** the per-arm LR rule is in
    OPERATING_MODEL "Sweeps and pre-registered studies" and in `.claude/agents/experimenter.md`.
  - **Left:** the experimenter's measurement (criterion 1's GPU time, criterion 3) on a quiet machine. Then the band file
    is pinned by sha256 in a test, and the lead reviews the band against today's defaults before any warning is acted
    on.
  - **Measured** (2026-12-05; `experimenter-maths`, Opus max, 332k tokens, 72 tool calls, about 38 minutes; GPU 16.2
    minutes of `gpu_part_s`, 19.4 with the GPU held; `nt-329-exp` merged c149bd94; REPORT.md written by the lead from
    the returned text, `runs/experiments/lr_range_v2/REPORT.md`):
    - criterion 1 met: 79.9-97.5 s of GPU per test (median 84.0) against 120 s; wall 117.1 s warm on a quiet machine,
      155.4 s with the census cold;
    - criterion 3 measured: main band [0.00112, upper censored], indicator band [0.0794, upper censored]; today's main
      LR 1e-3 is below by 1.12, within the edge's noise; the indicator LR 5e-3 below by 15.9, a sweep confound; an
      independent re-derivation from the SPEC's text found 0 mismatches.
    - **The lead's review (D-086):** the measured band file (6eb550a8) is withheld, and 3adb3bc3 restores the
      placeholder, so no default run carries the two unsupported warnings; the pin moves to NT-404's v2 file.
    - **QA PASS on the measurement** (`qa-deep`, Opus high, 178k tokens, about 6 minutes; `D:/Разобрать/nt/nt_qa/nt329m/`):
      its own implementation of SPEC sections 2-4 from the raw curves gives 0 mismatches over 18 sweeps and on the
      aggregate (6eb550a8's file); criterion 1: `gpu_part_s` median 84.05 s, max 97.47 s; the parallel suite touched
      only the timing re-run A2; criterion 3: the slices are dev folds before every protected span, seeds 0-2, the LR
      read at run time; D-086 follows from the numbers (1.12 is exactly one step of the sweep's grid, 10^(1/20)).
      Two wording errata in the REPORT are corrected by the lead; its other findings go to NT-404.
- **priority / type / role:** P1 / feature / implementer-maths (D-077; the rule in the planning docs: lead)
- **area:**
  - a new CLI command `neural-trade lr-range`;
  - `training/preflight.py` (a warning check);
  - tests;
  - the lead's edit: OPERATING_MODEL "Sweeps and pre-registered studies" and `.claude/agents/experimenter.md`.
- **depends on:** NT-325
- **why:** D-074. Unexplained settings and a shared LR:
  - LR 1e-3 is Adam's default;
  - the indicator ×5 (INDICATOR_LR_MULT) and GRAD_CLIP_NORM 20 have no recorded choice;
  - every A/B so far shared one LR across its arms, though an arm that changes scales (the hygiene bundle) may have a
    different optimal LR. The Google Deep Learning Tuning Playbook treats the LR as a nuisance hyperparameter, tuned
    for each arm.
- **acceptance:**
  1. **The range test.** `neural-trade lr-range <config>` runs an exponential LR sweep on the screen layout, in at most
     2 min of GPU at the reference config (measured). It writes the curve to the run directory, with the LR of the
     lowest smoothed loss and the LR at which the loss diverges.
  2. **The warning.** The preflight warns, and records it, when the configured main or indicator LR lies outside the
     band that this item's SPEC fixes before its first run.
  3. **One measurement.** Today's defaults are measured against their bands on 3 dev folds of the screen layout, and
     the result is recorded.
  4. **The rule (lead).** An A/B SPEC states each arm's LR. It is chosen by the range test or by a 3-value sweep per
     arm on the screen layout. A verdict whose arms share an untested LR says so.
- **source:** D-074; [qa/2026-12-02-training-safety.md](qa/2026-12-02-training-safety.md).

### NT-330

**Stored run configs load as the network they trained**

- **status:** done (2026-12-03) inside NT-323's repair round 1 (`STORED_CONFIG_FILL` and `Config.from_stored_yaml`; re-QA PASS on ef1de52e: all 498 stored configs read as at the base commit); pushed in 0e834671, CI run 46952032251 success.
- **priority / type / role:** P1 / bug / implementer
- **area:**
  - `src/neural_trade/core/config.py` (one loader for stored configs);
  - the readers of stored runs: `experiments/stability.py` (`evaluate_run`), rescoring, the leaderboard, the
    notebooks' run pickers;
  - `training/artifacts.py` (its `PRE_D073_NETWORK` fill moves to the shared table);
  - tests.
- **depends on:** NT-323 (merged)
- **why:** NT-323's implementer found that after the D-073 default change, 31 of 505 stored `config.yaml` files no longer
  load with `Config.from_yaml`: `direction_v1`, `capacity_v1` gru_small and linear_indicators, and `micro_ohlcv_duel`
  close-only. A key the file lacks now reads as the new default, which these networks cannot take. NT-323 fixed bundle
  loading only. Every other reader of stored runs either fails or, worse, could read an old run as the new network.
- **acceptance:**
  1. **One rule.** A key absent from a stored config reads as its value before its default first changed. The values
     live in one table (today the six D-073 keys), so a later default change adds a row, not code.
  2. **Every stored config loads as the network it trained.** A test runs over the stored files (skipped where `runs/`
     is absent), and each of the 31 configs has a fixture.
  3. **Every reader uses it:** `stability.evaluate_run`, rescoring, the leaderboard, the notebooks' run pickers.
     `ArtifactBundle.load` uses the same table.
  4. **New runs are unaffected.** A new run writes every key, so the fill never applies to it (a test).
  5. Fast suite, ruff.
- **source:** the NT-323 implementer report (2026-12-02), "Found, not done".

### NT-331

**The screen trains the default network: the variance context in the screen's window cache**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974). Before: in-progress (2026-12-03): implemented (Sonnet medium, ~186k tokens, ~1 h 25 min; `nt-331` 3e9bc73c, code 53ab4a50, logs `runs/impl_logs/nt-331/`). The window cache keeps the processor's own context (no maths copied), and a cache key `_window_key` separates on from off. `ScreenSpec.base()` no longer turns the context off. The windows equal the processor's bitwise; a real CPU screen trains with `len(INPUT_SERIES)+7` channels and records it; the bitwise reuse tests pass with the context on. Fast suite 3640 passed. Criterion 3 open: +8% per trial on a loaded CPU (paired 1.025-1.184), almost all in `train_s`, the default network's 7 extra channels; the cache adds under 0.5 s over 4 trials. The lead re-times on the GPU once it is free (D-073 measured the bundle at 1.0009 there). QA: qa (Opus medium, a default change of the screen). QA (Opus medium, ~145k tokens, ~11 min; `D:/Разобрать/nt/nt_qa/nt331/`) **PASS on 1, 2 and 4**, criterion 3 met on the CPU. The context equals the processor's bitwise on 4 cases, one with 1,381 of 3,372 windows short of history. Causality: bars after t never move the context at t. The key `:ctx` is needed: without it a mixed cache fails loudly. QA's GPU rule for criterion 3: a quiet, paired, interleaved `train_s` ratio of at most 1.03, at least 3 processes per arm; 1.03-1.05 repeat once; above 1.05 fail. Merged cf390007, with TESTING_DOCUMENTATION regenerated; 71 screen and notebook tests and ruff on the merged tree. Left before done: the lead's GPU timing in a quiet window. Finding P2: NT-345. Criterion 3, the lead's GPU timing on a quiet machine (2026-12-03 ~04:00, system CPU 0.3-1.0% before each run and about 4% during; a9eaf39a against cf390007, 3 interleaved repeats of example_6h cut to 1 slice x 1 seed, a fresh process each; `runs/impl_logs/nt-331/timing_gpu.log`, `time_screen_gpu.py`): `train_s` ratio 0.9978 (paired 0.9957, 0.9947, 1.0031), process wall 1.0032, prep +0.17 s over 4 trials. **Met** under QA's rule (at most 1.03): on the GPU the context costs nothing measurable; the CPU's +8% is compute the GPU hides.
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/experiments/screen.py`, `src/neural_trade/data/processor.py` (the context channels),
  tests
- **depends on:** NT-323 (merged)
- **why:** NT-323. The screen's window cache builds no variance-context channels, so `ScreenSpec.base()` now turns
  `VARIANCE_CONTEXT` off. Since D-073 the default network has the context. A screen run therefore no longer trains the
  default network, which weakens the maths and stability checks of D-048 and the funnel's quick screens.
- **acceptance:**
  1. The screen's window cache builds the context channels the way the data processor does, and `ScreenSpec.base()`
     no longer turns the context off. A spec may still turn it off.
  2. A screen run with the defaults trains with the context on, and its record says so.
  3. The screen's seconds per trial stay within noise of today's (measured).
  4. Fast suite, ruff.
- **source:** the NT-323 implementer report (2026-12-02).

### NT-332

**The probe stability test takes 19 GB and 18 minutes**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974). Before: in-progress (2026-12-03): implemented (Sonnet medium, ~187k tokens, ~59 min; `nt-332` acf7050b, logs `runs/impl_logs/nt-332/`). The test's cell is now `linear_indicators` with 2 horizons, 600 sequences and 2 epochs, `DETERMINISTIC_GRU` still on. It takes 116 s and 1.93 GB, against 1085-1106 s and about 19 GB. The assertion is unchanged; the guards are stronger: at least 2 rows, and `probe_*` keys in every probe-on row only. `-m stability` 19 passed with the test included; fast suite 3639 passed. The cost is in src/ (NT-340). QA: qa (Opus medium), in one call with the lead's NT-335 test rule (5952752c). QA (Opus medium, ~175k tokens, ~18 min; `D:/Разобрать/nt/nt_qa/nt332/`) **PASS on 1-3**, and PASS on the lead's NT-335 rule: a probe that changes a weight by 1e-6 fails the test on other keys, and a `val_loss` gap of 5 ULP fails it. Finding (P2): the cell has 3 batches per epoch, so the probe fires once (epoch 2), and the keys-present guard passes on epoch 1 with no probe step. The test's comment says otherwise. The same implementer makes the probe fire every epoch, guards on the probe shares, and corrects the comment. The time is 116 s quiet and 129-158 s under load, against the 2-minute criterion. Follow-up (same implementer, ~26k tokens; `nt-332` 66c12c32 code, d15c7f92 logs): `PROBE_EVERY` 3 makes the probe fire at steps 3 and 6, once in each epoch. The guard asserts the `probe_value_share_*` sum is 1 within 1e-3 in every probe-on row. Comment and `profile.txt` corrected. 107 s and 1.93 GB under load; `-m stability` 19 passed on 66c12c32. Lead-verified: QA's `w_trunk` mutation fails the test on `val_contrib_coherence`, not on `val_loss`. Merged 7433b75c, plus the lead's comment fix 1f97e4ce; pushed, CI pending.
- **priority / type / role:** P1 / test / implementer
- **area:** `tests/test_stability_harness.py` (the probe test); the probe-on code path, if the cost is in the code
- **why:** NT-323's implementer measured `test_the_probe_does_not_change_training_epoch_metrics_...` (marked stability
  and slow): 18 minutes or more and 19 GB RSS in one worker. On the base commit a script version of the same cell was
  past 280 s at 5.6 GB. It makes `-m stability` take about 19 minutes and puts the machine's memory at risk under
  `-n 8`. If the memory grows with the run, real runs with `PROBE_GRADIENTS` on are affected too.
- **acceptance:**
  1. Find where the time and the memory go (a recorded profile).
  2. The test keeps its assertion and runs in under 2 minutes and under 4 GB. If the cost is in the code, file a bug
     item with the evidence instead.
  3. The fast and stability suites pass.
- **source:** the NT-323 implementer report (2026-12-02).

### NT-333

**Monitor thresholds v2 on hygiene-default runs, with the gradient probe on**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 night, D-080). The experimenter's part is done on `nt-333-exp`
  (`experimenter-maths`, ~525k tokens, ~2 h; REPORT 663ee8dc).
  - v2 is frozen alone (7a6a8a85, sha256 325fb159...), calibrated by v1's rules on 18 healthy default-network cells:
    9 folds × 2 seeds, 1.42 GPU-h of 3.0.
  - Six thresholds change.
  - `gap_growth` and `val_far_below_baseline` fire on 3 of 42 runs out of sample (7.1%, 95% 1.5-19.5%), as v1 does.
  - **Criterion 1 is not met:** the probe cannot train on the GPU (NT-354, P1), so the SPEC's fallback ran with the
    probe off, and `grad_share` keeps v1's structural bounds.
  - Criterion 3: the SPEC says why the screen should not carry the monitor.
  - Criterion 4 (v1's test and text gaps) is an implementer's part, still todo.
  - The trainer still loads v1. Switching is the lead's decision after QA.
  - **qa-deep (Opus high, ~293k tokens, ~19 min; `D:/Разобрать/nt/nt_qa/nt333/`):** criteria 2 and 3 **PASS**.
    - All eight changed or bound thresholds were recomputed with QA's own code, which does not import neural_trade, and
      they match. About 20 REPORT numbers match.
    - The replay with v1 reproduces the live alarms on 18 of 18 cells, and v2 fires nothing in sample.
    - D-064's order holds: the SPEC and the fallback came before the pilot, and v2 was committed alone.
    - **Criterion 1 is met by the letter only.** The SPEC named 18 probe-on runs and a pre-registered fallback, but no
      probe-on run exists. The lead's triage: the probe-on calibration of `grad_share_*` moves to NT-356, after NT-354.
      It is not done here.
    - Findings:
      - P2: no Config route selects v2. Fixed in the RUNBOOK; the route is criterion 5 below.
      - P2: the out-of-sample interval understates the uncertainty. The REPORT now says so.
      - P2: the overfitting detectors cannot fire on the default network's overfitting (NT-357).
      - P2: the screen's output statistics (NT-358).
      - P3: two REPORT slips, corrected in an erratum.
      - P3: the preflight compiles no device step (NT-359).
  - **Merged** (the experimenter's part; the lead's merge carries the RUNBOOK fix and the REPORT erratum).
  - **The lead's decision (D-081):** v2 becomes the trainer's default through a Config field, as criterion 5 below.
  - **The implementer part** (criteria 4-6): `implementer-maths` on `nt-333` (Opus max, ~658k tokens over two runs,
    ~76 min; head 0ec90896, local).
    - C4: the climb test (stops at 882) fails under the old sliding reference. The cause text names the file and its
      levels (v2: +0.03 / +0.29). The rounding test covers the tiny-rule thresholds. The replay test replays v2 over
      its 18 cells; its v1 duplicate was removed, with D-029 evidence.
    - C5: `MONITOR_THRESHOLDS` (default `v2`; bad values refused); `STORED_CONFIG_FILL` v1; `monitor.json` records the
      file and its sha256; every text names the file in use, the live panel's alarms subtitle included (the lead's
      follow-up); sha256 pins; the two monitor_v2 scenarios pin v1.
    - C6: golden equal; fast suite 3894 passed plus the expected unexecuted notebook 10; `-m stability` 19 passed;
      ruff clean.
    - Two edits outside the assigned files, for QA to judge: `MONITOR_THRESHOLDS` is left out of the scenario
      identity (`experiments/scenario.py`), so stored cells still resume; the callbacks registry passes the file.
    - Found, not done: NT-363, NT-364, NT-360 (4).
  - **qa-deep PASS on criteria 4-6** (Opus high, ~249k tokens, ~54 min; `D:/Разобрать/nt/nt_qa/nt333b/`):
    - the levels were recomputed without neural_trade: the climb stops at 882; v1 0.06198 / 0.19252 on 157 runs; v2
      0.03305 / 0.29118 on 18 cells;
    - every mutation is caught: the sliding reference, a hard-coded or wrong-file cause, tiny-rule rounding, the
      replay edits;
    - refusals tried through three routes;
    - QA's own tiny runs record v2 by default and v1 from a stored config without the key;
    - golden equal on QA's own record; fast suite 3915 passed (one unexecuted notebook as expected, one memory error
      that passes alone).
    - The out-of-list changes are acceptable: v1 and v2 differ only in six soft thresholds and the version, the pin
      test covers every hard threshold and severity, and resume and rescore matches are unchanged.
    - P3 findings: NT-366.
  - **Merged** as e40cf2f4. Notebook 10 was re-executed (it names the run's file), and `check.py` passed.
  - The batch's suites on the merged tree (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite on 6f2635d5, 3960 passed; slow suite (D-059) on 03f3e033, 60 passed plus 30 census tests; ruff clean. **CI green on 03f3e033** (run 47208134644). **Done.** Criterion 1's probe-on part is NT-356.
- **priority / type / role:** P2 / research / implementer-maths (the runs and thresholds: experimenter-maths; D-077)
- **area:** `configs/monitor_thresholds_v2.yaml` (new, frozen), `scripts/calibrate_monitor.py`, a SPEC for the runs it
  needs
- **depends on:** NT-323 and NT-327 (merged)
- **why:** qa-deep of NT-327. v1 is calibrated on stored runs. Few of those are hygiene runs, the configuration that
  becomes the default with NT-323, and none carries probe shares. So `grad_share_*` has only structural thresholds, and
  the probe-only detectors were calibrated on tiny CPU runs. The screen (`experiments/screen.py`) runs no monitor.
- **acceptance:**
  1. A SPEC names the runs before any GPU time: hygiene-default screen or micro runs, some with `PROBE_GRADIENTS` on,
     within the GPU rules.
  2. v2 is calibrated on them under v1's rules (5% per soft detector, thresholds rounded outward, replayed against the
     file), frozen, and named in RUNBOOK. v1 stays.
  3. The screen carries the monitor, or the SPEC states why not.
  4. **v1's test and text gaps** (NT-327 re-QA, 2026-12-02):
     - the sliding-reference test pins a real climb (1 to 30 over 1,000 windows stops near window 882); today it passes under the old sliding reference;
     - `val_far_below_baseline`'s cause text gives the typical healthy epoch (+0.06 nats) beside the per-run worst median (+0.19);
     - the rounding test also covers the tiny-run thresholds;
     - the checkout replay test applies the healthy filter and the stated rate, or goes as a duplicate of the fixture test.
  5. **The switch to v2 (D-081; added by the lead before the implementer part starts):**
     - a Config field `MONITOR_THRESHOLDS` (`v1`, `v2` or a path; default `v2`) beside `MONITOR_MODE` selects the file,
       and `trainer.py` passes it to `build_monitor`;
     - `STORED_CONFIG_FILL` gets `MONITOR_THRESHOLDS: v1`, so a stored run keeps its meaning;
     - `monitor.json` records the file and its sha256;
     - the report caption (`evaluation/report.py`), `scripts/notebooks/build.py` and the trainer comment name the file in
       use instead of v1 by hand;
     - `val_far_below_baseline`'s cause text quotes the file's own healthy median (v2: +0.29 nats);
     - a sha256 pin test for v2 beside v1's.
  6. Fast suite, ruff, the slow live-training test; golden equal; the notebooks rebuilt through `build.py`.
- **source:** NT-327 QA (2026-12-02).

### NT-334

**A per-run switch for the training monitor**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 night, D-080). `implementer` (Opus medium, ~206k tokens, ~22 min) on `nt-334`, at
  69a30781, with 3 criteria claimed.
  - `MONITOR_MODE` on/soft/off, default on: in `on`, the step is byte-identical; in `off`, nothing is built.
  - `monitor.json` and `status.json` record the mode; 20 tests; fast suite 3812 passed; ruff clean.
  - The lead's follow-up: the callbacks-registry path (`build_training_monitor`) bypassed the switch, and it closes before
    QA. QA next: `qa`. The slow suite runs once for the NT-326 + NT-334 batch (D-059).
  - **QA PASS on 95b2015c** (`qa`, Opus medium, ~130k tokens, ~11 min; `D:/Разобрать/nt/nt_qa/nt334/`):
    - QA's own trainings with an injected divergence: `on` stops with a hard alarm at step 89; `soft` records the same
      alarm as soft and finishes; `off` writes no monitor file;
    - through the engine, three arms record their mode, and a bad value is refused;
    - no other monitor path ignores the mode.
  - **Merged** as bfc9309e. Fast suite on the merged tree: 3823 passed, and one evidence check failed, fixed in 76a932b1.
    **CI green on 76a932b1** (run 47161069548).
  - The batch's suites on the merged tree (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite on 6f2635d5, 3960 passed; slow suite (D-059) on 03f3e033, 60 passed plus 30 census tests; ruff clean. **CI green on 03f3e033** (run 47208134644). **Done.**
- **priority / type / role:** P2 / feature / implementer
- **area:** `core/config.py` (a monitor field), `training/monitor.py`, the engine's scenario overrides, tests
- **depends on:** NT-325 (merged; it edits `core/config.py`), NT-327 (merged)
- **why:** qa-deep of NT-327. The monitor is on for every `train_and_evaluate` run. The only way to turn it off is
  `enabled: false` in the frozen thresholds file, which breaks its checksum test. Stress studies, high-LR range tests
  (NT-329) and stability-harness cases need to turn it off or soften the hard alarms per run, and the run must record
  that choice.
- **acceptance:**
  1. A Config field turns the monitor off, or makes its hard alarms soft, for one run or scenario arm, and the run
     records it.
  2. The default stays on, with v1's hard alarms.
  3. Fast suite, ruff.
- **source:** NT-327 QA (2026-12-02).

### NT-335

**Two identical compiled CPU runs in one process differ by about 4e-6**

- **status:** blocked (2026-12-03), after two attempts this session. Attempt 1 (implementer, Sonnet medium, ~213k tokens, ~2 h 28 min; `nt-335` 8fc16d5a): separate processes per arm did not cure the probe test. Repair round 1 (implementer, Sonnet medium, ~166k tokens, ~65 min; `nt-335` 3530ba06, logs only, `runs/impl_logs/nt-335/round2/`) refuted the lead's lead (the initialisation fits): the weights are bitwise equal after the build, the fits, calibration and training in both states, and only `val_loss` flips. 2 of 10 fresh single-arm processes (probe off, no pytest, no second arm) give 188.72866821289062 instead of 188.7286376953125, 2 float32 ULP; the 183 other logged keys, every `val_*` term and `val_contrib_*` included, are equal. So the probe test failed on a per-process flip in the float32 sum of the validation total (NT-337), not on in-process state. Not switched by BLAS threads or CPU load, the monitor or the dumps; Grappler's meta optimizer off gave the canonical value twice (inconclusive). **Lead's decision (5952752c):** the probe test judges `val_loss`, and the `max_abs_loss` check that reads it, within 4 float32 ULP; `loss`, every other `val_*` key and the counters stay bitwise, so a probe that changed training still fails it. Checked offline on the recorded outputs: the two alternative runs differ from the canonical in `val_loss` alone, by 2 ULP. **Residual:** qa-deep's 4.2e-6 weight gap between two close-only compiled CPU runs in one process is not reproduced in the harness cell with `DETERMINISTIC_GRU` on; whether those runs had it off (NT-114's known run-to-run noise) is not recorded. The lead re-checked the weights-equal claim on 2026-12-03 from the round's stage dumps, which are not committed (heavy; `D:/Разобрать/nt/nt_335/runs/impl_logs/nt-335/round2/o_1`, `o_3`). o_1 (canonical) and o_3 (alternative) match bitwise at all four stages: 115-118 tensors, about 290k values, 0 differ. Returns to todo only with new evidence.
- **priority / type / role:** P3 / test / implementer
- **area:** the in-process identity tests (training, monitor, golden helpers)
- **why:** qa-deep of NT-327. Two identical close-only compiled CPU trainings in one process differ by about 4.2e-6 in
  the weights, with the monitor on or off alike. It does not come from NT-327, but in-process identity tests can
  pass or fail on it.
- **acceptance:**
  1. Find the source (graph caching, RNG state, op order) and record it.
  2. Make in-process identity tests either reset what differs or compare across processes.
- **source:** NT-327 QA (2026-12-02).

### NT-336

**The reference training step is slower than on 2026-10-04 (4.1% first measured, 4.7% on a quiet machine): find the change (D-018)**

- **status:** blocked (2026-12-03): GPU cap reached, acceptance 1 and 3 not met. **Note (2026-12-06, NT-415):** the
  machine has been in a slow regime since 2026-12-04 01:00 (epochs about 1.5x longer, the code not the cause), with a run-to-run
  spread of about 5 s on a 30 s epoch. So this item's 4.7% can be measured only in the fast regime, with the PCIe link
  state recorded (question N, NT-416). Experimenter (Sonnet medium, ~214k tokens, 4.5 h wall, about 2.75 GPU-h of the 3.0 cap), `runs/experiments/nt336_bisect/REPORT.md`. The effect reproduces: on a quiet machine 63c72541 / d1f6fa9 = 1.047 (0.1795 against 0.1714 s/step, two runs each). The scan is a plateau of about +3.5 to +6% already at list position 6 (nt-106, 3299839, 1.036 from one clean run), with no clear step after it. So the cause is among the first six first-parent commits (nt-037, nt-104, nt-108, nt-101, nt-097, nt-106) or a base difference; 1 and 3 were not probed. The notebook gap is not measured: one notebook run against two CLI runs that differ by 7.5% on the same code. **The lead's error:** implementer and QA suites ran in parallel with this CPU-sensitive timing; system CPU was 34-60% from 22:50, the same step read +5% to +29%, and about 40% of the runs were unusable (REPORT section 4). RUNBOOK "GPU rules" now forbids it. **Next:** a quiet re-run of d1f6fa9 and positions 1, 3, 6 and 12, three interleaved repeats each, plus the notebook gap, about 1.3 GPU-h, over this item's cap: the owner's question G (STATUS). Without GPU, a read of the six diffs for per-step work can narrow it first. The lead's code read of the six (no GPU): #1 nt-037 adds 369 lines to `custom_model.py`, the per-step gradient-health numbers and the probe's `tf.cond` inside `train_step` (D-026 allowed the health numbers 2%). It is the first suspect, then #5 nt-097 and #6 nt-106, which add indicator work to every forward pass. #2 nt-104 adds model variants, #3 nt-108 the reset seeds, #4 nt-101 a calibration mode that is off by default.
- **The lead's code read (2026-12-03 night, no GPU) of the six suspect merges:**
  - **Only nt-037 (793221cb) adds work to every training step at the default config:**
    - 37 `_finite_or_zero` guard sites in the loss, some inside per-horizon loops. Each adds a `reduce_all`, a
      `logical_not`, a cast and one scalar Variable `assign_add` per step, in training and validation.
    - 18 `contrib_*` accumulators, updated every step.
    - Two pre-clip global norms per step for the gradient health. `tf.clip_by_global_norm` then computes the same two
      norms again.
  - **The other five do not:**
    - nt-104 and nt-097 change initialisers and trace-time switches that are off by default.
    - nt-108 changes the reset seeds, and nt-101 the calibration pass; both run outside the step.
    - nt-106 adds two scalar computations to the per-step period clip.
  - **Why the first check missed it.** NT-037 measured its cost on the CPU only ("CPU cost within noise"). On the GPU,
    training is bound by kernel launches (D-010), so a few hundred extra small kernels per step plausibly cost the
    measured 3.5-6%. This is an estimate, not a measurement.
  - It fits the bisection: nt-037 is list position 1, and the plateau shows by position 6.
  - The fix runs on the CPU and keeps every number: NT-355. Its timing check is this item's GPU and waits for
    question G.
- **priority / type / role:** P1 / bug / experimenter (the bisection), then implementer (a fix)
- **area:** to be found by the bisection; `runs/experiments/nt336_bisect/`
- **depends on:** -
- **why:** the D-018 check of NT-323 and NT-327 (`runs/experiments/nt323_speed/REPORT.md`, round 2). On the same machine
  and day, the 2026-10-04 code (d1f6fa9) trains the reference setup at 0.1718 s/step and today's code with the six old
  values at 0.1792 (OCT/OLD 0.9590; the two repeats agree within 0.2 points). The machine has not drifted (0.1718 today
  against 0.1739 on 2026-10-04). An item merged between d1f6fa9 and 63c72541 slowed the per-step path by about 4% with no
  owner acceptance. Separately, notebook 01 trains about 4% slower than the CLI on the same code (0.1885 against 0.1813),
  against about 1.2% on 2026-10-04.
- **acceptance:**
  1. **Bisection.** The first-parent commits of d1f6fa9..63c72541 that touch `src/` or `configs/default.yaml` (72) are
     probed with 4-epoch timing runs of the reference setup at each commit's own defaults (the six D-073 keys are at
     their old values throughout the range). A run's value is the median sec_per_step of epochs 2-4. Each probe gets 2
     interleaved repeats, and a probe is slow when its median is at least 2% above d1f6fa9's in the same block. The
     slowing commit or commits are named, with the per-probe table; if the slowdown is a ramp of small steps, the scan
     curve says so.
  2. **Fix or ask.** Either the speed is restored (an implementer item, the same timing within noise) or the cost and
     its reason go to the owner (D-018).
  3. **Notebook gap.** Notebook 01 and the CLI are timed back to back on the same code, and the gap is explained.
- **source:** the NT-323 + NT-327 merge batch (2026-12-02).

### NT-337

**`val_loss` takes one of two float32 values from process to process: fix the summation order of the validation total**

- **status:** done (2026-12-05: qa-deep PASS on b6e3ca35; merged a7cb5688; the merge batch's suites on a96a73e4 (code
  equal to d2122560): fast 4315 passed and 1 skipped, `-m stability` 49 passed, slow 109 passed at `-n 8`, ruff clean;
  CI green on d2122560, run 47523345146). The engine test passed in that slow suite, which is not evidence of a fix
  (NT-411). Was: in-progress (2026-12-05 about 15:30): **qa-deep PASS on b6e3ca35** (256k tokens, about 1 h 15 min;
  `D:/Разобрать/nt/nt_qa/nt337_scratch/`), **merged a7cb5688** (TESTING_DOCUMENTATION regenerated on the merged tests).
  - QA's own evidence:
    - the float64 total recomputed (188.7286460789619; the two states 0.55 ULP below and 1.45 ULP above it);
    - `orders.py` re-run byte-identical, so the node is confirmed;
    - Grappler's optimized graphs dumped: no reorderable `AddN` is an ancestor of the total;
    - the pinned sum equals the float32 chain in 400 random cases up to 1e6 elements, values and gradients bitwise;
    - three mutants caught by `tests/test_sum_order.py`;
    - golden equal (466 arrays);
    - the default network's `train_step`, `test_step` and Keras's `train_function` and `test_function` NodeDefs
      identical to the base, so the per-step work is unchanged by construction (D-018);
    - fast suite 4243 passed, 1 skipped; `-m stability` 48 passed.
  - Criterion 4 is met as worded (8 of 8 passes under load), but this is not evidence of a fix: NT-411.
  - QA's findings went into NT-410 (points 4-6) and NT-411.
  - Implemented (2026-12-05 about 14:20) on b6e3ca35 (`nt-337`, worktree `D:/Разобрать/nt/nt_337`; implementer-maths
    835k tokens, about 5 h 42 min; logs `runs/impl_logs/nt-337/`).
  - **The cause, named:** with Grappler's arithmetic rewrite on (close-only inputs), add chains become `AddN`. TF 2.10's
    CPU `AddN` reuses the buffer of the first input no other op still reads and moves it to the front, so the order
    follows run-time scheduling. The node that flipped is the per-horizon direction-loss sum
    (`ArithmeticOptimizer/AddOpsRewrite_add_141`), not `total`. In float64 from the logged contributions, `val_loss` is
    188.7286460789619 in both states.
  - **The fix:** every objective sum is pinned while the rewrite is on (`tf.math.cumsum(tf.stack(terms))[-1]`, equal to
    the left-to-right chain bit for bit on the CPU in 600 random cases, values and gradients).
    - 20 fresh processes and 500 in-process re-evaluations each give one value.
    - The default (OHLCV) network's traced train and test graphs are identical op for op, and the golden run verifies
      (wide record, 466 arrays).
    - Close-only training numbers change, because their graph changed.
    - Timing: 0.97-0.99 of the base per step (1.10 at epoch level, called noise).
    - Suites on the branch: fast 4243 passed; slow 106 passed at `-n 3`; `-m stability` 48 passed.
  - **Criterion 4 (the engine test under load) is met as written** (3 of 3 passes beside a fast suite), **but its cause
    was not found**: that network runs with the rewrite off and has no reorderable `AddN`, so the passes are not
    evidence of a fix. NT-411 tracks it.
  - Findings filed: NT-410 (the rewrite's leftovers for close-only configs) and NT-411. The machine trap of 12:24 (the
    slow suite at `-n 8` took the commit to 90 GB) is in RUNBOOK "Traps on this machine".
  - Started 2026-12-05 about 08:30: `implementer-maths` (Opus max) on `nt-337` from 86a43e8f, with the engine test under load added as criterion 4. Raised to P2 on 2026-12-05 by the lead because it recurs. Evidence 2026-12-05: the same test failed
  once more in the slow suite at `-n 8` on df05b41b (the merge batch of NT-385 with NT-365; 1 failed, 105 passed; the
  index rows of the two trainings differ), and passed alone twice, with the preflight cache warm and with it empty
  (`NT_PREFLIGHT_CACHE` set to a fresh folder), so the cache is not the cause. Evidence 2026-12-04: `test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli` compares two trainings of one scenario. It failed once in the slow suite at -n 8 on fa61730e (`D:/Разобрать/nt/nt_qa/night_1204/slow_fa61730e.log`) and passed alone on 31c0c791 (`rerun_engine_test.log`); it passed in the slow suites on 03f3e033 and 5d45614d.
- **priority / type / role:** P2 (raised from P3 on 2026-12-05, because it recurs) / bug / implementer-maths (loss
  code, D-077); QA: qa-deep
- **area:** `src/neural_trade/losses/functions.py` (the summed `total`, around line 971), `CustomTrainModel.test_step`;
  the tests that compare `val_loss` bitwise across runs (`tests/test_screen.py:752`, `:791`) and the probe test's 4-ULP
  rule (`tests/test_stability_harness.py`, 5952752c)
- **depends on:** -
- **new evidence (2026-12-04, the NT-355 implementer, `runs/impl_logs/nt-355/probe_f1.log`):** with Grappler's
  arithmetic rewrite on, four builds of the unchanged base code in one process gave four different
  `val_gauss_dir_f1_h1` bit patterns, 1 ULP apart; with it off, every build agreed. That contradicts
  `utils/seeding.set_arithmetic_rewrite`'s docstring for close-only configs. The harness tiny cell is close-only, so
  it trains with the rewrite on: a likely cause of this item, not shown for `val_loss`.
- **more evidence (2026-12-04, qa-deep on NT-355, `D:/Разобрать/nt/nt_qa/nt355/tiny/base_rwon_s1*.npz`):** with the
  rewrite on, the unchanged base gave a 1-ULP different `train_gauss_dir_f1_h0` across processes at
  `PYTHONHASHSEED=0`, under heavy load. That contradicts `src/neural_trade/utils/seeding.py:28-30`. Grappler timeouts
  under load are a possible cause, not checked.
- **more evidence (2026-12-04, the NT-373 implementer, `runs/impl_logs/nt-373/` log 08):** with the rewrite on, two
  probe-off builds of the default network parted fully within 4 steps in one process (86 variables). So the stability
  harness's tiny profile (close-only, the rewrite on) cannot reproduce a run across builds, and its `--probe failed`
  re-runs will now report `same training: no`. Making them comparable needs the rewrite off for both runs: a lead
  decision for this item.
- **Note (QA of NT-373):** `stability.same_training` is exact. This item's cross-process 2-ULP flip of `val_loss`
  would make it report "own trajectory" if a first run and its re-run ever ran in different processes. Harness
  cells run in one process today, so this is latent, and the error goes the safe way.
- **why:** NT-335 round 2 (`nt-335` 3530ba06, `runs/impl_logs/nt-335/round2/`). The same harness tiny cell, probe off,
  in fresh processes: `val_loss` is 188.7286376953125 in 8 runs of 10 and 188.72866821289062 (2 float32 ULP more) in 2,
  while the weights after the build, the fits, calibration and training and the 183 other logged keys, every `val_*`
  term and `val_contrib_*` included, are bitwise equal. So the float32 sum of the total is evaluated in one of two
  orders per process. The implementer's guess, not shown: a graph-level reassociation that depends on heap layout, as
  the `set_arithmetic_rewrite` docstring describes for another sum. Effects: epoch selection and early stopping read
  `val_loss` (D-011), so two epochs within about 3e-5 of each other could swap (rare: `val_loss` moves 0.1-0.3 per
  epoch, D-053); bitwise identity tests on `val_loss` flake.
- **acceptance:**
  1. `val_loss` recomputed in float64 from the `val_contrib_*` terms is logged in both states, and the reordering node or
     rewrite is named, or the record says it could not be found.
  2. The total is summed in a fixed order (or in float64), so that 20 fresh-process runs of the harness tiny cell give
     one `val_loss` value. The golden run verifies; any change of the chosen epoch on the golden or stored runs is
     reported.
  3. The probe test judges `val_loss` bitwise again, and the two `tests/test_screen.py` checks pass 5 times each.
  4. D-018: `sec_per_step` not worse.
- **source:** NT-335 round 2 (2026-12-03).

### NT-338

**NT-325 follow-ups: declared knobs at every stage, the hinge knobs, a census per sweep structure, the screen**

- **status:** done (2026-12-04; re-QA PASS on dafe540a; merged ff2af1b8; CI 47338194775 green on 82926fbc). Was:
  in-progress (2026-12-04 11:50): `implementer-maths` (Opus max) on `nt-338` from 6258bd30, in parallel
  with NT-355 on disjoint files. The lead marked the role maths (D-077): criteria 1-2 are the gradient census and
  the loss hinges.
  - **Implemented** (`implementer-maths`, Opus max, 775k tokens, 300 tool calls, about 124 minutes; `nt-338` 47f4b75a,
    code 73e7c7fd, pushed; logs indexed in `runs/impl_logs/nt-338/README.md`). All seven criteria met by its evidence:
    - every knob runs four census stages (loss, a new activated loss, gradient, optimizer update); wrong declarations
      on INDICATOR_GRAD_MULT, LR, INDICATOR_LR_MULT and WEIGHT_DECAY fail as `stale_declaration`; the cold census
      costs 20.4-21.2 s against the base's 20.3-20.9 s, interleaved at 7-21% CPU;
    - a synthetic activated state makes the hinges live; LAMBDA_VAC, RHO_MAX, LAMBDA_IFE and LAMBDA_CASIMIR made dead
      are each caught (none on the base); RHO_MAX is declared strictly inactive while LAMBDA_IFE is 0;
    - the census is shared across continuous values (0.01 s per trial after the first), but each sweep trial still
      pays NT-326's maths, about 37 s (NT-378);
    - the screen runs the effective check and the knob census per trial, the maths skipped with the reason in
      every row; four `example_6h` trials are bit for bit equal to the base;
    - **a behaviour change by criterion 5:** the comparator refuses a load-only run unless the run that trained its
      weights passed its preflight, old load-only records included;
    - fast suite 4137 passed, `-m stability` 38 passed, `test_preflight_configs.py` 32 passed alone, ruff clean,
      golden 466 arrays equal.
  - Not done, noted: with RHO_MAX 1.0 the IFE term is always 0, so LAMBDA_IFE would read `no_effect` (no shipped
    configuration uses 1.0); the census cost at LOOKBACK 240 was not re-measured.
  - **QA FAIL on criterion 3** (`qa-deep`, Opus high, 309k tokens, 123 tool calls, about 57 minutes;
    `D:/Разобрать/nt/nt_qa/nt338/`); criteria 1, 2 and 4-7 PASS.
    - `_Census._custom` passes LAMBDA_POINT, LAMBDA_DIR and LAMBDA_EXTENDED_TREND from the non-recording Config,
      so their reads are never recorded and their activated and gradient stages are skipped.
    - At small weights the loss stage alone then reads LAMBDA_DIR as `no_effect`: 2 of the 40 real configurations
      of `campaign_l1/B_loss_weights.yaml`, and the block's corner. The false finding is older than NT-338.
    - Sharing makes it order-dependent: with the corner first, `configs/default.yaml` is served the cached
      `no_effect`, which under `PREFLIGHT: block` blocks the reference config and every later trial with that key;
      in the reverse order the finding is hidden.
    - QA's other checks passed: its own mutations on every stage; the hinges live at the activated state; the
      screen bit for bit; criterion 5 refuses none of the 781 stored `preflight.json` records and blocks no rescore
      (every caller passes `force=True`); fast suite 4137 passed; golden equal.
  - **Repair round 1** (same implementer, sent 2026-12-04 15:00): record the constructor's loss-weight reads;
    tests for the corner, for both orders of the shared cache, and QA's 40-configuration campaign; a judgement on
    serving shared results only when they carry no finding; the `preflight_refusal` docstring.
  - QA's other findings: NT-380 (P2, GRAD_CLIP_NORM), NT-381 (P3, the screen's census under shards), NT-378.
  - **Repair round 1 done** (same implementer, about 92 minutes; its cumulative total 939k tokens; `nt-338` dafe540a,
    code a0fa4631, pushed; the "Repair round 1" section of `runs/impl_logs/nt-338/README.md`):
    - `_Census._custom` reads its five constructor arguments from the recording Config; an audit found no other knob
      read from a plain Config; a guard test;
    - five new tests fail on 47f4b75a (QA's poisoning reproduced) and pass on a0fa4631; block B's 41 configurations,
      QA's "total-observed x0.01" and the corner give 0 findings unshared (43 in all), 22 more extreme variants none;
    - sharing now serves only results without a finding: every result is kept under an exact key for its own
      configuration, and only a clean one is shared. The premise is still not provable: LAMBDA_VAR or
      LAMBDA_NLL_OUTER alone at 1e-6 still read `no_effect` (not at 1e-4);
    - fast suite 4140 passed, `test_preflight_configs.py` 32 passed, `-m stability` 38 passed, golden equal;
    - its first report's RHO_MAX = 1.0 note was wrong: `Config.validate` refuses RHO_MAX >= 1.
  - **Re-QA PASS** (`qa-deep`, Opus high, 180k tokens, 44 tool calls, about 18 minutes; `D:/Разобрать/nt/nt_qa/nt338r/`):
    - QA's poisoning in both orders and with a configuration that really has a finding: no configuration gets a
      finding it does not have alone; a finding is never served to another configuration;
    - 25 configurations of the shipped sweep and screen spaces, unshared: 0 findings (trials 200 and 312 included);
      the 1e-6 limit lies outside every shipped space (NT-386);
    - QA's four census mutations are each caught; golden 466 arrays equal at zero tolerance.
  - **Merged** as ff2af1b8. Merge batch with NT-373 on ea88faff (`D:/Разобрать/nt/nt_qa/night_1204/`): fast 4147
    passed, census 2 passed; slow 73 passed, census 32 passed; ruff clean. Done when CI is green on the push.
  - Re-QA's P3 findings, folded: cached census errors (NT-381), the cold census of sweeps whose trials all carry a
    finding (NT-378), a second gradient-stage test (NT-380), the 1e-6 weights (NT-386).
- **priority / type / role:** P2 / feature / implementer-maths (the gradient census and the loss hinges, D-077); QA:
  qa-deep
- **area:** `src/neural_trade/training/preflight.py`, `core/config.py` (declarations), `experiments/screen.py`, tests
- **depends on:** NT-325 (merged); NT-331 (the screen's file) for part 4
- **why:** qa-deep of NT-325 (2026-12-03, `D:/Разобрать/nt/nt_qa/nt325/`).
  1. A knob declared inactive is checked at the census's first stage only. A wrong declaration on a knob that acts only
     on gradients or updates is never reported stale. Examples: WEIGHT_DECAY, INDICATOR_LR_MULT and LR (QA mutations
     M2b, M2c).
  2. LAMBDA_VAC, LAMBDA_IFE and RHO_MAX are declared inactive, always and non-strict, because their hinges are 0 at
     initialisation. They are live in training (the golden run's val_ife_loss is 0.0016 at epoch 2), but the census can
     never fail them.
  3. The census cache is keyed by knob values. Each trial of an Optuna or quick sweep pays a cold census: about 21 s at
     the reference config and 73 s at LOOKBACK 240. That is a large share of a quick sweep's 5 minutes (D-023).
  4. The screen trains without `train_and_evaluate`, so it has no preflight (the NT-325 implementer).
- **acceptance:**
  1. Declared-inactive knobs go through every census stage. A wrong declaration on a gradient-stage or update-stage
     knob fails as `stale_declaration` (a test per stage). The cold cost stays within NT-325's 30 s, measured.
  2. The hinge knobs are observed at an activated state, for example synthetic heads that are correlated or spread, or
     NT-326's one-batch overfit, so that a hinge the code stops reading fails.
  3. Two configs that differ only in continuous knob values share one census result, as long as every such knob keeps
     its zero or non-zero state and its declared state. A test, and a sweep's measured census cost.
  4. The screen runs the effective check and the census, or the record says why it cannot.
  5. The comparator refuses a load-only run (`preflight.json` `ran: false`) whose weights come from a run without a
     passing preflight, or the record says why it may not (re-QA of NT-325, P3).
  6. (P3, re-QA 2 of NT-325) An untraced write puts the holder in the row's `detail`, not only in the message; and
     shard 0, which now also runs the census step, gets one knob fewer, so the cold census keeps a margin under
     load.
  7. Fast suite, `-m stability` (the probe test as NT-332 leaves it), ruff, golden equal.
- **source:** qa-deep of NT-325 (2026-12-03).

### NT-339

**`test_served_epoch` depends on an earlier test's seed state**

- **status:** todo
- **priority / type / role:** P3 / test / implementer
- **area:** `tests/test_served_epoch.py`
- **why:** the NT-325 implementer and its qa-deep (2026-12-03). Run alone,
  `test_the_learning_rate_of_each_epoch_is_read_at_its_start_whatever_the_callback_order` fails on the base and the
  head with "RuntimeError: Random ops require a seed to be set when determinism is enabled". It passes only after an
  earlier test sets a seed.
- **acceptance:** the test seeds what it needs and passes alone, in its file and in the suite.
- **source:** NT-325 (2026-12-03).

### NT-340

**The gradient probe builds up to 54 backward graphs: one gradient per term, split by variable group**

- **status:** done (2026-12-03; CI 47010990905 green on 4ae1f974): implemented (Sonnet medium, ~185k tokens, ~56 min; `nt-340` ac300914, code b6347977, logs `runs/impl_logs/nt-340/`). One `tape.jacobian` of the stacked terms over all trainable variables (`experimental_use_pfor=False`), split by group. `probe_*` values equal the old code's within 9.8e-7 relative (250 keys). The stock tiny cell with the probe on: 141.6 s and 2.81 GB against 84.9 s and 1.38 GB off (1.67 times); before, killed above 600 s and 8 GB. The first probe step with its graph build takes about 50 s, each later one about 1.4 s. Every other probe-on test is under 4 GB. `-m stability` 19 passed; golden equal. QA: qa (Opus medium: P2 plus gradient code, one step up). Left for the lead: the PROBE_GRADIENTS text in `core/config.py` still says "about 10%" (after NT-325 merges), and a note on D-026. QA (Opus medium, ~168k tokens, ~41 min; `D:/Разобрать/nt/nt_qa/nt340/`) **PASS on 1-5**. On the default model (gru_attention, 3 horizons, the variance context on), old against new: all 125 `probe_*` keys, the 189 other keys and the final weights are bitwise equal. Through the harness in graph mode the training keys and all 230 weight datasets are bitwise equal; probe cosines differ by at most 3.2e-6 (graph-level rounding). The old probe passed 8 GB in graph mode even with LOOKBACK 60 and the GRU not unrolled. Stock tiny cell: 124.7 s and 2.84 GB on, 62.6 s off (2.0x; the implementer 1.7x). The stack-outside-the-tape mutation fails three tests. Golden equal; `-m stability` 19 passed. Merged 0972db44. The lead corrected the cost wording (the `custom_model.py` comment, the stability docstring, RUNBOOK: about 1.7-2x) and added a note to D-026. Left: the PROBE_GRADIENTS text in `core/config.py` and the generated config reference, after NT-325 merges.
- **priority / type / role:** P2 / bug / implementer (QA escalated: training code)
- **area:** `src/neural_trade/training/custom_model.py` (`_run_gradient_probe`, about lines 813-917), tests; the cost
  statements in D-026's follow-up docs and the `experiments/stability.py` docstring
- **depends on:** -
- **why:** NT-332's profile (`nt-332` acf7050b, `runs/impl_logs/nt-332/profile.txt`).
  - `_run_gradient_probe` records one persistent tape. It then takes each of 18 loss terms' gradients separately for
    each of 3 variable groups (trunk, head, indicator): up to 54 backward graphs, plus 136 pairwise dot products per
    group.
  - With `DETERMINISTIC_GRU` the GRU part of every graph is unrolled over the 60-bar window. QA of NT-332 corrected
    the first wording ("every graph is 60 times longer"): only the GRU is unrolled, and LOOKBACK 15 unrolled still
    took 7.29 GB.
  - On the CPU, the stock tiny cell with the probe on passes 8 GB in its first probe step and needed about 19 GB in the
    test. Under `-n 8` it ran out of memory: "OOM allocating shape[54,60,1920] float on CPU" in a Conv1D backprop. The 54 in that shape is TF's CPU im2col
    shard size, not the number of graphs (QA of NT-332).
  - Without the unroll, the probe still costs about 3 times the probe-off arm (219 s against 74 s). D-026 expected about
    10%, and the stability docstring says 12 times.
  - Runs with `PROBE_GRADIENTS` on need this path: NT-333 (monitor thresholds v2) and NT-098 (per-term gradient shares).
- **acceptance:**
  1. Each term's gradient is taken once over all trainable variables and split by group, or the probe is otherwise
     restructured so that its graphs are not live together. Every `probe_*` value equals today's within float32
     rounding on a fixed cell (a test).
  2. The stock tiny cell with the probe on, on the CPU, with `DETERMINISTIC_GRU`: peak RSS and seconds measured before
     and after. Target: under 4 GB and under 3 times the probe-off arm.
  3. The probe's real cost is stated where the docs state it (D-026 follow-ups, the stability docstring), with the
     measurement.
  4. The other tests that run the probe-on harness on the stock cell (for example the fuzz cases) are measured, and any
     above 4 GB is fixed or listed.
  5. Fast suite, `-m stability`, ruff, golden equal (the probe is off by default).
- **source:** NT-332 (2026-12-03).

### NT-341

**The applied-period report fails on `linear_indicators`: the meta-adjust layer has no name**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/evaluation/applied_periods.py:34`, `src/neural_trade/models/head_kit.py`
  (`build_input_and_indicators`), tests
- **why:** QA of NT-332 (2026-12-03). On `linear_indicators` the scorer logs "could not compute the applied-period
  report" with `ValueError: No such layer: meta_adjust`. head_kit leaves the meta-adjust Dense unnamed, so the report
  is missing for that model.
- **acceptance:** the applied-period report is computed for `linear_indicators` and `gru_attention` (a test for each);
  golden equal.
- **source:** QA of NT-332 (2026-12-03).

### NT-342

**NT-328 follow-ups: a Stop during evaluation, the alarm-stop state, and small figure and doc fixes**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 22:25, D-080): `implementer` (Opus medium) on `nt-342` from 76a932b1. Implemented
  (~276k tokens, ~34 min; head d219a3a9, code efbddf14, local):
  - a Stop after fit is recorded as `stop_after_fit`, the run stays finished, and the panel shows "evaluating" until the
    session ends;
  - a hard-alarm stop reads "stopped by alarm";
  - paused or stopping runs reach "stalled";
  - "other terms" is #55544f, hatched (CIE76 ΔE 21.4 against coherence, was 6.0);
  - a soft collapse zone is amber;
  - the clipped-share label is placed clear of the lines, and the gru label names the share series;
  - the picker skips `runs/impl_logs`.
  - Tests failing first; 108 live-panel tests pass. The fast suite ran on 9ba40d5b: 6 failures, 5 of them memory and
    1 the implementer's own, fixed in efbddf14; all 6 pass when re-run alone.
  - Notebook 10's figures change: the lead's notebook routine after the merge.
  - **QA PASS** (`qa`, Opus medium, ~144k tokens, ~30 min; `D:/Разобрать/nt/nt_qa/nt342/`):
    - QA's own checks of the stop, alarm-stop and stalled states pass;
    - QA recomputed ΔE 21.4 and rendered the views itself: only Gradients_and_LR and Saturation changed, with every
      panel, legend and threshold line kept;
    - the picker skips `runs/impl_logs`;
    - fast suite on d219a3a9: 3843 passed, no failure; ruff clean.
  - **Merged** as 21677794. The code equals the QA'd d219a3a9; TESTING_DOCUMENTATION.md was regenerated.
  - The notebook routine ran: notebook 10 was re-executed (54c56212), `check.py` passed (61 figures clean), and the two
    changed views were looked at. Lead's fast suite on the merged head a9544a4a: 3853 passed, with 1 memory failure that passes alone. **CI green on edf37d3e** (run 47182589002). The batch's suites on the merged tree (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite on 6f2635d5, 3960 passed; slow suite (D-059) on 03f3e033, 60 passed plus 30 census tests; ruff clean. **CI green on 03f3e033** (run 47208134644). **Done.**
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/notebook/live_panel.py`, `notebook/session.py`, `telemetry/run_view.py`,
  `visualization/live_training.py`, `docs/guide/reading-figures.md`, tests
- **depends on:** NT-328 (merged)
- **why:** re-QA of NT-328 (2026-12-03, `D:/Разобрать/nt/nt_qa/nt328r/`).
  1. (P2) `status.json` gets `done` when fit ends, before the evaluation. For a launched run, the poller ends on
     "finished" there (`live_panel.py:223-229`), so a Stop pressed during the evaluation is never shown.
     `session.py:126` also accepts a Stop after fit and labels a fully trained run "stopped by user".
  2. (P3) A launched run stopped by a hard alarm records `failed`. `RunView.state()` checks it first, so the panel says
     "failed: the training raised: HardAlarmError" instead of "stopped by alarm" (`run_view.py:215-219`).
  3. (P3) "stalled" is never reached from "stopping" or "paused". An attached panel on a run whose kernel died while
     paused polls for ever (`run_view.py:221-224`).
  4. (P3) "other terms" (#9a9890) sits next to coherence (#8a8984, CIE76 ΔE 6.0) in the stacked share bars and their
     legend (`live_training.py:315`).
  5. (P3) The collapse zones are filled red for a soft detector, while the alarm figure shows soft as amber
     (`live_training.py:506`, pre-existing).
  6. (P3) The "soft alarm above 0.25" label is crossed by the clipped-share lines (`live_training.py:367`).
  7. (P3) `newest_notebook_run` picks by file mtime across `runs/`, `runs/impl_logs` included (`run_view.py:285`,
     `live_panel.py:40`).
  8. (P3, the lead's look at notebook 10 on run 20261202T223511Z-0d2047cd-dirty-09778eb4) The Bi-GRU saturation panel draws the
     `gru_saturation` threshold (0.9) beside the q90 and q99 |h| lines, which crossed it for most epochs while no
     alarm fired, because the detector reads the share of |h| above the bound. Draw the line only against the
     series the detector reads, or label it so.
- **acceptance:**
  1. A Stop pressed during the evaluation shows its final state, and a Stop after fit does not call the run stopped
     early. A test for each.
  2. A hard-alarm stop of a launched run reads "stopped by alarm".
  3. A panel on a run that stopped writing while paused or stopping reaches "stalled".
  4. Points 4-6 fixed, the figures re-rendered and looked at (D-014).
  5. `newest_notebook_run` ignores `runs/impl_logs`, or the notebook says which run it opened and why.
  6. Fast suite, ruff, the slow live-training file; notebook 10 re-executed if its figures change.
- **source:** re-QA of NT-328 (2026-12-03).

### NT-343

**The notebook generator: a check for undefined names in generated code**

- **status:** todo
- **priority / type / role:** P2 / test / implementer
- **area:** `scripts/notebooks/` (build or check), `tests/test_notebook_tooling.py`
- **why:** QA of NT-309 (2026-12-03). Notebook 04's re-score cell called a function its setup cell never imported. No
  test executes 04's code, so only the lead's notebook routine, or a reader, would have found the NameError. QA's
  `D:/Разобрать/nt/nt_qa/nt309/nb_names.py` walks each code cell's syntax tree and finds names used before any
  binding.
- **acceptance:** a fast test runs that walk over every generated notebook, with an explicit allow-list for names the
  kernel provides (`display`, IPython magics and similar). It fails on NT-309's original 04 cell (a fixture) and
  passes on today's notebooks.
- **source:** QA of NT-309 (2026-12-03).

### NT-344

**rv_gauss gives sigma 1e-12 on a bar with zero trailing variance**

- **status:** todo
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/evaluation/baselines.py` (rv_gauss, HAR), tests
- **why:** QA of NT-309 (2026-12-03). A window whose trailing 60 returns are all 0 (a flat stretch, as in fold -2 of the
  long file in acc_recheck) gets sigma 1e-12. Its NLL is huge but finite and can dominate a block's mean.
- **acceptance:** a stated floor (for example the cal block's lowest positive rv60, or a fraction of its median),
  applied the same way in the report and the scorer, with a test on a flat stretch. The reported numbers on the 4
  cells QA re-scored move by less than 0.001 CRPSS, or the change is explained. Also from the re-QA of NT-309 (P3): `report.py:816-820` inserts both CRPSS rows at one index, so HAR prints before
  rv_gauss; and the HAR known-answer test does not pin the design's log transform (only the integration test does).
- **source:** QA of NT-309 (2026-12-03).

### NT-345

**A resumed screen mixes rows with and without the variance context under one stale record**

- **status:** done (2026-12-04). Was: in-progress (2026-12-03 night, D-080): `implementer` (Opus medium) on `nt-345` from 8cd243ae. Implemented (the
  resumed run: ~246k tokens, ~28 min; code 4a052f8d, log 257845bc, pushed):
  - a resume whose spec records under the screen's name trained another `VARIANCE_CONTEXT` is refused before anything
    is written (a `ScreenError`; the CLI exits 2);
  - `merge_results` warns on a mix;
  - the docstring names `_window_key`;
  - 7 new test cases, 5 of 9 failing before the fix; fast suite 3807 passed, ruff clean.
  - Found, not done: the six stored screens cannot resume after D-073 even with the key pinned (the other five D-073
    keys changed); the mix warning also fires for a grid axis on the key.
  - **QA PASS** (`qa`, Opus medium, ~123k tokens, ~12 min; `D:/Разобрать/nt/nt_qa/nt345/`):
    - QA's own reproduction of the defect is now refused, with nothing written and the trainer not called;
    - a matching resume and a pinned resume still skip their stored trials;
    - the CLI exits 2 on a stored screen's copy, which stays unchanged;
    - 10 targeted tests pass; ruff is clean; the implementer's fast-suite log covers the code.
    - **Refuted in its reason:** pinning all six D-073 keys does not restore a stored screen's trial keys either.
      `config_identity` hashes only fields that differ from today's defaults, so no pin can reproduce a key stored
      before D-073. The refusal's advice to pin is wrong for such records (P2, NT-360).
  - **Merged** as 8d7d9dbd. The code equals the QA'd 4a052f8d. Lead's fast suite on the merged head a9544a4a: 3853 passed, with 1 memory failure that passes alone. **CI green on edf37d3e** (run 47182589002). **Done.**
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/experiments/screen.py` (around lines 1408-1411, the trial key, `merge_results`), tests
- **depends on:** NT-331 (merged)
- **why:** QA of NT-331 (2026-12-03, `D:/Разобрать/nt/nt_qa/nt331/resume_check.py`). A screen spec started before
  NT-331, whose record says `effective.VARIANCE_CONTEXT: false`, resumes under the same spec hash. Its trial keys
  (`config_hash(trial.config)`) now differ, so every trial runs again with the context on. `results.jsonl` ends with
  both sets, 6 rows off and 16 on, and `merge_results` keeps both. The spec record is not rewritten, so it is wrong for
  the new rows. Every screen started before NT-323 resumes this way. The `_windowed_cached` docstring still gives the
  old key (`screen.py:870`).
- **acceptance:** a resume whose stored `effective` differs from `spec.base()`'s refuses with a message, or the record
  is kept per value and `merge_results` reports the mix; a test with a stub trainer; the docstring fixed; fast suite,
  ruff.
- **source:** QA of NT-331 (2026-12-03).

### NT-346

**The probe-value test compares against a Windows fixture: compute the old probe in the test instead**

- **status:** todo
- **priority / type / role:** P3 / test / implementer
- **area:** `tests/test_probe_values_nt340.py`, `tests/fixtures/nt340_probe_values.json`
- **why:** CI on 2026-12-03 (runs 46997067853 and 47007026795). The fixture was written on Windows by the old per-group
  probe. CI's Linux kernels reduce in another order, and the cosines differ by up to 5e-4 (probe_cos_coherence_indicator
  0.31500 against 0.31450), so the test failed there twice. The lead kept it sharp on Windows (4e-6 relative, 1e-6
  absolute) and made it catch only gross defects elsewhere (2e-2, 2e-3); b539b0d1 and the commit after it.
- **acceptance:** the test computes the old per-group probe (one `tape.gradient` per term per group, as at 1f97e4ce) on
  the same tiny cell in the same process, and compares the new probe with it within float32 rounding on every
  platform; the fixture goes (D-029: no other use); the stack-outside-the-tape mutation (the per-term losses stacked outside the `GradientTape`, so the probe sees no gradient; see `tests/test_probe_values_nt340.py`) still fails it.
- **source:** CI of the night of 2026-12-02/03.

### NT-347

**The hub's live defects found by its critique (recs 7 and 8, and the question ages)**

- **status:** todo (waits for the owner's question H; the critique proposes these defect fixes to go first) NT-347 (9) is closed by NT-353 (2026-12-04).
- **priority / type / role:** P2 / bug / lead (the hub is the lead's, D-075); QA: lead-verified with a headless render
- **area:** `docs/hub/template.html`, `content.py`, `build.py`, `scripts/sheet_sync.py`, `README.md`; the shared Doc «Стек»
- **why:** the hub critique of 2026-12-03 (`docs/research/2026-12-03-hub-critique/`, workflow wf_ea525545-5c7, page 9) found
  errors on the owner's page that are not design choices:
  - two chips of the «Обучение» band sit outside it and cover lines 2-3 of the note (since commit 1f937b7f, hub v4);
  - the tooltips name the modules `heads` and `sweeps`, which do not exist (`models/head_kit.py`, `experiments/sweep.py`);
  - the «тормозит» line has a contrast of 4.35:1, below WCAG AA's 4.5:1;
  - «сеть с гигиеной отстаёт на 0,012» rests on an interval that includes zero;
  - the Холст tab promises a board read at every session start that the routine does not make;
  - the Stack Doc lost «примерно» before 0,02 AUC and still says «Ноутбуки 00–09»;
  - the documented Sheet route can send a payload made before the final build (rec 8);
  - question ages are counted from the build date, so they freeze between sessions (rec 9, introduced 2026-12-03 by the lead).
- **acceptance:** (1) a headless render at 1400 and 390 px shows every chip inside its band and no text box over another
  (the check is scripted and its log committed); (2) every module name in ARCH exists under `src/neural_trade/`;
  (3) the «тормозит» contrast is at least 4.5:1; (4) the 0,012 claim shows its interval or is gone; (5) the Холст promise
  is true or reworded, as question H decides; (6) the Doc's two facts are corrected; (7) `sheet_sync.py` refuses a payload
  whose build hash differs from the current build; (8) question ages count to the viewer's date.
  (9) Found by NT-350 (2026-12-03): `build.py` `status_of()` maps a feature with a blocked item to «в работе» in the
  Sheet's План rows; the new page shows «стоит».
- **source:** the hub critique, recs 7, 8 and part of 9.

### NT-348

**CI's `unit` job takes 40-53 minutes, against about 18 in OPERATING_MODEL: the 30-minute clause trips on every push**

- **status:** todo (filed 2026-12-03 by the lead)
- **priority / type / role:** P2 / test infrastructure / implementer; QA: `qa` (it changes what CI runs)
- **area:** `.github/workflows/ci.yml`, `pytest.ini` / `pyproject.toml` markers, the slowest tests; OPERATING_MODEL "Test tiers"
- **why:** the `unit` job ran 52.9 minutes on b8144e2c (run 47067420819, 08:32-09:25 UTC), and the 2311b06c run took about
  40 minutes (run 47054006884). OPERATING_MODEL "Test tiers" says about 18 minutes, and the definition of done keeps an item
  in progress when CI has not finished 30 minutes after the push. Recent items added heavy tests, for example the NT-340 probe
  test (116 s locally) and the NT-325 preflight census (about 23 s cold). The job prints no per-test durations, so the cause
  is not measured yet.
- **acceptance:** (1) the `unit` job prints the slowest tests (`--durations=25`), and the first run's list is committed under
  `runs/impl_logs/nt-348/`; (2) the job finishes in under 30 minutes on three consecutive pushes to `remediation/plan`, or the
  lead records the measured duration in OPERATING_MODEL "Test tiers" and asks the owner to change the 30-minute clause;
  (3) a test leaves the fast suite only for the `slow` marker (nightly and the lead's per-batch run, D-059), and no test is
  deleted without the D-029 evidence; (4) the fast suite's local wall time with `-n 8` is not slower.
- **source:** the lead's CI watch of 2026-12-03 (the curl jobs call in RUNBOOK "CI").

### NT-349

**The hub's data model (phase P0): standard schemas, one generator from repository files, tolerances, the roles registry**

- **status:** done (2026-12-03 night): QA PASS 8/8, merged dae10c62 (pushed in 43781917), CI green (run 47138459924).
  History: `implementer` (Opus medium) on `nt-349` from 45946645, worktree
  `D:/Разобрать/nt/nt_349` (filed the same day by the lead; the owner approved G0, D-079).
  - Round 1 (~257k tokens, ~18 min): code 0b7b2ebf, logs 727c6144, all 8 criteria claimed.
    - 17 schemas, 20 tests; the model has 15 tolerances, 12 roles, 16 RAID entries and 19 items in flight;
    - fast suite 3787 passed (5 min 32 s); ruff clean on `src tests scripts docs/hub`. 38 older ruff errors in
      `docs/presentation/strategy_vision/scripts/` predate the item.
  - The lead's follow-up, before QA: reversibility comes from `content.py` (the lead's judgement), and `delegable` is a
    separate property derived from the never-list; RAID entries get stable ids for NT-350's Russian titles.
  - Follow-up done (~283k tokens in all, ~13 min; head 1fee6bdf, code 91e8ec86, merge aa0d19c4).
    - `default` and `reversible` come from `content.py` and are required.
    - `delegable` and `never_hits` come from the never-list.
    - The RAID entries have stable ids.
    - 25 hub model tests; fast suite 3792 passed (9 min 36 s); ruff clean.
  - **QA PASS 8/8** (`qa`, Opus medium, ~171k tokens, ~5 min; evidence `D:/Разобрать/nt/nt_qa/nt349/`).
    - 24 hand-made bad records fail validation; 4 mutations are each caught by one test.
    - The tolerances' quotes sit on their lines; the roles equal their agent files; the ledger counting is right.
  - Merged into `remediation/plan` as dae10c62. The code equals the QA'd 1fee6bdf, so the lead skipped its own suite
    (D-060). `model.json` was rebuilt from the main checkout and counts the ledger: 3 hook self-test entries skipped.
  - QA's findings:
    - P2: `NEVER_MATCH` is case-sensitive, so NT-050 is delegable. Sent to NT-350 criterion 14, with NT-050 and B
      listed explicitly.
    - P3: `validate()` raises KeyError on a tolerance without a source (to NT-350, which touches `model.py`); three
      count rules are not tolerances (noted).
    - The lead's P3 fixes are in the next commit: the deadline wording, the delegate's sources, the hook's message,
      the publish rule.
  - **Done when CI is green on the pushed merge.**
- **priority / type / role:** P1 / feature / implementer; QA: `qa` (owner-visible numbers)
- **area:**
  - new: `docs/hub/schema/*.schema.json`, `docs/hub/model.py`, `docs/hub/roles.json`, `docs/hub/delegation.json`,
    `tests/test_hub_model.py`;
  - changed: `docs/hub/build.py` (it calls the model and keeps its checks), `docs/hub/README.md`;
  - `docs/presentation/hub_vision/data_gen.py` may become a thin reader of the model.
- **why:**
  - Phase P0 of the hub vision board (G0 approved, D-079).
  - Today the concept's facts come from an ad hoc presentation script (`docs/presentation/hub_vision/data_gen.py`).
    The hub needs one validated model that every module reads. That is also the round-5 G0 debt: one count model
    shared by every screen.
- **acceptance:**
  1. `docs/hub/model.py` writes `docs/hub/data/model.json` from repository files only, and nothing from outside the
     repository enters it. Its sources:
     - STATUS; `docs/hub/data/backlog_items.json`; BACKLOG; DECISIONS; ROADMAP; OPERATING_MODEL;
     - `configs/default.yaml`; the frontmatter of `.claude/agents/*.md`; `docs/hub/content.py`;
     - `roles.json`, `delegation.json`; `git ls-files runs`.
  2. JSON Schemas (draft 2020-12) in `docs/hub/schema/`, and `model.json` validates against them with `jsonschema`. The
     build fails on an error. One schema each for:
     - an owner question (options, recommendation, default, reversible, asked);
     - a decision (id, title, by, date, see);
     - a milestone with its exit items;
     - an item in flight (holder, step, waits);
     - a RAID entry (kind, likelihood 1-3, impact 1-3, owner role, response, review date);
     - a role (id, Russian name, holder kind `human|agent`, holder, agent file, model, effort, accountable, who may stand
       in);
     - a tolerance (limit, unit, source line, use per item);
     - a network passport (name, kind, verdict, result, source);
     - a CI run; the runs per week.
  3. `tests/test_hub_model.py` runs in the fast suite and checks that:
     - the model builds on the repository and validates;
     - a mutated record fails validation (a required field removed, and a value outside its enum);
     - every STATUS question (live and parked) is in the model with its asked date;
     - every agent role names an existing agent file, and its model and effort equal that file's frontmatter.
  4. The tolerances. Every numeric limit in OPERATING_MODEL "Escalate to the owner" and "Sweeps and pre-registered
     studies", and the repair-round limit of "The work loop", is in `model.json` with its source line. Its use per item
     is there too where STATUS records one (the GPU per item, the agent ledger).
  5. The roles and the delegation.
     - `docs/hub/roles.json` lists owner, lead, implementer, implementer-maths, experimenter, experimenter-maths, qa,
       qa-deep, tracker, newcomer, owner-delegate. Each has its holder kind and holder, and the role that may stand in:
       the owner-delegate for the owner, the newcomer test (`Explore`) for the newcomer, a person for any agent role.
     - `docs/hub/delegation.json` has level `off`, the levels `off`, `precedent` and `precedent_and_defaults`,
       `deadline_days` 21, and the never-list of OPERATING_MODEL "Role holders and delegation", each entry with its
       rule.
  6. Agent calls are counted from `.claude/agent_ledger.jsonl` entries that carry a session id. An entry without one comes
     from running the hook by hand, and the model says so.
  7. The concept builder (`docs/presentation/hub_vision/`) still builds, and `text_budget.py concept` passes.
  8. The fast suite and ruff are green. `docs/hub/build.py` passes all its existing checks.
- **source:** D-079; the board's chapter 6 (P0).

### NT-350

**The new hub page (phase P1): the owner's desk, the task relay, decisions, goals and milestones, health and resources, and the team with role holders**

- **status:** done (2026-12-03 night): QA PASS (round 3, qa-deep), merged d0841765, CI green on a99c94eb (run 47152632080), published as hub version 11 (gate G1). History: in-progress (2026-12-03 night, D-080): `implementer` (Opus medium) on `nt-350`, stacked on `nt-349` 1fee6bdf
  while NT-349 was in QA; worktree `D:/Разобрать/nt/nt_350`.
  - Implemented (~406k tokens, ~28 min; code 25664c07, logs 294d65e8, merges `remediation/plan` 43781917): 14
    criteria claimed.
    - 7 modules within the hub text budget: 47-103 words, 2-6 charts, visual share 0.37-0.53.
    - `check_page.py` passes and catches its injected defects.
    - `tests/test_hub_model.py` 30 passed; fast suite 3797 passed; ruff clean.
  - The lead looked at s1 and s8 at 1440 px.
  - Found, not done: `hub_vision/README` still names the old `viz.js` path (the lead fixes it at merge);
    `build.py` `status_of()` shows a feature with a blocked item as «в работе» in the Sheet's rows (added to NT-347);
    the decision tips before D-066 are in English (the log's language, D-019).
  - **QA round 1 FAIL** (`qa`, Opus medium, ~207k tokens, ~10 min; `D:/Разобрать/nt/nt_qa/nt350/`): 11 of 14 met.
    - (2) The desk's «готово с передачи смены» shows 10 against a true 1: it compares dates, not the items done since
      the handoff commit.
    - (11) NT-336 reads «ждёт ответа G», not «стоит», on s2.
    - (12) 65 decision tips and several item tips are in English, and one rule chip shows raw Markdown.
    - Also: the runs-per-week chart hides five missing weeks; `text_budget.py` ignores a page error; four P3 polish
      points.
  - **Repair round 1** (2026-12-03 night):
    - the done set since the handoff is computed in `model.py`, and the page stores the done ids it showed;
    - blocked items read «стоит» first;
    - every shown decision and item gets a Russian title, with a build check, and `check_page.py` gets a guard against
      English text;
    - the weeks are continuous;
    - `text_budget.py` fails on a page error;
    - the P3 polish.
  - Repair round 1 done (~473k tokens in all; head 459dae3a, code d881c4e0, merge ce007fbf).
    - The desk shows 1, by ids.
    - Blocked items read «стоит · ждёт ответа …».
    - All 80 decisions and 71 items have Russian titles, with a build check; the language guard checked 3037 texts and
      tips.
    - The weeks are continuous; `text_budget.py` fails on a page error.
    - 33 hub model tests pass.
  - **Re-QA round 2** (`qa-deep`, ~231k tokens, ~13 min; `D:/Разобрать/nt/nt_qa/nt350_r2/`): FAIL on criterion 11 only.
    - s6's RAID tips said NT-308 «(в очереди)».
    - Criteria 2 and 12 held under independent recomputation: done since the handoff = [NT-352]; 53 Latin words, all
      names; two injected English tips fail.
    - P2: with the ledger present, s6 dropped the runs per week for an unlabelled calls chart.
  - **The lead's small fixes** (574cffd0 on `nt-350`):
    - the RAID texts call stopped items «стоит»;
    - s6 shows the runs per week and a separate, named calls panel;
    - the guard skips allowed names, which closes its hole;
    - the handoff lookup reads subjects only;
    - the D-006 and D-040 titles; the spark label.
    - `check_page` PASS, 33 tests.
  - **Narrow re-QA (round 3) PASS** (`qa-deep`, ~140k tokens, ~5 min; `D:/Разобрать/nt/nt_qa/nt350_r3/`):
    - criterion 11 holds on every module and tip: 94 mentions of stopped items, 0 bad;
    - the calls panel, built with the ledger, matches the raw jsonl counts, and `check_page` passes with and without the
      ledger;
    - the guard catches its earlier hole; the handoff lookup ignores body lines.
    - P3s went to NT-353.
  - **Merged** as d0841765. The code equals the QA'd 574cffd0, so no lead suite (D-060). The page was rebuilt from the
    main checkout, with the calls panel, and `check_page` passes. **Done when CI is green.**
- **priority / type / role:** P1 / feature / implementer; QA: `qa`
- **area:**
  - `docs/hub/template.html`, replaced by the concept's shell;
  - `docs/hub/viz.js`, moved from `docs/presentation/hub_vision/viz.js`, where the board and the concept then read it;
  - `docs/hub/build.py`, `docs/hub/README.md` (the session-end routine);
  - `docs/presentation/text_budget.py` (a `hub` profile);
  - `docs/hub/content.py` (the glossary).
- **why:** phase P1 of the hub vision board (D-079). Gate G1 is the owner seeing the desk on real data; gate G2 is the
  owner walking the "owner's morning" journey on the real screens.
- **acceptance:**
  1. `docs/hub/build.py` builds `docs/hub/out/hub.html` from `model.json`, with these modules:
     - Стол владельца, Задачи, Решения, Цели и вехи, Здоровье и ресурсы, Команда и правила;
     - Исследования, Модели, Новичку, Портфель show in the rail as «фаза P2» or «фаза P3» and are not built;
     - the links to the three shared documents (План и история, Стек, Холст) stay on the page.
  2. «С прошлого визита» counts from the viewer's last visit, kept in the browser (localStorage in try/catch). A first
     visit counts from the last handoff commit. No personal data is embedded.
  3. Question ages count to the viewer's date (fixes NT-347 (8)).
  4. The checks are scripted, and their log is committed under `runs/impl_logs/nt-350/`:
     - `text_budget.py hub` passes on every module, with the concept's budgets;
     - one value per count key across modules;
     - no horizontal overflow at 390 px;
     - no console error.
  5. The team module shows, from `roles.json` and `delegation.json`:
     - every role's holder kind, holder, and who may stand in;
     - the delegation level;
     - the delegate's log, which is empty until it acts.
  6. Every number on the page comes from `model.json` (D-074). The existing number check runs, or an equivalent check
     against the model's sources.
  7. The Sheet sync and the canvas snapshot keep working, and README's routine says how.
  8. QA renders every module at 1440 and 390 px and looks at them.
  9. **The «Новичку» module**, ported from the concept's s10. It is kept from today's hub, not a P2 build. It has:
     - the first-task rule of OPERATING_MODEL "Roles", with the item and a link to its criteria;
     - the full fast-suite command for this machine, from RUNBOOK;
     - links to the files at the build commit, with README, CLAUDE.md and OPERATING_MODEL in the map.
     These close gaps 1, 4 and 8 of the baseline newcomer test (`runs/impl_logs/newcomer/2026-12-03-baseline.md`).
  10. **The glossary** (`content.py`) gains the terms the newcomer test found undefined: the parts of hygiene
      (skip-ветка, голова σ, нормированный вход), rv_gauss, contrarian, unmasked AUC, Holm, set A, the timed layout,
      the NT-032 rule, «якорь + поправка», MVP, LR, Шарп. These are gaps 9, 10, 13 and 14.
  11. **A blocked item shows «стоит»**, never «в работе», on every module (gap 17).
  12. **The page is in Russian.** The RAID entries that NT-349 derives from STATUS lines carry English source wording.
      The page shows them under Russian titles from `content.py`, keyed by the entry's stable id, and the build fails
      when an entry lacks one.
  13. Each question shows both marks from the model:
      - reversible (↺) or hard to undo (⚠), from `content.py` (the lead's judgement);
      - delegable or reserved to the owner, derived from the never-list (NT-349 follow-up).
      These are separate properties.
  14. **Explicit reserved rules per question.** NT-349's `NEVER_MATCH` regexes miss a reservation, for example
      question B's option (c) against D-050. So `content.py` may list a question's reserved rules (`never`), and the
      model unions them with the regex hits.
      - B lists D-050, and NT-050 lists D-024: its "Budget" missed the case-sensitive `budget`, as QA of NT-349
        found.
      - The regexes match case-insensitively.
      - `validate()` returns an error rather than raising KeyError on a tolerance without a source.
- **source:** D-079; the board's chapter 6 (P1); the concept's screens s1, s2, s4, s5, s6, s8, s10; the newcomer test.

### NT-351

**Role holders: the owner's delegate and the newcomer test (D-079)**

- **status:** done (2026-12-03 night):
  - done: `owner-delegate.md`, `agent_guard.py` (the hook run on owner-delegate allow, Explore allow, general-purpose
    deny), OPERATING_MODEL, question J;
  - done: the baseline newcomer test (`Explore`, about 178k tokens, 8.8 min). Its report and triage are in
    `runs/impl_logs/newcomer/2026-12-03-baseline.md`: 27 gaps. Sixteen are fixed in the docs (commit e2f09187's message says fourteen, a miscount QA found), eight go to NT-350's
    criteria, one to NT-349, and two to NT-352. Criterion 4 is met for the baseline; the test reruns at G2 on the new
    hub.
  - The hook's self-test left three entries without a session id in the local agent ledger (19:43:05). They are kept,
    because the ledger is an audit log, and the counts skip them (NT-349 criterion 6).
  - **QA PASS 5/5** (batched with NT-349).
    - The hook, run through `denial()`, allows owner-delegate and Explore and denies generic agents and Sonnet outside
      the tracker.
    - The delegate is read-only and pinned. OPERATING_MODEL agrees with it and with `delegation.json`.
    - The newcomer report's triage was spot-checked. QA corrected the count of fixed gaps from fourteen to sixteen.
  - **Done:** QA PASS 5/5, CI green on 43781917 (run 47138459924). The newcomer test reruns at G2 on the new hub
    (NT-350).
- **priority / type / role:** P1 / governance / lead (agent files, the hook, OPERATING_MODEL); QA: `qa`, batched with
  NT-349
- **area:** `.claude/agents/owner-delegate.md`, `.claude/hooks/agent_guard.py`, `docs/hub/newcomer_test.md`,
  OPERATING_MODEL "Role holders and delegation" and the models table, STATUS question J
- **why:** the owner asked for the ability to replace people in roles with agents (D-079). Accountability stays with the
  owner, so the owner's role is delegated within tolerances, and the newcomer's role becomes a test of the docs.
- **acceptance:**
  1. `owner-delegate.md` pins its model and effort, has read-only tools, and states the levels, the never-list,
     separation of duties and the JSON record it returns.
  2. `agent_guard.py` allows `owner-delegate`, and still denies a generic agent and Sonnet outside the tracker. This is
     shown by running the hook on the three cases.
  3. OPERATING_MODEL "Role holders and delegation" matches `owner-delegate.md` and `delegation.json` (NT-349).
  4. The first newcomer test (`Explore` with `docs/hub/newcomer_test.md`) is run, and its report is committed under
     `runs/impl_logs/newcomer/`. Every gap it reports becomes a backlog item or a docs fix.
  5. STATUS question J (the delegation level) is asked once, with options, a recommendation and the default `off`.
- **source:** D-079.

### NT-352

**Docs drift the newcomer test found: the BACKLOG index rows for NT-305 onward, and ROADMAP tracks for the training safety and accuracy work**

- **status:** done (2026-12-03 night, the lead; lead-verified, P3 docs).
  - (1) 47 index rows NT-305 to NT-352 were generated from the items' own sections by a script, so the table has 349
    rows for 349 items.
  - (2) ROADMAP has Track SAFETY (D-074) and Track ACCURACY (D-069, D-072), and "Order" places them.
  - (3) The MVP-2 to MVP-6 headings show "open", with the blocking item where one stops a milestone.
- **priority / type / role:** P3 / docs / lead (the index rows are mechanical and may go to the `tracker`); QA: lead-verified
- **area:** `docs/BACKLOG.md` (the index table), `docs/ROADMAP.md`
- **why:**
  - Pick rule 3(c) uses table order in BACKLOG, but the index table stops at NT-304.
  - ROADMAP has no place for D-074's training-safety items (NT-325 to NT-329, NT-333, NT-334), nor for the accuracy
    work of D-069 and D-072, nor a status for MVP-2 to MVP-6.
- **acceptance:**
  1. Every item from NT-305 to the newest has an index row in the table's format.
  2. ROADMAP has a track for D-074 and one for D-069 and D-072, with their items and exit lines, and "Order" places them.
  3. Every MVP milestone heading shows its status, as MVP-1's does.
- **source:** `runs/impl_logs/newcomer/2026-12-03-baseline.md`.

### NT-353

**Hub page follow-ups from NT-350's QA (P3)**

- **status:** done (2026-12-04), lead-verified (D-060). `implementer` (Opus medium, ~214k tokens, ~10 min; a5979447).
  - All six criteria are met: the language guard catches hyphenated and slashed runs (tests both ways); the calls
    panel and the s1 tiles read well at 390 px; the page counts the 3 hand-run hook entries; the newcomer block names
    Git Bash and `PYTHONIOENCODING`.
  - `status_of()` returns «стоит» for a feature with a blocked item (8 test cases); the Sheet's dropdown offers it.
    This closes NT-347 (9).
  - One claim was inaccurate: no plan row shows «стоит» today. The training-speed feature (NT-336) is in the «Скоро»
    list, not in the plan rows.
  - Merged with the hub rebuilt on the merged head. `check_page` passes every check, and the lead looked at s1 and s6
    at 390 px.
  - Filed 2026-12-03 night by the lead, from qa-deep's rounds 2 and 3 of NT-350
- **priority / type / role:** P3 / polish / implementer; QA: lead-verified with `check_page.py`
- **area:** `docs/hub/check_page.py`, `docs/hub/template.html`, `docs/hub/build.py`
- **acceptance:**
  1. **The language guard** also flags a run made of hyphenated or slashed words. For example, "re-run the cross-check
     now" and "fix/merge/push the branch" fail. Code, paths and ids still pass: the rule tells them apart, for example
     by a digit, a dot or an underscore, and a test shows both sides.
  2. **The s6 calls panel at 390 px** shows the role names uncut, or wraps them.
  3. **The page shows how many hand-run hook entries the calls count leaves out** (the model's
     `agent_calls.without_session`).
  4. **The «Новичку» first-task tip and the s1 spark** read well at 390 px.
  5. **The Sheet's План rows** (`build.py` `status_of()`) show a feature with a blocked item as «стоит», not «в работе».
     This is NT-347 (9); close it there or here, and say which.
  6. **The «Новичку» command block** names its shell (Git Bash) and includes `export PYTHONIOENCODING=utf-8`, from RUNBOOK.
- **source:** NT-350 QA rounds 2-3 (`D:/Разобрать/nt/nt_qa/nt350_r2/`, `nt350_r3/`).

### NT-354

**The gradient probe cannot train on the GPU: its int64 FloorMod is not pinned to the CPU**

- **status:** done (2026-12-04; CI 47257707932 green on 8aa28df9): criterion 5 PASS on the GPU after repair round 2; merged caf2c9e2. Was: in-progress (filed 2026-12-03 night by the lead from NT-333's GPU pilot): `implementer-maths` on
  `nt-354`, stacked on `nt-326` 9272266a (both edit `custom_model.py`).
  - **Implemented** (Opus max, ~461k tokens, ~98 min; `nt-354` 7937dcc3, pushed):
    - the cadence's int64 FloorMod and Equal are computed under `/CPU:0`; the `tf.cond` and the probe stay unpinned;
    - a sweep test finds every non-int32 integer mod in every step graph, at any depth;
    - probe off, the step graphs are identical to the base; probe on, 4 nodes differ, in device only;
    - golden equal; fast suite 3799 passed; `-m stability` 32 passed;
    - the build's JIT kernel list says the probe's remaining ops have ordinary GPU kernels (static evidence only).
  - **Rebased by the lead.** NT-326 failed QA twice, so the fix must not wait for it. Its three commits were
    cherry-picked onto remediation/plan a9544a4a as `nt-354b` (6461050b, pushed). Only TESTING_DOCUMENTATION.md
    needed regenerating.
  - **qa-deep PASS on criteria 1-4** on `nt-354b` 6461050b (Opus high, ~171k tokens, ~68 min; `D:/Разобрать/nt/nt_qa/nt354/`):
    - QA's own pin reversal fails the cadence and sweep tests. A pin around the whole `tf.cond` fails the cadence test
      too.
    - QA's own graph dumps: probe off, 0 differing nodes on all four networks; probe on, exactly 4 nodes differ, in
      device only.
    - Golden equal (461 arrays). `-m stability` 32 passed. Fast suite 3859 passed, with 4 memory failures that pass
      alone.
    - The static JIT evidence is sound within its limits.
    - Two wordings confirmed: it is TF's own kernel generator, not XLA.
    - P3: float FloorMod and Relu i64 are JIT kernels too; the sweep guards only integer mods (added to NT-359).
  - **Merged** as 7bb657d0. The lead's merge corrects the two wordings, a comment and RUNBOOK; otherwise the code
    equals the QA'd 6461050b.
  - **Criterion 5 FAIL** (`experimenter`, Opus medium, ~198k tokens, ~16 min, about 12 of 20 GPU-minutes;
    `runs/experiments/nt354_gpu/REPORT.md`, written by the lead from the experimenter's text; evidence merged in
    2912615a).
    - The FloorMod fix works: the probe-on cell (run 20261203T200836Z-7bb657d0-47581946-probe__f-10__s0-c0b84c) trains
      its first 50 steps.
    - The first probed step fails: `UnimplementedError: Deterministic GPU implementation of unsorted segment reduction
      op not available` (`gradient_tape/cond_4/UnsortedSegmentSum`, `custom_model.py:928`, the Jacobian).
    - `TF_DETERMINISTIC_OPS=1` (`__init__.py:26`, D-025) has no deterministic GPU kernel for it, and the backward pass
      of a gather in the non-pfor Jacobian needs it. The CPU has the kernel, so no CPU test can see it.
    - Grappler logged `function_optimizer failed ... incompatible with expected variant` at the first trace of the
      probe branch.
    - Unprobed steps with the probe compiled in ran at about 1.0 s against 0.45 s per step (the probe-off pilot, other
      sha, other load). This is indicative only. If real, the failed function optimizer may slow every step of a
      probe-on run.
  - **Repair round 1 (the lead's plan, before it starts):**
    1. **The probe's Jacobian trains on the GPU under `TF_DETERMINISTIC_OPS=1`.** The implementer picks by evidence:
       - the Jacobian on `/CPU:0`;
       - no gather whose gradient becomes `UnsortedSegmentSum`;
       - another way that keeps determinism.
    2. **A CPU-side test reads the traced probe-on step** and fails on any op placed off the CPU that has no
       deterministic GPU kernel in TF 2.10, at any depth. It fails on today's code (as NT-354's int64 sweep does).
    3. **The probe-on step graph passes Grappler's function optimizer**, with no "function_optimizer failed" in the
       log, or the report says why it cannot.
    4. **The experimenter's GPU run, then:** the probe-on cell passes at least two probed steps. Its unprobed and
       probed step times are measured against the probe-off cell, at one sha, interleaved, on a quiet machine (no
       suite running).
    - `custom_model.py`'s probe code is also changed by NT-326's branch, so the repair starts after NT-326's verdict.
  - **Repair round 1 done on the CPU** (the same `implementer-maths`, ~716k tokens in all, ~99 min; nt-354c a5771e4e,
    code ccf39836, pushed):
    - **Cause:** `tape.jacobian` picks rows by gather, whose gradient is UnsortedSegmentSum, and the loop captured the
      standard GRU's outputs, which Grappler swaps for cuDNN on the GPU.
    - **Fix:** each row runs its own forward pass and takes one vector-Jacobian product inside TF's for_loop.
    - **Values:** within 2.1e-6 relative of TF's Jacobian.
    - **Tests:** two new ones, a determinism-kernel test and a backend-selectable-capture test; both fail on the base.
    - **Default:** probe off, the graphs are unchanged; golden equals the wide record.
    - **Suites:** fast 4042 passed; `-m stability` 37 passed.
  - **Criterion 5 after repair round 1: FAIL, with a new cause** (`experimenter`, ~176k tokens, ~9 min, 7 GPU-min;
    `runs/experiments/nt354_gpu_r1/REPORT.md`, written by the lead from the experimenter's text):
    - both earlier errors are gone on the GPU: no determinism error, no Grappler failure;
    - the unprobed steps are no slower with the probe compiled in (about 0.42-0.51 against 0.40-0.54 s);
    - **the first probed step runs out of GPU memory** in the per-row loop (801 MiB). TF's `for_loop` runs up to 10
      rows at once, each a full forward and backward pass at batch 1024.
  - **Blocked: two failures at criterion 5, back to the lead.** The lead's new approach, written before repair round 2:
    1. Bound the row loop's memory: `parallel_iterations=1`, so one row is live at a time. Optionally, the probe runs
       on a stated sub-batch of the step's batch, its size a Config field that defaults to the whole batch; the
       implementer picks by the cost.
    2. A CPU test asserts the bound on the loop's parallel iterations, and the earlier tests stay.
    3. The GPU cell decides: two probed steps pass, with the probed and unprobed step times reported.
    - If it fails a third time, the item goes to the owner.
  - **Repair round 2 done** (the same `implementer-maths`; nt-354c e5a3b8ff, code fa8473e1, pushed):
    - the row loop runs with `parallel_iterations=1`;
    - a test reads the traced loop's attribute and fails on a5771e4e (10 == 1);
    - probe off, the graphs are identical; golden equal; the values still within 2.1e-6;
    - targeted tests 20 passed; `-m stability` 38 passed.
    - CPU probed step 9.02 s against 7.26 s in round 1, because the rows no longer run in parallel.
  - **The decisive GPU cell is running** (`experimenter`, cap 25 GPU-min). If it fails a third time, the item goes to
    the owner.
  - **qa-deep on round 1, CPU side: PASS** (~165k tokens, ~75 min; `D:/Разобрать/nt/nt_qa/nt354r1/`):
    - the new probe matches an independent per-term reference R to 2e-7 (gru_attention) and is bitwise stable call to
      call; TF's own Jacobian is the unstable one;
    - the determinism list is complete for this build (89 strings grepped);
    - reverting the fix fails both new tests;
    - probe off, the graphs are identical node by node; golden equal;
    - the mask counters count once per step;
    - the older P2 below is NT-373.
  - **Narrow re-QA of round 2: PASS from its own files** (`D:/Разобрать/nt/nt_qa/nt354r2/`):
    - the new test fails on a5771e4e (10 == 1) and passes on e5a3b8ff (9 passed);
    - probe off, gru_attention's train and test graphs are canonically identical;
    - golden equal against the wide record;
    - the rows match the per-term reference within 2.1e-7.
    - Its written verdict could not be delivered (a stray background shell held the agent), and the lead stopped it.
  - **Criterion 5 PASS on the GPU** (`experimenter`, ~157k tokens, 13.1 of 25 GPU-min;
    `runs/experiments/nt354_gpu_r2/REPORT.md`, written by the lead from the experimenter's text):
    - the probe-on cell trains 4 epochs through probed steps 50, 100 and 150;
    - all 51 shares are finite, and every weighted term's share is non-zero;
    - no memory, Grappler or determinism error;
    - the GPU peak equals the probe-off cell's (9,970 MiB);
    - a probed step costs about 8-10 s, roughly +0.15-0.2 s per step at `PROBE_EVERY` 50 (indicative).
  - **Merged** as caf2c9e2 with both GPU runs' evidence. **Done when CI is green on the final push.**
  - Follow-ups: NT-373 (the probe changes gru_attention's trajectory; older); a per-step `dt` in steps.jsonl (P3, into
    NT-373's area). NT-356 is unblocked.
- **priority / type / role:** P1 / bug / implementer-maths (the training step, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (the probe's cadence, about line 816), tests
- **why:**
  - NT-333's pilot cell `runs/scenarios/monitor_v2/20261203T153258Z-31e4106a-865fd87e-probe__f-10__s0-c0b84c` failed on
    its first GPU step: `UnknownError: JIT compilation failed` at `FloorMod_1`, from
    `tf.math.floormod(self.optimizer.iterations, probe_every)`.
  - RUNBOOK "Traps on this machine" pins such ops to `/CPU:0`, as `custom_model.py` already does for
    `TRAIN_METRICS_EVERY`.
  - It blocks probe-on GPU training: NT-333's `grad_share` calibration, NT-051's `reference` profile, NT-098, and the
    probe's GPU cost (D-026 note).
- **acceptance:**
  1. Every int64 op of the probe's cadence runs on `/CPU:0`. A test inspects the traced `train_step` graph with
     `PROBE_GRADIENTS` on and asserts the device of each FloorMod op. A CPU-only run cannot see the failure itself, so
     the test reads the placement.
  2. A sweep test lists every int64 FloorMod or Mod op in the traced step, probe on and off, and fails on any that is
     not pinned. It guards against the next one.
  3. Nothing changes with the probe off: the same graph, and the golden run unchanged.
  4. Fast suite, `-m stability`, ruff.
  5. After the merge, the experimenter runs one probe-on GPU cell, which trains, and records the probe's GPU cost
     against the probe-off cell of the same fold and seed.
- **source:** NT-333 REPORT (`runs/experiments/monitor_v2/REPORT.md` on `nt-333-exp`).

### NT-355

**Cut nt-037's per-step overhead in the training step without changing a number (D-018, from NT-336)**

- **status:** in-progress (2026-12-04 11:05): `implementer-maths` (Opus max) on `nt-355` from 526a4981, criteria 1, 2
  and 4; criterion 3 waits for question G. Filed 2026-12-03 night by the lead, from the code read in NT-336.
  - **Implemented** (`implementer-maths`, Opus max, 701k tokens, 781 tool calls, about 98 minutes; `nt-355` 3c3a3010,
    pushed; evidence `runs/impl_logs/nt-355/`):
    - the mask counters are one 46-slot Variable with one `assign_add` per objective call (41 updates before); the
      `contrib_*` means are one `[2, 18]` Variable; one `L2Loss` per gradient serves `grad_global_norm`, both group
      norms and the clip (`use_norm`);
    - criterion 1: the wide golden record, 466 of 466 arrays equal at zero tolerance, on the base and the head; a new
      test trains the base bookkeeping against the new one and compares every logged key, weight and optimizer slot
      bit for bit (Grappler's arithmetic rewrite off: with it on, builds of the unchanged base differed by 1 ULP);
      four mutations each fail;
    - criterion 2: `train_step` 23,323 → 22,737 ops (−586: guard sites −148, `contrib_*` means −83, the clip's norms
      and gradient health −355), `test_step` 11,014 → 10,653;
    - criterion 4: fast suite 4120 passed, `-m stability` 45 passed, ruff clean. An early parallel run had 3
      failures that passed alone; their error text was lost.
  - **QA PASS** on criteria 1, 2 and 4 (`qa-deep`, Opus high, 260k tokens, 142 tool calls, about 94 minutes;
    `D:/Разобрать/nt/nt_qa/nt355/`):
    - golden, zero tolerance: the wide record 466/466 equal on the base and the head; a close-only record QA made on
      the base (the arithmetic rewrite on) also verifies on the head;
    - QA's own tiny runs from each commit's own `src`, NaN injected and the clip on: base equals head bit for bit
      with the rewrite off (masks on and strict, 708/708 arrays) and with the probe on (833/833). With the rewrite
      on and strict, one key differed by 1 ULP, as it does between base runs (NT-337);
    - the test's base copy is verbatim; QA's four mutations are each caught (the golden is blind to the mask one:
      NT-379);
    - ops by QA's own count: train −586 (masks −148, contrib −83, clip −355), test −361;
    - fast suite 4120 passed, `-m stability` 45 passed, ruff clean. The implementer's three early failures did not
      reproduce; one other test failed once on the memory trap and passes alone.
  - **Merged** as 20257183 with the lead's comment fix in `metrics/tf_direction.py`. The item stays in progress:
    criterion 3, the GPU timing, waits for question G.
  - **Merge batch suites** (NT-355 alone, because NT-338 went back to repair), on 0468194b, logs in
    `D:/Разобрать/nt/nt_qa/night_1204/`:
    - fast: 4120 passed, 1 skipped; ruff clean (`fast_0468194b.log`);
    - slow: 65 passed, 1 failed and 1 error; census tests 28 passed and 2 failed (`slow_0468194b.log`). Every
      failure was a `ResourceExhaustedError` while other agents ran, and all four passed alone
      (`slow_0468194b_rerun_alone.log`).
    - Pushed in abb74e01; CI green (run 47318098901).
- **priority / type / role:** P1 / performance / implementer-maths (the training step, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (`train_step`, `_Accum`, `_update_epoch_metrics`),
  `src/neural_trade/losses/functions.py` (`_finite_or_zero`), tests
- **depends on:** NT-354 (the same file; it merges first). The timing check (3) needs a quiet machine and question G.
- **why:** NT-336 measured the reference step 4.7% slower than d1f6fa9's. The lead's code read (NT-336) finds
  per-step work added by nt-037 only: 37 guard sites with one scalar Variable update each, 18 `contrib_*`
  accumulators, and two global norms that the clip then computes again. Training is launch-bound (D-010).
- **acceptance:**
  1. **Numbers unchanged.**
     - `scripts/golden_run.py verify` passes against a record made on the base commit.
     - A test shows that every logged key (`masked_*`, `contrib_*`, `grad_norm_max_*`, `grad_clip_steps_*`) has the
       same value on a tiny run as before.
  2. **Fewer ops.** The traced `train_step` graph has fewer ops than on the base commit, counted on the CPU at the
     reference config. The report gives both counts and the ops removed per source. At least:
     - the clip reuses the pre-clip norms (`tf.clip_by_global_norm(..., use_norm=...)`);
     - the mask counters and the `contrib_*` means each update one vector Variable per step, not one scalar Variable
       per term.
  3. **Speed (D-018), on a quiet machine.**
     - The experimenter runs interleaved timing runs of the reference setup, base against the fix, under RUNBOOK
       "GPU rules", with no suite or agent running.
     - The fix is not slower, and the report states the gain with its noise.
     - This GPU time counts against NT-336's cap, so it waits for question G.
  4. Fast suite, ruff, `-m stability`, and the slow suite once in the merge batch (D-059).
- **source:** NT-336, the lead's code read (2026-12-03 night).

### NT-356

**Monitor thresholds v3: `grad_share_*` calibrated on probe-on runs of the default network (after NT-354)**

- **status:** done (2026-12-09): **qa-deep (Opus 5.5 high, 231k tokens, about 7 min) PASS on 85c41547**, all four
  criteria and the NT-373 clause, every number recomputed from the raw run files in numpy (no TensorFlow: the live
  `MonitorCore` replay was not re-run, under the two-agent limit); merged 28e56bf6 (CI green on ebda6f04, run 48141302360). QA's findings went to
  NT-421. Was: in-progress (2026-12-09 about 00:35): measured. `experimenter-maths`
  (Opus 5.5 max, 307k tokens, about 3 h 30 min) on `nt-356`: SPEC 71a9fec7 (alone, before any GPU time),
  `configs/monitor_thresholds_v5.yaml` 79e19fc2 (alone; sha256 of LF bytes 44707b23...cafcc), evidence 2f34fa9d, REPORT
  85c41547 (the lead wrote it from the agent's text; the harness refused the agent's file).
  - **v5** = v2 plus v3's `binance_timed` entry and, on that layout, `grad_share_low` 0.003635 and `grad_share_high` 0.5
    (bound binds), by R_W with W = 12 (stated budget 1/13 = 7.7% per detector). Not registered by name, not the default.
  - In sample 0/12; held out 0/3 (Clopper-Pearson 95% up to 70.8%: only a gross miss excluded); injected defects fire on
    the GPU and in the exact CPU scaling; the deterministic pilot trains probe on and off bit for bit (hash 0efb52a85ed0a88d,
    = NT-312's D1-D3).
  - New: on the D-073 network `grad_share_low` is dir's trunk share at the first probe (step 50), 0 at step 0 by the
    zero-initialised kernel (NT-421). Two cells in parallel over-fill the card on this layout (deviation 1; D-087 note,
    NT-422).
  - GPU 9,890.5 s occupancy (2.75 h of 3.0), 20 launches; W 12 and m 3 instead of 15 and 4-5 (slower cells, the pair).
  Earlier: (2026-12-08 about 20:50, D-087) the SPEC first, then the calibration runs on the GPU (at most 2 cells in
  parallel) and `configs/monitor_thresholds_v5.yaml`, committed alone. Was: todo (filed 2026-12-03 night by the lead: NT-333's criterion 1 in substance). Note (2026-12-04):
  NT-370 froze `configs/monitor_thresholds_v4.yaml`, so this item's new file is v5.
- **SPEC clause required by NT-373 (2026-12-04; the NT-373 implementer's text, pending its QA):** "Population
  (NT-373). The probe writes no state that training reads. On the CPU with Grappler's arithmetic rewrite off, which is
  the trainer's setting for the default network's multi-series input, a probe-on run trains the probe-off weights bit
  for bit (`tests/test_probe_neutral_nt373.py`, `runs/impl_logs/nt-373/`). On the GPU this is not shown. Before any
  other GPU time, the pilot trains one fold and seed twice, probe off and probe on at the study's PROBE_EVERY. Both
  runs use `DETERMINISTIC_GRU: true`. The pilot compares their epochs with
  `neural_trade.experiments.stability.same_training` and their served-weight hashes. If they agree, probe-on cells
  describe the default network's training, and the REPORT cites the pilot. If they differ, probe-on cells are their
  own population: the `grad_share_*` thresholds are calibrated and judged on probe-on runs only; the shares of
  criterion 4 are labelled 'probe-on runs'; and no probe-on cell is pooled with probe-off cells, NT-333's 18 v2
  cells included."
- **Addition from QA of NT-373 (P2, before the SPEC is committed):** the pilot speaks only for cells run in its mode
  and config. So the probe-on cells run with `DETERMINISTIC_GRU: true` and the pilot's exact config (layout, batch,
  the rewrite as the trainer sets it). Cells on the fast cuDNN path count as their own population by rule, unless the
  SPEC names a distributional comparison against probe-off runs on the same path.
- **priority / type / role:** P2 / research / experimenter-maths (SPEC, runs, thresholds); QA: qa-deep
- **area:** `configs/monitor_thresholds_v3.yaml` (new, frozen), `runs/experiments/monitor_v3/`
- **depends on:** NT-354 (the probe trains on the GPU), NT-333 (v2 and its implementer part)
- **why:** NT-333 meant to calibrate the gradient-share detectors on real probe-on runs, but the probe failed on the GPU,
  so `grad_share_*` keep structural bounds in v1 and v2.
- **acceptance:**
  1. A SPEC, committed alone before any GPU time, names the probe-on cells of the default network (the fold and seed
     design and the expected sample sizes) within 3 GPU-hours. It states the probe's measured GPU cost from a pilot.
  2. v3 is v2 plus `grad_share_*` calibrated on those cells under v1's rules. It is frozen alone (D-064) and replayed
     against the cells. v1 and v2 stay.
  3. Out of sample on cells no calibration used, the false-alarm rate is reported with its interval and its limits.
  4. (from NT-098, folded in) The REPORT gives, per term, the gradient-norm share and the cosine with the total per
     epoch (median and range), with the value share beside it, for the default network.
- **source:** QA of NT-333 (2026-12-03); NT-098.

### NT-357

**The overfitting detectors must be able to fire on the default network: a structural bound or a sensitivity test**

- **status:** done (2026-12-04; CI 47257707932 green on 8aa28df9): merged 6c970430; v3 stays opt-in. Was: in-progress (2026-12-04 02:40, D-080): `implementer-maths` on `nt-357` from 3022fbff. Filed 2026-12-03 night by the lead from qa-deep on NT-333.
  - **Implemented** (Opus max, ~664k tokens, ~104 min; head 62c32ca7, local).
    - The target was committed alone (317b2db7). Then `configs/monitor_thresholds_v3.yaml` was committed alone (0975fdac,
      sha256 4c9987b3...); it is opt-in, and the default stays v2.
    - v3 = v2 plus per-layout thresholds for the two overfitting detectors: reference 0.5 / 0.25 (structural bounds);
      binance_timed v2's values; other layouts v2's. No within-run normalisation put both layouts on one scale.
    - **Criterion 1 is half met.** An injected small-block overfit on the reference layout fires `gap_growth` (epoch 7;
      v2 would not). `val_far_below_baseline` does not fire (peak 0.014 and 0.039 against 0.25, below healthy runs'
      0.085-0.099).
    - Criterion 2: false alarms 0/18 and 0/18 on NT-333's cells, 0/40 and 0/44 on healthy reference runs.
    - Criterion 3: fast suite passed (3 stale tests fixed and re-run); golden equal with v2 and v3.
    - Found, not done (P2): the step detectors never run when an epoch has fewer than 10 batches.
  - **qa-deep** (Opus high, ~193k tokens, ~12 min by the harness; `D:/Разобрать/nt/nt_qa/nt357/`):
    - **Criterion 1: FAIL as written.** The gap_growth half is met; the val_far half is not.
    - **The rest passes:**
      - the D-064 order was verified by timestamps, and the addendum came before its run;
      - QA recomputed every v3 number independently, and the 0.25-nat bound checks out (E[softplus(z)] − ln 2 at
        s = 1.56 is 0.248);
      - layout matching is correct on every shipped scenario;
      - the default stays v2, and golden is equal.
    - The step-detector gap is confirmed (P2).
    - New P2s on v2: NT-370.
  - **The GPU injection** (`experimenter`, ~183k tokens, about 23 of 30 GPU-min;
    `runs/experiments/nt357_full_overfit/REPORT.md`, written by the lead from the experimenter's text):
    - the reference layout's full block, 40 epochs, early stopping off;
    - under v3, `val_far_below_baseline` first fires at epoch 11 (0.258) and `gap_growth` at epoch 12 (0.624); under
      v2 they fire at 16 and 34;
    - with the default early stopping (epoch 9) neither fires.
    - **qa-deep's own replay** of the stored run, with code independent of the repo's, confirms every number
      (`D:/Разобрать/nt/nt_qa/nt357/gpu/replay_gpu.log`). Its written verdict could not be delivered: a stray
      background shell kept the agent waiting, and the lead stopped it.
  - **Criterion 1 is met on both halves.** The val_far half rests on one seed and one fold, post hoc after the two
    pre-registered injections; that is stated here and in the REPORT.
  - **Merged** as 6c970430 with its GPU evidence. Final suites on fa61730e: fast 4111 passed; slow 63 passed plus 30
    census, and 1 load flake that passes alone (NT-337). **Done when CI is green on the final push.** v3 stays opt-in;
    making it the default is a later decision.
- **priority / type / role:** P2 / feature / implementer-maths (detector maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/monitor.py`, a new frozen thresholds file if a value changes, tests
- **depends on:** NT-333's implementer part (the same files)
- **why:** v2 sets `gap_growth` (1.868) and `val_far_below_baseline` (0.540) at the worst of 18 Binance cells. On the
  reference setup, the default network's worst values are 0.047 and 0.085, so these detectors cannot fire there, and
  neither file has a measured sensitivity (D-074 reading 4).
- **acceptance:**
  1. An injected overfit is caught by each of the two detectors: a test or a tiny CPU run that overfits (for example many
     epochs on a short block) fires it, and a healthy run of the same layout does not.
  2. The thresholds hold per layout. A layout-relative or structural bound in a new frozen file is one way; another is a
     rule that scales with the layout's own healthy values. The report shows both the reference and the Binance timed
     layout.
- **source:** QA of NT-333 (2026-12-03).

### NT-358

**The screen checks each trial's output statistics with the monitor's thresholds**

- **status:** done (2026-12-09, D-087): `implementer` on `nt-390`, batched with NT-390. Built in the same run: rule `output_checks`
  (default on) runs the monitor's probe once at trial end and judges `p_up_constant`, `sigma_collapse`, `sigma_explode`,
  `gru_saturation` with the trial's thresholds file; 3.2-6.3 s per CPU trial; `training/monitor.py`'s probe moved into
  module functions.
  **`qa` (Opus 5.5 medium, 186k tokens, about 16 min) PASS on 11c9c47b** (NT-390 criteria 1-2, NT-358, the monitor
  refactor number-neutral: the 7 statistics and `_probe_detail` bit-identical old against new on fixed probe outputs);
  273 targeted tests and 5 slow passed; 4 mutations caught. Merged cbe7116b; CI green on df3e867d (run 48149672336); the slow suite for this merge
  batch runs after NT-417's GPU training (D-059). Follow-ups NT-423. Was: todo (filed 2026-12-03
  night by the lead; proposed by NT-333's SPEC)
- **priority / type / role:** P2 / feature / implementer
- **area:** `src/neural_trade/experiments/screen.py`, tests
- **depends on:** NT-345 and NT-338 (the same file)
- **why:** the screen does not run the monitor, and NT-333's SPEC gives the reasons. So a trial whose P(up) collapses
  to a constant, or whose sigma collapses or explodes, passes the screen's rules. The screen checks only `finite`,
  non-finite steps, the clipped share, the loss drop and the term shares.
- **acceptance:** at each trial's end the screen records P(up)'s spread, sigma's range and the GRU saturation on the
  trial's validation windows. It judges them with the thresholds file the run uses. A test with a planted collapsed
  head fails the trial, and the cost per trial is reported.
- **source:** NT-333's SPEC and its QA (2026-12-03).

### NT-359

**The preflight compiles one training step on the run's device**

- **status:** todo (filed 2026-12-03 night by the lead from qa-deep on NT-333)
- **priority / type / role:** P3 / feature / implementer
- **area:** `src/neural_trade/training/preflight.py`, tests
- **depends on:** NT-326 (the same file)
- **why:** NT-333's pilot passed the preflight and failed on its first GPU step: an XLA compile error in the probe
  (NT-354). The preflight runs on the CPU and never compiles the run's training step on its device. The build's other
  JIT-only kernels (float FloorMod; Relu i64; the 8/16-bit and unsigned integer kinds; `runs/impl_logs/nt-354/jit/`)
  would fail the same way, and NT-354's sweep guards only integer mods.
- **acceptance:** an optional preflight check (off on the CPU) compiles and runs one training step on the run's device
  with the run's switches, the probe included, and blocks with the compiler's message on a failure. Its cost is
  reported. A test with a planted device-only failure, for example an unpinned int64 op on the GPU, where a GPU is
  present.
- **source:** QA of NT-333 (2026-12-03).

### NT-360

**A screen refused for its stored variance context: the advice to pin cannot work for records made before NT-323**

- **status:** done (2026-12-04). Was: in-progress (2026-12-04 00:42, D-080): `implementer` (Opus medium) on `nt-360` from ea73e156. Implemented
  (~165k tokens, ~37 min; head 5fd4b7d4, code a15cbf8b, local):
  - option (a): a record made before NT-323 is refused as unresumable, with "run it under a new name" and no pin
    advice; a record with `effective` keeps the pin advice;
  - a stored-screen test shows 0 of 16 keys come back with any pin;
  - the refusal names only D-073's six keys;
  - fail-first 3 failed; fast suite 3854 passed, with 2 load failures that pass alone; ruff clean.
  - Found, not done: a `FileExistsError` traceback logged by `test_two_runners_never_train_t0` (a possible race in
    the engine's spec write).
  - **QA** (`qa`, Opus medium, ~108k tokens, ~5 min by the harness; `D:/Разобрать/nt/nt_qa/nt360/`): the four criteria pass on their
    wording. But a spec that pins `VARIANCE_CONTEXT` (or all six keys) over a record made before NT-323 still passes the
    guard, trains all 16 trials again (rows 16 to 32) and writes a second record, silently. That is the defect in
    "why".
  - **Repair round 1 (the lead's reading of criterion 1: "cannot resume" must hold in code):** any record without
    `effective` in the directory refuses the run, whatever the spec pins. Tests fail first. Then a narrow re-QA.
  - **Repair round 1 done** (~16k more tokens, ~6 min; head 11ab998a): any record without `effective` refuses the run,
    whatever the spec pins. Both pinned specs are refused on a copy of the stored example_6h, with no trainer call
    and the directory unchanged. The new tests fail first (2 failed); 62 screen and CLI tests pass; ruff is clean.
  - **Re-QA PASS on 11ab998a** (the same `qa`, ~25k more tokens; `D:/Разобрать/nt/nt_qa/nt360/`):
    - both pinned specs and the no-pin spec are refused on a copy of the stored example_6h, with 0 trainer calls and the
      directory byte-identical;
    - new screens resume as before, with matching skips and the pin advice on a mismatch;
    - `run_screen` is the only writer of records and always writes `effective`;
    - 70 screen tests pass; ruff is clean.
  - **Merged** as 9ab6f9b3. The code equals the QA'd 11ab998a. The batch's suites on the merged tree (`D:/Разобрать/nt/nt_qa/night_1204/`): fast suite on 6f2635d5, 3960 passed; slow suite (D-059) on 03f3e033, 60 passed plus 30 census tests; ruff clean. **CI green on 03f3e033** (run 47208134644). **Done.**
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/experiments/screen.py` (`_check_recorded_variance_context`'s message), `docs/RUNBOOK.md`
  (the NT-345 bullet), tests
- **depends on:** NT-345 (merged)
- **why:** QA of NT-345 (`D:/Разобрать/nt/nt_qa/nt345/stored_keys_check.log`). For each of the six stored screens
  (example_6h, l1_A to l1_E), none of the stored trial keys comes back, whether only `VARIANCE_CONTEXT` is pinned or
  all six D-073 keys are. `config_identity` (`scenario.py:120-127`) hashes a field only when it differs from today's
  default, so a pin puts into the hash the keys that the old hashes left out. The refusal message and the RUNBOOK say
  that pinning resumes such a screen as recorded. Instead, the pinned spec passes the guard and retrains every trial
  under a second record in the same directory.
- **acceptance:**
  1. For a record without `effective` (made before NT-323), the refusal says the screen cannot resume and must run under
     a new name. A test checks this on a stored screen's copy.
     - Or: trial keys are compared on identities with `STORED_CONFIG_FILL` applied, and the six stored screens resume
       with their keys. A test shows the keys match.
  2. RUNBOOK's NT-345 bullet says the same.
  3. Fast suite and ruff.
  4. (added by the lead from NT-333's implementer report) The refusal text (`screen.py` about line 1361) lists every
     `STORED_CONFIG_FILL` key as "D-073 default changes", so after NT-333 it includes `MONITOR_THRESHOLDS: 'v1'`. It
     names only D-073's six keys, or says plainly which decision each key's old value comes from.
- **source:** QA of NT-345 (2026-12-03).

### NT-361

**Stale texts after D-073 and NT-322, and one stored scenario that no longer validates**

- **status:** todo (filed 2026-12-03 night by the lead, from NT-322's implementer report)
- **priority / type / role:** P3 / docs / implementer; QA: lead-verified (D-060)
- **area:** `src/neural_trade/core/config.py` (the `DIRECTION_SKIP_INIT` help text), `docs/guide/config-reference.md`
  (regenerated), `src/neural_trade/models/layers/direction_skip.py` (module docstring),
  `runs/experiments/acc_recheck_v1/cpu_recheck/binance-layout/binance_capacity_v1.yaml`
- **depends on:** NT-322 (merged)
- **why:**
  - The help text does not mention NT-322's rule (logistic needs the zero deep kernel).
  - The `direction_skip.py` docstring still says "Two switches, both off by default", which has been stale since D-073.
  - `binance_capacity_v1.yaml`'s `gru_small` variant no longer validates: the default `VARIANCE_CONTEXT` needs
    `gru_attention`. NT-323's rule says variants that relied on an old default pin it.
- **acceptance:** the help text and docstring are corrected; `config-reference.md` is regenerated and
  `tests/test_config_metadata.py` passes; the scenario's `gru_small` variant pins `VARIANCE_CONTEXT: false` and every
  cell of the scenario validates; fast suite and ruff.
- **source:** NT-322's implementer report (2026-12-03).

### NT-362

**Live panel polish from NT-342's QA (P3)**

- **status:** todo (filed 2026-12-03 night by the lead, from QA of NT-342)
- **priority / type / role:** P3 / polish / implementer; QA: lead-verified with the renders
- **area:** `src/neural_trade/visualization/live_training.py`, `src/neural_trade/notebook/session.py`, tests
- **depends on:** NT-342 (merged)
- **why:** QA of NT-342 (`D:/Разобрать/nt/nt_qa/nt342/`).
  1. In the gradient figure's panel (1,1), the "clip 20" label is crossed by the global-norm line on the funnel run
     (`qa_funnel_Gradients_and_LR.png`). This predates NT-342; `_label_place` is not applied to it.
  2. In `session.py` `on_train_batch_end`, when Keras gives no `params["steps"]`, any Stop counts as early. That errs on
     the safe side, but a Stop on the last batch is then mislabelled.
- **acceptance:** the clip label is placed clear of the lines (test as for the clipped-share label); without
  `params["steps"]`, the last batch is detected another way or the Stop is labelled "unknown"; a test for each.
- **source:** QA of NT-342 (2026-12-03).

### NT-363

**The preflight's census key includes the monitor's fields, which change no census result**

- **status:** todo (filed 2026-12-04 night by the lead, from NT-333's implementer report)
- **priority / type / role:** P3 / bug / implementer; QA: lead-verified (D-060)
- **area:** `src/neural_trade/training/preflight.py` (`census_key`, `_NO_KEY`), tests
- **depends on:** NT-326 (the same file)
- **why:** `census_key` hashes `MONITOR_THRESHOLDS` and `MONITOR_MODE`. Neither changes what the census measures. So the
  v1 pin in `monitor_v2_noprobe` became its own slow census case (30 cases against 29), and the cache misses for no
  reason.
- **acceptance:** both fields are in `_NO_KEY`. A test shows that two configs differing only in them share one census
  key, and that the slow census case list shrinks back. Fast suite and ruff.
- **source:** NT-333's implementer report (2026-12-04).

### NT-364

**The leaderboard's alarms column names the thresholds file that watched each cell**

- **status:** todo (filed 2026-12-04 night by the lead, from NT-333's implementer report)
- **priority / type / role:** P3 / feature / implementer
- **area:** the leaderboard (`experiments/leaderboard.py` or where the "training alarms" column is built), tests
- **depends on:** NT-333 (the `thresholds` field in `monitor.json`)
- **why:** after D-081, new cells are watched by v2, while stored cells were watched by v1. A resumed old scenario mixes
  both, and the column does not say which.
- **acceptance:** the column, or a note beside it, shows each cell's thresholds version (`v1`, `v2`, or none if no
  monitor ran). A table that mixes versions says so in its caption. A test on a mixed fixture.
- **source:** NT-333's implementer report (2026-12-04).

### NT-365

**The preflight census dies under host memory pressure, and with `PREFLIGHT: block` that kills the run**

- **status:** done (2026-12-05: `qa` PASS on 7028fdcb; merged df05b41b; the batch suites below; CI green on 64c3fb63,
  run 47464850950). Was: in-progress (2026-12-04 17:52; stopped at 18:50 for the machine-memory incident; resumed
  2026-12-05 about 05:40). **QA PASS** (`qa`, Opus medium, 170k tokens, 44 tool calls, about 9 minutes;
  `D:/Разобрать/nt/nt_qa/nt365/`) on 7028fdcb, every criterion by its own checks with real child processes (real exit
  codes, stderr and lock files): the two cells `nt354_gpu` blocked now classify as the machine; ordinary defects stay
  findings; a crash then a pass retries once and is cached; a persistent crash under `block` raises "the MACHINE, not
  the config" with `preflight.json` recording it; a real `no_effect` is still blocked; two real processes with one key
  run one census; no failed entry is served. Its findings: NT-399, NT-400, NT-401 (P2), NT-402 (P3). **Merged** as
  df05b41b. The batch suites on df05b41b (with NT-385): census tests 34 passed; fast 4211 passed, 1 skipped; slow 105
  passed and NT-337's recurring load flake, which passes alone; ruff clean. Done once CI on the pushed head is green. Was: **Implemented** (`implementer`, Opus medium; the resumed run 290k tokens, 9 tool calls, about 13 minutes;
  `nt-365` e75e7ce6, 6ac71302, 7028fdcb, pushed; evidence `runs/impl_logs/nt-365/`): a census or maths subprocess the
  machine kills (the exit codes, DLL and paging-file texts, `ResourceExhaustedError`, `_ArrayMemoryError`, any
  `MemoryError`, WinError 1455) is an `infrastructure_error`, retried once after 20 s; a persistent one stops a
  `block` run with "the MACHINE, not the config" and `preflight.json` records it; a real violation is still blocked;
  failed census entries are never cached or served; one census per key across processes, by a lock file (NT-381).
  Golden equal at zero tolerance; fast suite 4190 passed, 1 skipped; census configs 34 passed; stability 47; ruff clean.
  QA: `qa` (Opus medium) on 7028fdcb, running. Found, for QA to rank: blocked screen rows stay cached on resume; a
  waiter has no total wait limit; a memory crash without a known signature stays a finding. Was: the implementation is committed as e75e7ce6, 2 files
  in progress): `implementer` (Opus medium) on `nt-365` from 82926fbc, batched with
  NT-381 (the same failure class). Filed 2026-12-04 night by the lead, from NT-354's GPU run and tonight's suites.
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/training/preflight.py` (the census subprocesses and how their errors are classified),
  tests
- **depends on:** NT-326 (the same file)
- **why:** under memory pressure, the census subprocess fails in two ways (RUNBOOK "Traps on this machine", the first
  bullet). One is "DLL load failed ... paging file too small"; the other is `ResourceExhaustedError` on some knobs.
  Under `PREFLIGHT: block`, either one blocks the run as if the config were wrong. Two of NT-354's GPU cells were
  blocked this way (`runs/experiments/nt354_gpu/REPORT.md`), and tonight's census tests failed the same way.
- **acceptance:**
  1. An infrastructure error in a census subprocess is classified apart from a finding, and retried once with a short
     wait. These are a DLL load failure, an exit code 3221225477 or 3221225725, or `ResourceExhaustedError` /
     `_ArrayMemoryError`.
  2. If the error persists, the run stops with a message saying it is the machine, not the config, and `preflight.json`
     records it as such.
  3. Tests with each failure planted. A real violation is still blocked.
- **source:** NT-354's GPU run (2026-12-04).

### NT-366

**MONITOR_THRESHOLDS follow-ups from NT-333's QA (P3)**

- **status:** todo (filed 2026-12-04 night by the lead, from qa-deep on NT-333's implementer part)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/experiments/scenario.py` (`_IDENTITY_EXCLUDED`), `src/neural_trade/core/config.py`
  (`_validate_monitor_thresholds`), `src/neural_trade/telemetry/run_view.py`, tests
- **depends on:** NT-333 (merged)
- **why:** qa-deep on 0ec90896 (`D:/Разобрать/nt/nt_qa/nt333b/`).
  1. The identity exclusion is wider than its reason. A path value is excluded too, even a custom file with different
     hard alarms, so a cell's done or failed status can carry across arms whose hard alarms differ.
  2. A stored config whose `MONITOR_THRESHOLDS` is a path that no longer exists cannot be loaded. `from_stored_yaml`
     raises, and `config_hash_of_dir` returns None. This breaks the run context, the run report and the lab after a
     checkout move. No stored run uses a path yet.
  3. For a run whose `monitor.json` records `thresholds_file` null, the panel says "not recorded" but draws v1's
     thresholds.
- **acceptance:** only the frozen versions whose hard alarms equal v1's leave the identity, and a path stays in it (a
  test); a stored config with a missing path loads with a warning and the path kept as text (a test); the panel draws
  no threshold lines when the file is not recorded, or labels them as v1's assumed values (a test).
- **source:** qa-deep on NT-333 (2026-12-04).

### NT-367

**The rescore, the run report and the notebooks read stored predictions without the alignment and leak checks**

- **status:** done (2026-12-04). Was: in-progress (2026-12-04 01:52, D-080): `implementer` (Opus medium) on `nt-367` from e5dc2db5. Filed 2026-12-04 night by the lead, from QA of NT-310.
  - **Implemented** (~242k tokens, ~155 min; head 0dd86768, local):
    - the rescore, the run report and notebook 09 rebuild the run's blocks (cached per data file and fold) and run the
      anchor check and the future guard;
    - planted shifted or leaked files are refused, naming the run, with no leaderboard written (19 tests; 16 fail on
      the base);
    - three scenarios rescore with identical outputs; the check costs about 4-5 s per cell under load;
    - fast suite 3974 passed, with notebook 09 unexecuted as expected; ruff clean.
    - Trade-off: these readers now need the run's data file.
    - Found, not done: the desk lab reader and `scripts/presentation/extract*.py` still read without checks.
  - **QA PASS** (`qa`, Opus medium, ~142k tokens, ~13 min; `D:/Разобрать/nt/nt_qa/nt367/`):
    - QA planted six defects on a real stored cell, into cal and oos: early stamps, late content without stamps, y one
      bar late, a gross leak, delta equal to the move, and a 40% partial leak. All are refused by both readers, naming
      the run, and no rescore folder is written.
    - The rescore before and after is byte-identical.
    - The cache can go stale only on a deliberate same-size rewrite that restores the mtime.
  - **The lead's decision on the trade-off (QA's recommendation):** a reader without the run's data file fails hard. A
    warning would be the same silence the item fixes. An explicit opt-in that marks its output is a later option.
  - **Merged** as d87f1cc5. Notebook 09 was executed (81 s), `check.py` passed, and the direction view was looked at.
    The batch's suites on 5d45614d: fast 4036 passed, slow 64 passed plus 30 census tests, ruff clean (`D:/Разобрать/nt/nt_qa/night_1204/`). **CI green on 5d45614d** (run 47237805130). **Done.**
- **priority / type / role:** P2 / bug / implementer
- **area:** `src/neural_trade/experiments/rescore.py` (about 266-267), `src/neural_trade/notebook/run_report.py`
  (about 51-52), `scripts/notebooks/build.py` (about 832), tests
- **depends on:** NT-310 (merged)
- **why:** NT-310's stored-anchor check runs only when the caller passes `arrays=`, and no production reader does. So
  the rescore leaderboard never checks stored anchors and never runs the future-information guard. A leaked stored
  P(up) would inflate a rescored Sharpe silently.
- **acceptance:** each reader rebuilds the block (`split_arrays`) and runs the anchor check and the future guard. A
  stored cell made before the stamps is handled by the content match. A test plants a shifted and a leaked stored file
  for each reader and expects the refusal. The rescore of stored scenarios is unchanged (a sample before and after).
  Fast suite and ruff. If the notebooks' cells change, they are rebuilt through `build.py`.
- **source:** QA of NT-310 (2026-12-04).

### NT-368

**The future-information guard catches only gross leaks; the alignment message hides the differing field (P3)**

- **status:** todo (filed 2026-12-04 night by the lead, from QA of NT-310)
- **priority / type / role:** P3 / feature / implementer-maths (a statistics bound, D-077)
- **area:** `src/neural_trade/evaluation/frame.py` (`FUTURE_INFO_AUC_MARGIN`, `check_block_alignment`), tests
- **depends on:** NT-310 (merged)
- **why:** QA of NT-310.
  - A P(up) built from one future bar scored AUC 0.63 / 0.61 / 0.59 and passed. The guard is inert at n_eff ≤ 33,
    for example on screen-layout blocks at h2.
  - Honest stored runs reach at most |AUC − 0.5| = 0.070, so a margin near 0.15 still clears them twice over.
  - When the mismatch is in y, the alignment message prints only the last close ("95291.4 against 95291.4").
- **acceptance:**
  1. The margin is chosen from the stored scan with its stated headroom, and a one-future-bar canary is caught or the
     limit is stated.
  2. The short-block case is handled or documented.
  3. The message names the differing field.
  4. Tests for each.
- **source:** QA of NT-310 (2026-12-04).

### NT-369

**The indicator layer turns 1e-6 input noise into jumps of about 100 on two channels**

- **status:** in-progress (2026-12-04 18:05; stopped at 18:50 for the machine-memory incident; resumed 2026-12-05
  05:30): `implementer-maths` (Opus max) on `nt-369` from 172602de. Filed 2026-12-04 night by the lead, from qa-deep on
  NT-107.
  - **Implemented, criteria 1 and 2** (`implementer-maths`, Opus max; the resumed run 590k tokens, 52 tool calls, about
    15 minutes; `nt-369` dbbb347a..ffa7eb4d, pushed by the lead; evidence `runs/impl_logs/nt-369/`):
    - the channels: 15 is `rsi[0].rsi` (period 9), 71 is `cci[2].cci` (period 40); also RSI 16-17, CCI 69-70 and the
      ADX lines 62/65/68. Not Williams %R or the Stochastic, as this entry guessed;
    - the cause: each divides one move statistic by another of the same size (RSI G/(G+L), CCI (tp-m)/(0.015 md), ADX
      DX); on a flat stretch both are exactly 0, and the only guard was an absolute 1e-8 in scaler units, 1/9000 to
      1/4000 of a $0.01 tick. Every window's EWMA states start at 0, so a window whose first bars do not move sits in
      that state. 1.9% of the bundled file's one-bar close moves are exactly 0;
    - the switch `INDICATOR_RATIO_FLOOR` (default 0, today's ops exactly; range [0, 0.01]) adds relu(F - statistic) to
      each such denominator (RSI, CCI, ADX/DMI, Stochastic, Williams %R). Recommended F = 1e-4 (1.1-2.6 ticks, the
      floor Bollinger's std always had); the stated bound is 4 points under 1e-6 noise, measured at most 3.61 on
      planted flat stretches (up to 147 without);
    - on 3000 reference windows: RSI 98.4 -> 0.63, CCI 23.6 -> 1.1, ADX 47.8 -> 0.12; P(up) with the trunk norm fitted
      0.031 -> 0.00025 (0.074 -> 0.00043 with `window_sigma`); qa-deep's price rescale 0.020 -> 0.0026;
    - 15 new tests; targeted 802 passed at `-n 2`; ruff clean; layer CPU time ratio 1.03 with the floor on.
  - **Not run:** criterion 3's golden runs (default, and floor-on with its diff: the floor binds in 438 of 2160
    training windows of the golden fold) and tier 2 (fast suite, `test_preflight_configs.py`, `-m stability`). The
    commit charge stayed above the 45 GB gate. The implementer resumes for them after the lead's integration suite,
    with the one-line fix of `visualization/discovered_indicators.py` (its own FamilyContext ignores the floor), which
    the lead adds to criterion 2's plumbing.
  - Found, not done: NT-392 (P2, the zero-started EWMAs), NT-393, NT-394 (P3); the A/B is NT-395.
  - **Round 2** (the resumed run about 670k tokens, 50 tool calls, about 11 minutes; a878e1a8 and 80878f74, pushed by
    the lead): the discovered-indicators view honours the floor in the raw window's price units. The floor is in the
    model input's units; `input_price_unit` converts it, or the figure's subtitle says it was not drawn.
    `tests/test_indicator_ratio_floor.py` now has 17 tests; with the view's tests, 59 passed. The golden runs and tier 2
    waited on the gate again (47 GB while NT-365's QA ran census tests). Resumed once more to wait for the gate, up to
    120 minutes, and run them. Found: NT-403 (P2, the view's ADX, DMI, MFI and OBV units).
  - **Round 3, every criterion claimed** (the resumed run about 710k tokens in all, 75 tool calls; `nt-369` 9797955a and
    773ed737, pushed; `src/` unchanged since 80878f74):
    - criterion 3: golden verify of the default on 80878f74, 466 of 466 arrays equal at zero tolerance; the floor-on
      record differs in 275 arrays and matches in 191 (`golden_diff.log`). The one cause: the floor changes the
      features of 438 of 2160 training windows, 51 of 360 calibration, 2 of 360 validation and 8 of 360 test windows
      of the golden fold. `split/*` are unchanged; the calibration lambdas move by at most 0.42%; every period logit
      moves (at most 1.41 bars); h1's interval width moves +0.07% with its coverage unchanged;
    - tier 2 on 9797955a, each heavy step behind the gate: fast suite 4165 passed, 1 skipped; census tests 34 passed;
      `-m stability` 48 passed; ruff clean; no memory-signature failure.
  - **QA FAIL, round 1** (`qa-deep`, Opus high, 256k tokens, about 21 minutes; `D:/Разобрать/nt/nt_qa/nt369/`) on
    773ed737, on one number of criterion 2:
    - the stated bound "4 points under 1e-6 noise" is not a bound. With the implementer's own plants and only the noise
      seed changed (200 seeds), the largest response exceeds 4 on 22%, 12.5% and 2% of seeds (max 4.72); QA's own
      plants reach 6.38 (Williams %R). The Lipschitz form holds: under noise bounded at ±1e-6 every family stays at or
      below 1.97 points;
    - everything else passes on QA's own evidence: criterion 1 (the columns found independently, the numbers
      reproduced exactly), the floor's maths below and above F, bit-identity, the 14-family claim, the view's units for
      both normalisers, criterion 3 (golden equal at rtol 0; the floor-on record reproduced bit for bit);
    - P3 notes, folded into the repair: RUNBOOK ~424 on the branch is stale; "flat value bit for bit" holds only at
      input level 0 (%K and %R read 50 ± 0.12-0.24 at other levels); with the floor on, %K and %R respond more to noise
      than the old relative snap (0.0125 -> 1.25 on reference windows).
  - **Repair round 1** (2026-12-05 about 08:35, the same agent, about 6k more tokens on top of its context, 41 tool
    calls in all; `nt-369` 264025e1 and 02f61ea2): the bound restated in its Lipschitz form for noise bounded by
    |ε| ≤ ε0 (2 points on a flat stretch, at most 4 near the floor's edge, 1.33 for CCI; no fixed bound under Gaussian
    noise, stated); a bound test of uniform noise, 200 draws per window; flat values stated by input level; the
    regression documented; the RUNBOOK line fixed; `src` changes are docstrings only.
  - **Re-QA PASS** (`qa-deep`, 298k tokens, about 9 minutes): the two changed src files' syntax trees, docstrings
    removed, are equal at 773ed737 and 02f61ea2; the restated bounds hold on both plant sets under uniform and corner
    noise (at most 2.29 against 4; RSI at most 1.11 against 2); the flat-stretch bound is tight, an adversarial
    pattern gives exactly 2.000; the test holds under 10 other seeds. Two wording notes: NT-406 (P3).
  - **Merged** as 27121459 (`TESTING_DOCUMENTATION.md` regenerated, 4361 tests). The merge batch's suites on
    27121459 passed: census 34, fast 4252 passed and 1 skipped, slow 106 (NT-337's flake did not recur),
    `-m stability` 49, ruff clean. **CI green on 4d604034** (run 47481572602): **done.** The A/B is NT-395.
- **priority / type / role:** P2 / bug / implementer-maths (indicator maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/models/layers/learnable_indicators.py`, `src/neural_trade/indicators/families.py`, tests
- **depends on:** -
- **why:** qa-deep on NT-107 (`D:/Разобрать/nt/nt_qa/nt107/qa_sensitivity.json`). On the default config at random
  initialisation, 1e-6 noise on the inputs moves channels 15 and 71 of `learnable_indicators` by about 100, and P(up)
  by up to 0.053 (0.089 with `window_sigma`). Scaling every price by 3 or 0.37 moves P(up) by up to 0.10 through float32
  rounding. A likely cause is a range ratio whose denominator is near 0 on flat stretches (for example Williams %R or
  Stochastic over a flat window).
- **acceptance:**
  1. Name the two channels' families and the cause.
  2. A floor or a smooth form keeps each channel's response to 1e-6 noise below a stated bound. A test plants a flat
     stretch.
  3. The default's numbers change only where the guard binds: golden, or a stated diff with its reason, and the A/B
     rule if a default number moves (D-025).
- **source:** qa-deep on NT-107 (2026-12-04).

### NT-370

**Monitor v2's false-alarm rate out of sample: `p_up_collapsed` on the reference layout, and the k = 0 rule on held-out cells**

- **status:** done (2026-12-04; qa-deep PASS on 268e4304; merged 92f584a8; D-083). Was: in-progress (2026-12-04
  11:55): `experimenter-maths` (Opus max) on `nt-370-exp` from 3980a2f4, study
  folder `runs/experiments/monitor_oos_v1/` (the SPEC first, committed alone). Filed 2026-12-04 night by the lead,
  from qa-deep on NT-357.
  - **Ran** (`experimenter-maths`, Opus max, 603k tokens, 154 tool calls, about 3.9 hours; `nt-370-exp` ab589a03,
    pushed): the SPEC e493d6db first and alone; `configs/monitor_thresholds_v4.yaml` frozen alone (f5d8053f, sha256
    e142fbc1...); 21 healthy held-out cells (15 Binance timed, 6 reference) and 3 runs lost to the memory limit,
    re-run once; GPU 2.81 h of the 3.0 h cap. Its findings, not yet QA'd:
    - the rule for k at small n is R_W, by fold window: k = floor(0.05 (W + 1)) - 1;
    - Binance timed: every detector fires on 0 of 15 held-out cells under v2, v3 and v4;
    - reference: v3's (and v4's) `gap_growth` fires on 4 of 6 and `val_far_below_baseline` on 2 of 6, every alarm
      in the patience epochs; v2 fires once;
    - `p_up_collapsed`'s six v2 fires are pre-D-073 networks and true detections; 0 fires out of sample;
    - its recommendation: keep v2 as the trainer's default.
  - REPORT.md: the harness refuses subagents' report files by design ("Subagents should return findings as text,
    not write report files"; the experimenter's retry got the same text). The lead writes it from the returned
    text, labelled, on `nt-370-exp`; `experimenter.md` now says to return the text. QA (`qa-deep`) follows.
  - Follow-ups: NT-382 (P2, the patience epochs), NT-383 (P3, R_W in the calibration script); NT-356's file
    becomes v5.
  - **QA PASS** on criteria 1-3 (`qa-deep`, Opus high, 240k tokens, 57 tool calls, about 27 minutes;
    `D:/Разобрать/nt/nt_qa/nt370/`), every number recomputed with QA's own code:
    - the SPEC came alone before the first held-out launch (12:08 against 12:14), v4 alone before it, and nothing
      changed after a held-out value was read;
    - R_W's bound derived independently: it holds whatever the within-window correlation, given exchangeable
      windows;
    - the replay under v2, v3 and v4 matches the table and the live `alarms.jsonl` on 24 of 24 runs; the binomial
      p-values and intervals reproduce; v4's calibration reproduces from the 42 cells;
    - two P3 wording points, now an erratum in the REPORT; the two new census cases are slow-marked.
  - **Merged** as 92f584a8 (the study, v4, the six held-out scenario files, the cells' light files). The lead's
    decision: D-083, keep v2.
- **priority / type / role:** P2 / bug / experimenter-maths (thresholds from run statistics, D-077)
- **area:** a new frozen thresholds file if values change (D-064), `scripts/calibrate_monitor.py`, the study folder
- **depends on:** NT-357 (the layouts)
- **why:** qa-deep on NT-357 (`D:/Разобрать/nt/nt_qa/nt357/`).
  1. Under the default v2, `p_up_collapsed` fires on 6 of 44 healthy reference runs (13.6% against the 5% rule; minima
     0.0144-0.0190 against 0.02). All six are old-code runs from NT-336's bisection. NT-333's REPORT had noted it.
  2. On the 24 held-out funnel cells, v2's binance_timed `gap_growth` and `val_far_below_baseline` each fire on 2
     (limit 1). The worst-of-18 rule (k = 0) exceeds its stated rate out of sample.
- **acceptance:**
  1. A SPEC before any change states the rule for k at small n, for example more cells or a smoothed order statistic.
  2. Each detector's out-of-sample rate is within the stated budget on cells no calibration used, or the budget is
     restated with its interval.
  3. Any new file is frozen alone; v1-v3 stay.
- **source:** qa-deep on NT-357 (2026-12-04).

### NT-371

**Checked readers: name the run when the data file is missing; the remaining unchecked readers (P3)**

- **status:** todo (filed 2026-12-04 night by the lead, from QA of NT-367)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/experiments/rescore.py` (about 273-278), `src/neural_trade/cli.py` (about 301),
  `src/neural_trade/experiments/scorer.py` (`rebuilt_blocks`), `src/neural_trade/desk/lab/figures.py` (about 105),
  `scripts/presentation/extract.py`, `extract_candidate.py`, tests
- **depends on:** NT-367 (merged)
- **why:** QA of NT-367.
  1. Without the data file, the rescore raises a bare FileNotFoundError that does not name the run, and `scenario
     rescore` ends in a traceback.
  2. The cache key (path, size, mtime) misses a same-size rewrite that restores the mtime. This is contrived.
  3. The desk lab and the presentation extractors still read stored predictions with an unchecked `load_block`.
- **acceptance:**
  1. A missing data file raises `RescoreError` or `ScoringError` naming the run and saying the check needs the file.
  2. The cache keys on a content hash, or the limit is documented.
  3. The remaining readers use the checked path, or say plainly that they do not, with the desk tests' fixtures
     adjusted.
  4. Tests.
- **source:** QA of NT-367 (2026-12-04).

### NT-372

**LR range test: three boundary tests, a non-numeric edge, the median's definition (P3)**

- **status:** todo (filed 2026-12-04 by the lead, from qa-deep on NT-329)
- **priority / type / role:** P3 / test / implementer-maths (D-077)
- **area:** `tests/test_lr_range.py`, `src/neural_trade/training/preflight.py` (`check_lr_band`),
  `src/neural_trade/experiments/lr_range.py` (`_median`)
- **depends on:** NT-329 (merged)
- **why:** qa-deep on NT-329.
  1. No test pins the k = 2 `diverged_at_start` boundary, the first-index tie-break, or the exactly-half rule at an
     even test count. Mutations of these survive.
  2. A measured band file with a non-numeric edge would raise `ValueError` inside `gate`, against "never blocking".
  3. `_median` takes the geometric mean of the two middle values at an even count. The SPEC says only "median".
- **acceptance:** a test for each boundary; `check_lr_band` turns an unreadable edge into a warning (a test); the
  median rule is stated in a SPEC note or changed to match the SPEC. The SPEC is a new version if a rule changes, before
  any real run reads it.
- **source:** qa-deep on NT-329 (2026-12-04).

### NT-373

**With the probe on, gru_attention's training leaves the probe-off trajectory after the first probed step**

- **status:** done (2026-12-04; qa-deep PASS on 0920634c; merged e2aea749 with the lead's ea88faff; CI 47338194775
  green on 82926fbc). Was: in-progress (2026-12-04 14:27): `implementer-maths` (Opus max) on `nt-373` from the
  lead's local
  c4808b5a, which includes NT-355. Filed 2026-12-04 by the lead, from qa-deep on NT-354; older than NT-354.
  - **Implemented** (`implementer-maths`, Opus max, 620k tokens, 213 tool calls, about 106 minutes; `nt-373`
    0920634c, pushed; evidence `runs/impl_logs/nt-373/`):
    - **the cause:** Grappler's arithmetic rewrite. qa-deep's NT-354 script left it at TF's default (on); the trainer
      turns it off for multi-series inputs, the default network's included. With it off, probe off, a probe that
      never fires and PROBE_EVERY 2 are bit-identical over 5 graph-mode gru_attention steps (162 variables, every
      Adam slot). With it on, one extra forward pass compiled into the step changes how the rewrite rounds the
      step's sums (the never-firing probe drifts too), and two probe-off builds already differ by 1 ULP;
    - the amplifier: the attention key biases, zero gradient in exact arithmetic, driven by Adam (NT-384);
    - no probe code changed: the docstring now states what holds; the harness's failed mode records per cell
      whether the probe re-run trained the first run's numbers bit for bit (`same_training`);
    - a new slow test trains probe off against PROBE_EVERY 1 and 2 bit for bit; its teeth shown by mutations;
    - golden 466/466 equal at zero tolerance; fast suite 4123 passed; `-m stability` 47 passed; ruff clean.
  - Findings: NT-384 (P3), NT-385 (P2), evidence on NT-337, the clause for NT-356's SPEC, and the stale `--probe`
    help in `cli.py`.
  - **QA PASS** on criteria 1-2 (`qa-deep`, Opus high, 222k tokens, 93 tool calls, about 38 minutes;
    `D:/Разобрать/nt/nt_qa/nt373/`):
    - with the trainer's rewrite setting, probe off, on and never-firing are bit-identical over 5 steps, across two
      PYTHONHASHSEEDs, with `DETERMINISTIC_GRU` on, and with masked steps under the probe;
    - with the rewrite on, the drift reproduces; on a close-only input rebuilds are bit-identical while the probe's
      presence alone moves the trajectory from step 2 (a systematic shift);
    - QA's own mutation (the probe advancing an optimizer's iteration counter) fails the new test; every training
      path sets the rewrite per config; old harness verdict files load; golden equal; fast suite 4123 passed.
  - **Merged** as e2aea749, with the lead's follow-ups ea88faff: the `--probe` help and the close-only wording in the
    docstring and RUNBOOK. Merge batch with NT-338 (above in NT-338): all suites green. Done when CI is green.
  - QA's other findings: the NT-356 clause's gap (added there), `same_training`'s exactness (on NT-337).
- **priority / type / role:** P2 / bug / implementer-maths (the training step, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (`_run_gradient_probe`), the stability harness's "failed" mode,
  tests
- **depends on:** NT-354
- **why:** qa-deep on NT-354 round 1 (`D:/Разобрать/nt/nt_qa/nt354r1/probe_drift_new.txt`).
  - In graph mode, same process, seed and batches, PROBE_EVERY 2: after step 3, 42 of 162 variables differ from
    probe-off, max relative 0.083 on `multi_head_attention_1/key/bias`; 89 differ after step 4. `contrib_crps` moves by
    1 ULP.
  - The base e3c679a5 behaves the same, so NT-354 did not cause it.
  - No variable differs at step 2. The likely amplifier is the attention key bias: its gradient is zero in theory, so
    Adam turns rounding noise into LR-sized steps. The cause is not established.
  - The probe's docstring says probe on and off reach the same weights, which is false for gru_attention.
  - NT-332's test covers linear_indicators, and the gru_attention test runs eagerly, so neither catches it.
  - It matters wherever a probe-on run stands in for a probe-off run: the stability harness's "failed" mode, which
    re-runs a failing cell with the probe and blames from that re-run, and NT-356's calibration.
- **acceptance:**
  1. A graph-mode gru_attention test of probe on against probe off over 5 steps.
  2. The cause is found and the probe made neutral, bitwise, or within a stated bound. Otherwise the docstring, the
     harness's blame rule and NT-356's SPEC say that probe-on runs are their own population.
- **source:** qa-deep on NT-354 (2026-12-04).

### NT-374

**CI's unit job runs close to its 60-minute limit: one push was cancelled by the timeout**

- **status:** in-progress (2026-12-04, the lead): the stopgap is in. The lead raised the unit job's `timeout-minutes`
  from 60 to 90 (a one-line edit of `.github/workflows/ci.yml`). The fix the criteria ask for is open, for the
  implementer slot. `implementer` (Opus medium) on `nt-374` from ef81d2c0 since 2026-12-04 10:12; CI on ef81d2c0, under
  the stopgap: green (run 47271438939), the unit job 47.3 minutes.
  - **Implemented** (`implementer`, Opus medium, 239k tokens, 110 tool calls, about 61 minutes; `nt-374` 07633c6b,
    pushed; evidence `runs/impl_logs/nt-374/`):
    - five shards in a matrix, split greedily by measured seconds per test file; a `coverage` job combines them;
      `cli-smoke` is its own job; timeouts 45, 15 and 30; the actions on their Node-24 majors; `coverage[toml]==7.13.5`
      pinned;
    - locally: 4119 tests, each in exactly one shard; the combined coverage, 92.455%, equals the unsharded run's; the
      annotation step prints its `::error` line for a failing test; no test moved to `slow`;
    - an estimate, not a measurement: each shard's tests take 8-19 minutes on CI, the whole run at most about 26.
  - **The lead's decisions:**
    - 67b777bb, outside the brief, is accepted. It seeds `test_direction_deep_zero_init` before its first random op
      (the test failed when run alone) and changes no assertion.
    - `remediation/plan` has no branch protection and no required checks (public API), so the new job names need no
      settings change.
  - **QA PASS** (`qa`, Opus medium, 134k tokens, about 6 minutes; `D:/Разобрать/nt/nt_qa/nt374/`) on every
    criterion that can be checked before the merge:
    - the workflow's own selection step, run twice, is deterministic; the five shards collect 782 + 738 + 636 + 1408
      + 555 = 4119 tests, the unsharded command's 4119, none missing or doubled; a new test file lands in exactly one
      shard;
    - coverage 92.455% both ways; the job's own combine loop and gate exit 1 on a failing gate; `fail-fast: false`;
      the annotation step prints its `::error` line for a failing test; the action tags exist and run on node24;
    - the seeding fix: the test fails alone at ef81d2c0 and passes at 07633c6b; no assertion changed.
  - **Merged** as a569726a. The code equals the QA'd 07633c6b, so the lead ran no suite (D-060).
  - **Left:** criterion 1, five pushes at most 30 minutes each (run ids here), and criterion 3's live annotation. That
    needs a pull request, because this machine has no GitHub auth, or the first red shard.
    - Push 1 of 5: run 47280505050 on 6b69b05c, green. The stage took 15.7 minutes; the shards 7.8, 5.4, 13.8, 12.3 and
      15.0, the coverage job 0.7, cli-smoke 3.6. The shards are uneven; NT-375's refresh can rebalance them.
    - Push 2 of 5: run 47292462364 on 16a71769, green. The stage took 14.3 minutes; the shards 8.1, 10.1, 13.3, 13.6
      and 10.5.
    - Push 3 of 5: run 47300518886 on d6389b6c, green. The stage took 17.3 minutes; the shards 6.3, 7.5, 16.6, 11.2
      and 8.6.
    - Push 4 of 5: run 47318098901 on abb74e01, green. The stage took 14.4 minutes; the shards 8.6, 8.0, 12.0, 13.8
      and 10.5.
    - Push 5 of 5: run 47322866675 on aff1649f, green. The stage took 10.7 minutes; the shards 8.6, 8.1, 8.1, 10.1
      and 9.1. **Criterion 1 is met:** 15.7, 14.3, 17.3, 14.4 and 10.7 minutes on five consecutive pushes, against
      31-57 for the single job before.
    - **Still open:** criterion 3's live annotation on GitHub. QA ran the workflow's own step locally and it printed the
      `::error` line; the live view needs a pull request (no GitHub auth on this machine) or the first red shard. The
      item stays in progress until then.
  - QA's findings: NT-375 (P3: the refresh tool and the data-file count) and NT-376 (P2: tests that use TF random
    ops before any seed).
- **priority / type / role:** P1 / infra / implementer; QA: `qa` (P1)
- **area:** `.github/workflows/ci.yml`, `requirements-ci.txt` (a sharding plugin, if used), the slowest fast-suite
  tests (moved to `slow` or shrunk), RUNBOOK "CI"
- **why:**
  - CI run 47262900039 on ae0a671e (2026-12-04) was cancelled: "The job has exceeded the maximum execution time of
    1h0m0s". No test failed; the job has no failure annotation. The code equals 8aa28df9's, green in run 47257707932.
  - The unit job's wall time on the five green runs before it: 56.8, 45.6, 52.4, 31.2 and 39.1 minutes (af6a22ce,
    03f3e033, 5d45614d, e874e82e, 8aa28df9); its test step took 28-52 minutes. The fast suite has 4111 tests and grows
    with every night.
  - Locally the fast suite takes about 8.5 minutes at `-n 8`. CI runs `-n auto` with coverage on a hosted runner.
  - Also: the actions target Node.js 20, which GitHub now forces onto Node.js 24 (a warning on every run).
- **acceptance:**
  1. The unit job's wall time is at most 30 minutes on 5 consecutive pushes to `remediation/plan` (run ids in this
     entry), by sharding (a matrix with the coverage combined) or by moving or shrinking the slowest tests, or both.
     The `--durations` list before and after is committed.
  2. Nothing leaves CI unannounced: each test moved to `slow` is listed with its CI duration, and the nightly runs it.
  3. The coverage gate and the failed-test annotations (NT-001) work as before. A deliberately failing test on a
     branch shows its annotation, and the coverage equals an unsharded run's within 0.1 point.
  4. `timeout-minutes` goes back to at most 45 once criterion 1 holds.
  5. RUNBOOK "CI" states the job layout and how to read a run.
- **source:** the lead, from CI run 47262900039 (2026-12-04).

### NT-375

**The shard table's refresh tool lives in a run folder and does not write the workflow's format; the coverage job does not count its data files**

- **status:** todo (filed 2026-12-04 by the lead, from QA of NT-374; lead-verified when done, D-060)
- **priority / type / role:** P3 / polish / implementer
- **area:** `runs/impl_logs/nt-374/shard_plan.py` (copied to `scripts/`), `.github/workflows/ci.yml` (the `coverage` job),
  `docs/RUNBOOK.md` "CI", a test
- **why:** QA of NT-374 (`D:/Разобрать/nt/nt_qa/nt374/`):
  - RUNBOOK "CI" points its refresh tool at `runs/impl_logs/nt-374/shard_plan.py`, a run-evidence path;
  - `shard_plan.py weights` prints one entry per line and includes files under 10 s, while the workflow's table holds two
    per line and leaves those out, so a refresh needs hand editing that RUNBOOK does not describe;
  - the `coverage` job does not check that exactly five data files arrived (`needs: unit` and `if-no-files-found: error`
    make a gap unlikely).
- **acceptance:**
  1. The tool lives in `scripts/`, and RUNBOOK points there; the evidence copy stays where it is.
  2. The tool writes the table exactly as `ci.yml` holds it, or rewrites it in place; a test shows that a refresh
     reproduces the current table.
  3. The `coverage` job fails when the number of data files differs from the shard count.
- **source:** QA of NT-374 (2026-12-04).

### NT-376

**Some tests use TF random ops before any seed and pass only after another test has seeded their worker**

- **status:** todo (filed 2026-12-04 by the lead, from NT-374)
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** the test files with such calls; possibly `tests/conftest.py`
- **why:**
  - NT-374's sharding exposed one. `test_direction_deep_zero_init_starts_the_head_at_the_skip_logit_and_defaults_on`
    called `tf.random.normal` before any seed. Under `TF_DETERMINISTIC_OPS=1` (set by `import neural_trade`), an
    unseeded random op raises "Random ops require a seed to be set when determinism is enabled". The test passed in the
    full suite only because an earlier test on the same worker had set a seed. 67b777bb fixed that one.
  - The five shards change the order of tests on CI's workers, so others may surface as a red shard with that message.
    Such a failure is this defect, not the sharding.
- **acceptance:**
  1. A scan lists every fast-suite test that fails with that message when it runs first in a fresh process (for
     example each test file alone), with the command and its log committed.
  2. Each listed test seeds before its first random op, with no assertion changed; or one autouse fixture seeds TF at
     the start of every test, if the full fast suite shows that this changes no expected value.
  3. The scan, run again, lists none.
- **source:** QA of NT-374 (2026-12-04).

### NT-377

**The finite-gradient guard runs one IsFinite and one All per gradient each step; one check over all gradients gives the same answer**

- **status:** todo (filed 2026-12-04 by the lead, from the NT-355 implementer's report)
- **priority / type / role:** P2 / performance / implementer-maths (the training step, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (the finite-gradient guard in `_guard_and_clip`), tests
- **depends on:** NT-355 (the same code; it merges first). The timing (3) needs a quiet machine and question G.
- **why:** the NT-355 implementer (`runs/impl_logs/nt-355/`, `ops_compare.txt`). The guard runs 162 IsFinite, 163 All,
  a Pack and a LogicalAnd per training step. One IsFinite and one All over all the gradients gives the same boolean,
  about 320 fewer kernel ops per step (counted, not timed). Deriving the answer from the gradient norms instead is not
  exact: a sum of squares can overflow while every element is finite. This guard is Phase A code, not nt-037's, so it
  is not part of NT-336's 4.7%. A single concatenation copies every gradient once per step, so fewer launches may not
  mean less time: only the timing can say.
- **acceptance:**
  1. Numbers unchanged: `scripts/golden_run.py verify tests/fixtures/golden_nt312.npz --setup wide --atol 0 --rtol 0`
     passes, and the guard's boolean equals the old one on gradients with an injected NaN or Inf in each group and on
     finite gradients whose sum of squares overflows.
  2. Fewer ops: the traced `train_step` op count, base against the fix, at the reference config.
  3. D-018, on a quiet machine with NT-355's timing: not slower, with the gain and its noise stated.
- **source:** the NT-355 implementer (2026-12-04).

### NT-378

**A sweep trial's preflight still takes about 37 seconds: the maths check runs for every configuration**

- **status:** todo (filed 2026-12-04 by the lead, from the NT-338 implementer)
- **priority / type / role:** P2 / performance / implementer-maths (the preflight's maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/preflight_maths.py`, `preflight.py` (the cache), the sweep runner, tests
- **depends on:** NT-338 (it merges first). Question K decides the share check's level, not this cost.
- **why:** NT-338's `runs/impl_logs/nt-338/sweep_cost.log`. After NT-338 the knob census is shared across continuous
  values (0.01 s per trial after the first), but each trial still runs NT-326's maths subprocess: 37.4-37.8 s at about
  10% CPU. A quick sweep has about 5 minutes in total (D-023), so the preflight takes a large share of each trial. The
  maths depend on continuous values (the loss weights move the shares, the LR moves the one-batch overfit), so they
  cannot be shared as the census is. Also (re-QA of NT-338): under `PREFLIGHT: warn`, a sweep whose trials all carry
  a finding shares nothing, so every trial pays a cold census of about 21 s.
- **acceptance:**
  1. A design note in this entry chooses one of these and says what a skipped check can no longer catch:
     - run the maths once per structural group, keeping the checks that stay valid across continuous values;
     - quick sweeps skip the maths with the reason in every row, as the screen does, and Optuna sweeps keep them;
     - make the maths cheaper.
  2. Measured: a quick sweep's preflight wall time per trial after the first, before and after, with the CPU load
     stated.
  3. No check that blocks today stops blocking for a verdict study or a single run.
- **source:** the NT-338 implementer (2026-12-04).

### NT-379

**CI's per-push suite never makes a mask counter fire: the golden record has every `masked_*` at 0**

- **status:** todo (filed 2026-12-04 by the lead, from qa-deep on NT-355)
- **priority / type / role:** P3 / test / implementer
- **area:** tests (a fast test through the real `train_step`)
- **why:** qa-deep on NT-355 (`D:/Разобрать/nt/nt_qa/nt355/`). Every `masked_*` key is 0 in `golden_nt312.npz`, so the
  golden verify cannot see mask counting: QA's mutant that drops the `crps_loss` tally passed it. The tests that make
  the counters fire, `tests/test_step_bookkeeping.py`'s training comparisons, are slow-marked: they run under
  `-m stability` and in the slow suite, not in CI's per-push suite.
- **acceptance:** a fast test (seconds) trains a few steps through the real `train_step` with NaN injected into two
  loss terms, one with several guard sites, and asserts the exact `masked_*` counts; QA's mutant (the `crps_loss` tally
  dropped) fails it.
- **source:** qa-deep on NT-355 (2026-12-04).

### NT-380

**GRAD_CLIP_NORM is swept but is not a census knob: a dead clip would go unreported**

- **status:** todo (filed 2026-12-04 by the lead, from qa-deep on NT-338)
- **priority / type / role:** P2 / bug / implementer-maths (the preflight census and the training step, D-077); QA:
  qa-deep
- **area:** `src/neural_trade/training/preflight.py` (the census), `core/config.py` (the knob's declaration), tests
- **depends on:** NT-338 (the same file; it merges first)
- **why:** qa-deep on NT-338 (`D:/Разобрать/nt/nt_qa/nt338/`). `configs/screens/campaign_l1/A_hyper.yaml` sweeps
  GRAD_CLIP_NORM, but it is not a census knob, and no census stage applies the clip (the clip lives in `train_step`). A
  code change that stopped reading it would pass the preflight. This is older than NT-338.
- **acceptance:**
  1. GRAD_CLIP_NORM is a census knob with a stage that applies the clip as `train_step` does, at a gradient norm above
     the clip, so that its effect is observed.
  2. A mutation that makes the clip dead fails the census as `no_effect`; the unmutated code gives no finding.
  3. The cold census cost stays within NT-325's 30 s, measured.
  4. A second test where a reference-scale knob shows its effect only at the gradient stage, so that stage's coverage
     does not rest on one test (re-QA of NT-338: two of its mutations were caught only by the corner test).
- **source:** qa-deep on NT-338 (2026-12-04).

### NT-381

**A screen in several shards starts census subprocesses in every process, and a census killed for memory blocks the trial**

- **status:** done (2026-12-05, with NT-365: `qa` PASS on 7028fdcb, where two real processes with one key run one
  census and no failed entry is served; merged df05b41b; batch suites green apart from NT-337's flake; CI green on
  64c3fb63). Was: in-progress (2026-12-04 17:52), batched with NT-365 on `nt-365`.
  Filed 2026-12-04 by the lead, from qa-deep on NT-338.
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/experiments/screen.py` (`_screen_preflight`), tests
- **depends on:** NT-338
- **why:** qa-deep on NT-338. Since NT-338 the screen runs the census under `PREFLIGHT: block`. A screen running in
  several shards starts up to 5 census subprocesses per process on each group's first trial, and on this machine a
  census killed at the memory commit limit (RUNBOOK "Traps on this machine") becomes a blocking `census_error`.
- **acceptance:** a census that dies from memory is retried once or reported apart from a real `census_error`, and the
  shards of one screen share one census per key. A `census_error` is not cached, or not served back, so a past
  memory failure does not keep a configuration blocked (re-QA of NT-338: an in-process knob exception is cached under
  the configuration's exact key for up to 30 days). A test for each.
- **source:** qa-deep on NT-338 (2026-12-04).

### NT-382

**The overfitting detectors judge the early-stopping patience epochs, whose weights are never served**

- **status:** todo (filed 2026-12-04 by the lead, from NT-370)
- **priority / type / role:** P2 / bug / implementer-maths (detector maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/monitor.py` (`gap_growth`, `val_far_below_baseline`), a new frozen thresholds
  file (D-064), `scripts/calibrate_monitor.py`, tests
- **depends on:** NT-370 (its rule R_W and its held-out cells)
- **why:** NT-370 (`runs/experiments/monitor_oos_v1/`, branch `nt-370-exp`). On 6 fresh healthy reference-layout cells,
  v3's per-layout overfitting bounds fire on 4 of 6 (`gap_growth`) and 2 of 6 (`val_far_below_baseline`), every alarm
  in the early-stopping patience epochs, after the best epoch. The served weights are the best epoch's (D-011). So no
  per-layout value of today's statistics can be quiet on the reference dev folds and still fire on NT-357's overfit,
  which needed early stopping off.
- **acceptance:**
  1. The two detectors judge the gap at the best epoch, or up to it, or by another statistic that the SPEC of a new
     calibration states before any run.
  2. A new frozen file calibrated by R_W; on held-out cells no calibration used, both detectors are within budget on
     both layouts, and NT-357's full-block overfit still fires.
- **source:** NT-370 (2026-12-04).

### NT-383

**`scripts/calibrate_monitor.py` has only v1's in-sample rule, which overstates its own rate out of sample**

- **status:** todo (filed 2026-12-04 by the lead, from NT-370)
- **priority / type / role:** P3 / feature / implementer
- **area:** `scripts/calibrate_monitor.py`, tests
- **why:** NT-370's SPEC. v1's rule, at most floor(0.05 n) calibration runs beyond the threshold, has an expected
  out-of-sample rate of (floor(0.05 n) + 1)/(n + 1): 9.5% at n = 20, 7.3% at n = 40. NT-370's rule R_W ranks fold
  windows, not runs: k = floor(0.05 (W + 1)) - 1, expected rate at most (k + 1)/(W + 1). It lives only in the study's
  own scripts.
- **acceptance:** `calibrate_monitor.py` offers R_W beside `derive`, and a test reproduces NT-370's v4 values from its
  42 calibration cells.
- **source:** NT-370 (2026-12-04).

### NT-384

**The attention layers' key biases have zero gradient in exact arithmetic, and Adam drives them with rounding noise**

- **status:** todo (filed 2026-12-04 by the lead, from the NT-373 implementer)
- **priority / type / role:** P3 / research / implementer-maths (the model, D-077); the A/B by `experimenter-maths`;
  QA: qa-deep
- **area:** the attention layers of the gru_attention model, an A/B under D-025
- **why:** the NT-373 implementer (`runs/impl_logs/nt-373/`). Softmax is invariant to the key bias, so its gradient is
  zero in exact arithmetic. Adam normalises the rounding noise left in it into steps of about the learning rate. So the
  four attention layers' key biases are dead parameters that amplify any 1-ULP difference into a different trajectory,
  on the GPU as well: the largest relative difference between builds is always on a `*/key/bias`. Removing or freezing
  them changes the model.
- **acceptance:** a pre-registered A/B under D-025 (the paired comparator, at least 5 judgement folds, 3 seeds, D-082's
  deterministic mode): the network with the key biases frozen or removed against today's. It is adopted only by that
  verdict.
- **source:** the NT-373 implementer (2026-12-04).

### NT-385

**After one masked step, an epoch's `probe_*` and `contrib_*` means are NaN**

- **status:** done (2026-12-05: qa-deep PASS on 8711126f; merged d4ebd629; the lead's fast suite 4170 passed on
  71388df5; CI green on a459a739, run 47458015940; the merge batch's slow suite on df05b41b: 105 passed and one
  recurring load flake, NT-337's test, which passes alone; census tests 34 passed). Was: in-progress (2026-12-04
  16:15): `implementer-maths` (Opus max) on `nt-385` from the lead's local 07b8d1e6. Filed 2026-12-04 by the lead,
  from the NT-373 implementer.
  - **Implemented** (`implementer-maths`, Opus max, 590k tokens, 193 tool calls, about 109 minutes; `nt-385` 8711126f,
    code 28490fe1, pushed; evidence `runs/impl_logs/nt-385/`):
    - the definition, justified as criterion 1 allows: `contrib_*` is the mean of each addend as it entered `total`,
      so a masked term counts as 0 on its masked steps and the terms still sum to `loss` (NT-037's contract);
      `masked_*` keeps the counts;
    - the probe differentiates the terms as they entered `total`, and counts a probed step for a family of keys only
      when that family's statistics are finite;
    - the monitor's value-share detectors skip an epoch with a non-finite `contrib_*` instead of sharing the loss
      among the finite terms, which had inflated them (a false `value_share_high` in the test);
    - no mask: golden 466/466 equal at zero tolerance, a probe-on comparison bit for bit; new tests fail on the base;
      9 mutations caught; fast suite 4141 passed, `-m stability` 46 passed, ruff clean; `train_step` +6 kernel ops.
  - **QA PASS** (`qa-deep`, Opus high; stopped at 18:50, resumed 2026-12-05 05:30; the resumed run 312k tokens, about
    15 minutes; `D:/Разобрать/nt/nt_qa/nt385/`) on 8711126f, every criterion by its own evidence:
    - criterion 1: planted masks in a real small gru_attention trained through `fit`; every `contrib_*` equals the
      hand-computed batch-weighted mean of what entered `total` (worst relative error 4.8e-7) and they sum to the
      logged loss; with the probe on, all 125 `probe_*` keys are finite (17 NaN on the base). The definition is right
      for every reader: only it sums to `loss`, and the mean over unmasked steps would hide a mostly-masked term;
    - criterion 2: golden 466/466 at zero tolerance; its own probe-on comparison, base against head, 497 history keys
      bit for bit and equal weight and optimizer hashes;
    - criterion 3: 265 stored `metrics.jsonl` replayed under v1 and v2 on base and head, 530 identical digests; strict
      mode with a NaN term fires `divergence` (hard under `on`); mutations m1-m3 each caught;
    - the screen regression is real but narrow: a masked CRPS training step passes at `TRAIN_METRICS_EVERY` 10 and
      fails at 1 with the same trajectory. Every committed screen spec sets 1, so no committed verdict changes.
      Filed as NT-390 (P2), with NT-391 (P3).
  - **Merged** as d4ebd629 (`TESTING_DOCUMENTATION.md` regenerated, 4277 tests). The lead's fast suite on the merged
    head 71388df5: 4170 passed, 1 skipped; NT-373's `tests/test_probe_neutral_nt373.py` 2 passed; ruff clean. Pushed
    a459a739 (CI run 47458015940). The slow suite runs in the merge batch with NT-365 (D-059).
  - Found, not done: NT-387 (P2, the step-mean diagnostics). Notes: `monitor._grad_shares` still drops a non-finite
    share silently (only runs logged before NT-385 can have one); a `pnl_utility` edge case is unreachable.
- **priority / type / role:** P2 / bug / implementer-maths (the training step, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (`_contrib_terms`, the probe's terms), tests
- **why:** the NT-373 implementer. The probe's terms and the logged `contrib_*` read the per-term loss values before
  the finite guard. One masked step (a term guarded to 0) therefore makes that epoch's `probe_*` and `contrib_*` means
  NaN. The monitor's value-share detectors read `contrib_*`.
- **acceptance:**
  1. A test with one masked step: the epoch's `contrib_*` and `probe_*` means are finite and equal the means over the
     unmasked steps, or the record says why another definition is right.
  2. Numbers unchanged on the golden run (no mask fires there) at zero tolerance.
  3. The monitor's value-share detectors handle the change (their test).
- **source:** the NT-373 implementer (2026-12-04).

### NT-386

**The census reads a loss weight of about 1e-6 as `no_effect`**

- **status:** todo (filed 2026-12-04 by the lead, from NT-338's repair and its re-QA)
- **priority / type / role:** P3 / bug / implementer-maths (the preflight census, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/preflight.py` (the effect tolerance), tests
- **why:** NT-338's repair (`runs/impl_logs/nt-338/tiny_weights.log`) and its re-QA (`D:/Разобрать/nt/nt_qa/nt338r/`).
  An effect counts only above a relative tolerance of 1e-3. LAMBDA_VAR or LAMBDA_NLL_OUTER alone at 1e-6 gets a false
  `no_effect` (not at 1e-4), and with LAMBDA_VAR at 1e-6 LAMBDA_NLL_OUTER also does. No shipped sweep or screen space
  reaches such weights: its smallest ratio is about 1e-2.
- **acceptance:** the census either observes a knob's effect at any weight a config can take, for example with a
  tolerance relative to the knob's own term rather than to the total, or `Config.validate` and the sweep spaces refuse
  weights below the census's resolution, with the floor stated in RUNBOOK. A test at 1e-6.
- **source:** NT-338 (2026-12-04).

### NT-387

**The step-mean diagnostics `crps_h*` and `soft_ece_h*` are still NaN for an epoch with a masked step**

- **status:** todo (filed 2026-12-04 by the lead, from the NT-385 implementer)
- **priority / type / role:** P2 / bug / implementer-maths (the training step's diagnostics, D-077); QA: qa-deep
- **area:** `src/neural_trade/training/custom_model.py` (`_update_diagnostics`), tests
- **depends on:** NT-385 (the same file and the same definition)
- **why:** the NT-385 implementer, by code reading. `_update_diagnostics` reads `crps_loss`, `crps_h*`, `soft_ece_loss`
  and `soft_ece_h*` from before the finite guard. On a masked diagnostics step (each `TRAIN_METRICS_EVERY` training
  step, and every validation step), they make that epoch's mean NaN. `nll_h*`, `point_h*` and `dir_loss_h*` already read
  guarded values.
- **acceptance:**
  1. A test with one masked step: those diagnostics' epoch means are finite, by the definition NT-385 chose for
     `contrib_*` or another one the record justifies.
  2. With no masked step, the numbers are unchanged (golden at zero tolerance).
- **source:** the NT-385 implementer (2026-12-04).

### NT-388

**A trading rule with an edge of tens of bps per trade: fewer trades, on large predicted moves (D-084)**

- **status:** done (2026-12-05; lead-verified: a funnel stage-1 CPU screen needs no SPEC and no QA, D-072, and
  changes no default). **No lead; stop at stage 1.** Filed 2026-12-04 by the lead, from vol_sizing_s1.
  - **Ran** (`experimenter-maths`, Opus max; stopped at 18:50, resumed 2026-12-05 05:30, the resumed run 596k tokens,
    45 tool calls, about 16 minutes; CPU only, peak 0.47 GB; `nt388-s1` 2b3ec030 (the pass rule, alone,
    2026-12-04 18:34), 64870781 (code), e9d90291 (outputs, 2026-12-05 05:37); merged 55c6f88d; REPORT.md written by the
    lead from the returned text, 71388df5):
    - no rule reaches 20 bps per round trip. The best decided arm is always long on the top 5% of HAR-predicted large
      moves (H-LONG): +4.83 bps [+2.05, +7.39]; every rule that picks a side is at or below 0; at 10 bps per side every
      arm loses 3-8% per 10-day block; 6 of 12 decided comparisons not shown, 6 reversed;
    - the gate works (the oracle ceiling is 28-33 bps on the gated trades); the side is the binding constraint;
    - H-LONG's edge is drift in one year (45% of it in the August block), and at cost 0 it would rank above
      buy-and-hold and the default strategy (net Sharpe +4.70 against +1.43 and +2.34): evidence for question L.
  - **Lead's checks:** the pass rule's commit precedes the results; `git diff 2b3ec030 e9d90291 -- README.md` only
    adds lines below "Tries log"; the decided numbers match `results.json` and `tables.txt`; the figure was looked at.
  - Found: NT-396 (the long-only pattern on 2022-2025, after question B) and NT-397 (a calibration-quantile gate does
    not hold its rate).
- **priority / type / role:** P1 / research / experimenter-maths (statistics on runs, D-077)
- **area:** a funnel stage-1 CPU screen on stored predictions (D-072), `runs/experiments/<name>/`; no `src/` change
- **why:** vol_sizing_s1 (`runs/experiments/vol_sizing_s1/REPORT.md`). The default strategy's gross edge is 0.48 bps per
  round trip at 46 trades a day. At 10 bps per side it loses about half its equity in each 10-day block, whatever the
  sizing. A win at a realistic cost needs an edge of tens of bps per trade: far fewer trades, on larger predicted moves.
  acc_recheck_v1 section 7 found the predictability in the size of the move and in barrier targets (a HAR logistic:
  AUC 0.70-0.73 on big moves, 0.57-0.61 on vol-normalised barrier hits, against 0.527 for direction).
- **acceptance:**
  1. The pass rule is committed alone before any result (D-072), with the arms, the costs (0 and 10 bps per side) and
     the noise rule (a block bootstrap or effective samples, D-012).
  2. The screen reports, per arm, the gross edge per round trip, the trades per day, the net Sharpe and P&L at both
     costs against buy-and-hold and a random entry at the same frequency, on dev OOS blocks that no stage 3 of this
     line will use, and lists the blocks it used.
  3. A recommendation: stop, or a stage 3 with its cost.
- **source:** vol_sizing_s1 (2026-12-04).

### NT-389

**The hub shows each experiment as a card: one picture and its material line (D-084 reading 2)**

- **status:** done (2026-12-05: `qa` PASS on 936106ad; merged 99dd5e88; fast suite 4234 passed; CI green on 9acca705; the hub published with the cards, version 28). Was: in-progress (2026-12-05 about 07:40): `implementer` (Opus medium) on `nt-389` from 605892a9. Filed
  2026-12-04 by the lead: D-084 reading 2; architecture work under D-085.
  - **Implemented, every criterion claimed** (`implementer`, Opus medium, 290k tokens, 71 tool calls, about 42 minutes;
    `nt-389` ed852991 (code), d471ed3b (page and logs), 936106ad (fast-suite log), pushed; `runs/impl_logs/nt-389/`):
    `docs/hub/cards.py` reads every card number from the study's results file by a key path and fails the build on a
    missing, ambiguous, non-finite, out-of-order, wrong-cost or wrong-arm value, or one not found in the REPORT; module
    `s11` «Эксперименты» (66 words, 9 charts, visual share 0.58) with three cards and a full-size viewer; figures
    embedded as WebP (the page 247 KB -> 845 KB, budget 1.5 MB); 20 new tests; check_page PASS; fast suite 4234 passed.
  - **Incident:** its fast suite ran for about 75 s during NT-329's GPU timing (07:40:36-07:42): its gate missed
    the measurement's `driver.py` process (RUNBOOK "Traps on this machine"). It killed the suite; the timing re-run it
    overlapped was repeated quietly by the experimenter.
  - Found: `docs/presentation/text_budget.py` `HUB_MODULES` lacks `s11` (check_page extends it at run time); the page
    grows by about 100-220 KB per card.
  - **QA PASS** (`qa`, Opus medium, 157k tokens, about 4 minutes; `D:/Разобрать/nt/nt_qa/nt389/`) on 936106ad: every
    number on the three cards recomputed from `results.json` and matched to its REPORT; a typed number refused by the
    schema; 10 planted defects each failed the build; check_page PASS with the lightbox checked at 1440 and 390 px; no
    new private data on the page. Its P3 findings: NT-405.
  - **Merged** as 99dd5e88 (the generated hub files rebuilt on the merged code, check_page PASS); the hub published
    with the cards (version 28). The lead's fast suite on the merged head follows, then the push.
- **priority / type / role:** P2 / feature / implementer; QA: `qa` (an owner-visible page)
- **area:** `docs/hub/` (content, model, build, template, `check_page.py`), a card file in each study folder, tests
- **why:**
  - D-084 says each experiment gets one picture in the hub and a material line.
  - The hub has no experiments module. vol_sizing_s1's result lives only in its REPORT and its figure, and the owner
    sees it only when the lead sends the picture.
- **acceptance:**
  1. A card schema in the study folder (`runs/experiments/<name>/card.json`):
     - the study, its funnel stage and its verdict (a lead, a win, stopped or reversed), with a Russian title;
     - the material line: net Sharpe and P&L at cost 0 and at 10 bps per side, against buy-and-hold, with intervals;
     - the figure, and a link to the REPORT.
     The numbers are read from the study's results file at build time and never typed (D-074). The build fails on a
     card whose numbers do not match that file.
  2. A hub module «Эксперименты» lists the cards newest first. Each picture is a thumbnail that opens full size. The
     module stays within the text budget (D-078).
  3. vol_sizing_s1 gets its card. NT-388's card follows when it reports.
  4. `check_page.py` passes; tests for the schema and the number check.
- **source:** D-084 (2026-12-04).

### NT-390

**A screen's verdict on a masked CRPS or soft-ECE training step depends on `TRAIN_METRICS_EVERY`**

- **status:** done (2026-12-09, D-087): `implementer` on `nt-390` (worktree `D:/Разобрать/nt/nt_390`), batched with
  NT-358 (the same file).
  Built (implementer, Opus 5.5 medium, 287k tokens, about 1 h 33 min): 9e813f96, 0805c8cd, logs 11c9c47b. New screen
  rule `max_masked_steps` (default 0) on the summed `masked_*` / `val_masked_*` counters; fast suite 4401 passed on
  0805c8cd, ruff clean.
  **`qa` (Opus 5.5 medium, 186k tokens, about 16 min) PASS on 11c9c47b** (NT-390 criteria 1-2, NT-358, the monitor
  refactor number-neutral: the 7 statistics and `_probe_detail` bit-identical old against new on fixed probe outputs);
  273 targeted tests and 5 slow passed; 4 mutations caught. Merged cbe7116b; CI green on df3e867d (run 48149672336); the slow suite for this merge
  batch runs after NT-417's GPU training (D-059). Follow-ups NT-423. Was: todo (filed 2026-12-05 by the lead, from qa-deep on NT-385)
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/screen.py` (`_health_from_history`, `apply_rules`), RUNBOOK's screen section,
  tests
- **depends on:** - (relates to NT-387)
- **why:** qa-deep on NT-385 (`D:/Разобрать/nt/nt_qa/nt385/c3_screen.py`). With masked CRPS training steps planted in a
  real screen trial, the trial passes at `TRAIN_METRICS_EVERY` 10 and fails at 1, on the same trajectory. Before NT-385
  the `finite` rule caught such a step only through the NaN `contrib_*`; the screen never reads `masked_*`. Every
  committed screen spec sets `TRAIN_METRICS_EVERY: 1`, so no committed verdict changes today.
- **acceptance:**
  1. The screen decides masked steps from `masked_*` itself (a rule such as `max_masked_steps`, or inside `finite`),
     for every guard site and independently of `TRAIN_METRICS_EVERY`. A test plants masked steps and gets the same
     verdict at `TRAIN_METRICS_EVERY` 1 and 10.
  2. The rule and its default are stated in RUNBOOK; the committed screen specs keep their verdicts, or the change is
     listed.
- **source:** qa-deep on NT-385 (2026-12-05).

### NT-391

**An epoch with every step masked gives the value-share detectors a misleading skip reason**

- **status:** todo (filed 2026-12-05 by the lead, from qa-deep on NT-385; lead-verified when done, D-060)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/training/monitor.py` (around lines 375 and 388), tests
- **why:** qa-deep on NT-385. When `total` was masked on every step of an epoch, every `contrib_*` is 0, and
  `_value_share_low` and `_value_share_high` record the skip reason "no contrib_* in the logs".
- **acceptance:** the skip reason names the all-masked epoch; a test.
- **source:** qa-deep on NT-385 (2026-12-05).

### NT-392

**The indicator EWMAs start at zero in every window: at bar 1 CCI is ±1/(0.015α) whatever the first move**

- **status:** todo (filed 2026-12-05 by the lead, from the NT-369 implementer)
- **priority / type / role:** P2 / bug / implementer-maths (indicator maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/indicators/families.py`, `src/neural_trade/indicators/families_ohlcv.py`,
  `src/neural_trade/models/layers/learnable_indicators.py`, tests
- **depends on:** NT-369 (the same files)
- **why:** the NT-369 implementer (`runs/impl_logs/nt-369/` on `nt-369`). Every window's EWMA states start at 0 (gains
  and losses and DM are zero-padded, the mean deviation starts at 0). At bar 1 CCI is ±1/(0.015α), ±1366 at period 40,
  for any first move, and RSI and DX are 0 or about 100 by the first move's sign. CCI's training std reaches 328.5. The
  first bars of every window carry the warm-up, not the market.
- **acceptance:**
  1. Measure the warm-up's reach per family: the bars until a channel is within a stated tolerance of its value on a
     long history.
  2. A fix behind a switch, default off (for example a state started from the window's first observations, or a
     masked burn-in), golden unchanged with it off; a test plants a window and checks bar 1.
  3. Adoption is an A/B (D-025), filed when the fix exists.
- **source:** the NT-369 implementer (2026-12-05).

### NT-393

**`Config.override` mutates in place, and the indicator layer reads `EWMA_IMPL` at call time**

- **status:** todo (filed 2026-12-05 by the lead, from the NT-369 implementer; lead-verified when done, D-060)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/core/config.py` (`override`), `src/neural_trade/models/layers/learnable_indicators.py`,
  tests
- **why:** a script that builds a layer and then overrides the config for a second variant changes the first layer's
  behaviour, because the layer reads `EWMA_IMPL` when it is called and `override` changes the shared object. The NT-369
  implementer's first binding script fell into this.
- **acceptance:** either `override` returns a copy (every caller checked), or the layer reads its config fields once,
  at construction; a test builds two layers from one config with an override between them.
- **source:** the NT-369 implementer (2026-12-05).

### NT-394

**MFI and VWAP divide zero by zero on zero-volume stretches**

- **status:** todo (filed 2026-12-05 by the lead, from the NT-369 implementer)
- **priority / type / role:** P3 / bug / implementer-maths (indicator maths, D-077); QA: qa-deep
- **area:** `src/neural_trade/indicators/families_ohlcv.py`, tests
- **depends on:** NT-369 (the floor's pattern)
- **why:** the same 0/0 as NT-369's channels, on volume: MFI's money-flow ratio and VWAP's volume sum. The bundled file
  has no zero-volume bar, so nothing fires today; other instruments or quiet hours can have them.
- **acceptance:** a planted zero-volume stretch keeps both channels finite and within a stated bound under 1e-6 noise
  on volume, behind NT-369's switch or its own; golden unchanged with the switch off.
- **source:** the NT-369 implementer (2026-12-05).

### NT-395

**A/B: `INDICATOR_RATIO_FLOOR` 1e-4 against 0 (NT-369)**

- **status:** todo (2026-12-05): funnel stage 2 done, **a lead for non-inferiority** (`runs/experiments/nt107_nt395_s2/REPORT.md`,
  merge c3cab1f1; CI green on 44332dfe, run 47504944822). h1 CRPSS -0.0006 [-0.0023, +0.0011] against the -0.010 margin; direction AUC -0.0010 [-0.0036,
  +0.0017] against -0.005. Every fold's difference is at most 0.0073 in absolute value, and the fold sd is 0.0019 and
  0.0028. The floor stays off by default. **Lead's decision:** no separate GPU confirmation of a guard that moves the
  forecasts by thousandths and would spend fresh blocks; its stage 3 (acceptance 1-2) runs inside NT-107's, sharing the
  control cells, once NT-408 gives each arm's LR. The stage-2 record (from about 10:05): funnel stage 2 first (D-072),
  shared with NT-107 point (3):
  `experimenter-maths` on branch `nt395-s2`, study `runs/experiments/nt107_nt395_s2/`; arms `control`, `window_sigma`,
  `ratio_floor` (1e-4) on the default network, 1 seed on at least 5 dev folds of the Binance timed layout, at most 2.5
  GPU-h; the pass rule committed alone first. The arms share today's LR (D-086 withheld the band), stated as the
  screen's limitation. A stage-2 pass leads to this item's acceptance (1)-(2) as stage 3.
- **priority / type / role:** P2 / research / experimenter-maths (a pre-registered study, D-077); QA: qa-deep
- **area:** `runs/experiments/<name>/` (the SPEC first, committed alone)
- **depends on:** NT-369 (done); each arm's LR (NT-408; D-074); NT-107's stage-3 SPEC
- **why:** NT-369's floor removes a noise path of up to about 100 points on 9 channels and cuts P(up)'s response to 1e-6
  noise from 0.031 to 0.00025 (0.074 to 0.00043 with `window_sigma`). It also changes features in 438 of 2160 training
  windows of the golden fold, mostly the Stochastic on one-tick-wide bars. Whether that helps or hurts the forecasts is
  open, so the default stays 0.
- **acceptance:**
  1. A SPEC before any GPU time: the arms (0 and 1e-4; a third with NT-107's `window_sigma` only if the SPEC argues for
     it), the metrics and guard-rails, the minimum effect or a non-inferiority margin (the floor is a robustness guard,
     as in loss_prune_v1), at least 5 judgement folds × 3 seeds (D-046, D-070), deterministic arms (D-082), each arm's
     LR (D-074), and the GPU estimate under the 3-hour cap.
  2. The verdict by the paired comparator. The default changes only by its rule, with
     `STORED_CONFIG_FILL["INDICATOR_RATIO_FLOOR"] = 0.0` (NT-323).
- **source:** NT-369 (2026-12-05).

### NT-396

**Long BTC in predicted-volatile hours, on 2022-2025 Binance minutes (NT-388's one pattern near the bar)**

- **status:** todo (filed 2026-12-05 by the lead, from NT-388; waits for question B)
- **priority / type / role:** P3 / research / experimenter-maths (statistics on runs, D-077); QA: qa-deep at stage 3
- **area:** a funnel stage-1 CPU screen, `runs/experiments/<name>/`
- **depends on:** question B (Binance BTC/USDT 1-minute bars for 2022-2025)
- **why:** nt388_big_moves_s1: always long on the top 1-2% of HAR-predicted large moves, held 60 bars, reached +17-18
  bps per round trip at 0.6-0.9 trades a day, near break-even at 10 bps per side. But it is drift in one year (45% of
  the edge in one August block), and the 2022-2025 research note found no stable relation. Not a lead under its rule.
- **acceptance:** a new stage-1 screen on 2022-2025 Binance minutes, its pass rule committed alone first (D-072): the
  edge per round trip and the material line at 0 and 10 bps per side, against buy-and-hold at the same exposure, with
  the noise rule (D-012); a recommendation.
- **source:** NT-388 (2026-12-05).

### NT-397

**A gate set by a calibration-block quantile does not hold its rate: 0.5-24% by block at a 5% target**

- **status:** todo (filed 2026-12-05 by the lead, from NT-388)
- **priority / type / role:** P3 / research / experimenter-maths (statistics on runs, D-077); QA: qa-deep if it proposes
  a default change
- **area:** a CPU screen on stored predictions; `calibrated_quantile` (D-009) builds its entry lines the same way
- **why:** nt388_big_moves_s1: at q = 5% the HAR gate fired on 4.41% of OOS bars on average, but on 0.54-24.22% by
  block. The default strategy's entry lines are calibration-block quantiles too (D-009), so its trade rate may drift
  with volatility.
- **acceptance:** on stored predictions, the default strategy's realised entry rate per OOS block against its
  calibration rate, and a trailing-threshold variant beside it (the rate it holds, the edge, the material line at both
  costs). A change to the default strategy goes to the owner (OPERATING_MODEL "Escalate to the owner").
- **source:** NT-388 (2026-12-05).

### NT-398

**Holds of hours: does any side signal clear 20 bps per round trip at 1-4 hour holds? (D-084 experiment 3)**

- **status:** done (2026-12-05; lead-verified: a funnel stage-1 CPU screen needs no SPEC and no QA, D-072, and changes
  no default). **No lead; stop at stage 1, no GPU stage 2.** Filed 2026-12-05 by the lead, from NT-388.
  - **Ran** (`experimenter-maths`, Opus max, 481k tokens, 76 tool calls, about 45 minutes; CPU only, peak 0.49 GB;
    `nt398-s1` 1f962e30 (the pass rule, alone, 06:09), 09fb0f1a and 0358c5e5 (code), f756516a (outputs, 06:34);
    merged 479bd06c; REPORT.md written by the lead from the returned text):
    - no price-only side rule reaches 20 bps per round trip at 1- or 4-hour holds: the decided edges are -0.44, +0.21,
      +0.77 and +2.09 bps, every 95% upper bound at most +8.0 bps; all four C2 comparisons reversed;
    - on its own trades no side rule beats always-long (all 6 paired differences negative); a fitted linear side model
      makes +1.4 to +1.6 bps;
    - the only lines near 20 bps are long exposure in predicted-volatile hours, carried by the August block: drift,
      as in vol_sizing_s1 and NT-388. One of them (always long, 1-hour hold) is question L's third case: +3.25 net
      Sharpe at cost 0, -7.9% per 10-day block at 10 bps per side.
  - **Lead's checks:** the pass rule's commit precedes the code and outputs; `git diff 1f962e30 nt398-s1 -- README.md`
    only adds lines below "Tries log"; the decided numbers match `tables.txt`; the figure was looked at.
  - No new item: the drift pattern is NT-396 (after question B).
- **priority / type / role:** P1 / research / experimenter-maths (statistics on runs, D-077)
- **area:** a funnel stage-1 CPU screen (D-072) on the Binance forward file, `runs/experiments/<name>/`; no `src/` change
- **why:** vol_sizing_s1 and nt388_big_moves_s1. At 15-60 minute holds no signal the project has clears 10 bps per
  side: the default strategy's edge is 0.48 bps per round trip, the best gated rule's +4.8 bps is drift, and the side is
  the binding constraint. NT-388's report names holds of hours to days, where moves dwarf the cost, as one of three
  routes to a material payoff. A price-only screen asks first whether there is any side information at those holds
  before the network is trained at hour horizons (D-022: horizons are configuration).
- **acceptance:**
  1. The pass rule is committed alone before any result (D-072): the arms (price-only side rules at hour scale and an
     always-long control), the holds, the costs (0 and 10 bps per side), the minimum effect (20 bps per round trip, as
     NT-388), the noise rule (a block bootstrap by day or week and a fold-level t, D-012), the dev blocks it reads (no
     lockbox, no test fold), and the power at each hold, stated before the runs.
  2. Per arm: the gross edge per round trip, trades per day, net Sharpe and P&L at both costs against buy-and-hold at
     the same exposure and a random entry at the same frequency and hold; the tries counted.
  3. A recommendation: stop, or a stage 2 (the network at hour horizons, on the GPU) with its cost.
- **source:** NT-388 (2026-12-05), D-084.

### NT-399

**A real census finding next to a persistent machine failure is dropped, and the run is called the machine's**

- **status:** done (2026-12-05: `qa` PASS on 9730264c for NT-399, NT-400 and NT-401; merged a96a73e4; the merge batch's
  suites on a96a73e4 (code equal to d2122560): fast 4315 passed and 1 skipped, `-m stability` 49 passed, slow 109 passed
  at `-n 8`, ruff clean; CI green on d2122560, run 47523345146). Was: in-progress (2026-12-05 about 17:05): **`qa` PASS
  on 9730264c for NT-399, NT-400 and NT-401** (158k tokens, about 33 min; `D:/Разобрать/nt/nt_qa/nt399_scratch/`),
  **merged a96a73e4**. The tests conflict with NT-337 was resolved by keeping NT-337's bitwise rule.
  - QA's own evidence:
    - NT-365's `gate_check.py` re-run unchanged: G2 and G3 keep the real finding; the other cases are identical apart
      from a cache file name that hashes the code;
    - two extra paths of its own pass;
    - the new tests fail on the base, the same 11;
    - fast suite 4267 passed, 1 skipped.
  - QA judged the `merge_results` change right and safe, and the literal re-run correct. Its two P3 notes went into
    NT-413.
  - Implemented (2026-12-05 about 16:35) with NT-400 and NT-401 on `nt-399` at 9730264c (code 1ba8c296; `implementer`
    248k tokens, about 46 min; logs `runs/impl_logs/nt-399/`).
  - The implementer reports every criterion met:
    - the new tests fail on the base, 11 of 13; the other 2 are the controls;
    - QA's own `gate_check.py` on the new tree: G2 and G3 keep the real finding beside the machine's failure; G1, G1w,
      G4, G5 and G6 are unchanged;
    - fast suite 4267 passed, 1 skipped; the touched files' slow tests 23 passed at `-n 4`; ruff clean.
  - Beyond the named functions, `screen.merge_results` lets a machine-blocked row give way to its re-run's row.
  - Every row the machine stopped is re-run, `warn`-mode rows that trained included: the criterion read literally.
  - Started 2026-12-05 about 15:45: batched with NT-400 and NT-401, `implementer` on `nt-399` (worktree
  `D:/Разобрать/nt/nt_399`) from fb7d0a18; QA: `qa`, one call for the batch. Filed 2026-12-05 by the lead, from `qa` on
  NT-365.
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/training/preflight.py` (`_run_census`, its `if failures:` return; `_run_jobs`), tests
- **why:** QA of NT-365 (`D:/Разобрать/nt/nt_qa/nt365/gate_check.log`, cases G2 and G3). A real `no_effect` in one
  shard next to a persistent crash in another, or one shard holding `no_effect` next to a knob's
  `ResourceExhaustedError`, both report only `('infrastructure_error', '(census)')`. The run is still blocked, and a
  re-run with memory free shows the finding, but the message says "the MACHINE, not the config". Dropping the
  finished shards' results on a failure predates NT-365; the label is new.
- **acceptance:** the findings of the shards that finished are kept beside the machine's failure, and the message
  counts them apart, as it already does for an ordinary failure (QA's case G4); a test for G2 and G3.
- **source:** `qa` on NT-365 (2026-12-05).

### NT-400

**The stability harness counts a case the machine stopped as a verdict**

- **status:** done (2026-12-05: `qa` PASS on 9730264c, merged with NT-399's batch as a96a73e4; the batch's suites passed
  and CI is green on d2122560, run 47523345146; see NT-399). Started 2026-12-05 about 15:45 in NT-399's batch. Filed
  2026-12-05 by the lead, from `qa` on NT-365.
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/stability.py` (`NON_VERDICT_ERRORS`, about line 90), tests
- **why:** QA of NT-365. A harness case stopped by a `PreflightError` with `infrastructure_error: true` counts as a
  verdict, so a configuration case could write a failing region that `core.guard` then refuses. This predates NT-365,
  which now provides the signal to exempt it.
- **acceptance:** a case the machine stopped is not a verdict and writes no failing region; a test plants one.
- **source:** `qa` on NT-365 (2026-12-05).

### NT-401

**A screen trial the machine blocked stays recorded, so a resume never re-runs it**

- **status:** done (2026-12-05: `qa` PASS on 9730264c, merged with NT-399's batch as a96a73e4; the batch's suites passed
  and CI is green on d2122560, run 47523345146; see NT-399). Started 2026-12-05 about 15:45 in NT-399's batch. Filed
  2026-12-05 by the lead, from the NT-365 implementer and its `qa`.
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/screen.py` (`run_trial`, about line 1532, and `_merged_existing_keys`), tests
- **why:** a trial blocked by a persistent machine failure is written `passed: false` like any blocked row, and a resume
  skips it for good: the same "a past memory failure keeps it blocked" problem as NT-381, one layer above the census
  cache.
- **acceptance:** a resume re-runs the rows whose `preflight.infrastructure_error` is true (or they are not recorded as
  done); a test.
- **source:** the NT-365 implementer and `qa` on NT-365 (2026-12-05).

### NT-402

**Preflight infrastructure follow-ups from NT-365's QA (P3)**

- **status:** todo (filed 2026-12-05 by the lead, from `qa` on NT-365; lead-verified when done, D-060)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/training/preflight.py` (`_run_jobs`, the census lock, `_lookup`), RUNBOOK, tests
- **why and acceptance, per point:**
  1. `_run_jobs` reads the child's UTF-8 stderr as cp1251 (`Popen(text=True)` without an encoding). The Russian marker
     «Файл подкачки слишком мал» never matches a real child's output, so an `OSError: [WinError 1455]` printed in
     Russian with exit 1 stays a `census_error`; a byte 0x98 raises `UnicodeDecodeError` in the reader thread and the
     text is lost. Fix: decode as UTF-8 with replacement; a test with a real child printing the Russian text.
  2. A waiter on a live, hung holder has no total wait limit: only the lock's staleness bounds it (about 32 minutes at
     the defaults). Add a limit, or state why none is needed.
  3. Since a `census_error` is no longer cached, a configuration once blocked by an exact-value knob exception may later
     pass on another configuration's clean shared entry, by order. This is consistent with NT-338's sharing design:
     record it in RUNBOOK, or close it with a reason.
- **source:** `qa` on NT-365 (2026-12-05).

### NT-403

**The discovered-indicators view draws ADX, DMI, MFI and OBV with the soft gates' sharpness in the wrong units**

- **status:** todo (filed 2026-12-05 by the lead, from the NT-369 implementer)
- **priority / type / role:** P2 / bug / implementer-maths (indicator maths, D-077); QA: qa-deep (an owner-visible
  figure)
- **area:** `src/neural_trade/visualization/discovered_indicators.py`, notebook 07 through `scripts/notebooks/build.py`
  if its figure changes, tests
- **depends on:** NT-369 (the same file, and its `input_price_unit`)
- **why:** the NT-369 implementer (`runs/impl_logs/nt-369/view_scale_check.log` on `nt-369`). The view draws raw windows
  in quote currency, but the soft gates of ADX/DMI, MFI and OBV take `SOFT_SIGN_SHARPNESS = 10` in the model input's
  units, so on a raw window a gate is about the target scale times sharper. With the ratio floor off, the raw-window
  lines differ from the model's channels by up to 8.0 (ADX), 11.2 (+DI), 17.5 (MFI) and 1.6 (OBV); CCI agrees to 0.004,
  %K to 1.5e-5, and ATR maps exactly by the scale. Notebook 07's learned lines for those families are not what the
  network computes.
- **acceptance:**
  1. The view's ADX, +DI and -DI, MFI and OBV equal the model layer's channels on the same window, within float32
     rounding (a test, as NT-369's for RSI and CCI).
  2. Notebook 07 re-executed through the notebook routine, and its changed figure looked at (D-014, D-028).
- **source:** the NT-369 implementer (2026-12-05).

### NT-404

**lr_range_v3: an indicator sweep with the main group frozen and a noise rule, before any LR band warns (D-086)**

- **status:** done (2026-12-05: qa-deep PASS on 0ee8ad42; merged 13b582ef, with the lead's follow-ups in 335b899e; the lead's fast suite on 00cba27d: 4364 passed, 1 skipped, ruff clean; CI green on 00cba27d, run 47552106217). The band file `configs/lr_bands_v2.yaml` (a0967b09) is live: today's
  defaults get no warning from it. Was: in-progress (2026-12-05 about 21:45): **qa-deep PASS on 0ee8ad42** (262k tokens,
  about 59 minutes; `D:/Разобрать/nt/nt_qa/nt404_qa_scratch/`) on every criterion, NT-414's included.
  - QA's own evidence:
    - its own re-derivation from the SPEC's text (`rederive.py`): every status, edge, `k_min` and `k_diverge` of the 24
      sweeps matches, with 0 mismatches; `L*` 6.30957344480193e-4 is bit-equal; j(12) = 3 at level 79/4096;
    - `band --rule v3` over the same 12 directories rewrites the file identically apart from `created_utc`;
    - test 1's and test 9's re-runs are equal in the curve, and test 9's summary differs only in the frozen record and
      its status;
    - S1 211.38 s, S2 +47.5%, S3 45.7 and 49.6 GPU-minutes;
    - the rule agrees with QA's own reading at 805 main LRs, and 12 of QA's own mutations are caught;
    - with Grappler's rewrite forced off, base and head are bit-identical in 3 of 3 runs each. With it on, a base run
      flipped by itself at main step 11, where the implementer saw the branch flip, which confirms NT-414 criterion 3's
      explanation;
    - `Config()` and `configs/default.yaml` map to 7dce833ad9a3a9b5 with no warning, and L*/10^(1.5/20) = 5.3088e-4.
  - QA's findings: no P0 or P1. The lead fixed three in 335b899e:
    - the shipped-file test now fails if the file goes missing;
    - RUNBOOK Part 4 states the shipped band;
    - the REPORT gets a read-first note.
    Two went into NT-412 (points 8 and 9).
  - **The band file, `configs/lr_bands_v2.yaml`,** is committed alone in a0967b09 (sha256 of its LF bytes
    67a2ebc228651ac3a26ac082309f95366588bc81dd060a0c3459a171b802e1bc).
    - Test 9 was re-run on NT-414's code (`nt-414` merged into `nt-404` as 7f3f4697). Its curve equals the stored one bit
      for bit, its main sweep reads `ok` (k_min 76), and its frozen record names only the guard counter.
    - The bounds: main `L*` 6.30957e-4, `U*` null; indicator null and null. The experimenter's independent check
      finds 0 mismatches.
    - The measurement in all: 49.6 GPU-minutes. `experimenter-maths` used about 51k more tokens (711k in all) and about
      11 minutes for this part.
  - **The lead's review (criterion 4), 40a2d249.**
    - `Config()` and `configs/default.yaml` both map to 7dce833ad9a3a9b5, read with status `checked` and no finding.
      A warning is possible only for a main LR below 5.31e-4 on today's configuration, and never on the indicator LR.
    - `PINNED_SHA256` is set. The shipped-file test also asserts that today's defaults get no warning from the band.
    - `tests/conftest.py`'s stale comment is fixed.
  - The REPORT's addendum ("The deviation, resolved" and "The lead's review") is 0ee8ad42.
  - (2026-12-05 about 20:30) **Point 3 implemented** on `nt-414` with NT-414 (ecc3b4c6).
  - Point 3's evidence:
    - `check_lr_band` applies the v3 rule with the file's rule block, at full precision, with a 1e-9-step tolerance.
    - 45 new tests, 28 of them boundary cases. 5 of 5 mutants are caught.
    - A main LR of 5e-4 warns against the SPEC's `L*` (2.02 steps) and stays quiet against the package's (0.02 steps).
    - A version-1 file behaves exactly as before.
  - (2026-12-05 about 19:25) **Point 2 measured**, the band file held for one fix (NT-414).
  - `experimenter-maths` (the SPEC's author, resumed): about 212k more tokens (660k in all), about 66 minutes. REPORT
    9b5412b5 on `nt-404`, written by the lead from the returned text (the harness refused the agent's write).
  - The run: 14 runs, 45.7 GPU-minutes, the code pinned at d2122560 (CI green, run 47523345146). Stop rules S1-S3 not
    met. Test 1's deterministic re-run in a fresh process is bit-identical.
  - **No warning on today's defaults.** Main 1e-3 is 4.0 grid steps above `L*` (6.31e-4 by the SPEC), and `U*` is null.
    The indicator has no bound: 11 of 12 frozen-main indicator sweeps are `min_at_end` and one a `plateau`, still falling
    at LR 1.0. So this band can never warn on this configuration's indicator LR (F3); a lower edge for it would need
    another design.
  - **The band file is held.** The package marks test 9's main sweep `frozen_moved` because the guard's counter
    `total:0` moved, while no frozen weight did (NT-414). By the SPEC (section 2) the sweep is `ok`; main `L*` is 6.31e-4
    by the SPEC and 5.01e-4 by the package.
    - **The lead chose option (b):** NT-414's fix, then test 9 re-run alone on it (about 3.5 GPU-minutes, its curve
      bit-identical to the stored one), then `configs/lr_bands_v2.yaml` from the 11 stored tests and the new test 9,
      committed alone.
    - Why: the file is frozen once committed (D-064). The difference falls where NT-408 may look: a main LR of 5e-4 is
      2.0 steps below the SPEC's `L*` and warns, and 0.02 steps below the package's and would not.
  - Point 3 runs now with NT-414 (one `implementer-maths` run on `nt-414`). The lead adds the sha256 pin once the file
    is committed. qa-deep verifies NT-414, point 3, this measurement and the file in one call.
  - F4 (for D-082): on a quiet machine the deterministic mode costs +47.5% per training step, +75.6% per evaluation and
    +49.9% per test (one pair). That is under D-082's +50% line, but close.
  - F5: one cell's main edge moved 9 grid steps between the fast and the deterministic path.
  - Earlier (2026-12-05 about 10:12): point 1, the SPEC, by `experimenter-maths` on branch `nt-404` (no
  TensorFlow and no GPU: the screen of NT-107 and NT-395 holds the GPU). The SPEC also writes the code request for the
  frozen-main sweep: today the indicator sweep keeps the main group at `cfg.LR` (`_ModelSweep.step_fn`), so the main
  group trains through it. Then: the code (implementer-maths), the measurement once the GPU is free, the preflight
  rule.
  - **Point 1 done:** `runs/experiments/lr_range_v3/SPEC.md` committed alone, bd9fd577 on `nt-404` (sha256 of its LF
    bytes b02a71580140d5a4efca7a2c9f7ee55fd9fce7e2436f635b9568bf64053046da); `experimenter-maths`, Opus max, 448k
    tokens, 89 tool calls, about 34 minutes. Accepted by the lead, with one design change it argues for:
    - **The curve is the whole training block's loss in inference mode after each step.** v2's batch loss carries
      1.1-2.2% noise per step (median 1.8%, steps 0-20 of all 11 main sweeps); under that noise v2's rules give a flat
      curve an interior minimum in 52% of sweeps (SPEC appendix A). A frozen-main indicator curve may be shallow, so
      a batch-loss edge would be noise.
    - **Frozen** means the other group's LR exactly 0.0 in both sweeps, checked bit for bit after every sweep (status
      `frozen_moved` on a breach). The status order puts `no_descent` before `min_at_end`, and adds `plateau`.
    - **The warning rule:** per group, L* is the 3rd smallest lower edge and U* the 3rd largest upper edge of 12 tests
      (j = 3, the largest j with P(Bin(12, 1/2) <= j-1) <= 0.025); a warning needs the configured LR more than 1.5
      grid steps beyond the bound, so at least 10 of 12 tests agree. P(false warning) at most 1.93% per edge.
    - 12 slices of the long file (the first day of every fourth month, 2018-05-01 to 2022-01-01), seeds 0-11,
      `DETERMINISTIC_GRU: true`; about 40 GPU-minutes (32-54), with stop rules at 300 s for test 1, at +50% for the
      deterministic mode (D-082's line) and at 75 GPU-minutes.
  - **Next:** the code is NT-407 (implementer-maths, before the measurement, which then resumes the same
    experimenter). Point 3 compares the bounds at full precision, in grid steps: v2's file rounded the lower edge
    down to 3 significant digits and the check compared with no margin (the SPEC agent's finding 4).
  - **For the measurement (from NT-407's report):** the evaluation in graph mode differs from an eager recomputation by
    up to 2.4e-6 relative, so the REPORT's independent re-derivation starts from the recorded curves or uses a traced
    pass. The SPEC's step 4 re-run equality also masks the group summaries' `seconds`, `sec_per_step` and
    `sec_per_eval` (RUNBOOK "LR range test").
  - **Correction (2026-12-05, the lead checked it):** criterion 1 below said qa-deep's frozen-main reproduction on
    NT-329 "found interior minima". That curve (`D:/Разобрать/nt/nt_qa/nt329/runs_indonly/`, 61 steps) is within its
    noise: the detrended sd over the first 30 steps is 4.0% of the loss, against a 3.1% descent to its minimum.
    D-086's other reasons (the main edge within its noise, the confounded indicator sweep) stand.
- **priority / type / role:** P2 / research / experimenter-maths (the SPEC and the measurement), then implementer-maths
  (the preflight's rule); QA: qa-deep
- **area:** `runs/experiments/lr_range_v3/` (the SPEC first, alone), `configs/lr_bands_v2.yaml` (frozen, alone),
  `src/neural_trade/experiments/lr_range.py` (a frozen-main indicator sweep, if the SPEC needs it),
  `src/neural_trade/training/preflight.py` (`check_lr_band`), tests
- **depends on:** NT-329
- **why:** D-086 and `runs/experiments/lr_range_v2/REPORT.md` F1-F7. The main edge (0.00112 against today's 1e-3) is
  within its measured noise, and the indicator edge (0.0794 against 5e-3) is confounded by the main group training
  through the indicator sweep. A band that warns on every default run without evidence teaches that the check can be
  ignored.
- **acceptance:**
  1. A lr_range_v3 SPEC committed alone before any run, stating:
     - the indicator sweep with the main group frozen (qa-deep's reproduction on NT-329 seemed to find interior minima
       that way; see the correction above: that curve is within its noise), or a stated interior margin;
     - the noise rule for a warning, for example only when an order-statistic interval of the per-test edges excludes
       the configured LR, or when the factor exceeds the measured run-to-run spread;
     - the grid of slices and seeds, and deterministic arms if the SPEC argues for them (D-082).
  2. The measurement (about 20 GPU-minutes, an estimate) writes `configs/lr_bands_v2.yaml`, committed alone; a test pins
     its sha256.
  3. `check_lr_band` reads v2 and applies the noise rule. The indicator message says the periods may barely move and
     that this evidence is weaker (F5). Tests plant a band and an LR on each side of the rule.
  4. The lead reviews v2 against today's defaults before any warning is acted on, as for NT-329.
  5. From qa-deep on NT-329's measurement: the noise rule never fires at or below one step of the sweep's grid (1.122x,
     the resolution of every edge), and the SPEC orders `no_descent` against `min_at_end` (v2's section 3 does not).
- **source:** NT-329's measurement (2026-12-05), D-086.

### NT-405

**The hub's experiment cards: follow-ups from NT-389's QA (P3)**

- **status:** todo (filed 2026-12-05 by the lead, from `qa` on NT-389; QA: `qa`, an owner-visible page)
- **priority / type / role:** P3 / polish / implementer
- **area:** `docs/hub/cards.py`, `docs/hub/template.html`, `docs/presentation/text_budget.py`, tests
- **why and acceptance, per point** (QA of NT-389, `D:/Разобрать/nt/nt_qa/nt389/`):
  1. `cards.py` `in_text` matches a rounded number anywhere in the REPORT and ignores its sign, so a path that reads
     another statistic of the right arm and cost passes (a planted `sharpe.fold_mean` loaded). Tie the check to the
     REPORT's material-line row of the card's arm and cost, or drop it in favour of the results file alone; a test.
  2. `text_budget.py` `HUB_MODULES` lacks `s11`; only `check_page.py` adds it at run time. Add it.
  3. Chart labels: "−6,72%" is crossed by the zero line at 1440 and 390 px, the benchmark label is cut at 390 px, and
     the funnel strip's stage names are cut at 390 px. Fix and look at the shots.
  4. The embedded figures are the studies' English PNGs, so the page's pictures are not in Russian; at 390 px the
     full-size view is no larger than the thumbnail. Decide (Russian captions or Russian figures) and record it.
  5. The full-size view's "оригинал" link is pinned to the build commit, which resolves only when the page is built
     from a pushed commit; state it in docs/hub/README.md, or check it in the build.
  6. (Added 2026-12-05 by the lead, from nt107_nt395_s2.) `tests/test_hub_cards.py` pins the committed card list
     (`STUDIES`, the seqs, verdicts, stages, headline arms and the count of numbers), so every new card has to edit the
     test in its merge (the lead did it for the fourth card, 69fc951b). Derive those expectations from the cards that
     exist, keeping one planted-card test per check.
- **source:** `qa` on NT-389 (2026-12-05).

### NT-406

**NT-369's bound wording: state the float32 term at a non-zero input level (P3)**

- **status:** in-progress (2026-12-05, the lead: a doc and comment edit, OPERATING_MODEL "The lead may make small
  edits itself"). The float32 term now stands beside each bound in RUNBOOK ("Flat values", "The bound"), the "ratio
  floor" comment in `indicators/base.py` and the `_position_in_range` docstring. No behaviour change: both source
  files' ASTs, docstrings aside, equal HEAD's (the lead's check), and ruff is clean. Commit 8027e1e2; the lead's fast
  suite on it: 4254 passed, 1 skipped. **CI green on 80c41202** (run 47485567829), which holds 8027e1e2: **done**,
  lead-verified (D-060).
- **priority / type / role:** P3 / polish / implementer
- **area:** `docs/RUNBOOK.md` ("The bound", "Flat values"), the "ratio floor" comment in
  `src/neural_trade/indicators/base.py`, the `_position_in_range` docstring in
  `src/neural_trade/indicators/families_ohlcv.py`
- **why:** qa-deep's re-QA of NT-369 (`D:/Разобрать/nt/nt_qa/nt369/qa_levels.*`, `qa_bounded.*`):
  1. "2 points on a flat stretch" holds in real arithmetic, and in float32 at input level 0. At a non-zero level
     float32 adds about 1-2 steps of the level × 100/F: under corner noise on a flat window at level −1.9, %K and %R
     move 2.146 and CCI 1.342, against the stated 2 and 1.333.
  2. "%K and %R read 50 within one float32 step × 100/F" should say up to two steps: two occur on 8 of 403 levels
     (0.48 points at −3.51).
- **acceptance:** the wording states the float32 term beside each bound; no behaviour changes.
- **source:** qa-deep on NT-369 (2026-12-05).

### NT-407

**lr-range: the other group frozen, an inference-mode curve and the v3 band rule; a band identity that survives new Config fields (NT-404's code)**

- **status:** done (2026-12-05: qa-deep PASS on a56e758f; merged 94c3c368; the merge batch's suites on a96a73e4 (code
  equal to d2122560): fast 4315 passed and 1 skipped, `-m stability` 49 passed, slow 109 passed at `-n 8`, ruff clean;
  CI green on d2122560, run 47523345146). NT-404's measurement runs on it, pinned at d2122560. Was: in-progress
  (2026-12-05 about 16:20): **qa-deep PASS on a56e758f** (283k tokens, about 42 min;
  `D:/Разобрать/nt/nt_qa/nt407_scratch/`), **merged 94c3c368** in one merge batch with NT-337.
  - QA's own evidence:
    - the status rules re-written from the SPEC agree on 20 planted and 20,000 random curves;
    - the bounds agree on 5,000 random record sets; j(n) equals `scipy.stats.binom`'s for n = 1 to 30;
    - one evaluation's only variable writes are the mask counter's tally and restore (493 variables, 12 seeded
      generators unchanged);
    - an end-to-end v3 run on the default network re-derived from its raw CSV;
    - the identity hashes recomputed by hand (v2's runs reproduce `0c2119911b2b35b9`; today's default
      `7dce833ad9a3a9b5`);
    - every mutation caught; fast suite 4293 passed, 1 skipped.
  - QA's caveat: "byte-identical in graph mode" holds only up to a float32 flip between processes that the base itself
    shows (the tiny close-only config, step 7 of the indicator sweep, NT-337's kind). The branch matches one of the
    base's two outcomes. RUNBOOK was reworded in the merge.
  - QA on the readings: `vacuum_overflow=None` and `level` are consistent with the SPEC. `steps_per_decade` taken from
    the grid is consistent for the measurement's grid of 20 but not literal (NT-412 point 4).
  - Implemented (2026-12-05 about 15:00) on a56e758f (`nt-407`, worktree `D:/Разобрать/nt/nt_407`; implementer-maths
    616k tokens, about 1 h 39 min; logs `runs/impl_logs/nt-407/`).
  - The implementer reports all six criteria met. The defaults' tiny curve and summary are byte-identical to ad55fa4e in
    graph and eager mode (timing, run id and identity masked). The evaluation changes no training state (a bit-identity
    test of every state). j(n) and the refusals are tested. Fast suite 4293 passed, 1 skipped on b313970b; ruff clean.
  - Identity: today's default maps to `7dce833ad9a3a9b5` under the new rule. v2's `0c2119911b2b35b9` is not reproduced,
    because v2 hashed `WINDOW_NORMALIZER: window_relative`, which criterion 5 leaves out. A guard (`FIELDS_AT_NT407`)
    makes every later Config field declare whether it enters the hash.
  - Its readings of the SPEC, for QA to judge: the evaluation passes `vacuum_overflow=None` as `test_step` does (the
    head is exactly 0 in inference mode, so it would only add a constant); the file's `level` is P(Bin(n, 1/2) <= j-1),
    0.0193 at n = 12 (section 6's example; section 5 words it as 1 - P); `steps_per_decade` comes from the sweep grid.
  - Minor findings: NT-412. Started 2026-12-05 about 13:17 from ad55fa4e; filed 2026-12-05 by the lead, from NT-404's SPEC bd9fd577.
- **priority / type / role:** P2 / feature / implementer-maths (the optimiser and the LR, D-077); QA: qa-deep
- **area:** `src/neural_trade/experiments/lr_range.py`, `src/neural_trade/cli.py` (the `lr-range` parser and
  `cmd_lr_range`), `src/neural_trade/training/preflight.py` (`lr_band_identity` only; `check_lr_band` is NT-404 point
  3), `tests/test_lr_range.py` and an identity test, `docs/RUNBOOK.md` "LR range test"
- **depends on:** NT-404 point 1 (`runs/experiments/lr_range_v3/SPEC.md`, sections 2-6 and its code request)
- **why:** the SPEC (NT-404's status line). v2's batch-loss curve gives a flat curve an interior minimum in 52% of
  sweeps, and the indicator sweep trains the main group through it (D-086). The band identity hashes every Config
  field except the paths and `LR_BAND_EXCLUDED`, so NT-369's `INDICATOR_RATIO_FLOOR` already moved today's default off
  v2's identity `0c2119911b2b35b9`, and every band goes silent at the next new field, even one that changes nothing.
  The identity must be settled before the v3 measurement writes its band.
- **acceptance** (defaults stay bit for bit as today):
  1. `--other-group {configured,frozen}` (default `configured`): under `frozen` the non-swept optimizer's
     `learning_rate` is exactly 0.0 before every step, with the same traced step, batches and `reset()`; after each
     sweep every frozen-group variable and the non-trainable weights are compared with their start bit for bit;
     `frozen_group_unchanged` is recorded, and a breach gives status `frozen_moved` with no edge. Tests: the defaults
     unchanged (the existing command test, plus a byte comparison of the tiny run's curve and summary, timing aside,
     against the base commit, logged); parametrized over adam, adamw, sgd_momentum, nadam and rmsprop, the frozen
     group bit-identical and the swept group moved; a planted moving frozen group gives `frozen_moved`; `derive_band`
     refuses a mix of `configured` and `frozen` tests.
  2. `--curve {train,eval}` (default `train`): after each `train_step` a second traced function computes the
     objective's total on all training windows with `training=False` and the count of masked terms, changing no state
     the training reads (weights, optimizer slots and counters, the clip-norm variable, the seeded RNGs, the step means,
     the gradient health). Columns `eval_loss`, `masked_train`, `masked_eval`, `ind_logit_move`, `eval_seconds`;
     `smoothed` on `eval_loss`; the SPEC's section 3 rules under `eval` (`non_finite_train`, `masked`,
     `masked_at_start`, the rebound and `plateau`, its status order); v2's rules unchanged under `train`. Tests: `eval`
     against `train` from the same state gives bit-identical loss columns and final weights (CPU); `eval_loss` at steps
     0, 1 and the last equals an independent `model(x, training=False)` loss total; planted curves give each status,
     and a curve that meets both `no_descent` and `min_at_end` comes out `no_descent`.
  3. `band --rule v3` (default: v2's rule): the edges of the SPEC's section 4; j as defined there; L* and U* at full
     precision with their step index, null as defined; the file of section 6 (`version: 2`, the rule block, the v3
     SPEC path and sha256). It refuses mixed identities or sweep settings, two tests on one slice, fewer than 6 tests,
     and writing over a measured file. Tests: j(n) for n = 4 to 20 (none below 6; 9 gives 2, 12 gives 3, 15 gives 4,
     17 gives 5, 20 gives 6); planted bounds and nulls; the refusals; today's `check_lr_band` pointed at a v3 file
     gives no warning.
  4. With any v3 option on, the summary's `spec` and `spec_sha256` name the v3 SPEC; a test pins its sha256
     (b02a7158..., LF bytes). `--pair-seeds` is optional.
  5. The band identity leaves a Config field out of its hash while the field sits at its old-behaviour value (a table
     beside `LR_BAND_EXCLUDED`, or `STORED_CONFIG_FILL`'s rows), so a new field whose default changes nothing keeps
     today's identity, and the same field at another value changes it. Tests plant such a field;
     `INDICATOR_RATIO_FLOOR: 0` and `WINDOW_NORMALIZER: window_relative` are out of the hash at those values. Whether
     v2's identity is reproduced is reported, not required (D-086 withheld v2's band).
  6. The fast suite and ruff; `TESTING_DOCUMENTATION.md` regenerated.
- **source:** NT-404's SPEC (2026-12-05).

### NT-408

**The Binance timed layout serves epoch 1-3 of 14 in every arm: each arm's LR there, before NT-107's stage 3**

- **status:** done (2026-12-06: qa-deep PASS on 3e32e262; merged 0111806c, with the lead's errata in 9df0d59c; the
  lead's fast suite on 251409be: 4364 passed, 1 skipped, ruff clean; CI green on 251409be, run 47560464633). Its hub card
  waits: `results.json` lacks the buy-and-hold rows that a card needs (STATUS "Next"). Was: (2026-12-06 about 00:22)
  **qa-deep PASS on 3e32e262** on all 8 criteria (211k tokens, about 8 minutes; `D:/Разобрать/nt/nt_qa/nt408_qa_scratch/`).
  - QA recomputed every number from the run files: the d_L table, the guards, E_naive and E_cv, the power (0.0298 and
    0.0393 by the noncentral t), all 30 served epochs, the material line, and the GPU budget. It also re-verified the
    window_sigma golden record on its own.
  - Its three P3 findings are the REPORT's errata:
    - the E_cv power with this screen's sd is 0.0355;
    - the 1e-3 cells ran 8-10 hours earlier;
    - the `sec_per_step` definition, in the slow regime.
  - (2026-12-05 about 23:35) **The screen ran.** The REPORT is 3e32e262 on `nt-408`, written by the lead from the
    returned text, because the harness refused the agent's write.
  - **Both arms keep LR 1e-3, and the outcome is "undecided" for both.**
    - No lower LR qualifies. For each arm, a gain of +0.005 is not excluded for at least one candidate.
    - control, 5e-4 against 1e-3: h1 CRPSS +0.0004 [-0.0058, +0.0065]; 2.5e-4: -0.0029 [-0.0143, +0.0085].
    - window_sigma, 5e-4 against 1e-3: +0.0016 [-0.0023, +0.0054]; 2.5e-4: +0.0001 [-0.0014, +0.0016].
    - The guards hold everywhere.
  - **A lower LR serves a later epoch, with no better forecast.** Median served epochs: control 2, 3, 5 and
    window_sigma 1, 2, 3, at 1e-3, 5e-4 and 2.5e-4. The best validation objective gets slightly worse. This reads as
    the network overfitting from its first steps, not as the shared LR overshooting (descriptive).
  - **window_sigma minus control at the chosen LRs:** E_cv +0.0106 [-0.0009, +0.0221] on 5 folds. A 5-fold x 3-seed stage
    3 confirms it with probability 0.039 (E_naive +0.0102 on 7 folds, 0.029). Per-arm LRs do not lift the effect toward
    +0.020.
  - **The material line:** gross edge 0.2-0.7 bps per trade. At 10 bps per side every arm and LR loses 61.5-65.8% per
    10-day block.
  - **Cost:** 5 folds, 20 cells, 130.0 of 150 GPU-minutes (20:39:46 to 22:56:35). `experimenter-maths` used about 112k
    more tokens (749k in all) over about 3 h 10 min.
  - Its finding on the step time (0.65-0.78 s per step against 0.43 in funnel_night_v1) is NT-415.
  - (2026-12-05 about 20:30) **The SPEC is committed alone**:
  `runs/experiments/nt408_arm_lr_s2/SPEC.md`, 2c6e8b62 on `nt-408`, sha256 of its LF bytes
  44c153b678ca1828a1d3bfaebcda0a1c91f358a0c3d9f4043d6f821ca57dd687. Its CPU inputs are in 3c72d194. `experimenter-maths`
  used 537k tokens and about 33 minutes.
  - **The design:** control and window_sigma at main LR 1e-3, 5e-4 and 2.5e-4, with `INDICATOR_LR_MULT` 5.
    - nt107_nt395_s2's 1e-3 cells are reused. A bit-identical wide golden run per arm gates this before any GPU time.
    - Set A's folds -10, -6, -2, -8, -4, -9 and -5: at least 5, 1 seed, the fast path.
    - **The choice rule (per arm, on h1 CRPSS):** a lower LR is chosen when its mean gain is at least +0.005 with the
      lower bound above 0, the direction guard passes, and nothing collapses. With no true gain an arm changes its LR
      in at most 4% of simulated draws.
    - **The budget:** a cap of 150 GPU-minutes, 180 for the item.
    - **The preflight exception:** the one-batch overfit check is calibrated at LR 1e-3 only. If it is the only
      finding at a lower LR, that variant runs with `PREFLIGHT: warn`, flagged in the REPORT.
  - **Accepted by the lead** without a separate qa-deep before GPU time, as NT-404's SPEC was. Why:
    - the reuse is gated by an objective bit-identity check, and the exception is fixed in advance;
    - a stage-2 screen yields a lead, not a verdict;
    - qa-deep verifies the REPORT.
  - **The CPU checks passed** (104ceed9, ff120b48 on `nt-408`; about 41 more minutes and 637k tokens in all).
    - The wide golden run is bit-identical for both arms (466 of 466 arrays each, `nt_exp_s2`'s src against
      `nt_exp_408`'s), so the reuse of the 1e-3 cells holds.
    - The preflight passes for the four new configurations, with one-batch reductions of 0.217-0.303 against 0.11. The
      overfit exception is not needed.
    - The plan has 28 cells.
  - **The GPU screen started at about 21:12**, with a cap of 150 GPU-minutes. ЕКБ and the Tashkent session were told.
  - Earlier (2026-12-05 about 19:25): the SPEC, its pass rule first, by `experimenter-maths` on `nt-408` (worktree
    `D:/Разобрать/nt/nt_exp_408`), with no GPU and no TensorFlow until the lead resumes it for the runs. Input
  from lr_range_v3 (NT-404): the range test cannot bound the indicator LR of today's configuration (F3), and one test's
  main edge carries several grid steps of run noise (F5). Filed 2026-12-05 by the lead, from nt107_nt395_s2's REPORT.
- **priority / type / role:** P2 / research / experimenter-maths (the LR and the training dynamics, D-077); QA: qa-deep
- **area:** `runs/experiments/<name>/` (the pass rule committed alone first)
- **depends on:** nothing for a 3-value sweep; NT-407 if the SPEC uses the range test
- **why:** in nt107_nt395_s2 every cell stopped early, at epoch 7-9 of 14. It served epoch 2 (control, ratio_floor) or
  epoch 1 (window_sigma, 6 of 7 folds): the best validation loss comes after one or two passes over 30 days. Either the
  shared LR (main 1e-3, indicator 5e-3, untested per arm, D-086) overshoots on this layout, or the network overfits from
  the start. NT-107's stage 3 needs each arm's LR either way (OPERATING_MODEL "Each arm's learning rate"), and a better
  LR may lift window_sigma's effect toward the +0.020 at which a stage 3 has power (0.875, `stage3_power.json`).
- **acceptance:**
  1. A stage-2 screen (D-072), its pass rule committed alone first: control and window_sigma, each at three main LRs
     (today's and two others the SPEC names, with the indicator LR's rule stated), 1 seed on at least 5 of set A's folds,
     never the 5 never-scored blocks (nt107_nt395_s2 REPORT, "The folds left for a stage 3"), at most 2.5 GPU-h. Or the
     range test (NT-407) on this layout's training blocks, if the SPEC argues that it fits.
  2. Per arm and LR: the served epoch, h1 CRPSS and direction AUC against today's LR, and the LR the rule chooses. The
     chosen LRs are the ones NT-107's stage-3 SPEC uses.
- **source:** nt107_nt395_s2 REPORT (2026-12-05), "Training length" and the experimenter's findings.

### NT-409

**The backtest's gross figures at a nonzero fee are not the zero-cost results: say so**

- **status:** todo (filed 2026-12-05 by the lead, from nt107_nt395_s2's experimenter; QA: lead-verified unless a number
  changes, D-060)
- **priority / type / role:** P3 / polish / implementer
- **area:** `src/neural_trade/strategy/backtest.py` and `src/neural_trade/strategy/performance.py` (docstrings of
  `sharpe_gross` and `gross_pnl`), tests
- **why:** at 10 bps per side the cost rescore's `sharpe_gross` and `gross_pnl` differ from the cost-0 values and can
  flip sign (control, fold -10: -1.11 against +1.61), because positions are sized on net equity. A reader takes
  "gross" for the zero-cost result. `gross_edge_per_trade_bps` is unaffected.
- **acceptance:** the docstrings (and the strategy-study output's column notes, if it has them) say that a gross figure
  at a nonzero fee is the fee added back on the net path, not the zero-cost result; a test pins the fee-0 equality of
  gross and net and shows the difference at a nonzero fee. A rename only with every consumer listed (notebooks, desk,
  visualization).
- **source:** nt107_nt395_s2 (2026-12-05).

### NT-410

**Close-only configs keep Grappler's arithmetic rewrite on: turn it off for every config, or pin the remaining sums (NT-337's findings)**

- **status:** todo (filed 2026-12-05 by the lead, from NT-337's implementer)
- **priority / type / role:** P3 / bug / implementer-maths; QA: qa-deep
- **area:** `src/neural_trade/utils/seeding.py` (where the rewrite is set per configuration),
  `src/neural_trade/metrics/tf_direction.py`, `src/neural_trade/training/lambda_calibration.py`, tests
- **depends on:** NT-337
- **why:** NT-337 pins the objective's sums under the rewrite, but other sums are still exposed:
  - 12 reorderable `AddN` remain in the close-only test graph and 12 in the epoch-results graph
    (`metrics/tf_direction.py`), so close-only direction metrics could still flip by one ULP (none did in 300
    evaluations);
  - `training/lambda_calibration.py` has its own unpinned `_sum_left` (no reorderable `AddN` was found in its graphs);
  - the pinned sum's order on the GPU was not checked.
  Turning the rewrite off for close-only configs, as for OHLCV, removes every such hazard. The measured train-step cost
  is none: 0.99 of the base on the close-only cell (`runs/impl_logs/nt-337/timing/SUMMARY.log`). Close-only numbers
  change, as NT-337's fix already changed them.
- **acceptance:**
  1. The rewrite is off for every configuration, which is the lead's preference and the implementer's recommendation.
     Or, if the item shows a cost or a reason against it, the remaining sums are pinned as NT-337 pinned the
     objective's.
  2. No reorderable `AddN` in the close-only test, epoch-results and calibration graphs (NT-337's `find_addn.py` scan).
  3. The default network's traced graphs are unchanged against the base, and the golden run verifies (wide record,
     atol 0).
  4. 20 fresh-process runs of the harness tiny cell give one value for every logged key.
  5. D-018: interleaved timing on the close-only and default cells.
  6. The item says which stored runs are close-only, since they no longer reproduce bit for bit.
  7. (From qa-deep on NT-337.) Every process that builds the network sets the rewrite the same way, the preflight's
     subprocesses included. Today paths that never call `set_arithmetic_rewrite`, such as the `--maths-json`
     subprocess, run the default network with TensorFlow's default rewrite on, so they now take the pinned path.
  8. (From qa-deep on NT-337.) If the rewrite stays on anywhere:
     - `losses/functions.py:81-85` must not decide pinned or chain at trace time from a process-global option that
       Grappler applies only at optimization time;
     - the `AddN` scan (`runs/impl_logs/nt-337/addn_reach_lib.py`) must model buffer aliasing. QA's conservative rule
       flags 12 `AddN` in the close-only training graph, 10 of them gradient aggregations that reach every Adam update.
       Whether Slice and Unpack alias there is not established, and no run diverged in 52 fresh processes;
     - until then, soften `utils/seeding.py:39-40`.
- **source:** NT-337's report (2026-12-05), "Found, not done" 1-3 and 6; qa-deep on NT-337, "For the backlog" 1, 3
  and 4.

### NT-411

**The engine test's two trainings of one scenario differ under load: cause not found (NT-337 criterion 4)**

- **status:** todo (filed 2026-12-05 by the lead; it recurs only under load). Note (2026-12-05, NT-414's implementer): a
  tiny lr-range run in graph mode on the CPU flipped one float32 value between processes in 1 of 12 runs, at a step no
  changed code reached, the kind NT-407's QA saw on its base. A graph-mode comparison needs several processes per side,
  or eager mode.
- **priority / type / role:** P2 / bug / implementer-maths (the training path's determinism, D-077); QA: qa-deep
- **area:** to be named by the diagnosis; tests
- **depends on:** NT-337
- **why:** `tests/test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli` compares two
  trainings of one scenario on the CPU. It failed in the slow suite at `-n 8` on fa61730e and on df05b41b, and passes
  alone. NT-337 showed its network runs with the rewrite off and ruled out a reorderable `AddN` (GRU loop bodies
  included), wall-clock logic (only tqdm reads the clock), runner threads, preflight state (subprocesses) and BLAS
  threading (OpenBLAS, fixed thread count). So something else in the CPU training depends on scheduling under load,
  and engine runs may not reproduce bit for bit on a loaded machine.
- **acceptance:**
  1. A reproduction under load that keeps both stores (`runs/impl_logs/nt-337/engine_repro.sh`), within the memory rule
     (RUNBOOK "Traps on this machine": commit under 35 GB before a full suite).
  2. `diff_stores.py` names the first quantity that differs (index rows, scores, per-epoch metrics), and the item names
     the op or code path behind it.
  3. A fix with a test that fails on the base under the same load, or a record of what was ruled out, for the lead to
     decide.
- **first lead (qa-deep on NT-337):** run the conservative, aliasing-aware `AddN` scan on the default network's
  gradient aggregations: QA's rule flags 10 such sums in the close-only graph. The failing condition, the slow suite at
  `-n 8`, was never reproduced: the test passed 8 of 8 under lighter loads.
- **source:** NT-337's report (2026-12-05), criterion 4 and "Found, not done" 4; qa-deep on NT-337.

### NT-412

**lr-range v3 follow-ups: an inactive field in the band identity, a frozen weight at -0.0, accumulators across sweeps (NT-407's report)**

- **status:** todo (filed 2026-12-05 by the lead, from NT-407's implementer; QA: qa-deep, the identity is a maths rule)
- **priority / type / role:** P3 / polish / implementer-maths
- **area:** `src/neural_trade/training/preflight.py` (`lr_band_identity`), `src/neural_trade/experiments/lr_range.py`,
  tests
- **depends on:** NT-407
- **why and acceptance, per point:**
  1. `WINDOW_SIGMA_FLOOR` enters the band identity although it does nothing under `WINDOW_NORMALIZER: window_relative`,
     so changing its default would silence every band. Drive the identity's exclusions from the fields' census-verified
     `inactive_when` rules (NT-325), or add such fields to the old-values table; a test with a planted inactive field.
  2. The frozen-group check compares bytes, so a frozen weight at -0.0 that an LR-0 update turns into +0.0 would read as
     `frozen_moved` (none occurred). Compare by value with the sign of zero ignored, or report `max_abs_change` 0 as
     unchanged; a test.
  3. The model's epoch accumulators add up across a test's sweeps, because `reset()` does not zero them. Nothing reads
     them and the curve is unaffected; zero them in `reset()` or say so in its docstring.
  4. (qa-deep on NT-407.) The band file's `steps_per_decade` comes from the sweep grid, so on a grid other than 20 the
     check's 1.5 steps would not be the SPEC's `20 log10(ratio)`. Write 20, or refuse a grid other than 20 for
     `--rule v3`; a test.
  5. (qa-deep on NT-407.) The frozen check after the sweep cannot see a nonzero LR below about 1e-8 on the indicator
     logits (the updates round away), so it rests on the spy test that pins the LR variable at +0.0. Keep that test,
     and say so in the check's docstring.
  6. (lr_range_v3 F2, an idea for a v4 SPEC, not a code change now.) A step the finite-gradient guard zeroes at a high
     LR is a sign of instability, but v3's rules see a divergence only in the curve. Test 9's main sweep had 4 such
     steps at LR 0.50-1.0 with a finite loss. A v4 rule could count a guard-zeroed step as a divergence. It would not
     have changed v3's band, because `U*` is null either way.
  7. (NT-414's implementer.) `check_lr_band`'s version-1 path computes `factor = lo / value`, which would raise on an
     LR or `INDICATOR_LR_MULT` of 0. Config validation forbids both, and the version-1 path must behave as before, so
     this is only a guard to add if the path is ever touched.
  8. (qa-deep on NT-404.) A measured band file with no `version` key used to be checked by v2's rule; since NT-404
     point 3 it gets an "unusable" warning. No such file exists: the measured v1 file of 6eb550a8 has `version: 1`.
     Treat a missing version as 1, or state the behaviour in RUNBOOK; a test.
  9. (qa-deep on NT-404.) `metric_variables` finds only the guard counter on the default model, because the
     `_step_means` Mean metrics are not among its non-trainable weights. Nothing is lost, but the docstring's "epoch
     accumulators" example does not apply to the default model: reword it.
- **source:** NT-407's report (2026-12-05), "Found, not done" 1, 4 and 5; qa-deep on NT-407; lr_range_v3 F2; NT-414's
  implementer.

### NT-413

**Machine-stopped runs: a signal for a configuration the machine stops every time, one row per trial for raw readers, the runner's flag, a resume log (NT-399 batch follow-ups)**

- **status:** todo (filed 2026-12-05 by the lead, from the NT-399 batch's implementer and its `qa`; QA: `qa`)
- **priority / type / role:** P3 / bug / implementer
- **area:** `src/neural_trade/experiments/screen.py`, `src/neural_trade/experiments/stability.py`,
  `src/neural_trade/experiments/runner.py`, `src/neural_trade/training/preflight.py`, tests
- **depends on:** NT-399, NT-400, NT-401
- **why and acceptance, per point:**
  1. (`qa`.) A configuration whose own census runs out of memory every time, a very large model for example, is
     classified as the machine's on every attempt. The screen re-runs it on every resume and never records it done,
     and the harness never makes it a verdict. Count repeated machine stops per trial or case, and after the second one
     record an outcome of its own ("stopped by the machine twice") that the reader sees; a test.
  2. (`qa`.) `results.jsonl` can now hold two rows with one `trial_key`. A raw reader that skips `merge_results` counts
     the trial twice; today only `scripts/presentation/extract.py:258` and `extract_math.py:56` read raw rows, of old
     screens. State it in the file's documented format, or make raw readers go through `merge_results`.
  3. (The implementer.) The runner's `result.json` error carries no `infrastructure_error` key, so the harness relies on
     `preflight.json` or the message text. Add the flag in `experiments/runner.py` from `exc.record`; a test.
  4. (The implementer.) `run_screen` logs how many machine-blocked rows a resume will re-run.
  5. (The implementer.) On the census failure path, a finished maths judgement is kept but not cached, so the next run
     computes it again. Keep "a failed census is never cached" unless the item shows that caching the maths entry is
     safe; record the choice.
- **source:** the NT-399 batch's implementer report and `qa` (2026-12-05).

### NT-414

**The lr-range frozen check counts a metric's counter as a frozen variable: a sweep with a guard-zeroed step reads `frozen_moved`**

- **status:** done (2026-12-05: qa-deep PASS on 0ee8ad42; merged 13b582ef, with the lead's follow-ups in 335b899e; the lead's fast suite on 00cba27d: 4364 passed, 1 skipped, ruff clean; CI green on 00cba27d, run 47552106217; merged through `nt-404`). Test 9's deterministic GPU re-run on this code
  equals the stored run bit for bit (NT-404).
  - (2026-12-05 about 20:30) **Implemented** with NT-404 point 3 on `nt-414` (code ecc3b4c6;
  head d4aa6024 adds logs only). `implementer-maths` used 544k tokens, 146 tool calls and about 62 minutes; logs are in
  `runs/impl_logs/nt-414/`. qa-deep follows in one call with NT-404's measurement and band file, after test 9's re-run on
  this code.
  - The implementer reports every criterion met.
    - `lr_range.metric_variables(model)` finds metric variables by ownership. On the default model 4 of the 5
      non-trainable weights are compared, and the guard counter is left out.
    - The record adds `n_metric_variables`, `metric_variables` and `metric_variables_changed`.
    - 4 planted tests fail on the base.
  - **Criterion 3: equal to the base, with one flip.**
    - v2 mode in graph mode: 4 of 4 runs equal. v3 options in eager mode: 4 of 4 equal.
    - v3 options in graph mode: 11 of 12 equal. One branch run flipped `grad_norm_main` by 1-2 float32 ulps at main
      step 11, in steps where no changed code runs; RUNBOOK already records this kind of flip for the base.
    - Test 9's deterministic GPU re-run is the stronger check: its curve must equal the stored one bit for bit.
  - Fast suite on ecc3b4c6: 4364 passed, 1 skipped; ruff clean.
  - Started 2026-12-05 about 19:25 from bda93c77, batched with NT-404 point 3. Filed 2026-12-05 by the lead, from
    lr_range_v3's F1.
- **priority / type / role:** P2 / bug / implementer-maths (the LR range test, D-077); QA: qa-deep
- **area:** `src/neural_trade/experiments/lr_range.py` (`_ModelSweep.snapshot`, `frozen_check`), `tests/test_lr_range.py`,
  RUNBOOK "LR range test"
- **depends on:** NT-407
- **why:** in lr_range_v3, test 9's main sweep (2021-01-01, seed 8) reads `frozen_moved`. The cause is in
  `_ModelSweep.frozen_check` (lines 1009-1027 at d2122560), which folds every `model.non_trainable_weights` entry into
  `unchanged`. That includes `total:0`, the variable of the `nonfinite_grad_steps` Sum (`training/custom_model.py:467`,
  updated at `:1101` on every step the guard zeroes).
  - The counter moved on 4 guard-zeroed steps at LR 0.50-1.0. No frozen weight moved: 54 indicator logits, `n_changed` 0.
  - The v3 SPEC (section 2) defines the check over the frozen group's variables.
  - The wrong status removes test 9's edges, so the band's main `L*` would read 5.01e-4 instead of the SPEC's 6.31e-4.
- **acceptance:**
  1. `frozen_check` compares the frozen group's variables, and the model's non-trainable weights other than metric
     variables, bit for bit as today. Metric variables are those of every `tf.keras.metrics.Metric` the model tracks,
     found by ownership, not by name. The record lists the metric variables left out, and the ones among them that
     changed, for reading only.
  2. Planted cases, each test failing on the base:
     - a guard-zeroed step (a non-finite gradient with a finite loss) in a frozen sweep moves the counter, and the status
       is not `frozen_moved`;
     - a real move of a frozen variable gives `frozen_moved`;
     - a real move of a fitted statistic (a non-trainable weight that is not a metric's) gives `frozen_moved`.
  3. A tiny range test's curve and summaries are byte-identical to the base in graph mode, apart from the frozen
     record's new keys; timing, the run id and the code sha are masked.
  4. The docstrings and RUNBOOK "LR range test" say what the check compares.
- **source:** lr_range_v3 REPORT (2026-12-05) F1, on `nt-404` 9b5412b5.

### NT-415

**The Binance timed layout's epoch takes about 30-40% longer than on 2026-12-01: attribute it (D-018)**

- **status:** done (2026-12-06, lead-verified from the cells' `metrics.jsonl`). The REPORT is 6b2df88b on `nt-415`,
  written by the lead from the returned text, and the branch is merged as 709a75f1. `experimenter` used 257k tokens,
  62 tool calls and about 57 minutes, and about 30 of its 60 GPU-minutes.
  - **The code is not the cause.** The 2026-12-01 code (006d0d20) ran tonight at 27.9 and 33.2 s per epoch on the same
    fold -4 cell that trained at 18.4-19.3 s on 2026-12-01. Today's code ran at 28.3-32.2 s; the lead re-read each run.
  - **The monitor is not the cause either:** it costs 0.18 s per epoch, about 0.6%.
  - **The machine has two regimes about 1.6x apart:** fast on 2026-12-01 and in the afternoon of 2026-12-03; slow on
    2026-11-27 and from 2026-12-04 01:00. The GPU ran at full clocks with no throttle, 45-52% busy.
  - **Candidate cause, unverified:** the GPU's PCIe link stays at gen 1 x8 under load (max gen 4 x16). The lead read gen 1
    x8 at idle on 2026-12-06.
  - **Next:**
    - question N (a reboot, then a 5-GPU-minute check);
    - NT-416 (record the regime with every run);
    - no code fix and no bisection;
    - NT-336 only in the fast regime.
  - Started 2026-12-05 about 23:20; filed by the lead from NT-408's REPORT and the stored run files.
- **priority / type / role:** P1 / bug (D-018) / experimenter (a timing run); QA: lead-verified from the run files,
  unless a fix changes a number
- **area:** `runs/experiments/nt415_epoch_time/`; a fix, if one is needed, becomes its own implementer item
- **depends on:** nothing
- **why:** steady epochs (after epoch 0) of the default network on this layout (batch 1024, 43 steps per epoch, the fast
  path) take longer than they did.

  | period | code | machine | steady epochs |
  |---|---|---|---|
  | 2026-12-01, funnel_night_v1 | 006d0d20 | quiet | 18.6-25.8 s |
  | 2026-12-05 morning, nt107_nt395_s2 | | loaded | 27-35 s |
  | 2026-12-05 evening, nt408_arm_lr_s2 | | quiet | 27-33 s; one cell's epochs 6-10 at about 33 s |

  - `status.json`'s `sec_per_step` is the last epoch's value only (0.43 against 0.77), which overstates the gap.
  - The configurations differ in the fields added since: `MONITOR_MODE: on` with thresholds v2, `PREFLIGHT: block`, and
    two inactive switches.
  - 57 commits touched the training path since 006d0d20. The training monitor (NT-327, NT-333) works at every epoch end.
  - Every per-batch callback declares `_supports_tf_logs`, except `JsonlEpochLogger`, whose hook predates 2026-12-01.
- **acceptance:**
  1. A timing run on a quiet machine, one cell (nt107_nt395_s2's control, fold -4, seed 0), fresh processes, interleaved,
     at least 2 repeats per arm:
     - (A) today's code with `MONITOR_MODE: on`;
     - (B) today's code with it off;
     - (C) 006d0d20's code.
  2. Per arm: the epoch seconds after the first epoch, split into steps and the epoch end where the files allow, and the
     GPU's clocks, power and throttle reasons during the runs.
  3. The attribution (code or machine; the monitor or not), and the next step: a fix item, or a bisection with its GPU
     estimate.
  4. At most 60 GPU-minutes.
- **source:** nt408_arm_lr_s2 REPORT (2026-12-05), "Not verified"; the lead's comparison of `metrics.jsonl` epoch times.

### NT-416

**Record the machine's GPU regime with every GPU run: the PCIe link under load and a synced-call latency (NT-415)**

- **status:** done (2026-12-09; CI green on cbd93844, run 48127972521: the full fast suite on this code). `implementer` (Opus 5.5 medium) on `nt-416` b2f81b57,
  8bf0a728 (a hygiene fix: the log helper records its own failure), d96c5ea6 (logs); merged b4592e61.
  - **What it does:** `utils/gpu_regime.py`, called once from `RunContext.create` (`run_context.py:76`), writes
    `env.json["gpu_regime"]`: the PCIe link read by `nvidia-smi` while tiny synced GPU calls run (a second reading when
    the first finds P5 or deeper), and the synced-call latency, each with `taken_utc` and `method`. A CPU run records
    `no_gpu`, a failed reading `partial` or `failed` with its error, `NT_GPU_REGIME=off` `skipped`. RUNBOOK "GPU rules"
    has "Reading a run's GPU regime".
  - **`qa` (Opus 5.5 medium, 155k tokens, about 2 h 1 min) PASS on d96c5ea6, criteria 1-4:** stubbed busy and idle
    samples; 8 planted failures, none fails the run; no random ops (the digest of `random`, `np.random`, TF random and a
    2-epoch fit is identical with and without 50 synced calls, and a mutant changes it); cost 0.69-0.70 s per run with
    the real `nvidia-smi`, about 3.3 s on a hung one (the timeout), never per step; 21 tests; the RUNBOOK one-liner
    runs. `golden_run.py verify --setup wide`: equal (466 arrays; the change is off that path).
  - **Not checked by QA:** a full fast suite (the memory gate never opened in 90 min, NT-356 on the GPU). QA ran the 841
    non-slow tests of the 29 files that touch `RunContext`, `env.json` or the module: all pass. The implementer's suite on
    b2f81b57: 4383 passed, 1 hygiene failure, fixed in 8bf0a728 and re-run. The merged src and tests equal d96c5ea6, so
    the lead ran no suite of its own and CI is the full fast suite on this code. Real hardware: the GPU leaving P8
    within 0.3-0.6 s is not shown (the cost run stubs the call); NT-419 checks it.
  - Follow-ups: NT-419 (P2), NT-420 (P3). Was: in-progress (2026-12-08 about 20:50, D-087); todo (filed 2026-12-06 by
    the lead, from NT-415)
- **priority / type / role:** P2 / infra / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/run_context.py` or the `env.json` writer, `src/neural_trade/training/preflight.py`
  (its record), tests, RUNBOOK
- **depends on:** nothing
- **why:** NT-415 found two regimes of this machine about 1.6x apart, and no run records which one it ran in. `env.json`
  holds no hardware state, so a timing (D-018) or a GPU budget cannot be read against its regime.
- **acceptance:**
  1. Every GPU run records the GPU's PCIe link generation and width, read while the GPU is busy (the idle link drops to
     gen 1), and the latency of a tiny synced GPU call, in `env.json` or the preflight record. Each reading carries its
     time and how it was taken.
  2. A CPU run records that there is no GPU, and recording never fails a run: a failed reading is written as such.
  3. The cost is stated: at most about 1 s per run, never per step.
  4. Tests with a stubbed `nvidia-smi` and a stubbed GPU; RUNBOOK "GPU rules" says how to read a run's regime.
- **source:** NT-415's REPORT (2026-12-05), next step 2.

### NT-417

**The timed layout serves epoch 1-3: does more training data or a capacity or regularisation change lift the forecast? (funnel stage 2)**

- **status:** in-progress (2026-12-08 about 21:40): **the SPEC is committed alone** (`runs/experiments/nt417_overfit_s2/SPEC.md`,
  b776b820 on `nt-417`, sha256 cfdcc19e07561dc286b857cd3793b2472c4b65a965bbaf135940fa379b31ebd5; CPU inputs fa798aaa),
  accepted by the lead without a separate QA before GPU time, as for NT-404 and NT-408.
  - **The arms:** `train90` (3x the training data, 7 folds) and `compact` (no attention, mean pooling: 19.4% fewer
    weights, 9 folds) as the core; `train60` as a tail.
  - **The primary is `crpss_c`,** every arm scored against control's 30-day `const_var` of the same fold (NT-418: the
    stored CRPSS would credit a longer block with +0.024 to +0.040 for nothing).
  - **The lead's readings:** GPU time is the sum of the cells' walls (OPERATING_MODEL: "the sum over all runs"), at most
    180 minutes, so `train60` does not run unless the core leaves room. The CPU steps and the runs start after NT-356.
  - (2026-12-08 about 20:50) The SPEC by `experimenter-maths` on `nt-417` (worktree `D:/Разобрать/nt/nt_exp_417`). Filed
  2026-12-08 by the lead, from NT-408's reading.
- **priority / type / role:** P2 / research / experimenter-maths; QA: qa-deep
- **area:** `runs/experiments/<name>/` (the SPEC committed alone first); existing Config knobs only
- **depends on:** NT-408
- **why:** NT-408 (`nt408_arm_lr_s2`) found the network served at epoch 1-3 of 14 at every LR, with the validation
  objective worsening after it, and lower LRs only delaying that point. The reading, descriptive: the network overfits
  from its first steps. More data or less capacity is the direct test.
- **acceptance:**
  1. A stage-2 SPEC committed alone before any run: at most 3 arms besides control, from existing Config knobs, for
     example a longer training block or a capacity or regularisation change; at least 5 of set A's folds; 1 seed; never
     the lockbox or the 5 blocks kept for a stage 3; the pass rule; at most 3 GPU-hours.
  2. Per arm: h1 CRPSS against control with its interval, direction AUC, the served epochs, and the material line at 0
     and 10 bps per side.
  3. What a pass would mean for the default network or for a stage 3.
- **source:** nt408_arm_lr_s2 REPORT (2026-12-05), "What the LR does on this layout".

### NT-418

**A stored CRPSS against `const_var` moves with the training block: comparisons across block lengths need a fixed reference**

- **status:** todo (filed 2026-12-08 by the lead, from NT-417's SPEC, section I)
- **priority / type / role:** P2 / bug / implementer-maths (a metric, D-077); QA: qa-deep
- **area:** `src/neural_trade/evaluation/baselines.py`, the scorer, the comparator, tests
- **depends on:** nothing
- **why:** `const_var` is fitted on the training block. A study that changes the training block's length or position
  therefore changes the CRPSS denominator as well as the model. NT-417's SPEC measured it: with the 60- or 90-day
  `const_var`, control's own h1 CRPSS rises by +0.024 (60 days) and +0.040 (90 days) on average, above the +0.010
  minimum effect of NT-107. Any comparison across block lengths that reads the stored `h1/variance/crpss` is biased.
- **acceptance:**
  1. The scorer records the reference's fitting block with every CRPSS, and the comparator refuses, or rescores, a
     comparison whose arms' references differ (a test with two block lengths).
  2. A way to score an arm against a fixed reference (for example the control's), as NT-417's `crpss_c` does by hand.
  3. A list of the stored studies that compared arms with different training blocks, each checked.
- **source:** NT-417 SPEC (2026-12-08), section I.

### NT-419

**The GPU regime record says `ok` when both samples found the GPU idle: flag an unloaded reading, and check on the real GPU that the warm-up reaches P0-P2**

- **status:** todo (filed 2026-12-09 by the lead, from NT-416's QA)
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/utils/gpu_regime.py`, `tests/test_gpu_regime.py`, RUNBOOK "GPU rules"
- **depends on:** NT-416
- **why:** `gpu_regime.py:205-212` records `status: "ok"` when both samples read the GPU at P5 or deeper. The link is then
  an idle reading: gen 1 on a fast-regime machine looks like the slow regime unless the reader checks `pstate`, which is
  the confusion NT-416 exists to remove. NT-416's cost run stubbed the GPU call, so no real run has shown that 0.3-0.6 s of
  tiny calls lifts the card to P0-P2.
- **acceptance:**
  1. A record whose final sample is at P5 or deeper says so in a field a reader cannot miss (`loaded: false`, or status
     `partial` with the reason), and `describe()` prints it; a test with stubbed idle samples.
  2. One real GPU run on this machine (the next experimenter run is enough) records its `gpu_regime`, cited by run id:
     its pstate, its link, and the reading's cost. If the card stays idle, the warm-up is lengthened or changed until a
     real run shows P0-P2, with the cost still at most about 1 s.
- **source:** QA of NT-416 (2026-12-09), backlog note 1.

### NT-420

**GPU regime record follow-ups: a warm-up failure aborts the link reading, `describe()` drops a top-level error, price-only cells pay the reading, a default bound at definition**

- **status:** todo (filed 2026-12-09 by the lead, from NT-416's QA)
- **priority / type / role:** P3 / bug / implementer; lead-verified
- **area:** `src/neural_trade/utils/gpu_regime.py`, `src/neural_trade/experiments/run_context.py`, `tests/test_gpu_regime.py`
- **depends on:** NT-416
- **acceptance:**
  1. A synced call that fails partway through the warm-up (`gpu_regime.py:176-180, 197-201`) no longer aborts the PCIe
     reading: the link is still read and the call's error is recorded under `synced_call`, not `pcie` (QA's case "call
     fails after 20 calls" ended `failed` though `nvidia-smi` worked).
  2. `describe()` (`:250-259`) prints a top-level `error` when listing the GPUs failed, and no "synced call not read us".
  3. A cell that trains no network (`train: False`) skips the reading (about 0.7 s and a GPU context today,
     `run_context.py:76`), recorded as `skipped` with the reason.
  4. `smi_timeout_s` reads `SMI_TIMEOUT_S` at call time (`:126` binds it at definition).
  Each with a test.
- **source:** QA of NT-416 (2026-12-09), backlog notes 2-5.

### NT-421

**`grad_share_low` on the default network measures how far the zero-initialised direction kernel has grown by step 50: judge it from a later probe, and widen v5's held-out set**

- **status:** in-progress (2026-12-09 about 03:25, D-087): the SPEC only, by `experimenter-maths` on `nt-421` (worktree
  `D:/Разобрать/nt/nt_exp_421`), no TensorFlow; its runs follow NT-417 on the GPU. Was: todo (filed 2026-12-09 by the lead,
  from NT-356's REPORT, follow-ups 1 and 2)
- **priority / type / role:** P2 / research / experimenter-maths (thresholds from run statistics); QA: qa-deep
- **area:** `runs/experiments/<name>/` (SPEC first), a new frozen thresholds file (D-064); a monitor change, if any, is an
  `implementer-maths` item first
- **depends on:** NT-356
- **why:** in 14 of 15 healthy cells v5's `grad_share_low` was set by dir's trunk share at the first probe (step 50).
  That share is exactly 0 at step 0 because `DIRECTION_DEEP_ZERO_INIT` (D-073) starts the deep direction kernel at zero,
  and grows to about a third by step 300. So the detector reads an initialisation transient: a smaller `PROBE_EVERY` or a
  lower LR would likely fire it on healthy runs (not measured). v5's held-out check has m = 3 (a 70.8% upper bound).
- **acceptance:**
  1. A SPEC, committed alone, chooses how `grad_share_low` is judged on this network (for example from the second probed
     epoch on, or a per-epoch bound) and states the held-out size needed for a 5% budget, with its GPU time.
  2. The measured rule's healthy false-alarm rate on held-out cells, with its interval, at the SPEC's m; at least one
     run at a smaller `PROBE_EVERY` or a lower main LR shows whether the transient fires.
  3. The resulting file is frozen alone; whether v5 or its successor is registered by name stays the lead's decision.
- **From qa-deep on NT-356 (2026-12-09):**
  - (P2) v5's `binance_timed` match keys (`configs/monitor_thresholds_v5.yaml:39-56`) include neither `PROBE_EVERY`, the
    LR nor `DIRECTION_DEEP_ZERO_INIT`. Registering v5 by name or as a default is gated on this item: skip the first probed
    epoch for `grad_share_low`, or add those keys.
  - (P3) The SPEC's claim that a smaller `PROBE_EVERY` makes `grad_share_high` fire less is unsupported too: coherence's
    share is largest early (0.473 at step 50). The probe runs after the update at `iterations % N == 0`, so no probe sees
    step 0.
  - (P3) `oos_eval.py`'s "epoch-1 validation loss" is index 1 (the second epoch) and equals the served loss in 11 of 15
    pairs, so its two Wilcoxon tests are near-duplicates; a study driver should log a manual stop as such, not as an
    infra failure (`driver_log.txt` 21:38:17).
- **source:** NT-356 REPORT (2026-12-09), "What this cannot show" and follow-ups 1-2; qa-deep on NT-356.

### NT-422

**Parallel GPU cells: refuse or cap a pair whose TensorFlow pools exceed the card, and stop on a step-rate collapse, not only on error signatures**

- **status:** done (2026-12-09, D-087): **`qa` (Opus 5.5 medium, 164k tokens, about 11 min) PASS on 43a95d50**, all three
  criteria and the `gpu_regime` refactor neutral (`parse_smi` old and new identical on 11 stub outputs); 90 tests passed
  (sweep, gpu_regime, the item's file, slow included); 4 mutations caught; the 9,435 MiB per cell recomputed from
  monitor_v5's `cells_wall.tsv`. Merged 7bfb5ea9; CI green on abf662ea (run 48158874299). QA's findings: NT-424. `implementer` on `nt-422`. Built (implementer, Opus
  5.5 medium, 283k tokens, about 36 min): 8009dea8, logs 43a95d50. `experiments/gpu_parallel.py`: refusal when N x per-cell
  need + memory in use exceeds the card; a step-rate watch (1/N of a lone cell for 120 s, epoch 0 skipped) that drops the
  sweep to one trial; `parallel_by_layout.json` (reference 3, binance_timed 1). Fast suite 4416 passed. `qa` running.
  Implementer's notes for later: today's OHLCV reference cell memory is unmeasured (2,731 MiB predates D-047); a searched
  BATCH_SIZE is checked against the base layout's need; study drivers outside the engine get no automatic guard. Was: todo
  (filed 2026-12-09 by the lead, from NT-356's REPORT, deviation 1 and follow-up 3)
- **priority / type / role:** P2 / infra / implementer; QA: `qa`
- **area:** the experiment runner's parallel launch (`--parallel`, `--claim-cells`), the GPU check
  (`src/neural_trade/experiments/`), RUNBOOK "GPU rules", tests
- **depends on:** nothing
- **why:** two cells of the Binance timed layout each took a 9,404 MB TensorFlow pool on the 12,282 MiB card. No
  out-of-memory error was raised (likely the Windows driver's system-memory fallback); each cell ran at about half speed,
  and the study's failure signatures did not see it. `parallel_n.json` (NT-035) predates D-047 and was measured on the
  reference layout only.
- **acceptance:**
  1. Before launching N > 1 cells, the launcher compares N times the per-process GPU memory a cell needs (measured, or
     TensorFlow's pool size) with the card's memory and refuses, or sets a per-process memory limit that a test shows
     takes effect; the choice and its rule are in RUNBOOK.
  2. While cells run, a step-rate collapse (for example below half of a lone cell's rate for a set time) is recorded and
     stops further parallel launches; a test with stubbed readings.
  3. The allowed N is recorded per layout, not one global N.
- **source:** NT-356 REPORT (2026-12-09).

### NT-423

**Screen output checks: their GPU cost per trial, a probe forward pass that is not repeatable on the CPU, and the thresholds file's off switches (NT-358's QA)**

- **status:** todo (filed 2026-12-09 by the lead, from `qa` on NT-390 and NT-358)
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/screen.py`, `src/neural_trade/training/monitor.py` (`build_output_probe`),
  `tests/test_screen_preflight.py`, RUNBOOK "Screen mode"
- **depends on:** NT-358
- **acceptance:**
  1. The output checks' cost per trial is measured on the GPU on `example_6h` (wall about 21 s per trial), fresh and
     grouped, and reported; if a fresh trial pays more than about 10%, the probe is built once per process or shares the
     forward pass with `_direction_auc`.
  2. The probe's forward pass on the CPU differs in about the 7th digit between two calls on the same input (QA's
     `nt390_scratch/probe_same_process.py`). Find the cause or make the exact comparison in
     `test_screen_preflight.py:150-153` tolerant at a stated tolerance, so it cannot flake.
  3. The checks honour, or state that they ignore, a thresholds file's `enabled: false` and `MONITOR_MODE: off`
     (`screen.py:901-956`); `apply_rules` records a missing `output_checks` while the rule is on instead of passing
     silently (`screen.py:1430`).
  4. RUNBOOK lines 726-731: the committed screens ran before NT-036's counters, with silent masks that left no trace;
     the text says so instead of reasoning from today's CRPS behaviour.
- **source:** `qa` on NT-390 and NT-358 (2026-12-09).

### NT-424

**The parallel-cell guards under a real default sweep: the lone-cell baseline, a searched BATCH_SIZE, today's reference cell memory, and the 1/N line (NT-422's QA)**

- **status:** in-progress (2026-12-09, D-087): criteria 1, 2, 4 and 5 by NT-422's `implementer` (resumed) on `nt-424`
  (worktree `D:/Разобрать/nt/nt_424`); criterion 3 waits for the experimenter. Built (365k tokens in all for NT-422 and NT-424, about
  1 h 9 min for this item): 52b6d4cc, logs 3980628d. A lone-cell baseline of the trial's own setup (parallel and
  1-epoch runs skipped, else a batch-scaled estimate, else no watch); memory re-checked per batch of trials at its largest
  batch (a batch that does not fit is split); the collapse line at 1.5x; finished cells drop out; the record carries a
  history. Tier 1 478 passed, neighbours 186 passed; the full fast suite not run (gate closed).
  **`qa` (Opus 5.5 medium, 177k tokens, about 15 min) PASS on 3980628d** for criteria 1, 2, 4, 5 and 3's record part: 102
  tests passed, 6 mutations caught, RUNBOOK's batch limits (349, 524) and NT-035's 0.95x/1.06x/10% recomputed. Merged
  locally 18e0cb02; pushed after the lead's fast suite on the merged tree. Open: criterion 3's GPU measurement
  (experimenter). QA's findings: NT-425.
  Implementer's notes: baselines not matched by GPU regime; a study driver's own parallel cells leave no mark; a
  `BATCH_SIZE` given as `choices:` raises TypeError in `Sweep._probe` (said to predate this item). Was: todo (filed 2026-12-09 by the lead, from
  `qa` on NT-422)
- **priority / type / role:** P2 / bug / implementer (criterion 3's measurement: experimenter); QA: `qa`
- **area:** `src/neural_trade/experiments/sweep.py`, `src/neural_trade/experiments/gpu_parallel.py`,
  `runs/experiments/gpu_measurements_v1/parallel_by_layout.json`, tests, RUNBOOK "GPU rules"
- **depends on:** NT-422
- **why:** QA showed that the guards hold as written but can miss under a real default sweep:
  - the step-rate baseline is the newest same-setup run in the index (`sweep.py` `_sec_per_step`), which can be one of the
    sweep's own slowed parallel cells on `--resume`, or a run whose last epoch is epoch 0;
  - the default search space varies `BATCH_SIZE` 128-1024 around the base 256, but the memory check and the baseline use
    the base config only;
  - the reference entry's 2,731 MiB per cell predates D-047's OHLCV input;
  - the 1/N line does not fire at NT-356's own slowdown (about 1.85x at N = 2).
- **acceptance:**
  1. The baseline is a lone cell of the trial's own setup (batch included), excluding the sweep's parallel cells and
     epoch 0; a test with a resumed sweep and one with a searched batch.
  2. The memory check covers the search space's largest `BATCH_SIZE` (re-checked per batch of trials, or refused up front).
  3. Today's reference cell memory is measured (one lone cell and one N = 2 pair, a few GPU-minutes, experimenter) and
     the record updated, with the old number kept in its history.
  4. The collapse line is stated against the incident it must catch (NT-356's 1.85x); either a lower line with its
     false-alarm reasoning, or RUNBOOK says why 1/N is kept and what covers the gap.
  5. (P3) A finished cell stops counting toward the hold; a flat record passed with `--parallel-record` does not add the
     desktop reserve twice; `--resume` of an N > 1 sweep started under the old global record says why it is refused.
- **source:** `qa` on NT-422 (2026-12-09).

### NT-425

**Sweep baselines: a resumed pre-NT-424 sweep's old trials read as lone, study drivers' parallel cells leave no mark, baselines across GPU regimes (NT-424's QA)**

- **status:** in-progress (2026-12-09 about 03:25, D-087): `implementer` (NT-422's, resumed) on `nt-425` (worktree
  `D:/Разобрать/nt/nt_425`). Built (210k tokens in this resumed run, about 32 min): b2aeea03, a23346bf, logs 79ab95e1.
  A trial without `parallel_runs` in a sweep with any N > 1 launch counts as parallel; `env.json["parallel"]` from
  `NT_PARALLEL_CELLS` (the launcher sets it; unmarked runs count as lone); baselines of the same PCIe link state, else
  marked unknown; a categorical `BATCH_SIZE` plans with its smallest choice. Tier 1 779 passed, 5 mutations caught; the
  full fast suite not run. `qa` running. Was: todo (filed 2026-12-09 by the lead, from `qa` on NT-424)
- **priority / type / role:** P2 / bug / implementer; QA: `qa`
- **area:** `src/neural_trade/experiments/sweep.py` (`parallel_cells`, `lone_sec_per_step`, `_probe`),
  `src/neural_trade/experiments/gpu_parallel.py`, the run record (`env.json`), tests, RUNBOOK "GPU rules"
- **depends on:** NT-424
- **acceptance:**
  1. In a sweep with any launch above N = 1, a trial without `parallel_runs` counts as parallel, per trial, also after a
     `--resume` (QA's `D:/Разобрать/nt/nt_qa/nt424_scratch/mixed_sweep.py` reads all five trials as parallel). Latent today:
     no sweep exists.
  2. Cells trained in parallel outside a sweep (a study driver, as NT-356's pair under D-087) carry a mark in their run
     record, and `lone_sec_per_step` skips them; the drivers in RUNBOOK are told to write it.
  3. (P3) Baselines are taken from runs with the same `gpu_regime` link state (NT-416) when one exists, else the event
     says the regime is unknown.
  4. (P3) A categorical `BATCH_SIZE` (`choices:`) no longer raises TypeError in `Sweep._probe` (`sweep.py:1027`, since
     8bd725ef); the docstring and RUNBOOK point 6 say NT-356's 1.85x is an epoch-0 ratio, the steady-state slowdown
     inferred.
- **source:** `qa` on NT-424 (2026-12-09).

## Done log

Items closed at earlier milestone reviews: the remediation plan's phases 0, A (M1, M2, M4), B and C, and
the notebook review rounds (see [STATUS.md](STATUS.md) and `git log`).
