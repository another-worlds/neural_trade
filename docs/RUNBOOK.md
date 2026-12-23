# Runbook

How to run everything, and the traps of this machine. Commands were verified on 2026-09-25 unless
marked otherwise. Run them from the repository root. The repository was at `D:/nt/neural_trade` from
2026-09-28 (D-030, see the last section); **since 2026-11-27 it is at `D:/Разобрать/nt/neural_trade`**, so read every
`D:/nt/...` path here as `D:/Разобрать/nt/...` (STATUS question A asks whether it stays). Commands here use relative
paths. While the editable install still points at the old path, export `PYTHONPATH=<checkout>/src` for every command
(CLAUDE.md "Environment essentials").

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python     # conda env nt: Python 3.10, TF 2.10 GPU. Do not use `conda run` (plugin crash).
export PYTHONIOENCODING=utf-8                   # the console code page is cp1251
```

## Environment

| Task | Command |
|---|---|
| Rebuild the env from nothing (Windows, GPU; not re-verified) | `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1`, then `conda activate nt`, `pip install -e ".[viz,dev]"` |
| Linux / CPU only (exactly what CI's `unit` job does) | `python -m pip install --upgrade pip && pip install -r requirements-ci.txt && pip install --no-deps -e .`, then `pytest -m "not gpu and not slow" --timeout=600 --cov=neural_trade ...` (see `.github/workflows/ci.yml`) |
| Environment fingerprint | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli env --no-devices` |

Changing the local env (install / upgrade / remove packages) needs the owner. Two changes are
already approved (owner, 2026-09-28): adding `optuna` for the sweeps (D-023) and re-pointing the
editable install at the D: copy (D-030, step 4 of the last section). Implementers and the
experimenter never change the nt env. `requirements-ci.txt` and the CI workflow pins are test
infrastructure: a backlog item may change them (TF stays 2.10.x).

**Installing optuna** (the lead, once; done 2026-10-06 before NT-030: dry run showed only new packages; installed optuna 5.0.0, sqlalchemy 2.0.54, alembic 1.20.0, mako 1.4.3, colorlog 6.12.0, greenlet 3.5.6; check line `5.0.0 1.23.0 2.10.0`):

1. `$PY -m pip install --dry-run optuna==<version>`, with the version NT-030 pins in
   `requirements*.txt` (pip 26.2 in the env supports `--dry-run`).
2. If any already-installed package would change version, stop and ask the owner (STATUS
   "Waiting"). numpy must stay at the installed 1.23.0 (checked 2026-09-28; `requirements-ci.txt`
   pins 1.23.5 for CI) and TensorFlow at 2.10.x.
3. Otherwise run the same command without `--dry-run`, then
   `CUDA_VISIBLE_DEVICES=-1 $PY -c "import neural_trade, optuna, numpy, tensorflow as tf; print(optuna.__version__, numpy.__version__, tf.__version__)"`
   and record the line in STATUS.

## Data (the reference setup)

BTC/USDT one-minute bars, a 60-minute window, horizons of 10, 15 and 20 minutes (VISION "The
reference setup"). It is the default and the only setup tested in the MVP; it is not what the
project is about. Every result names the setup it was measured on.

| Dataset | File | Used for |
|---|---|---|
| Reference dataset: BTC/USDT 1-minute, 30 days (2025-10-11 to 2025-11-10) | `binance_btcusdt_1min_ccxt.csv` (tracked, repo root) | the default `CSV_PATH`: training, tests, CI, notebooks |
| Long history: BTC/USDT 1-minute, 2017-01-01 to 2025-09-29 | `Bitcoin_BTCUSDT.csv` (291 MB, repo root, gitignored, the owner's) | walk-forward folds over different months (D-022): the long-history studies use it since NT-041 (dataset fingerprint in every run). **It is not Binance data** (NT-308, STATUS question B), so a result on it is read with that caveat. |

Today the data file is `CSV_PATH`, and the window (`LOOKBACK`), the horizons (`HORIZON_STEPS`,
two or more; three in the reference setup) and the bar size (`RESAMPLE_MINUTES`) are Config keys in
bars. NT-041 moves the window and horizons to wall-clock time. NT-042 allows any number of horizons
from two up (D-022): `core/horizons.py` holds the horizon keys and the rules for N horizons (the
primary horizon, the point-loss weight roles, and the pairwise terms scaled so N = 3 is unchanged).
Horizons beyond h2 take the colours `theme.HORIZON_EXTENSION`. Backtest
Sharpe and Sortino are annualised from the run's own bar size through one function,
`strategy.performance.periods_per_year(bar_minutes, calendar="24/7")` (NT-040): every live path (the
CLI backtest, the notebook explorer, the engine's scorer) sets `BacktestConfig.bar_minutes` from
`RESAMPLE_MINUTES`, so `RESAMPLE_MINUTES` is tunable (NT-029's metadata; a sweep may search it once
NT-030 exists).

## Tests, lint, coverage, docs

Commands are for Git Bash (POSIX syntax: `VAR=value cmd`, `$(pwd)`); PowerShell needs its own syntax.

| Task | Command | Time |
|---|---|---|
| Tests for what changed (tier 1, D-060) | `$PY scripts/test_changed.py --run` (list only without `--run`; `--base <ref>`) | under a minute |
| TF-free tier (NT-131): the tests that need no TensorFlow, with TensorFlow made unimportable | `NT_BLOCK_TF=1 PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m "not gpu and not slow and not tf" -n 4`. Use it for a change outside the model, training and the preflight (strategies, scoring, calibration, metrics, scripts, docs, CI) when memory is short: no worker loads TensorFlow. It is not a replacement for the fast suite before a merge. A test the `tf` marker missed fails with the section "NT-131 tf marker"; add it with `$PY tests/tf_free.py add-from-log <log>` (it appends to `tests/tf_tests.txt`), or mark it `@pytest.mark.tf`. `tests/tf_free.py` has the rule. The block covers the test processes, not a Python process that a test starts: a test whose subprocess imports TensorFlow passes here and fails only in CI. CI runs the same selection without TensorFlow installed (job `health`) | 2,720 tests on 2026-12-23 (420 of 3,140 deselected). Round 1 (before `tests/tf_tests.txt`): 19 min 27 s at `-n 4` on a machine loaded by a GPU cell and other agents, peak 3.0 GB resident and 14.2 GB committed over the whole process tree (32 processes, subprocesses included), 2026-12-23 (`runs/impl_logs/nt-131/`). CI job `health` (no TensorFlow installed): 3.9 min in run 51215380082, beside unit shards of 7.2-12.9 min, so it does not lengthen the run |
| Fast suite | `PYTHONPATH="$(pwd)/src" CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m "not slow" -n 8` (the `PYTHONPATH` prefix is needed while the editable install points at the old path) | about 8.5 min at 8 workers on 2026-12-03 (504 s, `nt_qa/night_1203/fast_suite.log`); 3 min 26 s on 2026-10-01 with a smaller suite. Never two full suites at once (D-048; the suite lock in `tests/conftest.py` enforces it, NT-169) |
| Slow suite (training, CLI and predictor round trips, reproducibility, notebook execution on synthetic bars) | `CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m slow -n 8` | ~4 min serial on an idle machine; 38 min seen when three suites ran at once (2026-10-01) |
| Stability invariants (NT-036) | `CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m stability` | not measured |
| Unseeded TF random ops (NT-376) | add `-p tests.tools.seed_reset` to a pytest run, always as `$PY -m pytest` (plain `pytest` cannot import it): every test starts with TensorFlow's global seed cleared, as first in a fresh process, so a test that runs a TF random op before seeding fails with "Random ops require a seed to be set when determinism is enabled" instead of passing on an earlier test's seed. A seed set at a module's import is cleared too: check a listed test alone. Under xdist the plugin loads in every worker | as the suite it runs with |
| Lint | `$PY -m ruff check src tests scripts` (CI lints the same three with ruff 0.6.9, NT-056; locally 0.16.8) | seconds |
| Coverage and per-package gates | `COVERAGE_FILE=<scratch>/.coverage CUDA_VISIBLE_DEVICES=-1 $PY -m pytest -q -p no:cacheprovider -m "not slow" --cov=neural_trade --cov-report=json:<scratch>/coverage.json` then `$PY scripts/check_coverage.py <scratch>/coverage.json` | ~6 min |
| Refactor guard: a small deterministic CPU run (D-023: every module move) | `$PY scripts/golden_run.py record OUT.npz --setup wide` on the base commit, `$PY scripts/golden_run.py verify OUT.npz` after each move (verify reads the record's setup). A refactor verifies against the **wide** setup (NT-312: the timed walk-forward fold, the purge gaps, OHLCV with all 14 families); the committed wide record for the shipped defaults is `tests/fixtures/golden_nt312.npz` (see `tests/fixtures/golden_nt312.md`). The tiny setup (`--setup tiny`, the default of `record`) stays for the older records | wide: 168-416 s on 2026-12-04 (CPU, the machine loaded by other sessions); tiny: about 4 min 17 s the same night. Older tiny records: `tests/fixtures/golden_nt323.npz` (NT-323; pre-D-073 records need `--set` of the six old values, see `tests/fixtures/golden_nt323.md`) |
| Scoring golden record (NT-128): the scorer without training or TensorFlow | `$PY scripts/golden_run.py verify tests/fixtures/golden_scoring.npz` (the record says its tier); after an intended change of a scoring number, re-record with `$PY scripts/golden_run.py record tests/fixtures/golden_scoring.npz --tier scoring` and commit the file. It scores seeded synthetic raw heads on the bundled CSV's real blocks through the calibration pipeline, every registered strategy with its random-entry null, and `evaluate(...).flat()`; NT-470 added a book at 10 bps per side with slippage, every fill (the exposure strategies' too), same-bar stop-and-target ties, `score_result` itself and the edge states (NaN heads, beta 0, the temperature at its bounds, two horizons). verify prints each failing key with its difference. `tests/test_golden_scoring.py` checks it in the fast suite with `--strict` and, under `-m slow`, that 14 mutants of the scoring code fail it. **A new key** (a report field, a strategy) fails `--strict`: run `verify` without it to see that every old key is equal, then re-record and commit the file | record and verify about 30 s each, CPU, about 0.31 MB (`tests/fixtures/golden_scoring.npz`, 3,090 arrays, the new one-number keys packed by group; 2026-12-23) |
| Regenerate TESTING_DOCUMENTATION.md | `CUDA_VISIBLE_DEVICES=-1 $PY scripts/test_inventory.py` | seconds |

**The machine gate and the suite lock (NT-169, NT-428).** `scripts/machine_gate.py` is the one gate for every run on
this machine that takes memory. It imports only the standard library and answers in about 0.2 s.

- **Before a targeted test run, a golden run, a census or a CPU script:** run, for example,
  `$PY scripts/machine_gate.py start --kind test --label "nt-123 tests of the indicator layer"`.
  - `--kind` is one word: `test` for tests, `golden` for `scripts/golden_run.py`, `census` for a preflight census,
    `train` for a CPU training or measurement script.
  - A worktree branched before this script was merged has no `scripts/machine_gate.py`: run the main checkout's copy
    by its full path, `$PY D:/Разобрать/nt/neural_trade/scripts/machine_gate.py start --kind test ...`. The state
    directory is the same. A worktree whose `.git` link is broken (moved with the repository) gets `BUSY` naming the
    link: use the main checkout's copy.
  - Start only on `GO` (exit 0). One GO is one start, within a minute.
  - It waits up to 9 minutes (`--timeout`; give the Bash tool `timeout: 600000`). `BUSY` (exit 1) prints the reasons.
  - `status` (or `--timeout 0`) gives a reading, `FREE` or `BUSY`, and is never a permission. It also lists the
    holders, the recent starts and who holds the suite lock.
  - The limits are named constants at the top of the script, each with its reason. Options override them; agents do
    not pass their own.
- **A full suite takes the suite lock by itself.** `tests/conftest.py` does it on Windows outside CI for a full run:
  no test file, node or sub-folder argument and no `-k`, so `-m "not slow"`, `-m slow` and a bare `pytest` all count.
  - It waits for the lock and prints who holds it (pid, command, since when). It then waits for the machine gate as a
    full suite (commit under 35 GB, no GPU cell running or waiting), printing the reasons every 30 s and the way out:
    Ctrl-C, then a targeted run, or the whole suite on GitHub with `[ci]` (D-091).
  - While it waits it does not block GPU cells; once it has the lock and its GO it does. When a cell and a suite both
    wait, the cell goes first.
  - `--markers`, `--fixtures`, `--fixtures-per-test` and `--collect-only` take no lock. A checkout without
    `scripts/machine_gate.py` takes none and says so in one line.
  - The lock is an OS file lock. It is freed when the run ends, is interrupted or is killed.
  - A targeted run, an xdist worker, CI, Linux and a pytest started inside a suite never take it.
  - `NT_SUITE_LOCK=lock` keeps the lock without the machine gate; `NT_SUITE_LOCK=off` turns both off.
- **The state** is in one directory for every worktree: `nt-machine/` in the repository's common git directory
  (`git rev-parse --git-common-dir`), or `$NT_MACHINE_STATE`. It holds `gate.log` (every decision), `starts.jsonl`,
  `holders/`, `waiters/`, `suite.lock` with `suite.owner.json`, and `ci/` (the CI watcher, below). A holder or a
  waiter whose process is gone is abandoned: the next reading removes it.
- **What a GO needs** (the script's docstring has the full list):
  - no quiet window, and no lock file named in `$NT_GATE_FOREIGN_LOCKS`;
  - no GO in the last 60 s; and a start of ours counts as a big run (below) from its GO until a run of ours created
    after it reaches 3 GB, or for 180 s, so a run whose memory shows late does not let a third one in;
  - fewer than two big runs of ours, and under 13 GB in all our heavy Python processes together. A run is a Python
    process with its Python descendants, outside the GPU cells and the suite; big is 3 GB or more, and a golden
    run always is. This is the rule "at most two agents with TensorFlow work at once", measured directly
    (2026-12-23, 03:33: a 9 GB total counted one test run and three light mutation loops as full, and nothing
    could start);
  - the commit charge, plus what recent starts and running cells will still take, stays below the kind's line:
    55 GB for tests and cells, 62 GB for tests while a cell runs, 35 GB for a suite;
  - a running `golden_run.py` counts 16 GB from its start, its children included, while its census may run: while
    it is younger than 7 minutes, has a Python child, or names no `--setup` (a second census follows). After that
    it counts its own tree plus 1 GB (2026-12-23, 03:22: two golden runs past their census, 3.5 GB each, counted
    as 32 GB and kept eleven requests waiting). So a second golden run waits
    before the first one's census exists (2026-12-23, 03:01: two golden runs 14 s apart took 28 GB and C: fell to
    5.0 GB; the root cause is NT-440). A run that knows its own size says so: `start --needs 16`, or
    `hold --kind train --needs 16 -- neural-trade scenario run ...`, which reserves the size until the run's process
    tree holds it;
  - C: has room for the page file: its free space plus what the page file has grown above its 16 GB at rest (commit
    limit minus physical memory, minus 16) is at least 12 GB, and 7 GB are free in any case. Free space alone said BUSY
    for good after the page file grew from 16 to 18.6 GB at 06:41 on 2026-12-23 and stayed. The BUSY line names both
    numbers; `--min-disk`, `--pagefile-rest` and `--disk-floor` change them. Where physical memory cannot be read
    (Linux) the rule is 12 GB free;
  - a reading that fails counts as busy, and so does a holder file that cannot be read (the line names it; remove it
    once its run is over). A file named in `$NT_GATE_FOREIGN_LOCKS` blocks while its `pid=` process lives, or, without
    a pid, for an hour after its last change.
  - The decision runs under an OS lock, so processes that ask at once get one GO between them. The night of
    2026-12-23 at 02:14 shows why: several test runs started in the same seconds beside a GPU cell that was still
    growing to 25 GB. The commit charge reached 94.7 GB and C: fell to 0.6 GB.
- **Another driver's cell lock** in the scratch format of 2026-12-23 (a `pid=<n>` line) counts as a running cell when it
  is named in `$NT_GATE_FOREIGN_CELL_LOCKS`.

**CI.** GitHub Actions `ci` (lint + unit on Linux CPU, `requirements-ci.txt`).

**Job layout (NT-374).** One push runs these jobs; the run is green only when all of them are:

| job | what it does | limit |
|---|---|---|
| `lint` | ruff 0.6.9 on `src tests scripts` | 10 min |
| `unit (shard 1)` to `unit (shard 5)`, in parallel | the per-push suite (`-m "not gpu and not slow"`), a fifth of the test time each, `-n auto`; each writes its coverage data and `junit.xml`; a failed test becomes an annotation of its shard's job and a line of its job summary (NT-001, NT-055); the slowest tests and the seconds per test file become notices (NT-348) | 45 min |
| `coverage`, after all five shards pass | checks that exactly one data file per shard arrived (NT-375); `coverage combine`; `coverage.xml`, `coverage.json` and the terminal report; then `scripts/check_coverage.py --notice` (the per-package gates, NT-132, and a notice with the coverage per package) | 15 min |
| `health (no TensorFlow)`, in parallel | installs `requirements-ci.txt` without its TensorFlow lines (one list of pins), checks that `tensorflow` cannot be found, then runs `-m "not gpu and not slow and not tf"` (NT-131): a test that reaches TensorFlow without the `tf` marker fails here | 30 min |
| `cli-smoke`, in parallel | train one epoch on a 4,000-line slice, then predict | 30 min |

- **The split.** The step "Select this shard's test files" runs `scripts/ci_shards.py select`, which gives every
  `.py` file under `tests/` (conftest and `__init__` aside) to exactly one shard: greedy, heaviest file first, to the
  lightest shard, on the table of measured seconds per file (`WEIGHTS` in `scripts/ci_shards.py`). The shards
  partition the suite by construction: a new or renamed test file is never lost; it weighs `DEFAULT` until the table
  is refreshed. The step's log lists the shard's files. The shard count is the matrix list `shard: [1, 2, 3, 4, 5]`
  alone (`ci_shards.py count`).
- **Refreshing the table** (when one shard runs clearly longer than the others; NT-375):
  `$PY scripts/ci_shards.py refresh --from-run <run id> [--from-run <run id> ...]` rewrites the table in place from
  the runs' "seconds per test file" notices, each file at its mean over the runs (one file's seconds vary by up to 3x
  between runs, `runs/impl_logs/nt-055/shard_refresh.txt`; use two or more runs on the current code), read from the run's public web page (one page request, no API request; a saved
  copy works with `--from-page <file.html>`), or `refresh <junit.xml ...>` from local
  junit files of the per-push selection, run from the repository root (a junit's classnames are resolved to test files relative to the working directory; NT-447). `ci_shards.py plan --from-run <run id>` (or `plan <junit.xml ...>`) prints
  the shards the current table gives with their measured seconds, and `weights ...` prints a table without writing
  it. Commit the rewritten `scripts/ci_shards.py`; `tests/test_ci_scripts.py` checks the table's format.
- **Reading a run without auth:** the run's web page `https://github.com/another-worlds/neural_trade/actions/runs/<run id>`
  lists every annotation with its whole message (no API request); the annotations call below gives the same per job:
  - a red shard: one `::error` per failed test or collection error with its module path (`file=`), at most 10 per
    step; with more, the 10th lists the rest (proven in run 51175136683). Every failed id is also in the job summary,
    which the page served without sign-in does not include;
  - every shard, green or red: the notices "slowest tests (shard k/5)" (25 tests) and "seconds per test file
    (shard k/5)" (split into parts under 4 KB);
  - the `coverage` job: the notice "coverage per package" (the gate table and the total). A red `coverage` job
    with five green shards: a gate failed, a package is unlisted or a gated one missing (that table says which),
    or a shard's data file did not arrive.
  - Its wall time is the slowest shard plus the `coverage` job (the jobs call below gives each job's `started_at`
    and `completed_at`). Artifacts: `junit-<n>` and `coverage-data-<n>` per shard (7 days) and `coverage-xml`;
    downloading them needs auth.

CI pins the local
env's versions of plotly, narwhals, pandas, scikit-learn, scipy and jinja2 (NT-001: CI tests what
the owner runs; the size budgets stay version-specific). The other pins still differ from the local
env (for example numpy 1.23.5, matplotlib 3.7.5, ruff 0.6.9), so green locally does not guarantee
green on CI. After every push, check the branch head through the machine's one CI watcher (NT-439), never with your
own API calls (the 60 requests an hour are shared; "Rate limit" below):

```bash
$PY scripts/actions_watch.py wait <sha>          # waits up to 45 min on the watcher's files; --now for one look
```

- **The outcome.** The first word and the exit code give it:
  - `GREEN` 0;
  - `RED` 1, with the failed jobs and the failing tests' names (the shards' annotations, NT-001);
  - `UNKNOWN` 2: no result yet, or no run for the commit;
  - `CANCELLED` 3: a later push to the branch cancelled it;
  - `SKIPPED` 4: a work branch's head without `[ci]`.
  - It also says when the watcher's last reading is more than 15 minutes old.
- **One watcher per machine,** started by the lead (it refuses to start beside a live one):
  `$PY scripts/actions_watch.py run --until 11:30` (local time).
  - It reads the run list at most every 3 minutes, and each finished run's jobs and failed jobs' annotations once.
  - It keeps 10 requests in reserve and sleeps until the limit's reset when 15 or fewer are left.
  - Network errors and rate-limit answers go to `errors.log`.
  - Its requests carry only a generic user agent (`ci-watcher`): no name, address or token. The repository comes from
    the `origin` remote.
- **Its files** are in the machine gate's state directory under `ci/` (`--dir` overrides it):
  - `runs.json`: the last 40 runs;
  - `<sha>.json` and `<sha7>.txt` per finished head: its jobs with their minutes and the failed jobs' annotations;
  - `errors.log`.
- **By hand, when no watcher runs** (public, no auth, each call is one of the 60):
  - the run list: `curl -s "https://api.github.com/repos/another-worlds/neural_trade/actions/runs?branch=remediation/plan&per_page=5"`;
  - one run's jobs: `.../actions/runs/<run id>/jobs`;
  - a job's annotations: `.../check-runs/<job id>/annotations`.
  - Job logs need auth.

Wait at most 30 minutes for a run (OPERATING_MODEL, definition of done).

**CI on request for a work branch (D-091).** A push to `nt-*` starts a run whose jobs are all skipped, unless the
message of the pushed head commit contains `[ci]`; then the same jobs run as on the integration branch, off this
machine:

```bash
git fetch origin && git merge --no-edit origin/remediation/plan      # test what the merge will be
git commit --allow-empty -m "NT-<id>: full suite on GitHub [ci]"      # or put [ci] into the last commit's message
git push origin nt-<id>
```

Push once per finished state and wait for the result (`$PY scripts/actions_watch.py wait <sha>`): a later push to
the same branch cancels the run. The marker
counts only in the head commit of the push. A push that changes nothing outside the workflow's `paths-ignore` list
(for example only `runs/**`) starts no run at all, with or without the marker. **An empty commit pushed on its own is
such a push** (2026-12-23: a trial merge waited 35 minutes for a run that never started): push the marker together with
the changes, or put it into a commit that changes a file under test.

**The slow suite on request (NT-461, D-091).** The same push with `[slow]` in the head commit's message runs every
slow-marked test exactly once on GitHub (`.github/workflows/slow.yml`); a message may hold both markers:

```bash
git commit --allow-empty -m "<the batch>: the slow suite on GitHub [slow]"
```

- **Layout.** 12 jobs; each runs its part of the sorted list one test at a time, with one census process per preflight
  and 8 GB of extra swap. Two tests at a time filled the 16 GB runners, and four of six jobs lost their machine (run
  51206527313).
- **Measured** on 2026-12-23 (run 51216700035): 125 tests, all green on Linux; the longest job took 23 minutes, all
  jobs together 144. Four jobs peaked at 16.9 to 20.0 GB of memory and swap (among them the graph-reuse tests of
  `test_screen.py` and the censuses of the 240-bar scenarios), the others at 6.6 to 10.5 GB. A second run the same
  morning, on a trial merge of ten branches (51221269695): 134 tests, all green, the longest job 20 minutes.
- **Reading it:** each failed test with its message, the seconds per test and the memory peak are annotations, as for
  `ci`.
- **When.** Once per merge batch (D-059), by whoever merges: the account runs about 20 jobs at a time for everybody, so
  a run per branch would hold up the others' `[ci]` runs. A green run on the head that is merged replaces the local slow
  suite; run the local one only when GitHub is out of reach.
- **What it does not judge:** tests marked `gpu`, and bit equality on this machine's Windows build of TensorFlow, which is
  the golden record's work (`scripts/golden_run.py verify`). One slow test skips itself on Linux, so only this machine
  can judge it: `tests/test_atomic_write.py::test_a_reader_loop_cannot_make_the_writer_fail_in_1000_writes`.
- **A later push to the same branch cancels a running `[slow]` run,** also a push with `[ci]` alone or with no marker.

**A push cancels the running run (trap, 2026-12-05).** The workflow has `concurrency: cancel-in-progress` per branch,
and its `paths-ignore` covers `docs/*.md`, `runs/**` and `*.md` but not `docs/hub/**`. A push that changes only the
hub's data (`content.py`, `data/model.json`, `out/hub.html`) therefore starts a new run and cancels the one still
going on the previous head (68fb1095's run, cancelled by 80c41202's). The newer run covers both, but the wait starts
again. Batch hub commits with the next code push, or push them after the run finishes.

Open pull requests (remote sessions open them into `remediation/plan`; D-033):
`curl -s "https://api.github.com/repos/another-worlds/neural_trade/pulls?state=open&per_page=20" | $PY -c "import json,sys; [print(p['number'], p['head']['ref'], p['head']['sha'][:7], '->', p['base']['ref'], p['title'][:80]) for p in json.load(sys.stdin)]"`.

**Rate limit (trap, 2026-09-28).** The unauthenticated API allows 60 requests per hour per IP, and every
session and agent on this machine shares them: a 30-second poll loop plus a few agents' checks used them
all within the hour, and every call then returns `403 rate limit exceeded` until the `X-RateLimit-Reset`
time (`curl -s -i ... | grep -i x-ratelimit`). Poll a run at most every 3 minutes, and prefer one check
after the run's usual duration (about 10 minutes for `ci`). Since NT-439 one watcher (`actions_watch.py run`)
spends them for everybody, and every agent reads its files. The web page
`https://github.com/another-worlds/neural_trade/actions/runs/<run id>` is not under that limit and says
"In progress" while a run is going, but its job results are not reliably readable without a browser.

The nightly workflow (`.github/workflows/nightly.yml`) never runs: GitHub registers scheduled
workflows only from the default branch, and `master` has no `.github/` yet (NT-008).

## The CLI

| Task | Command |
|---|---|
| Overview | `$PY -m neural_trade.cli --help` (or `neural-trade --help`) |
| Train, evaluate on test, save a serving bundle (GPU; not re-verified) | `$PY -m neural_trade.cli train --epochs 20` or `--config configs/default.yaml --set LR=5e-4 --set EPOCHS=10` |
| Forecast with a saved bundle, on the reference dataset | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli predict --artifacts runs/<id>/artifacts --csv binance_btcusdt_1min_ccxt.csv --last` |
| Backtest with a saved bundle, on the reference dataset (in-sample, see below) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli backtest --artifacts runs/<id>/artifacts --csv binance_btcusdt_1min_ccxt.csv --out <dir> [--strategy NAME] [--plot]` |
| Registry contents | `$PY -m neural_trade.cli registry list`, `registry info Optimizers adamw`, `registry search QUERY` |
| The learning-rate range test of a configuration on the screen layout (NT-329; GPU, about 2 min a test; "LR range test" below) | `$PY -m neural_trade.cli lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv --data-end 2023-07-15T00:00:00 --seeds 0` |

**`neural-trade backtest` scores every window of the data file, the training blocks included: its
numbers are in-sample.** Out-of-sample backtests: notebook `02_backtest` (the test block) or
`scripts/backtest_gate.py`.

`--params FILE` (the `strategy.params.from_file` format, e.g. `configs/strategies/enhanced_default.yaml`) is checked
before the bundle loads, and a refusal exits 2 (NT-151): the file's `params` belong to its own `strategy` (the default
strategy when it names none), so `--strategy` naming another one beside them is refused; a threshold the strategy sets
from the calibration block (calibrated_quantile's `long_above`, `short_below`, `median`, any `fitted_fields` entry) and
a value of the wrong kind are refused, naming the key. The file's `backtest.random_seeds` holds unless `--random-seeds`
is given (default 100). The printout gives, beside the net percentile among the matched random null, its gross
percentile, its seeds, its position size and its 5-95% band of net returns (NT-057).

## Experiments and gates

| Task | Command |
|---|---|
| Physics-term ablation: plan / pending cells | `$PY scripts/ablate.py --scale full --out runs/ablations/<name> --dry-run` |
| Run the ablation (resumable) | `$PY scripts/ablate.py --scale full --out runs/ablations/<name>` (7-10 GPU hours: needs the owner) |
| Judge the M1-M4 gates clause by clause | `CUDA_VISIBLE_DEVICES=-1 $PY scripts/check_gates.py runs/gates` (exits 1 while M3 fails: by design) |
| Produce a gate run, then its backtest | `$PY scripts/gate_run.py --name m7 --epochs 20`, then `$PY scripts/backtest_gate.py runs/gates/m7` |
| Direction experiments on the dev folds -3 / -2 | `$PY scripts/direction_experiments.py --out runs/experiments/<name> [--only NAME ...]` |
| Compare scored runs | `$PY -c "from neural_trade.experiments.compare import compare_runs; print(compare_runs('runs/*', metrics=['h1/direction/auc'], skip_unscored=True))"` |

Pre-registered studies follow `.claude/agents/experimenter.md` and OPERATING_MODEL "Sweeps and
pre-registered studies" (which also covers sweeps): a SPEC.md (QA-checked before GPU time), a
pinned worktree (`git worktree add --detach D:/nt/nt_exp_<name> <sha>`, `PYTHONPATH` set to its
`src`), a verdict judged once, a REPORT with run ids. A verdict's pairs are (seed, fold) over judgement folds that no
choice used; the SPEC names them before any GPU time (fold -1 x at least 5 seeds today; more
held-out folds from the long history once NT-041 exists); at least 5 pairs. Never reuse a
`scripts/gate_run.py` `--name`: it deletes an existing run directory (`scripts/gate_run.py:157-158`).
NT-024, which would have made it refuse, was dropped for NT-026; the script is in the frozen set
(D-023), so this rule stays.

### Run directories in git

Every number a doc, report or notebook cites links to a tracked run (NT-010). A run directory is a
directory under `runs/`, at any depth, whose name starts with a run id
`YYYYMMDDTHHMMSSZ-<sha7>[-dirty]-<hash8>` (`runs/<id>/`, `runs/ablations/<name>/runs/<id>-<cell>/`,
`runs/experiments/<name>/runs/<id>-<name>/`; two direct runs of one config in the same second get `-2`, `-3` ...,
NT-158). `-dirty` (NT-158) marks a run whose code may differ from the commit: a changed or staged tracked file, or an
untracked file under `src`, `scripts`, `configs` or `plugins`; untracked run directories under `runs/` do not count.
Every file in it is tracked except the heavy artefacts,
which `.gitignore` ignores: weights `*.h5`, `*.joblib`, `*.pkl`, `*.npz`, `*.parquet` and `tb/`. The
experiment log folders `runs/ablations/*/cells/`, `runs/ablations/*/logs/` and
`runs/experiments/*/logs/` are ignored too. Tracked: `config.yaml`, `meta.json`, `status.json`,
`env.json`, `metrics.jsonl`, `eval_report_*.json` and `.md`, `training_log.csv`,
`indicator_params_history.csv`, `period_init.json`, `artifacts/meta.json`, `artifacts/config.yaml`,
`artifacts/calibration/*.json`. An experiment's `result.json` (in `runs/experiments/<name>/<variant>/`,
outside the run directories) is tracked too.

**No usable direction signal (NT-124, D-066).** The temperature fit searches T in [0.01, 1000]. When it ends at
a bound there is no interior NLL minimum: `artifacts/calibration/pipeline_meta.json` records
`direction_signal: {h: "none"}` (and `temperature_at_bound`), the report prints "No usable direction signal on
h1", and `SignalFrame.build` gives that horizon a neutral P(up) (0.5) with no weight, so strategies reading P(up)
stay flat on it (a warning names the horizons). A normal fit changes nothing. The same state is stored in
`predictions_*.npz` (`direction_signal__<h>`) and in `frame.meta["direction_signal"]`.
Notebook 04's calibration explorer shows it too: the comparison table has a `direction signal` column, the
calibrated-ECE cells of a "none" horizon are NaN in the data and display as "n/a" (`comparison_table(styled=True)`,
with a caption; every other column stays float, so `round` applies), the "saved" rows carry the saved pipeline's
own state, the reliability subtitle gives that horizon's calibrated ECE as "n/a (no direction signal)", and the
note says "no usable direction signal on h (temperature fit at a bound: T = ...)".
When the refit uses the run's saved settings but fits other temperatures or signal states than the saved
pipeline (a run calibrated before NT-124: saved T about 2, refit at the bound), the status line says the refit
differs and the saved curve is drawn (`CalibrationExplorer.reproduces_saved()`, NT-205). Serving shows the state
too (NT-204): `Predictor.predict_last` adds `direction_signal` ("ok" | "none" | "n/a" without a calibration
pipeline) to every horizon, `predict_frame` and the CLI `predict` output carry `<h>_direction_signal` columns,
and `predict` logs a warning naming the "none" horizons. The online temperature calibrator clamps its warm start
to [T_min, T_max].

`scripts/check_run_evidence.py` finds the run ids cited in `docs/**/*.md`, `README.md`,
`runs/**/REPORT.md`, `report.md`, `summary.md` and the saved notebooks, and exits 1 when a cited run
has no directory, git does not track its `config.yaml` or its `meta.json`, or a light file in it is
untracked. A cited seed-ensemble id (`ens-...`, NT-478) is checked the same way, with `ensemble.json` and
`result.json` in place of `config.yaml` and `meta.json`; its retry directories (`<id>-r2`, ...) count as
its runs. A fast-suite test runs it, so CI enforces it. Stage a new run's light files by explicit
path, in the commit that first cites the run (for notebook 01, with the executed notebooks):

```bash
$PY scripts/check_run_evidence.py --list-untracked | git add --pathspec-from-file=-
```

A run made on another machine (for example the remote review session's, D-033) has no directory here:
list its id in `runs/EXTERNAL_RUNS.md` (id, where it ran, why it is not here, the citing record). The
check then passes it without a directory and counts it as external; a listed id that does have a
directory is checked normally, and the file itself is not a citing file. Only the first column of the table
declares an id (an id in the file's prose or another column does not), and only a committed file counts: an
untracked copy is reported on a `NOTE` line and not used, since CI would not see it (NT-161).

For a run nothing cites yet, `git ls-files --others --exclude-standard -- runs/<run dir>` lists the
same files. Never `git add runs` (CLAUDE.md start step 2).

### GPU rules

**Before any GPU job, check that the GPU is free:** `nvidia-smi dmon -s um -c 10` (10 one-second
samples; `sm` = utilisation %, `fb` = memory used MB). Idle on this machine (measured 2026-09-25):
fb about 700 MB (the Windows desktop), sm mostly under 30%. The GPU is **busy** if fb is above
2000 MB or the median sm is above 30% (the owner's Docker/WSL project shows up this way, often as
pid 0). Per-process memory `N/A` is normal under WDDM. If busy: do not start; do CPU work and check
again later; after about 2 hours of waiting, record it in STATUS. Disk: `df -h /c /d`; at least 5 GB
free on the target drive, else write to D:.

How much GPU a job may use is ruled in one place: OPERATING_MODEL "Sweeps and pre-registered
studies" (studies, sweep budgets, and the one-night cap on one sweep launch, which is the lead's
reading of D-024 and NT-030's default `--max-hours`) and "Escalate to the owner". What this machine
adds:

- **Default: one GPU job at a time.** The lead's notebook routine (01 trains about 5 minutes) is one
  GPU job like any other.
- **The launch gate for a GPU cell** (NT-428; `scripts/machine_gate.py`, "Tests, lint, coverage, docs"). A study
  driver checks that the GPU is free (above) and then asks the machine gate for each cell:
  - in Python: `with machine_gate.hold("cell", expect_gb=25, label="<study> <cell>") as h:`, start the cell, then
    `h.add_pid(proc.pid)`;
  - from a shell: `$PY scripts/machine_gate.py hold --kind cell --label "<study> <cell>" -- <command>`.

  The driver imports the script by path (`sys.path.insert(0, "<repo>/scripts")`, then `import machine_gate`); it
  imports neither TensorFlow nor `neural_trade`. While the cell waits for memory, the gate holds back other starts.
  While the cell runs, it is marked as a holder (pid, start, expected memory). Later requests reserve the memory the
  cell will still take: about 25 GB over its first 4 minutes on the Binance timed layout.
- **Which test runs block a cell's launch, and why** (NT-428). NT-417's driver waited 83.5 of its 252 minutes for
  `pytest -n` runs, every one of them targeted, and never for the commit charge. A cell now waits for:
  - a **full suite**: a pytest run with no test file, node or sub-folder argument (`-m "not slow" -n 8`, `-m slow`,
    `tests`), or the suite lock held. A full suite at `-n 8` commits 20-40 GB and grows for minutes; next to a 25 GB
    cell that passes the commit limit (2026-12-05: 84.6 and 90 GB);
  - a pytest run with **more than 4 xdist workers**, even with test paths: such a run commits about a full suite's
    memory;
  - another live GPU cell (one at a time on the Binance timed layout, the note under D-087), a quiet window, the
    commit charge (under 55 GB plus the reserves) and C: (12 GB of free space plus the page file's growth,
    7 GB free in any case).

  A targeted run (`pytest <files> -n 2`, 5-6 GB) does not block a launch: the commit line with its reserves covers
  it. A GPU cell never waits for a collect-only run or for an xdist worker by itself. In the other direction, a full
  suite does not start while a cell runs.
- **The tactical session (D-063):** runs its ultra-short screen trials (at most 2 minutes each) in
  parallel with the MVP session's GPU job; neither waits for the other. A slower MVP `sec_per_step`
  measured while tactical trials ran is not evidence for D-018: re-measure with the GPU otherwise idle.
  [TACTICAL.md](TACTICAL.md) "GPU".
- **Timing needs a quiet CPU too** (NT-336, 2026-12-03). The training step is launch-bound, so CPU load moves
  `sec_per_step` even with the GPU otherwise free: on one commit the same step read +5% to +29% while test suites ran
  in other checkouts (system CPU 34-60%), and about 40% of that bisection's runs were unusable. While a timing
  measurement (a D-018 check, a bisection, a notebook-against-CLI gap) runs, the lead starts no test suite, QA run or
  CPU training anywhere on the machine, and the timing driver waits, without a time-out, until system CPU is below
  about 15% before each run and records the load beside each timing.
- **The budget's `sec_per_step`** comes from the `status.json` of the latest real run of the same
  setup (NT-030 (3)).
- **Reading a run's GPU regime** (NT-415, NT-416). This machine has two speed regimes about 1.6x apart in epoch time;
  the candidate cause is the GPU's PCIe link staying at gen 1 x8 under load instead of gen 4 x16 (unverified). Every
  run directory's `env.json` has `"gpu_regime"` (`src/neural_trade/utils/gpu_regime.py`, written by
  `RunContext.create`, about 0.35-0.7 s per run, never per step):
  - `status`: `ok`, `partial` (one of the two readings failed), `failed`, `no_gpu` (a CPU run, nothing read) or
    `skipped` (`NT_GPU_REGIME=off`). A failed reading carries its `error` and never fails the run.
  - `pcie.gpus[0]`: `link_gen` x `link_width` against `link_gen_max` x `link_width_max`, and `link_full`. They are
    read by one `nvidia-smi --query-gpu` sample while the process keeps the GPU busy with tiny synced calls; the same
    sample's `pstate`, `clocks_sm_mhz` and `utilization_gpu_pct` show whether the GPU was really under load (P0-P2).
    An idle first sample (P5 or higher) is read once more after more load (`readings: 2`, `first_reading`). The idle
    link drops to gen 1 on any machine, so a gen 1 reading at P8 says nothing about the regime. When the final sample
    is still at P5 or deeper, the record says `loaded: false`, `status: partial` and a `reason`, and `describe()`
    starts with `NOT LOADED` (NT-419); `loaded: true` means P0-P4, `null` that the link was not read.
  - `synced_call.median_us`: one tiny `tf.function` call read back with `.numpy()`, NT-415's probe call. NT-415
    measured 336 us in the slow regime (gen 1 x8); the fast regime's value is not measured yet.
  - Each part has `taken_utc` and `method`. `python -c "import json,sys; from neural_trade.utils.gpu_regime import
    describe; print(describe(json.load(open(sys.argv[1])).get('gpu_regime')))" <run>/env.json` prints one line.
  - Compare timings (D-018) and GPU budgets only between runs with the same link state and a similar latency. Runs
    before NT-416 have no `gpu_regime`.
- **Parallel sweep trials** (`--parallel N` above 1, NT-030 (4)). The check above cannot see which
  process uses the GPU (per-process memory is `N/A` under WDDM), so while the sweep's own trials run
  it would always read "busy". Therefore:
  1. The GPU-free check runs only when none of the sweep's own trials is running.
  2. Trials launch in batches of N, and a batch starts only after that check passes.
  3. While a batch runs, the sweep watches utilisation. If it rises above the level NT-035 recorded
     for N of the sweep's own processes (someone else is on the GPU), the sweep stops launching.
  4. `--parallel` above 1 is refused unless the record of the scenario's layout allows that N (NT-422:
     `runs/experiments/gpu_measurements_v1/parallel_by_layout.json`; a layout is the first entry whose every key
     equals the config's value, as for the monitor's per-layout thresholds). The reference layout keeps NT-035's
     `parallel_n.json` (N = 3, measured before D-047); the Binance timed layout is N = 1 (NT-356). A layout without
     an entry gets N = 1. A file in NT-035's flat format (`--parallel-record parallel_n.json`) is still read as one
     global record.
  5. **The card-memory rule** (NT-422, NT-424; `experiments/gpu_parallel.py` `memory_check`). Before N > 1 cells
     start: N x the per-cell GPU memory + the memory in use on the card now (at least 1,100 MiB, the desktop) must be
     at most the card's total memory (`nvidia-smi --query-gpu=memory.total,memory.used`), else the sweep refuses with
     the largest N that fits. The per-cell memory is the layout's measured `per_cell_gpu_mib` (one cell trained
     alone: its peak minus the memory in use before it), measured at `per_cell_batch_size`; a flat record's N = 1
     peak less the desktop's idle 1,000 MB stands in for it (the peak includes the desktop, which the reserve already
     counts). Without a measurement a cell counts as TensorFlow's pool, which `TF_FORCE_GPU_ALLOW_GROWTH` lets grow to
     the device limit TensorFlow creates, nearly the whole card (9,404 MB on this 12,282 MiB card, NT-356), so N > 1
     is refused. Refusing was chosen over a per-process memory limit: a limit changes how TensorFlow allocates in
     every cell and is not shown to leave a single cell's numbers unchanged (D-018, the golden run). A CPU run
     (`CUDA_VISIBLE_DEVICES=-1`) skips the rule; if nvidia-smi cannot be read the record's `card_mib` is used, else
     N > 1 is refused.
     - **A searched `BATCH_SIZE`** (NT-424): the rule is checked once on the base config before the sweep starts, and
       again before every batch of trials with that batch's largest `BATCH_SIZE`. Above the measured batch the
       per-cell need is scaled in proportion (`scale_for_batch`). This is an estimate and an upper bound: activations
       grow with the batch; the weights, the optimizer slots and the CUDA context do not. A batch of trials that does
       not fit is split: its first trials launch together as far as they fit, the rest follow (`parallel_events`, kind
       `memory_split`). With the default space (`BATCH_SIZE` 128-1024) on the reference record (2,731 MiB at 256),
       three cells fit up to about batch 349, two up to about 524 (with 1,100 MiB in use), and a trial at batch
       1,024 runs alone.
     - **The record's history** (NT-424): each layout's `history` lists every measurement (its per-cell memory, batch,
       N, date and source); the one in force has `current: true` and equals the entry's values. A new measurement is
       appended, the old one's `current` set to false, and nothing else is edited.
     - A new layout gets its N and `per_cell_gpu_mib` from one cell trained alone (the peak of
       `nvidia-smi --query-gpu=memory.used` minus the reading before it) and, for N > 1, one pair checked by the watch
       below.
     - **`--resume` under another record:** a sweep launched with `--parallel N` under NT-035's global
       `parallel_n.json` is refused on resume when its layout's record allows less, and the message names the old
       record and N and says to resume with `--parallel 1` or with `--parallel-record` pointing at the old file.
  6. **The step-rate collapse watch** (NT-422, NT-424; `StepRateWatch`). While N > 1 cells run, the sweep reads each
     running cell's last epoch from its `metrics.jsonl` every 15 s. A cell whose `sec_per_step` stays above **1.5x a
     lone cell's of its own setup** for at least 120 s, counted from the start of its first slow epoch, is a collapse.
     - **The baseline** (NT-424, NT-425, `sweep.lone_runs` and `pick_lone`): the newest finished run of the trial's
       own setup (dataset, the `SETUP_FIELDS` with `BATCH_SIZE`, device) that trained alone and has at least 2 epochs.
       Never a baseline: a sweep trial that may have trained beside another (in a sweep with any launch at `--parallel`
       above 1, every trial unless its `sweep.json` entry records `parallel_runs` 1; a trial without the field, as
       one launched before NT-424 and kept by `--resume`, counts as parallel); a run whose record says it trained
       beside other cells (`env.json` `"parallel": {"cells": N}` above 1, NT-425); a run whose last epoch is epoch 0.
       So a resumed sweep cannot measure itself against its own slowed cells. A run with no mark (before NT-425, or a
       plain `scenario run`, which trains its cells in turn) counts as lone: counting it parallel would discard every
       stored baseline, and a parallel cell taken for lone only raises the line (the watch fires later, practically never falsely).
       Without a lone run of the trial's batch, the base setup's lone run (or `--sec-per-step`) stands in, multiplied
       by the trial's batch over the base batch when it is larger (an estimate: a step costs at most in proportion to
       its batch; a smaller batch keeps the base value, the step being launch-bound, D-010). With neither, the
       trial's cells are not watched (a warning is logged); the memory rule still applies.
     - **The GPU regime** (NT-425): each cell is judged against a lone run of its own PCIe link state (generation and
       width in its `env.json` `gpu_regime`, NT-416) when one exists (`regime: "same"` in the event's `baseline`);
       otherwise against the newest lone run, and the event says `regime: "unknown"` with a `regime_note` (the
       machine's two regimes are about 1.5-1.6x apart, NT-415, so such an alarm may be the regime, not the overlap).
     - **Marking parallel cells** (NT-425): every run records `env.json` `"parallel": {"cells": N}` from the
       environment variable `NT_PARALLEL_CELLS` (`run_context.PARALLEL_ENV`; unset: `null`, unknown). The sweep sets it
       to the number of trial processes it launches at once. **A study driver that trains cells side by side (as
       NT-356's pair) must start each with `NT_PARALLEL_CELLS=<cells at once>`**, and `1` for a cell it runs alone, so
       no later sweep takes them for lone baselines.
     - **Why 1.5x** (NT-424; NT-422's line at 1/N did not fire at NT-356's incident at N = 2). The incident's 1.85x
       is an **epoch-0 ratio**: the overlapped cell's epoch 0 took 232.4 s against 125.4 s alone (`monitor_v5`
       REPORT deviation 1), graph build included; its epochs 1 and 2 ran alone, so the steady-state slowdown of two
       overlapped cells was not measured, only inferred to be similar. Healthy parallel cells ran at 0.95x (N = 2) and
       1.06x (N = 3) of a lone cell's sec/step, with a lone sd of about 10% (NT-035 REPORT part A). 1.5x is more than
       four lone sd above them and below the incident's ratio. A false alarm costs at most the parallel gain
       (1.24-1.33x of throughput, NT-035): the sweep goes on one trial at a time and no number changes.
     - A cell's first epoch is not judged (it carries the graph build: 125 s alone against 37-39 s for the next epochs
       in NT-356). A finished cell (`result.json`, or `status.json` done) and a cell no longer read stop counting.
     - The collapse is written to `sweep.json` (`parallel_events`, with the readings and the baselines) and the sweep
       launches no further parallel batch: it goes on one trial at a time, also after `--resume` (`parallel_now`). A
       busy-GPU reading above the record's level (point 3) still stops the sweep.

### Experiment engine

One scenario spec, one resumable runner, one run store with an sqlite index, one scorer (NT-026;
code in `src/neural_trade/experiments/`: `scenario.py`, `runner.py`, `store.py`, `scorer.py`,
`dataset.py`; strategy studies on stored cells: `rescore.py`, NT-076; seed ensembles: `ensemble.py`, NT-315).
New experiments go here, not into the frozen set.

| Task | Command |
|---|---|
| Check a spec and list its cells with their state (no training, writes nothing but the index) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli scenario plan configs/scenarios/reference.yaml` |
| Run or resume a scenario (GPU unless `CUDA_VISIBLE_DEVICES=-1`; GPU rules above) | `$PY -m neural_trade.cli scenario run configs/scenarios/reference.yaml [--max-cells N] [--retry-failed]` |
| Rebuild the index from the run directories | `$PY -m neural_trade.cli scenario reindex [--store runs]` |
| Re-score a strategy study on the scenario's stored cells (CPU, no training) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli scenario rescore configs/scenarios/reference.yaml --study configs/strategy_studies/example.yaml [--store runs] [--random-seeds N]` |
| Score the scenario's seed ensembles from its stored cells (CPU, no training; NT-315, "Seed ensembles" below) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli scenario ensemble configs/scenarios/reference.yaml [--store runs] [--out-store DIR]` |
| The paired per-fold `sec_per_step` ratio of two arms from cells that trained next to each other (CPU, reads only; NT-324, "Options for pre-registered studies" below) | `$PY -m neural_trade.cli scenario speed SPEC --arms A B [--store runs] [--markdown]` |

- **Re-running one cell from a checkout whose tracked `runs/` holds that scenario's cells (trap, NT-354, 2026-12-04):**
  the engine skips done and failed cells and resumes the rest. So `--max-cells 1` runs the next unfinished cell, not the
  one you meant, and a spec whose cells are all done trains nothing. For a deliberate re-run, pass a fresh
  `--store <dir>` (for example `runs/experiments/<study>/store`).
- **Scenario identity** (NT-083, NT-093; `experiments.scenario.config_identity`): a cell counts as done when the
  identity recomputed from its run directory's `config.yaml` (`config_hash_of_dir`) equals its spec cell's; the hash
  its `meta.json` recorded is never trusted (the runner and notebook 08's launch guard, `notebook/longrun.py`, both
  recompute it). The identity holds only the fields that differ from today's default, with two caveats by design:
  - **a new field whose default changes behaviour leaves old cells done:** a cell stored before the field existed
    reads it at its default, so a resume skips it although it trained without the new behaviour. A default changed
    later is not this case: its old value goes into `STORED_CONFIG_FILL` (`core/config.py`), and the old cell trains
    again;
  - **a removed or tightened field makes old cells run again:** a stored `config.yaml` that no longer parses has no
    identity, so the cell counts as not done.
  - **Trap: a code change that moves an objective's numbers without a Config key is invisible to it** (NT-090's floor in
    `pnl_utility`, 2026-12-23): a resume then mixes cells of two objectives in one scenario. Re-run across such a change
    under a new scenario name. After a changed default a resumed scenario keeps its old cells beside the retrained ones,
    and the board leaves those rows empty as duplicates.
- **Spec** (YAML, `schema_version: 1`): `name`, `base_config` (a flat Config YAML, relative to
  the spec), `overrides`, `variants` (named Config overrides), `sweep: {mode: grid, axes: {FIELD:
  [values]}}`, `folds` (FOLD_INDEX values), `seeds`, `strategy: {name, params}` (Strategies registry,
  default calibrated_quantile), `backtest` (BacktestConfig fields; default costs 0, D-044),
  `run: {calibrate, save_artifacts, indicator_report}`. `indicator_report` writes
  `indicator_report.html` from `artifacts/` and requires `save_artifacts`. `run: {train: false}`
  (NT-033) trains no network: each cell scores a price-only strategy (`ta_ma_cross`, `ta_rsi`,
  `ta_bollinger`, the baselines) on the same fold blocks, backtest and costs, no GPU; its sweep
  search keys are `strategy.<param>` (ranges declared on the strategy). The manual-search baselines
  of the yardstick are `configs/scenarios/nt033_*.yaml` (learned, frozen twin with
  `FREEZE_INDICATOR_PERIODS`, three TA rules); the TA RSI is Wilder's, the network's RSI periods
  are EMA spans (`strategy/ta_rules.py` docstring). The options for pre-registered studies
  (`seeds_by_fold`, `lambda_calibration`, `run: {cap_extension}`) and the order cells train in: "Options for
  pre-registered studies" below. Unknown keys,
  unknown or invalid Config values, unregistered components, folds the data does not have
  and engine-owned fields (FOLD_INDEX, SEED, MODEL_PATH, SCALER_PATH, ARTIFACTS_DIR,
  bar_minutes) are refused before anything trains. Run from the repository root: a relative
  `CSV_PATH` resolves against the working directory.
- **Cells and run store.** Each (variant x grid point, fold, seed) cell trains into its own
  directory `runs/scenarios/<name>/<run id>-<configuration>__f<fold>__s<seed>/` with the usual run
  files plus `meta.json` sections `engine`, `dataset` (file sha256, first and last timestamp, bar
  count), `setup` (bar minutes, LOOKBACK, HORIZON_STEPS) and `blocks`, the scorer's
  `eval_report_<dev|test>.json/.md`, the stored predictions (below) and `result.json` (status,
  error, scores). The runner never writes into an existing directory and deletes nothing.
- **Stored predictions (NT-076).** Every scored cell also writes `predictions_oos.npz` (its
  out-of-sample block) and `predictions_cal.npz` (its calibration block): the block's
  PredictionFrame (served and raw head deltas, the delta-shrinkage betas, P(up) raw and calibrated,
  variances, conformal intervals, pred_scale / pred_mean, HORIZON_STEPS; not the input windows) plus
  the block's OHLC bars at its anchor bars, the anchor timestamps and the bar size
  (`PredictionFrame.save_npz` / `load_npz`, `experiments.scorer.save_predictions` / `load_block`).
  They are **heavy and machine-local**: about 1.2 MB per cell on the reference setup, `*.npz` under
  `runs/` is git-ignored, so a clone has the light files only. Cells scored before NT-076 have none.
- **Scoring.** The out-of-sample block of each cell's fold is scored with evaluation/report.py and
  backtested with the scenario's strategy (knobs fitted on the fold's cal block, next-open fills,
  buy-and-hold, always-flat and the size-matched random null). The latest usable fold is `test`
  (shown, never ranks, D-020); the earlier folds are `dev`.
- **Alignment and leak guards (NT-310).** Before a run is scored (the scorer, `neural-trade train`,
  `walk_forward.evaluate_result`), its predictions are tied to the rebuilt block anchor by anchor:
  equal lengths, and every row's last close and realised targets equal the block's
  (`evaluation.frame.check_block_alignment`). `experiments.scorer.load_block(path, arrays=split_arrays(cfg))`
  also compares the stored `anchor_timestamp` with the rebuilt block's. A mismatch raises (in the
  engine a `ScoringError`, so the cell is marked failed) and names the run and the first mismatching
  anchor; a PredictionFrame and the legacy metrics refuse arrays of different lengths instead of
  truncating them. `check_future_information` then refuses a head (raw or calibrated P(up), the
  served delta) whose direction AUC lies outside 0.5 +- max(0.25, 5 null SE on n_eff = N // horizon
  bars): only a forecast that saw the outcome gets there. Every stored run lies within 0.5 +- 0.071
  (`runs/impl_logs/nt-310/stored_auc_scan.txt`).
  Readers of stored predictions run the same checks (NT-367): `scenario rescore` (`StoredCell.load`),
  `notebook.run_report` (`load_checked_block`, `load_saved_blocks`) and notebook 09 load each saved
  block through `experiments.scorer.load_checked_block`. It rebuilds the run's blocks from its
  `config.yaml` (`rebuilt_blocks`, cached per data file and fold), so a reader reads the run's data
  file. It ties the stored block to the rebuilt one (the stored anchor timestamps, or the content for
  a file without them) and runs `check_future_information`. A failure names the run, and the rescore
  then writes no leaderboard.
- **Index.** `runs/index.sqlite` (tables `runs` and `scores`; `--index` moves it) is derived from
  the run directories' light JSON files; delete it freely, `scenario reindex` rebuilds it. Resume:
  a cell counts as finished when a `done` (or, without `--retry-failed`, `failed`) run with the same
  config hash and scoring settings exists, trained on the fold blocks the plan cuts today (NT-442: the recorded
  `blocks.gap` and block ranges equal the plan's; a run that records neither counts only where the plan's gap is
  LOOKBACK + max(HORIZON_STEPS), the only gap before NT-193); an interrupted cell (no `result.json`) stays on disk as
  `incomplete` and trains again into a new directory.
  **An earlier run that is not the cell's result is named, never silently replaced (NT-172, NT-442):** the plan lists
  it under `not_reused` (`scenario plan`, and `not_reused` in the run report) with the reason: the Config fields that
  differ with the run's and the spec's value (a default changed since: the six of D-073, `LAMBDA_SOFT_ECE` and
  `LAMBDA_VOL` of D-057, `INDICATOR_FAMILIES` of D-047, `PNL_COST_BPS` of D-044; or an edit of the spec), other
  settings, or fold blocks that moved (both purge gaps). The runner logs a warning per such run before the cell trains
  anew. To score such a run, pin its values in the spec (a variant or `overrides`) or keep it under its own scenario
  name. The measurement of every stored scenario: `runs/impl_logs/nt-172/` (`fields_*.csv`, `scenarios_*.csv`).
  `scenario rescore` lists the same field differences as its skip reasons, and a stored cell whose blocks no longer
  line up is refused with both purge gaps named; `notebook.run_report.load_checked_block` warns when a block still
  lines up but the run trained under another gap (the `tscv` out-of-sample block). Every run records its purge gap
  (meta.json `purge_gap`; engine runs also `blocks.gap`).
- **Strategy studies (`scenario rescore`, NT-076).** A study spec (YAML, `schema_version: 1`,
  `configs/strategy_studies/`): `name`, `description`, `entries: [{id, strategy, params, backtest,
  grid}]`; `grid: {knob: [values]}` expands into one configuration per combination with ids like
  `cq[entry_quantile=0.8]`. Unknown keys, unregistered strategies, unknown strategy or backtest
  knobs, knobs a calibrated strategy fits on cal (long_above, short_below, median, and every `fitted_fields`
  entry such as sigma_star or gate), values of the wrong kind or out of a strategy's range at any grid point
  (calibrated_quantile's entry_quantile in (0.5, 1), a variance strategy's quantiles in (0, 1); NT-079, checked
  without a cal block), engine-owned backtest fields and repeated ids are refused before anything runs (exit 2). Every configuration is
  backtested on every `done` cell of the scenario spec (same config hash and run.calibrate) that has
  stored predictions, exactly as the scorer does it (the same `scorer.fit_and_backtest`: knobs
  fitted on the cell's cal block only, next-open fills, the scenario's `backtest:` costs with the
  entry's `backtest` on top, bar size from the run's config, buy-and-hold, always-flat and the
  size-matched random null, `--random-seeds` overriding its seed count); the scenario's own strategy
  reproduces each cell's `result.json` scores exactly. Cells without stored predictions, failed or
  incomplete runs, runs of an older spec and older duplicates of a cell are skipped and listed
  (stdout, stderr log, meta.json); with no dev cell left the command exits 1 and writes nothing.
  Output: a new directory `runs/scenarios/<name>/rescore/<study>-<UTC stamp>/` (never a cell
  directory; light files, tracked like any run's): `cells.csv` (configuration x cell: fold, seed,
  role, the backtest summary and the baselines), `leaderboard.csv` / `.md` (one row per
  configuration, **ranked by the mean dev-cell net Sharpe**; sd, mean net return, max drawdown,
  trades, the share of dev cells beating buy-and-hold, the mean random-null percentile; the test
  cells in `test_` columns and a separate table, never ranking, D-020), `study.yaml` (the normalised
  spec) and `meta.json` (git sha, scenario spec hash, cells used, each with its bar size and the sha256 of the
  predictions files it read (NT-445), cells skipped, configurations; written last, by a rename). Cost:
  about 2 s per configuration and cell with 100 random-null seeds on the reference setup (measured
  once on fake cells, CPU; an estimate for other machines).
- **The leaderboard's records** (`neural-trade leaderboard`, the control panel, notebook 06; module docstring of
  `experiments/leaderboard.py`):
  - **Supersede a cell by its re-run (NT-168):** add `runs/scenarios/<name>/supersede.json` (tracked) with
    `{"schema_version": 1, "supersedes": [{"old_run_id", "new_run_dir", "reason", "decision"}]}`. `new_run_dir` is
    relative to the directory holding the store (the repository for `runs/`) and may lie in another store. The old
    cell is never deleted; the board leaves it out and names both cells in its notes. A record whose new run is
    missing, unscored, or of another configuration, fold, seed, role or config hash, or whose old run id the
    scenario does not hold, stops the board (`leaderboard refused: ...`, exit 2). In the control panel the "Refresh
    now" button, the sweep selector and auto-refresh write the refusal into the board's status line (the board below
    stays the last good one, with its time) and try again at the next refresh; `board()` in a cell raises. Example:
    `runs/scenarios/loss_prune_v1/supersede.json` (D-057's f-39 re-run).
  - **Duplicate (fold, seed) cells** of one configuration are never averaged as seeds: both leave the numbers and
    the row fails `duplicate_cells` until a supersede chooses one.
  - **Recorded rescores (NT-171):** a cell whose stored net Sharpe was computed at another cost profile than the
    board's (13 bps/side before NT-094) takes its numbers from the newest rescore under `rescore/` (by the rescore's
    own `created_utc`) that re-backtested this very run at the board's profile with the cell's own strategy,
    parameters, bar size and other backtest settings (a different random-null seed count is accepted and stated).
    A rescore since NT-445 records the sha256 of the cell's predictions files, and the board takes it only while the
    files still match ("matched by predictions hash"); an older rescore without hashes is taken by the run id,
    directory and time order, and says so ("matched by run id and time order: no predictions hash recorded"). The
    cost column and the header name the rescore and that rule, the ranking value and the bar carry `[r]` (explained
    in the notes), and the cost column and the random-null percentile say, in the same words, when the rescore's null
    drew fewer seeds than the cells'. A rescore of another run or run directory, at another bar size, made before the
    cell was scored, without its own `created_utc` (or of a cell without `finished_utc`), with a predictions hash
    that no longer matches, or with other settings is refused and the header gives the reason. The control panel's
    poll sees a rescore as soon as its `meta.json` and `cells.csv` are written, also when it found the folder empty
    first (NT-445). The board's profile itself does not change (D-044).
  - **Failed rows:** the guard-rails cell of the table and of the picture shows one short line per failure (at most
    two, then a count); the whole text stays in the cells' `result.json`, the row's `status` guard-rail and the
    picture's hover (NT-445).
  - **Stored specs:** with no spec file in `configs/scenarios/`, the newest stored spec is the one whose hash the
    newest run recorded (`meta.json` `engine.spec_hash`), then by hash; never by file time.
  - **Thresholds (NT-364):** the "training alarms" column names the monitor thresholds file of each row's cells
    (`v1`, `v2`, a path, `not recorded`), and a board whose cells were watched by different files says so in its
    notes.
- **Long runs:** launch detached like any long job (next section) and resume with the same command.
- Notebooks 02-05 never pick an engine run by default (`pick_run` skips `runs/scenarios/` and any
  run whose meta.json has an `engine` section). Of the rest they take the newest by when it was made (meta.json
  `created_utc`, else the run id's stamp; NT-158), not by the directory's modification time.
- `neural-trade train` records `--epochs` as the run's `EPOCHS` in `config.yaml`, and both flags in meta.json `cli`
  (`epochs`, `calibrate`); `neural-trade backtest --out` writes `backtest.json` as strict JSON (`null` for a missing
  number such as the hit rate of a strategy without trades, never `NaN`; NT-158). The engine's `result.json` still
  writes `NaN` (the stability harness reads a NaN head score as a broken head; NT-158 (3), found in the batch).

### Seed ensembles (NT-315)

An ensemble scores the k single-seed cells of one configuration and fold as one forecaster, from their stored
predictions (`experiments/ensemble.py`; the maths is in the docstring of `serving/ensemble.py`). It takes the mean of
the raw P(up) logits, the mean of the raw deltas and the mixture variance. It then fits its own calibration pipeline
on its calibration block. Nothing trains, and it runs on the CPU.

| Task | How |
|---|---|
| Score a scenario's ensembles after its cells | `ensemble: true` (every seed and configuration) or `ensemble: {seeds: [0, 1, 2], configurations: [control]}` in the spec; `scenario run` scores them after the cells |
| Score a finished scenario (CPU, no training) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli scenario ensemble configs/scenarios/<s>.yaml [--store runs] [--out-store DIR] [--retry-failed]` (the spec's option, or every seed) |
| Explicit members, for example from two stores | `experiments.ensemble.score_members([run_dir, ...], out_store=DIR, scenario=..., settings=...)` |
| Serve one | `EnsemblePredictor(EnsembleBundle.from_record("<ensemble dir>")).predict(windows)`; the members must be trained with `run: {save_artifacts: true}` |

- **Identity.** The option is outside every hash. A spec with it keeps its spec hash, settings hash, cells and run ids.
- **Record.** `<store>/scenarios/<name>/ensembles/<ensemble id>/` holds:
  - `ensemble.json`: the members' run ids, seeds and directories, and k;
  - the scorer's files: `eval_report_<role>.json/.md`, `predictions_oos.npz`, `predictions_cal.npz`;
  - `calibration/` and `result.json`.

  The id `ens-<configuration>__f<fold>__k<k>-<8 hex>-<6 hex>` never equals a run id.
- **Readers.** `RunStore.run_dirs`, the index, the leaderboard, the comparator, `scenario rescore` and the sweeps never
  see ensembles. `RunStore.ensemble_rows` reads them by name, as configuration `<configuration>@ens<k>` with seed None.
- **Refusals.** The ensemble is refused, with the member's run id, when a member:
  - is missing or not done, or has no stored predictions;
  - has a non-finite head;
  - belongs to another fold, configuration or dataset, or repeats a seed.

  `scenario run` and `scenario ensemble` record the refusal as a failed ensemble; `--retry-failed` tries again into
  `-r2`. A group with a missing cell is listed as pending.
- **An out-store that cannot be written** (NT-478) stops the scoring at the first record: one error line, no
  traceback, and the printed report carries `error` and the `unscored` ensembles; both commands then exit 1.
  `scenario run` still prints its report of the trained cells.
- **Members from different commits** (NT-478): each member's commit is in `ensemble.json`; the row's
  `member_commits` and `mixed_commits` say so, and scoring logs a warning. A dirty tree counts as its own commit.
- **Serving refuses** (NT-478), naming it, a record whose members have calibration pipelines but whose own
  `calibration/` is gone, and a member bundle whose `meta.json` says it has a pipeline that is gone: either would
  serve without its temperature, shrinkage or conformal intervals. `run.calibrate` is the loss-weight pass before
  training; every engine cell fits its calibration pipeline whatever its value.
- **Cost.** Scoring costs about one cell's scoring on the CPU, plus reading k members' blocks. Measured on a loaded
  machine with k = 3 (`runs/impl_logs/nt-315/`): about 52 s per ensemble on the Binance timed layout, 38-43 s of it
  scoring. The long file's folds took about 140 s, most of it rebuilding the 4.6-million-bar file. Serving costs k
  trained networks (k trainings), and k forward passes and k models in memory for every prediction.

### Scale-free inputs: the `window_sigma` arm (NT-107)

An A/B arm sets `WINDOW_NORMALIZER: window_sigma` (default `window_relative`, unchanged; `WINDOW_SIGMA_FLOOR`
0.05). It needs the default multi-series `INPUT_SERIES` and `MODEL_NAME: gru_attention`; `Config.validate`
refuses anything else.

- **What changes.** Each window is divided inside `gru_attention` by its own scale u: the root mean square of
  its one-bar close changes times sqrt(mean `HORIZON_STEPS`), in target-scaler units, floored at
  `WINDOW_SIGMA_FLOOR`. Volume keeps its own scale. The heads are multiplied back: price by u, variance by u^2.
  The targets, the losses, the calibration and the served dollars keep their units.
- **The sigma feature.** The standardised log of u over the last close is one extra input channel. It is
  level-free and reaches the trunk, `meta_adjust` and the direction skip.
- **Composition.** With `TRUNK_INPUT_NORM: standardize` the sigma channel is standardised with the indicator
  channels. With `VARIANCE_CONTEXT` on, its 7 channels sit between the series and the sigma channel, and the
  variance heads read them as before (the context term then corrects a variance in units of u^2).
- **The record.** `artifacts/meta.json` holds `normalizer.window_sigma`: the feature's training mean and std,
  the mean horizon, the floor and `n_floored`, the windows per block at the floor (the train log prints it too).
- **Indicative CPU check** (`runs/impl_logs/nt-107/cpu_scale_check.py`, capacity_v1 control folds -96..-92). The
  test/train std of the close input is 1.46-2.62 with `window_relative` and 0.88-0.94 with `window_sigma`. A
  constant variance level in units of u^2 keeps its in-sample E[r^2]/E[v] out of sample (0.36-0.50 against
  0.42-0.50). A constant dollar variance is 2.3-7.0 times too narrow there. The window's own 60-bar scale
  overstates the next 10-20 bars' variance in its high-volatility windows, so a trained head must learn that
  correction. The A/B decides; it needs NT-329's per-arm learning rate (D-074).

### The ratio floor of the indicator channels (NT-369)

An A/B arm sets `INDICATOR_RATIO_FLOOR: 0.0001` (default `0`: off, today's graph, the golden run bit for bit). The
value is in the model input's price units: target-scaler units, or the window's own scale with `window_sigma`.

- **The defect it guards.** RSI, CCI, ADX/DMI, the Stochastic and Williams %R divide one move statistic by another
  of the same size. On a flat stretch both are exactly 0, and only an absolute `1e-8` guarded the division: 1/9000
  to 1/4000 of a price tick in the input's units. Every window's EWMA states start at 0, so a window whose first
  bars do not move (1.9% of one-bar closes in the bundled file are unchanged) sits there. 1e-6 input noise then
  moves RSI by 98 points, CCI by about 100 and ADX by 48, and P(up) at initialisation by 0.053 (qa-deep on NT-107).
- **What the floor does.** The denominator statistic is floored at F: RSI's G + L, CCI's mean deviation, ADX's
  EWMA(TR) and EWMA(+DM) + EWMA(-DM), the Stochastic and Williams range. Where the statistic is at least F,
  nothing changes, bit for bit. Below F the channel shrinks continuously to the value it already had on a flat
  stretch (RSI 0, CCI 0, DX 0, %K 50, %R -50). MFI and VWAP divide by the volume EWMA and are not floored;
  Bollinger's band width has always had the same floor (`sqrt(var + 1e-8)` >= 1e-4).
- **Flat values.** On an exactly flat window they hold bit for bit at input level 0. At a non-zero level float32
  rounds the soft extrema and the typical price's mean by about one step of the level, and the floor divides that
  by F. %K and %R read 50 within one or two such steps x 100 / F (0.12 points at a level of 1.9, 0.24 at 3.7; two
  steps on 8 of the 403 levels qa-deep tried, 0.48 points at -3.51), CCI 0
  within a few steps / (0.015 F) (up to 0.32); RSI, DI and ADX stay exactly 0. Today's form reads exactly 50
  there, through its relative range test, but CCI up to 43, because its 1e-8 guard divides the same rounding.
- **The bound** (Lipschitz, for noise bounded by eps0 on every OHLC value; `indicators/base.py`, "ratio floor").
  A one-bar move changes by at most 2 eps0, so G, L, +DM, -DM, TR and tp - mean each move by at most 2 eps0.
  - Where the floor binds, RSI and DI move by at most 100 x 2 eps0 / F points and CCI by 2 eps0 / (0.015 F).
    DX and ADX move by up to 100 x 4 eps0 / F, or 100 x 2 eps0 / F on a flat stretch. %K and %R move by
    100 x 2 eps0 / F on a flat stretch, where the soft extrema stay inside the noisy values.
  - Just above the floor, RSI keeps 100 x 2 eps0 / F, while %K, %R, DI and DX can move up to 100 x 4 eps0 / F.
  - At eps0 = 1e-6 and F = 1e-4 that is 2 points on a flat stretch, at most 4 near the floor's edge, and 1.33 for
    CCI.
  - These bounds hold in real arithmetic, and in float32 at input level 0. At a non-zero level float32 adds about 1-2
    steps of the level x 100 / F on top (the rounding in "Flat values"): under corner noise on a flat window at level
    -1.9, %K and %R moved 2.146 points and CCI 1.342 (qa-deep's re-QA of NT-369).
  - Gaussian noise has no fixed bound: its largest draw, and the response with it, grows with the number of values
    perturbed.
- **The cost.** A %K or %R range below F, and CCI in a window's first bars (its mean deviation starts at 0), now
  answer to noise in proportion to it, within the bound. The old forms snapped to exactly 50 there (the relative
  range test) or sat at +-1 / (0.015 alpha). On the reference windows the largest %K response to Gaussian noise
  of sd 1e-6 went from 0.0125 to 1.25 points. On qa-deep's busy windows CCI's went from 0.05 to 0.47 under noise
  bounded by 1e-6, and to 1.26 under Gaussian noise.
- **Why 1e-4.** 1.1 to 2.6 price ticks ($0.01) on the bundled file's folds, whose target scales are $113-$258:
  about the data's own resolution (the tick, and the $0.008 float32 step of a $110k price). It is three to four
  orders below each floored statistic's typical size, so it binds on flat stretches and in the first bars of windows
  that start nearly flat. A larger floor covers several ticks in a quiet market and binds far more often there.
- **Measured** (`runs/impl_logs/nt-369/`: the test block's first 3000 windows of the bundled file; the default
  network at initialisation, with qa-deep's seeds and redrawn direction heads; P(up) with `TRUNK_INPUT_NORM`
  measured on the training windows, as training does before its first step).
  - Gaussian noise of sd 1e-6 (one draw over the 3000 windows), off then 1e-4: RSI 98.4 then 0.63 points, CCI 23.6
    then 1.1, ADX 47.8 then 0.12; P(up) 0.031 then 0.00025. With `window_sigma`: RSI 98.8 then 0.88, CCI 11.8 then
    1.7; P(up) 0.074 then 0.00043.
  - The planted flat stretches of `tests/test_indicator_ratio_floor.py`, noise bounded by 1e-6, 200 draws x 8
    windows: %K, %D and %R at most 1.90 points, RSI 0.81, DI 0.48, ADX 0.25, CCI 0.99 (`bounded_noise.log`). Ten
    more seeds stay within 1.93, 0.94, 0.47, 0.25 and 1.03 (`bound_seed_check.log`). Off, up to 147. Gaussian
    noise of sd 1e-6 reaches 4.7 over 200 draws of these plants and 6.4 on qa-deep's.
  - Every price times 3 or 0.37 with `window_sigma` (float32 rounding, about one tick): CCI 640 then 18-26 points;
    RSI 99.9 (x3) and 0.5 (x0.37) then 8-10, because a cell below the floor now responds in proportion to a
    one-tick change instead of flipping only when a tick rounds to zero; P(up) 0.020 then 0.0026. A floor of 3e-4
    gains nothing more there (0.0021-0.0027) and binds on twice as many windows.
  - Where it binds: 79 of the 3000 windows (2.6%), in their first bars; switching the floor on moves P(up) at
    initialisation by up to 0.037 on them. On the golden `wide` fold, a quiet stretch where 1e-4 is about one tick,
    438 of its 2160 training windows, mostly the Stochastic on bars one tick wide.
  - qa-deep's probe left `TRUNK_INPUT_NORM` at the identity, so the raw channels (CCI up to +-1366 at bar 1)
    reached the GRU. There P(up) moved 0.053 under 1e-6 noise, 0.0024 with the floor.
- **The A/B decides** whether it becomes the default (D-025). The default change then adds
  `STORED_CONFIG_FILL["INDICATOR_RATIO_FLOOR"] = 0.0`, so stored runs keep their meaning (NT-323).
- **The discovered-indicators view** (`visualization/discovered_indicators.py`) draws raw windows, so it places a
  run's floor at F x one input unit: the run's target scale (from its `artifacts/meta.json`, or `target_scale=`),
  or the window's own u in quote currency with `window_sigma` (`input_price_unit`). It does so for the learned and
  the textbook lines alike. When it cannot find the scale, it draws the ratios without the floor and says so in the
  subtitle.

### The served variance: `VARIANCE_CALIBRATION` and `CONFORMAL_SCALE: har` (NT-438, NT-319)

An A/B arm sets `VARIANCE_CALIBRATION: scale` or `har` (default `none`: the variance head, unchanged, the golden run
bit for bit), or `CONFORMAL_SCALE: har` (default `realized_vol`, unchanged). Both are fitted by the calibration
pipeline on the calibration block only.

- **`scale`.** One k per horizon multiplies the head's sigma. k minimises the mean Gaussian CRPS around the served
  delta: that is the CRPS the evaluation report scores the network's variance by. har_anchor_s1's `encompass.py` takes
  its `net_k` at mean 0 instead. The served delta is small (beta 0 to 0.40 on the stored cells), so the two gains
  differ by at most 0.0001.
- **`har`.** The served variance is the report's `har` baseline. There is one implementation, `calibration/har.py`: it
  serves the report's `har` row, the served variance and the `har` interval scale.
  - The forecast: an OLS of the log future realised variance on four log realised variances (15, 60, 240 and
    1,440 bars) and 23 hour dummies, then k by CRPS at mean 0.
  - It reads the 1,440 bars before each decision bar and the bar's hour from the frame's `timestamp` or `Date`
    column. A window carries neither.
- **Refused by name** (`calibration.har.HarError`, no fallback):
  - a decision bar with fewer than 1,440 bars before it;
  - a calibration block whose decision bars span fewer than 2,880 bars. This is the tactical branch's two-day rule,
    which applies to the block the regression is fitted on. A timed layout's default `CAL_MINUTES` of 2 days spans
    2,879 bars and is refused;
  - a calibration block that misses an hour of the day, or whose design is rank-deficient;
  - a frame without a timestamp column;
  - `Predictor.predict` without `har_context=calibration.har.har_context(df, decision_bars)`, and
    `Predictor.predict_last` on a bare close series.
- **Predictor's frame paths** (`predict_frame`, `predict_windows_frame`, the CLI). They serve only the windows with
  1,440 bars of history, log how many they dropped, and refuse a frame where none is left.
  `Predictor.needs_history` says whether a bundle needs this.
- **Every reader takes the served variance:** the report, the stored predictions, the strategies, the `sigma`
  interval scale, the bundle's `var_scale` and `Predictor`.
  - Stored predictions keep the head's own variance as `variance_raw__h<i>` beside `variance_calibration`.
  - `calibration/pipeline_meta.json` records the mode, k and the HAR's coefficients. A bundle saved before NT-438
    loads as `none`.
- **A sigma scaled by CRPS is not a standard deviation.** The moves are heavy-tailed, so the Gaussian that is best by
  CRPS is narrower than they are: on the Binance calibration days the head's own sigma is right as a standard
  deviation at 15 minutes (the moves divided by it have a root mean square of 1.01), the CRPS-best scale is 0.84 of
  it (0.86 for a t with 4.5 degrees of freedom), and the central 99% Gaussian interval of the scaled sigma held 96.2%
  of the moves; so a `scale` sigma, about 15% below the standard deviation, must not be read as one for position
  sizes, stops or the probability of a large move (`har`'s k is fitted by CRPS too, not measured; `nt-hyp-night`
  `runs/experiments/shape_s1/REPORT.md`, a stage-1 CPU screen not yet reviewed).
- **Measured on stored cells, exploratory** (`runs/impl_logs/nt-438/check_stored_cells.txt`). These are the `hygiene`
  cells of funnel_night_v1, scored on their out-of-sample blocks. Choices have already used these folds.
  - Mean h1 CRPSS against the network as served, set A (9 folds): `scale` +0.0076 [-0.0001, +0.0153], `har` +0.0169
    [+0.0084, +0.0255].
  - The same on set B' (5 folds x 3 seeds): `scale` +0.0089 [+0.0043, +0.0136], `har` +0.0136 [+0.0082, +0.0190].
  - The h1 interval coverage at 0.90: `har` 0.901 and 0.904, against `realized_vol` 0.901 and 0.898, with intervals
    about 4% narrower. The HAR scale is fitted on the same block as the conformal quantile, so split conformal's
    guarantee holds only approximately.
- **Adopting either one** needs a pre-registered study on folds that no choice used (D-025, D-070, D-090).

### Epoch selection on proper scores (NT-103, D-053)

An A/B arm sets `EPOCH_SELECT_METRIC: proper_scores` (default `val_loss`: D-011's rule, today's code path, the golden
run bit for bit).

- **The score.** Every epoch logs `val_proper_scores = val_dir_loss / val_dir_loss(first epoch) + val_crps_loss /
  val_crps_loss(first epoch)`: the direction BCE and the Gaussian CRPS, each summed over horizons, before their loss
  weights. The first epoch is the first of this fit, so it always scores 2.0, and a warm start normalises by its own
  first epoch. `training/callbacks.py` `ProperScores` computes it right after `LearningRateInEffect`, before every
  callback `CALLBACKS` lists, from the epoch's logged values: no cost per training step (D-018).
- **What follows it.** EarlyStopping (`EARLY`) and `model_checkpoint` monitor `val_proper_scores`. With
  `early_stopping` in `CALLBACKS`, the trainer serves its argmin however the run ends: the stopper fires, the run
  reaches `EPOCHS`, or the notebook's Stop ends it. Without it, the last epoch is served (NT-481).
  `ReduceLROnPlateau` stays on `val_loss` (`PATIENCE`).
- **The record.** `status.json`, `artifacts/meta.json` and the TrainResult carry `weights_select_metric` and
  `weights_select_value` (the score at the served epoch); `weights_val_loss` stays that epoch's validation loss. Runs
  before NT-103 lack both keys and selected on `val_loss`. The training dashboard, `notebook/longrun.py` and the run
  report mark the best epoch by the run's own metric.
- **Refused by `Config.validate`:** `DIRECTION_LOSS` other than `bce` (focal + dice is not a proper score, D-006), and a
  `LOSS_NAME` other than `custom_loss` or `pnl_utility`. A zero loss weight is not refused: both terms are computed on
  every validation step whatever their weights.
- **Fails loudly.** If the first epoch's `val_dir_loss` or `val_crps_loss` is missing, non-finite, zero or negative,
  or its validation pass masked a non-finite head or loss term (`val_masked_*`), the run stops with
  `ProperScoresUnusable`. A later epoch with such a mask scores NaN: it is never selected and counts towards the
  patience.
### Options for pre-registered studies (NT-063, NT-324, NT-437 (3))

The engine's options for the designs of the window-free plan ("Pre-registered designs") and D-046, D-070, D-082 and
D-090. Each is off by default: a spec without it keeps every cell, hash and run id
(`tests/test_engine_options_nt063.py` checks every spec in `configs/scenarios/`). Code: `experiments/scenario.py` and
`experiments/runner.py` (their docstrings), `experiments/speed.py`.

```yaml
schema_version: 1
name: ab_example
base_config: ../default.yaml
overrides: {N_FOLDS: 8, DETERMINISTIC_GRU: true}      # 8 walk-forward folds (-1 is the test fold); D-082
variants:
  control: {EPOCHS: 20, EARLY: 6}
  treatment: {EPOCHS: 20, EARLY: 6, LAMBDA_HD: 0.0}   # its own LAMBDA_HD stays: an ablation arm
folds: [-6, -5, -4, -3, -2]                            # judgement folds (D-046)
seeds_by_fold: {-6: [0], -5: [1], -4: [2], -3: [3], -2: [4]}   # each fold its own seed, the same in both arms (D-090)
lambda_calibration: {mode: once, fold: -7, seed: 0}    # measured once on a dev fold before the judgement folds
run: {calibrate: true, cap_extension: true}
```

| Option | What it does | Where it shows |
|---|---|---|
| Run order (always, NT-324) | Cells train fold-major; inside a (fold, seed) the arms alternate A B, B A, ... (ABBA); a resume keeps the done cells and trains the rest in the same order. The order changes no cell, hash or run id. | `runner.run_order`; meta.json `engine.started_utc` |
| `scenario speed SPEC --arms A B [--markdown]` | The paired per-fold ratio of `sec_per_step` (B over A) from cells of one (fold, seed) that trained next to each other; the geometric mean over folds with a 95% t interval when there are two or more folds. Pairs that did not train next to each other, or lack a timing, are listed and left out. | stdout (JSON or Markdown) |
| `seeds_by_fold: {fold: [seeds]}` | Each fold trains its own seeds, the same for every arm; in place of `seeds:` (both, a sweep, or an ensemble whose seeds a fold lacks are refused). | spec hash only |
| `lambda_calibration: {mode: once, fold, seed}` | The loss weights are measured once by the trainer's own calibration pass (`train_and_evaluate(loss_weights_only=True)`) on the shared configuration (`base_config` and `overrides`, no variant) at that dev fold and seed; the test fold is refused. Stored in `scenarios/<name>/lambda_calibration.json` (fold, fold_id, seed, configuration hash, commit, the weights and everything the pass returned) and never overwritten; one runner measures under a claim, a second waits for the file. Every cell trains with these weights and no pass of its own; a `LAMBDA_*` a variant sets stays its own; `ABLATE_LAMBDAS` applies last. A file of another configuration, fold, seed or commit, or a cell that finds no file, stops the run before training. Needs `run.calibrate` (default true). | settings hash; meta.json `engine.lambda_calibration` (frozen and variant fields), `engine.spec_values` |
| `EPOCHS`, `EARLY` per arm | Config fields: a variant sets them. **Early stopping off** for an arm: set its `EARLY` to its `EPOCHS` or more; every epoch trains and the best-validation epoch is served, restored after training (D-011). A `CALLBACKS` list without `early_stopping` serves the last epoch instead: not for a study. | meta.json `engine.early_stopping` (`on`, `off`, `none`, the served epoch) |
| `run: {cap_extension: true}` | A cell whose training ran all `EPOCHS` epochs without early stopping ending it is trained once more, same configuration, fold and seed, at 2 x `EPOCHS`; an extension is never extended. Both runs stay; the extension is the cell's result. Arms with early stopping off are refused. `scenario plan` names the possible extensions; a cell can cost up to three times its own training. | settings hash; result.json `cap` and `extends`; meta.json `engine.cap_extension`; `scenarios/<name>/supersede.json` (NT-441's record: the leaderboard, the comparator and the rescore use the extension) |
| GPU-free reading (always) | Each cell that trains records a 3-sample `nvidia-smi dmon` reading at its start (about 3 s; a record, not a gate; the sweep's launch gate is NT-422). A `run.train: false` cell reads nothing. | meta.json `engine.gpu_at_start` |

- **Identity.** An option that trains a cell with fields away from its spec values (the frozen weights, the doubled
  `EPOCHS`) records those fields' spec values in meta.json `engine.spec_values`; `config_hash_of_dir` computes the
  cell's identity with them, so a resume, the rescore and the ensembles find the run as the spec's cell.
- **Not built:** a re-time of a slow cell (`retimed_from`); see the backlog.

### Masked validation epochs, and when the minimum is served (NT-481)

- **Which epoch is served.** The best epoch (the first strict minimum of the selection metric) is served only when
  `CALLBACKS` holds `early_stopping`. Without it the trainer serves the last epoch, while `model_checkpoint` still
  writes the best one to `MODEL_PATH`. This holds under both metrics.
- **A masked validation epoch is not eligible.** An epoch whose validation pass masked a non-finite value (any
  `val_masked_*` counter above 0) has a `val_loss` that can read low. On `val_loss` the stopper
  (`MaskAwareEarlyStopping`) and `model_checkpoint` (`MaskAwareModelCheckpoint`) never take such an epoch as the best,
  and its patience counts it as no improvement. `proper_scores` already scores it NaN. A run without a masked
  validation epoch serves and checkpoints exactly the epoch it did before. None of the 368 stored runs that log the
  counters had a masked validation epoch (`runs/impl_logs/nt-481/masked_epochs.txt`).
- **When every epoch is masked**, the run falls back to the old rule: it serves and checkpoints the lowest `val_loss`.
  It says so in the log and in `weights_source`.
- **The record.** `status.json`, `artifacts/meta.json` and the TrainResult list the masked epochs (`val_masked_epochs`,
  1-based) and say whether the served one is among them (`weights_epoch_masked`).
- **A failed first epoch.** When `ProperScoresUnusable` stops a run, the trainer writes `failed: true`, `done: false`
  and `error` (type and message) into the run's `status.json`. This covers notebook and CLI runs too; an engine cell
  also has its result.json.
- **How the two scores are averaged.** `val_dir_loss` and `val_crps_loss` are means over the validation batches,
  weighted by batch size. Within a batch, the direction BCE averages the rows outside the deadband. So
  `val_dir_loss` is not the mean over all surviving rows pooled across batches.
- **What the CRPS scores.** The CRPS of each row is cut at 100. It always scores a normal law with the predicted mean
  and variance, also under `NLL_KIND: student_t`, which trains a Student-t likelihood.
- **A zero direction weight under calibration.** `LAMBDA_DIR: 0` stays 0 through the loss-weight calibration pass, as
  `LAMBDA_CRPS: 0` does. It takes no part in the pass's reference. Before NT-481 the clamp lifted it to
  `CALIB_LAMBDA_MIN`, and the preflight blocked the run. No stored run had configured it.

### Paired comparator ("A beats B", NT-032, D-025, D-046)

`src/neural_trade/experiments/comparator.py`: a pre-registered paired test over two engine scenarios'
runs, for every "A beats B" verdict D-025 asks for (learned against frozen, a loss term on against
off, any two scenarios). It never trains, and it never touches the sqlite index: it reads the run
directories `scenario run` already wrote directly (meta.json / result.json), so `runs/index.sqlite`
is unchanged by a compare.

**The unit of inference is the judgement fold, not the (seed, fold) pair (D-046).** Seeds trained on
the same fold share that fold's block noise (the same bars, the same realised path); treating them as
independent pairs inflates the false-"beats" rate well past 5% (measured: 0.069-0.314 for one fold x
5 seeds, depending on the minimum effect). A comparison therefore needs `min_folds` (>= 5, never
lower) distinct judgement folds with a usable pair; within each fold, its seeds' paired differences
are averaged first, and the paired test runs over those fold means.

**The test takes the folds as independent (D-090).** Overlapping training blocks, or one seed used on every fold,
correlate the per-fold differences, and the interval is then too narrow: a nominal 95% interval over 5 folds covers 0.91
at a common correlation of 0.1 and 0.81 at 0.3; over 15 folds, 0.79 and 0.56 (`runs/impl_logs/nt-178/`). A verdict's
SPEC states what its folds share, and its REPORT gives the break-even correlation. The result carries both (NT-437);
the markdown prints them under "What the folds share (D-090)":

- `break_even_correlation`: one entry per judged verdict (the primary metric, the non-inferiority read, each
  guard-rail). `rho` is the largest common correlation between the folds' differences at which the verdict still
  holds, `(q^2 - 1) / (q^2 + n - 1)`, with `q` the mean's distance from the threshold in half-widths, on the bound
  the verdict was judged on and at the level it used (`comparator.break_even_correlation`; with the lower bound it
  is `runs/impl_logs/nt-178/fold_correlation.py` `break_even`). It is a sensitivity, not an estimate of the
  correlation. `rho` is null, with a `note`, for a verdict that holds no side (inconclusive, undecided: a positive
  correlation only widens the interval), for the exact Wilcoxon interval of `estimator: hodges_lehmann` (the formula
  is derived for the t interval), and for a zero half-width. `fragile` is true when `rho` is below the folds' mean
  share of training bars (the larger of A's and B's), null when that share is not recorded. The share is a proxy for
  the correlation of the differences, not a measurement of it; seeds reused across folds correlate them too, and the
  share does not count them.
- `folds_share`: from each compared run's `meta.json` `blocks.train` (the first and last decision bar) and its bar
  size, the share of training bars of every pair of judgement folds, `shared / sqrt(bars x bars)` (the correlation
  of two block means of independent per-bar noise: 1 for one block, 0 for disjoint ones; bars counted by time, so a
  gap in the data counts as bars), its mean and maximum, per side; `same_blocks`; and the seeds per fold with
  `seeds_reused`, the seeds more than one fold uses. A run that records no training block gives `not_recorded` with
  the runs named, never 0. capacity_v1's nested blocks give a mean of 0.686 (max 0.893); funnel_night_v1's stage 3
  gives 0 with seeds 0, 1 and 2 on every fold (`runs/impl_logs/nt-441/folds_share_check.txt`).

**Superseded cells (NT-441).** A scenario's supersede record (`<root>/scenarios/<scenario>/supersede.json`, NT-168,
the leaderboard's "Superseded cells") is applied before pairing, through `leaderboard.apply_supersedes`, the board's
own function: the recorded cell is replaced by its re-run, which may live in another store, and the re-run is held to
the same pairing rules (fingerprint, preflight, registration time). A record that cannot be applied exactly (the
re-run missing, or unscored: not `done`, or `done` with no score; a re-run of another cell, or on other data, another
setup or another judged block, the comparator's fingerprint, where both runs recorded the field; an old cell the
scenario does not hold; a cell superseded twice; a chain of records, where one record replaces another's re-run, in
any order in the file: write one record from the first cell to the last re-run; a malformed file) raises the board's
`SupersedeError` and nothing is compared: `compare` exits 2 ("compare refused"). Every reader below refuses the same
records with the same message.
The result's `superseded` names each replaced cell, its re-run, the decision and the reason, which side it belongs to
("neither" for another configuration of the scenario) and whether it is behind a pair (`in_pairs`). With the record,
`configs/compares/loss_prune_v1_ece0.yaml` read from `runs` gives D-057's numbers (`runs/impl_logs/nt-441/`). A
stored result is not rewritten when a record is added later: it stays the record of what was judged then
(`runs/compares/loss_prune_v1_ece0/result.json`; D-057's result is in the re-run's own store,
`runs/loss_prune_v1_ece0_f39_rerun/compares/loss_prune_v1_ece0/`). The same function, with the same errors, applies the
record in the control panel's comparison (notebook 06, `panel_compare.aggregate_selection`), in `scenario rescore`
(`rescore.select_cells`: the replaced run is listed as skipped with the record's decision, and its re-run is re-scored
in its place) and in a sweep; the board applies it already. A reader of part of a scenario (one trial of a sweep, one
configuration) takes it through `leaderboard.scenario_rows`: the records are applied to every cell of the scenario,
then the part is chosen, so a trial's score, its health check and the re-run board read the re-run, as the whole board
does. `apply_supersedes` given only part of a scenario checks a record whose cell lies outside it against the whole
scenario, with the same errors: a record of another trial's cell does not stop a sweep, a wrong one does. The panel's
compare tab shows a refusal in its status line, as the board does, and its verdict view shows the superseded cells and
"What the folds share (D-090)" in `report.md`'s words (a result stored without them shows as before).

| Task | Command |
|---|---|
| Compare two scenarios by a pre-registered spec | `$PY -m neural_trade.cli compare configs/compares/<name>.yaml` |
| ...and write `result.json` / `report.md` | `$PY -m neural_trade.cli compare configs/compares/<name>.yaml --out runs/compares/<name>` |
| ...and add the calibrated null/power simulation | `$PY -m neural_trade.cli compare configs/compares/<name>.yaml --simulate [--n-sim N]` |

Exit codes: `0` a verdict was reached (any of "A beats B" / "B beats A" / "inconclusive"); `1` the
comparison was refused (too few judgement folds, a pre-registration violation, an ambiguous
configuration, a pair-count mismatch: see `refusal_reason` and `excluded_pairs`); `2` the spec itself
is malformed (unknown key, invalid value) before any comparison is attempted, or a scenario's supersede record
cannot be applied (above).

**Writing a spec** (YAML; `neural_trade.experiments.comparator.CompareSpec`):

```yaml
name: learned_vs_frozen_h1_auc          # also the registration sidecar's name (below): pick a new name for
                                         # a materially different comparison, never reuse one for an edited spec
scenario_a: reference_learned           # runs/scenarios/<scenario_a>/ (must already exist when you compare)
scenario_b: reference_frozen            # runs/scenarios/<scenario_b>/
configuration_a: default                # optional: which scenario configuration to use, when a scenario has
configuration_b: default                #  more than one (a spec's variants/grid, NT-026); required whenever a
                                         #  (seed, fold) is shared by more than one configuration (refused
                                         #  otherwise -- never guessed, D-046)
duplicate_policy: refuse                # refuse (default; lists the run ids), latest, or average: how to
                                         #  handle more than one done run for the SAME (seed, fold, configuration)
metric: h1/direction/auc                # a key of result.json's "scores" (the same names the index's
                                         # scores table and notebooks use, e.g. h1/variance/crpss,
                                         # backtest/sharpe_net, a coverage metric -- any of them work the same)
direction: higher_better                # or lower_better
metric_kind: diff                       # or log_ratio: ln(A/B) (or ln(B/A) under lower_better)
min_effect: 0.01                        # the minimum practical effect, fixed before any GPU time
judgment_folds: [-5, -4, -3, -2, -1]    # FOLD_INDEX values no earlier choice used (D-025); a pair on
                                         # any other fold is excluded, not silently dropped
min_folds: 5                            # >= 5, never lower (D-046): the number of DISTINCT judgement
                                         # folds needed for a verdict, not the pair count
min_pairs: 5                            # a secondary floor on the total (seed, fold) pair count
pairs_planned: 5                        # optional: refuses a comparison with any other pair count
                                         # (no peeking); a list (one per look) when looks > 1
alpha: 0.05
registered_utc: "2026-09-30T12:00:00Z"  # REQUIRED: there is no "now" default (a spec that does not
                                         # declare this is not pre-registered). Refused if any compared
                                         # run started before it. Accepts this ISO form or the run
                                         # store's compact form (20260930T120000Z). If the spec file is
                                         # committed to git AND the working copy matches that commit
                                         # exactly, its last commit time is used instead (more
                                         # trustworthy than a string nothing stops you editing) -- see
                                         # "registered_utc_source" in the output. An uncommitted edit
                                         # (the working copy differs from HEAD) never borrows the old
                                         # commit's time, nor this declared value (an edit keeps it):
                                         # it counts as registered at compare time, source "compare
                                         # time (working tree differs from HEAD)", so any run that
                                         # already exists makes it post hoc and it is refused. Commit
                                         # the spec before the runs start.
estimator: mean                         # or hodges_lehmann (+ its exact Wilcoxon interval): robust to
                                         # one bad fold, D-037. No exact 95% Wilcoxon interval exists
                                         # below n = 6 folds (n_folds = 5 always falls back); the
                                         # comparator falls back to the t interval rather than
                                         # mislabelling a lower attained confidence as 95% (D-046)
non_inferiority_margin: 0.02            # optional: adds a pass/breach/undecided non-inferiority read
looks: 1                                # > 1: a Pocock two-look design (D-037); the per-look alpha
                                         # tightens automatically (neural_trade.metrics.statistics.pocock_alpha);
                                         # pairs_planned is still enforced at every look
guard_rails:                            # judged by the SAME paired test over folds, never a point tolerance
  - metric: h1/variance/crpss
    direction: higher_better
    max_degradation: 0.01               # breach iff the CI is confidently worse than this
noise_sd: 0.02                          # for --simulate: the null/power check (see below), when the fold and
                                         # seed noise are not modelled separately; or give
seed_sd: 0.015                          #  seed_sd (between seeds sharing a fold) and
block_sd: 0.01                          #  block_sd (the fold's own, shared-by-every-seed noise)
root: runs                              # the run store root (default "runs")
```

**Registration is two separate, both-enforced checks (D-046).** (1) `registered_utc` (or the spec
file's git commit time, when it has one AND the working copy matches that commit -- an uncommitted
edit falls back to the declared value instead) must predate every compared run's `created_utc`.
(2) The spec's *content* is locked the first time a `name` is compared: `<root>/compares/<name>/registration.json`
records its `spec_hash`, and a later call under the same name whose hash differs (anything edited,
even with `registered_utc` untouched) is refused. Practically: write the spec, run `compare` on it
once (even before enough runs exist -- it still records the hash) to lock it in, and give a genuinely
revised comparison a new `name`.

A pair is excluded (listed, with its reason and BOTH sides' values, in `excluded_pairs`), not
silently dropped, when its fold is not in `judgment_folds`; its dataset, setup or **judged
out-of-sample block** fingerprint (`dataset_sha256`, `bar_minutes`, `HORIZON_STEPS`, `LOOKBACK`, and
all four of the block's own `start`, `stop`, `first_timestamp`, `last_timestamp` when present -- an
anchor hash per block, D-037; two blocks sharing the same bar indices but different timestamps, e.g.
a slice of a different file, still count as a mismatch) differs between A and B; its metric is
missing; a `log_ratio` metric is non-positive; more than one configuration shares a (seed, fold) and
none was named (`configuration_a` / `configuration_b`); or more than one done run exists for the same
(seed, fold, configuration) and `duplicate_policy` is `refuse` (the default). The whole comparison is
refused (`verdict: "refused"`, exit code 1) when fewer than `min_folds` judgement folds have a usable
pair, fewer than `min_pairs` total pairs survive, either registration check fails, or the pair count
does not match a pre-registered `pairs_planned`. The verdict ("A beats B" / "B beats A" /
"inconclusive" / "refused") comes from the paired interval, over fold means, against `min_effect`;
every guard-rail gets its own pass/breach/undecided the same way.

`--simulate` adds a fast (well under a second for 1,000+ simulations), seeded null/power check
(D-025's acceptance criterion, D-037's "calibrated to the measured variance components") that models
the real fold x seed structure: each simulated fold draws one shared `block_sd` value (or `noise_sd`
when seed/block are not modelled separately), and each of its seeds adds independent `seed_sd` noise
on top, then the fold mean is what the paired test actually runs over -- the false "beats" rate under
a true null effect (must be <= 0.05 + its own Monte Carlo error) and the power at twice `min_effect`.
The CLI calibrates the simulated design (`n_folds`, `seeds_per_fold`, shown in the output) to the
comparison's OWN actual pairing (`comparator.observed_design`: the number of judgement folds that
paired at least one run, and the pair count divided by that), not a guessed default -- a simulation
run before any pairs exist falls back to `(spec.min_folds, 1)`.

Two building blocks the D-037 amendment asks for are library functions, not spec keys (a study wires
them into its own spec / reporting): `comparator.per_fold_retention` (the generic
`r_f = mean(diff) - baseline / denom` one-sided check A/B-1 will use for its CRPS-edge retention
margin) and `comparator.intersection_union_verdict` (ADOPT only when every named component passes;
a breach on a name in `owner_route` routes to the owner instead of rejecting, for a D-018 speed
guard-rail). What is not implemented (contention/re-time metadata, the literal A/B-1 primary metric,
infinite pairs kept in the rank statistic rather than excluded) is documented in `comparator.py`'s
module docstring and the NT-032 backlog entry.

### The Binance blocks kept for one stage 3 (question B)

The forward file `nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` is cut into 29 blocks of 14,851 minutes that tile without a
gap; the last is the lockbox. The table is `runs/experiments/nt107_nt395_s2/fold_audit.txt`. **No forecast choice has
read five of them; a SPEC that calls blocks unseen names these ranges (UTC, both ends included):**

| block | first minute | last minute |
|---|---|---|
| B'(-1) | 2025-12-17 21:41 | 2025-12-28 05:11 |
| B'(5) | 2026-06-21 12:59 | 2026-07-01 20:29 |
| B'(6) | 2026-07-22 11:32 | 2026-08-01 19:02 |
| B'(7) | 2026-08-22 10:05 | 2026-09-01 17:35 |
| B'(8) | 2026-09-22 08:38 | 2026-10-02 16:08 |

From 2026-10-02 16:09 to the end of the file is the lockbox.

**What has touched them, without a forecast choice** (2026-12-23, NT-474):

- **Labels of the block before.** The last 20 minutes of A(5) to A(8) (stored folds -5 to -2) have labels that end inside
  B'(5) to B'(8). Every study on set A read them, `funnel_night_v1` included. A stage 3 therefore drops the first 20
  minutes of these blocks.
- **Calibration blocks.** The validation and calibration days of later folds lie inside them, in our own cells and in
  `unseen_days_s2`. This is allowed: a later fold may calibrate on earlier days.
- **A judgement without a network.** `funnel_night_v1`'s price-only logistic was scored on B'(5) to B'(8).
- **The training monitor.** Three held-out cells of `monitor_oos_v1` read the first 7,426 minutes of B'(5), B'(6) and
  B'(8), for alarms only.
- **A self-test.** On 2026-12-23 at 02:42 the test of a data loader (`policynet_s1/data.py`, second session) summed the
  returns of one random position over the whole file, the lockbox included. Nothing was chosen, and the test now reads
  another file. The first version of `tail_reversal_s1` took two thresholds from prices inside the blocks; its rerun does
  not.

### Screen mode

Mass, sub-30-second CPU/GPU trials over a grid and/or a random/LHS sample of Config fields (NT-088,
`docs/research/2026-09-29-screen-plan.md`): level 1 of the plan finds broken math and unstable
hyperparameter regions on hundreds of tiny (reference size: a 6-hour training block) configurations;
it ranks nothing (level 2 re-runs survivors through `scenario run` on a real block, where quality is
measurable). Code: `src/neural_trade/experiments/screen.py`, a separate path from the experiment
engine above (`scenario run`'s scoring is untouched; a change here never touches it).

| Task | Command |
|---|---|
| Run or resume a screen (CPU: `CUDA_VISIBLE_DEVICES=-1`) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli screen configs/screens/example_6h.yaml [--store runs] [--max-trials N]` |
| Split a screen across N processes (disjoint shards, their union is every trial) | `CUDA_VISIBLE_DEVICES=-1 $PY -m neural_trade.cli screen configs/screens/example_6h.yaml --shard 0/3` (repeat with `1/3`, `2/3`; NT-035's 3-process ceiling) |

- **Spec** (YAML, `schema_version: 1`, `configs/screens/`): `name`, `base_config` (a flat Config
  YAML, relative to the spec), `overrides` (applied to every trial), `grid: {axes: {FIELD:
  [values]}}` (a Cartesian grid, like a scenario's `sweep.axes`), `sample: {n, method: random|lhs,
  seed, space: {FIELD: {low, high, log}}}` (drawn in addition to, not crossed with, the grid;
  every field needs explicit `low`/`high` bounds, since most Config fields have no upper bound),
  `slices` (a non-empty list of `DATA_END` timestamps, or `null` for today's newest-bars behaviour;
  a screen trains the SAME configuration on different points in history, e.g. quiet vs. volatile
  weeks), `seeds`, `run: {calibrate, epochs}` (`epochs`, if given, sets `EPOCHS` for every trial),
  and `rules` (below). Every `(grid point or sample point) x slice x seed` is one trial. Unknown
  keys and unknown or invalid Config fields (in `overrides`, `grid.axes` or `sample.space`) are
  refused before anything trains, the same way a scenario spec is (`Config.field_names()`).
- **DATA_END** (Config field, `core/config.py`): ends the prepared data at this timestamp instead
  of the file's newest bar (`None`, the default: today's behaviour everywhere else, including
  `scenario run`). The slice is taken in `DataProcessor.load_and_prepare_data`, BEFORE
  `MAX_SEQUENCE_COUNT` trims from the end of the slice, so a trial's training block sits anywhere
  in history, not only at the file's tail. **Protected span (D-020, NT-091):** one rule, in
  `data.processor.apply_data_end` (its only home), for every path that loads bars: a plain Config
  (training, `train --set DATA_END=...`, `split_arrays`, the notebooks), a scenario (the engine's
  `experiments.dataset` layout and fingerprint, then the trainer), a screen and `lr-range`. A `DATA_END`
  is refused when it falls within the protected span of the FULL file
  (`data.processor.protected_start`):
  - a file spanning at least 64 days: its last `DATA_END_PROTECTED_DAYS` days (default 64), which may
    be raised but **not lowered** (a lowered value is refused, whatever the `DATA_END`);
  - a shorter file (the bundled 30-day CSV, the test fixtures): its last `DATA_END_PROTECTED_DAYS`
    days, and **at least the test block of the default layout's latest fold** (from that block's first
    input bar), the block notebooks 02 to 05 report. On the bundled file that block starts at
    2025-11-05 05:35 UTC, so `configs/screens/example_6h.yaml` may lower the span to 2 days and keep
    its slices (2025-10-20, 2025-10-28), but no `DATA_END` reaches into that block. A file too short
    for the default layout is protected whole.
  - `DATA_END` unset (`null`) is today's behaviour: the newest data, with the fold layout's own test
    block; nothing is checked.
  - **A stored run stays readable.** A configuration read back from a run directory or bundle
    (`Config.from_stored_yaml` / `from_stored_dict`) is not refused: reading or rescoring it works and
    logs a warning that it would be refused today. On 2026-12-23 none was: 877 stored `config.yaml`
    (26 with a `DATA_END`), the 22 slices of `runs/screens/` and the shipped specs all pass
    (`runs/impl_logs/nt-091/scan_first.log`, `scan_final.log`).

  A screen checks every trial before ANY trial trains (`experiments.screen._preflight_data_end`: one
  violating slice refuses the whole run), and it also refuses the implicit `DATA_END: null` ("use the
  newest data"), which is always inside the protected span: a screen spec always needs an explicit,
  sufficiently old `DATA_END`.
- **The light training path.** A trial trains through `experiments.screen._run_trial_light`, not
  `train_and_evaluate`: no baselines, backtest, random null, stored predictions (`*.npz`),
  checkpoints or serving bundle, and — by default — no per-trial run directory at all (only the
  JSONL row below). `run.calibrate` switches the pre-training loss-weight calibration pass on or
  off, same meaning as a scenario's `run.calibrate`. The file is loaded and preprocessed once per
  process (NT-091: each `DATA_END` slice is cut from that frame, `DataProcessor.prepare_frame`; it used
  to reload the file, about 38 s per slice on the long file). The slice
  AND its sliding windows (`DataProcessor.build_windows`, the part that loops every bar — 10-18s on
  the long file) are each cached **once per data key per process**
  (`experiments.dataset.data_key`, which already covers every Config field that can change the
  prepared bars or the windows, `DATA_END` included): many trials that only vary a hyperparameter
  like `LR` share one load AND one windowing pass. Only the fold split, target scaling and window
  normalisation (`DataProcessor.prepare_datasets_from_windows`, cheap: no per-bar loop) and the
  model itself are built fresh per trial, since fields outside the data key (`N_FOLDS`,
  `VAL_FRACTION`, `CAL_FRACTION`, `WINDOW_NORMALIZER`, `FOLD_INDEX`, `BATCH_SIZE`, ...) may still
  vary trial to trial.
- **The training preflight** (NT-338, D-074; "Preflight: reading preflight.json" below). Every trial runs it before its
  first step, where `train_and_evaluate` does (after the model, the optimizers, the calibration pass, `ABLATE_LAMBDAS`
  and the callbacks): the effective-configuration check (in a reused-graph group it checks the per-trial reset, since the
  group's model holds the trial's own Config) and the knob census, which the trials of a screen share (its cache key keeps
  only each continuous knob's zero or non-zero state, and leaves out `SEED` and `DATA_END`), so a screen pays about one
  cold census (about 20 s at the reference config) per structural group; shards of one screen compute it once, the
  others wait on its lock (NT-381). The mathematics at initialisation (NT-326) are
  not run: they are measured at each configuration's exact values, about 25-35 s at the reference config, about a trial's
  own training time (`experiments.screen.SCREEN_MATHS_SKIPPED`, in every row). The row's `preflight` holds the mode, the
  verdict, the census's status and cache state, `maths_skipped`, every finding and the seconds. Under `PREFLIGHT: block`
  (the default) a violation stops the trial before training: `passed: false`, the violations as `reasons`, empty
  `health`; under `warn` the trial trains and its row fails with the same reasons.
- **Health numbers and rules.** Every trial's JSONL row (`<store>/screens/<name>/results.jsonl`,
  one line per trial) carries: whether every logged value was finite, `nonfinite_grad_steps`, each
  clip group's clipped share and the clip rule's statement (next point), the joint gradient norm's
  telemetry (`joint_grad_norm_max`, `joint_grad_norm_mean` and `joint_grad_norm_above_clip_share`
  over the judged, logged updates with a finite norm, `joint_grad_norm_steps` of them; a small
  per-batch sampler reads the exact epoch accumulator `CustomTrainModel` already keeps; "logged
  steps" respects `TRAIN_METRICS_EVERY` — screens usually set it to 1 for exact per-step numbers,
  since the cost is negligible at screen sizes), the training loss's first-to-last-epoch drop, the
  final validation loss, each loss term's share of the final total loss (WEIGHTED by that term's actually-applied lambda — read from the trained
  model itself (post-`run.calibrate`, post-`ABLATE_LAMBDAS`), not the pre-run `cfg.LAMBDA_*` — see
  `experiments.screen._term_multiplier` — so a huge `LAMBDA_*`, or one calibration rescaled, still
  shows up as its true share and `max_term_share` can catch it), per-horizon direction AUC on the validation block (labelled
  with its noise level, D-012: `n` and `n_eff = n // horizon bars`), the trial's config diff,
  `DATA_END` and seed, and a timing breakdown (below). The spec's `rules:` block
  (`finite`, `max_nonfinite_grad_steps`, `max_clipped_share`, `clip_skip_updates` or
  `clip_skip_epochs`, `min_train_loss_drop`, `max_term_share`) turns the health numbers into
  `passed: true/false` with `reasons`. A non-finite
  health number (an extreme `LAMBDA_*` blowing up training) is written to the row as `null`, never
  as a raw NaN/Infinity (which strict JSON, and this row's own `json.dumps(allow_nan=False)`, both
  refuse — the previous behaviour left the trial permanently unrecorded and unresumable): such a
  trial is always `passed: false`, with a reason naming the non-finite field(s), regardless of the
  spec's `rules:`.
- **The clip rule** (`max_clipped_share`, NT-444). `train_step` clips two groups separately, the
  network weights ("main") and the indicator logits ("indicator"), each by its own global norm
  against `GRAD_CLIP_NORM`, and counts per group the updates whose pre-clip norm was **above** the
  clip (`grad_clip_steps_main` / `grad_clip_steps_indicator`, every update, logged or not; at
  equality `tf.clip_by_global_norm` changes nothing, so the sampler's joint telemetry uses `>` too).
  The row's `clipped_share_main` and `clipped_share_indicator` are each group's share of the
  **finite judged updates**; the rule judges `clipped_share_larger_group`, the larger of the two,
  and fails a trial whose share is above `max_clipped_share` (a share equal to it passes). The
  counters are per epoch, so the share of updates on which EITHER group was scaled down is not
  known: the larger share is a **lower bound** of it, and the row's `clip_rule` says so (with the
  counters, the denominator, the comparison, the clip norm, the skip, the trial's updates, the
  first judged update and, when nothing could be judged, why). The denominator is the finite judged
  updates (the lead's ruling of 2026-12-23): `clip_judged_updates`, every update after the skip,
  minus `clip_judged_nonfinite_updates`, the judged ones the history's `nonfinite_grad_steps`
  counts. A non-finite update has no norm to compare with the clip (the guard zeroes its
  gradients, so the model never counts it clipped), and `max_nonfinite_grad_steps` judges it;
  counted as "not clipped" it let the worst trial pass this rule (`LR` x100 on `example_6h`'s
  trial 8: 11 of 11 finite updates clipped, read as 11 of 30). The row keeps both numbers. The
  joint telemetry drops a non-finite norm from its own denominator too.
  - **The skip is counted in updates:** `rules.clip_skip_updates`, default 6
    (`DEFAULT_CLIP_SKIP_UPDATES`). Rule, written before the count: the smallest N such that at every
    update after the first N at most half of `example_6h`'s calibrated CPU trials of today's default
    network had a group above the clip (NT-434's per-step records); updates 1, 2 and 6 had more
    (update 6 is the short last batch of the first epoch at batch 64), from update 7 on at most 1 of 5
    (`runs/impl_logs/nt-444/skip_updates.py` and `skip_updates.txt`). When the first judged update
    falls inside an epoch, the sampler reads the two counters once, at that update's
    `on_train_batch_begin` (`_EpochTrainLogs` zeroes them at each epoch's begin and after its last
    batch, so they then hold exactly the epoch's skipped updates), and the model's
    `nonfinite_grad_steps` (zeroed by Keras at each epoch's begin) with them; that epoch counts its
    logged totals minus them. An explicit `rules.clip_skip_epochs` still skips whole epochs (the
    campaign_l1 specs set it); a spec sets one of the two.
  - **Not judged.** A trial with no update after the skip (a one-epoch screen of 6 updates or fewer),
    with no finite judged update (`max_nonfinite_grad_steps` fails it), or whose counters cannot be
    read (not in the history, `nonfinite_grad_steps` included; an unknown epoch length, under which
    `_EpochTrainLogs` keeps only each epoch's last update; a counter that is not finite, negative, or
    above its epoch's judged updates, a clip counter above its finite judged updates), gets
    `clipped_share_larger_group: null`, a note "clipped share not judged: <why>" in `notes`, and
    `unjudged_rules: ["max_clipped_share"]`. This rule does not fail it; when no other rule does, the
    screen's summary counts it apart from the passed trials ("N not judged"; `passed + failed +
    not_judged == ran`). Before NT-444 a one-epoch screen judged every update, the opening transient
    included (the old default skip of 1 epoch was clamped to `EPOCHS - 1`). A one-epoch screen whose
    epoch has more than 6 updates is judged on the updates after them, so a network clipped at every
    update still fails.
  - **Names, and rows written before NT-444.** The joint norm keeps its place under names that say
    what it is (`JOINT_NORM_RENAMES`): `clipped_share` -> `joint_grad_norm_above_clip_share`,
    `grad_global_norm_max` -> `joint_grad_norm_max`, `grad_global_norm_mean` -> `joint_grad_norm_mean`.
    `experiments.screen.clip_fields(health)` reads a row of either kind under the new names; a row
    before NT-444 (no `clip_rule`) is judged as it was, on its old `clipped_share` (the joint norm at
    or above the clip). No committed screen row carries the groups' counters, so none can be judged
    again by the new rule; `runs/impl_logs/nt-444/verdicts_old_new.md` lists what each committed
    screen's verdicts are under the old rule and what the new one can say of them.
- **Two rules on by default** (a spec need not name them; it switches them off explicitly):
  - `max_masked_steps` (NT-390; **default 0**; `null` turns it off): the most training steps, or validation batches,
    that any one non-finite guard site of the loss (`losses.functions._finite_or_zero`) may mask. The row's
    `health.masked_steps` and `health.val_masked_steps` hold the count per site (the history's `masked_<site>` and
    `val_masked_<site>`, summed over the epochs; sites that never fired are left out). These counters run on every
    step whatever `TRAIN_METRICS_EVERY` is, so the verdict no longer depends on the cadence: before NT-390 a masked
    CRPS or soft-ECE step failed a trial only through `finite`, when its NaN step mean fell on a logged step (it
    passed at `TRAIN_METRICS_EVERY: 10` and failed at 1 on the same trajectory, qa-deep on NT-385). Since NT-387 that
    step mean counts the masked term as 0 and stays finite (section "Masked steps" under the training monitor), so this
    rule is what fails a masked CRPS or soft-ECE step, at any cadence; with the rule off (`null`), `finite` no longer
    catches one.
  - `output_checks` (NT-358; **default true**; `false` turns it off): at each trial's end, never per step (D-018), one
    forward pass of the training monitor's own output probe (`training.monitor.build_output_probe`,
    `output_probe_stats`) over the first `probe_samples` validation windows (256 in v2) gives the spread of P(up), the
    median sigma against the target's spread and the Bi-GRU saturation. The monitor's detectors `p_up_constant`,
    `sigma_collapse`, `sigma_explode` and `gru_saturation` judge them at the thresholds of the file the trial's
    `MONITOR_THRESHOLDS` names (v2 by default; a file's layout thresholds apply, NT-357). A detector that fires fails
    the trial whatever its severity in the file; a check that cannot run fails it too, with its error. The row's
    `health.output_checks` holds the file, the layout, the statistics, each detector's value, threshold and operator,
    `fired` and `seconds`. Cost, measured on the CPU (a busy one: a GPU training ran beside it) on a default-network
    trial of the bundled 30-day CSV (`MAX_SEQUENCE_COUNT` 4500, 2 folds, batch 64, 2 epochs, `train_s` 30-59 s):
    6.0-6.3 s on a fresh trial or a group's first trial (the probe is built and traced), 3.2 s on a later trial of a
    reused-graph group (the probe is built once per group). It counts in `score_s`.
    The checks follow the monitor's own off switches (NT-423): under `MONITOR_MODE: off` or a thresholds file with
    `enabled: false` they do not run (no probe is built), `health.output_checks.skipped` says why, and the row's
    `notes` repeat it; `MONITOR_MODE: soft` judges as `on`. With the rule on, a trained trial whose health carries no
    `output_checks` record (a custom `trainer=`) is written into `notes` too, not passed silently. A note does not fail
    the trial. On the CPU the probe's forward pass is bit-repeatable only with Grappler's arithmetic rewrite off, which
    is how a trial of a multi-series input (the default OHLCV network) runs (`utils.seeding.set_arithmetic_rewrite`);
    on a close-only input the rewrite is on and two passes on one input can differ by thread scheduling (up to 2e-4
    relative on perturbed default weights, `runs/impl_logs/nt-423/probe_repeat.log`).
  - The committed screens (`runs/screens/example_6h`, `l1_A_hyper` to `l1_E_maths`; committed in cb0a54d5 and
    ce1e2edb, 2026-09-30 02:28 and 08:37) ran before both rules, and also before NT-036's mask counters (7fdec340,
    2026-09-30 23:04). On their code every loss term that fed the total passed through a silent mask,
    `tf.where(tf.math.is_finite(x), x, 0)` (`git show ce1e2edb:src/neural_trade/losses/functions.py`): a non-finite
    term became 0 before it reached the step's total loss, and no counter recorded it. So their rows
    cannot say whether any step was masked: `finite: true` and 0 non-finite gradient steps (all 976 rows) do not rule
    a masked term out, whatever `TRAIN_METRICS_EVERY` was, and today's behaviour (a masked step counted per site) does
    not apply to them. The output checks are new too. Neither rule can be
    replayed from the stored rows: the stored verdicts stand as recorded, with that gap, and a re-run under today's
    code applies both rules.
- **Timing breakdown.** `load_s` (the data load, cached-or-not), `prep_s` (windowing, cached-or-not,
  plus the per-trial split/scale/normalise), `build_s` (`Models.build` + optimizers + compile only),
  `train_s` (`fit`), `score_s` (health + direction AUC + the output checks, NT-358) and `epoch_s` (a list of per-epoch
  wall-clock seconds). For the phase-2 tracing decision (whether the first epoch's one-off
  `tf.function` tracing cost is worth avoiding at screen sizes), estimate
  `trace_time ~= epoch_s[0] - median(epoch_s[1:])` from `epoch_s`.
- **Resumable, shardable.** A trial's key is a hash of its exact Config values
  (`experiments.scenario.config_hash`); a key already recorded is skipped, so the same command
  resumes (`--max-trials` stops early on purpose). `--shard i/N`: trial index `j` runs in this
  process only when `j % N == i` — the shards are disjoint and their union is every trial. Each
  shard writes its OWN file, `results.shard-{i}-of-{N}.jsonl` (0-indexed, in
  `<store>/screens/<name>/`), never the shared `results.jsonl` (concurrent processes used to append
  to the same file, risking interleaved/corrupted lines); `experiments.screen.merge_results` reads
  every shard file (and a plain `results.jsonl` from an unsharded run, if present) back together for
  resumability checks and for reporting total progress across shards. **A resume reads every results
  file, whatever its shard count** (NT-091): a plain run after `--shard i/3`, or `--shard i/2` after a
  plain run, skips every finished trial, and a relaunch of a finished screen appends nothing. **A row
  counts as done only when its own configuration is shown to equal a trial's** (NT-093). Since NT-093
  each run stores the resolved base configuration of its spec (every field: the base file's content, the
  overrides, `run.epochs`, the forced fields) as `base-<hash>.json`, and each row names it (`base_hash`).
  A resume rebuilds that base from the file, never from today's spec; when it equals today's resolved
  base field by field, the row counts under the identity recomputed from its own `config_diff`,
  `data_end` and `seed` (so a row stored under an older identity rule is still found); when it differs
  (other epochs, another content under the same `base_config` path, other overrides, a default changed
  since) the row is not done and the trial trains again, with a warning. A row written before NT-093
  (no `base_hash`) cannot show its base: its record holds the base file's path, not its content. It
  counts under its recorded `trial_key` only, with the caveats of the scenario identity (below, "Scenario
  identity"): a default changed after it was written does not move that key; the variance-context
  check above refuses the one such change a record shows. The 960 rows of the `l1_*` screens and the 16 of
  `example_6h` are such rows: none of their recorded keys is today's (NT-083 moved every key once), and
  `configs/default.yaml`, their base, has changed since they were written, so the record cannot show that
  they trained on today's base and none counts as done (`runs/impl_logs/nt-091/stored_screens.txt`; their
  resume is refused anyway, NT-360 below). They stay readable for reports (`merge_results`); to screen
  the same grid on today's code, run it under a new `name`. The run's summary (the command's JSON and its
  log line) counts `noted` rows: trials judged with notes, such as output checks skipped under `MONITOR_MODE: off` (NT-436).
- **One variance-context value per screen** (NT-345). The spec record `spec-<hash>.json` carries
  `effective.VARIANCE_CONTEXT` (a record written before NT-323 has none: its trials trained without the
  context, Config's old default), and every row carries `variance_context`. A resume whose base trains
  the other way than any stored record in `<store>/screens/<name>/` is refused before anything is
  written: the trial keys would all differ, so every trial would train again and the two sets would
  mix under a stale record. Every screen started before NT-323 (D-073 turned the context on) is refused
  this way, and **cannot resume** (NT-360): its record has no `effective`, its trial keys were hashed
  against the defaults of that time, and `config_identity` hashes a field only when it differs from
  today's default, so no pin gives the old keys back (pinning `VARIANCE_CONTEXT`, or all six D-073
  keys, would retrain every trial beside the stored ones; QA of NT-345 checked the six stored
  screens). So a directory holding any record without `effective` is refused whatever the spec pins,
  a pinned spec included. Run it under a new screen name; the refusal says so and lists D-073's six
  keys at their old values. For a record with `effective` (written since NT-323), pin the recorded
  `VARIANCE_CONTEXT` in the spec's `overrides` to resume as recorded, or use a new screen name to
  train the other way. A stored trial is skipped only when its whole Config matches, so a later
  default change also makes it train again. `merge_results` logs a warning when a directory's rows
  already mix both values.
- **Level 2** (survivors, real quality): re-run through `scenario run` on a real block (a
  `configs/scenarios/micro_*.yaml`-style spec), not through screen mode again.
- **Phase 2: reused-graph trials** (NT-092; `run: {reuse_graph: true}`, the default). GPU measurement
  (`runs/experiments/micro_loop_v1/LOG.md`, 2026-09-30) found tracing at 73% of a trial's wall time
  (12.2s of 16.7s): phase 1's fresh-model-per-trial path retraces `train_step`/`test_step` from
  scratch on every trial's first `fit()` call, even when only a continuous hyperparameter changed.
  Trials are grouped by `experiments.screen.structural_key` (every Config field EXCEPT `SEED`,
  `DATA_END`, `EPOCHS`, `SEEDED_STOCHASTIC_LAYERS` (below) and `CONTINUOUS_FIELDS` — see that
  constant's docstring in `screen.py` for the exact list and, for each, WHERE it is read from a live
  `tf.Variable`/Keras optimizer hyper at run time instead of a Python constant baked into the graph);
  trials of one group are run contiguous (`_group_order`; only reordering, never changing which trial
  produces which row) through one `_TrialGroup`, which builds the model, both optimizers and the
  compiled train/test step ONCE (from the group's first trial) and resets, before every later trial:
  the model's WEIGHTS (a throwaway `Models.build` at the trial's seed, cheap and not traced, its
  weights copied in), both optimizers' variables to zero, every RESETTABLE stochastic layer's random
  state (below) from the trial's seed, and every continuous field to the trial's value.
  `run: {reuse_graph: false}` disables grouping (every trial fresh, phase 1's path) for a direct
  comparison or to reproduce old numbers exactly; a `trainer=` override (tests only) always runs
  ungrouped, since grouping only matters for a real, traced TF graph.
  - **What makes a reused trial reproduce a fresh one (`Config.SEEDED_STOCHASTIC_LAYERS`, default
    `False`, forced `True` by screen.py itself on every trial it builds — never by the normal
    training path, so `scenario run` and the golden run are bit-for-bit unaffected).** Round 1 of
    this item reset only `training/lambdas.py`'s `tf.Variable`-backed loss weights and
    `training/custom_model.py`'s new `grad_clip_norm`/`pred_scale`/`pred_mean` Variables — real, but
    not the whole picture: Keras 2.10's `layers.Dropout` and `layers.MultiHeadAttention`'s internal
    attention dropout (both used in `models/gru_attention.py`, rate 0.1) default to
    `rng_type='legacy_stateful'`, a plain `tf.nn.dropout` backed by TF's LEGACY stateful random ops,
    which have NO Python-visible state at all — nothing to reset — and
    `models/layers/vacuum_saturation_noise.py`'s `VacuumSaturationNoise` (active whenever
    `LAMBDA_T_PERP > 0`, the default) called unseeded `tf.random.normal`, same problem. A reused
    trial's dropout/noise draws kept advancing the PREVIOUS trial's stream instead of starting from
    its own seed, so round 1 only matched a fresh run when the model happened to be noise-free
    (dropout 0, `LAMBDA_T_PERP` 0) — QA repair round 1 caught this on real data (trial 3 of a 4-trial
    group: val loss 6.5250 reused vs 6.0214 fresh). The fix: `training/reset.seeded_stochastic_layers()`
    is a context manager around every `Models.build(...)` screen mode makes; inside it, Keras's global
    `tf.keras.backend.experimental.enable_tf_random_generator()` is on, so a Dropout/MultiHeadAttention
    layer CONSTRUCTED WHILE IT IS ON (read once, at construction, never at call time — a layer built
    outside this context, i.e. every layer the normal training path builds, is untouched) gets a real,
    resettable `tf.random.Generator` instead; `VacuumSaturationNoise` takes an explicit `seeded=`
    argument (`Config.SEEDED_STOCHASTIC_LAYERS`) and, when true, draws from its own
    `tf.random.Generator` (a plain, untracked attribute — not a layer weight) instead of the unseeded
    call. `training/reset.reset_stateful_rngs` (extended) finds and resets BOTH shapes of generator
    from the trial's seed; called on both the fresh and reused paths, so they draw the identical
    stream (`tests/test_screen.py`'s `test_reused_later_trial_matches_an_independent_fresh_run_...`
    reproduces QA's exact scenario — real BTC-shaped data, calibrate on, LR/a LAMBDA/GRAD_CLIP_NORM/
    DATA_END all changed, default dropout and noise ACTIVE — bit-for-bit). A grep of `tf.random\.`,
    `Dropout`, `GaussianNoise` and `MultiHeadAttention` across `src/neural_trade/models/` found no
    other stateful random op.
  - An explicit `rules.clip_skip_epochs` excludes the FIRST `clip_skip_epochs` epochs' updates from
    the clip rule (and the joint norm's telemetry) — `n_logged_steps` still counts them — because the
    initial, pre-any-update gradient norm routinely exceeds the clip on a fresh model's very first
    steps regardless of LR, which is not the "is this config unstable" signal the rule exists for
    (the `docs/BACKLOG.md` NT-092 "why": every 2-epoch trial at LR 1e-4 failed `max_clipped_share` on
    this transient alone). Since NT-444 the default skip is 6 updates (`rules.clip_skip_updates`,
    above), not 1 epoch. The min_epochs guard refuses a spec whose EXPLICIT
    `rules.clip_skip_epochs >= EPOCHS` (nothing would ever be scored). `EPOCHS` is NOT part of
    `structural_key` (a grid/sample axis may set it per trial), so this guard is computed from THAT
    TRIAL's own `EPOCHS`, not the spec-wide base (an `EPOCHS=1` trial under a 2-epoch base is refused,
    not silently scored on zero steps). A skip in updates cannot be checked before the data are
    prepared (the updates per epoch depend on the block and the batch size): a trial it leaves with
    nothing to judge is not judged (above), never refused.
  - **Measured speed-up (CPU, this machine, one 8-trial continuous-only group, 1 epoch each):** trial
    0 (builds + traces) wall 15.97s (`train_s` 14.13s); trials 2-8 median wall 6.24s (`train_s` 5.02s,
    `build_s` 0.66s — the throwaway shadow model, not the trace — `score_s` 1.14s). About 2.1-2.6x,
    short of the ≤5s-per-trial target on total wall (QA measured a similar ratio on its machine:
    trial 0 19.11s, trials 2-8 median 9.08s). **GPU estimate (not measured — no GPU access from this
    item):** the original single-trial GPU measurement was 16.7s total with a 12.2s trace
    (`runs/experiments/micro_loop_v1/LOG.md`); subtracting that trace from a non-first trial's wall
    (16.7 - 12.2 ≈ 4.5s of load/prep/train/score) suggests trials after the first should land near or
    under the 5s target on GPU, since GPU trains and predicts faster than CPU while `build_s`'s
    throwaway-model cost stays roughly fixed; this is an estimate to confirm on a real GPU run, not a
    measured number.

### Sweeps (NT-030)

`neural-trade sweep SCENARIO --mode quick|optuna` (code: `experiments/sweep.py`, `experiments/claims.py`).
A sweep searches the scenario's **`search:` block** (`FIELD: {low, high, log, step}` or `choices:`; `FIELD:`
alone takes the Config metadata's range) on the **dev folds** with one seed, and ranks trials by the dev-fold
mean net Sharpe after costs. Only fields marked `tunable` can be searched (`docs/guide/config-reference.md`);
`RESAMPLE_MINUTES` is refused until NT-040; `PATIENCE` is tunable (capped at `EARLY`), `EARLY` is not (it sets
how long a trial trains, like `EPOCHS`). Without a `search:` block the space is LR, BATCH_SIZE (128 to 1024: below 128 the
steps per epoch, hence the budget, more than double), LAMBDA_DIR and LAMBDA_CRPS. The test fold is never run for a trial and never ranks. A trial with a failed cell, a non-finite
training or validation loss, or non-finite-gradient steps (`metrics.jsonl`, `status.json`) is recorded as failed,
never dropped, and is FAIL in the study. The trainer's writers store NaN and inf as `null`: a `null` loss counts as
non-finite, and a missing loss key or missing telemetry file counts as a failure too. A trial that fails a
search-time guard-rail (no trades on a dev fold, a net Sharpe computed at another cost profile, a missing dev fold:
`SEARCH_TIME_RAILS`) stays COMPLETE but unranked; it never enters the re-run, and Optuna is told -1e6 for it, not
its Sharpe. Everything lands in `<store>/scenarios/<scenario>-<mode>/` (engine cells, indexed,
variant `t0007` = trial 7) and `<store>/sweeps/<scenario>-<mode>/sweep.json` (budget, trials, ranking, winner;
`study.db` for optuna).

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python
$PY -m neural_trade.cli sweep configs/scenarios/reference.yaml --mode quick --dry-run        # estimate only
$PY -m neural_trade.cli sweep configs/scenarios/reference.yaml --mode quick                  # GPU: about 5 minutes
$PY -m neural_trade.cli sweep configs/scenarios/reference.yaml --mode optuna --n-trials 30 --dry-run   # the GPU budget
$PY -m neural_trade.cli sweep configs/scenarios/reference.yaml --mode optuna --n-trials 30 [--parallel 3]
$PY -m neural_trade.cli sweep configs/scenarios/reference.yaml --mode optuna --n-trials 30 --resume    # continue
```

- **Quick** sizes trials, epochs (at most 3) and dev folds so that the estimate is at most `--quick-minutes`
  (5), prints it first, and labels every result `quick` (reduced epochs, one seed: a leader, not a winner).
  `sec_per_step` is the latest finished run of exactly the same setup in the index (dataset fingerprint,
  BATCH_SIZE, INPUT_SERIES, INDICATOR_FAMILIES, LOOKBACK, HORIZON_STEPS, bar size, MAX_SEQUENCE_COUNT, MODEL_NAME,
  ATTENTION_MODE, DETERMINISTIC_GRU, PROBE_GRADIENTS and device, compared with the raw keys of the run's
  config.yaml, and env.json; `--sec-per-step` overrides); with neither it refuses and never falls back to another
  setup. A field missing from an old run's config.yaml is unknown, so that run is refused: the close-only
  `reference_default` runs of 82a848f (before D-047, about 0.11 s/step) do not stand for today's OHLCV default. `--overhead-s` (30) is the estimated fixed cost per cell.
- **Optuna** keeps a TPE study in sqlite; `--resume` finishes an interrupted trial and never repeats a finished
  one (an existing sweep without `--resume` is refused). `--stop-after K` runs K new trials and stops.
  The **GPU budget** (trials x dev folds x steps x `sec_per_step` plus the top-5 x 3-seed re-run: seeds after the
  first on the dev folds, all seeds on the test fold) is printed, as an upper bound (the space's lowest batch size,
  all EPOCHS) and as the expected figure (each trial's own batch size), with how many trials fit, and written to
  `sweep.json` (with the code path and git sha the trials run) before the first trial. It is checked before a study
  or a sweep directory is created; above `--max-hours` (default 12, one night) it refuses, and a larger budget goes to the owner (OPERATING_MODEL). After the search the top 5 are re-run with 3
  seeds on every fold (eligible trials only: a value and the search-time guard-rails passed); the winner is NT-031's leaderboard winner on the dev folds (its
  guard-rails come from the scenario's `leaderboard:` block; the test columns are shown, never ranking).
- **`--parallel N`**: batches of N trials as separate `scenario run --claim-cells` processes, only up to
  the `allowed_n` of the scenario's layout in `runs/experiments/gpu_measurements_v1/parallel_by_layout.json` (NT-422;
  the reference layout 3, the Binance timed layout 1, no entry 1) and only when N cells fit the card (GPU rules,
  "Parallel sweep trials" points 4-6, with the step-rate collapse watch). The
  GPU-free check (GPU rules above) runs before each batch, never while own trials run; `--when-busy stop|wait`.
  After each batch (of the search and of the re-run) the sweep compares the GPU memory and utilisation with the
  record's level for N and stops launching when someone else is on the GPU. At N = 1 the record is not used: no
  level is watched (a single process of today's setup may use more memory than the record's N = 1), only the
  GPU-free check before each batch. A stop during the search or the re-run leaves the sweep `stopped` with its
  reason (the CLI exits 1); `--resume` finishes it. `--claim-cells` (also on `scenario run`) makes the runner take a
  lock file `claims/<cell>.lock` first, so two processes never train one cell.
- The trial processes run with the sweep's own code first on `PYTHONPATH`. The GPU check parses `nvidia-smi dmon`
  by column name (fb is the 8th column). `parallel_n.json` was measured on 2026-09-29 before D-047 (OHLCV input):
  the sweep logs a warning when its recorded setup differs from the swept one (whenever it uses the record, N > 1).
- `CUDA_VISIBLE_DEVICES=-1` skips the GPU check and the card-memory rule (a CPU run).

### Stability harness and config guard (NT-038, D-026)

`neural-trade stability --profile tiny|reference [--csv FILE] [--store runs] [--cases a,b] [--seeds 0,1,2]
[--probe off|on|failed] [--max-probe-reruns K] [--retry-non-verdict [ID]] [--thresholds v2] [--dry-run]
[--config YAML] [--set KEY=VALUE ...] [--report-only [ID]]` (`experiments/stability.py`). On demand, not in CI. It runs the cases as an engine scenario into the run store
(index rows, `stability/*` scores) and writes `<store>/stability/<id>/REPORT.md` (pass or fail per case, the loss
term blamed, the thresholds file's sha256), `verdicts.json` and `failing_regions.json`. Exit codes (NT-191): 1 when a
case fails its verdict, 2 when no case failed but cells that are not a verdict are left (below), 64 when the
arguments were refused and nothing ran (an unknown case, a missing `--csv` file, a bad retry, a launch with nothing to
retry; no run directory is created), else 0.

- **A new setup: the dataset spec (NT-209)**. D-026 asks every new setup to pass the harness, so the cases can run on
  another instrument, bar size, window or horizons: `--set KEY=VALUE` (repeatable, the `train` parser) or `--config`
  a config YAML or a scenario YAML (its `overrides`). The keys: SYMBOL, QUOTE_CURRENCY, BAR_MINUTES (read as
  RESAMPLE_MINUTES), WINDOW_MINUTES or LOOKBACK, HORIZON_MINUTES or HORIZON_STEPS, EXTENDED_TREND_MINUTES or
  EXTENDED_TREND_PERIODS, CSV_PATH (the bars when `--csv` is not given). Any other field is refused (exit 64) unless the
  file sets it to its default: the harness stresses a dataset setup on the default network. Minutes become bars by the
  bar size (`core/dataset_spec.py`; a length that is not a whole number of bars is refused); bars stay bars; horizons
  without trend lags get lags equal to the horizons. Example, the reference lengths on 5-minute bars:
  `neural-trade stability --csv bars_5min.csv --set BAR_MINUTES=5 --set WINDOW_MINUTES=60
  --set HORIZON_MINUTES=[10,15,20] --dry-run` (window 12 bars, horizons 2/3/4 bars). The scenario carries the bars
  (`scenario.json` `overrides`), so every cell, probe re-run and retry trains on the spec (a retry takes it from the
  stored launch and refuses `--set`); a configuration case's own lengths in bars still win (`horizons_5_60_240` stays
  5/60/240 bars, on the spec's bar size). The fuzz transforms are placed by the spec's window and horizons. REPORT.md,
  `verdicts.json` (`dataset_spec`: what was given, the overrides, the setup in minutes and bars) and the dry run record
  it. The thresholds file is unchanged; its n_eff gates apply to the n_eff of the spec's own horizons and scored block,
  and the dry run lists, per cell, the horizons each gate judges. v2's expected n_eff table was planned on the reference
  setup and is not applied to another one ("not applicable" in the dry run): **a SPEC for a new setup names its dataset
  spec and states the dry run's n_eff per case.** Without a spec, or with one that resolves to the defaults, every
  number and file is what it was (`tests/test_stability_dataset_spec.py` against `tests/data/stability_no_spec_baseline.json`,
  recorded before NT-209). Evidence of a real tiny run on 5-minute bars: `runs/impl_logs/nt-209/`.
- **Verdicts as cells finish; a stopped launch (NT-208)**. Each cell's verdict goes into
  `<id>/verdicts_partial.json` as the cell finishes (the header of `verdicts.json`, the verdicts and re-runs so far,
  `phase` primary / probe re-runs / done, `complete`). Every file the harness writes (`scenario.json`, the partial file,
  each `stability_verdict.json`, `verdicts.json`, `failing_regions.json`, `REPORT.md`) is replaced atomically through
  `utils/atomic.py` (D-065), so a reader never sees half a file. **Reporting a killed or timed-out launch:**
  `neural-trade stability --store runs --report-only [ID]` (default: the newest launch with a partial file and no
  `verdicts.json`) writes its REPORT.md, `verdicts.json` (with `reported_from_partial`) and `failing_regions.json` from
  the partial file. Every verdict there counts as written; a (case, seed) that never finished is listed NOT A VERDICT
  (run id `not-run:<case>:s<seed>`), so the exit code is 2 unless a case failed, and `--retry-non-verdict ID` then runs
  exactly those cells. A failed cell whose probe re-run never ran says so and blames nothing. `--retry-non-verdict` on
  a stopped launch that was not reported yet is refused with that instruction. `--report-only` on a finished launch
  is refused (its REPORT.md is final).
- **A failure the re-run did not reproduce (NT-206)**. When the probe re-run of a failed cell passes, no loss term is
  blamed: the cell's `blamed` is `null` in `verdicts.json` and its verdict file, and the REPORT says "failure not
  reproduced on the re-run; no blame" (the first run's FAIL still counts). A re-run that also fails blames its probe
  sample as before.
- **A repeated cell (NT-207 (5))**. A launch that judges a (case, seed) that already holds a verdict in an earlier
  launch of the same store, on the same profile and dataset spec, logs a warning, lists the earlier launch, run and
  verdict in a REPORT section "Cells judged in an earlier launch", and records them in `verdicts.json` `repeats`. It is
  not refused: a re-test after a fix or on a new commit is legitimate, and the harness cannot tell it from a second
  draw. The first verdict of a pre-registered launch is the one that counts; a SPEC that re-runs a cell says why. A
  cell that was not a verdict holds none, and its retry is not a repeat.
- **Cases**: price level and volatility x0.1 / x10; extreme inputs (a constant block, spikes and a level jump,
  prices x1e4 and x1e-4: the bars are rewritten into `<id>/data/<case>.csv`, 3 MB each, ignored by git
  (`runs/stability/*/data/`); the sha256 of each file is the cell's `meta.json` `dataset.sha256`); fault injection (a NaN in the input,
  in `crps_loss`, in one gradient), each of which must stop the run; the wide-span horizons 5/60/240; slow
  periods with INDICATOR_LR_MULT 5 and 1. The 1,440 / 10,080-bar long-memory cases and the per-channel-scale
  variant are defined and marked "GPU, NT-051" (never run on CPU). 3 seeds each, strict mode (STRICT_LOSS_MASKS).
- **Thresholds**: `configs/stability_thresholds.yaml`, pre-registered (rationale in its comments); its hash is in
  every report. Never edit it after the first real run: write `_v2` and a new study.
  **v2** (`configs/stability_thresholds_v2.yaml`, NT-187; select it with `--thresholds v2` or a path; v1 stays the
  default until NT-051's SPEC names v2, and the report prints the sha256 of the file actually used): the variance-head
  checks are "not evaluated" below an n_eff gate (excess over the baseline 100, CRPS ratio and NLL 30) and when the
  constant baseline is non-finite or absurd; the absolute NLL is in scaled units (NLL - ln of the RMS price change,
  limit 8); `fuzz_constant` is a 100-bar flat block (a minority of the training windows). The tiny profile's n_eff is
  11/7/5, so it judges no variance check; the expected n_eff per case and profile is in the v2 file and the report.
- **Profiles**: `tiny` is the CPU size (about 30 s a cell, the per-term probe off); `reference` is the screen layout
  (probe `failed`, below). The GPU run on the reference setup is NT-051.
- **The probe and its cost (NT-191)**: the per-term gradient probe writes no state that training reads, but a
  probe-on run is another graph build (NT-373, `runs/impl_logs/nt-373/`).
  - On the CPU with Grappler's arithmetic rewrite off, it trains the probe-off numbers bit for bit
    (`tests/test_probe_neutral_nt373.py`). The rewrite is off for a multi-series input: the trainer's setting
    (`utils.seeding.set_arithmetic_rewrite`), so the default network and the reference profile.
  - With the rewrite on, some float sums follow the executor's threads (NT-337, `runs/impl_logs/nt-337/`). That is a
    close-only input, such as the tiny profile, or TensorFlow's default in a script that never sets it.
    - **How.** The rewrite turns a chain of adds into one AddN. TensorFlow's CPU AddN reuses the buffer of the first
      input that no other op still reads, and moves that input to the front. So the order of an AddN whose inputs are
      also read elsewhere depends on which readers have already run. It changes from call to call within one build,
      and more often under load.
    - **Since NT-337** the objective's sums are pinned while the rewrite is on (`losses.functions._sum_in_order`): the
      per-horizon and pair sums, the coherence penalty and `total`. `loss` and `val_loss` no longer flip.
    - **Not pinned:** the direction metrics' sums. The `val_*`/`train_*` direction metrics of a close-only run can
      still differ by an ULP.
    - The probe's second forward pass in the step's function also changes how the rewrite rounds the step's other
      sums, from the first step and whether the probe fires or not. On the default network this moved 42 of 162
      weights by step 3 (QA's NT-354 check). Two probe-off builds also parted within 4 steps in one setup.
      gru_attention's attention key biases have no gradient in exact arithmetic, and Adam turns such rounding into
      steps of about the learning rate. So a probe-on run there is its own trajectory. On a close-only input QA of
      NT-373 found probe-off rebuilds bit-identical, while the probe's presence alone moved the trajectory from step
      2: a systematic shift, not only rebuild noise.
  - The NT-191 comparison ran on the tiny cell, which is close-only. With `DETERMINISTIC_GRU` on, its `loss`,
    every `val_*` epoch metric and every integer counter were bitwise equal with the probe on and off, and so were
    its verdict fields. From NT-335 to NT-337 the test let `val_loss` differ by 4 ULP; it judges it bitwise again.
    Every other numeric key (period/*, lambda_*, lr, grad_norm_*, contrib_*, the per-term training
    sums) agreed within 2 * 1.19e-7 * max(|x|, 1) (2 to 4 float32 ULP of x). One comparison saw `nll_loss` 1 ULP
    apart (5.028296947 off, 5.028297424 on), and a later probe-on run was bitwise equal to probe-off. That fits the
    rewrite's rounding (NT-373 saw rebuilds 1 ULP apart under it), but it was not shown for that cell.
    `term_gradient_share` is report-only. Without `DETERMINISTIC_GRU` two runs of one setup
    differ in the 7th digit, probe or not (`nll_loss` 5.028296947 against 5.028297901, both probe off).
  - **NT-340 (the probe now takes one Jacobian of the stacked terms over all variables, split by group, instead of up to
  54 separate backward graphs; every `probe_*` value equals the old one within 1e-6 relative; test
  `tests/test_probe_values_nt340.py`): the stock tiny cell on CPU, GRU unrolled, MAX_SEQUENCE_COUNT 600, 2 epochs,
  PROBE_EVERY 3 (probed at steps 3 and 6), took 141.6 s and 2.81 GB with the probe on against 84.9 s and 1.38 GB off
  (1.7x on a busy machine; QA's own run gave 124.7 s against 62.6 s, 2.0x, so about 1.7-2x). The first probe step builds the graph (epoch 1: 116 s against 65 s); a later probe step
  costs about 1.4 s (epoch 2: 2.0 s against 0.6 s). Before NT-340 the same cell was killed above 8 GB after 600 s
  (`runs/impl_logs/nt-332/profile.txt`; the figures below are from that older probe).** It cost about 12x a reference
  cell on CPU (older probe), because about 650 s of it is the host-side tracing of 17 terms x 3
  variable groups, which a GPU run pays too. **Measured, CPU (the QA review of the NT-051 SPEC, 2026-10-07; logs
  `D:/nt/nt_qa/nt051spec_ref_off.log`, `nt051spec_ref_on.log`): 58 s per reference cell with the probe off, 777 s
  with it on (at PROBE_EVERY 5, the reference profile; a cell of 6 steps probes once). The re-run of a failed cell uses
  PROBE_EVERY 1 and costs more per step: on the tiny profile, CPU, one cell took 32.4 s probe off, 189.9 s with the
  probe at the profile's cadence and 236.7 s at PROBE_EVERY 1.** GPU per cell: not measured (NT-051 measures it). `--probe failed` (the default on `reference`): every
  cell runs probe-off; a cell that fails any verdict check is re-run ONCE with the probe on at PROBE_EVERY 1; the
  REPORT lists both runs of that cell (run ids) and takes the blame from the re-run: the largest probe share of the
  first epoch whose shares sum to 1 per variable group, labelled "probe sample, one batch" (one batch's gradient
  split, not an epoch average), else the run's own error text or the masked-term counters, else `-` with the reason.
  It also says whether the re-run trained the failing run's numbers. The `same training` column of the re-run table
  and the blame reason compare the two runs' logged epochs bit for bit (`stability.same_training`, NT-373; the probe's
  keys and the wall clock aside). Where they differ, the probe sample describes the re-run, a sibling trajectory.
  Data and fault cases get no failing region by design. `--max-probe-reruns K` (default 10, from the 3 h cap: floor((10800 s - the sum of the probe-off times) / 777 s),
  where 777 s is the PROBE_EVERY 5 cost; a re-run probes at PROBE_EVERY 1, about 1.25x dearer on the tiny profile
  (236.7 against 189.9 s), so at that cost the cap may be about 8: NT-051's SPEC states its measured per-re-run cost
  and the cap it uses) caps the re-runs of one launch; failed cells beyond it are listed in the REPORT as "not re-run (cap)" with no blame.
  A re-run that itself crashes leaves the blame `-` with the reason "the probe re-run crashed". `--probe on` probes
  every cell (the earlier behaviour);
  `--probe off` never (the `tiny` default). Verdicts and thresholds are identical in every mode.
- **Not a verdict (NT-191, NT-199)**: a cell whose run ended in `ResourceExhaustedError`, `MemoryError`, `OSError` (or a
  subclass other than the setup errors `FileNotFoundError`, `FileExistsError`, `NotADirectoryError`,
  `IsADirectoryError`, `PermissionError`, `ReadOnlyTargetError`, which are verdicts), `AtomicReplaceError` (`utils/atomic.py`
  gave up after its retries on a busy target), a `PermissionError` with Windows code 5, 32 or 33, `BrokenProcessPool`, a
  TensorFlow `InternalError` or `UnknownError` whose message names memory, an allocation, cuDNN or CUDA, or left no
  `result.json` (a crash) is `NOT A VERDICT`: reported as such, left out of the pass and fail counts, never probed and
  never written as a failing region. The code comes from the `winerror` field the runner stores in `result.json`'s
  `error`, else from a `[WinError N]` in the message. **Limits:** codes 5, 32 and 33 are what a lock gives, but WinError 5
  also means a denial that no retry fixes. `utils/atomic.py` recognises one such case, a replace onto a file with the
  read-only attribute, and raises `ReadOnlyTargetError` at once (a verdict-side setup error); an ACL denial, or a
  directory that refuses the temp file, looks like a lock and is judged NOT A VERDICT, so a persistent one makes every
  `--retry-non-verdict` exit 2 again: check the path's permissions before retrying more than once. A `PermissionError`
  with none of the codes stays a verdict. A failed cell that is a setup error (the types above) gets no probe re-run and
  no blame (its `blame_reason` says "setup error"); it does not count against `--max-probe-reruns`. `--retry-non-verdict [ID]` (default:
  the newest launch under `<store>/stability/`) re-runs only those cells as a new launch with the same thresholds
  (refused if the thresholds file differs), carries every other verdict over, and the case verdict uses the re-run
  (the REPORT lists both runs). `UnstableTrainingError` and any failed check stay verdicts; the fault cases still pass
  exactly when the run stops with `UnstableTrainingError` (and, for `fault_nan_term`, names `crps_loss`).
- **Strict mode fails loudly**: with `STRICT_LOSS_MASKS` the engine's trainer adds `StabilityGuard`
  (`training/stability_guard.py`): the first epoch with a non-finite loss term or step ends the run with
  `UnstableTrainingError` naming the term. A sweep records such a cell as failed with that message; the default
  config (strict off) is unchanged.
- **Failing regions**: `configs/stability_failing_regions.json` (empty today). A harness failure of a configuration
  case writes its region to `<id>/failing_regions.json`; copy it into the configs file (a reviewed change) and
  `Config.validate` refuses a config inside it, naming the region and the report (`core/guard.py`;
  `NT_FAILING_REGIONS=<path>|off` overrides), and sweep search spaces drop it (a range end is trimmed, any other
  region is rejected by sampling).
- **Memory warning**: `Config.validate` logs a warning when BATCH_SIZE x LOOKBACK^2 exceeds 15M
  (`core/guard.SCORE_ELEMENTS_WARN`). Evidence: `runs/scenarios/micro_lookback` (commit f5aee70, 2026-09-29),
  measured on the close-only model (4 families, before NT-047): LOOKBACK 240 with batch 256 (14.7M) fit the 12 GB
  card, batch 512 (29.5M) and 2048 ran out of memory. The level is unvalidated for the OHLCV default (14 families),
  probably too high there. A warning, not a refusal; the experimenter's memory profile (NT-038 amendment
  2026-09-30) may move it.
- **Where the regions file is found**: `NT_FAILING_REGIONS=<path>|off`, else `configs/stability_failing_regions.json`
  next to the source tree, else the one under the current directory.
- **Thresholds, repair round 1**: the file was rewritten once before any real run, after QA applied the first
  draft to 54 stored runs (loss divergence, variance-head NLL and CRPS checks added; coverage only where n_eff >= 30;
  periods at the bound and term gradient shares report-only; `nonfinite_step_rate` not evaluated without `n_steps`).
  `neural-trade stability --dry-run [--seeds ..] [--thresholds v2] [--probe ..]` plans every case of a profile
  through the engine without training and prints, per cell: case, seed, n_eff per horizon (the planner's, beside the
  thresholds file's expected table), the probe mode, the steps per epoch and the epochs.

### Training monitor: detectors during training (NT-327, D-074)

`train_and_evaluate` adds `training.monitor.TrainingMonitor` to every fit (a Keras callback, also registered as
`training_monitor` in the Callbacks registry). It only detects, records and stops on a hard alarm: no rollback, no
learning-rate change (what an autopilot may do is STATUS question F).

- **What it watches.** Every `every_steps` batches (10): the loss of the last 10 batches, recovered from Keras's running
  epoch mean (`loss_spike`, `divergence`). At each epoch end: the epoch logs `metrics.jsonl` holds (loss and gap, clip
  counts, per-term value shares, loss weights, learned periods, `val_pred_up_rate_h*`, base-rate BCE) plus one forward
  pass over at most 256 fixed validation windows (spread of P(up), sigma against the target's spread, Bi-GRU output
  saturation). With `PROBE_GRADIENTS: true` the per-term gradient shares feed `grad_share_low/high`; without it they
  are recorded as skipped.
- **When the output probe runs (NT-429).** When the epoch's validation pass ends (`on_test_end`), so its row describes
  the weights that epoch trained. Early stopping restores the best weights in its own `on_epoch_end` at the stopping
  epoch; a probe there read the restored epoch under the last epoch's label. A fit without validation probes at the
  epoch end, and an `evaluate` outside `fit` adds no row. The epoch's cost (`seconds_epoch`) still counts the probe.
- **Masked steps (NT-385, NT-387).** A masked step is one where a loss-term guard fired (`masked_<term>` > 0; the
  default, non-strict mode): the term's value was not finite and entered `total` as the guard's fallback, 0.
  - `contrib_*` (training and `val_`) is the batch-weighted mean over every step of each addend as it entered
    `total`. A masked term counts 0 on its masked steps, and a step whose whole total was masked counts 0 for every
    term. So the `contrib_*` stay finite and sum to `loss` (`val_loss`) on every epoch. They are not the means over
    the unmasked steps, which would not sum to `loss` and would show a term masked on all but one step at full size.
  - The step-mean diagnostics take each term after its own guard (NT-387). `point_h*`, `dir_loss_h*` and `nll_h*` are
    guarded per horizon. The CRPS and the soft-ECE guard test `lambda * (the sum over the horizons)`, so on a logged
    step where one fired, `crps_loss` and every `crps_h*` (`soft_ece_loss`, every `soft_ece_h*`) count 0, as the term
    entered `total`; `lambda_crps * crps_loss` stays `contrib_crps` over the same steps. Before NT-387 that step's NaN
    made the epoch's means NaN, or not, depending on whether `TRAIN_METRICS_EVERY` logged it. Like `contrib_*`, these
    are not the means over the unmasked steps. The masked step is reported by `masked_crps_loss`
    (`masked_soft_ece_loss`), counted on every step at any cadence. A step where only `total`'s own guard fired (a
    non-finite regulariser) leaves the term means as they are.
  - The probe differentiates the terms as they entered `total`, so a masked term is 0 with no gradient. A probed step
    counts for the value shares, and for each variable group's gradient statistics, when that family's statistics
    are all finite and the sum its shares divide by is above 0. A probed step with a non-finite gradient (the
    finite-gradient guard zeroed its update) therefore counts for the value shares only. An epoch where no probed
    step counted logs 0, as an epoch the probe did not sample.
  - `value_share_low/high` evaluate an epoch with masked steps like any other. A masked term's share shrinks in
    proportion to its masked steps, so a core term masked on nearly every step fires `value_share_low`; an alarm's
    detail names the guards that fired that epoch. An epoch with a non-finite `contrib_*` (strict mode, or a run
    logged before NT-385) has no shares and is not evaluated; the detectors used to share the loss among the finite
    terms, which inflated the others. An epoch whose every `contrib_*` is 0 has no shares either. Its skip reason says
    why (NT-391): an all-masked epoch, with the guards' counts and its step count, or, when no guard counted a masked
    step, a weighted loss of 0 on every step (are all the loss weights 0?).
  - Strict mode (`STRICT_LOSS_MASKS`) masks nothing: a non-finite term reaches `total`, the epoch's `loss`, its
    `contrib_*` and its step means, and `StabilityGuard` stops the run.
- **Where it writes.** `<run dir>/alarms.jsonl` (one JSON line per alarm: `time`, `step`, `epoch`, `detector`,
  `severity` hard / soft / skipped, `value`, `threshold`, `op`, `cause`, `check`, `detail`; at most 5 lines per detector)
  and `<run dir>/monitor.json` (the thresholds in use: `thresholds` the frozen version or null, `thresholds_file` the
  file relative to the checkout, `thresholds_path`, `thresholds_sha256`; NT-333). A hard alarm raises `HardAlarmError`
  naming the detector, so the cell fails with that text; soft alarms never stop a run. The run report's "Training
  health" section lists them (`EvalReport.health["alarms"]`) under a caption that names the file the run's Config chose,
  and the leaderboard has a column "training alarms" (cells with soft and hard alarms, detector counts, the thresholds
  file of the cells, NT-364; `n/a` where the monitor did not run).
- **Thresholds: `MONITOR_THRESHOLDS`** (NT-333, D-081; a Config field beside `MONITOR_MODE`, so a scenario arm can set
  it). `v2` (the default), `v1`, or the path of another frozen `.yaml` file (read as given when it exists, else relative
  to the checkout); anything else, a missing file included, is refused by `Config.validate`. A stored config without the
  key reads as `v1` (`STORED_CONFIG_FILL`): every run before NT-333 was watched with v1. The trainer passes the field to
  `build_monitor`, and the Callbacks registry entry reads it too.
  - **Resume identity (NT-083, NT-366).** A registered version whose hard alarms and cadence equal v1's (v1, v2 and v3
    today) is not part of a cell's resume identity (`experiments/scenario.py`): the monitor changes no trained number
    and only a hard alarm stops a cell, so a stored cell watched with v1 still counts as done for a spec cell that
    would use v2. A path is part of it: its file may stop a cell where another would not.
  - **A stored config whose file is gone (NT-366).** A path that no longer exists loads from a stored config with a
    warning and stays as text, so the run's config hash and identity still work; building a monitor from it fails. A
    hand-written config with a missing file is still refused.
  - **The live panel's lines (NT-366).** The panel draws threshold lines only from the file the run's `monitor.json`
    records (its `thresholds_path`, or its `thresholds_file` for a record before NT-333). A run with no file recorded,
    or no `monitor.json`, gets no lines, and the subtitle says the thresholds were not recorded.
  - The scenarios `monitor_v2` and
  `monitor_v2_noprobe` pin `v1` (their study compares v1's live alarms with v2). A frozen file holds every severity,
  operator, threshold, the cadence and the on/off switch, with the rule that produced each value in its header; never
  edit one (D-064), a different set is a new file. `training.monitor.FROZEN_SHA256` holds each version's sha256 and
  `tests/test_training_monitor.py` pins both against their calibration records (v1:
  `runs/impl_logs/nt-327/thresholds_v1.sha256`; v2: `runs/experiments/monitor_v2/thresholds_v2.sha256`); bytes that differ
  load with a warning and no version name.
- **Per run: `MONITOR_MODE`** (NT-334; a Config field, so a scenario arm can set it): `on` (default, hard alarms stop
  the run), `soft` (every alarm recorded, a hard one written as soft, nothing stops the run; for stress studies, LR range
  tests and harness cases) or `off` (no monitor, no `alarms.jsonl`); recorded as `mode` in `monitor.json` and
  `monitor_mode` in `status.json`. Never edit a frozen thresholds file to switch it.
- **v1** (NT-327): `configs/monitor_thresholds_v1.yaml`, sha256 `98abc36410c1e44ac0445a632d16ec663fde154340aaff3214fd2d5552d6cd5a`,
  calibrated on all 166 healthy stored runs with NT-037's health fields (2026-12-02); its tiny-rule detectors (output probe,
  steps) on tiny healthy CPU trainings.
- **v2** (NT-333, the default since D-081): `configs/monitor_thresholds_v2.yaml`, sha256
  `325fb15963c7640ce57274ca0bb65d0b1fea2d8332893e561d81a8662e73b078`. It applies v1's rules to 18 healthy cells of the
  default network since NT-323 on the Binance timed layout (9 dev folds x 2 seeds). Its output-probe and step detectors
  come from those cells' own `probe.jsonl` and `steps.jsonl`, not from tiny CPU runs. Six soft thresholds differ from v1
  (`loss_spike`, `p_up_constant`, `sigma_collapse`, `sigma_explode`, `gap_growth`, `val_far_below_baseline`); the hard
  ones and the cadence are equal (a test pins both). `grad_share_*` keep v1's structural values, because
  `PROBE_GRADIENTS: true` fails on the GPU (NT-356 calibrates them after NT-354). SPEC, numbers and limits:
  `runs/experiments/monitor_v2/REPORT.md`.
- **v3** (NT-357; opt in with `MONITOR_THRESHOLDS: v3`, the default stays v2 until the lead decides):
  `configs/monitor_thresholds_v3.yaml`, sha256 `4c9987b31555d55334ec36a4c502b426d1d60dd32ee893f5ec96cc309c1db34d`.
  - **What it adds to v2:** per-layout thresholds for the two overfitting detectors, `gap_growth` and
    `val_far_below_baseline` (each detector's `layout_thresholds`); every other entry is v2's. Their healthy level is a
    property of the layout: healthy runs on the Binance timed layout overfit hard in their early-stopping patience
    epochs, on the reference layout they barely do. So v2's 1.868 and 0.5401 could never fire on the reference layout,
    where the default network's full-length runs reach 0.18 and 0.10 at worst.
  - **Layouts:** the file's `layouts` section names each by the Config keys that fix the data, its blocks, the window,
    the horizons, the batch and the shuffling. A run is on a layout when every listed key equals its Config's (`CSV_PATH`
    by file name); the fold index, the seed, the learning rate, the epochs, early stopping and the model are not part of
    it. The callback matches at the start of training (`training.monitor.match_layout`) and writes `layout` and
    `layout_thresholds` into `monitor.json`; an alarm's detail says "the threshold of layout '...'".
  - **Values:** reference 0.5 and 0.25 (the structural bounds bind); binance_timed 1.868 and 0.5401 (v2's calibration
    binds); a run on no listed layout keeps v2's values, so v3 behaves as v2 there.
  - **Rule** (pre-registered in `runs/impl_logs/nt-357/target.txt`): per layout, the larger of the detector's structural
    bound (`calibrate_monitor.LAYOUT_STRUCTURAL`: 0.5, and 0.25 nats, what an uninformative direction head with a
    logit sd of about 1.56 costs) and v1's soft order statistic over the layout's healthy runs
    (`calibrate_monitor.layout_rule`). `runs/impl_logs/nt-357/calibrate_v3.py` checks the file against it and counts the
    false alarms per layout (`runs/impl_logs/nt-357/calibration/`).
  - **Evidence** (`runs/impl_logs/nt-357/calibration/summary.txt`). False alarms of the two detectors: 0 of 18 on
    NT-333's cells; 0 of 40 and 0 of 44 on the healthy stored reference runs. On every healthy run of another layout v3
    fires where v2 does. Two injected overfits on the reference layout (CPU, `runs/impl_logs/nt-357/inject/`) fire
    `gap_growth`; v2 would not. The first, pre-registered, has its training block cut to its last 2,048 windows and
    trains 30 epochs without early stopping; it fires from epoch 7, inside where the default early stopping would have
    stopped it. **`val_far_below_baseline` fired on neither:** when the direction head memorises a small block, it
    stays within 0.04 nats of the base rate on validation, below the healthy full-length runs' 0.085-0.099. So its
    sensitivity on the reference layout is not shown.
  - **A new layout or a new detector calibration is a new file** (v4, ...): copy the newest file, keep its layouts, and
    add the layout's keys and thresholds from its healthy runs by the file's rule.
- **v4** (NT-370; by path only, not registered by name): `configs/monitor_thresholds_v4.yaml`, sha256
  `e142fbc174dc68b8ec9fda1518f447372ed556905c5b6f616e4240a06dbb181d`. v3 with the `binance_timed` values of the two
  overfitting detectors set by rule R_W (2.331 and 0.6737) on 42 healthy cells of the default network on 23 fold
  windows. It stays opt-in (D-083): on the reference layout its values (v3's) fired on 4 and 2 of 6 held-out cells,
  every alarm in the patience epochs (NT-382 below). Evidence: `runs/experiments/monitor_oos_v1/REPORT.md`.
- **v5** (NT-356; by path only): `configs/monitor_thresholds_v5.yaml`, sha256
  `44707b23e527cf75276925a2bf7a671f3a58a67eea61c7ea73452491ebdcafcc`. v2 plus the `binance_timed` layout and per-layout
  values of `grad_share_low/high` on it, by R_W on 15 healthy probe-on cells (`PROBE_GRADIENTS: true`). v3's and v4's
  overfitting values are not in it (D-083). Evidence: `runs/experiments/monitor_v5/REPORT.md`.
- **v6** (NT-421; by path only): `configs/monitor_thresholds_v6.yaml`, sha256
  `7d35a7685266ae1bb95264a107bc96fada7e2544419156228b7fcbecc9eef622`. v5 with the LR-clock gate (`min_lr_sum` 0.125,
  below) on `grad_share_*` and their `binance_timed` values set on the judged epochs. Evidence:
  `runs/experiments/monitor_v6/REPORT.md`.
- **v7** (NT-382): pre-registered in `runs/experiments/monitor_v7/SPEC.md` (v6 plus v4's reference layout, the grace
  below and R_W values of the two overfitting detectors); not written yet, because its held-out cells need the GPU.
- **The served-epoch grace of `gap_growth` and `val_far_below_baseline`** (NT-382). Each takes an optional param
  `grace_epochs`, a whole number of epochs, 0 or more. Absent or null, as in every file up to v6, they judge every
  epoch, as before.
  - **The rule.** Set, they judge the epochs up to the one the run serves and the epochs more than `grace_epochs` after
    it, not the ones between: early stopping with that patience stops there, and their weights are never served
    (D-011). The served epoch comes from `training.monitor.served_epoch_rule`: when `CALLBACKS` holds
    `early_stopping`, the best epoch (the first strict minimum) of the run's `EPOCH_SELECT_METRIC` key, `val_loss` or
    `val_proper_scores` (NT-103); else the last epoch, and every epoch is judged. The trainer's monitor takes the rule from the run's Config when `build_monitor` builds it, before `fit`, so `fit` reads no more Config
    fields than the preflight's rows cover (NT-325); a monitor built otherwise reads the model's Config when training
    begins.
  - **Live.** At each epoch the detector reports the worst value among the epochs it newly judges, each the detector's
    value on the history up to that epoch. A new best epoch judges the earlier grace epochs at once; the alarm's detail
    names the epoch it judged. At the run's end the judged set is the one above, so a replay gives the same worst value.
    Rows without the served metric record the detector once as skipped.
  - **Evidence.** `tests/test_monitor_grace_nt382.py` pins the rule. It also replays v1-v6 on 102 development cells
    against a record that the code before the change made (`tests/fixtures/nt382_replay_before.json.gz`): every value
    and every alarm is identical.
- **The LR-clock gate of `grad_share_low/high`** (NT-426, for NT-421's v6). Each takes an optional param `min_lr_sum`,
  a summed learning rate. Absent or 0, as in every file up to v5, the detectors judge every probed epoch, as before.
  - **The rule.** Above 0, an epoch is judged only when its LR clock is at least the param. The clock is the sum over
    the earlier epoch rows of `lr_used` x `n_steps`: the main optimizer's summed learning rate before the epoch starts.
    The detectors' own checks come first: no `probe_grad_share_*` gives skipped, and an epoch with no probe step is not
    judged.
  - **Why.** The zero-started deep direction kernel (`DIRECTION_DEEP_ZERO_INIT`) carries a near-zero gradient share
    until the summed learning rate has grown it. An epoch index cannot say when that is over at another learning rate,
    and the clock can. Evidence and the gate's value: NT-421's SPEC, "The gate item" (`runs/experiments/monitor_v6/`
    on `nt-421`).
  - **The keys.** The live epoch row carries both: `n_steps` from the monitor's own step count, and `lr_used` from
    `trainer.LearningRateInEffect`, the first callback of every fit. If an earlier row lacks either (a monitor fed by a
    loop without `LearningRateInEffect`), a gated detector records itself once as skipped and the detail names the key.
  - **A malformed param is refused when the file loads** (`load_thresholds`, NT-431), before any training: a
    `min_lr_sum` that is negative, not finite, a bool or not a number, and a `grace_epochs` that is also a fraction or
    text. The error names the file and the detector.
  - **Where it is set.** Only a new frozen file sets it; `scripts/calibrate_monitor.py --min-lr-sum <x>` writes it into
    both `grad_share_*` params (NT-431). `tests/test_monitor_lr_clock_nt426.py` pins the rule. It also shows that v1-v5,
    replayed on NT-356's 19 done cells, give the values and alarms they gave before the change.
- **The cause of `val_far_below_baseline`** quotes the healthy levels of the file in use, both nats above the base-rate
  BCE: a typical epoch (the median over every evaluated epoch) and the median run's worst epoch. v1: +0.06 and +0.19
  (NT-327's 157 runs that evaluate it); v2: +0.03 and +0.29 (its 18 cells). They live in
  `training.monitor.VAL_BASELINE_HEALTHY`, which a test recomputes from both calibration sets; a file without recorded
  levels says so. v3 quotes the levels of the run's layout (`VAL_BASELINE_HEALTHY_BY_LAYOUT`): reference +0.02 and +0.03
  (its 44 healthy runs that evaluate it), binance_timed v2's; a run on no listed layout has none.
- **Recalibrating (a new version only).** v2 was made by `runs/experiments/monitor_v2/calibrate_v2.py`. It calls this
  script's functions on an explicit list of cells and feeds `tiny_rule` the cells' own `probe.jsonl` and `steps.jsonl`.
  `PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python scripts/calibrate_monitor.py --runs runs --out <dir>` replays
  every healthy stored `metrics.jsonl` through the same detector code (all of them are the calibration set), writes the file rounded outward, replays it, and prints each detector's false-alarm rate per population (control-like, hygiene, all; `false_alarm_rates_replayed.md`).
  `--tiny <json>` records the probe and step statistics stored runs lack on tiny healthy CPU trainings; `--write-yaml <file> --tiny-json <json>` writes the thresholds file.
  - **Rule R_W** (NT-370's, in the script since NT-383): `rw_rule` takes one statistic per fold window, the most
    extreme over the window's runs (`per_window_worst`; windows by `fold_window`: the timed fold start, or the tscv
    fold), and returns the threshold, k and the rate bound (k + 1)/(W + 1). `per_window_worst(..., params=...)` replays
    with other params, such as `grace_epochs`. `tests/test_calibrate_monitor_rw_nt383.py` reproduces v4's `binance_timed`
    values from NT-370's 42 calibration cells.
- **Cost.** The step hook reads one scalar every 10 batches; the epoch hook costs one probe forward pass per epoch, and
  `grace_epochs` a few microseconds of Python per epoch. Measured numbers: `runs/impl_logs/nt-327/cost.md`.

### Live training panel (NT-328, D-074)

Notebook `10_live_training_panel` (code: `notebook/live_panel.py`, the reader `telemetry/run_view.py`, the figures
`visualization/live_training.py`) shows a run in its first minutes. It attaches to **any** run directory, finished or
still training: `LivePanel.attach("runs/<id>")`, or `attach()` for the newest notebook run (a run that has no serving
bundle yet counts). `panel.widget()` has one tab per view and `panel.watch()` redraws the open tab every
`REFRESH_SECONDS` (5) in its own thread; reading is incremental (only the bytes appended
since the last refresh), never touches the training.

- **Views.** Alarms (every detector of the thresholds file on a step axis, each alarm's value, likely cause and what to
  check; the subtitle names the run's own file, `RunView.thresholds_file`: `monitor.json`'s `thresholds_file`, and v1 for
  a record from before NT-333; when the recorded full path is gone the panel reads that file in this checkout, NT-333);
  losses per term (the total against optimizer steps, then every term per horizon, training dotted, validation
  solid); gradients and the learning rate (norms against the clip level, the clipped share against the monitor's line,
  LR, the gradient share per term, the terms' value shares, the loss weights against the calibration clamp);
  saturation (Bi-GRU output, up calls, the variance floor, the spread of P(up), sigma against the target's spread,
  non-finite steps); the distributions of P(up) and sigma on the monitor's fixed probe batch; validation against the
  simple baselines (base-rate BCE, Brier skill, balanced accuracy, MCC inside their no-skill bands).
- **Not logged is said, not drawn empty.** Each view names the missing file or column. Per-term gradient shares need
  `PROBE_GRADIENTS: true` (on the CPU about 1.7-2x slower, NT-340; off by default). A run trained before the training monitor (NT-327) has no
  `alarms.jsonl`; a run from before NT-328 has no `steps.jsonl` (window losses) or `probe.jsonl` (the histograms).
- **Two small files the monitor writes** (at its own cadence: one line per 10 batches and one per epoch):
  `steps.jsonl` (`step`, `epoch`, `batch`, `loss`: the window loss) and `probe.jsonl` (per epoch: the probe statistics,
  20-bin histograms of P(up) on [0, 1] and 30-bin histograms of log10 (sigma / the target's spread) on [-2, 1], the
  5-50-95% quantiles and the Bi-GRU |h| quantiles). A non-finite value is written as `null` with its path under
  `nonfinite` (the epoch keeps its line and the panel shows a gap). The histograms are computed behind their own guard,
  so they never change what the detectors read. The first failed write is logged with its traceback, later ones are only
  counted (`n_write_errors`, one summary line per epoch); a failed write never stops the run.
- **Controls.** `LivePanel.launch(cfg, "runs")` starts the training in a thread (`TrainingSession`; a session trains
  once: a second `start()`, or a run directory that already has `metrics.jsonl`, raises and names the remedy, a new
  run context and a new session, NT-138): Pause holds it after
  the current batch, Resume continues, Stop ends it after the current batch and the run is still evaluated. Every press is
  appended to `<run dir>/control.jsonl` and a stopped run's `status.json` gets `stopped_by_user` and
  `stopped_after_epochs`; the panel shows "stopped by user". The check is the session callback's event test at batch end
  (O(1), no file access); the files are written only when a button is pressed. An attached run (another process) can only
  be watched. Notebook 01 shows the compact version while it trains: the alarm strip beside its progress bars and buttons.

- **Final states and when the poller stops.** `watch()` ends after one last redraw when the run is `finished`, `stopped by
  user`, `stopped by alarm` (a hard alarm), `failed` (a run launched here whose training raised: the header shows the
  error, recorded as a `failed` line in `control.jsonl`) or `stalled` (no file of the run changed for `stale_after`
  seconds, default 300 = 5 min, and it never reported done: a crashed or abandoned attached run; call `watch()` again if it
  resumes). A launched run whose own thread is alive is never stalled. After Stop the state stays `stopping` until the
  `stopped` record is written, so the last state shows the stop. Status colours are used only for bad outcomes (with a
  cross); the monitor's thresholds are drawn dashed and worded by their severity in the thresholds file ("soft alarm" or
  "stops the run").

### Preflight: reading preflight.json (NT-325, D-074)

`train_and_evaluate` runs the training preflight once, after the model, the optimizers, the loss-weight calibration and
the callbacks exist and before the first training step (`training/preflight.py`; the engine and the CLI go through the
same function). It writes `<run dir>/preflight.json` and merges `preflight`, `preflight_passed`, `preflight_census` and
`preflight_findings` into `status.json` (again after `fit`, which rewrites that file). `PREFLIGHT: block` (the Config
default) raises `PreflightError` on a violation, with every finding in the message; `PREFLIGHT: warn` logs them and
trains on. **A run that used `warn`, whose census was skipped, or that trained nothing on weights without a passing
preflight (below), is refused by the paired comparator** (its pairs are excluded with the reason,
`experiments/comparator.preflight_refusal`); a run directory without `preflight.json` predates the preflight and is not
refused. The screen runs the same gate on every trial, without the mathematics part (NT-338, "Screen mode"). A stored config without the key reads as `block`: whether a preflight ran is in the
run's `preflight.json`, not in its config.

**1. The effective configuration** (`effective_config` in the file). One row for every Config field the model, the
losses and the optimizers use (the census records which: `census.used_fields`, the reads while it builds the model, runs
the loss, builds the optimizers and runs one `train_step` and one `test_step` on its batch, so the fields only the step
reads, such as `MOMENTUM_CLIP_MIN/MAX`, `TRAIN_METRICS_EVERY` and `PROBE_GRADIENTS`, have rows too; without a census, every
field outside the `paths` group). The one exclusion: `CALIB_LAMBDA_MIN/MAX`, which during `fit` only the NT-327 monitor
reads for its alarm bounds, have no row (`tests/test_preflight_run.py` checks every field `fit` reads). A row has `requested`, `effective`, `source` and `status`. `source: live` means a reader looked at the
live object: the loss weights (`model.lambda_*`), `LR`, `GRAD_CLIP_NORM`, `HUBER_DELTA`, `LAMBDA_VAC`,
`LAMBDA_DIR_ALIGN_OUTER`, `PATIENCE` (the plateau callback) and every optimizer setting of **both** optimizers: the class
(`OPTIMIZER_NAME`, `INDICATOR_OPTIMIZER_NAME`), `INDICATOR_LR_MULT` (the indicator LR over the requested LR), `ADAM_BETA1/2`,
`ADAM_EPSILON`, `SGD_MOMENTUM`, `SGD_NESTEROV`, and `WEIGHT_DECAY` for whichever optimizer is adamw. `source: config` means the
Config at gate time, compared with the snapshot. A difference names the code that made it: the last traced write of a loss
weight or of `grad_clip_norm` (named only when the value it wrote is the live value; a direct `.assign()` on the variable
bypasses the tracing, and the finding then says "no traced write of the current value" and names the variable that holds
it, and the row's `changed_by` is null and its `holder` names that variable, NT-338), the last traced write to the Config
after the snapshot (without one, `holder` is "the Config" or "the model's Config"), or for an optimizer the registry builder
(`registries/optimizers.py`, function and line) that built it (optimizer writes are not traced).

| status | meaning |
|---|---|
| `equal` | the live value is the requested one |
| `explained` | a declared rule accounts for the difference: the calibration pass moved the weight (it must equal the pass's own report, and stay inside `[CALIB_LAMBDA_MIN, CALIB_LAMBDA_MAX]`; a configured 0 stays 0, except LAMBDA_VOL while `CALIB_VOL_ZERO_TO_FLOOR` is on, D-058), or `ABLATE_LAMBDAS` named it |
| `violation` | nothing declared explains it: the finding names the field, both values and the last traced write of the weight that holds the live value (`file:line (function)`), or the holder when there is none |

A weight bound by the calibration clamp is a `note` (`at_clamp`), not a violation. Every other Config field is compared
with the snapshot taken when `train_and_evaluate` had its final Config; a field written afterwards is a violation.

**2. The knob census** (`census`). A knob is a tunable field (`FieldSpec.tunable`) or a field declared `knob=True`
(`WEIGHT_DECAY`, and since NT-380 `GRAD_CLIP_NORM`, which `configs/screens/campaign_l1/A_hyper.yaml` sweeps). On a fixed, seeded batch of 12 synthetic windows (CPU, seed 20251202) each knob is moved (x1.5; x0.5 if
that is out of range; the next choice; flipped) and compared with the baseline, cheapest first, until something differs
by more than a relative 1e-3 (the row's `stage` says where):

| stage | observable | what shows only here |
|---|---|---|
| `loss` | the initial loss terms and the weight signature | |
| `activated_loss` | the loss terms at the **activated state of the hinges** (NT-338): synthetic price heads of alternating sign across the horizons, 3 x max(1, `LAMBDA_VAC`) to twice that over the batch and a tenth smaller per horizon, variance heads of 0.2-0.3; Casimir, IFE (cross-horizon correlation -1), the vacuum bandwidth and the coherence ordering hinge are all live, while at initialisation the vacuum bandwidth and IFE are 0 | `LAMBDA_VAC`, `LAMBDA_IFE`, `RHO_MAX` (and `LAMBDA_CASIMIR` where Casimir is 0 at initialisation) |
| `gradient_clip` | the base gradients, each optimizer group scaled to the global norm 4 x max(1, the base `GRAD_CLIP_NORM`), through the variant's own `CustomTrainModel._guard_and_clip`, the code `train_step` runs between the gradients and the optimizers (the finite guard, the split into the two groups, each group's clip at the value the constructor read); the observables are the two clipped norms (NT-380) | `GRAD_CLIP_NORM` |
| `gradient` | the gradient norms | `INDICATOR_GRAD_MULT` (a straight-through scale of the backward pass) |
| `optimizer_update` | the parameter updates of the fixed gradient sequence (1, -0.5, 2) through the variant's own optimizers | a learning rate, momentum or decay (Adam's first step ignores its betas) |

A stage is skipped only where it provably cannot move: `activated_loss`, `gradient_clip` and `gradient` for a knob that
neither the model build nor the training model's constructor and loss read (the clip runs at the value the constructor
read), and `optimizer_update` for a knob the optimizer builders do not read (that stage sees only the
base gradients and the variant's optimizers). The reads are recorded on the Config the census hands each of them, the
loss weights the training model takes as constructor arguments (`LAMBDA_POINT`, `LAMBDA_DIR`, `LAMBDA_EXTENDED_TREND`)
included: until NT-338's repair those three went unrecorded, their later stages were skipped, and a small direction
weight got a false `no_effect` (`tests/test_preflight.py::test_every_knob_that_moves_the_loss_or_a_gradient_has_its_read_recorded`
guards it). **Every knob goes through every stage, a declared-inactive one included** (NT-338; before, a declared
knob was checked at `loss` only, so a wrong declaration on `LR`, `INDICATOR_LR_MULT`, adamw's `WEIGHT_DECAY` or
`INDICATOR_GRAD_MULT` was never reported). `census.fields.<NAME>` holds `status`, `moved_to`, the observable that changed
(`effect`, `stage`), whether the model had to be rebuilt, and the seconds.

| status | meaning |
|---|---|
| `effect` | moving it changed an observable |
| `declared_inactive` | nothing changed, and `Config` declares the field inactive in this configuration with a reason (`FieldSpec.inactive_when`; the reason is in the row) |
| `exempt` | acts on the data pipeline or a callback, not on the model graph (`census_exempt`, with its reason); only `PATIENCE` is read back (from the plateau callback), `BATCH_SIZE` and `RESAMPLE_MINUTES` are covered by the data-layer tests |
| `no_effect` | **a finding**: no move of the field changed anything the census measures by more than its tolerance. The code may not read it, or it is inactive here and nobody said so. Declare it in `core/config.py` (`inactive_when=[({"OTHER": [values]}, "reason")]`) or fix the code |
| `stale_declaration` | **a finding**: declared inactive, but moving it changed something, at any stage |
| `not_moved` | no valid second value inside the declared range |

A declaration with `False` as its third element (`LAMBDA_VAC`, `LAMBDA_IFE`, `RHO_MAX`, `LAMBDA_CASIMIR`, with an empty
condition) says the term is a hinge that may be 0 at initialisation: an effect at any stage is fine, and since NT-338 the
census requires one at the activated state, so a hinge knob the code stops reading is a `no_effect` finding ("declared a
term that is 0 at initialisation ... nothing the census measures depends on it at these values";
`tests/test_preflight.py` makes each of the four dead in turn). Before NT-338 such a declaration excused a knob that
showed nothing, so these four could never fail. A strict rule
listed before it still applies first: `RHO_MAX` is declared inactive while `LAMBDA_IFE` is 0.

**A weight too small to show** (NT-386). An effect counts only above a relative 1e-3 of an observable, so a weight that
is small beside the others moves none at x1.5: on the reference config `LAMBDA_VAR` or `LAMBDA_NLL_OUTER` alone at 1e-6
moved the total by about 4e-7 of it and no gradient norm by the tolerance, a false `no_effect`
(`runs/impl_logs/nt-338/tiny_weights.log`; 4.37e-7 and 3.6e-5 in `runs/impl_logs/nt-380/explore_reference.log`, which
also shows where each loss weight stops showing at the loss stage and shows only in the gradients). The two weigh one
term, the variance NLL (its inner and outer weight), so with either at 1e-6 the other, at its default of 1, moves that
term as little and needs a further move too. Which move first shows depends on the build: on the Linux CI build (run
51217256274) a weight at 1e-6 already showed at its ordinary move. So can the stage: the CRPS weight at 1e-4 showed in
the gradients at x1.5 here and on that run, and only at a further move, at the loss stage, on another (run
51222299652). Before a continuous knob
(`preflight.continuous_knobs()`) is called
`no_effect`, the census moves it further: to its moved value times 1e3, 1e6 and 1e9 in turn (`preflight.ESCALATION_FACTORS`;
a value the field's bounds refuse ends the list), then once to the field's class default, or to 1.0 when that is 0
(left out when it is the configured value or the ordinary move), through the same stages. The relative moves alone left
a false `no_effect` below about 6e-16 on the reference config, at weights Config accepts (qa-deep of NT-386; 5e-324 is
0 in float32, so every relative move of it is 0 there too); the absolute move covers every weight a config can take.
The row then holds `escalated_to`, the value at which it showed, or `escalated`, every value tried (also in the
finding's detail). A value that turns infinite or NaN counts as a change (a dead knob changes nothing, so it cannot pass
by this). The tolerance is unchanged: a knob the code does not read changes nothing at any value and stays a finding
(`tests/test_preflight_census_stages.py` runs the dead-knob and dead-clip mutations through every further move, and a
dead knob at 1e-15, 1e-20 and 5e-324). The finding says what was measured: a weight float32 holds as 0 is read, and
moves nothing. `escalated_to` says that the knob acts, not how strongly at its configured value: a knob observed only at
a further move gets a **note** (`below_resolution`, level `note`, in `preflight.json`'s findings; it never blocks and
is not a warning): at its configured value its effect is below what the census resolves. A census with a note, like
one with any finding, is kept as its configuration's own and is not shared, and a configuration served a shared census
(computed for another one, without any finding) carries no note. A strict `inactive_when` declaration is not moved
further: a knob declared to do nothing is checked at its ordinary move.

**Where it runs and what it costs.** The census runs in CPU subprocesses (`CUDA_VISIBLE_DEVICES=-1`, so it never touches
the GPU), `NT_PREFLIGHT_WORKERS` of them side by side (default a quarter of the logical CPUs, at most 5, and fewer when
the machine's memory is short: "How many run side by side" below), each taking a
share of the knobs; shard 0 also runs the census's training step, so it holds one knob fewer than a plain round robin
gives it (NT-338, `preflight.shard_knobs`). Nothing is built in the training process: the real model's initial weights,
the Keras name counters and the TF op-seed stream are untouched (`scripts/golden_run.py verify
tests/fixtures/golden_nt312.npz --setup wide`: 466 arrays, max|diff| 0, `runs/impl_logs/nt-338/`). Results are cached in
`runs/preflight_cache/` (git-ignored; `NT_PREFLIGHT_CACHE` moves it; entries older than 30 days are deleted and the folder
is kept under 50 MB), the two parts apart (NT-338):

- **the knob census**, twice. Every result is kept under `preflight.census_exact_key` (the census-relevant Config values
  as they are: the configuration's own result, findings included, served back only to it). A result **without any
  finding** is also kept under `preflight.census_key`, where every continuous knob (`preflight.continuous_knobs()`: the
  float knobs, such as the learning rate, the loss weights, the betas and the thresholds) is reduced to its zero or
  non-zero state. Both keys also hold the declared state of every knob (the `inactive_when` rule that applies),
  `PLUGINS_DIR` and the plugin sources (the census loads the plugins), the sources of `core models losses training
  indicators registries utils metrics data` and the TF version. A configuration is served its own result first, else a
  shared clean one, else it is computed. So the configurations of a sweep, and the trials of a screen, that differ only in
  continuous values share one clean knob census, and the record's `census.shared_from` lists each continuous value that
  differs from the configuration it was computed on. A finding is never passed from one configuration to another: an
  effect counts only above a relative tolerance, so a weight that is small against the others can show none in one
  configuration and not in another (qa-deep of NT-338: before the repair, the block B corner of
  `configs/screens/campaign_l1/B_loss_weights.yaml` got a false LAMBDA_DIR `no_effect`, and in a shared cache it then
  blocked the reference config that came after it; after it, LAMBDA_VAR and LAMBDA_NLL_OUTER alone at 1e-6 still got
  one, at 1e-4 not, `runs/impl_logs/nt-338/tiny_weights.log`, until NT-386's further moves). What sharing can still hide: a configuration served a clean result
  computed on other values does not get a finding of its own that its own census would give (a value-dependent effect
  below the tolerance); computed once, a configuration always gets its own result back. A changed line of code, a knob
  switched to or from 0, or a changed declared state recomputes both;
- **the mathematics at initialisation**, keyed by `preflight.maths_key`: the exact values (they judge the loss weights the
  first step uses and fit one batch at the configured learning rate), the thresholds file and whether the run calibrates.
  Every configuration pays its own.

The census-irrelevant fields (`preflight._NO_KEY`: the seed, the folds and data layout, `DATA_END`, the epoch count,
`PREFLIGHT`, `SEEDED_STOCHASTIC_LAYERS`, and since NT-363 the training monitor's `MONITOR_MODE` and `MONITOR_THRESHOLDS`,
which only the monitor callback, the screen's output checks and the reports read) are in no key. `census.cached_parts` says which part came from the cache.
Cost at the reference config (`configs/default.yaml`, this machine, 32 logical CPUs, 5 workers;
`runs/impl_logs/nt-338/census_cost_*.log`, 2026-12-04): the knob census alone 20.4-21.2 s cold at 7-21% CPU (20.3-20.9 s
before NT-338, interleaved), about 31-32 s while another session's full test suite runs; the whole call with the maths
34-38 s cold on a quiet machine, the maths subprocess (terms, units, gradient: about 30-37 s) being the longest part, and
60-65 s under a competing suite; 0.005-0.01 s cached. In a sweep (`runs/impl_logs/nt-338/sweep_cost.log`) the trials
after the first are served the shared knob census in 0.01 s, but each still pays its maths, about 37 s quiet, so a trial's
wall time is that of the maths. The effective-config check costs a few milliseconds.
`NT_PREFLIGHT_CENSUS=skip` skips the census; `tests/conftest.py` sets it for the suite (about 25 s per distinct config
otherwise), and the file then says `census.status: skipped`, which the comparator refuses.

**How many run side by side (NT-440).** Each subprocess loads TensorFlow and builds the network on the CPU, so a
call's memory grows with the number that run at once. Peak commit of each, measured one at a time at the reference
config and rounded up to 0.1 GiB (`runs/impl_logs/nt-380/sizes.log`, 2026-12-23): the maths subprocess (terms, units,
gradient) 4.1 GiB, the maths subprocess (overfit) 2.4 GiB, one knob shard 2.3 GiB when it holds every knob, 2.2 GiB of
two and 2.2 GiB of five (the base model each builds is most of it); the default five shards and the maths together,
about 18 GiB. Unless the shard count is set by hand
(`NT_PREFLIGHT_WORKERS`, or the caller's `workers`), the preflight reads the machine's free commit charge (the commit
limit less the commit charge, as "Traps on this machine" reads them) before it starts them, and keeps
`NT_PREFLIGHT_COMMIT_RESERVE_GB` (default 8 GiB) of it free. Each subprocess counts at its measured size
(`preflight.MATHS_COMMIT_GB`, `preflight.CENSUS_SHARD_COMMIT_GB`; a larger network takes more), the maths in the same
budget:
- when they all fit, all run side by side, as before;
- otherwise the knob census takes fewer shards, down to one (fewer shards cost less in all: each builds the base model);
- when even one shard and the maths do not fit, they run in waves that each fit, one at a time at the least; every
  subprocess runs. Each wave has its own deadline (`timeout`, 900 s by default), shared by its subprocesses (NT-402):
  one deadline for all the waves timed them out exactly when memory is short (three waves took 833 s one at a time on
  the loaded machine), and a timeout is a blocking `census_error` that is never retried. An attempt in w waves ends
  within about w times `timeout`. The census lock's holder touches its lock before each wave, so a waiter does not take
  over a live holder by the lock's age; a waiter still stops after its own limit (about 32 minutes at the defaults) and
  then computes without the lock (`lock_wait_expired`), also while the holder's waves still run.

**Two preflights at once.** Each preflight reads the free commit charge for itself when it starts, and nothing reserves
memory between processes. Two that start at the same moment (two shards of a screen, two cells of a parallel sweep, two
agents' runs) read the same free memory, each plans as if it were alone, and together they can overrun the reserve. On a
machine whose memory is short, start them one after another (the second one's reading then sees the first one's
subprocesses), or set `NT_PREFLIGHT_WORKERS` (1 runs one knob shard beside the two maths subprocesses, about 9 GiB in
all), which keeps the memory out of the plan.

A retry after a machine failure is planned again from a fresh reading. With the shard count set by hand, or without a
reading (not Windows), nothing changes. The census result does not depend on the number of shards
(`tests/test_preflight_side_by_side.py`). `census.side_by_side` in `preflight.json` records what ran: `knob_shards` (of
`asked_shards`), `maths_subprocesses`, `jobs`, `at_once`, `waves` (the subprocesses of each wave, or null when all ran
at once), `free_commit_gb`, `reserve_gb`, `need_gb`, the `reason`, and `retry` after a retry; a census served from the
cache records none.

**When the machine kills the census (NT-365, NT-381).** At the memory commit limit ("Traps on this machine") a census
subprocess can die, or a knob inside it can raise. These count as the machine's, not the config's
(`preflight.is_infrastructure_failure`): a DLL load failure ("paging file too small", Файл подкачки слишком мал), the exit
codes 3221225477 (0xC0000005) or 3221225725 (0xC00000FD), `ResourceExhaustedError`, `_ArrayMemoryError` or another
`MemoryError`, and a process Windows cannot start for the paging file. Inside a knob they become an
`infrastructure_error` finding instead of a `census_error`.
- Each such subprocess is retried once after `NT_PREFLIGHT_RETRY_WAIT` seconds (default 20); only the failed ones run
  again, and a result that passes on its retry carries `census.retried: true`.
- If it fails again, `census.status` is `infrastructure_error`, the findings have kind `infrastructure_error`, and
  `preflight.json` has `infrastructure_error: true` with `infrastructure_reason`. Under `block` the run stops with
  "preflight could not run before training: this is the MACHINE, not the config"; re-run it when memory is free. A
  screen row carries `preflight.infrastructure_error: true`.
- What the checks that did finish found stays beside the machine's failure (NT-399): the findings of the other knob
  shards, of the knobs a shard finished before one knob ran out of memory, and the maths' judgement when both maths
  subprocesses finished. `census.kept_findings` counts them; none of it is cached. A real finding beside the machine's
  failure still blocks, and the message counts the two apart: "preflight failed before training (2 violation(s) (1 of
  them the machine, not the config))". `preflight.json` still says `infrastructure_error: true`, because the census
  that would show any further finding is incomplete.
- A run the machine stopped this way (`preflight.stopped_by_machine`) is not a result about its configuration: the
  stability harness counts its case as NOT A VERDICT and writes no failing region for it (NT-400; it reads the run's
  `preflight.json`, and `--retry-non-verdict` runs it again), and a screen resume does not count its row as done, runs
  the trial again and lets the new row replace the old one in `merge_results` (NT-401; the old row stays in the
  results file as written).
- Any other subprocess failure (a timeout, an ordinary exception) stays a `census_error` and is not retried.
- A census with a `census_error` or `infrastructure_error` is never cached, and such an entry is never served (entries
  cached before NT-365 included), so a past memory failure does not keep a configuration blocked.
- **One census per key across processes.** A census that must be computed runs under a lock file `<key>.lock` in the
  cache folder (`preflight._CensusLock`). Another process that needs the same key, such as another shard of a screen
  (`--shard i/N`), waits for it and then reads what it cached (`census.waited_for_lock: true`), so the shards do not
  start their own census subprocesses side by side. A lock whose holder process died, or older than its staleness
  (`2 x timeout + NT_PREFLIGHT_RETRY_WAIT + 120 s`, about 32 minutes at the default 900 s), is taken over. The lock's
  age counts from the holder's last wave: one deadline bounds all the subprocesses of a wave (before NT-402 each waited
  its own full timeout in turn, so seven hung ones took seven timeouts), each wave has its own (NT-440, when memory is
  short), and the holder touches its lock before each wave. A waiter that has waited as long on its own clock computes
  without the lock (`census.lock_wait_expired: true`; the holder's lock file stays), which bounds the wait where the
  lock's age cannot: a lock file dated in the future, a holder whose waves still run, or a waiter that loses the free
  lock to one new holder after another. If
  the holder's census failed, it cached nothing and the waiter computes its own.
- **An error and the shared census, by order** (NT-402). A knob that raises an ordinary exception in one configuration's
  census gives a `census_error` that blocks it, and such a census is never served from the cache (`preflight.servable`:
  each run computes it again). If another configuration with the
  same zero states then computes a clean census, that clean result is shared, and the first configuration, run again,
  is served it and passes; computed in the other order, it is blocked again. This is the sharing rule's known limit
  above (a clean result computed on other values hides a finding of the configuration's own), not a new one: the
  blocked run's `preflight.json` keeps the error. To learn whether the exception belongs to the configuration's values,
  run its census alone: `python -m neural_trade.training.preflight --census <config> --no-cache`.
- **The children's output** is read as UTF-8 (they write it so: `PYTHONIOENCODING`), an undecodable byte replaced
  (NT-402): read with the console's code page (cp1251 here), the Russian paging-file message never matched its marker,
  and a byte that code page lacks lost the whole text.

**Checking a config by hand.**
`PYTHONPATH=<checkout>/src python -m neural_trade.training.preflight --census configs/default.yaml [--no-cache]` prints the
census as JSON and exits 1 on a finding. `tests/test_preflight_configs.py` (slow) runs it for `configs/default.yaml`,
`configs/ci.yaml` and every configuration of every scenario.

**A run that trains nothing** (`MODEL_PATH` exists and `force` is false: the weights are loaded) is not preflighted and
never blocked; `preflight.json` says `ran: false` with the reason, and `weights_preflight` says where the weights come
from (NT-338, `preflight.weights_provenance`): the `preflight.json` beside the weights file (a run directory holds both),
read before this record replaces it, with that run's `mode`, `passed`, census status and a `verdict`: `passed` (it trained
under `block`, passed, and its census was not skipped), `not_passed`, or `unknown` (no record beside the weights, an
unreadable one, or weights older than it). A record of a run that itself only loaded passes on the provenance it holds
(`via`). **The comparator refuses a load-only run unless the verdict is `passed`**, and a load-only record without
`weights_preflight` (written before NT-338) too.

**Fields declared inactive** (`inactive_when`; read them in `core/config.py`):
`LAMBDA_TREND_OUTER` while `LAMBDA_EXTENDED_TREND` is 0; `LAMBDA_DIR_ALIGN` while `LAMBDA_DIR_ALIGN_OUTER` is 0;
`LAMBDA_PNL`, `PNL_GAMMA`, `PNL_COST_BPS` under `LOSS_NAME: custom_loss`; `WEIGHT_DECAY` unless an optimizer is adamw;
`INDICATOR_LR_MULT` with `FREEZE_INDICATOR_PERIODS`; `REG_MOMENTUM_L2` under `MODEL_NAME: linear_indicators`;
`LAMBDA_INTER` when no layer regulariser is on (no direction skip, or `DIRECTION_SKIP_L2`, `REG_MOMENTUM_L2` and
`INDICATOR_L2` all 0); `DIRECTION_SKIP_L2` without `DIRECTION_SKIP`; `PATIENCE` when `CALLBACKS` has no
`reduce_lr_on_plateau`; `RHO_MAX` while `LAMBDA_IFE` is 0; `LAMBDA_VAC`, `LAMBDA_IFE`, `RHO_MAX`, `LAMBDA_CASIMIR`
(hinges, 0 at initialisation in some configs, non-strict: observed at the activated state). Exempt from the census:
`BATCH_SIZE`, `RESAMPLE_MINUTES`, `PATIENCE`.

**Part 2: the mathematics at initialisation (NT-326, D-074).** The same call (`run_census`) also starts two more CPU
subprocesses next to the knob shards (`training/preflight_maths.py`; nothing is built in the training process, so
the golden run is unchanged) and judges what they measure against `configs/preflight_thresholds_v4.yaml`. The table
is `census.maths` in `preflight.json` (`terms`, `units`, `gradient` with `gradient.checks`, `overfit`, `weights`,
`spec`, `thresholds_sha256`); a violation blocks under `PREFLIGHT: block` exactly like the knob census, and
`NT_PREFLIGHT_CENSUS=skip` skips it too. **The share bounds are advisory** (below): a term's or a group's share
outside its bounds is a `warning` finding, recorded with its value and bounds, counted in `status.json` as
`preflight_warnings` and logged, and it never blocks. A subprocess that fails is named in its finding: `(maths: terms units
gradient)`, `(maths: overfit)`, or `(census)` with its knob shard.

**One forward.** Every part uses `train_step`'s forward: `training=True`, with the census's seeded stochastic layers
reset to the census seed before each forward, so the terms, their gradients, the indicator outputs and every overfit
step see one noise draw of what `train_step` optimises. NT-037's in-training probe forwards with `training=False` so
that it never touches the training RNG stream: its shares use the same decomposition
(`CustomTrainModel._probe_term_values`) but are not these numbers. In the `training=False` forward the vacuum overflow
is 0 on every window (its `tanh^2` energy stays below `VACUUM_E_MAX`), so vac_overflow is a constant there with no
gradient; in `train_step`'s forward the vacuum noise lifts the energy over `VACUUM_E_MAX` on some windows, and its
gradient reaches the trunk and the indicators (never the heads: the residual it is compared with is under
`stop_gradient`). Under `VAC_OVERFLOW_FORM: signal_energy` (NT-126) the head is the t_perp projection's mean energy
before the noise, the same in both forwards, so the term and its gradient are live in the probe's forward too.

**The census windows** (measurement spec 3). The maths parts read the first `max(12, min(128, 7680 // LOOKBACK))`
of the census's synthetic windows (`preflight_maths.maths_batch`: 128 at the reference 60 bars, 64 at 120, 32 at
240; the learnable indicators build batch x T x T matrices, so the budget is in window-bars); the knob census keeps
its 12, and the one-batch overfit trains on the first 12. Specs 1 and 2 (v1-v3) read 12 windows. There a few windows whose
variance head starts small dominated the NLL's gradient, the NLL's norm dominates every share's denominator, and so
every share moved with the initialisation draw. On the default's development draws (seeds k < 61;
`runs/impl_logs/nt-326/round2/pilot_and_statistics.log`) the NLL's norm spread over 1.9 / 1.3 /
2.4 decades (trunk / head / indicator) in 20 draws at 12 windows and 1.0 / 1.1 /
1.3 in 13 draws at 128, and with one margin for all terms the share bounds were 3.1 and
1.9 decades wide (median over the non-hinge pairs).

**The weights that train.** `train_and_evaluate` builds the model with the configured weights, runs the calibration
pass (`calibrate=True`, its default), then `ABLATE_LAMBDAS`, then the preflight, then `fit` (`training/trainer.py`).
The census makes the same two calls on its own batch before it measures (`preflight_maths._set_training_weights`),
and `census.maths.weights` records both weightings (`configured`, `trained`). The weights the pass does not rescale
come out exactly as in training: damping 0 (the trend prior and the physics terms at the `CALIB_DAMPING_*` defaults),
vac and vac_overflow (never rescaled), and vol, whose configured 0 is lifted to `CALIB_LAMBDA_MIN` = 0.1 while
`CALIB_VOL_ZERO_TO_FLOOR` is on, so vol is checked like any other term (the reference default under the census seed:
`lambda_vol` 0 configured, 0.1 trained). The rescaled weights (short, point, long,
dir, var, crps) differ from the run's only through the batch the pass samples. A run with `calibrate=False` is judged
on its configured weights: the maths subprocesses get `--uncalibrated`, and the cache keys the two apart.
`tests/test_preflight_maths.py::test_the_first_training_step_uses_the_weights_the_census_judges` reads the weights at
the first training batch of a real run.

| check | what it does | finding kind |
|---|---|---|
| **1. Loss at initialisation** | every active term of `custom_loss` (weight not 0) against its expectation recomputed in NumPy from the census batch (`losses/expected_init.py`; the derivation of each is in `DERIVATIONS` and in each row's `derivation`), and the `total` against the weighted sum of them. Tolerance `rel 0.001 + abs 2.08e-05` (the worst error over 225 draws is 5.6e-06 relative). | `loss_at_init` |
| **2. Units** | the census rebuilt with every quote-currency quantity x10 (last close, target delta, the target scale and mean, the past deltas; the trunk normaliser and the direction skip refitted on it; the window inputs are window-relative), with the same loss weights: no component may change by more than `rel 0.001 + abs 1e-05` (the worst change over 225 draws is 1.6e-07). A term in price units changes by the factor. | `units` |
| **3. Gradient census** | one Jacobian (NT-340's machinery) of the total and the weighted terms over all trainable variables, split into trunk / head / indicator. Per checked term and group: the norm against a floor (a thousandth of the smallest healthy norm: a dead-gradient detector) and the share inside the group against bounds (below); per group, its share of the whole gradient; the variable families a term must reach (the direction skip for `dir`, the variance context for `nll`); the learnable indicators' output channels (none with a standard deviation below `1e-06`). | `gradient_floor`, `gradient_family`, `indicator_output`; warnings (advisory) `gradient_share`, `gradient_group`; notes `gradient_exemption`, `gradient_unchecked` |
| **4. One-batch overfit** | K = 10 `train_step`s of the model's own optimizers and learning rates on the first 12 census windows, with the weights that train, the stochastic layers and the metrics reset before each step (one noise draw, so the objective is fixed; the logged loss is the step's own, not Keras's running mean), then the loss after the last update with the same draw: `1 - mean(loss after the last 3 updates) / abs(loss before the first)` must be at least 0.11 (the smallest of 225 draws is 0.222). | `overfit` |

**What is checked, what is exempt, and why** (all of it in the thresholds file; `gradient.checks` in `preflight.json` lists
every term with its status and reason):

- A term is exempt from its floor and its share bounds only when its differentiable part is exactly 0 on the batch
  (`gradient.exempt_when_zero`): its own value (a weight of 0; a hinge that is off: Casimir when no window has both a
  sign disagreement between neighbouring price heads and a mean variance below 1, IFE below `RHO_MAX`, the vacuum
  bandwidth while `LAMBDA_VAC` is 0); for coherence, its magnitude-ordering hinge (the sign-agreement and
  target-smoothness parts carry no gradient: `tf.sign`, `tf.equal`); for vac_overflow, its head (at the default
  `VAC_OVERFLOW_FORM` the overflow, 0 on every window, where the term is a constant; under `signal_energy` the
  projection's energy, 0 only for a zero projection, so the term is checked). An exempt term whose gradient is live
  anyway is a note (`gradient_exemption`): the rule no longer describes the code.
- Declared zero (`gradient.declared_zero`, a (term, group) pair zero by construction in a configuration): `dir`,
  `dir_align` and `soft_ece` in trunk and indicator under `DIRECTION_DEEP_ZERO_INIT`; `vac_overflow` in head, always;
  `inter_reg` in trunk while `REG_MOMENTUM_L2` is 0, in indicator while `INDICATOR_L2` is 0 or the periods are
  frozen, in head without a direction skip or with `DIRECTION_SKIP_L2` 0.
- Everything else with a non-zero part is checked: a floor in every group, and share bounds. At the reference default
  Casimir (weight 0.1), coherence and vol (0.1 after the calibration pass) are checked in all three groups like any
  term: a dead Casimir, a detached coherence or a detached vol fails its floor (`tests/test_preflight_maths.py`). A pair
  with no calibrated floor (fewer than 5 healthy draws check it) is recorded as `no_floor`, and a term with no checked
  group at all is a note (`gradient_unchecked`).
- **Share bounds.** Every (term, group) pair checked in at least 5 calibration draws has bounds `[smallest healthy
  share / M_lo, min(1, largest healthy share x M_hi[term])]`, rounded outward to 3 significant digits (36 pairs). The hinges
  (`gradient.hinges`: casimir, ife, vac, vac_overflow) have no lower bound (it is 0): their argument sits at its threshold at
  initialisation (the variance head starts near softplus(1) = 1.3 against Casimir's 1; the vacuum noise fills the
  saturated energy to `VACUUM_E_MAX` by design), so a draw puts anywhere from one window to many just inside them,
  and their share has no healthy minimum. Under `VAC_OVERFLOW_FORM: signal_energy` vac_overflow is no hinge (it is
  smooth), but the frozen file still lists it among them, so it keeps no lower bound. Their upper bound applies:
  Casimir and vac_overflow weighted x1000 lie above it (a warning, since the share check is advisory). (v3 had dropped the hinges' upper bounds as well, on the false rationale that a dominating hinge would fail
  the other terms' lower bounds; qa-deep showed Casimir x1000 holding 56-70% of a group with 0 violations.)
- **The margins** are chosen by held-out replay over the grid 1.5, 2.0, 3.0, 5.0, 10.0, 20.0: each calibration draw is
  judged against the bounds of the other draws, once leaving its seed out (what a fresh seed meets) and once leaving
  its configuration out (what another configuration meets; configurations whose shares agree to 6 digits at every
  draw measure the same model and are held out together: 22 distinct models among the 45 configurations). The
  margin is one grid step above the smallest at which no draw is blocked (the largest when none is). The lower margin
  is one for every term but the hinges, M_lo = 20 (blocked draws at each grid margin
  {"1.5": 13, "2.0": 8, "3.0": 5, "5.0": 1, "10.0": 0, "20.0": 0}): a share's lower tail is heavy (a term whose gradient can vanish at
  initialisation: t_perp's squared log ratio, the kink of vol's absolute value, coherence's ordering hinge, the layer
  regulariser), and the floors catch a dead gradient. The upper margin is chosen per term, over its groups:
  casimir 5, coherence 3, crps 2, dir 2, hd 5, inter_reg 2, nll 2, point 2, soft_ece 2, t_perp 3, trend 2, vac_overflow 5, vol 20. One upper margin for all terms would have been 20
  (blocked {"1.5": 18, "2.0": 12, "3.0": 5, "5.0": 1, "10.0": 1, "20.0": 1}), set by vol alone: one stored model's vol share
  was x48 the other models' largest, its weight lifted by the calibration pass to its clamp of 20
  (`runs/impl_logs/nt-326/round2/margin_diag_v4.log`). That left the upper bound of every term but the hinges at 1 and
  let t_perp x100 pass with 0 violations (`check_first_margin.log`), so the rule became one margin per term after that
  first derivation and before the file was committed (the file's rule `gradient_share` says so). An upper bound of 1
  is no bound: hd (indicator); nll (head, indicator, trunk); point (indicator); soft_ece (indicator, trunk); vol (head, indicator, trunk). The group shares use one margin per side over the three groups (M_lo
  20, M_hi 5).
- **Why the share of the group's gradient norm.** On v3's 210 draws (`runs/impl_logs/nt-326/round2/stat_candidates.py`;
  the spread of a (term, group) is its largest over its smallest healthy value, in decades; median over the pairs,
  then the widest pair): the share 1.56 (2.71); without the NLL in the denominator
  1.38 (2.85); relative to the group's median term 1.49 (2.71); relative to its geometric mean
  1.37 (2.36); the odds share / (1 - share) 1.80 (2.72); the absolute norm 1.94 (3.73). The best
  alternatives were 5-12% narrower in the median (the geometric-mean one also in the widest pair): the spread is not
  only the NLL's. The larger batch removed more of it (above), and the share is bounded (0 to 1) and reads directly as
  the part of a group's gradient a term carries. So v4 keeps the share and measures 128 windows. On v4's own
  225 draws the share has the smallest median spread of the six, 1.23 decades against
  1.32-2.09 (`runs/impl_logs/nt-326/round2/stat_candidates_v4draws.log`).

**The share check is advisory until the owner decides its design** (NT-326's fallback, fixed by the lead before
repair round 2 and applied after qa-deep's round 2; `preflight_maths.SHARE_FINDING_LEVEL`). On 78 fresh healthy draws
of its own (seeds k >= 70, configurations chosen before measuring; `D:/Разобрать/nt/nt_qa/nt326_r2/fresh_judge.log`),
qa-deep found 3 blocked by share bounds alone: the trend prior's share to the trunk and the indicators (0.129 and
0.145 against 0.106 and 0.114; funnel_night_v1_attrib hyg_noLET at N = 4, k = 72) and the layer regulariser's to the
head (1.02e-4 and 7.8e-5 against 5.27e-5; micro_pnl_e1 db26 at k = 71 and 72). Against the target of at most 1 false
block, 3 of 78 is a fail. And NLL's and vol's upper bound is 1 in every group, so vol at any weight up to 100 and NLL x10
to x100 pass with 0 violations (`upper_analysis.log` there). So a share outside its bounds is recorded and logged and
does not block; every other check blocks (the floors, the loss at initialisation, the units, the overfit, the
families, the indicator outputs, the census errors). `configs/preflight_thresholds_v4.yaml` keeps its bounds unchanged
(v1-v3 stay frozen). The statistic, its margins and the overfit statistic are the owner's question; qa-deep noted that
the median of the last 3 losses instead of their mean would have avoided the one overfit block of the target (k = 67).
qa-deep's three draws are tests (`tests/fixtures/nt326_qa_r2/`, `test_qa_deeps_false_blocks_of_round_2_now_pass_with_warnings`).

A fixed-prior note (`direction_prior`, level `note`, never blocks): `dir_hX` more than 0.25 from ln 2 = 0.693, the head
starting away from 0.5 (an untrained skip, NT-307); 16 of the 45 calibration configurations do in at least one draw,
all from before D-073.

**The thresholds file** `configs/preflight_thresholds_v4.yaml` (D-064): derived by `scripts/calibrate_preflight.py` from
the 45 distinct configurations of the healthy stored runs (`scripts/calibrate_monitor.py`'s filter) and of every
shipped configuration (default, ci, every scenario variant), plus the reference default at N = 2, 4 and 5, each under
5 census seeds (225 draws): a seed
fixes the initial weights, the batch and the noise, and a new architecture (another horizon count, window or layer) is
in effect a new draw. The measurements, the table, the derivation and the replay are in
`runs/impl_logs/nt-326/calibration_v4/` (0 draws failed to run). Its rules were fixed before any v4
measurement, with two later changes, both made before the file was committed and both written into its rules: the
horizon variants (`horizons`, before any derivation) and the per-term upper margin (`gradient_share`, after the first
derivation). It was committed alone (868ff46c) before any code read it. **sha256 of the file with LF line endings
(what git stores): `4007f5746c82aee8695b396082bde7a763084274e954832caeb008e9b491f233`**; `tests/test_preflight_maths.py` pins it, and the code hashes the LF form, so a Windows
and a Linux checkout agree. Replaying the 225 draws against it: 0 violations. Out of sample: 108 fresh healthy draws (census seeds k = 61..69, never used before this round; acc_recheck_h1:no_skip, capacity_v1:control, capacity_v1:gru_small, capacity_v1:linear_indicators, default, nt033_frozen_twin:default, each at N = 3 and 4) give 1 blocked (default at N = 3, k = 67: overfit (train_step); no share bound blocked any of them) (`runs/impl_logs/nt-326/round2/fresh/table.md`; 6 draws re-measured after an infrastructure failure, never counted). The target, fixed by the lead before the calibration, was at most 1 in at least 100.
24 injected defects on the default, at N = 3 and 4 under the census draws k = 0, 22 (`runs/impl_logs/nt-326/round2/defects/table.md`): 96 cases, all caught (0 missed). For information, not required: LAMBDA_CASIMIR x10 caught in 0 of 4; LAMBDA_CASIMIR x100 caught in 4 of 4; LAMBDA_HD x1000 caught in 4 of 4; LAMBDA_VAC_OVERFLOW x100 caught in 4 of 4 (under v3, qa-deep's Casimir x10 and x100 and vac_overflow x100 gave 0 violations). Since the share check became advisory, 3 of them are caught by a share bound alone and so only warn (LAMBDA_CASIMIR x1000, LAMBDA_T_PERP x100, LAMBDA_VAC_OVERFLOW x1000); the other 21 still block. Never edited: a change is a new file (v5) named by the item that needs it.

Three earlier files stay frozen and are no longer judged; a file applies only to the measurement it was calibrated on
(its `spec`, else its `version`, equals `preflight_maths.SPEC`), otherwise the preflight blocks with a `census_error`.
- `configs/preflight_thresholds_v1.yaml` (550a8d54, sha256
  `e49412bb5feac8fe0cec4ae55bb0a2547661e6e9b662f517862e0cdef93ef27c`, spec 1). qa-deep failed it: it exempted six terms
  from the floor by name (a dead Casimir passed), its exemptions lived in code, and its share bounds came from one draw
  per configuration, so the healthy default fell outside them at N = 4 and, under one of seven new seeds, at N = 3
  (`runs/impl_logs/nt-326/round1/v1_draws.log`).
- `configs/preflight_thresholds_v2.yaml` (5d50d376, sha256
  `5fa8a1962f63107d92ac80bf1c6d0bf93a55b358861f6e5ae37355ebecd3a617`, spec 2), never wired: share bounds on Casimir
  and vac_overflow, which blocked 2 of 24 healthy out-of-sample cases (`runs/impl_logs/nt-326/round1/oos_v2.log`).
- `configs/preflight_thresholds_v3.yaml` (293d00fb, sha256
  `3c0677ca2208dcaef072177bbdd3189fe3a9d9c5a7fc7d0d11c046317245e6c2`, spec 2): v2 without share bounds on the four
  hinges. qa-deep failed it (`D:/Разобрать/nt/nt_qa/nt326_r1/`): Casimir x1000 passed; about 2% of 98 fresh healthy
  draws were blocked, because at 12 windows the NLL's norm varied up to about 300x between draws; and it judged the
  configured weights, so vol trained at 0.1 unchecked.

**Expectations at initialisation, one line each** (`{h}` a horizon; `w_*` the weights that train):

| term | expectation at initialisation |
|---|---|
| `point_{h}` | `w_role * mean(log cosh(y - p))`; for `y ~ N(0, 1)` about `w (0.375 + 0.303 p^2)` for `abs(p) <= 1` (`E[log cosh Z]` = 0.375, `E[sech^2 Z] / 2` = 0.303), about `w (abs(p) - ln 2)` for `abs(p) >= 3` |
| `extended_{h}` | `w_ext * mean(log cosh(p - past_delta / pred_scale))`; 0 when `LAMBDA_EXTENDED_TREND` is 0 |
| `dir_{h}` | masked mean BCE; exactly `ln 2` at a zero logit (`q = 0.5`) |
| `nll_{h}` | `mean(0.5 (ln 2 pi + ln v) + 0.5 (y - p)^2 / v)`; 1.419 at `v = 1`, `p = 0` (Student-t: its own density) |
| `crps_{h}` | closed-form Gaussian CRPS; about `0.56 sigma` for `y ~ N(p, sigma^2)` |
| `soft_ece_{h}` | kernel-binned `abs(acc - conf)`; weight 0 by default |
| `vol_loss` | `w_vol * min(abs(std(p_primary) - std(y_primary)), 10)`; `w_vol` = 0.1 after the calibration pass lifts a configured 0, 0 in a run that does not calibrate |
| `t_perp_total` | `w_tp * sum_h (ln mean (y - p)^2 - ln mean v)^2` |
| `casimir_val` | `w_c * s_N * mean(sum_pairs relu(-s_a s_b) relu(-ln mean(v_a, v_b)))`; 0 when the heads agree in sign or `v >= 1` (hinge) |
| `vac_val` | `mean(relu(std(p) - LAMBDA_VAC))`; exactly 0 while `LAMBDA_VAC` is 0 (hinge off by construction) |
| `hd_val` | `w_hd * (1 - Pearson(z(ln local_vol), z(ln mean v)))`; `local_vol` the std of the window's closes (`HD_LOCAL_VOL: level_std`, the default); under `HD_LOCAL_VOL: step_std` (NT-135) the std of its one-bar changes; a window with a non-finite bar or statistic enters at z = 0, and with no finite window the term is `w_hd` (NT-089) |
| `ife_val` | `w_ife * s_N * sum_pairs relu(abs(corr) - RHO_MAX)`; 0 below `RHO_MAX` (hinge) |
| `vac_overflow_val` | `w_vo * (mean overflow - mean abs(y - p))^2 / (mean abs(y - p)^2 + 1e-8)`; `w_vo` (about 0.1) when the overflow is 0 on every window; under `VAC_OVERFLOW_FORM: signal_energy` (NT-126) `w_vo * (mean q - mean t)^2 / ((mean t)^2 + 1e-8)`, q = `mean_d h^2` of the projection before the noise (the head), t = `c (1 - exp(-mean_h abs(y - p) / c))` per window, c = `min(VACUUM_E_MAX, 1)` |
| `coherence_penalty_val` | `(sign disagreement + s_N * magnitude hinge + target smoothness) / 3`; only the magnitude hinge has a gradient |
| `total` | the weighted sum of the above as `custom_loss` adds it |
| `reg_loss`, `inter_reg`, `dir_align_val`, `dir_{h}` under `focal_dice` | no independent formula: finite, and they enter the total with their measured value |

**What the calibration and the one-batch overfit showed** (225 draws, `train_step`'s forward;
`runs/impl_logs/nt-326/calibration_v4/table.md`):
- `casimir_val` is 0 at initialisation in 12 of 225 draws (exempt there) and non-zero after the overfit in
  223.
- `ife_val` is 0 at initialisation in 225 of 225 draws and non-zero after the overfit in 0: the
  correlation hinge is never reached on the census batch, so no check here shows that IFE's code is read (NT-338 point 2).
- `coherence_penalty_val` is never 0 (its sign-agreement and smoothness parts), and its magnitude hinge, the part with a
  gradient, is on wherever coherence was checked (the reference default under the census seed, gradient norms to the
  trunk: coherence 2.78; Casimir (value 0.00739) 0.162; vol 0.0784).
- `vac_overflow_val` is live in `train_step`'s forward: its gradient reaches the trunk and the indicators wherever the
  overflow head is not 0 on every window (0 of 225 draws exempt). Under `VAC_OVERFLOW_FORM: signal_energy` it is live
  in both forwards, and the maths with both NT-126/NT-135 switches on found no violation
  (`runs/impl_logs/nt-126/init_terms_tiny_default.txt`; not a calibration: the bounds are the default form's).

**Cost** (cold, empty `NT_PREFLIGHT_CACHE`, `configs/default.yaml`, 32 logical CPUs;
`runs/impl_logs/nt-326/round2/cost.log`; the load 20% just before): 41.18 s (CPU load 44.0% during it; maths 33.461 s: build 9.9, units 6.04, gradient 16.85, overfit 12.79); 36.9 s (CPU load 45.4% during it; maths 32.584 s: build 9.97, units 5.23, gradient 16.9, overfit 12.04). Cached:
0.0054, 0.0059 s. The cache key includes the thresholds file's hash and whether the run calibrates.

**Part 4: the learning rates against their band (NT-329, D-074 point 3; NT-404 point 3).** The gate also compares
the configured main LR (`LR`) and indicator LR (`LR x INDICATOR_LR_MULT`; not compared under
`FREEZE_INDICATOR_PERIODS`) with the band that the frozen file `configs/lr_bands_v2.yaml` holds for this configuration
(`training/preflight.py` `check_lr_band`; in the training process, a few milliseconds, no TensorFlow). That file was
written once by `band --rule v3` from the lr_range_v3 measurement and committed alone (a0967b09, D-064); the lead
reviewed and pinned it (40a2d249).
- It holds one band, for today's defaults (identity 7dce833ad9a3a9b5): main `L*` 6.31e-4, and every other bound null.
- So today's LRs get no warning, while a main LR below 5.31e-4 on today's configuration would. No indicator LR ever
  warns, because its range test is censored above.
- It never blocks.

The rule is lr_range_v3 SPEC section 5's, applied with the numbers of the file's `rule` block (`margin_steps` 1.5,
`steps_per_decade` 20). Per group the file holds `L*` (`lower_edge_bound`, the j-th smallest lower edge of the n range
tests) and `U*` (`upper_edge_bound`, the j-th largest upper edge); 12 tests give j = 3. With `steps(a, b) =
steps_per_decade x log10(a / b)`, the distance in grid steps:

- **too low:** `L*` is not null and `steps(L*, LR) > margin_steps`;
- **too high:** `U*` is not null and `steps(LR, U*) > margin_steps`.

A warning therefore means that at least n - j + 1 of the n tests put the edge more than 1.5 grid steps beyond the
configured LR. The comparison uses the file's values at full float precision, never a rounded or printed edge, with a
tolerance of 1e-9 steps (`LR_BAND_STEPS_TOL`). So a distance of exactly 1.5 steps does not warn, while a real one just
beyond it does (without the tolerance, a planted 1.5 computes as a hair above 1.5 and would warn). One grid step
(10^(1/20), the resolution of every edge) never warns, and a null bound never warns. For today's LRs: 1e-3 is the grid
point k = 60, so a bound on the grid is a whole number of steps from it; 5e-3 lies 0.02 steps below k = 74.

`preflight.json` has an `lr_band` block: the file, the configuration's identity, `status`, `version`, the `rule`, and
every comparison, also when nothing fires. A comparison is one side of one group: its `bound` and `bound_k`, `steps`
(signed: positive when the LR lies beyond the bound, below `L*` or above `U*`; null with a null bound), `fires`,
`factor` (`L*/LR` or `LR/U*`), the `median` of v2's rule (for reading only), n, j and the level.

| case | finding |
|---|---|
| the file is missing or a placeholder, any version | note `lr_band`: "no LR band measured yet" |
| no entry for this configuration's identity | note `lr_band`, naming the identity |
| the main LR beyond a main bound by the rule | **warning** `lr_band`: the value, the bound, the median, the factor, n, j, and "at least n - j + 1 of n tests put the edge more than 1.5 grid steps beyond it" (counted in `status.json` `preflight_warnings`, logged) |
| the indicator LR beyond an indicator bound | **warning**, the same; "too low" adds that the periods may barely move at this LR and that this evidence is weaker: it is measured at initialisation with every network weight fixed, and it does not see the direction loss (lr_range_v3 SPEC section 9; lr_range_v2 REPORT F5) |
| inside, within 1.5 steps, or the bound null | nothing; the record lists the comparison with its distance |
| a measured file of a version other than 1 and 2, or a version-2 file whose rule block or bounds are malformed | **warning** `lr_band`: the file could not be used |

A version-1 file (lr_range_v2's rule: an LR below the band's `lower` edge or above its `upper` edge) is still read by
that rule, as before NT-404. `configs/lr_bands_v1.yaml` is such a file, the placeholder D-086 restored.

The identity (`lr_band_identity`) hashes every Config field except the `paths` group and `LR_BAND_EXCLUDED`: the run
control, the data layout and source, the observers, the serving calibration, `LR` and `INDICATOR_LR_MULT`. So a band
measured on the screen layout applies to the same configuration on any layout, and any other change (the batch size, a
loss weight, the architecture, the optimizer, `GRAD_CLIP_NORM`) is another configuration with no band until it is
measured. The suite reads a fixed placeholder (`tests/conftest.py` sets `NT_LR_BANDS`), so no other test depends on
the shipped file. One test reads it, `tests/test_preflight_lr_band.py`:
- it requires `configs/lr_bands_v2.yaml` to exist and be well formed;
- it pins its sha256 in `PINNED_SHA256`, which the lead set after reviewing the file against today's defaults (NT-404
  criterion 4);
- it asserts that today's defaults get no warning from the file. A later default LR that the band warns on fails this
  test, so no warning reaches a default run unreviewed.

### LR range test (NT-329, D-074)

`neural-trade lr-range CONFIG [--set KEY=VALUE ...] [--data-end TS ...] [--seeds N ...] [--pair-seeds] [--groups main
indicator] [--lr-min 1e-6] [--lr-max 1] [--steps-per-decade 20] [--no-calibrate] [--runs-dir runs] [--name S] [--tag T]
[--other-group configured|frozen] [--curve train|eval]` (`experiments/lr_range.py`). Every rule is pre-registered in
`runs/experiments/lr_range_v2/SPEC.md` (5f6de772, committed alone before the code read it; it supersedes
`lr_range_v1`, a36abe1b, before any real run, and changes only the lower-edge rule); the v3 options, below, in
`runs/experiments/lr_range_v3/SPEC.md`.

- **The layout.** The config goes on the screen layout (`N_FOLDS 2`, fractions 0.1, `MAX_SEQUENCE_COUNT 4500`,
  `FOLD_INDEX -2`, `FOLD_LAYOUT tscv`: the about 360-window, 6-hour training block of each `DATA_END` slice), then
  `--set` (an explicit setting wins). A slice inside the file's protected span is refused with exit 2 before anything
  is written (the screen's guard, D-020). `SEEDED_STOCHASTIC_LAYERS` is forced on, as in screen mode.
- **One test per (slice, seed)**, one run directory each (`<runs-dir>/<id>-lr-range-<slice>-s<seed>/`). The model is
  built as `train_and_evaluate` builds it (fits, both optimizers, the calibration pass unless `--no-calibrate`,
  `ABLATE_LAMBDAS`) and goes through the preflight: `PREFLIGHT: block` stops it before its first step (exit 1, the
  directory keeps `preflight.json` and a `status.json` with the error).
- **Two sweeps** from one state (the same weights, optimizer state, batches and noise): `main` raises the main LR from
  `--lr-min` to `--lr-max` exponentially while the indicator LR stays at `LR x INDICATOR_LR_MULT`; `indicator` raises
  the indicator LR while the main LR stays at `LR`. Each step is one `train_step` on `BATCH_SIZE` windows drawn without
  replacement from a seeded permutation of the block; its loss is the step's own, before its update.
- **The curve** (SPEC section 3): a bias-corrected moving average (beta 0.9); a sweep diverges, and stops, at the first
  step whose loss is not finite or whose smoothed loss exceeds `m + 3|m|` (`m` the best so far: fastai's `4 m`).
  Per sweep `lr_range.json` gives `lr_at_min` (the lowest smoothed loss before the divergence), `lr_diverge` (null:
  censored), the `status` (`ok`, `no_descent`, `diverged_at_start`, `min_at_end`, or `not_run` without trainable
  indicator variables), the diagnostic `lr_steepest`, and the band `[lr_at_min / 10, lr_diverge / 3]`. Only an interior
  minimum (`ok`) gives a lower edge: during the indicator sweep the main group keeps training, so a minimum at the end
  of the sweep says nothing about the indicator LR (v2; `min_at_end` is flagged `lower_censored`).
  `lr_range_curve.csv` has one row per step: group, step, both LRs, the loss, the smoothed loss, the pre-clip norms of
  both gradient groups, the step's seconds. `timing` splits load, prep, build, calibration, preflight, the first step
  (with the trace), `sec_per_step` and `gpu_part_s` (build, calibration and both sweeps).
- **The band file.** `python -m neural_trade.experiments.lr_range band <run dirs> --out configs/lr_bands_v1.yaml`
  takes, per configuration, the median of each edge over its tests. At least half must give the edge: a lower edge
  given by fewer is null and `lower_censored` (no "too low" warning then), and an upper edge with at least half of the
  tests censored is null and `upper_censored`. It replaces the shipped placeholder once and
  refuses to overwrite a measured file (D-064: a change is `lr_bands_v2.yaml`).
- **Cost.** CPU, a tiny close-only config at 4 steps per decade from 1e-4 (`runs/impl_logs/nt-329/smoke_cpu.md`):
  39 s, of which the first step's trace 17.6 s, then 0.26 s per step at batch 64. The reference config on the GPU: not
  measured here; the experimenter measures it (SPEC section 6; target at most 120 s of GPU per test).
- **The measurement of today's defaults** (criterion 3; lr_range_v2 SPEC section 6). One `NT_PREFLIGHT_CACHE` for all
  three steps: the first test alone, for the timing with the census cold; then the other eight; then the band.
  `$PY -m neural_trade.cli lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv --data-end
  2021-05-19T23:00:00 --seeds 0 --runs-dir runs/experiments/lr_range_v2/runs --tag lr_range_v2`; the same with
  `--data-end 2021-05-19T23:00:00 --seeds 1 2`, and with `--data-end 2023-07-15T00:00:00 2024-12-05T00:00:00 --seeds
  0 1 2`; then `$PY -m neural_trade.experiments.lr_range band runs/experiments/lr_range_v2/runs/* --out
  configs/lr_bands_v1.yaml`. D-086 withheld that band; the next one is v3's (below).

**The v3 options** (NT-407; every rule in `runs/experiments/lr_range_v3/SPEC.md`, committed alone in bd9fd577 before
the code, sha256 `b02a7158...` of its LF bytes; NT-404, D-086). Off by default: without them the test is v2's
(`runs/impl_logs/nt-407/defaults_unchanged.txt`). That means bit for bit in eager mode. In graph mode, on the tiny
close-only config, the base commit itself flipped one float32 step between processes (qa-deep on NT-407: step 7 of the
indicator sweep, the Grappler reorder that NT-337 pins). There the branch matched one of the base's two outcomes, so a
graph-mode comparison needs several processes per side. With any of them on, `lr_range.json` names the v3 SPEC and its
sha256 (`spec`, `spec_sha256`), and its `sweep` block adds `other_group`, `curve` and `deterministic_gru`, so a band
never mixes the modes.

- **`--other-group frozen`** (section 2). The optimizer of the group a sweep does not move gets learning rate exactly
  0.0 before every step, through the same traced `train_step`: its slots and step counter advance, its weights cannot
  (every registry optimizer's update is the LR times a finite quantity). After each sweep every variable of the frozen
  group, and every non-trainable weight of the model that is not a metric's variable (the fitted statistics: the
  `TRUNK_INPUT_NORM` and direction-skip standardisations), is compared with its value at the sweep's start, bit for
  bit: `frozen_group_unchanged` and `frozen_check` (the frozen group, changed variables, `max_abs_change`, and
  `swept_max_abs_change`, which says the swept group moved) in the group's summary. A breach is the status
  `frozen_moved`, with no edge. A breach with `max_abs_change` 0 would be a zero whose sign flipped (`-0.0` to
  `+0.0`), the only change an update of LR 0 can make. `fixed_lr_main` / `fixed_lr_indicator` read 0.0.
  - **Metric variables are left out** (NT-414). The variables of the `tf.keras.metrics.Metric` objects the model
    tracks, found by ownership (`experiments/lr_range.py` `metric_variables`: the object that holds the variable, not
    its name), are not compared. One of them is the finite-gradient guard's counter `nonfinite_grad_steps`: it counts
    every step whose update the guard zeroes (a non-finite gradient with a finite loss), so it moves while no weight
    does. lr_range_v3's test 9 read `frozen_moved` for that alone (REPORT F1).
  - `frozen_check` lists them for reading only: `metric_variables` (each labelled `<metric>/<variable>`, such as
    `nonfinite_grad_steps/total:0`), `n_metric_variables` and `metric_variables_changed`. `n_non_trainable` counts
    every non-trainable weight, the metric variables included; `non_trainable_unchanged` and `non_trainable_changed`
    cover the others.
- **`--curve eval`** (sections 2-3). After each step a second traced function computes the objective's `total` on the
  whole training block in inference mode (`training=False`: no dropout, no noise draw), with the weights after that
  step's update, and the number of loss terms whose non-finite mask fired. It changes no state the training reads (the
  weights, both optimizers' slots and counters, the clip-norm variable, the loss weights, the seeded noise generators,
  the step means, the gradient health): it calls the model and the objective, not `test_step`, and puts the per-term
  mask counters back. The objective is called as `test_step` calls it, `vacuum_overflow=None`: at the default
  `VAC_OVERFLOW_FORM` the vacuum-overflow head is exactly 0 in inference mode, so its term would only add a constant;
  under `signal_energy` (NT-126) the head is live there, and the evaluation leaves the term out as `val_loss` does.
  Extra curve columns: `eval_loss`,
  `masked_train` and `masked_eval` (the terms masked in the step and in the evaluation), `ind_logit_move` (the
  largest change of an indicator logit since the sweep's start; exactly 0 in a frozen main sweep), `eval_seconds`;
  `seconds` is the training step's own, and `smoothed` is of `eval_loss`. The rules: the sweep diverges at the first
  step whose training loss is not finite (`non_finite_train`), whose evaluation is not finite (`non_finite`; both from
  step 0), whose evaluation masked a term (`masked`, from step 1), or whose smoothed evaluation rises past `m + 3|m|`
  (`rise`); `rebound` is the largest rise of the smoothed curve after its minimum, as a fraction of `s_0`. Statuses,
  the first that applies: `frozen_moved`, `masked_at_start`, `diverged_at_start`, `no_descent`, `min_at_end`,
  `plateau` (no divergence, a minimum before the top, `rebound < 0.01`), `ok`. Only `ok` gives a lower edge. Timing
  adds `first_eval_s` (with the evaluation's trace), `sec_per_eval` and `eval_trace_s`; per group `sec_per_eval`,
  `ind_logit_move_at_min` and `ind_logit_move_at_configured` (at `k_configured_indicator`, the grid step nearest the
  configured indicator LR). The group summaries' `seconds`, `sec_per_step` and `sec_per_eval` are wall time, like
  `timing`.
- **`--pair-seeds`** runs the i-th slice with the i-th seed only (as many seeds as slices), not every pair.
- **`band --rule v3`** (sections 5-6): `python -m neural_trade.experiments.lr_range band <run dirs> --rule v3 --out
  configs/lr_bands_v2.yaml`. Per group, with n the tests and `j = max {j >= 1 : P(Bin(n, 1/2) <= j - 1) <= 0.025}`
  (12 tests: j = 3): `lower_edge_bound` (`L*`) is the j-th smallest lower edge, a test without one counting as minus
  infinity (null when at least j tests give none), and `upper_edge_bound` (`U*`) the j-th largest upper edge, a
  censored test or one without one counting as plus infinity; at full precision, each with its step index
  (`*_bound_k`), the status counts, every test's record, `j`, `level` (`P(Bin(n, 1/2) <= j - 1)`) and v2's medians
  for reading only. The file has `version: 2`, the v3 SPEC and its sha256, and the rule block (`kind:
  order_statistic`, `alpha`, `margin_steps: 1.5`, `steps_per_decade`: the sweeps' grid); its groups have no `lower`
  or `upper` key. The preflight reads it by its `version: 2` and applies the rule (NT-404 point 3: "Part 4" of the
  preflight above). It refuses (exit 2) tests of different identities or sweep settings, two tests on one slice,
  fewer than 6 tests, and writing over a measured file. v2's `band` (the default rule) refuses a mix of the other group
  configured and frozen, or of the two curves.
- **The band identity** (`training/preflight.py` `lr_band_identity`) also leaves out a field of `LR_BAND_OLD_VALUES`
  while it holds its old-behaviour value (`INDICATOR_RATIO_FLOOR: 0`, `WINDOW_NORMALIZER: window_relative`), so a field
  added later at a default that changes nothing keeps a measured band's identity, and the same field at another value
  changes it. A new Config field must be classified (`tests/test_lr_band_identity.py` fails until it is): a row in
  `LR_BAND_OLD_VALUES` with its old-behaviour default, `LR_BAND_EXCLUDED`, or hashed on purpose. A table value never
  changes; when the field's default changes, the old value also goes to `STORED_CONFIG_FILL` (the test checks that
  they agree). Today's default identity is `7dce833ad9a3a9b5`; v2's `0c2119911b2b35b9` is not reproduced (it hashed
  `WINDOW_NORMALIZER`), and D-086 withheld v2's band.
- **The v3 measurement** (section 7) uses `--other-group frozen --curve eval --set DETERMINISTIC_GRU=true`, the 12
  slices of its table with `--pair-seeds`, and the stop rules S1-S3; its commands are in the SPEC.
- **Cost on the CPU** (the tiny close-only config, graph mode, `runs/impl_logs/nt-407/`): the evaluation's trace
  about 2 s, then about 0.12 s per evaluation against about 0.11 s per training step.

### Frozen sweep scripts

What exists today (one GPU job at a time; `ablate.py` and `direction_experiments.py` resume,
`gate_run.py` overwrites):

- `scripts/ablate.py`: a fixed grid over the physics terms, judged by `configs/ablation_criteria.yaml`
  (D-003; the v1 grid stays the record under those criteria).
- `scripts/direction_experiments.py`: named direction variants on the dev folds -3 / -2.
- `scripts/gate_run.py` with `scripts/check_gates.py` and `scripts/backtest_gate.py`: single named
  runs judged against the M1-M4 gates.

None of them is a search (use `neural-trade sweep`, above). They
belong to the frozen set (D-023): they stay runnable as history and are replaced by the experiment
engine (NT-026: scenario and sweep specs, a resumable runner, one run store with an sqlite index, one
scorer), the sweeps (NT-030: quick mode, about 5 minutes for the whole sweep, and Optuna mode;
`neural-trade sweep`) and the leaderboard
(NT-031: dev-fold net Sharpe after costs, guard-rails, test columns shown but never ranking;
`neural-trade leaderboard`). Their commands are documented here when they land. The Optuna studies
and the run index live in the repo (on D: after the move, D-030).

### Long jobs (longer than the 10-minute tool timeout)

- Use only resumable harnesses: the experiment engine (`neural-trade scenario run SPEC` resumes per
  cell; "Experiment engine" in this file) for new work; the frozen `scripts/ablate.py` and
  `scripts/direction_experiments.py` only to reproduce history (D-023).
- Launch detached so the job survives the session, with its log next to its outputs, e.g. from the
  pinned worktree: `nohup env PYTHONPATH=D:/nt/nt_exp_<name>/src $PY scripts/ablate.py ... > <out>/logs/run.log 2>&1 &`
  (Git Bash), and record in STATUS: what runs, where its log is, how to check it (`ablate.py --dry-run`
  lists pending cells), and how to resume.
- The next session checks the job first (STATUS), resumes it if it died, and never starts another
  GPU job next to it beyond what the GPU rules above allow.

### Long runs (notebook 08, NT-082)

One long engine run launched and tracked from a notebook; today the 360-day run of D-040,
`configs/scenarios/long_360d.yaml` (fold -2 on `Bitcoin_BTCUSDT.csv`, the machine-local long history;
`SHUFFLE_BUFFER: 0`, a full reshuffle of the training block every epoch). Code:
`src/neural_trade/notebook/longrun.py`.

- **Launch** (GPU rules above first): open `notebooks/08_long_run.ipynb`, set `LAUNCH = True`, run the
  launch cell once. Or from Python: `launch("configs/scenarios/long_360d.yaml", "runs", root=".")`. It
  starts `python -m neural_trade.cli scenario run <spec> --store runs` detached (Windows:
  DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP; it survives the kernel and VS Code closing) in the
  repository root, with this checkout's `src` first on PYTHONPATH and without CUDA_VISIBLE_DEVICES. It
  refuses while a cell of the scenario is running (no result.json and a progress file changed in the
  last 15 minutes, or the last launch's process alive) and once the cell is done (failed too, unless
  `retry_failed=True`). The CLI works as well: `$PY -m neural_trade.cli scenario run
  configs/scenarios/long_360d.yaml`, launched detached as in "Long jobs".
- **Where things are:** the log and the pid file of each launch:
  `runs/scenarios/<name>/launch/<UTC>.log` and `<UTC>.pid.json` (pid, command, log); the cell:
  `runs/scenarios/<name>/<run id>-<cell>/` (status.json, metrics.jsonl, training_log.csv, then
  result.json and eval_report_dev.md).
- **Watch:** re-run notebook 08's monitor cell (`show_progress(progress(SPEC, STORE, root=ROOT))`): state
  (not started / running / stalled: no update for max(3 x the median epoch, 30 min) / done / failed),
  epochs, elapsed, an ETA estimate, learning rate, best validation loss, figures, a GPU snapshot and the
  log's last 20 lines.
- **Stop:** `taskkill /PID <pid> /T /F` (the pid from the pid file or the monitor cell), or
  `longrun.stop(pid)`. The cell stays without result.json (`incomplete`); launching again trains it anew
  into a new directory.

## Notebooks

Workflow and rules: [scripts/notebooks/README.md](../scripts/notebooks/README.md). In short:

```bash
$PY scripts/notebooks/build.py [NN]        # regenerate from the generator (edit notebooks only there)
$PY scripts/notebooks/build.py --check     # drift check: committed notebooks == generator
$PY scripts/notebooks/execute.py [NN]      # execute in place; 01 trains a NEW run on the GPU (~5 min)
$PY scripts/notebooks/check.py             # must print "all clean" (also: missing figures, unbound names)
$PY scripts/notebooks/render.py [NN]       # PNGs (Windows + Edge); then open and LOOK at every one
```

Notebooks 02-05 read the newest notebook/CLI run, never an engine cell: `pick_run`
(`src/neural_trade/notebook/runs.py`) takes the newest directory under `runs/` that has
`artifacts/weights.h5`, skipping `runs/scenarios/` and any run whose meta.json has an `engine`
section (NT-026). Weights are not committed (a
run's light files are: "Run directories in git" above), so in a fresh clone 02-04 fail with a clear
message until 01 has trained. The run a new execution of 01 creates is committed with the executed
notebooks (`check_run_evidence.py --list-untracked`). Notebook 06
(NT-034) launches nothing when executed: it reads the run store.

The notebooks persist and evolve (D-028): 00-05 keep their numbers and roles and are updated through
`build.py` in the same item that changes what they show; new views get new notebooks (planned: 06
control panel, NT-034; 07 discovered indicators, NT-043). Every figure follows D-014, the new views
included.

## Traps on this machine

- **Memory: the commit limit (2026-12-03 night).**
  - Windows caps committed memory at about 80 GB: 64 GB of RAM plus the paging file. Free RAM can look ample while
    commits fail.
  - Each TF process commits 2-3.5 GB. A fast suite at `-n 8` commits about 17-20 GB. `tests/test_preflight_configs.py`
    starts two census subprocesses per test, and a census calibration runs one process per draw.
  - With several agents running at once, the limit was hit. The failures were `ResourceExhaustedError` or
    `_ArrayMemoryError`, "paging file too small" (Файл подкачки слишком мал) at DLL load, and exit codes 3221225477
    (0xC0000005) or 3221225725 (0xC00000FD) from census subprocesses.
  - Such a failure is infrastructure, not a result: re-run the test alone. The training preflight classifies these
    failures itself, retries the census once and never caches them (NT-365, NT-381; "When the machine kills the
    census").
  - **The check is a tool now (NT-169, NT-428).** Before a test run, a golden run, a census or a GPU cell, ask
    `scripts/machine_gate.py` ("Tests, lint, coverage, docs"; GPU rules, "The launch gate for a GPU cell"). It reads
    the commit charge, C:, our heavy processes and the running cells, and counts what recent starts will still take.
    A full suite takes the suite lock by itself. The hand checks below are the incident history; the numbers they
    gave are the gate's constants.
  - By hand, only when the gate cannot run: `$o=Get-CimInstance Win32_OperatingSystem;
    ($o.TotalVirtualMemorySize-$o.FreeVirtualMemory)/1MB` gives the GB used.
  - Under load, run the census tests apart from the suite at `-n 2`.
  - `scripts/golden_run.py` runs the preflight, which starts about 6 census subprocesses of about 2 GB each. Four golden
    verifies at once hit the limit (QA of NT-355, 2026-12-04): run golden verifies one at a time.
  - **Four agents at once filled C: (2026-12-04, 18:50).** Two implementers, a QA and an experimenter each ran
    suites, censuses or a golden run. The commit charge reached 85 of 98 GB, the page file grew to about 35 GB, and
    C: fell to 0.24 GB free, so any program on the machine could start failing. The lead stopped the agents and
    killed their processes: the commit fell to 32 GB and C: had 17.4 GB free. Since then:
    - at most two agents run TensorFlow work (suites, censuses, golden runs, training) at once;
    - before a full suite, a golden run or a census, an agent checks that the commit charge is under 45 GB and that
      C: has at least 10 GB free (`(Get-PSDrive C).Free/1GB` in PowerShell).
  - **The 45 GB gate did not foresee the suite's own peak: C: at 0.2 GB twice more (2026-12-05).** Two agents at a time
    and the 45 GB gate both held, and C: still fell to 0.2 GB free, at 10:34 and 12:24 local (NT-337's
    `runs/impl_logs/nt-337/machine_state.log`):
    - 10:34: commit 84.6 GB. A GPU scenario run held 19.4 GB of commit, a fast suite at `-n 8` held 8 workers of about
      2.5 GB each, and a preflight maths subprocess held 4 GB.
    - 12:24: a slow suite at `-n 8`, started when the gate read 43.2 GB, took the commit to 90 GB within 7 minutes,
      beside the same kind of GPU run. Its agent stopped it at once.
    - The gate reads the commit before a step, not the step's own peak: about 20 GB for the fast suite and about 40 GB
      for the slow suite at `-n 8`, about 20 GB for one GPU training process, which also grows while it loads its data.
    - **Since then:** start a full suite (fast or slow, `-n 8`) only when the commit is under **35 GB**, C: has at least
      10 GB free and no other `pytest ... -n` run is on the machine. Run the slow suite at `-n 8` only when no GPU
      training runs, otherwise at `-n 3`. An experimenter launches a GPU cell only while no full suite runs. The 45 GB
      figure above still applies to a single census or golden run. (Since NT-169 the gate applies these rules: a
      suite starts below 35 GB, a census or a golden run below 55 GB with its own memory reserved.)
  - **A quiet window needs a gate that sees the job (2026-12-05).** During NT-329's GPU timing, another agent's fast suite
    ran for about 75 s. Its gate looked for processes matching `lr-range`, while the measurement ran in process under
    `runs/experiments/lr_range_v2/driver.py`, and a quoting bug made the failed query count as "none running". Gate a
    quiet window on a lock file that the job writes or on GPU use (`nvidia-smi` sm and fb), not on a process name, and
    treat a failed check as "busy". (Since NT-169: hold the window with `machine_gate.py hold --kind quiet -- <command>`;
    while it is held the gate refuses every other start.)
  - **Starts in the same seconds (2026-12-23, 02:01-02:03 and 02:13-02:15).** A scratch gate checked the commit charge
    before each start. Several test runs asked within the same seconds, beside a GPU cell that had started less than 4
    minutes before and was still growing to about 25 GB. Each run read the commit before the others had taken memory.
    The commit reached 90 and then 94.7 GB, and C: fell to 2.7 and then 0.6 GB free. Since then the gate decides under
    an OS lock, gives one GO per 60 s and reserves what each recent start and each running cell will still take
    (`scripts/machine_gate.py`, `tests/test_machine_gate.py`).
  - GPU studies are hit too: 3 of NT-370's 24 GPU runs trained to the end and then failed in scoring with a
    MemoryError while other agents' suites ran (2026-12-04). A memory guard before each launch (50 GB) reduced
    this but did not prevent it.
- **Below-normal priority means the efficiency cores only (2026-12-23, measured by the second session at 11:02).** On this
  processor (i9-13900F) logical processors 0-15 are the 8 fast cores and 16-31 the 16 efficiency cores. A busy process
  at normal priority ran on the fast cores in every sample, the same process below normal in none.
  - More than about 12 such processes starve the efficiency cores, and whatever else Windows puts there waits. From 10:26
    to 11:02, 16 to 24 of them held those cores at 100% while the total load read 60%: a headless Edge did not open its
    port in 90 s, a Python import took over 100 s, and a Chrome launch passed its limit of 180 s.
  - Pin some of them to the fast cores (`ProcessorAffinity`) and leave a few processors of each kind free. A test or a
    browser that times out beside such a load says nothing about the code: run it again.
- **Concurrent training (NT-035, 2026-09-29; NT-422):** the allowed N is recorded per layout in
  `runs/experiments/gpu_measurements_v1/parallel_by_layout.json`. The reference layout keeps NT-035's record (at most
  3 training processes at once, `parallel_n.json`; with 4, one crashed with 0xC00000FD and the rest ran at half speed),
  measured before D-047. **On the Binance timed layout, one cell at a time** (NT-356, 2026-12-08,
  `runs/experiments/monitor_v5/REPORT.md` deviation 1): each TensorFlow process grows a 9,404 MB pool (9,435 MiB per
  cell measured alone), two over-fill the 12,282 MiB card with no out-of-memory error, and each runs at about half
  speed. The sweep refuses N cells that do not fit the card and watches the step rate while they run (GPU rules,
  "Parallel sweep trials" points 4-6); a study driver of its own that runs cells in parallel must apply the same two
  checks (`experiments/gpu_parallel.py`: `memory_check`, `StepRateWatch`), not only error signatures, and start each
  cell with `NT_PARALLEL_CELLS=<cells at once>` so its run record carries the mark (NT-425, point 6). Each launch goes
  through the machine gate's cell hold (GPU rules, "The launch gate for a GPU cell", NT-428).
- **Determinism:** `TF_DETERMINISTIC_OPS=1`, set by `import neural_trade`, already enables op determinism in TF 2.10 (`enable_op_determinism()` adds nothing); same-seed GPU runs still differ (NT-074). A GPU-free check can read a median sm of about 40% from the desktop alone: judge by fb (memory).

- **CUDA on Windows.** TF 2.10 finds CUDA 11.2 / cuDNN 8.1 only through PATH. `import
  neural_trade` before `tensorflow` adds the env's DLL folders; a script that imports TensorFlow
  first trains on the CPU with only a log line. Opt out: `NEURAL_TRADE_NO_DLL_PATH=1`.
- **`CUDA_VISIBLE_DEVICES=-1`** for tests and CPU scripts (TF then logs `CUDA_ERROR_NO_DEVICE`:
  expected). Never for real training or for executing notebook 01.
- **`ptxas.exe ... CreateProcess failed`** lines are harmless. Some GPU kernels are compiled just in time by TF's own
  MLIR kernel generator (not XLA), which needs ptxas, so they fail here (e.g. int64 FloorMod: "JIT compilation
  failed"). Pin such ops to `/CPU:0`. `tests/test_cpu_pins_nt354.py` reads the device of every integer mod op but
  int32 in the traced training step and fails on an unpinned one (NT-354).
- **Two more GPU-only failures, read from the traced step by the same test file (NT-354 repair round 1).**
  - Under `TF_DETERMINISTIC_OPS=1` some GPU kernels raise `UnimplementedError`, for example UnsortedSegmentSum, which
    is the gradient of a gather, and a fused batch-norm gradient with training off. The list is the build's own
    messages (`runs/impl_logs/nt-354/round1/det/`).
  - On the GPU, Grappler swaps a Keras GRU or LSTM call for cuDNN. A While, If or Case that takes that call's
    outputs then gets the wrong types ("function_optimizer failed ... incompatible with expected variant"). Keep a
    recurrent layer's forward pass and its gradient in one function: `tape.jacobian` over a GRU model breaks this.
- **Concurrent training processes.** Training is kernel-launch bound (~0.1 s/step); two TF processes
  were seen to give no extra throughput and can page to system RAM. This is not yet measured
  systematically: NT-035's throughput test decides whether N > 1 ever helps (GPU rules above). Never
  touch the owner's Docker/WSL GPU work.
- **GPU runs are not bit-reproducible** (`TF_DETERMINISTIC_OPS=1` is set, still): a same-config
  re-run moved per-horizon AUC by 0.01-0.06 (`runs/experiments/direction_v1/REPORT.md`). Compare
  settings over several seeds, never on one run. `import neural_trade` sets `TF_DETERMINISTIC_OPS=1`
  for every run (`src/neural_trade/__init__.py:26`). The opt-in deterministic mode of D-025 is
  `seed_everything(seed, deterministic=True)`, which calls `enable_op_determinism()`
  (`src/neural_trade/utils/seeding.py:32`); comparison studies use it only after NT-035's speed test.
- **Disk.** C: is nearly full (the owner's Docker WSL image, ~116 GB; never touch it). Large
  scratch and renders go to D:. Delete your own scratch when done.
- **Editable install.** `neural_trade` imports from the main checkout's `src/` (after the move, the
  D: copy's). In a worktree (including `../neural_trade_gates` and `../neural_trade_ablation`, both at
  6dec27a), put the worktree's `src` first on `PYTHONPATH` for ad-hoc scripts. pytest and `scripts/notebooks/*` put
  `src` on their own path, but a test that starts a subprocess needs `PYTHONPATH` exported (6 such tests fail without
  it while the editable install points at the old path).
- **Stale root files.** `MODEL_PATH` / `SCALER_PATH` default to repo-root files; old local copies
  exist there (gitignored). Real runs write into `runs/<id>/` through RunContext. NT-028 removes,
  under D-029, the defaults that write new files there; the existing root files are listed for the
  owner and not deleted (models and data need the owner). A run without RunContext loads
  `MODEL_PATH` from the working directory when the file exists, and without `force` it skips
  training (`src/neural_trade/training/trainer.py:365-377`); NT-049 fixes this silent warm start.
- **Served epoch.** The trainer serves the best-validation epoch (D-011). Gate runs m1a-m6 and
  the 84 ablation runs predate this and were scored on their last epoch.
- **beta = 0.** When a horizon's delta-shrinkage beta is 0, its served delta is 0 on every bar:
  judge the price heads on the raw deltas (`raw_delta=...`); reports print n/a for served stats.
- **`compare_runs('runs/*')`** raises on an unscored run: pass `skip_unscored=True`.
- **Bash heredocs** with nested quotes break easily in this shell: write scripts with the Write
  tool and run them.
- **Another session may be working** in the same checkout. Check `git status -sb` and
  `git log -3` before editing; give parallel implementers separate worktrees.
- **Before a worktree is removed** (`git worktree remove`): the command refuses modified and untracked files, but it
  deletes ignored ones without a word (weights, caches, run directories). So first:
  - `git log --oneline remediation/plan..nt-<id>` is empty: on 2026-12-23 two commits with corrections made after QA
    (`nt-382`, `nt-434`) had been left out of the merges;
  - `git -C <worktree> status --short --ignored` shows nothing that must stay.
- **Deleting anything** follows D-029: only what is both stale and without any effect, with the
  evidence. Runs, data and remote branches need the owner.
- **`LOSS_NAME=pnl_utility` (NT-087) demeans its volatility-scaled return per BATCH, not per
  training block.** This equals block demeaning only under a full reshuffle (`SHUFFLE_BUFFER: 0`,
  the P&L micro loop's E2 scenario setting). With the default `SHUFFLE_BUFFER` (2048, a partial,
  order-preserving shuffle) a training batch tracks local drift instead of the block mean, and
  validation/test batches are never shuffled at all, so `val_loss`'s demeaning basis differs from
  training's under that objective. Set `SHUFFLE_BUFFER: 0` for any run or study that uses
  `pnl_utility`.
- **`pnl_utility`'s sigma and a bad window (NT-090).** With today's `PNL_SIGMA_SOURCE: realized_vol`, sigma is the
  input window's step-return sd times sqrt(h), floored at 0.1 x the horizon's typical sigma,
  `pred_scale * sqrt(h / mean(HORIZON_STEPS)) / last_close` (`PNL_SIGMA_FLOOR_FRACTION` in `losses/functions.py`;
  before NT-090 an absolute 1e-6). The floor binds only on flat or near-flat windows: on the bundled file's 43,420
  windows the smallest realised/typical ratio is 0.164 (`runs/impl_logs/nt-126/sigma_ratio_probe.txt`). Under
  `PNL_SIGMA_SOURCE: model` the same floor is about 10 times the bound of the default `VAR_FLOOR` at the mean horizon,
  so it binds where the variance head is below `0.01 h / mean(HORIZON_STEPS)` (scaled units^2). A window whose sigma
  cannot be measured (a non-finite bar, step return or step sd) or whose forward return is not finite adds 0 and no
  gradient, and the batch mean of `r~` leaves it out; `STRICT_LOSS_MASKS` lifts that rule. `Config.validate` refuses
  `pnl_utility` with `PNL_SIGMA_SOURCE: realized_vol` under `WINDOW_NORMALIZER: per_lag_standard`, whose window the
  objective cannot turn back into prices.

## Move to D: (D-030; done 2026-09-28, steps 1-6; step 7 waits for the owner)

The project moved from `C:/Users/Step/Documents/neural_trade` to `D:/neural_trade` on 2026-09-28
(robocopy: 2,161 files, 754 MB, 0 failed; the two worktrees 277 and 276 files; `git worktree repair`
done; editable install re-pointed; 697 fast tests passed in 3:28 on D:; `build.py --check` and
`check.py` clean; the Claude memory copied to `~/.claude/projects/d--neural-trade/memory/`). The conda
env stays where it is (`$PY` does not change). The steps, for the record and for a future move:

1. **Quiet.** No job writes into `runs/` (STATUS, GPU check above); `git status -sb` shows a clean
   tree (a run's light files are tracked, "Run directories in git"); the branch is pushed.
2. **Copy, do not clone.** The gitignored run files (weights, scalers, experiment logs) and the
   gitignored data (`Bitcoin_BTCUSDT.csv`) must come along. In PowerShell:
   `robocopy C:\Users\Step\Documents\neural_trade D:\neural_trade /E /COPY:DAT /R:1 /W:1`, and the
   same for `neural_trade_gates` and `neural_trade_ablation` to `D:\neural_trade_gates` and
   `D:\neural_trade_ablation` (robocopy exit codes below 8 mean success). Compare file counts and
   total size of source and copy.
3. **Repair the worktree links.** From `D:/neural_trade`:
   `git worktree repair D:/neural_trade_gates D:/neural_trade_ablation`, then `git worktree list`
   shows the three D: paths (the main checkout on `remediation/plan`, both worktrees at 6dec27a).
4. **Re-point the editable install** (owner-approved env change): from `D:/neural_trade`,
   `$PY -m pip install --no-deps -e .`; then
   `CUDA_VISIBLE_DEVICES=-1 $PY -c "import neural_trade; print(neural_trade.__file__)"` prints a
   `D:/neural_trade/src` path.
5. **Carry the Claude memory.** Copy `C:/Users/Step/.claude/projects/c--Users-Step-Documents-neural-trade/memory/`
   into the project folder Claude Code uses for `D:/neural_trade` (the folder name is the path with
   `:`, `/`, `\` and `_` replaced by `-`, e.g. `d--neural-trade`; the drive letter's case follows how
   the folder is opened, so check which folder the first session at D: creates). Update memory
   entries that name the C: path.
6. **Verify on D:.** `git status -sb` and `git log --oneline -3` match the C: copy; the fast suite
   passes; `$PY -m ruff check src tests scripts` is clean; `$PY scripts/notebooks/build.py --check`
   and `$PY scripts/notebooks/check.py` pass. Record the result lines in STATUS.
7. **Owner confirms** (open as of 2026-09-28). The owner reopens VS Code at `D:/neural_trade`. After
   the owner confirms the D: copy works, the lead deletes the C: copy (repo and both worktrees) only
   on the owner's explicit go-ahead. NT-009 closes then. Until then, never work in the C: copy
   (CLAUDE.md start step 2).

**Path history:** C:/Users/Step/Documents/neural_trade, then `D:/neural_trade` (2026-09-28), then `D:/nt/neural_trade`
(by 2026-10-06, D-058), then `D:/Разобрать/nt/neural_trade` (2026-11-27, D-069; question A). After the first move, the
header of this file and the machine-local memory named `D:/neural_trade`; the
relative worktree paths (`../neural_trade_gates`) and `$PY` keep working unchanged. Scratch, QA and
experiment worktrees stay where they are (`D:/nt_qa/`, `D:/nt/nt_exp_<name>`). The C: disk trap stays:
the Docker image is still there.
