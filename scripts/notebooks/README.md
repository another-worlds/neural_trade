# Notebook tooling

The notebooks in `notebooks/` are **generated** by `build.py`, **executed in place** on their real
defaults, and **committed with their outputs** (the outputs of the last real run), so they can be read
without a kernel. The scripts here are the only way to change them.

Notebooks: `00_data_and_splits`, `01_train_and_monitor` (trains a run), `02_backtest`, `03_signals_and_trades`, `04_diagnostics`, `05_compare_runs`, `06_control_panel` (the control panel, NT-034, D-023: widgets choose a scenario, a search space and a mode, launch or resume a sweep through the same `Sweep` code as `neural-trade sweep`, show a leaderboard that refreshes while the sweep runs and compare rows; executing it top to bottom reads the run store and **starts nothing**, only the Launch button does, after a printed estimate and, above `CONFIRM_GPU_HOURS`, a Confirm button; with no sweep in the store it says *no sweep yet*; reads no run directory, so it can be executed at any time), `07_discovered_indicators` (the learned indicators on price against their textbook periods, the base periods over training, every family's periods, the applied periods across the windows and the permutation importance; like 02-05 it reads the newest run), `08_long_run` (launches and tracks the 360-day run of `configs/scenarios/long_360d.yaml`, D-040; with `LAUNCH = False`, the default, executing it starts nothing and only shows the run's state, so the routine may execute it at any time; re-run its monitor cell to refresh), `09_candidate_run` (one saved run's summary, training record, fit evaluation and backtest, read from its own saved files - config, metrics, evaluation report, saved prediction blocks - so it needs neither the training CSV nor a fresh inference pass; the default `RUN_DIR` is candidate C1, `configs/candidates/README.md`), `10_live_training_panel` (the live training panel, NT-328, D-074: losses per term, gradients and the learning rate, saturation, the distributions of P(up) and sigma, validation against the simple baselines and the training monitor's alarms with each alarm's hint; it attaches to any run directory, finished or still training, by `RUN_DIR` or the newest notebook run, and redraws while the run trains; `LAUNCH = False`, the default, starts nothing, so the routine may execute it at any time; a run it starts itself gets Pause / Resume / Stop; the cells after the panel are a static record of the run).

| Script | What it does |
| --- | --- |
| `build.py` | Generates the notebooks from the cell lists in it. **Edit notebooks here, never by hand.** `--out DIR` writes elsewhere; `--check` exits 1 when `notebooks/` differs from it. |
| `execute.py` | Executes notebooks in place: kernel `python3`, cwd `notebooks/`, this checkout's `src/` first on `PYTHONPATH`, 7200 s per cell. Prints `[nb] name: OK/ERROR (secs)` and exits 1 on an error. `--no-store-widget-state` leaves the widget state out (the default stores it). |
| `check.py` | Reads the saved notebooks and lists, per notebook: size, figures, errors, stderr, empty panels and unexecuted cells, in the code cells' outputs **and in the widgets' saved state** (`metadata.widgets`: what a button callback or a background thread wrote into an `Output` widget; a failure there never reaches a cell). It also reads the code: a cell whose code surely calls `.show()` N times (top-level calls, or in a `with` block; not under `if`, a loop, `try` or a function) must hold at least N saved figures (NT-138), and no cell may read a name that no earlier cell binds (`notebook_names.py`, NT-343; a function body needs a binding anywhere in the notebook; the scoping rules are in its docstring). It exits 1 if any of these is found, or if a notebook is larger than 5 MB (`MAX_BYTES` = 5,000,000 bytes, the per-notebook limit of D-013). |
| `notebook_names.py` | `undefined_names(cells)`: the names a notebook reads before it binds them, with cell and line. `check.py` runs it on the saved notebooks and `tests/test_notebook_names.py` on what `build.py` generates. |
| `render.py` | Renders every saved figure, plus the training-health HTML, to PNG in ONE headless Edge driven over its DevTools protocol (NT-462; `--per-figure` for the old one browser per figure, also its automatic fallback), and prints a manifest. **Windows + Microsoft Edge only.** |

Run everything from the repository root with the `nt` environment's Python:

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python      # or: conda activate nt, then python
export PYTHONIOENCODING=utf-8                    # the console code page is cp1251
```

Notebook names are full names (`04_diagnostics`) or number prefixes (`04`). With no names, a script
works on all of them.

## The workflow

1. **Edit `scripts/notebooks/build.py`**, in the cell lists (`data`, `train`, `backtest`, `signals_nb`,
   `diag`, `compare`, `control_panel`, `discovered`, `long_run`, `candidate_run`, `live_panel`). Keep the cells thin: put logic in `neural_trade` (tested there) and call it from
   a cell. No `def`, `class` or `lambda` in a cell (`tests/test_notebooks_thin.py`). The first code cell
   of each notebook has the tag `parameters`.
2. **Build** only the notebooks you changed. A build writes the notebook without outputs.
   ```bash
   $PY scripts/notebooks/build.py 04
   ```
3. **Execute on the real defaults**, not on small overrides:
   ```bash
   $PY scripts/notebooks/execute.py 04        # one notebook
   $PY scripts/notebooks/execute.py           # all, in file order (00 -> 08)
   ```
   `01_train_and_monitor` trains a **new run** on the GPU (about 5 minutes). 02-05 read the newest
   run under `runs/` (`pick_run`), so execute 01 first when the model, the training or the evaluation
   changed. Engine cells (scenario or sweep runs under `runs/scenarios/`, NT-026) are kept out of that
   default, and so are study runs (`runs/experiments/**`, `runs/ablations/**`), so 02-07 always show the newest
   notebook or CLI run (D-013, NT-167); set `RUN_DIR` to load an engine or study run.
   Rules for 01:
   - Do not set `CUDA_VISIBLE_DEVICES=-1`, or it trains on the CPU and takes much longer.
   - Run one training at a time, and not while another training uses the GPU: the GPU is launch-bound,
     so parallel runs are slower.

   A failed notebook is saved with the traceback in the failing cell, and the script stops.
4. **Check**. It must print `all clean` and exit 0:
   ```bash
   $PY scripts/notebooks/check.py
   ```
   A notebook over 5 MB fails with `TOO LARGE` next to its name: make its outputs smaller (in `build.py`
   or the plotting code its cells call), then rebuild and execute it again.
5. **Render, then LOOK at every figure**:
   ```bash
   $PY scripts/notebooks/render.py            # or: render.py 04 --out D:/nb_png
   ```
   Open every PNG in the printed manifest. An agent reads each path with its image-reading tool. Compare
   each figure with the markdown above its cell. Look for:
   - empty, clipped or overlapping panels, and legends that cover data;
   - wrong units or scales;
   - `n/a` where a number belongs;
   - numbers that disagree with the tables;
   - a verdict the figure does not support.

   `check.py` finds only broken figures. A figure that is drawn but wrong needs someone to look at it.
6. **Test** (fast), then the full suite:
   ```bash
   $PY -m pytest tests/test_notebook_tooling.py tests/test_notebooks_thin.py -q
   ```
7. **Commit `build.py` together with the executed notebooks (with outputs) and the light files of the
   run they show** (NT-010: `$PY scripts/check_run_evidence.py --list-untracked | git add
   --pathspec-from-file=-`; otherwise `tests/test_run_evidence.py` fails). In the message, say which
   run the outputs come from (run id, served epoch) and what the check found (figures, errors, stderr,
   empty panels).

## Rules

- **Each figure has one home notebook** (D-028, NT-045). 00 the data and splits; 01 the training record (health
  tiles, training dashboard, direction detail, loss terms, batch loss) and the run's evaluation report; 02 the
  backtest of the whole block (trading dashboard, per-trade analytics, every strategy against its null); 03 a
  window of the block (the dashboard up close) and the trade tables; 04 the heads (direction, price, variance,
  confidence and coherence analytics, their tables) and the calibration explorer; 05 the run comparison and the
  ablation; 06 the control panel; 07 every indicator figure (the price view, `indicator_evolution`,
  `indicator_family_periods`, `indicator_applied_periods`, the summary, the importance); 08 the long run; 09 one
  candidate run from its saved files; 10 the live training panel. A notebook that gives a figure up links to its
  home in a markdown cell. `tests/test_notebook_figure_homes.py` reads the cells `build.py` generates and fails
  when a figure or table is drawn in two notebooks, by any route (a `Visualizations` key, a figure function, a
  session, explorer or panel method, a widget); its `EXCEPTIONS` list the few that stay in two places, each with
  its reason (09's candidate run, 08's long run, 03's window, 04's re-scored report). A new call in a cell must be
  classified there (`ROUTES` or `NOT_A_VIEW`).
- **Never commit a hand-edited notebook.** `tests/test_notebook_tooling.py` compares each committed
  notebook's cells (type, source, tags) with what `build.py` generates. Outputs are not compared. A
  change made in Jupyter fails that test and is lost at the next build. Move the change into `build.py`.
  To check for drift without the tests, run `build.py --check`.
- **Keep the outputs.** Notebooks are committed with their outputs (D-013). There is no nbstripout filter
  or hook in this repo, and none may be added: `nbstripout --install` would strip the outputs at `git add`.
  To confirm, `git config --get filter.nbstripout.clean` must print nothing.
- **Interactive controls work only with a running kernel.** In the saved file, each widget cell is
  followed by a static copy of its first result, and a reader without a kernel sees that copy.
- **Disk.** C: is nearly full. When C: has less than 5 GB free, `render.py` writes to
  `D:/neural_trade_renders`; otherwise it writes to `<system temp>/neural_trade_renders`. Delete that
  folder when you are done. Each new render replaces the PNGs of the previous one.
- **Worktrees.** `execute.py` and `check.py` use the checkout's own `src/`, not the editable install's.
  The kernel starts in the checkout's `notebooks/`, so `../runs` is that checkout's runs folder. In a
  fresh worktree it holds the tracked light files of past runs but no weights, so no run is servable
  there until 01 trains.
- **Never execute in tests.** The fast tests only read files. `test_all_notebooks_execute` in
  `tests/test_notebooks_thin.py` executes the notebooks on synthetic bars into a temp folder (marked
  `slow`). It never writes to `notebooks/`.
