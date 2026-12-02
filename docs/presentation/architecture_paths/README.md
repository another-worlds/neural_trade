# Architecture paths page (2026-12-01, extended 2026-12-02)

`presentations/6_architecture_paths.html`, in Russian. The owner asked for reasoning on how to rework or modernise
the original attention-GRU, "в формате секции №3". On 2026-12-02 the owner asked to finish the page, which the night
session had interrupted, and to add "вилку от минимума(1) до максимума проверок: какие drawback'и в каждом случае".
The page has ten parts:

- 4.1 a depth slider over the original network (levels 0-4);
- 4.2 a warm-indicator demo (pure arithmetic: the weight of the start value in a windowed EMA);
- 4.3 anchor plus correction;
- 4.4 expected effects and cost per level (labelled estimates, with the measured references);
- 4.5 the reworked network;
- 4.6 the component × level map;
- 4.7 take / check / do-not-take cards;
- 4.8 the recommended path with gates, with each step's status after the night of 2026-12-01/02;
- 4.9 the owner's precomputed EMA bank (NT-321, negative);
- 4.10 the fork of checks: 1, 2, 5, 10 or 25 gates between today's network and level 4, each with its GPU hours,
  fresh folds, changes between gates, pros and cons;

and then the owner's question D.

## The code panel of 4.1 (owner request 2026-12-02)

The owner asked for "псевдокод и сниппеты реального кода при нажатии на элемент диаграммы … 4.1, от 0 до 4" as a
preliminary analysis.
- **Clicks.** A click on a block of 4.1's diagram, or on a new component in its side panel, opens a panel with one tab
  per level at which the block changes.
- **Content of a tab.** Each tab shows Russian pseudocode and the real code: the original network (`git show 7002a716`,
  `model.py` and `inference.ipynb`), today's `src/neural_trade`, and, for levels 2-3, the night's CPU scripts and the
  window-free plan's prototype kernel.
- **Readiness bar.** Under the panel, a bar per level counts how many of the level's changes are in the package,
  partly in it, only a prototype or CPU script, or have no code.

`code_map.py` holds the map. It names every snippet by regex anchors (start and end, or a line count) and the lines
to mark. It also holds the pseudocode and what code exists for each block and level. `build.py` (`code_data`)
extracts the snippets at build time and highlights them with pygments. The build stops when an anchor or a mark finds
no line, so the page never quotes code that has moved or gone. When the code changes, rebuild. If the build stops, fix
the anchor in `code_map.py`.

## Sources of 4.8 and 4.10

- `runs/experiments/funnel_night_v1/`: `rejudge_nt032.json` (verdicts under the NT-032 rule),
  `baselines_setB.json`, `result_stage2.json`, `result_stage3.json` (the per-fold size differences behind the Holm
  series), `result_attrib.json`, `driver_*.log` (GPU hours per cell), `cpu/summary_families.json`.
- `data/qa_fail_rate.json`, written by `scripts/qa_fail_rate.py` from `docs/BACKLOG.md`: how often the first
  independent QA of an item found a defect. It is a proxy: a FAIL can be a wrong number, a test or a figure, and items
  the lead verified alone (D-060) are not counted.
- Fold counts: the timed Binance layout (`configs/scenarios/acc_recheck_binance.yaml`, OOS blocks of 14,851 minutes);
  forward blocks after 2026-10-12 counted up to `AS_OF` in `build.py`; question B's estimate is the 2017-08-17 to
  2025-09-30 span divided by the block length.
- The risk of a broken change in a gate is a formula, 1 − (1 − p)^n, with p on a slider: the share of changes whose
  defect shows only in results is not measured.

## Rebuild

```bash
C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/scripts/qa_fail_rate.py   # only if BACKLOG changed
C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/build.py
```

`build.py` holds the content and names a source for every claim. Three things come from
`../strategy_vision/` at build time, so that both reports share one look:

- the `<style>` block of `template.html`;
- the chart helpers of `template.html`, from `const NS` up to `const RENDER`;
- the original architecture, `ARCH` in `build.py`.

If those boundaries move in the strategy template, the builder stops with an error instead of producing a broken
page.
