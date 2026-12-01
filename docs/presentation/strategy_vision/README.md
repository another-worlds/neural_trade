# Strategy vision page (2026-12-01)

The page for the owner's strategic session of 2026-12-01 ([qa record](../../qa/2026-12-01-strategy.md)):
`presentations/5_strategy_vision.html`, in Russian, one self-contained HTML file. It has six tabs: an overview,
1 how we verify, 2 the frontier and candidates, 3 the original network and geometric indicators, frontier tasks for
later, and a control panel. The control panel lists all 160 Config fields and 15 strategies. It writes a train
command, a scenario YAML or a strategy YAML. It runs nothing itself.

## Rebuild

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python
$PY docs/presentation/strategy_vision/build.py        # template.html + data/*.json -> presentations/5_strategy_vision.html
```

`build.py` also holds the curated content: notes on 46 key parameters, the candidates, the original architecture,
the geometry cards and the frontier cards. Each item names its source: a REPORT section, a backlog item, a decision
or a tactical hypothesis.

## Data and how it was made

| file | made by | source |
|---|---|---|
| `data/config_fields.json` | `scripts/export_config.py` | `core/config.py` field metadata, `configs/default.yaml`, master's original `config.py` |
| `data/strategies.json` | `scripts/export_strategies.py`, then `scripts/enrich_strategies.py` | the Strategies registry, `BacktestConfig` |
| `data/daily_baserate.json` | `scripts/daily_baserate.py` | `Bitcoin_BTCUSDT.csv` up to 2025-07-20, daily closes |
| `data/timeframes.json`, `timeframes.log` | `scripts/timeframes.py` | the same file, resampled to 15 min, 1 h, 6 h, 1 d and 1 w; walk-forward logistic regression |
| `data/nb_history.log` | `scripts/nb_history.py` | every committed `inference.ipynb` (all refs) |
| `data/channel_std_by_family.json` | acc_recheck_v1 critic (C2) | median training std per indicator family |
| `data/unsigned_means.json` | acc_recheck_v1 workflow C | `acc_scratch/cpu-unsigned/summary_unsigned.json`: HAR-logistic AUC of the unsigned targets, 9 Binance dev folds |

The scripts run on the CPU in seconds to minutes (`PYTHONPATH=<checkout>/src`, `CUDA_VISIBLE_DEVICES=-1`). The
long file is local and not in git. It is probably Bitstamp BTC/USD, not Binance (NT-308).
