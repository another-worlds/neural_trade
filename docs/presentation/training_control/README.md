# Training-control page (2026-12-02)

`presentations/8_training_control.html`, in Russian, for the owner. It answers two requests of 2026-12-02:
- "Проанализируй системы контроля обучения … вдохновиться их метриками и системами";
- the controlling harness of D-074, round 3 of [the qa record](../../qa/2026-12-02-training-safety.md).

It has six parts:
- tiles with four published numbers;
- 6.1, a ladder of what each system does on its own: records, alerts, stops, rolls back, repairs;
- 6.2, a signals × systems matrix, with our code today as the last column;
- 6.3, one card per system;
- 6.4, our harness: signals by cost, the alarm playbook, and the boundary between health and quality;
- question F, what the autopilot may do on its own.

## Rebuild

```bash
C:/Users/Step/miniforge3/envs/nt/python docs/presentation/training_control/build.py
```

`build.py` holds the curated content. Every system cites keys of `SOURCES` (papers, docs; the page lists them with
links). The "мы сегодня" column was checked against the code on 2026-12-02:
- `training/custom_model.py`: the NT-037 counters;
- `training/callbacks.py`;
- `training/stability_guard.py`.

The builder does not regenerate that column. When the training code changes what it logs, update `SIGNALS` by hand.
The style and the chart helpers come from `../strategy_vision/template.html` at build time.
