# Training monitor cost (NT-327)

Default network (OHLCV, all families), CPU, batch 32, probe 256 windows, `every_steps` 10; epochs 2..5 (104 steps).

- step time on this CPU run: 0.2114 s/step (epoch wall time / steps, validation included)
- batch hook: 0.113 ms per call, one call per 10 steps
- epoch-end hook (detectors + probe forward pass): median 238.6 ms per epoch
- monitor seconds / epoch wall seconds (the amortised per-step overhead): 4.333%

Projected on the GPU, against `D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_confirm/20261201T184026Z-006d0d20-514b1470-control__f-10__s0-ea9dd3/metrics.jsonl`: sec_per_step median 0.4305 s, n_steps median 43 per epoch. Monitor CPU seconds per step = 0.113 ms / 10 + 238.6 ms / 43 = 5.561 ms, 1.292% of a step (limit 2%; an upper bound, the probe forward pass is faster on the GPU).

