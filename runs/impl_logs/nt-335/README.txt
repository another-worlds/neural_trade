NT-335 diagnosis logs, base 0af538309af8c133c4089d6fa1d3b57a4ac07b7d (no code change committed: not fixed).
t_alone_before.log        the probe test alone, old code: 1 passed (15 min)
t_file_before.log         pytest -m slow tests/test_stability_harness.py, old code: probe test FAILED val_loss 188.72866821289062 != 188.7286376953125
t_file_monitor_off_before.log   same with enabled:false in configs/monitor_thresholds_v1.yaml (restored): 5 passed
t_file_after.log / t_file_after2.log   attempt: each arm in its own subprocess (diag/*attempt*): run 1 passed the metrics loop, run 2 FAILED with the same values
diag/                     fresh-process runs (diag.py): every combination identical, val_loss 188.7286376953125 (cmp.py)
