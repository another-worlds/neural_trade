NT-323 suite logs. Each log's first line is the git HEAD it ran on.
fast.log, ruff.log, slow.log: HEAD a05713f9. slow.log has 1 failure (test_a_real_parallel_optuna_sweep_trains_on_cpu_in_two_processes_through_the_cli),
fixed by the next commit (the test pins the old network: the new default trades 0 times on its tiny fold); test_sweep_after_fix.log: tests/test_sweep.py whole, 55 passed.
stability_on_77d70c77.log: -m stability, 19 passed, run on the first commit; later commits touched only visualization/discovered_indicators.py,
experiments/screen.py and tests (no loss, model, indicator or train-step code).
golden_verify.log: golden verifies (the old values via --set against the base-commit record; the new record; the control without --set).
