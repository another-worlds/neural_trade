NT-323 suite logs. Each log's first line is the git HEAD it ran on.
fast.log, ruff.log, slow.log: HEAD a05713f9. slow.log has 1 failure (test_a_real_parallel_optuna_sweep_trains_on_cpu_in_two_processes_through_the_cli),
fixed by the next commit (the test pins the old network: the new default trades 0 times on its tiny fold); test_sweep_after_fix.log: tests/test_sweep.py whole, 55 passed.
stability_on_77d70c77.log: -m stability, 19 passed, run on the first commit; later commits touched only visualization/discovered_indicators.py,
experiments/screen.py and tests (no loss, model, indicator or train-step code).
golden_verify.log: golden verifies (the old values via --set against the base-commit record; the new record; the control without --set).

Repair round 1: fast_repair1.log (HEAD b752e629): 3597 passed, 1 failed (test_config_identity_treats_a_stored_ceiling_equal_to_lookback_as_unset: a hand-written
stored config without the six keys now means the old network; the test records today's six). Fixed in the next commit;
test_experiment_engine_after_fix.log: that file whole, 45 passed. ruff_repair1.log: clean. No -m stability run: no loss, model, indicator or train-step code changed.
