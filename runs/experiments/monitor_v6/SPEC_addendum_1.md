# monitor_v6 (NT-421): SPEC addendum 1, the merged gate

Committed alone, after the gate item merged and before the calibration, as SPEC "The gate item" and "Deviations" allow.
It records how the merged code differs from or adds to SPEC lines 125-149 (points 1-4 of "The gate item"). **None of
it changes the rule's meaning:** the clock, the gate value 0.125, the comparison (an epoch is judged when its clock is at
least the gate), the bounds, R_W, the cells and the pass rules stay as the SPEC states them. This agrees with the lead's
reading.

## The merged code

- NT-426: built on `nt-426` (2c0ea36e, qa-deep PASS), merged into `remediation/plan` in bbe2e23d, and merged into
  `nt-421` in fa598ce9 (a merge commit, no rebase). The calibration and the GPU cells run on this code.
- Files: `src/neural_trade/training/monitor.py` (`_min_lr_sum`, `_lr_clock`, `_lr_gate`, and the gate in
  `_grad_share_low` and `_grad_share_high`); tests in `tests/test_monitor_lr_clock_nt426.py`, with the fixture
  `tests/fixtures/nt426_replay_before.json.gz`.
- The param's name is `min_lr_sum`, as in the SPEC.

## The details

1. **The Skip text.** When an earlier row has no finite `lr_used` or `n_steps`, the detector returns this Skip:

   `min_lr_sum needs the LR clock, the sum of lr_used x n_steps over the earlier epochs; epoch row {i} (0-based) has no finite {keys}`

   `{i}` is the first such row and `{keys}` is `lr_used`, `n_steps` or `lr_used and n_steps`. It names the param and
   the key, as SPEC point 2 asks. MonitorCore writes a Skip once per detector, with severity SKIPPED.
2. **Values the param accepts.** Absent, null or 0: no gate (today's behaviour). A number, or a string that parses as
   one, is read as that number.
3. **Values it refuses.** A negative number, NaN, inf, a bool or other text raises `ValueError`. It is raised at the
   first epoch that reaches the gate, the first probed epoch (shares summing to at least 0.5), not when the thresholds
   file loads (NT-431).
   - v6 writes `0.125`, a finite float above 0, so it never raises.
   - `calibrate_v6.py` asserts after `load_thresholds` that both detectors' params hold the float 0.125.
   - The in-sample replay, step (f), reaches the gate on every probed epoch of the 15 calibration cells. A malformed
     value would stop the study on the CPU, before any GPU cell.
4. **The order inside the detectors.** In both detectors the gate runs after the two existing checks (no
   `probe_grad_share_*`: Skip; shares summing below 0.5: None) and before the evaluation, as SPEC point 2 says.
   - In `grad_share_low`, "the evaluation" ("Else: as today") begins with the core-terms check (no core term with a
     weight above 0: None). The gate comes before it, which is also the order of `nt356_shares.py`'s `evaluate`.
   - The order can change a result only when a row has no core term and an earlier row lacks the clock's keys: Skip
     instead of None. Every stored row of NT-356's cells carries both keys, and so does every new row (point 6), so
     the order changes no value and no alarm in this study.
5. **With the param absent,** both detectors are byte-identical to the code before NT-426 on NT-356's 19 done cells:
   v1-v5 replayed give the same values and alarms (the NT-426 test against the fixture; SPEC point 3, fifth test).
   Step (a) of the calibration checks this again on the 15 cells, against NT-356's recorded statistics.
6. **The clock.** `_lr_clock` sums `lr_used` x `n_steps` over the earlier rows, left to right, in float arithmetic. On
   every row of NT-356's cells it equals `nt356_shares.py`'s `clock_start` exactly (qa-deep on NT-426). So the SPEC's
   expected gated statistics are the ones the monitor computes. Step (c) cross-checks this again, to a relative 1e-9.
   - **Live and stored rows.** The live epoch row's `n_steps` is the monitor callback's own count of training batches.
     The stored `metrics.jsonl` row's `n_steps` is the epoch logger's count. Both count every `on_train_batch_end` of
     the epoch. `lr_used` comes into both rows from the same logs (`trainer.LearningRateInEffect`). A difference
     between the live clock and the replay's would show in analysis 3 (the live alarms against the replay, line for
     line) and in the PC (pass rule 4: fire at index 3, not at 0-2).
7. **Writing the file.** `scripts/calibrate_monitor.py` does not write `min_lr_sum` (NT-431). This changes nothing
   here: the SPEC's "v6" section already builds v6 with this study's `calibrate_v6.py`, from v5's text, with the param
   added to both detectors' params lines. `calibrate_v6.py` checks each substitution and the parsed equality with v5
   apart from the changed lines.

## What does not change

The gate value (0.125), the clock's definition, the comparison at equality (judged), the bounds (0.01 and 0.5), R_W
(k = -1 at W = 15), the calibration set, v6's contents, the population, the order, the cells and their launch order,
the budget and the pass rules 1-9 are as the SPEC states them.
