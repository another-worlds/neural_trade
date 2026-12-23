# Step time before and after the night's merges (D-018, 2026-12-23)

**Answer: the merges of the night did not slow the training step.** New code over old code: 0.94, 95% interval 0.86 to
1.02 (10 pairs of blocks).

- **Why it was measured.** Notebook 01's training of the night (run `20261223T044444Z-1a3b3249-dirty-d2a037b4`) took
  0.705 s per step; the reference run of 2026-12-02 took 0.184 s, in the card's fast regime. A run on a loaded machine
  cannot say whether the code or the machine was slow.
- **What was compared.** `88bf4ddc` (the plan before the night) against `56de4bed` (the plan with the night's merges).
  Both arms are the project's own `train` with the shipped defaults: 119 steps per epoch, 2 epochs, batch 256.
- **How.** `step_ab.py`: two processes take turns on one GPU in blocks of 20 steps, so a change of the machine's state
  falls on both arms. A block is timed between two reads of a GPU variable. Validation, the first 10 steps of an epoch
  and the epoch's end are not timed. No other GPU job ran. The rule was fixed before the run: a ratio within about 3% of
  1.00 passes, above about 1.05 the commit is searched.

| code | mean of 10 blocks | median | range |
|---|---|---|---|
| before the night | 434 ms per step | 434 ms | 353 to 492 |
| with the night's merges | 408 ms per step | 409 ms | 339 to 468 |

- **What it does not say.** The ratio's interval includes 1, so this is no evidence of a gain. The card was in its slow
  regime (link gen 1 x8 in every reading under load, question N), so the absolute times say nothing about the fast
  regime. The switches that the night added are off by default and were off here. Loss calibration and the check of the
  settings before training were skipped in both arms, because neither touches the step.
- **Files.** `result/report.json` (the pairs and the interval), `result/blocks_old.json` and `result/blocks_new.json`
  (each block), `result/gpu.csv` (clock, load, memory and link every 5 s).
