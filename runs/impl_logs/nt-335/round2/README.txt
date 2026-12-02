NT-335 round 2 (base 0af53830). Instrumentation (env-gated npz dumps in trainer.py and the test) was temporary and is NOT committed.
Result: STOPPED, no fix. See the report. Findings:
- r1/r2 file runs (pytest -m slow tests/test_stability_harness.py with dumps): weights equal bitwise after build, after fits, after calibration, after training, in both arms (r1: both arms probe off; r2: off arm done, on arm crashed with an access violation in TF, memory pressure, NT-332).
- fresh-process runs (diag.py, probe off, 1 arm): val_loss is 188.7286376953125 in 8 runs and 188.72866821289062 in 2 runs (fresh_off.json, o_3.json). o_1 (canonical) and o_3 (alternative): weights bitwise equal at all four stages (npzdiff on o_1, o_3 npz).
- In the alternative state only val_loss differs; all other 183 logged keys (every val_* component and val_contrib_*) are equal.
- Not a switch of: BLAS threads/CPU contention (24 busy processes, 2 runs, canonical), monitor, grappler meta optimizer disabled (2 runs canonical, but the flip is rare so inconclusive), the dump itself (flip also seen without dumps in earlier runs).
- npzdiff.py compares the dumps; diag2.py = diag.py with a NT335_NOGRAPPLER option; hog.py = the CPU hog.
