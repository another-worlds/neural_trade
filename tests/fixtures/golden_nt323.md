# golden_nt323

`golden_nt323.npz`: `scripts/golden_run.py record` on CPU (461 arrays) with the shipped defaults after NT-323 (D-073): the hygiene bundle
(`DIRECTION_SKIP_INIT: logistic`, `DIRECTION_SKIP_STANDARDIZE`, `DIRECTION_DEEP_ZERO_INIT`, `VARIANCE_CONTEXT`, `TRUNK_INPUT_NORM: standardize`,
`LAMBDA_EXTENDED_TREND: 0`). It is the record for later refactors. `verify` on the same code reproduces it (golden_equal true).

The pre-D-073 network stays reachable: the record made on the base commit f255e82f (not committed, 461 arrays) verified equal (461/461, max|diff| 0)
with `scripts/golden_run.py verify <record> --set DIRECTION_SKIP_INIT=glorot --set DIRECTION_SKIP_STANDARDIZE=false
--set DIRECTION_DEEP_ZERO_INIT=false --set VARIANCE_CONTEXT=false --set TRUNK_INPUT_NORM=none --set LAMBDA_EXTENDED_TREND=0.1`.
The older records `golden_nt124.npz` / `golden_nt117.npz` belong to the old defaults: verify them with those six `--set` values.
