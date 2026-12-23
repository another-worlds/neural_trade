# SPEC: ensemble_s1, does averaging several trainings help today's default network on Binance? (stage 1, CPU, stored forecasts)

Written 2026-12-23, 13:27, before any averaged forecast on these blocks was scored.

## Why

NT-315 found that the mean of three seeds' logits gains +0.0161 AUC at 15 minutes [+0.0064, +0.0258] over a single seed, and `stored_audit_s1` that this stands without the jump of the last price. It is
the reason for NT-514, a hypothesis in the next stage 3, which has five blocks and one try. But the network of that finding drew a **random, untrained direction skip** for every seed (NT-307), so its seeds
disagreed by chance. Since D-073 every seed starts from the same logistic. **Hypothesis: with today's default there is little left to average in direction, and a little in size.**

## Data

No training. Stored cells on the Binance file, 14 blocks of 10.3 days, all scored before, none of them for a choice about averaging:

| set | blocks | cells | seeds |
|---|---|---|---|
| G | nine, folds -10 to -2 | `monitor_v2_noprobe` (today's default) | 0, 1 |
| B | five, folds -10 to -6 | `funnel_night_v1_confirm`, `hygiene` (today's default) | 0, 1, 2 |
| B, beside | the same five | `funnel_night_v1_confirm`, `control` (the default before D-073) | 0, 1, 2 |

## The average (as the engine does it, `serving/ensemble.py`)

- Direction: the mean of the logits of the raw P(up), cut at 1e-7. AUC of moves beyond 5 bps.
- Size: variance of the mixture = mean of the members' variances + the spread of their served deltas. CRPSS around zero with one scale per horizon fitted on the block's calibration minutes, for the single
  networks and for the average alike (`unseen_days_s2`); the scale of the average is fitted on the average.

## Rules (15 minutes, 14 blocks, paired by block, t interval at 95 %)

| | difference | passes when |
|---|---|---|
| E1 | direction: the average - the mean single seed, AUC | mean at least +0.005 and lower bound above 0 |
| E2 | size: the average - the mean single seed, CRPSS | mean at least +0.002 and lower bound above 0 |
| E3 | size: HAR - the average, CRPSS | lower bound above 0: HAR stays better even than several networks |

**Shown beside, no rule:** 10 and 20 minutes and the mean of the three; sets G and B apart; two seeds against three on set B; the network before D-073 on set B; the average against the logistic of 19
indicators; how alike the seeds are (rank correlation of their logits); the break-even correlation and the mean share of common training minutes (D-090).

**Power:** in NT-315 the gain's sd over folds was 0.0078. Over 14 blocks the half-width is then about 0.0045. Two seeds give about three quarters of the gain of three, so the old network's effect (about
+0.012 here) would pass in nearly every try.

**Expected:** E1 fails, a gain of about +0.001. E2 lies near +0.002 and may go either way. E3 passes.

## Checks before the scores are read

- every single cell's AUC against its `result.json` to 1e-9;
- the mean single network's CRPSS with one scale and HAR's CRPSS against the stored numbers of `har_plus_s1` to 1e-6.

## What follows

- E1 fails with its upper bound below +0.005: the lead of NT-315 belongs to the old network; NT-514 should not spend one of the next stage 3's hypotheses on direction. E1 passes: NT-514 has a second leg.
- E2 passes: averaging is worth a stage 3 for size only if HAR (E3) does not already do better.
- Nothing here is a verdict (stage 1), and no default changes.
