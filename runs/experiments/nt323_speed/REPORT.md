# NT-323 step-time measurement (D-018), code 55554c6f, 2026-12-02

Timing only, no verdict. Reference setup, shipped defaults, bundled data, `--epochs 4 --no-baselines`, worktree
`nt_exp_speed323`. Interleaved OLD, NEW, NEW_noVC, NEW_noTIN, twice. Epoch 1 includes tracing; the median is over epochs 2-4.
The GPU was free before every run (fb 590-630 MB, mean sm 1-4%); `busy.log` does not exist. All 8 runs exited 0.

| arm | rep | run id | sec_per_step ep1 | ep2 | ep3 | ep4 | median ep2-4 |
|---|---|---|---|---|---|---|---|
| OLD | 1 | 20261202T124028Z-55554c6f-28c04e42-OLD_r1 | 0.6129 | 0.17702 | 0.18080 | 0.18027 | 0.18027 |
| NEW | 1 | 20261202T124551Z-55554c6f-93a5d5d0-NEW_r1 | 1.3394 | 0.53637* | 0.18044 | 0.18138 | 0.18138 |
| NEW_noVC | 1 | 20261202T125210Z-55554c6f-8bc76293-NEW_noVC_r1 | 0.5614 | 0.18098 | 0.18049 | 0.18175 | 0.18098 |
| NEW_noTIN | 1 | 20261202T125604Z-55554c6f-940c13fe-NEW_noTIN_r1 | 0.5658 | 0.18123 | 0.18075 | 0.18138 | 0.18123 |
| OLD | 2 | 20261202T125958Z-55554c6f-28c04e42-OLD_r2 | 0.5627 | 0.18139 | 0.18092 | 0.18056 | 0.18092 |
| NEW | 2 | 20261202T130349Z-55554c6f-93a5d5d0-NEW_r2 | 0.5709 | 0.18257 | 0.18215 | 0.18013 | 0.18215 |
| NEW_noVC | 2 | 20261202T130748Z-55554c6f-8bc76293-NEW_noVC_r2 | 0.5631 | 0.18600 | 0.35808* | 0.67970* | 0.35808* |
| NEW_noTIN | 2 | 20261202T131412Z-55554c6f-940c13fe-NEW_noTIN_r2 | 0.5650 | 0.18085 | 0.18040 | 0.18018 | 0.18040 |

\* Outliers: NEW r1 epoch 2 (0.536, a one-epoch slowdown; the median is unaffected) and NEW_noVC r2 epochs 3-4
(0.358, 0.680; the run took 6.3 min against 3.8). Cause not known; nothing else was launched by this session. The plan was
not changed: the table shows the medians as pre-specified, and the NEW_noVC arm figure below is given both ways.

## Per arm (median of the two runs' medians; both values)
| arm | both medians | arm value | ratio to OLD |
|---|---|---|---|
| OLD | 0.18027, 0.18092 | 0.18059 | 1 |
| NEW | 0.18138, 0.18215 | 0.18177 | 1.0065 (r1 1.0062, r2 1.0068) |
| NEW_noVC | 0.18098, 0.35808* | 0.26953* (contaminated) | clean rep 1 only: 1.0039 vs same-rep OLD (1.0039) |
| NEW_noTIN | 0.18123, 0.18040 | 0.18082 | 1.0013 (r1 1.0053, r2 0.9971) |

Same-repeat ratios use the same repeat's OLD. Using epochs 3-4 of NEW_noVC r2 is not possible; its epoch 2 (0.1860) is
not an outlier but one epoch is not a median.

## Reading (within what was measured)
- Today's NEW costs about +0.65% over OLD (spread across repeats 0.06 points), at the level of the noise between repeats
  (epoch-to-epoch spread about 0.5%). The six values together do not explain the +8.4% of the notebook comparison.
- VARIANCE_CONTEXT off: one clean run, 0.18098 (OLD-level, 1.0039); the second run is contaminated. TRUNK_INPUT_NORM off:
  1.0013. Neither one is separable from noise at this resolution; the 0.65% is not attributed to either.

## Drift check
OLD today 0.18059 against the 2026-10-04 notebook-01 run `20261004T073704Z-d1f6fa9-11993eec` 0.1739: +3.8% for the same
six values on today's code and machine (an upper bound on code and machine drift; the two OLD runs here differ by 0.4%).
The notebook-01 value on 55554c6f, 0.1885, is +4.4% over today's OLD and +3.7% over NEW here: notebook 01 runs 16 epochs and
shows 0.1885 on its own median, against this 4-epoch measure; the lead should treat the notebook figure as 0.1885 vs 0.1818.

## Round 2 (monitor cost; code vs machine drift), runs in `round2/`
Same rules; GPU free before every run (`round2/busy.log` absent); all 8 runs rc=0; no epoch 2-4 above 0.25 s/step (ep1 of
OLD r2 was 1.50, tracing). OCT = worktree `nt_exp_speed_oct` at d1f6fa9 (code of 2026-10-04), own defaults, no `--set`; its CLI has
`--epochs` and `--no-baselines`, so the command is identical. NEW_nomon: `enabled: false` in `configs/monitor_thresholds_v1.yaml`
for those two runs only (their run ids carry "dirty" for that reason); the file was restored after each and `git status` of
`nt_exp_speed323` is clean. Both NEW_nomon run dirs have no `alarms.jsonl` / `monitor.json`; the monitor-on runs (OLD, NEW_mon) have both; OCT has neither (predates NT-327).

| arm | rep | run id | ep1 | ep2 | ep3 | ep4 | median ep2-4 |
|---|---|---|---|---|---|---|---|
| OLD | 1 | 20261202T131955Z-55554c6f-28c04e42-OLD_r1 | 0.5641 | 0.17878 | 0.17863 | 0.18052 | 0.17878 |
| OCT | 1 | 20261202T132342Z-d1f6fa93-34f53647-OCT_r1 | 0.5406 | 0.17139 | 0.17314 | 0.17159 | 0.17159 |
| NEW_mon | 1 | 20261202T132725Z-55554c6f-93a5d5d0-NEW_mon_r1 | 0.5758 | 0.18147 | 0.18131 | 0.18169 | 0.18147 |
| NEW_nomon | 1 | 20261202T133125Z-55554c6f-dirty-93a5d5d0-NEW_nomon_r1 | 0.5715 | 0.18219 | 0.18218 | 0.18083 | 0.18217 |
| OLD | 2 | 20261202T133524Z-55554c6f-28c04e42-OLD_r2 | 1.5033 | 0.17959 | 0.18017 | 0.17900 | 0.17959 |
| OCT | 2 | 20261202T134135Z-d1f6fa93-34f53647-OCT_r2 | 0.5419 | 0.17207 | 0.17349 | 0.17203 | 0.17207 |
| NEW_mon | 2 | 20261202T134510Z-55554c6f-93a5d5d0-NEW_mon_r2 | 0.5677 | 0.18115 | 0.17959 | 0.18117 | 0.18115 |
| NEW_nomon | 2 | 20261202T134908Z-55554c6f-dirty-93a5d5d0-NEW_nomon_r2 | 0.5643 | 0.18117 | 0.18139 | 0.18159 | 0.18139 |

Arm values (median of the two medians): OLD 0.17918, OCT 0.17183, NEW_mon 0.18131, NEW_nomon 0.18178.
1. NEW_mon / NEW_nomon = 0.9974 (r1 0.9961, r2 0.9987): the monitor adds no measurable per-step cost (as expected: it runs at epoch end, outside `sec_per_step`).
2. OCT / OLD = 0.9590 (r1 0.9598, r2 0.9582): today's code is about 4.1% slower per step than the 10-04 code at equal values of the six (and consistent across repeats, spread 0.2 points: not noise). This is code and other default changes since 10-04; this measurement does not say which.
3. OCT today 0.17183 vs 0.1739 on 10-04: -1.2%, same code. The machine has not drifted slower (if anything slightly faster); the round-1 "+3.8%" was code.
Overall NEW_mon / OCT = 1.055: the shipped default is 5.5% slower per step than the 10-04 default; 4.1 points from code and other default changes since 10-04, about 0.65 from the six hygiene values (round 1), rest rounding.
