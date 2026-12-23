# REPORT: ensemble_s1, averaging several trainings hardly helps today's default network

Stage 1, CPU, 9 seconds, no training. **Recomputed by the lead of the other session (2026-12-23, 13:36) with own code from the stored predictions: every number agrees (largest difference 1e-16 AUC, 4e-8 CRPSS).** SPEC and scripts were committed (6fbeb392, 13:26) before any averaged forecast was scored. `python run.py`, then
`python report.py` (its output: `out/report.txt`); `seeds.py` was written after the verdicts and decides nothing.

## Answer

1. **In direction there is almost nothing to average any more:** +0.0013 AUC at 15 minutes over a single training, where +0.005 was asked for. The upper bound of the interval lies below +0.005 too.
2. **In size the gain is real but small:** +0.0007 CRPSS, up on 14 of 14 blocks, where +0.002 was asked for. The HAR formula is better than the average on 14 of 14 blocks, by +0.0051.
3. **Averaging did help the network before D-073,** on the same five blocks: +0.0089 AUC. Its trainings disagreed (rank correlation of two seeds' logits 0.07 to 0.34); today's agree (0.86 to 0.95).
   One training of today's network scores 0.5408 there, three averaged trainings of the old one 0.5391 (difference +0.0017 [-0.0099, +0.0134], not shown); in size today's single training is better,
   +0.0068 CRPSS [+0.0027, +0.0110].

## The rules (15 minutes, 14 Binance blocks, paired by block, t interval at 95 %)

| | difference | measured | up | asked | verdict | holds up to a correlation of |
|---|---|---|---|---|---|---|
| E1 | direction: the average - the mean single training, AUC | +0.0013 [+0.0001, +0.0025] | 12/14 | at least +0.005 | **fails** | 0.01 |
| E2 | size: the average - the mean single training, CRPSS | +0.0007 [+0.0005, +0.0009] | 14/14 | at least +0.002 | **fails** | 0.51 |
| E3 | size: HAR - the average, CRPSS | +0.0051 [+0.0033, +0.0069] | 14/14 | above 0 | **passes** | 0.33 |

The blocks share 5% of their training minutes on average. The sets G and B reuse the same seeds on all their blocks.

## Shown beside, no rule

| gain of the average over a single training | 15 minutes | mean of the three horizons |
|---|---|---|
| direction, today, two seeds, nine blocks | +0.0007 [-0.0001, +0.0016] | +0.0006 [+0.0000, +0.0011] |
| direction, today, three seeds, five blocks | +0.0023 [-0.0014, +0.0060] | +0.0019 [-0.0011, +0.0050] |
| direction, **before D-073**, three seeds, the same five | **+0.0089 [+0.0040, +0.0138]** | +0.0077 [+0.0010, +0.0145] |
| size, today, two seeds, nine blocks | +0.0006 [+0.0004, +0.0008] | +0.0008 [+0.0005, +0.0010] |
| size, today, three seeds, five blocks | +0.0009 [+0.0005, +0.0014] | +0.0010 [+0.0005, +0.0015] |
| size, **before D-073**, three seeds, the same five | +0.0024 [+0.0006, +0.0042] | +0.0023 [+0.0007, +0.0040] |

- **More trainings would not change the answer** (an estimate, not a measurement). If the gain of M trainings is (1 - 1/M) of the gain of very many, as for a squared error, very many would give about +0.0013
  CRPSS, a quarter of HAR's lead over a single network (+0.0058), and +0.0014 to +0.0035 AUC.
- **Against the logistic of 19 indicators** the average is level on the nine blocks that have both: +0.0011 for the logistic [-0.0155, +0.0178].

## How far two trainings of one network lie apart (`seeds.py`, after the verdicts)

Standard deviation of a score between trainings on the same block, 15 minutes, with its 95 % interval:

| | direction, AUC | size, CRPSS |
|---|---|---|
| today's default, 14 blocks | **0.0036** [0.0027, 0.0053] | 0.0021 [0.0016, 0.0030] |
| before D-073, five blocks | 0.0112 [0.0078, 0.0197] | 0.0026 [0.0018, 0.0046] |
| today's default, the same five | 0.0035 [0.0025, 0.0062] | 0.0011 [0.0008, 0.0020] |

D-070 asks for three seeds per fold because this noise was 0.025 in AUC on `capacity_v1`'s folds. That was the old network on another file. On Binance today's network has a third of the old one's noise and
a fifth of the spread between blocks (0.0168). GPU time is then better spent on more blocks than on more seeds. The noise of a changed arm can be larger than that of the default, so a study should measure it on
its own first cells. D-070 is the lead's rule; nothing here changes it.

## What follows

- **NT-514 should not spend one of the next stage 3's hypotheses on direction.** Its lead (NT-315, +0.0161 on Bitstamp) belongs to the network with the random, untrained direction skip (NT-307), whose seeds
  disagreed by chance. That is the cheapest explanation, and the five blocks above fit it; no experiment here isolates the skip from the other five changes of D-073.
- **For size HAR does more than any number of trainings,** at no training cost (NT-438, `VARIANCE_CALIBRATION: har`).
- No verdict (stage 1), and no default changes.

## Expectation and result

The SPEC expected E1 to fail at about +0.001 and E3 to pass: both so. It expected E2 near +0.002; the gain is a third of that.

## Checks

- Every single training's AUC equals the one in its `result.json` to 1e-16; the CRPSS of the single networks with one scale equals the stored one to 5e-14, HAR's exactly.
- The average follows `serving/ensemble.py`: mean of the logits, variance of the mixture. The scale of the average is fitted on the average's own calibration minutes.
- All 14 blocks were scored before by other studies, none of them for a choice about averaging. The five blocks that no choice has used and the lockbox were not touched (`har_plus_s1/run.py`, `blocks()`).
- No deviation from the SPEC.

## Limits

- Set G has two trainings per block, set B three. Set B alone does not exclude a gain of up to +0.0060 AUC with three.
- One layout, Binance, 43,200 training minutes. A larger or longer trained network may disagree more between trainings.

## Files

`SPEC.md`, `run.py`, `report.py`, `seeds.py`, `out/scores.json`, `out/report.{json,txt}`, `out/seeds.{json,txt}`.
