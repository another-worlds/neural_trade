# SPEC: ind_skip_s2, the direction skip reads indicators (NT-450; funnel stage 2)

Written 2026-12-23, 03:59, before any cell of this study ran. A pass is a lead for a stage 3, not a win (D-072).

## Question

Can the default network's direction gain from one change: its linear skip reads 19 scale-free indicators of the 60-bar window instead of 8
trailing returns in dollars?

## Why (stage 1, CPU, `stage1.py`, 14 Binance folds that funnel_night_v1 already scored)

- The default network's direction equals the logistic it starts from: 0.5307 against 0.5313, -0.0006 [-0.0022, +0.0010]. Training adds nothing.
  So its inputs decide.
- The same logistic on other inputs, AUC mean over 10, 15 and 20 minutes:

| the skip reads | AUC | against today's skip |
|---|---|---|
| 8 trailing returns in dollars (today) | 0.5313 | |
| the same 8, each over its own volatility | 0.5360 | +0.0047 [+0.0017, +0.0077], 13 of 14 |
| 19 indicators | **0.5394** | +0.0081 [+0.0018, +0.0144], 12 of 14 |
| 19 indicators and the 8 returns | 0.5362 | |
| 19 indicators and the 8 scale-free | 0.5371 | |

- On 91 months of the long history indicators beat trailing returns by +0.0055 [+0.0038, +0.0072] (`long_linear_s1`).

Whether training keeps such a start is what this study measures.

## The change (`plugin/ind_skip.py`, no edit of src/)

The indicators: RSI (4 periods), distance to a moving average over its volatility (4), position in the Bollinger band (3), signed volume (3),
stochastic (3), ratios of short to long volatility (2); periods 4 to 60 bars, textbook ladder, not learned. The layer keeps its name, so the
frozen standardisation, the logistic start and everything else in the network stay as they are. `check_plugin.py` compares the numbers
with `features.py` and the start with stage 1's logistic before the first cell.

## Arms

- `ind_skip`: today's defaults with the plug-in; 14 cells: funnel_night_v1's set A, folds -10 to -2, and set B, folds -10 to -6; seed 0.
- `control`: the stored `hygiene` cells of funnel_night_v1 (the same settings, today's defaults, D-073): seed 0 on set A, the mean of
  seeds 0 to 2 on set B. Two control cells (A-6, B-8) run again under today's code, to see whether the stored ones still stand for it.

## Tests (paired by fold, t interval over 14 folds)

| | difference | passes when |
|---|---|---|
| S1 | `ind_skip` - `control`, AUC of moves beyond 5 bps, mean over the three horizons | mean at least +0.005 and the lower bound above 0 |
| S2, guard-rail | the same, CRPSS at 15 minutes, both as served | mean at least -0.005 |

A pass needs both, and all 14 cells. If the two re-run control cells differ from the stored ones by more than 0.01 in AUC on average, S1 is
reported as undecided.

Shown without a rule: `ind_skip` minus its own logistic start (does training help or harm?), each horizon alone, set A and set B alone, the
break-even correlation (D-090).

## What can go wrong with a pass

- The 19 indicators were picked in stage 1 among five inputs **on these same 14 folds**. A pass repeats that finding inside the network; it is
  no independent confirmation. That needs folds nobody has scored (question B).
- Power: stage 1's paired sd is 0.0125 per fold. If the whole +0.0087 survives training, S1 passes in about 7 of 10 tries; at half of it,
  in about 2 of 10.

## What the folds share (D-090)

10 of the 91 pairs of folds share training bars (mean 5% over all pairs, at most 66%, A-9 with B-9); no pair shares scored bars. Every cell
uses seed 0, the same in both arms.

## Budget

16 cells of about 7 GPU minutes (slow regime, question N): 112 minutes, cap 180. One cell at a time (`../hyp_night_v1/gpu_queue.py`).

**Note of 08:03, before any score of the study was read** (5 of 16 cells finished; `report.py` has not run on them).

- The machine is loaded, so a finished cell takes 9.7 to 15.2 minutes, not 7. The memory guard of the queue also stopped four attempts (A-9
  twice, A-4 twice; 17.8 minutes lost): other programs had filled the page file.
- The cap of 180 minutes counts the finished cells. The lost minutes are reported beside it.
- If the cap is reached, the last cell in the queue, `control_B-8`, is left out, and the rule about the re-run controls uses A-6 alone. The
  tests still need all 14 cells of the arm.

**Second note, 11:11, before any score of the study was read** (6 of 16 cells finished; `report.py` has still not run on them).

- The finished cells took 82.9 minutes of the 180. The memory guard stopped five starts in all (A-9 twice, A-4 three times; 23.5 minutes
  lost), so A-4 is a cell that finished on its fourth start.
- A-4 took 21.7 minutes because 24 processes of another study of the same night (`timing_null_s1`) trained beside it on the CPU. At that
  pace the cap would leave cells out. So the queue pauses until about 12:05, and the other cells run on a quiet machine: nine more fit the
  cap at 10.8 minutes each.
- Which cells, tests and thresholds: unchanged.
