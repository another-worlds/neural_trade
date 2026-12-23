# SPEC: learned_fair_s1, did the gradient lose to the search only because it had a tenth of the budget? (stage 1, CPU)

Written 2026-12-23, 07:16, before any score of this study.

## Why

`learned_periods_s1` found no gain from periods learned by gradient (+0.0011 [-0.0000, +0.0021] over the textbook) and a random search that did at least as well.
The comparison was not even: one gradient run of 31 s against 200 random sets in 335 s. Read from the stored quarters before this file was written:

- the gradient run stopped 12 epochs after its best validation epoch, and in 8 of 26 quarters that best epoch was 5 or earlier;
- its final training loss is lower than that of 79% of the random sets, but in 14 of 26 quarters the best of the 200 is lower still. So one run from one start often ends
  above what the indicators can reach.

## Runs

Direction only; the data, quarters, period sets, indicators and the final model are those of `learned_periods_s1`. In every quarter 11 gradient runs of 40 epochs each without
early stop, from the textbook, from the first 9 random sets of the quarter, and from the set the search had chosen. Each run gives two sets of periods: at its best validation epoch
and at its last epoch. For every set the final logistic regression is solved to the optimum.

| set | how it is found |
|---|---|
| `multi` | the best validation epochs of the 10 runs from the textbook and random starts, the one with the lowest validation loss of the final model |
| `polish` | the best validation epoch of the run that starts at the search's set |
| `multi_train` (shown) | the last epochs of the 10 runs, the one with the lowest training loss of the final model |
| `long` (shown) | the last epoch from the textbook: no early stop |
| `textbook`, `search`, `search_train` | recomputed, and must equal the stored scores |

`multi` costs about 480 s a quarter, more than the search's 335 s.

## Tests (paired by quarter, t interval, 26 quarters; AUC of moves beyond 5 bps, mean of 10, 15, 20 minutes)

| | difference | reading |
|---|---|---|
| P1 | `multi` - `search` | lower bound above 0: with the budget the gradient is better. Upper bound below 0: it is worse. Else: no difference shown |
| P2 | `multi` - `textbook` | passes when the mean is at least +0.002 and the lower bound is above 0 |
| P3 | `polish` - `search` | passes when the lower bound is above 0: the gradient adds something to a search |

**Shown beside:** 2022 to 2025 alone, `long` and `multi_train`, the validation and training losses reached, the loss curves of every run (`out/<quarter>.json`), seconds.

The 26 quarters have been scored by the first study, so a pass here is a lead.

## Note of 07:45, before any result was read

An independent check of this file asked for four points.

- **One learning rate** (periods 0.03, weights 0.01, from `seriesnet_s1`). A P1 without a difference cannot rule out that another rate would do better. If the time allows, a
  second run with 0.1 for the periods follows as a labelled follow-up; otherwise the REPORT says that it was not tried.
- **What can be seen:** in `learned_periods_s1` the half-width of `learned` - `search` over the 26 quarters was 0.0014 AUC. A smaller difference stays invisible here.
- **Neighbouring quarters share three quarters of their training year.** `report.py` gives the break-even correlation of every difference (D-090) and, beside the tests, the
  interval with the seven years as the unit.
- **The run:** nine processes from 07:16, stopped at 07:21 with no quarter finished; four processes since 07:22, because the machine's memory was needed elsewhere.
