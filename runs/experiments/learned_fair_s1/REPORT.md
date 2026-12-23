# learned_fair_s1: periods by gradient against a random search, with the same budget (stage 1, CPU, 2026-12-23)

**Checked independently at 10:03** (`qa-deep`: P1 to P3, `multi_train` and the intervals recomputed, PASS; one sentence corrected). Rules: [SPEC.md](SPEC.md), committed before any score. Numbers: `out/report.txt`, `out/report.json`, one file per quarter in `out/`.
Bitstamp BTC/USD minutes, 26 quarters from 2019 to 2025-06, a linear model of direction on indicators; AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes.

**Later the same day** ([bounce_audit_s1](../bounce_audit_s1/REPORT.md), 12:50): the metric here counts the jump of the last price to the next trade, which nobody can take. Counted from one minute
later, **the gain over the textbook periods is no longer shown:** `multi` - `textbook` +0.0013 [-0.0006, +0.0033]. Since 2021, where the jump is small, it is +0.0025 [-0.0000, +0.0050], in 2019 and
2020 -0.0012. Point 1 stands: +0.0001 [-0.0009, +0.0011]. The text below is about today's metric.

## Answer

1. **With the same number of fits the gradient and the random search give the same.** `multi` - `search`: +0.0002 [-0.0009, +0.0013]. Differences outside that
   interval are excluded, at this learning rate (with years as the unit: outside [-0.0012, +0.0017]).
2. **Both beat the textbook periods by a little.** `multi` - `textbook`: +0.0024 [+0.0005, +0.0042], better in 18 of 26 quarters. That passes the rule (at least +0.002, lower bound
   above 0). The search has +0.0021 [+0.0005, +0.0038].
3. **The pass is fragile.** Neighbouring quarters share three quarters of their training year. With whole years as the unit it is +0.0022 [-0.0007, +0.0052], better in 5 of 7 years, and
   a correlation of 0.03 between quarters would already undo it.
4. **One short run was the problem, not the gradient.** The first study's single run with an early stop gave +0.0011 [-0.0000, +0.0021] over the textbook.
5. **A gradient run after the search adds nothing** (`polish` - `search`: -0.0002 [-0.0010, +0.0006]).

## Tests

| | difference | AUC, 95% interval over 26 quarters | better in | years as the unit | since 2022 | result |
|---|---|---|---|---|---|---|
| P1 | `multi` - `search` | +0.0002 [-0.0009, +0.0013] | 14 | +0.0002 [-0.0012, +0.0017] | +0.0002 [-0.0017, +0.0022] | no difference shown |
| P2 | `multi` - `textbook`, at least +0.002 | +0.0024 [+0.0005, +0.0042] | 18 | +0.0022 [-0.0007, +0.0052] | +0.0036 [+0.0009, +0.0063] | **passes**, fragile |
| P3 | `polish` - `search` | -0.0002 [-0.0010, +0.0006] | 12 | -0.0001 [-0.0009, +0.0007] | -0.0004 [-0.0016, +0.0008] | fails |

## Shown beside, no rule

| set | AUC | minus the textbook | loss of the final model minus the textbook's, x 1e5: training, validation |
|---|---|---|---|
| `textbook` | 0.5550 | | |
| `long`, one run of 40 epochs from the textbook, no early stop | 0.5565 | +0.0015 [+0.0003, +0.0027] | -85, -24 |
| `polish` | 0.5569 | +0.0020 [+0.0002, +0.0037] | -66, -118 |
| `search`, best validation loss of 200 random sets | 0.5571 | +0.0021 [+0.0005, +0.0038] | -19, -153 |
| `multi`, best validation loss of 10 gradient runs | 0.5573 | +0.0024 [+0.0005, +0.0042] | -71, -135 |
| `search_train`, best training loss of 200 random sets | 0.5573 | +0.0024 [+0.0009, +0.0038] | -78, -28 |
| `multi_train`, best training loss of the last epochs of 10 runs | 0.5582 | +0.0032 [+0.0015, +0.0049] | -119, -56 |

- **The gradient does its job as an optimiser.** In every quarter at least one of the ten runs ends with a lower training loss than the best of 200 random sets.
- **Choosing by the training loss did at least as well as choosing by the validation loss.** The validation days are few, and the choice among many sets fits their noise. `multi_train` has
  the best level of the table, +0.0032, and it holds with years as the unit ([+0.0008, +0.0058]). It has no rule in the SPEC, so it is an idea for the next test and nothing more.
- **The gain is not concentrated in the early years:** since 2022 it is +0.0036.

## What it means for the project

- VISION asks the learned indicators to beat (a) the same network with textbook periods and (b) a manual search with the same budget. In this small linear model (a) is met by a hair on
  today's metric and not without the jump of the last price, and (b) is not: level.
- **The size of the gain:** 0.555 to 0.557 AUC. On `unseen_days_s2` a gain of that size in direction is worth far less than the cost of a trade.
- **For the default network:** it learns its periods in one run from the textbook start and stops early, the setting that gained least here. Several starts, or no early stop for the
  periods, is what this study would change first (NT-453 asks for the random search beside every such claim).

## Limits

- **One learning rate** (0.03 for the periods, 0.01 for the weights). Whether another rate would put the gradient ahead of the search is not known.
- **The 26 quarters had been scored before** by `learned_periods_s1`, and the ten starts were its first random sets, so P2 is a lead, not a confirmation.
- **A linear model.** The gradient has its natural advantage where the search space is larger than 14 periods.
- **The budget was equal in machine time on a quiet machine** (about 480 s against 335 s a quarter). Tonight a quarter took 1,382 s on average, because other work shared the processor.
- **The run:** nine processes from 07:16, stopped at 07:21 without a finished quarter; four processes with four threads each from 07:22 to 08:18 (2019Q1 to Q4); then single-threaded
  processes in two groups until 09:30. The stored scores of the first study are reproduced exactly in all 26 quarters.
