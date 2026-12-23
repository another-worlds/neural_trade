# timing_null_s1: do the slow strategies choose their moments better than random moments?

**N5, the test that decides about the network, is still running (started 09:56, 2026-12-23).** Stage 1 (CPU), rules in [SPEC.md](SPEC.md); the rule of every test was committed before
that test's scores. N1 to N4, the withdrawal of N1 and N2, and the code of N5 were checked independently at 10:03 (`qa-deep`, PASS). Bitcoin on Bitstamp, 2019-01-01 to 2025-07-20, 10 bps
per side, positions between 0 and 1.

## Answer

- **The manual search: not shown.** The moments of its best five rules earn +16.9% a year. The same search, repeated on 1,000 markets without a trend, earns at least that much in 17%
  of them (N3 fails).
- **The network trained on its own profit (`prodf`): better than moving its own positions round the calendar** (N4 passes, p 0.0014). That does not count the luck of training and
  choosing. N5 repeats the training on markets without a trend, and it has the last word: if it fails, N4's pass is withdrawn as a statement about skill.
- **The test planned first was wrong.** It scored by Sharpe ratio (N1, N2) and passes too easily: 7.8% false alarms where 2.5% was promised. Its two passes are not evidence.

## The tests

| | series | against | score | p | passes (p < 0.025) |
|---|---|---|---|---|---|
| N1 | manual search, best 5 | its own positions moved by 90 days and more | Sharpe ratio | 0.014 | as written yes, **withdrawn** |
| N2 | `prodf` | the same | Sharpe ratio | 0.0005 | as written yes, **withdrawn** |
| N3 | manual search, best 5 | the whole search on 1,000 markets without a trend | return from the moments: +16.9% a year against +7.2% [-10.3, +25.0] | 0.170 | **no** |
| N4 | `prodf` | its own positions moved | mean return: +39.8% a year against +18.5% [+6.6, +30.4] | 0.0014 | yes |
| N5 | `prodf` | the whole training on markets without a trend | return from the moments | running | |

In brackets: 90% of the random cases. "Return from the moments" is the covariance of the position with the next move, a year: what is left of the return when the average exposure is
taken out.

**N3 for other choices of the search:** the best rule alone +18.3% against +7.3%, p 0.18; the best 20 rules +16.9% against +5.3%, p 0.10. By Sharpe ratio above holding, the best 20
come closest: +0.28 against -0.08, p 0.053.

**N4's test for the other arms of `policynet_s1`** (shown beside, no rule): `prod` p 0.0005, `tanh` 0.0045, `learned` 0.034, `frozen` 0.057; the manual search's best five 0.028; holding
scaled to volatility 0.49, as it should be.

## Why the first test was wrong

`size_check.py`, 4,000 markets without a trend, p < 0.025 promised in 2.5% of them:

| strategy | false alarms by Sharpe ratio | by mean return |
|---|---|---|
| trend rule scaled to volatility | **7.8%** | 1.6% |
| trend rule | 2.5% | 1.7% |
| scaling alone, no forecast | **22.7%** | 3.8% |

A position that shrinks in wild markets fits its own calendar: moved elsewhere it no longer matches the calm and wild months, and the Sharpe ratio falls. That needs no view on the
direction. The mean return does not have this fault. `null_size_s1` looks for the same fault in the project's own comparison with random trades and finds a worse one.

The numbers for this table were first printed at 08:57 and quoted in the SPEC at 09:00; the files in `out/` are of the extended run that ended at 09:02, with the same draws.

## N5 runs after a failed half of its own check

Before N5 its faster code had to reproduce the network on the real market: the same penalty in all seven years, and the return from the moments within 2 points of the stored 20.7%. The
second half holds (21.6%). **The first half failed: two of seven years chose another penalty** (`out/net_null_check.txt`). The rule of this check was committed together with its result
(d79ad4d7), so git does not show that it was written first. N5 runs all the same, because the original arithmetic does not meet that half either: repeated on the same data
(`out/net_null_slow.txt`), it also chose another penalty in 2023 and gave 19.0%. The independent check found the two codes equal to 1.7e-7 on made-up data.

**Beside: rounding moves these results.** The two repetitions have Sharpe ratios of 1.36 and 1.45 against the stored 1.42. So the second decimal of `policynet_s1`'s Sharpe ratios means
nothing, which adds to the luck of the seeds measured there (0.12 to 0.20 for a difference).

## Limits

- The rules of the manual search were written down by somebody who knew that trend rules had worked on bitcoin. N3 counts the choice among the 188 rules, not the choice of the list.
- `prodf` was called the best of five arms on the same years.
- The markets without a trend turn whole days, so a move that continues inside a day survives. Their median is above zero (+7.2% a year), and that may be the reason. Drawing every
  hour's direction would be stricter to the strategies' credit; it was not done.
- Bitcoin rises in these markets too, by its average.
- Passing does not mean better than holding: `slow_money_s1` did not show that.
