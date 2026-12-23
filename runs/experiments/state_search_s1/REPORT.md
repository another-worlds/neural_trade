# REPORT: state_search_s1, no rule that holds only in a corner of two states adds anything to the direction formula, as far as this family goes

Funnel stage 1, CPU, 7 minutes. Registered 2026-12-23 at 18:31 (375fa902), before any number on real answers. `python run.py` -> `out/blocks.json`, `python run.py report` -> `out/report.{json,txt}`.
**Checked independently (`qa-deep`, 19:12):** both verdicts and the made-up answers recomputed. Two sentences are corrected: what could have been seen, and how much of the picks is luck (measured since, `python luck.py` -> `out/luck.json`).

## Answer

**The search looked at 10,556 rules of the form "this input counts only while these two states hold" and found nothing that helps on later days. A made-up rule that stands in the search's list would have been found from +0.002 AUC on. One whose limits lie half a deviation away from the search's would have been missed even at +0.005.**

| rule (97.5%, both moves) | today's move | the later move | |
|---|---|---|---|
| **S1**: formula and found rules - formula, 160 blocks since 2021 | -0.0001 [-0.0003, +0.0002], up on 80 | -0.0001 [-0.0003, +0.0002], up on 79 | **does not hold** |
| **S2**: the same on 23 Binance blocks | -0.0002 [-0.0008, +0.0004], up on 11 | -0.0002 [-0.0008, +0.0003], up on 10 | **does not hold** |

2019 and 2020 chose the most careful setting, 3 rules with the strongest penalty. **On real prices every one of the nine settings made the formula worse** (later move), in 2019 and 2020, since 2021 and on Binance; the freest one (30 rules, weakest penalty) by 0.0016 since 2021 and by 0.0053 on Binance.

## What it could have seen (gain since 2021, 97.5%, two draws; each chooses its own setting on its 2019 and 2020)

| made-up rule | worth, if known exactly | found | share | |
|---|---|---|---|---|
| "member": RSI 30 only in lively and busy minutes, the search has exactly this rule | +0.0022 | +0.0010 [+0.0007, +0.0012], +0.0011 [+0.0008, +0.0014] | 47% | **seen** |
| the same | +0.0055 | +0.0031 [+0.0028, +0.0034], +0.0034 [+0.0031, +0.0037] | 60% | **seen** |
| "neighbour": the Bollinger position only after a one-sided hour in Europe's daytime, other limits than the search uses | +0.0023 | -0.0000, -0.0001 | -2% | **not seen** |
| the same | +0.0049 | +0.0003 [+0.0001, +0.0004], +0.0002 [+0.0001, +0.0004] | 5% | **not seen** |

- **By the words of the SPEC the clean statement is not reached,** because only one of the two kinds was seen. What can be said: no rule like the planted member, with its limits at the mean of the first year, worth +0.002 or more. One such rule was planted, not every kind of the family. A condition with other limits, on one state with three levels, or on three states is not excluded.
- **Real answers are noisier than the made-up ones,** whose minutes are drawn one by one while real moves of neighbouring minutes overlap. The gain of a rule known exactly varies 2.2 times as much from block to block on real answers for the member, 1.8 to 2.0 times for the neighbour. With intervals that much wider the member is still seen at +0.0022: +0.0010 [+0.0004, +0.0016].
- Of the same "member" rule at +0.0055 the wide network of `mirror_net_s1` found 6%, this search 60%.

## What the searches picked

Fifteen searches, half a year apart. The 45 first places (three each) went to 36 different rules, and none kept its place for more than three searches in a row. Their partial correlations with the answers are 0.007 to 0.017.

**How strong does the best of 10,556 look by luck?** The same search on the real answers shifted in time by a random stretch: they keep their overlap and their quiet and wild times and say nothing about the inputs. Forty shifts for each of the 15 searches.

- The strongest real rule has 0.0111 to 0.0171, the strongest one on shifted answers 0.0107 to 0.0135 in the median, with a coin 0.0103 to 0.0128.
- A shifted search was at least as strong in 1, 1, 6, 18, 5, 17, 4, 6, 1, 14, 4, 6, 27, 9 and 12 of 40 cases. So no pick stands clear of luck by itself. Taken together the real ones are somewhat stronger: above the median of the shifted ones at 14 of 15 dates (which share most of their minutes).
- **Whatever that is did not last:** on the days after the search the rules added nothing. The first version of this report called most of the picks luck, from one draw of a coin; that was more than it could say.

## What follows

- **The direction formula of `forward_v1` stays as it is.** Four attempts of the night to add something to it have failed: trees (`beyond_rsi_s1`), parts that do not turn over with the market (`even_s1`), networks (`mirror_net_s1`), conditions on two states.
- **More rules cost.** Rules picked by their past made the calls worse on every set of days. Whoever adds inputs to the direction part of the network should expect the same.

## Limits

One family, one way to search it. The blocks have been scored many times tonight. The two kinds of made-up rules are one example each. Nothing here is about money.
