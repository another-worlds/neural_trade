# REPORT: planted_state_s2, today's network does not find an indicator that must be read together with the state of the market; a formula finds three quarters of it on the same thirty days

Funnel stage 2, GPU: 4 cells of the shipped default network, 35.4 minutes (cap 60), no stop, no hard alarm. Registered 2026-12-23 at 17:00 (d7dcc719), before any cell; the rules were applied once, at 18:35. Being checked by somebody else at the time of writing.

## Answer

S20 is the real Binance year with one thing changed: in livelier minutes the price follows its RSI of 15 minutes, in calmer ones it goes against it. The planted score's own AUC is the ceiling. R is the share of its edge.

| on the four folds | AUC | R | by fold (-9, -7, -5, -3) |
|---|---|---|---|
| the planted score | 0.5892 [0.5740, 0.6116] | 1 | 0.5806 0.5744 0.5871 0.6145 |
| *a small network with learned products (`seriesnet_s1`, three seeds)* | *0.5910* | *1.02* | *0.5902 0.5676 0.6003 0.6061* |
| the formula: signed inputs and their products with the state | 0.5689 [0.5562, 0.5868] | 0.77 [0.61, 0.99] | 0.5552 0.5677 0.5785 0.5744 |
| the signed inputs alone | 0.5459 [0.5282, 0.5719] | 0.51 [0.28, 0.83] | 0.5345 0.5369 0.5779 0.5342 |
| trees on both kinds of inputs | 0.5372 [0.5136, 0.5629] | 0.42 [0.17, 0.65] | 0.5242 0.5100 0.5535 0.5611 |
| **the default network** | **0.5127 [0.4980, 0.5300]** | **0.14 [-0.02, 0.35]** | 0.5014 0.5176 0.5245 0.5074 |
| the logistic from which it starts | 0.5071 [0.4921, 0.5267] | 0.08 [-0.08, 0.32] | 0.4937 0.5239 0.5068 0.5039 |

| rule | | verdict |
|---|---|---|
| **T1**, the network | R 0.14, below 0.70; network - signed inputs alone -0.0331 [-0.0547, -0.0157] | **does not find it** |
| **T2**, control: the formula on the same days | R 0.77; formula - signed inputs alone +0.0231 [+0.0010, +0.0444] | **finds the connection** |
| **T3**, formula - network | +0.0562 [+0.0390, +0.0754] | **holds** |

1. **The network is not shown to be better than a coin here,** although half of the edge is open to a plain sum of textbook indicators on the same minutes, and it owns such indicators. Its training adds +0.0057 [-0.0071, +0.0180] to the logistic on eight price changes from which its direction starts, and that start sees next to
   nothing of this rule.
2. **Thirty days are enough to find it.** The formula and the small network read the same minutes. The small network was written for connections of this kind, so it shows that the rule can be learned, not that this network is better in general.
3. **It is the third market where the network ends close to its start:** X20 +0.0019, X35 +0.017 (`planted_indicator_v1`), real prices +0.0001 [-0.0015, +0.0018] over 38 blocks (`other_years_s3`). Served epochs 2, 3, 3 and 3.

## What follows

- **For the direction part of the network (NT-520): give it its inputs.** Of the two readings in the SPEC the first one came out. On the same thirty days a plain formula finds what the network leaves. That does not say how much there is to gain on real prices; `length_s1` and `formula_net_s1` measured that (+0.018 AUC, on days that
  have been looked at many times).
- **A check for any new direction part:** S20 and R10. `market.py` writes S20, `run.py refs` scores the formulas on it in a minute, a cell of the default network costs nine.

## Limits

- One seed per fold, four folds, one market, one strength. The planted edge (0.589) is far larger than anything measured on real prices (0.55).
- "Finds the connection" is a rule about R and a difference, not a proof that the state is used: volatility also enters the signed inputs, which is why they reach half of the edge (SPEC).
- **One sentence of the SPEC is stronger than what is known now:** "real prices hold nothing of that kind" about products of two RSIs. Correct is: none that adds +0.002 AUC to the formula was found (`even_s1`, second look). It changes nothing here.
