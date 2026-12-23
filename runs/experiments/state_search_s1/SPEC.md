# SPEC: state_search_s1, is there a rule that holds only in a corner of two states?

Funnel stage 1 (CPU, about 25 minutes). The commit that adds this file and `run.py` is the registration. The last study of the night.

## Why

`mirror_net_s1` found nothing beyond the direction formula, but its own control says that this means little: of a made-up rule worth +0.0055 AUC its wide network found +0.0003. A random layer spreads its attention over everything at once. An explicit search looks at one narrow family and can therefore see much weaker rules in it.

The family is the simplest thing the formula cannot say: **a signed input that counts only while two states of the market hold together**, for example "RSI 30 counts only in lively minutes of a busy hour". The formula has every input times every single state (435 columns), not times two. The planted market S20 showed on the
same day that such conditions can carry an edge that the default network does not learn (`seriesnet_s1`, `planted_state_s2`).

## The search

- **29 signed inputs x 91 pairs of the 14 states x 4 corners = 10,556 rules.** A corner: each of the two states above or below its mean of the first year.
- **At the first block and then every half-year (182 days)** all past minutes are searched, with the formula's fading weights (half-life 365 days): each rule's partial correlation with the answers once the formula's 435 columns are known; the best 200 go on; thirty are taken one after the other, each judged beside those already taken.
- **For every block of ten days** the formula and its rules are fitted afresh: ridge, penalty 1 for the formula's columns as before, for a rule g times its own mean square.
- **Settings:** 3, 10 or 30 rules, g = 0.1, 0.3 or 1. The one with the best AUC (later move) on the 71 blocks of 2019 and 2020 is judged.
- Answers, minutes and time gaps as in `length_s1`: every tenth minute with a move beyond 5 bps, the move over 15 minutes from one minute later, everything up to one day before the block. The minutes after a block, and the search itself, never see the block.

## What it could have seen, measured in the same run

Eight sets of made-up answers go through the same searches and fits as the real ones: drawn from the formula plus one rule, with everything taken out of the rule that the 435 columns can say of it. Known exactly the rule would add +0.002 or +0.005 AUC; two draws of each.

- **"Member":** RSI 30 counts only while the last half hour is livelier and the last hour busier than usual. The search has exactly this rule.
- **"Neighbour":** the position in the Bollinger band counts only after a one-sided hour in Europe's daytime, with other cuts than the search uses (half a deviation off). The search has only a relative of it.

**A made-up rule is "seen"** when in both draws the gain since 2021 has a 97.5% interval above zero and at least a third of its worth is found on average. Each draw chooses its own setting on its own 2019 and 2020.

## Measure and rules (97.5% intervals, two rules, both moves)

AUC on moves beyond 5 bps, mean of 10, 15 and 20 minutes, today's move and the move from one minute later. 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), 23 Binance blocks (t). The formula inside this run must give the AUC of `length_s1` within 0.0001 on every block.

- **S1: the search finds something.** Formula and found rules - formula, since 2021, lower bound above zero.
- **S2: it shows on Binance.** The same on the 23 blocks.

## Known before, expected

- The formula's levels: 0.5522 since 2021, 0.5484 on Binance. These blocks have been scored many times tonight, and this is the fourth attempt to add something to the formula (`beyond_rsi_s1`'s trees, `even_s1`, `mirror_net_s1`). So if S1 holds by a little, it is a lead and no more.
- A rough count: in about 380,000 minutes a rule worth +0.0055 has a t near 8, one worth +0.0022 near 5, and the luckiest of 10,556 useless ones near 4. So the large one should be seen, the small one perhaps.
- Expected: S1 and S2 fail with gains between -0.001 and +0.001.
- **Tested before this commit,** with training answers drawn by a coin and nothing kept: three blocks of the whole run; the fast fit against a direct solution with every column written out one by one (the calls agree to 1e-7); and rules planted in the coin answers of the first two years (85,000 minutes). Of nine, the search took five first, all with a t from 8 up;
  one with 6.6 lost its place to its nearest relative (RSI 120 for RSI 60), and three with 2.7 to 4.9 were lost: the luckiest useless rule reaches 3.5.

## What it would mean

- **S1 fails and both kinds of made-up rules are seen from a worth X on:** no rule of this family worth X or more is left beyond the formula. That is a statement about conditions on two of these fourteen states, not about everything a network could learn.
- **S1 fails and the made-up rules are not seen:** the question stays open, and it takes more minutes than there are.
- **S1 holds:** the rules that the last search names are a lead for new days, beside the frozen formula of `forward_v1`, which is not changed.
- Nothing here is about money.
