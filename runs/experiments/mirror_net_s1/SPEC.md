# SPEC: mirror_net_s1, does a network find more in the formula's inputs than the formula does?

Funnel stage 1 (CPU, about 20 minutes). The commit that adds this file and `run.py` is the registration.

## Why

For the direction the best thing of the night is a formula: 29 signed inputs, 14 inputs for the state of the market, and their products (`length_s1`, `direction_formula_s1`). It is linear in its 435 columns. Whether a network could read more out of the same 43 numbers is open: the trees of `beyond_rsi_s1` were as good, not better; the
deep networks of `later_move_s2` read returns, not these inputs; the default network was compared on thirty days of its own inputs. Before anybody spends graphics-card hours on a bigger network for the direction, the cheap question comes first: is there anything left to find?

`even_s1` gives the form of such a network. Adding 554 columns that stay the same when the market is turned over (every rise becomes a fall) did not help the formula; a second look with fitted weights, after the check of 17:29, found the same, and showed that a product of two RSIs worth +0.002 AUC would have been seen (17:39, `even_s1/SPEC_second.md`). So the network gets the mirror built in:
**each unit is read twice, once with the signed inputs as they are and once with their signs turned, and only the difference counts.** Its call turns over with the market by construction and cannot learn a constant. Whether that is a gain or a loss, M3 measures.

## The networks

- **Wide:** one hidden layer of 1,024 units with random fixed weights, each unit reads all 43 inputs; the output layer is fitted exactly (ridge) together with the formula's 435 columns, on the same minutes and weights as the formula: all past minutes, half-life 365 days, afresh for every block of ten days. Three draws of the hidden layer, averaged. A smooth
  function of the inputs that is worth something should show here.
- **The same without the mirror** ("free"): 1,024 ordinary units and a constant.
- **Trained:** one hidden layer of 64 mirrored units, all weights learned (L-BFGS on all past minutes at once, the same fading weights) on what the formula leaves over; afresh every half-year from 2019-01. Three starts, averaged. Added to the formula of the block.
- The one setting of each (penalty of the units from 1 to 10,000; 2 to 40 steps of learning) is chosen on the 71 blocks of 2019 and 2020 by the AUC of the sum (later move).

## Measure

As in `length_s1`: AUC on moves beyond 5 bps, mean of 10, 15 and 20 minutes, today's move and the move from one minute later; 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), 23 Binance blocks (t). The formula inside this run must give the AUC of `length_s1` within 0.0001 on every block.

## Rules (98.75% intervals, four rules; both moves)

**What the run could have seen is measured in the same run** (the lesson of the check): answers are drawn from the formula and a made-up rule outside its reach (RSI 30 counts only while the last half hour is livelier and the last hour busier than usual, with everything the 435 columns can say of it taken out). Known exactly it would be worth +0.002 or +0.005 AUC; two draws each go through the same wide fits.

- **M1: the wide network finds more than the formula.** Formula and mirrored units - formula, since 2021, lower bound above zero. "Worth having" from +0.005 on, as elsewhere tonight.
- **M2: it shows on Binance.** The same on the 23 blocks.
- **M3: the mirror helps a network.** Formula and mirrored units - formula and free units, since 2021, lower bound above zero.
- **M4: a trained hidden layer finds more than the formula.** Formula and trained network - formula, since 2021, lower bound above zero.

**Control, no rule:** on the planted market S20 (follow an RSI in lively minutes, go against it in calm ones; `planted_state_s2`), trained on the network's thirty days, the wide mirrored network should keep at least 0.70 of the edge of the planted score. If it does not, a failure of M1 says little. On X20 (a product of two RSIs) the mirrored one must find
nothing and the free one something. R10 and N0 beside.

## Known before, expected

- The formula's levels: 0.5522 since 2021, 0.5484 on Binance. All these blocks have been scored many times tonight, by linear formulas, trees and networks; its form was chosen on them in part. On S20 the formula keeps 0.77 on the thirty days, a small network with learned products 1.02.
- Expected: M1 between 0 and +0.002, so either not shown or not worth having; M2 not shown; M3 holds by a little; M4 not shown.
- Before this commit the code was tested on answers drawn by a coin and on made-up numbers with a known rule: the gradient written by hand agrees with differences, both networks turn over with the market exactly, the fast fits agree with double precision to 3e-6, and the trained one finds a planted rule (an input that counts in one state only: correlation 0.85 with it after 40 steps on 200,000
  made-up minutes).

## What it would mean

- **M1 and M4 fail:** "not found", together with the smallest made-up rule that the wide fit does find; never "there is nothing". In practice it would say that networks of this kind get no more out of these 43 inputs with the minutes there are, so a bigger one on them is no use of graphics-card hours.
- **M1 or M4 holds:** a lead for the direction part, to be confirmed on new days; how large decides whether it is worth its trouble.
- **M3 holds:** any network for the direction should get the mirror built in; it costs nothing.
- Nothing here is about money.
