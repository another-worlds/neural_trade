# REPORT: even_s1, a part of the direction that does not turn over with the price adds nothing to the formula; a product of two RSIs worth +0.002 AUC would have been seen

Stage 1, CPU. **First look:** SPEC and `run.py` were committed before any real number (b3c62efa, 16:42); 6 minutes for the real markets, one for the planted ones; the code had been tried on answers drawn by a coin, where it finds nothing. **Second look:** `SPEC_second.md` and `second.py`, committed before any number (003d2320, 17:31), 6 minutes.
`python run.py`, `python run.py planted`, `python run.py report`; `python second.py`, `python second.py report`.

**Checked independently** at 17:29 (`qa-deep`, the thirteenth check): V2 recomputed with own code to the last digit, the inputs mirrored and compared. **One reading was refused:** "real prices hold no such part". A simulation showed that the first look could not have seen a weak rule. The second look answers that. **Checked at 18:25:** its numbers recomputed and equal; points 3 and 5 are now limited to what was measured.

## Answer

1. **First look: 554 columns that stay the same when the market is turned over** (the state, every product of two signed inputs, every product of two state inputs) add +0.0001 AUC [-0.0006, +0.0004] to the odd formula since 2021 and +0.0001 [-0.0013, +0.0014] on Binance. V1 and V2 fail. But the parts were added with fixed weights that make the even part ten times too small.
2. **Second look, with weights fitted on earlier blocks: still nothing.** All 554 columns +0.0002 [-0.0004, +0.0005], the 28 products of the seven RSIs +0.0000 [-0.0005, +0.0004] since 2021 (W1, W2 fail); on Binance -0.0002 [-0.0011, +0.0007] and -0.0004 [-0.0010, +0.0002].
3. **And this time it is known what would have been seen.** A made-up product of RSI 14 and RSI 60, worth +0.0023 if it were known exactly, comes out as +0.0014 and +0.0019 with the 28 columns and as +0.0007 and +0.0012 with all 554; one worth +0.0059 as +0.005 and +0.004. **So on Bitstamp since 2021 a product of two RSIs that would add +0.002 AUC or more to the formula is not there, as far as two draws of one such product can say.** One below about +0.001 would be missed, and so would another even rule below about +0.0015 to 0.002 among the 554 columns. For Binance nobody measured what could be seen.
4. **Alone the even part is not a coin since 2021:** 0.5104, that is +0.0104 [+0.0053, +0.0133] (W3 holds). On Binance this is not shown (+0.0013 [-0.0053, +0.0078]). If it were independent of the formula it should add about +0.0010; it adds less, and why was not looked into.
5. **For the network this is an inference, not a measurement.** What was measured is what even columns add to the formula. If they add nothing there, a network that does not find a product of two RSIs (`planted_indicator_v1`, X20 and X35) probably loses little on real prices. Point 4 is a reason for care: even and odd information are not independent here.
6. **A formula finds that product at once where it exists.** Trained on the network's own thirty days, the even part has 94 and 96% of the edge on X20 and X35, where the network has 42 and 60%. That says nothing about rules as weak as real ones: the planted edge there is about forty times larger.
7. **But both parts together are a bad idea on thirty days.** On R10, where one plain indicator is planted, the sum keeps 15% of the edge and the odd part alone 77%: 554 columns without a signal are 554 columns of noise. V3 fails because of it.

| rule | | |
|---|---|---|
| V1, sum - odd part, 160 Bitstamp blocks since 2021 (98.3%) | today +0.0001 [-0.0006, +0.0004], up on 83; later +0.0001 [-0.0006, +0.0004] | **does not hold** |
| V2, the same on 23 Binance blocks (98.3%) | today +0.0001 [-0.0013, +0.0014], up on 11; later +0.0000 [-0.0013, +0.0013] | **does not hold** |
| V3, both parts find what was planted | X20 0.93, X35 0.98, **R10 0.15**, N0 0.4887 | **does not hold** |
| W1, all 554 columns with fitted weights, since 2021 (98.3%) | today +0.0002 [-0.0004, +0.0005], up on 84; later +0.0002 [-0.0004, +0.0005] | **does not hold** |
| W2, the 28 products of RSIs with fitted weights, since 2021 (98.3%) | today +0.0000 [-0.0005, +0.0004], up on 75; later +0.0000 [-0.0005, +0.0003] | **does not hold** |
| W3, the even part alone - a coin, since 2021 (98.3%) | today +0.0104 [+0.0053, +0.0133], up on 115; later +0.0097 [+0.0049, +0.0124] | **holds** |

## Beside the rules

| planted market (network's thirty days) | planted score | both parts | odd part | even part | default network |
|---|---|---|---|---|---|
| X20, a weak product of two RSIs (4 folds) | 0.5833 | 0.5777 | 0.5090 | **0.5780** | 0.5352 |
| X35, the same, stronger (2) | 0.6503 | 0.6471 | 0.5569 | **0.6444** | 0.5905 |
| R10, one plain RSI (3) | 0.5398 | 0.5058 | **0.5305** | 0.4852 | 0.5311 |
| N0, nothing (2) | 0.5025 | 0.4887 | 0.4948 | 0.4945 | 0.4953 |

- **No group does better:** the state alone -0.0002, products of signed inputs +0.0000, products of state inputs -0.0001 since 2021. No penalty changes that: from the weakest to the strongest the difference since 2021 runs from -0.0028 to +0.0001.
- The odd part is that of `length_s1` to the last stored digit.

## What follows

- **For the direction part of the network (NT-520):** products of a signed indicator with the state of the market, yes (`beyond_rsi_s1`, `length_s1`). Products of two signed indicators, no: nothing worth +0.002 is there, and on short training blocks they hurt.
- **X20 and X35 are no test for a direction formula that is meant for real prices.** `planted_indicator_v1` proposed them as one this afternoon; that was wrong. They remain a test of what a network is able to represent.
- **For the default network:** its indicators, its GRU and its attention can represent even rules. On these prices nothing that adds to the formula was found.

## Limits

Linear in 554 fixed columns: an even rule of another form would not be seen, and a weak one inside them (below about +0.002) would not either. The columns turn over, or stay, only nearly: under a mirrored price the indicators built on raw prices agree with their mirror to a correlation of 0.9998, the products of two of them to 0.9989 or more (the check). The made-up answers are drawn minute by minute from the formula and the rule; real ones are not that tidy. 10 to 20 minutes only; `tail_reversal_s1` and `horizon_s1` saw purchases after falls earn more than sales after rises at horizons of hours, which is an even part. All these blocks have been scored many times today.

## Files

`SPEC.md`, `run.py`, `SPEC_second.md`, `second.py`, `out/`.
