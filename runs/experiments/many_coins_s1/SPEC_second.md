# SPEC of the second look: do the 24-hour calls of the model on top pay on days that nobody has scored with it?

Written after `fast.py` and `after.py`, before any price of these coins after 2025-07-20 was loaded. Two things came out of the first look: the model on top forecasts better than the formula of one coin (F4, +0.0041 AUC [+0.0022, +0.0059], shown), and its strictest tenth of the calls for 24 hours earned +77 bps before
costs [+37, +116], where a round trip costs 20. The second was picked afterwards as the best of 32 cells, so it needs other days.

**Days:** 2025-10-01 to 2026-09-22 without the five closed blocks: about 315 days. An answer that touches a closed minute (2025-07-21 to 2025-09-30, or one of the five blocks) is neither scored nor learned from; closed days serve as past prices and turnover only. Nothing after 2026-09-22 08:38 is kept.

**Models:** those of `fast.py` without any change, trained again on 2025-10-01, 2026-01-01, 04-01 and 07-01 on what was known then. The coins of 2025 are the same eight; those of 2026 are the eight with the largest turnover from October to December 2025.

**Rules:**
- **S1** the model on top against the formula of one coin: AUC, all eight coins, mean of the four horizons, by calendar month, t interval 95%. Holds when it lies above zero. If the gain is what it was, twelve months show it in about half of the cases.
- **S2** the strictest tenth of its calls for 24 hours, all eight coins (a call is strict when its promise is above the largest tenth of the year before): bps before costs, 95% interval from 30-day runs. **Pays** when the interval lies above 20, **earns** when it lies above zero. The interval will be about ±95 bps wide, so the lead
  can hardly be proven here. What decides is the mean: above 20 it stays a lead and a network for many coins is worth trying; at 20 or below it is dropped.
- **S3** beside: the account of `after.py` that follows these calls, coins or cash, 10 bps a side, against holding the eight coins.
