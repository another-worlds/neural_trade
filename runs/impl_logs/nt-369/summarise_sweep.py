"""Print the floor sweep (floor_sweep.json) as one table per normaliser: per floor F, the largest response of the guarded
families' channels and of P(up) to 1e-6 / 1e-5 noise and (window_sigma) to the price level x3 / x0.37, and how much of
the clean reference windows the floor changes.

Usage: python summarise_sweep.py floor_sweep.json
"""
import json
import sys

d = json.load(open(sys.argv[1]))
GUARDED = ("rsi", "cci", "adx", "stoch", "willr")
for kind in ("window_relative", "window_sigma"):
    print(f"\n== {kind}")
    runs = {k.split("F=")[1]: v for k, v in d["runs"].items() if k.startswith(kind + "/")}
    for F, rec in runs.items():
        cols = []
        for key in [k for k in rec if k.startswith(("noise_", "level_"))]:
            s = rec[key]
            fam = {g: max(v for c, v in s["family_channel_max"].items() if c.startswith(g + ".")) for g in GUARDED}
            other = max(v for c, v in s["family_channel_max"].items() if c.split(".")[0] not in GUARDED)
            cols.append(f"{key}: " + " ".join(f"{g}={fam[g]:.3g}" for g in GUARDED)
                        + f" other={other:.2g} pup={max(s['pup_maxdiff']):.3g}")
        print(f"F={F}")
        for c in cols:
            print("   " + c)
        b = rec.get("binding_on_clean")
        if b:
            print(f"   clean: windows changed {b['windows_with_any_change']}/3000, share of cells "
                  f"{b['share_of_channel_cells_changed']:.2e}, cells per family "
                  + str({k: v for k, v in b['cells_changed_per_family'].items() if v})
                  + f", max change {dict((k, round(v, 2)) for k, v in b['max_change_per_family'].items() if v)}"
                  + f", P(up) max change {max(b['pup_max_change']):.3g}")
