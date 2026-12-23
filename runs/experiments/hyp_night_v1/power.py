"""How much new data would confirm each lead of the night? python power.py -> prints, power.json

For a two-sided 95% test with 80% power, if the true effect is the one measured tonight and the noise stays the same. The leads were picked because they
looked good, so their true effects are probably smaller and the real need is longer: every number is a lower bound."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import nct, norm
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
X = HERE.parent
BLOCK_DAYS, YEARS = 14851 / 1440, (np.datetime64("2025-07-20") - np.datetime64("2019-01-01")).astype(int) / 365.25


def load(p):
    return json.load(open(X / p, encoding="utf-8"))


def blocks(r):
    """Blocks a paired t test needs, from ``r`` = {n, mean, lo, hi}, a paired t interval over n blocks."""
    sd = (r["hi"] - r["lo"]) / 2 / student.ppf(.975, r["n"] - 1) * r["n"] ** .5
    for n in range(2, 100000):
        q = student.ppf(.975, n - 1)
        if nct.sf(q, n - 1, abs(r["mean"]) / sd * n ** .5) >= .8:
            return n


def years(est, lo, hi):
    return YEARS * ((norm.ppf(.975) + norm.ppf(.8)) * (hi - lo) / 2 / norm.ppf(.975) / est) ** 2


if __name__ == "__main__":
    har, unseen = load("unseen_days_s2/out/har.json")["tests"], load("unseen_days_s2/out/report.json")["tests"]
    f1, crash = load("policynet_s1/out/followup.json")["tests"]["F1"], load("tail_reversal_s1/out/fills.json")["open in, open out"]["longs"]
    five = load("slow_money_s1/table.json")["against_hold"]["manual search, best 5"]
    out = {}
    for name, r in (("HAR - default network, size at 15 min", har["har - net"]), ("size networks - HAR", har["size - har"]), ("best blend - default network, direction", unseen["U1"])):
        n = blocks(r)
        out[name] = dict(blocks=n, years=n * BLOCK_DAYS / 365.25)
    luck = load("policynet_s1/out/seedluck.json")["tests"]["F1"]        # the interval with the luck of the seeds, measured in that study, and its years taken as single cases
    out["learned products in the network trained on profit"] = dict(years=years(f1["diff"], *luck["seeds_and_days"]), years_days_only=years(f1["diff"], f1["lo"], f1["hi"]),
                                                                    years_if_each_year_is_one_case=years(*(luck["years"][k] for k in ("mean", "lo", "hi"))))
    out["buying after a crash"] = dict(years=years(crash["net_bps"], *crash["ci_trades"]), trades=crash["n"])
    out["five slow rules - buy and hold"] = dict(years=years(*five))
    for k, v in out.items():
        print(f"{k:52s} {v['years']:6.2f} years" + (f" = {v['blocks']} blocks of {BLOCK_DAYS:.1f} days" if "blocks" in v else "") + "".join(f"; {q} {x:.1f}" for q, x in v.items() if q.startswith("years_")))
    json.dump(dict(block_days=BLOCK_DAYS, years_observed=YEARS, need=out), open(HERE / "power.json", "w", encoding="utf-8"), indent=1)
