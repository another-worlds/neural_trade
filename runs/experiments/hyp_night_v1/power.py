"""How much new data would confirm each lead of the night? python power.py -> prints, power.json

Years of new market data after which a two-sided 95% test would detect the lead in 4 cases out of 5, if its true size is what tonight measured and the noise stays the same. The leads were
picked because they looked good, so their true size is probably smaller and more data will probably be needed. (Corrected at 11:36 after an independent check: the figure that takes each year as
one case divided a t interval over seven years by the normal quantile.)"""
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


def blocks(r, level=.95, least=0.0):
    """Blocks a paired t test needs to put the lower bound above ``least``, from ``r`` = {n, mean, lo, hi}, a paired t interval of that level over n blocks."""
    up = (1 + level) / 2
    sd = (r["hi"] - r["lo"]) / 2 / student.ppf(up, r["n"] - 1) * r["n"] ** .5
    for n in range(2, 100000):
        q = student.ppf(up, n - 1)
        if nct.sf(q, n - 1, (abs(r["mean"]) - least) / sd * n ** .5) >= .8:
            return n


def paired(x, level):
    """The t interval of paired differences."""
    x = np.array(x)
    h = student.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return dict(n=len(x), mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h))


def chance(r, n):
    """How often ``n`` new blocks would show the effect of ``r`` above zero."""
    sd = (r["hi"] - r["lo"]) / 2 / student.ppf(.975, r["n"] - 1) * r["n"] ** .5
    return float(nct.sf(student.ppf(.975, n - 1), n - 1, abs(r["mean"]) / sd * n ** .5))


def years(est, lo, hi):
    return YEARS * ((norm.ppf(.975) + norm.ppf(.8)) * (hi - lo) / 2 / norm.ppf(.975) / est) ** 2


if __name__ == "__main__":
    har, unseen, v1 = load("unseen_days_s2/out/har.json")["tests"], load("unseen_days_s2/out/report.json")["tests"], load("other_years_s3/out/report.json")["tests"]["V1"]
    f1, fills = load("policynet_s1/out/followup.json")["tests"]["F1"], load("tail_reversal_s1/out/fills.json")["open in, open out"]
    crash = fills["longs"]                                              # its trades come in episodes, but the interval that keeps the trades of one month together is the narrower one:
    assert fills["all"]["ci_months"][1] - fills["all"]["ci_months"][0] < fills["all"]["ci_trades"][1] - fills["all"]["ci_trades"][0]
    five = load("slow_money_s1/table.json")["against_hold"]["manual search, best 5"]
    out = {}
    form = load("auc_fair_s1/out/report.json")["claims"]["C4"]["fair"][0]                                                  # the formula that remembers all days, the old ones less; over far pairs since 18:55 (before: ten blocks by the usual AUC)
    n = blocks(v1, .975, v1["effect"])                                  # since 18:05: by the rule that the stage 3 failed (lower bound of 97.5% at +0.005), with the spread of its fifteen stretches of 2021 to 2025
    old, new = load("deep_history_s1/out/extra.json")["size"], load("unseen_days_s2/out/report.json")["blocks"]      # the same comparison, HAR - the head as served, on the 23 Binance blocks (corrected at 18:40)
    year = paired([q["HAR"] - q["network as served"] for q in old.values()] + [h - new[k]["size"]["net as served"][1] for k, h in load("unseen_days_s2/out/har.json")["blocks"].items()], .975)
    rest = paired([q["har"][1] - q["none"][1] for k, q in load("other_years_s3/out/scores.json").items() if k not in ("b119", "b171")], .975)       # without the two blocks that hold half of the gain
    out["HAR - default network, size at 15 min"] = dict(blocks=n, years=n * BLOCK_DAYS / 365.25, blocks_above_zero=blocks(v1, .975), blocks_at_the_mean_and_spread_of_the_binance_year=blocks(year, .975, v1["effect"]), blocks_at_its_spread_only=blocks(dict(year, mean=v1["mean"]), .975, v1["effect"]),
                                                         blocks_without_the_two_large_ones=blocks(rest, .975, v1["effect"]))
    for name, r in (("size networks - HAR", har["size - har"]), ("best blend - default network, direction", unseen["U1"]), ("fading formula - default network, direction", form)):
        n = blocks(r)
        out[name] = dict(blocks=n, years=n * BLOCK_DAYS / 365.25)
    luck = load("policynet_s1/out/seedluck.json")["tests"]["F1"]        # the interval with the luck of the seeds, measured in that study, and its years taken as single cases
    out["learned products in the network trained on profit"] = dict(years=years(f1["diff"], *luck["seeds_and_days"]), years_days_only=years(f1["diff"], f1["lo"], f1["hi"]),
                                                                    years_if_each_year_is_one_case=blocks(dict(n=len(luck["years"]["by_year"]), **{k: luck["years"][k] for k in ("mean", "lo", "hi")})))
    out["buying after a crash"] = dict(years=years(crash["net_bps"], *crash["ci_trades"]), trades=crash["n"])
    out["five slow rules - buy and hold"] = dict(years=years(*five))
    for k, v in out.items():
        print(f"{k:52s} {v['years']:6.2f} years" + (f" = {v['blocks']} blocks of {BLOCK_DAYS:.1f} days" if "blocks" in v else "") + "".join(f"; {q} {x:.1f}" for q, x in v.items() if q.startswith("years_")))
    out["fading formula - default network, direction"]["blocks_above_the_effect_worth_having"] = blocks(form, .95, .005)
    few = {n: chance(form, n) for n in range(5, 18)}                     # the direction formula: what waiting for more days buys
    print("the direction formula, chance to show it on n new blocks: " + ", ".join(f"{n}: {q:.2f}" for n, q in few.items()))
    json.dump(dict(block_days=BLOCK_DAYS, years_observed=YEARS, need=out, formula_chance=few), open(HERE / "power.json", "w", encoding="utf-8"), indent=1)
