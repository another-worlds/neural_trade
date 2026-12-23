"""NT-446 (1), (2): the tables of interval_rule_study.json, and the selection rule of interval_rule_study.py's docstring
applied mechanically (the choice is computed here, not picked by hand).

Run: python study_tables.py [interval_rule_study.json]  ->  prints markdown, writes study_tables.json beside it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

LIMIT = 0.08
NS = (1500, 3000, 7236, 14851)
DESIGNS = ("sim", "real")
BOOT_METRICS = ("auc", "mcc", "corr", "corr_var_err2_spearman", "pit_ks")
# interval -> (candidates, today's candidate, the key that ranks the passing candidates)
BANDS = {
    "reliability": (("HAC lag h", "clusters max(80, 2h)", "chunks"), ("HAC lag h", "clusters max(80, 2h)")),
    "decile_mean": (("NW lag 2h", "chunks"), ("NW lag 2h",)),
    "skill": (("NW lag 2h", "chunks"), ("NW lag 2h",)),
    "corr": (("Bartlett design effect", "chunks"), ("Bartlett design effect",)),
    "pit": (("mean Bartlett factor 3h", "Bartlett factor 3h per bin", "chunks per bin"), ("mean Bartlett factor 3h",)),
    "tails": (("Wilson, Bartlett factor 3h", "Wilson, chunk factor, t"), ("Wilson, Bartlett factor 3h",)),
    "coverage": (("Bartlett factor 3h", "Bartlett factor over the window"), ("Bartlett factor 3h",)),
    "rms": (("circular bootstrap 3h", "chunks"), ("circular bootstrap 3h",)),
    "rank_diff": (("circular bootstrap 200", "chunks"), ("circular bootstrap 200",)),
    "confidence_gap": (("MBB 80 percentile", "chunks"), ("MBB 80 percentile",)),
}
CHUNKY = {"chunks", "chunks per bin", "Wilson, chunk factor, t"}


def get(T, design, n, key):
    v = (T.get(f"{design}|{n}") or {}).get(key)
    return (float("nan"), 0) if v is None else (float(v[0]), int(v[1]))


def size_of(T, interval, cand, design, n):
    if interval.startswith("boot_z"):
        vals = [get(T, design, n, f"boot_z {m}|{cand}|size") for m in BOOT_METRICS]
        vals = [v for v in vals if v[1] > 0]
        return (max(v[0] for v in vals), min(v[1] for v in vals)) if vals else (float("nan"), 0)
    if interval == "rms":
        return get(T, design, n, f"rms|{cand}|size")
    return get(T, design, n, f"{interval}|{cand}|size")


def passes(T, interval, cand, n):
    """Size <= LIMIT in both designs at length n (the RMS band: the sim design only, as pre-registered)."""
    designs = ("sim",) if interval == "rms" else DESIGNS
    out = []
    for d in designs:
        s, cnt = size_of(T, interval, cand, d, n)
        out.append(cnt > 0 and math.isfinite(s) and s <= LIMIT)
    return all(out)


def merit(T, interval, cand):
    """boot_z: the mean power over the metrics and designs at 7,236 and 14,851 (higher is better); a band: the mean
    median half-width there (lower is better, returned negated)."""
    vals = []
    for d in (("sim",) if interval == "rms" else DESIGNS):
        for n in (7236, 14851):
            if interval == "boot_z":
                vals += [get(T, d, n, f"boot_z {m}|{cand}|power")[0] for m in BOOT_METRICS]
            elif interval == "rms":
                vals.append(-get(T, d, n, f"rms|{cand}|half-width")[0])
            else:
                vals.append(-get(T, d, n, f"{interval}|{cand}|half-width")[0])
    vals = [v for v in vals if math.isfinite(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def choose(T, interval, cands, today):
    long_ok = {c: passes(T, interval, c, 7236) and passes(T, interval, c, 14851) for c in cands}
    kept = [c for c in today if long_ok[c]]
    if kept:
        # the reliability bars have two rules today (calibration_plots, the direction figure) and NT-015 (2) wants
        # one: when both pass, the one with the narrower bands (rule 3's measure) - not in the pre-registration
        chosen = max(kept, key=lambda c: merit(T, interval, c))
        why = ("rule 2: today's rule passes at 7,236 and 14,851" if len(kept) == 1 else
               "rule 2, both of today's rules pass; NT-015 (2) keeps the one with the narrower bands")
    else:
        ok = [c for c in cands if long_ok[c]]
        if not ok:
            return {"chosen": today[0], "why": "rule 5: no candidate passes at 7,236 and 14,851; size not held",
                    "resolved_from": None, "long_ok": long_ok}
        best = max(ok, key=lambda c: merit(T, interval, c))
        chosen, why = best, "rule 3: the passing candidate with the best power / width"
        for c in ok:
            if c in CHUNKY and c != best:
                mb, mc = merit(T, interval, best), merit(T, interval, c)
                close = (abs(mb - mc) <= 0.02) if interval == "boot_z" else (abs(mc) <= 1.10 * abs(mb))
                if close:
                    chosen, why = c, "rule 3: the chunk rule, within 0.02 of power or 10% of width of the best"
    shortest = None
    for n in NS:
        if all(passes(T, interval, chosen, m) for m in NS if m >= n):
            shortest = n
            break
    return {"chosen": chosen, "why": why, "resolved_from": shortest, "long_ok": long_ok,
            "merit": {c: merit(T, interval, c) for c in cands}}


def fmt(v, cnt=None, d=3):
    if not math.isfinite(v):
        return "-"
    s = f"{v:.{d}f}"
    return f"**{s}**" if cnt is not None and v > LIMIT else s


def main(path):
    T = json.loads(Path(path).read_text(encoding="utf-8"))
    L, choices = [], {}
    head = "| candidate | " + " | ".join(f"{d} {n}" for d in DESIGNS for n in NS) + " |"
    sep = "|---|" + "---|" * (len(DESIGNS) * len(NS))
    # boot_z, per metric
    L += ["### boot_z (the report's ranked metrics): size at a nominal 5% (bold: above 0.08)", "", head, sep]
    for m in BOOT_METRICS:
        for cand in ("MBB 80", "MBB 720", "chunks"):
            cells = [fmt(*get(T, d, n, f"boot_z {m}|{cand}|size")) for d in DESIGNS for n in NS]
            L.append(f"| {m}, {cand} | " + " | ".join(cells) + " |")
    L += ["", "### boot_z: power (share of z >= 1.96 in the power designs)", "", head, sep]
    for m in BOOT_METRICS:
        for cand in ("MBB 80", "MBB 720", "chunks"):
            cells = [fmt(get(T, d, n, f"boot_z {m}|{cand}|power")[0]) for d in DESIGNS for n in NS]
            L.append(f"| {m}, {cand} | " + " | ".join(cells) + " |")
    choices["boot_z"] = choose(T, "boot_z", ("MBB 80", "MBB 720", "chunks"), ("MBB 80",))
    for interval, (cands, today) in BANDS.items():
        designs = ("sim",) if interval == "rms" else DESIGNS
        h2 = "| candidate | " + " | ".join(f"{d} {n}" for d in designs for n in NS) + " |"
        s2 = "|---|" + "---|" * (len(designs) * len(NS))
        L += ["", f"### {interval}: size (bold: above 0.08) / median half-width", "", h2, s2]
        for cand in cands:
            cells = []
            for d in designs:
                for n in NS:
                    s, cnt = size_of(T, interval, cand, d, n)
                    hw = get(T, d, n, f"{interval}|{cand}|half-width")[0]
                    cells.append(f"{fmt(s, cnt)} / {fmt(hw, None, 4)}")
            L.append(f"| {cand} | " + " | ".join(cells) + " |")
        choices[interval] = choose(T, interval, cands, today)
    L += ["", "### The selection rule applied", "", "| interval | chosen | why | resolved from (bars) |", "|---|---|---|---|"]
    for k, c in choices.items():
        L.append(f"| {k} | {c['chosen']} | {c['why']} | {c['resolved_from'] if c['resolved_from'] else 'never'} |")
    L += ["", "Truths (pooled per design and length):", ""]
    for key in sorted(T):
        L.append(f"- {key}: draws {T[key].get('draws')}, cpu {T[key].get('cpu_seconds')} s, "
                 f"truths {json.dumps(T[key].get('truths'))}")
    out = Path(path).with_name("study_tables.json")
    out.write_text(json.dumps(choices, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("interval_rule_study.json")))
