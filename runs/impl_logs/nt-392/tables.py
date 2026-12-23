"""NT-392 / NT-394 / NT-136: the evidence tables, rendered from the measurement files of this folder (no TensorFlow).

Reads whichever of these exist and prints one text table per file:
  warmup_reach_explore_np.json  the design search (numpy prototype): each candidate under the choice rule;
  warmup_reach_final.json       the real code, Config.INDICATOR_WARMUP off and fill: the before / after table, the
                                choice rule applied to it, and the prototype checked against the real code;
  scale_measure.json            NT-136 criterion 2: channel RMS and the Bi-GRU gates beyond |4|, per configuration;
  op_count_base.json, op_count_branch.json   the layer's graph size and CPU step time per switch.

The choice rule (warmup_tolerance.txt, fixed before any measurement): a family's repair goes into the switch when, at
the primary tolerance (0.1 x the channel's long-history sd), it lowers the median reach of at least one of the family's
channels and raises no channel's median or 90th-percentile reach by more than 1 bar.

Usage: python tables.py [> tables.txt]
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIMARY = "tol0.1"


def _load(name):
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _rule(rows, before, after, tol=PRIMARY):
    """{family: (lowered channels, channels, max median rise, max p90 rise, passes)} for ``after`` against ``before``."""
    per = defaultdict(lambda: [0, 0, -1e9, -1e9])
    for row in rows.values():
        r = row["reach"][tol]
        if before not in r or after not in r:
            continue
        b, a = r[before], r[after]
        acc = per[row["family"]]
        acc[0] += a["median"] < b["median"]
        acc[1] += 1
        acc[2] = max(acc[2], a["median"] - b["median"])
        acc[3] = max(acc[3], a["p90"] - b["p90"])
    return {f: (lo, n, dm, dp, lo >= 1 and dm <= 1 and dp <= 1) for f, (lo, n, dm, dp) in per.items()}


def _fmt_reach(r):
    return f"{r['median']:4.0f}/{r['p90']:4.0f}/{r['censored']:4.2f}"


def explore(data):
    rows = data["rows"]
    variants = defaultdict(list)
    for row in rows.values():
        for v in row["reach"][PRIMARY]:
            if v not in variants[row["family"]]:
                variants[row["family"]].append(v)
    print("== design search (numpy prototype, warmup_reach_explore_np.json) ==")
    print(f"windows {data['n_windows']}, L {data['L']}, history {data['H']}; long history by {data['long_history_by']}")
    print("per family and candidate, at the primary tolerance 0.1 sd: sum of the channels' median reach, channels whose"
          " median fell, the largest rise of a median and of a p90 (bars), and the rule")
    for fam, vs in variants.items():
        base = sum(row["reach"][PRIMARY]["off"]["median"] for row in rows.values() if row["family"] == fam)
        print(f"  {fam:8s} off: sum of medians {base:5.0f}")
        for v in vs:
            if v == "off":
                continue
            s = sum(row["reach"][PRIMARY][v]["median"] for row in rows.values() if row["family"] == fam)
            lo, n, dm, dp, ok = _rule({k: r for k, r in rows.items() if r["family"] == fam}, "off", v)[fam]
            print(f"  {fam:8s} {v:7s}: sum of medians {s:5.0f}; median fell on {lo}/{n}; max rise median {dm:+.0f}, "
                  f"p90 {dp:+.0f} -> {'qualifies' if ok else 'fails'}")
    print("  per channel, median/p90/censored share at 0.1 sd (off -> each candidate):")
    for key, row in rows.items():
        r = row["reach"][PRIMARY]
        cells = "  ".join(f"{v} {_fmt_reach(r[v])}" for v in r)
        print(f"    {key:24s} {cells}")
    print()


def final(data):
    rows = data["rows"]
    print("== the switch as built (real code, warmup_reach_final.json) ==")
    print(f"windows {data['n_windows']}, L {data['L']}, history {data['H']}; target_scale "
          f"{data['meta']['target_scale']:.2f}, vol_scale {data['meta']['vol_scale']:.3f}")
    print("reach = the first bar from which the window's value stays within tol x sd of the long-history value; "
          "median/p90/censored (share never within, reach = L); bar 1: max |value| and median |window - long|")
    head = (f"  {'channel':24s} {'sd_long':>9s} | {'0.1 sd off':>15s} -> {'fill':>15s} | 0.05: off->fill | "
            f"0.25: off->fill | {'bar1 max off -> fill':>23s} | {'bar1 med err off -> fill':>25s}")
    print(head)
    for key, row in rows.items():
        r, b1, e1 = row["reach"], row["bar1_max_abs"], row["bar1_median_abs_err"]
        same = " (unchanged)" if row.get("unchanged_by_fill") else ""
        print(f"  {key:24s} {row['sd_long']:9.4g} | {_fmt_reach(r[PRIMARY]['off'])} -> {_fmt_reach(r[PRIMARY]['fill'])} | "
              f"{r['tol0.05']['off']['median']:4.0f} -> {r['tol0.05']['fill']['median']:4.0f} | "
              f"{r['tol0.25']['off']['median']:4.0f} -> {r['tol0.25']['fill']['median']:4.0f} | "
              f"{b1['off']:10.4g} -> {b1['fill']:10.4g} | {e1['off']:11.4g} -> {e1['fill']:11.4g}{same}")
    print("  the rule per family (fill against off, primary tolerance):")
    for tol in (PRIMARY, "tol0.05", "tol0.25"):
        res = _rule(rows, "off", "fill", tol)
        for fam, (lo, n, dm, dp, ok) in res.items():
            if tol == PRIMARY or lo:
                changed = any(not row.get("unchanged_by_fill") for row in rows.values() if row["family"] == fam)
                tag = ("passes" if ok else "FAILS") if changed else "not filled (unchanged)"
                print(f"    {tol:7s} {fam:9s} median fell on {lo:2d}/{n:2d}; max rise median {dm:+3.0f}, p90 "
                      f"{dp:+3.0f}: {tag}")
    chk = data.get("prototype_check")
    if chk:
        print("  the prototype against the real code (max |prototype - real| / sd per family; float64 vs float32):")
        per = defaultdict(lambda: [0.0, 0.0, 0.0, ""])
        for key, c in chk.items():
            acc = per[key.split("[")[0]]
            acc[0], acc[1], acc[2] = max(acc[0], c["off_window"]), max(acc[1], c["off_long"]), \
                max(acc[2], c["fill_window"])
            acc[3] = c["variant"]
        for fam, (ow, ol, fw, v) in per.items():
            print(f"    {fam:8s} off window {ow:9.2e}, off long {ol:9.2e}; chosen '{v}' vs real fill {fw:9.2e}")
    print()


def scale(data):
    print("== NT-136 criterion 2 (scale_measure.json) ==")
    print(f"{data['n_windows']} training windows (rng {data['seed']}) of the default fold; Bi-GRU({data['gru_units']}) "
          f"weight draws {data['gru_seeds']}; share of z / r pre-activations beyond |4| (mean and max over the draws)")
    for key, row in data["rows"].items():
        g = row["gru"]

        def share(trunk, gate):
            v = g[trunk][f"{gate}_beyond_4"]
            return f"{sum(v) / len(v):.4f} (max {max(v):.4f})"

        print(f"  {key:24s} finite {row['finite']}, channels {row['n_channels']}, RMS max {row['rms_max']:8.3f} "
              f"median {row['rms_median']:6.3f}, above 5: {row['channels_rms_above_5']:2d}; top {row['top5_rms'][:3]}")
        print(f"  {'':24s} TRUNK none:        z {share('none', 'z')}  r {share('none', 'r')}")
        print(f"  {'':24s} TRUNK standardize: z {share('standardize', 'z')}  r {share('standardize', 'r')}")
    print()


def ops(base, branch):
    print("== graph size and CPU step time (op_count_base.json, op_count_branch.json) ==")
    for name, data in (("base 562211e5", base), ("branch", branch)):
        if not data:
            continue
        print(f"  {name}: src {data['src']}, batch {data['batch']}")
        for key, r in data["rows"].items():
            print(f"    {key:13s} forward {r['forward_ops']:5d} ops ({r['forward_op_types_sha']}), forward+backward "
                  f"{r['forward_backward_ops']:5d} ops ({r['forward_backward_op_types_sha']}), step "
                  f"{r['step_ms_median']:7.2f} ms (IQR {r['step_ms_iqr'][0]:.2f}-{r['step_ms_iqr'][1]:.2f})")
    if base and branch:
        for key in ("off", "ratio_floor"):
            if key in base["rows"] and key in branch["rows"]:
                a, b = base["rows"][key], branch["rows"][key]
                same = (a["forward_op_types_sha"] == b["forward_op_types_sha"]
                        and a["forward_backward_op_types_sha"] == b["forward_backward_op_types_sha"])
                print(f"  {key}: base and branch graphs {'identical, op for op' if same else 'DIFFER'} "
                      f"({a['forward_backward_ops']} vs {b['forward_backward_ops']} forward+backward ops)")
    print()


def main():
    for name, fn in (("warmup_reach_explore_np.json", explore), ("warmup_reach_final.json", final),
                     ("scale_measure.json", scale)):
        data = _load(name)
        if data is not None:
            fn(data)
    base, branch = _load("op_count_base.json"), _load("op_count_branch.json")
    if base or branch:
        ops(base, branch)


if __name__ == "__main__":
    main()
