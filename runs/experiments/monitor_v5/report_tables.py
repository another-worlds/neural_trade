"""monitor_v5 (NT-356): print the REPORT's tables from the study's result files (cells_wall.tsv, calibration/,
oos/results.json, criterion4.json). Formatting only; no detector value is computed here. CPU, no TensorFlow.

Run: python report_tables.py > tables.txt
"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = HERE.parents[2] / "runs" / "scenarios"


def rows():
    with open(HERE / "cells_wall.tsv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def status(r):
    p = STORE / r["scenario"] / r["cell_dir"] / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    cal = json.loads((HERE / "calibration" / "thresholds.json").read_text(encoding="utf-8"))
    res = json.loads((HERE / "oos" / "results.json").read_text(encoding="utf-8"))
    c4 = json.loads((HERE / "criterion4.json").read_text(encoding="utf-8"))
    stats = {s["item"]: s for s in json.loads((HERE / "calibration" / "cell_statistics.json").read_text(encoding="utf-8"))}
    ho_cells = {c["item"]: c for c in res["held_out"]["per_cell"]}

    print("## Launches\n")
    print("| slot | phase | item | run id | mode | epochs (served) | wall s | status | grad_share_low worst | "
          "grad_share_high worst |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows():
        st = status(r)
        ep = f"{st.get('epochs_completed', '-')} ({st.get('weights_epoch', '-')})" if st else "-"
        lo = hi = "-"
        if r["item"] in stats and r["status"] == "done":
            w = stats[r["item"]]["worst"]
            lo, hi = f"{w['grad_share_low']:.5f}", f"{w['grad_share_high']:.4f}"
        elif r["item"] in ho_cells and r["status"] == "done":
            v = ho_cells[r["item"]]["v5"]
            lo, hi = f"{v['grad_share_low']['worst']:.5f}", f"{v['grad_share_high']['worst']:.4f}"
        print(f"| {r['slot']} | {r['phase']} | {r['item']} | {r['cell_dir']} | {r['kind']} | {ep} | {r['wall_s']} | "
              f"{r['status']} | {lo} | {hi} |")

    print("\n## Calibration rules\n")
    for n, r in cal["rules"].items():
        v = sorted(cal["window_values"][n].values())
        print(f"- {n}: W {r['W']}, k {r['k']}, window statistics min {v[0]:.5g} / median {statistics.median(v):.5g} / "
              f"max {v[-1]:.5g}; order statistic {r['order_statistic']:.6g} (window {r['most_extreme_window']}); "
              f"bound {r['structural_bound']}; binds: {r['binds']}; threshold {r['threshold']}; stated budget "
              f"{r['stated_budget']:.4f}; Beta 5-95% {r['beta_5_95'][0]:.4f}-{r['beta_5_95'][1]:.4f}")
    print(f"- in-sample v5 fires: {cal['in_sample_v5']}")

    print("\n## Held out\n")
    print("| detector | sev budget | v5 y/m | p | verdict | CP 95% | v2 y/m |")
    print("|---|---|---|---|---|---|---|")
    for n, r in res["held_out"]["table"].items():
        a, b = r["v5"], r["v2"]
        cp = "-" if a["cp95"][0] is None else f"{100 * a['cp95'][0]:.1f}-{100 * a['cp95'][1]:.1f}%"
        print(f"| {n} | {a['alpha']:g} | {a['y']}/{a['m']} | {a['p']:.3f} | {a['verdict']} | {cp} | {b['y']}/{b['m']} |")
    for n in ("grad_share_low", "grad_share_high"):
        r = res["held_out"]["table"][n]
        print(f"- {n}: threshold {r['threshold_v5']}; predictive tail {r['predictive_tail_v5']:.3f}; margins: "
              + ", ".join(f"{w} {v:.5g}" for w, v in sorted(r["margins"].items(), key=lambda kv: kv[1])))

    print("\n## Injected\n")
    for k, v in res["injected_gpu"].items():
        print(f"- {k}: pass {v.get('pass')}; fired {v.get('fired')}; values "
              + "; ".join(f"{n} " + ", ".join(f"e{e} {x:.3g}" for e, x in v.get('values', {}).get(n, []))
                          for n in ("grad_share_low", "grad_share_high")))
    sc = res["injected_cpu"]
    print(f"- CPU scaling: tau {sc['tau']}, theta {sc['theta']}, pass {sc['pass']}, fails {sc['fails']}")
    print("\n| term | fires low when weight x c <= (median, range over cells) | fires high when weight x c >= |")
    print("|---|---|---|")
    for t, d in sc["terms"].items():
        f = (lambda x: "-" if not x else f"{x['median']:.3g} ({x['min']:.3g} to {x['max']:.3g})")
        print(f"| {t} | {f(d['low'])} | {f(d['high'])} |")

    print("\n## Pilot\n")
    p = res["pilot"]
    print({k: p.get(k) for k in ("outcome", "same_training", "first_difference", "weights_sha", "weights_equal",
                                 "sec_per_step", "walls", "cells")})
    print(p.get("epoch_seconds"))
    for d in p.get("vs_nt312_D", []):
        print("vs NT-312", d["run"], d["epochs_compared"], d["equal_values"], d["different_values"],
              d["first_differences"][:2])

    print("\n## Paired comparison\n")
    pr = res["paired"]
    print(pr["n_pairs"], json.dumps(pr["tests"]), pr["label"])
    for x in pr["pairs"]:
        print(f"| {x['item']} | {x['twin']} | {x['diff']['served_val_loss']} | {x['diff']['epoch1_val_loss']} | "
              f"{x['diff']['served_epoch']} |")

    print("\n## Criterion 4 (trunk, pooled)\n")
    for t in ("point", "dir", "nll", "crps", "coherence", "t_perp", "hd", "ife", "vol", "casimir", "inter_reg",
              "vac_overflow"):
        a = c4["pooled"].get(f"share/trunk/{t}")
        b = c4["pooled"].get(f"cos/trunk/{t}")
        v = c4["pooled"].get(f"value/{t}")
        if a:
            print(f"| {t} | {a['median']:.4f} ({a['min']:.4f} to {a['max']:.4f}) | {b['median']:.3f} ({b['min']:.3f} "
                  f"to {b['max']:.3f}) | {v['median']:.4f} ({v['min']:.4f} to {v['max']:.4f}) |")
    print("\n## Probe cost (fast path) and GPU time\n")
    print(res["probe_cost_fast"])
    print(res["gpu_time"])


if __name__ == "__main__":
    main()
