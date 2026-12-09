"""nt417_overfit_s2: the REPORT's tables, printed from results.json (D-074: no number in the REPORT is typed by hand).
Written before its first use, while the cells ran. CPU only.

Run: PYTHONIOENCODING=utf-8 python report_tables.py > logs/report_tables.md
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = json.load(open(HERE / "results.json", encoding="utf-8"))
ARMS = ("train90", "compact", "train60")


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.4f}"


def ci(x, fmt="{:+.4f}"):
    if not x or x.get("mean") is None:
        return "n/a"
    lo, hi = x.get("lo"), x.get("hi")
    if lo is None or (isinstance(lo, float) and math.isnan(lo)):
        return fmt.format(x["mean"])
    return f"{fmt.format(x['mean'])} [{fmt.format(lo)}, {fmt.format(hi)}]"


def main():
    rules, sec, cells = RES["rules"], RES["secondary"], RES["cells"]
    print("### Outcome per arm (crpss_c: h1 CRPSS on control's 30-day const_var of the fold)\n")
    print("| arm | complete folds | mean d [95% CI] | sd | folds d > 0 | mean g (dir AUC) [95% CI] | guard | collapse | "
          "outcome |")
    print("|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        r = rules[a]
        if "d" not in r:
            print(f"| {a} | {r['n']} ({', '.join(str(f) for f in r['folds'])}) | | | | | | | {r['label']} |")
            continue
        d, g = r["d"], r["g"]
        print(f"| {a} | {r['n']} ({', '.join(str(f) for f in r['folds'])}) | {ci(d)} | {d['sd']:.4f} | "
              f"{d['pos']}/{d['n']} | {ci(g)} | {'holds' if r['guard_holds'] else 'fails'} | "
              f"{'none' if r['no_collapse'] else '; '.join(r['collapse'])} | {r['label']} |")
    print("\nMissing folds (planned, not complete): " + "; ".join(
        f"{a}: {rules[a]['missing'] or 'none'}" for a in ARMS))
    print("\n### Per fold\n")
    print("| arm | fold | crpss_c arm | crpss_c control | d | stored crpss arm | const_var ratio | dir arm | dir control "
          "| g | served arm (steps) | served control (steps) | epochs run arm |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        r = rules[a]
        for f in r["folds"]:
            ca, cc = cells[a][str(f)], cells["control"][str(f)]
            print(f"| {a} | {f} | {f4(ca['crpss_c'])} | {f4(cc['crpss_c'])} | {f4(ca['crpss_c'] - cc['crpss_c'])} | "
                  f"{f4(ca['stored_crpss']['1'])} | {ca['const_var_ratio_h1']:.4f} | {ca['dir']:.4f} | "
                  f"{cc['dir']:.4f} | {f4(ca['dir'] - cc['dir'])} | {ca['served']} ({ca['served_steps']}) | "
                  f"{cc['served']} ({cc['served_steps']}) | {ca['ran']} |")
    print("\n### Levels on one yardstick (mean crpss_c over the arm's folds)\n")
    print("| arm | arm | control | rv_gauss | HAR | control's gap to HAR | share of the gap the arm closes |")
    print("|---|---|---|---|---|---|---|")
    for a, lv in (RES.get("levels") or {}).items():
        print(f"| {a} | {ci(lv['arm'])} | {ci(lv['control'])} | {lv['rv_gauss']['mean']:+.4f} | {lv['har']['mean']:+.4f} "
              f"| {lv['control_gap_to_har']:+.4f} | {lv['share_of_gap_closed']:+.2f} |")
    print("\n### The yardstick shift of the data arms (stored h1 CRPSS minus crpss_c)\n")
    for a in ("train90", "train60"):
        y = sec.get(f"yardstick_{a}")
        if y:
            rat = y["const_var_ratio_h1"]
            print(f"- {a}: {ci(y['shift_stored_minus_c'])}; const_var CRPS ratio (arm block / control block) "
                  f"{min(rat):.4f} .. {max(rat):.4f}")
    print("\n### Secondaries (mean over the arm's folds; paired arm - control with its 95% CI)\n")
    keys = ("served", "served_steps", "ran", "crpss_c_h0", "crpss_c_h2", "size", "ldisp", "adisp", "auc_h0", "auc_h1",
            "auc_h2", "cov90_h1", "sigma_dispersion_h1", "fit_val_served_over_e1", "fit_val_stop_over_served",
            "fit_train_stop_over_e1", "train_dir_e1", "train_dir_stop", "val_dir_e1", "val_dir_stop", "pred_scale",
            "epoch_s_med", "sec_per_step_med", "wall_s")
    for a in ARMS:
        sa, sc = sec.get(f"{a}@{a}_folds"), sec.get(f"control@{a}_folds")
        if not sa:
            continue
        print(f"\n{a} (folds {rules[a]['folds']}; served at epoch 1: arm {sa['served_e1_count']}, control "
              f"{sc['served_e1_count']}; censored: arm {sa['censored_folds']}, control {sc['censored_folds']})\n")
        print("| metric | arm mean | arm median | control mean | control median | paired arm - control |")
        print("|---|---|---|---|---|---|")
        for k in keys:
            if k not in sa:
                continue
            p = sa[k].get("paired_vs_control")
            print(f"| {k} | {sa[k]['mean']:.4f} | {sa[k]['median']:.4f} | {sc[k]['mean']:.4f} | {sc[k]['median']:.4f} | "
                  f"{ci(p) if p else ''} |")
        ds = sa.get("direction_signal") or {}
        print(f"\ndirection-signal states (arm): {json.dumps(ds)}")
    mat = RES.get("material")
    if mat:
        print(f"\n### The material line ({RES.get('material_source')}; at cost 0 the rescore reproduces the stored "
              f"backtests to {mat['check_c0_reproduces_stored_backtest_max_abs_diff']:.3g})\n")
        print("| arm's folds | who | cost (bps per side) | net Sharpe [95% CI] | P&L per block, % [95% CI] | trades per "
              "block | gross edge per trade, bps | random entry: net Sharpe, P&L % |")
        print("|---|---|---|---|---|---|---|---|")
        for a in ARMS:
            for who in (a, f"control@{a}", f"BH_{a}"):
                o = mat.get(who)
                if not o:
                    continue
                for c in (0, 10):
                    s, p = o.get(f"sharpe_c{c}"), o.get(f"pnl_block_c{c}")
                    if not s:
                        continue
                    sh = f"{s['point']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]"
                    pl = f"{100 * p['mean']:+.2f} [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}]"
                    tr = o.get(f"trades_block_c{c}")
                    ge = o.get(f"gross_edge_bps_c{c}")
                    rnd = mat.get(f"random_{who}", {})
                    rs, rp = rnd.get(f"sharpe_c{c}"), rnd.get(f"pnl_block_c{c}")
                    tr_s = "" if tr is None else "{:.0f}".format(tr)
                    ge_s = "" if not ge else "{:+.2f}".format(ge["mean"])
                    rn_s = "" if not rs else "{:+.2f}, {:+.2f}".format(rs["point"], 100 * rp["mean"])
                    print(f"| {a} | {who.replace('BH_', 'buy-and-hold@')} | {c} | {sh} | {pl} | {tr_s} | {ge_s} | "
                          f"{rn_s} |")
            dd = mat.get(f"{a}_minus_control_sharpe_c0")
            if dd:
                print(f"| {a} | {a} - control (paired, descriptive) | 0 | {ci(dd, '{:+.2f}')} | | | | |")
    if RES.get("stage3_power"):
        print("\n### Stage-3 power of a passing arm (5 folds x 3 seeds; nt107_nt395_s2's model)\n")
        for a, p in RES["stage3_power"].items():
            print(f"- {a}: effect {p['effect']:+.4f}, 1-seed fold sd {p['sd_1seed']:.4f}, seed sd {p['seed_sd']:.4f}, "
                  f"fold sd at 3 seeds {p['fold_sd']:.4f}: P(confirm at +0.010) {p['p_confirm']:.3f}")
    if RES.get("dose_d90_minus_d60"):
        x = RES["dose_d90_minus_d60"]
        print(f"\n### The dose: d90 - d60 = {ci(x)} on folds {x['folds']}")
    cst = RES.get("cost")
    if cst:
        print(f"\n### Cost\n\n- GPU time {cst['gpu_time_min']:.1f} of {cst['cap_min']} summed cell-minutes, one cell at "
              f"a time ({cst['launches']} launches; failed launches {len(cst['failed_launches'])}: "
              f"{json.dumps(cst['failed_launches'])})")
        print("\n| arm | cells | launch wall, median s | launch wall, sum min | epoch s, median | commit at launch, "
              "median GB | commit rise during a cell, median GB | peak commit, max GB | PCIe link |")
        print("|---|---|---|---|---|---|---|---|---|")
        for a, p in cst["per_arm"].items():
            def g(v, fmt):
                return "" if v is None else fmt.format(v)
            print(f"| {a} | {p['cells']} | {p['wall_s_median']:.0f} | {p['wall_s_sum'] / 60:.1f} | "
                  f"{g(p['epoch_s_median'], '{:.1f}')} | {g(p['commit_gb_before_median'], '{:.1f}')} | "
                  f"{g(p['commit_rise_gb_median'], '{:.1f}')} | {g(p['commit_gb_peak_max'], '{:.1f}')} | "
                  f"{', '.join(p['pcie'])} |")
        if cst.get("machine"):
            m = cst["machine"]
            print(f"\nmachine_log.tsv: {m['rows']} rows; commit max {m['commit_gb_max']} GB; C: free min "
                  f"{m['c_free_gb_min']} GB; GPU memory max {m['fb_mb_max']} MB; PCIe {m['pcie']}")
    print(f"\nChecks: {json.dumps(RES['checks'])}; preflight exempt: {RES['preflight_exempt']}; failed cells: "
          f"{json.dumps(RES['failed_cells'])}")
    print(f"Card: {RES['card_arm']} -> {RES['card_verdict']}")


if __name__ == "__main__":
    main()
