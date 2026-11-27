"""Summarise recompute JSONs: per-cell table and per-arm fold means with paired t intervals."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).parent
PAIRS = [("auc_cal", "auc_logreg_lags"), ("auc_cal", "auc_lr13"), ("auc_lr13", "auc_logreg_lags"),
         ("brier_cal", "brier_constcal"), ("brier_lr13", "brier_constcal"), ("bce_cal", "bce_constcal"),
         ("crps_net", "crps_har"), ("crps_net", "crps_clim_train"), ("crps_har", "crps_clim_train"),
         ("sp_var_y2", "sp_harvar_y2"), ("qlike_net", "qlike_har"), ("hit_raw_delta", "hit_lr13")]
SINGLE = ["auc_cal", "auc_raw", "auc_logreg_lags", "auc_lr13", "brier_cal", "brier_constcal", "brier_lr13",
          "hit_raw_delta", "hit_cal_prob", "hit_lr13", "sp_var_y2", "sp_harvar_y2", "crpss_net_vs_clim_train",
          "crpss_har_vs_clim_train", "coverage_net_interval", "coverage_net_gauss90", "coverage_har_gauss90"]


def tint(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else None, None, n)
    m, s = x.mean(), x.std(ddof=1)
    hw = tdist.ppf(0.975, n - 1) * s / np.sqrt(n)
    return (float(m), [float(m - hw), float(m + hw)], n)


def main():
    files = sys.argv[1:]
    lines = []
    summary = {}
    for f in files:
        rows = json.loads((HERE / f).read_text(encoding="utf-8"))
        lines.append(f"\n## {f}\n")
        maxdiff = 0.0
        arms = defaultdict(dict)
        for r in rows:
            if "error" in r or "skipped" in r:
                lines.append(f"- {r['cell']}: {r.get('error') or r.get('skipped')}")
                continue
            key = (r["variant"], r["seed"])
            if r["fold"] in arms[key] and "2573116" not in r["cell"]:
                # keep the re-run (D-057) over the suspect original for ece0 f-39
                continue
            arms[key][r["fold"]] = r
            for h, v in r["h"].items():
                for k, d in v["absdiff_vs_stored"].items():
                    if d is not None and np.isfinite(d):
                        maxdiff = max(maxdiff, d)
            lines.append(f"### {r['variant']} fold {r['fold']} seed {r['seed']} ({r['cell']})")
            lines.append("| h | n_masked/n_eff | AUC cal (se) | AUC raw | AUC logreg_lags | AUC lr13 (se) | Brier cal | Brier const(cal) | Brier lr13 | hit raw delta | Spearman var | Spearman HAR | CRPSS net | CRPSS HAR | cov interval | cov HAR |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for h, v in r["h"].items():
                se = v["boot_se"]
                lines.append(
                    f"| {h} | {v['n_masked']}/{v['n_eff']} | {v['auc_cal']:.4f} ({se['auc_cal']:.4f}) | {v['auc_raw']:.4f} | "
                    f"{v['auc_logreg_lags']:.4f} | {v['auc_lr13']:.4f} ({se['auc_lr13']:.4f}) | {v['brier_cal']:.4f} | "
                    f"{v['brier_constcal']:.4f} | {v['brier_lr13']:.4f} | {v.get('hit_raw_delta', float('nan')):.4f} | "
                    f"{v['sp_var_y2']:.3f} | {v['sp_harvar_y2']:.3f} | {v['crpss_net_vs_clim_train']:+.4f} | "
                    f"{v['crpss_har_vs_clim_train']:+.4f} | {v.get('coverage_net_interval', float('nan')):.3f} | {v['coverage_har_gauss90']:.3f} |")
        lines.append(f"\nmax |recomputed - stored| over all compared numbers: {maxdiff:.3g}\n")
        summary[f] = {"max_abs_diff_vs_stored": maxdiff, "arms": {}}
        for key, folds in arms.items():
            lines.append(f"### fold means: {key[0]} seed {key[1]} ({len(folds)} folds: {sorted(folds)})")
            lines.append("| h | metric | mean | t95 | n |")
            lines.append("|---|---|---|---|---|")
            arm = {}
            for h in ("h0", "h1", "h2"):
                for k in SINGLE:
                    m, ci, n = tint([fr["h"][h].get(k) for fr in folds.values()])
                    arm[f"{h}/{k}"] = (m, ci, n)
                    if m is not None:
                        lines.append(f"| {h} | {k} | {m:.4f} | {('[%.4f, %.4f]' % tuple(ci)) if ci else ''} | {n} |")
                for a, b in PAIRS:
                    m, ci, n = tint([(fr["h"][h].get(a) - fr["h"][h].get(b)) if fr["h"][h].get(a) is not None
                                     and fr["h"][h].get(b) is not None else None for fr in folds.values()])
                    arm[f"{h}/{a}-{b}"] = (m, ci, n)
                    if m is not None:
                        lines.append(f"| {h} | **{a} - {b}** | {m:+.4f} | {('[%+.4f, %+.4f]' % tuple(ci)) if ci else ''} | {n} |")
            summary[f]["arms"][f"{key[0]}_s{key[1]}"] = arm
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines)[-200:])


if __name__ == "__main__":
    main()
