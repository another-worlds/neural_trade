"""Fold means with t intervals for stack.json and more_data.json; writes summary2.md."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).parent


def tint(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return f"{x.mean() if n else float('nan'):+.4f} (n={n})"
    m, s = x.mean(), x.std(ddof=1)
    hw = tdist.ppf(0.975, n - 1) * s / np.sqrt(n)
    return f"{m:+.4f} [{m - hw:+.4f}, {m + hw:+.4f}] n={n}"


def scen(cell):
    return "capacity_v1" if "61014d0" in cell else "loss_prune_v1"


L = ["# stack.json: fold means per arm (t95 over folds)"]
rows = json.loads((HERE / "stack.json").read_text(encoding="utf-8"))
arms = defaultdict(list)
for r in rows:
    if "h" in r:
        arms[(scen(r["cell"]), r["variant"])].append(r)
for (s, v), rs in arms.items():
    L.append(f"\n## {s} {v} folds {sorted(r['fold'] for r in rs)}")
    for h in ("h0", "h1", "h2"):
        g = lambda k: [r["h"][h][k] for r in rs]  # noqa: E731
        d = lambda a, b: [r["h"][h][a] - r["h"][h][b] for r in rs]  # noqa: E731
        L.append(f"- {h}: AUC net cal-block {tint(g('auc_net_calblock'))}; net OOS {tint(g('auc_net_oos'))}; "
                 f"lr13 cal-block {tint(g('auc_lr13_calblock'))}; lr13 OOS {tint(g('auc_lr13_oos'))}")
        L.append(f"  - stack(cal) - lr13 OOS AUC {tint(d('auc_stack_oos', 'auc_lr13_oos'))}; "
                 f"Brier stack - lr13 {tint(d('brier_stack_oos', 'brier_lr13_oos'))}; "
                 f"coef net {tint([r['h'][h]['stack_coef_net_lr13'][0] for r in rs])}, "
                 f"coef lr13 {tint([r['h'][h]['stack_coef_net_lr13'][1] for r in rs])}")
        L.append(f"  - mean p_cal - uprate {tint(d('mean_pcal_oos', 'uprate_oos'))}; std p_cal {tint(g('std_pcal_oos'))}; "
                 f"std p_raw {tint(g('std_praw_oos'))}; std lr13 {tint(g('std_lr13_oos'))}")
        L.append(f"  - var: Spearman stack - HAR {tint(d('sp_stack', 'sp_har'))}; net - HAR {tint(d('sp_net', 'sp_har'))}; "
                 f"CRPS stack - HAR(cal refit) {tint(d('crps_stack', 'crps_har_calrefit'))}; "
                 f"CRPS net - HAR(cal refit) {tint(d('crps_net', 'crps_har_calrefit'))}; "
                 f"CRPS net rescaled - net {tint(d('crps_net_rescaled', 'crps_net'))}")
        L.append(f"  - net var scale on cal mean(y2/v) {tint(g('net_var_scale_cal_mean_y2_over_v'))}, "
                 f"mean(y2)/mean(v) {tint(g('net_var_scale_cal_mean_ratio'))}; cov90 rescaled {tint(g('cov90_net_rescaled'))}; "
                 f"var-stack coef net {tint([r['h'][h]['var_stack_coef_net_har'][0] for r in rs])}, har {tint([r['h'][h]['var_stack_coef_net_har'][1] for r in rs])}")

p = HERE / "more_data.json"
if p.exists():
    L.append("\n# more_data.json: fold means of (variant - lr13_train) and absolute values (t95 over folds)")
    rows = [r for r in json.loads(p.read_text(encoding="utf-8")) if "h" in r]
    by = defaultdict(list)
    for r in rows:
        by[scen(r["cell"])].append(r)
    for s, rs in by.items():
        L.append(f"\n## {s} folds {sorted(r['fold'] for r in rs)}")
        L.append("spans of the first cell: " + json.dumps(rs[0]["spans"]))
        for h in ("h0", "h1", "h2"):
            keys = [k for k in rs[0]["h"][h] if k.startswith("auc_") and k != "auc_lr13_train"]
            L.append(f"- {h}: auc_lr13_train {tint([r['h'][h]['auc_lr13_train'] for r in rs])}")
            for k in keys:
                L.append(f"  - {k}: {tint([r['h'][h][k] for r in rs])}; minus lr13_train "
                         f"{tint([r['h'][h][k] - r['h'][h]['auc_lr13_train'] for r in rs])}")
            for k in [k for k in rs[0]["h"][h] if k.startswith("sp_") or k.startswith("crps_")]:
                L.append(f"  - {k}: {tint([r['h'][h][k] for r in rs])}")
            L.append(f"  - per-cell bootstrap SE of (variant - lr13_train), mean over folds: " + json.dumps(
                {k: round(float(np.mean([r['h'][h]['boot_se'][k] for r in rs])), 4) for k in rs[0]['h'][h]['boot_se']}))
(HERE / "summary2.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
