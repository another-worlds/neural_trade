"""Read eval_report_test.json of the top-level runs/<run_id>/ directories (fold -1 test reports)."""
import glob
import json
import os

REPO = "D:/Разобрать/nt/neural_trade"


def get(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


for p in sorted(glob.glob(f"{REPO}/runs/2026*/eval_report_test.json")):
    r = json.load(open(p, encoding="utf-8"))
    d = os.path.basename(os.path.dirname(p))
    model = r.get("model", {}).get("horizons", {})
    base = {k: v.get("horizons", v) if isinstance(v, dict) else v for k, v in r.get("baselines", {}).items()}
    out = [d, "n=%s" % r.get("n")]
    meta = r.get("meta", {})
    for h in ["h0", "h1", "h2"]:
        auc = get(model, h, "direction", "auc")
        lr = get(base, "logreg_lags", h, "direction", "auc")
        br = get(model, h, "direction", "brier")
        crpss = get(model, h, "variance", "crpss")
        cov = get(model, h, "variance", "coverage90")
        neff = get(model, h, "n_eff")
        f = lambda x: "na" if x is None else f"{x:.4f}"  # noqa
        out.append(f"{h}: auc {f(auc)} logreg {f(lr)} brier {f(br)} crpss {f(crpss)} cov {f(cov)} neff {neff}")
    bt = r.get("backtest", {})
    out.append("sharpe_net %s" % (bt.get("sharpe_net") if isinstance(bt, dict) else None))
    print(" | ".join(out))
    if d.startswith("20261003"):
        print("  meta keys:", list(meta.keys())[:20])
        print("  model keys:", list(model.keys())[:10], "h1 keys", list(model.get("h1", {}).keys())[:10])
        print("  baselines:", list(base.keys()))
        m = json.load(open(os.path.join(os.path.dirname(p), "meta.json"), encoding="utf-8"))
        print("  meta.json:", json.dumps(m)[:600])
