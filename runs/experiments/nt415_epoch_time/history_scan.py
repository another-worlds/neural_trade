"""NT-415: epoch seconds (median of epochs 1-5) of every stored Binance-timed, batch-1024 cell on this machine, by start
time and code sha, to date when the epoch became slower. Reads run files only (no GPU). Writes history.tsv."""
import glob, json, os, statistics as st, sys
from pathlib import Path
import yaml
ROOT = Path("D:/Разобрать/nt")
rows = []
for m in glob.glob(str(ROOT / "*" / "runs" / "**" / "metrics.jsonl"), recursive=True):
    d = os.path.dirname(m)
    c = os.path.join(d, "config.yaml")
    if not os.path.exists(c):
        continue
    try:
        txt = open(c, encoding="utf-8").read()
        if "FOLD_LAYOUT: timed" not in txt or "BATCH_SIZE: 1024" not in txt or "nt_fwd_data" not in txt:
            continue
        cfg = yaml.safe_load(txt)
        es = [json.loads(l).get("epoch_seconds") for l in open(m, encoding="utf-8")]
    except Exception:
        continue
    es = [e for e in es if e]
    if len(es) < 3:
        continue
    name = os.path.basename(d)
    if name.startswith("2026") and "T" in name[:16]:
        stamp, sha = name[:16], name.split("-")[1]
    else:
        stamp, sha = "?", "?"
    rows.append((stamp, sha, round(st.median(es[1:6]), 2), round(min(es[1:6]), 2), cfg.get("TRAIN_MINUTES"),
                 cfg.get("VAL_MINUTES"), bool(cfg.get("DETERMINISTIC_GRU")), cfg.get("INPUT_SERIES") if isinstance(cfg.get("INPUT_SERIES"), str) else len(cfg.get("INPUT_SERIES") or []),
                 os.path.relpath(d, ROOT)))
rows.sort()
seen = set()
with open(Path(__file__).with_name("history.tsv"), "w", encoding="utf-8") as fh:
    fh.write("stamp\tsha\tmed_epoch_s_1to5\tmin_epoch_s\ttrain_min\tval_min\tdeterministic\tinput_series\tdir\n")
    for r in rows:
        key = (r[0], r[-1].split(os.sep)[-1])
        if key in seen:
            continue
        seen.add(key)
        fh.write("\t".join(map(str, r)) + "\n")
print(len(seen))
