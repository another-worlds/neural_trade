"""NT-415: group history.tsv by start hour, code sha and layout; median of the cells' epoch medians."""
import csv
from itertools import groupby
from pathlib import Path
rs = list(csv.DictReader(open(Path(__file__).with_name("history.tsv"), encoding="utf-8"), delimiter="\t"))
key = lambda r: (r["stamp"][:11], r["sha"], r["deterministic"], r["train_min"], r["val_min"])
lines = []
for k, g in groupby(rs, key):
    g = list(g)
    v = sorted(float(x["med_epoch_s_1to5"]) for x in g)
    parts = Path(g[0]["dir"]).parts
    lines.append(f"{k} n {len(g)} median {v[len(v)//2]} range {v[0]}-{v[-1]} | {parts[0]}/{parts[-2]}")
Path(__file__).with_name("history_grouped.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
