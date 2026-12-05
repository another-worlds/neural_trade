"""NT-337: which accumulators differ between re-evaluations of the same compiled test function (diag_val.py --trace).

usage: analyse_trace.py TRACE.json[.gz]
Prints the distinct final val_loss values with counts, then, per batch, every accumulator (the loss Mean's total, each
step-mean total, each contrib sum) that takes more than one value across the evaluations, with its values and counts.
"""
import collections
import gzip
import json
import sys

CONTRIB_KEYS = ('contrib_point', 'contrib_trend', 'contrib_dir', 'contrib_dir_align', 'contrib_reg',
                'contrib_inter_reg', 'contrib_vol', 'contrib_coherence', 'contrib_nll', 'contrib_crps',
                'contrib_soft_ece', 'contrib_t_perp', 'contrib_casimir', 'contrib_vac', 'contrib_hd',
                'contrib_ife', 'contrib_vac_overflow', 'contrib_pnl')
path = sys.argv[1]
d = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
tr = d["trace"]
print(f"{len(tr)} evaluations; final val_loss:", dict(collections.Counter(t["loss"] for t in tr)))
n_batches = len(tr[0]["rows"])
for b in range(n_batches):
    varying = {}
    vals = collections.defaultdict(list)
    for t in tr:
        r = t["rows"][b]
        vals["loss_total"].append(r["loss_total"])
        for k, v in r.get("step_totals", {}).items():
            vals[f"step:{k}"].append(v)
        for k, v in zip(CONTRIB_KEYS, r["contrib_sum"]):
            vals[f"contrib:{k}"].append(v)
    for k, v in vals.items():
        c = collections.Counter(v)
        if len(c) > 1:
            varying[k] = dict(c)
    print(f"after batch {b}: {len(vals)} accumulators, {len(varying)} vary")
    for k, c in varying.items():
        print(f"   {k}: {c}")
# which evaluations flipped, and do the varying accumulators flip together?
if n_batches > 1:
    flips = [i for i, t in enumerate(tr) if t["loss"] != collections.Counter(x["loss"] for x in tr).most_common(1)[0][0]]
    print("evaluations with the less common val_loss:", flips)
