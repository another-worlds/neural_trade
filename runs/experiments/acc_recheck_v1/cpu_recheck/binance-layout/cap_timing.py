"""Timing of every stored capacity_v1 cell: sec_per_step x steps, elapsed, train_s, score_s, block sizes."""
import json
import math
import sys
from pathlib import Path

roots = [Path("D:/Разобрать/nt/neural_trade/runs/scenarios/capacity_v1"),
         Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1"),
         Path("D:/Разобрать/nt/neural_trade/runs/scenarios/capacity_v1_timing"),
         Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1_timing")]
rows = []
for root in roots:
    if not root.is_dir():
        continue
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name == "specs" or not (d / "status.json").exists():
            continue
        st = json.loads((d / "status.json").read_text(encoding="utf-8"))
        res = json.loads((d / "result.json").read_text(encoding="utf-8")) if (d / "result.json").exists() else {}
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        blocks = (meta.get("blocks") or {})
        ntr = (blocks.get("train") or {}).get("n")
        nval = (blocks.get("val") or {}).get("n")
        ntest = (blocks.get("test") or {}).get("n")
        bs = 1024
        steps_ep = math.ceil(ntr / bs) if ntr else None
        ep = st.get("epochs_completed")
        sps = st.get("sec_per_step")
        gpu_train = sps * steps_ep * ep if (sps and steps_ep and ep) else None
        rows.append(dict(root=root.parent.parent.parent.name + "/" + root.name, cell=d.name.split("-", 3)[-1],
                         run=d.name, epochs=ep, sec_per_step=sps, steps_per_epoch=steps_ep,
                         sps_x_steps=gpu_train, elapsed=st.get("elapsed_seconds"),
                         train_s=res.get("train_s"), score_s=res.get("score_s"), n_train=ntr, n_val=nval,
                         n_test=ntest, train_first=(blocks.get("train") or {}).get("first_timestamp"),
                         test_first=(blocks.get("test") or {}).get("first_timestamp"),
                         test_last=(blocks.get("test") or {}).get("last_timestamp"), status=res.get("status")))
hdr = list(rows[0].keys()) if rows else []
out = Path(sys.argv[1])
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
for r in rows:
    print(" | ".join(str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.3f}" for k in
                     ("root", "cell", "epochs", "sec_per_step", "steps_per_epoch", "sps_x_steps", "elapsed", "train_s",
                      "score_s", "n_train", "n_val", "n_test", "train_first", "test_first", "test_last", "status")))
