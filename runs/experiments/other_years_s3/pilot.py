"""other_years_s3: the pilot (block b182, seed 7, the reproducible mode of D-082) beside the cell of the study on the same block (the shipped fast mode). No rule; run it after report.py has all 15 cells.

python pilot.py -> out/pilot.json"""
import glob
import json
from pathlib import Path

import numpy as np
import yaml

from report import HERE, WT, cell

if __name__ == "__main__":
    f = next(q for q in json.load(open(HERE / "folds.json", encoding="utf-8")) if q["block"] == 182)
    done = json.load(open(HERE / "out/report.json", encoding="utf-8"))["cells"]
    assert done == 15, f"{done} of 15 cells: no score is read before the study is complete"
    out = {}
    for p in sorted(glob.glob(str(WT / f"runs/scenarios/other_years_s3/*-b182__f-2__s{f['seed']}-*"))):
        d = Path(p)
        if not (d / "result.json").exists():
            continue
        mode = "reproducible" if yaml.safe_load(open(d / "config.yaml", encoding="utf-8"))["DETERMINISTIC_GRU"] else "fast"
        r, st = cell(d, "bitstamp", f["first"], f["oos"], f["csv"])[0], json.load(open(d / "status.json", encoding="utf-8"))
        assert mode not in out, (mode, "twice")
        out[mode] = dict(run=d.name, sec_per_step=st.get("sec_per_step"), weights_epoch=st.get("weights_epoch"), crpss={a: r[a] for a in ("none", "scale", "har")}, auc=r["auc"]["network"], auc_later=r["auc_later"]["network"], k=r["k"], trades=r["money"]["n_trades"], growth=r["money"]["total_return"])
    a, b = out["reproducible"], out["fast"]
    out["fast - reproducible"] = dict(crpss_none_15=b["crpss"]["none"][1] - a["crpss"]["none"][1], crpss_scale_15=b["crpss"]["scale"][1] - a["crpss"]["scale"][1], auc=float(np.mean(b["auc"]) - np.mean(a["auc"])))
    json.dump(out, open(HERE / "out/pilot.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))
