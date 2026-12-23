"""NT-315 criterion 2: the engine's capacity_v1 h1 gain against REPORT_seeds.txt R3, per fold, from JSON files only
(no TensorFlow): cpu_out/summary.json (this run) and acc_recheck_v1/summary_seeds.json (R3, 2026-11-28).

R3's gain is the ensemble's AUC minus the mean single-seed AUC of the RAW P(up) (``auc_raw``). The engine run subtracts
the members' stored scores, the AUC of the CALIBRATED P(up) (``auc_cal``, equal to result.json). A large temperature maps
distinct raw probabilities to equal float64 calibrated ones (ties), so the two single-seed AUCs differ by up to ~1e-7.

    python r3_gap.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R3 = json.loads(Path("D:/Разобрать/nt/neural_trade/runs/experiments/acc_recheck_v1/summary_seeds.json")
                .read_text(encoding="utf-8"))
mine = json.loads((HERE / "cpu_out" / "summary.json").read_text(encoding="utf-8"))["a"]
pc = R3["per_cell"]
lines = ["fold  ensemble h1 AUC (engine)  gain vs raw single seeds (R3's baseline)  gain vs stored single seeds  "
         "stored - raw single-seed mean"]
g_raw, g_st = [], []
for row in mine["rows"]:
    f = row["fold"]
    raw = float(np.mean([pc[f"f{f}_s{k}"]["h1"]["auc_raw"] for k in (0, 1, 2)]))
    cal = float(np.mean([pc[f"f{f}_s{k}"]["h1"]["auc_cal"] for k in (0, 1, 2)]))
    st = float(np.mean([m["h1/direction/auc"] for m in row["members"]]))
    assert cal == st, (f, cal, st)                  # R3's calibrated AUC is the stored score
    ens = row["ensemble"]["h1/direction/auc"]
    g_raw.append(ens - raw)
    g_st.append(ens - st)
    lines.append(f"{f:4d}  {ens:.16f}        {ens - raw:+.15f}                        {ens - st:+.15f}        "
                 f"{st - raw:+.2e}")
lines += ["", f"mean gain vs the raw single-seed AUC:    {np.mean(g_raw):+.18f}",
          f"R3 (summary_seeds.json, h1, logit mean): {0.016079823501336788:+.18f}",
          f"mean gain vs the stored single-seed AUC: {np.mean(g_st):+.18f}  (the CPU run's +0.0161)",
          f"difference to R3: {np.mean(g_st) - 0.016079823501336788:+.2e} (criterion 2's tolerance 1e-3)"]
(HERE / "r3_gap.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
