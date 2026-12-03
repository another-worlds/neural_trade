"""NT-310 criterion 3: the future-information bound against every stored run.

    PYTHONPATH=<nt-310 checkout>/src python stored_auc_scan.py RUNS_DIR OUT.txt

Reads every predictions_oos.npz / predictions_cal.npz under RUNS_DIR (PredictionFrame.load_npz) and computes,
per horizon, the direction AUC (evaluation.frame.direction_auc: y > 0 against y < 0) of the raw P(up), the
calibrated P(up) and the served delta, and runs check_future_information on the frame. Also reads the
direction AUC recorded in every eval_report_*.json (runs with no stored predictions, such as the CLI's).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from neural_trade.evaluation.frame import (FUTURE_INFO_AUC_MARGIN, FutureInformationError, PredictionFrame,
                                          check_future_information)


def main(root: str, out: str) -> None:
    root_p = Path(root)
    rows, trips, failed = [], [], []
    for path in sorted(root_p.rglob("predictions_*.npz")):
        try:
            frame = PredictionFrame.load_npz(path)
        except Exception as exc:                                    # not a save_npz file (gate_run's format)
            failed.append(f"{path.relative_to(root_p)}: {type(exc).__name__}: {exc}")
            continue
        try:
            res = check_future_information(frame, run=str(path.parent.name))
        except FutureInformationError as exc:
            trips.append(f"{path.relative_to(root_p)}: {exc}")
            continue
        for h, heads in res.items():
            for head, (auc, bound) in heads.items():
                rows.append((abs(auc - 0.5), auc, bound, head, h, str(path.relative_to(root_p))))
    rep = []
    for path in sorted(root_p.rglob("eval_report_*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            for h, d in (doc.get("model", {}).get("horizons") or {}).items():
                auc = (d.get("direction") or {}).get("auc")
                if isinstance(auc, (int, float)) and np.isfinite(auc):
                    rep.append((abs(auc - 0.5), float(auc), h, str(path.relative_to(root_p))))
        except Exception:
            continue
    rows.sort(reverse=True)
    rep.sort(reverse=True)
    lines = [f"stored prediction files scored: {len({r[5] for r in rows})} (heads x horizons: {len(rows)}); "
             f"refused by the guard: {len(trips)}; unreadable (other formats): {len(failed)}",
             f"bound: |AUC - 0.5| <= max({FUTURE_INFO_AUC_MARGIN}, 5 null SE on n_eff = N // horizon bars)",
             f"max |AUC - 0.5| over stored prediction files: {rows[0][0]:.4f}" if rows else "no stored files",
             f"eval_report_*.json direction AUCs read: {len(rep)}",
             f"max |AUC - 0.5| over eval reports: {rep[0][0]:.4f}" if rep else "no reports",
             f"max |AUC - 0.5| {max(rows[0][0] if rows else 0.0, rep[0][0] if rep else 0.0):.4f}",
             "", "the 15 largest, stored prediction files (|AUC-0.5|, AUC, bound, head, horizon, file):"]
    lines += [f"  {a:.4f}  {auc:.4f}  {b:.3f}  {head:16s} {h}  {p}" for a, auc, b, head, h, p in rows[:15]]
    lines += ["", "the 10 largest, eval reports (|AUC-0.5|, AUC, horizon, file):"]
    lines += [f"  {a:.4f}  {auc:.4f}  {h}  {p}" for a, auc, h, p in rep[:10]]
    lines += ["", "refused by the guard:"] + [f"  {t}" for t in trips]
    lines += ["", "unreadable:"] + [f"  {f}" for f in failed[:50]]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:7]))  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
