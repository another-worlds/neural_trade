"""NT-107: the preflight's knob census (NT-325) on a window_sigma arm, so an A/B arm with the switch passes the
preflight that blocks training (PREFLIGHT: block). Writes a JSON summary next to this script's log.

    PYTHONPATH=<checkout>/src python census_window_sigma.py OUT.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.pop("NT_PREFLIGHT_CENSUS", None)

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training import preflight as pf  # noqa: E402


def main(out_path: str) -> int:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent).stdout.strip()
    out = {"head": head}
    for label, cfg in (("window_sigma (defaults otherwise)", Config(WINDOW_NORMALIZER="window_sigma")),
                       ("window_sigma, VARIANCE_CONTEXT off", Config(WINDOW_NORMALIZER="window_sigma",
                                                                    VARIANCE_CONTEXT=False))):
        res = pf.run_census(cfg, workers=2, use_cache=False)
        statuses = sorted({row["status"] for row in res.get("fields", {}).values()})
        out[label] = {"status": res["status"], "reason": res.get("reason"), "findings": res.get("findings", []),
                      "field_statuses": statuses, "n_fields": len(res.get("fields", {})),
                      "wall_seconds": res.get("wall_seconds")}
        print(label, json.dumps(out[label], default=str))
    Path(out_path).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    ok = all(v["status"] == "done" and not v["findings"] for k, v in out.items() if k != "head")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
