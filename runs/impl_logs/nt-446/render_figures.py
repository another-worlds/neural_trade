"""NT-446 / NT-015: render the changed figures from the newest stored run's test block and write PNGs to look at.

The run's predictions (20261202T223511Z-0d2047cd-dirty-09778eb4, rebuilt on the CPU by QA of NT-127:
qa127/preds_latest.npz) give a PredictionFrame of the served heads (no raw input windows, no conformal intervals, so the
variance figure has no realised-vol baseline and no conformal lines; every band this item changes is drawn). Also a
1,200-bar head of the same block, where every chunk interval is "not resolved". numpy only (no TensorFlow).

One headless Edge at a time (``write_png``); after each PNG any Edge process still holding this script's profile folder
is stopped by its process id.

Run: PYTHONPATH="<worktree>/src;<worktree>/runs/impl_logs/nt-127" python render_figures.py <preds.npz> <out_dir> [name ...]
(names such as direction_short1200 or delta_full render only those; none renders all ten)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import no_tf_plugin  # noqa: F401  (blocks TensorFlow)
import numpy as np


def frame_from(d, n=None):
    from neural_trade.evaluation.frame import PredictionFrame

    hs = [str(h) for h in d["horizons"]]
    sl = slice(0, n)
    scale = 100.0
    return PredictionFrame(
        y=d["y"][sl], last_close=d["last_close"][sl],
        delta={h: d[f"model|{h}|delta"][sl] for h in hs},
        direction_prob={h: d[f"model|{h}|prob"][sl] for h in hs},
        variance_scaled={h: (d[f"model|{h}|sigma"][sl] / scale) ** 2 for h in hs}, pred_scale=scale,
        horizon_steps=tuple(int(s) for s in d["steps"]), split="test")


def stop_leftover_edges(folder: Path):
    """Stop msedge processes whose command line names a profile inside ``folder`` (this script's own browsers)."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | Where-Object { $_.CommandLine -like '*"
          + str(folder).replace("/", "\\") + "*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; $_.ProcessId }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return [x for x in r.stdout.split() if x.strip()]


def main(preds, out, *only):
    from neural_trade.core.config import Config
    from neural_trade.metrics.direction_labels import direction_labels_np
    from neural_trade.visualization.analytics_confidence import confidence_analytics_figure
    from neural_trade.visualization.analytics_delta import delta_analytics_figure
    from neural_trade.visualization.analytics_direction import direction_analytics_figure
    from neural_trade.visualization.analytics_variance import variance_analytics_figure
    from neural_trade.visualization.calibration_plots import reliability_figure
    from neural_trade.visualization.leaderboard_fig import write_png

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(preds, allow_pickle=True)
    cfg = Config()
    if float(getattr(cfg, "DIR_DEADBAND_BPS", 0.0)) != float(d["deadband"]):
        cfg.DIR_DEADBAND_BPS = float(d["deadband"])
    for tag, n in (("full", None), ("short1200", 1200)):
        fr = frame_from(d, n)
        lab, mask = direction_labels_np(fr.y, fr.last_close, cfg.DIR_DEADBAND_BPS)["h1"]
        figs = {
            "direction": direction_analytics_figure(fr, cfg),
            "delta": delta_analytics_figure(fr, cfg),
            "variance": variance_analytics_figure(fr, cfg),
            "confidence": confidence_analytics_figure(fr, cfg),
            "reliability_h1": reliability_figure(lab[mask], fr.prob("h1")[mask], horizon="h1",
                                                 horizon_steps=int(fr.horizon_steps[1])),
        }
        for name, fig in figs.items():
            png = out / f"{name}_{tag}.png"
            if only and png.stem not in only:
                continue
            ok = write_png(fig, png)
            killed = stop_leftover_edges(out)
            print(f"{png.name}: {'written' if ok else 'NOT written'}; leftover Edge stopped: {killed or 'none'}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
