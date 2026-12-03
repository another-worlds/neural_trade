"""NT-333: render the live panel's alarms view (the figure and the strips above it) of a run to PNG, with
scripts/notebooks/render.py's headless Edge, and print the figure's subtitle and RunView's thresholds file.
argv: out_dir run_dir prefix"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "notebooks"))
import render as R  # noqa: E402

from neural_trade.notebook.live_panel import LivePanel  # noqa: E402
from neural_trade.visualization import live_training as L  # noqa: E402

out, run, prefix = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]   # Edge needs file URIs
out.mkdir(parents=True, exist_ok=True)
edge = R.find_edge()
p = LivePanel.attach(run)
fig = p.alarms_figure()
subtitle = re.sub(r"<[^>]+>", "", fig.layout.title.text.split("<br>")[-1])
print(f"{prefix}: run {run.name}; RunView.thresholds_file={p.view.thresholds_file!r}; "
      f"monitor.json thresholds_file={p.view.monitor.get('thresholds_file', '(absent)')!r}")
print(f"{prefix}: subtitle: {subtitle}")
R.shot(edge, L.status_html(p.view) + "<br>" + L.alarm_strip_html(p.view), out / f"{prefix}_strips.png", width=1500)
R.shot(edge, fig, out / f"{prefix}_Alarms.png", width=1500)
print(out / f"{prefix}_Alarms.png")
print(out / f"{prefix}_strips.png")
