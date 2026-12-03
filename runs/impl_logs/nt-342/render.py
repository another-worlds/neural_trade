"""NT-342: render the live panel's figures on a stored run to PNG. argv: out_dir run_dir [prefix]"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "notebooks"))
import render as R  # noqa: E402

from neural_trade.notebook.live_panel import LivePanel  # noqa: E402
from neural_trade.visualization import live_training as L  # noqa: E402

out, run = Path(sys.argv[1]), Path(sys.argv[2])
prefix = sys.argv[3] if len(sys.argv) > 3 else ""
out.mkdir(parents=True, exist_ok=True)
edge = R.find_edge()
p = LivePanel.attach(run)
R.shot(edge, L.status_html(p.view) + "<br>" + L.alarm_strip_html(p.view), out / f"{prefix}strips.png", width=1500)
for title, fig in p.figures().items():
    fn = out / f"{prefix}{re.sub(r'[^A-Za-z]+', '_', title)}.png"
    R.shot(edge, fig, fn, width=1500)
    print(fn)
