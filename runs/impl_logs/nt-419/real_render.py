"""NT-427 criterion 3: one real headless-Edge render on this machine, through write_png and render.py's shot().

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-419/real_render.py
The board is tests/test_leaderboard.py's three-class board (winner, eligible, disqualified), drawn by the real
leaderboard_figure; Edge is the installed msedge.exe (no stub)."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "scripts" / "notebooks"))

from neural_trade.visualization import leaderboard_fig as lf  # noqa: E402
from test_leaderboard import _three_class_board  # noqa: E402
import render  # noqa: E402

edge = lf.find_edge()
print("edge:", edge)
fig = lf.leaderboard_figure(_three_class_board())
out = HERE / "real_render"
out.mkdir(exist_ok=True)
png = out / "leaderboard.png"
t0 = time.monotonic()
ok = lf.write_png(fig, png)
print(f"write_png -> {ok} in {time.monotonic() - t0:.2f} s; {png} {png.stat().st_size if png.is_file() else 0} bytes")
png2 = out / "render_shot.png"
t0 = time.monotonic()
ok2 = render.shot(edge, fig, png2, width=int(fig.layout.width))
print(f"render.shot -> {ok2} in {time.monotonic() - t0:.2f} s; {png2} {png2.stat().st_size if png2.is_file() else 0} bytes")
left = [p.name for p in out.iterdir() if p.suffix != ".png"]
print("left behind in", out, ":", left or "nothing")
