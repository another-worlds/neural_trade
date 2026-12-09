"""The same real render through the PRE-NT-427 write_png, for comparison. First:
    git show 77ec2413:src/neural_trade/visualization/leaderboard_fig.py > runs/impl_logs/nt-419/_old_leaderboard_fig.py
(the old run also left three edge_profile_* folders held by the browser, deleted by hand afterwards)."""
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tests"))
spec = importlib.util.spec_from_file_location("old_lf", HERE / "_old_leaderboard_fig.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
from test_leaderboard import _three_class_board  # noqa: E402

png = HERE / "real_render" / "old_write_png.png"
t0 = time.monotonic()
ok = old.write_png(old.leaderboard_figure(_three_class_board()), png)
time.sleep(5)
print(f"old write_png -> {ok} in {time.monotonic() - t0 - 5:.2f} s; 5 s later the PNG exists: {png.is_file()}")
png.unlink(missing_ok=True)
