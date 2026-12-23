"""NT-462 repair 3: render every saved figure with this branch's render.py (one browser), and count Edge processes and
profile folders before and after. Run from the worktree:  python render_measure.py <out dir> [render.py args]"""
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(W / "src"))
from neural_trade.visualization import leaderboard_fig as lf  # noqa: E402

out = Path(sys.argv[1])


def edges():
    return sorted(pid for pid, name in lf._windows_processes() if name.lower() == "msedge.exe")


before = edges()
print("msedge.exe before:", len(before), flush=True)
t0 = time.monotonic()
r = subprocess.run([sys.executable, str(W / "scripts" / "notebooks" / "render.py"), "--out", str(out)] + sys.argv[2:],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
took = time.monotonic() - t0
print("render.py exit", r.returncode, f"in {took:.1f} s")
print("\n".join(r.stdout.splitlines()[-3:]))
print("stderr:", r.stderr[-2000:])
n = len(list(out.glob("*.png")))
print(f"PNGs: {n}; {took / max(n, 1):.2f} s per figure (start-up included)")
time.sleep(5)
after = edges()
print("msedge.exe after:", len(after), "new ones alive:", sorted(set(after) - set(before)))
print("gone (other sessions' and the owner's untouched unless they ended themselves):", sorted(set(before) - set(after)))
print("edge_profile_* folders left in the output folder:", [p.name for p in out.glob("edge_profile_*")])
