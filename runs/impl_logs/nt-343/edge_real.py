"""NT-462 real check: five figures with the old and the new edge_screenshot; processes and folders left."""
import importlib.util, statistics, sys, time
from pathlib import Path
import psutil
import plotly.graph_objects as go

S = Path(sys.argv[1])
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
from neural_trade.visualization import leaderboard_fig as new
old = load("leaderboard_fig_old", S / "leaderboard_fig_old.py")

def ours(out):
    tok = str(out).lower()
    return [p for p in psutil.process_iter(["pid", "cmdline"]) if p.info["cmdline"] and tok in " ".join(p.info["cmdline"]).lower()]

for label, mod in (("new", new), ("old", old), ("new2", new)):
    out = S / f"edge_{label}"; out.mkdir(exist_ok=True)
    before = (len(ours(out)), len(list(out.glob("edge_profile_*"))))
    times = []
    for k in range(5):
        fig = go.Figure(go.Scatter(x=list(range(50)), y=[i * i for i in range(50)]), layout=dict(width=600, height=400, title=f"fig {k}"))
        t0 = time.monotonic(); ok = mod.write_png(fig, out / f"f{k}.png", edge=mod.find_edge()); times.append(time.monotonic() - t0)
        assert ok, (label, k)
    time.sleep(0.5)
    procs = ours(out)
    print(f"{label}: pngs {len(list(out.glob('f*.png')))}, before procs/folders {before}, after procs {len(procs)}, "
          f"folders {len(list(out.glob('edge_profile_*')))}, per-figure s {[round(t, 2) for t in times]}, median {statistics.median(times):.2f}")
    for p in procs:                     # clean up what the OLD code left (ours only: matched by our folder)
        try: p.kill()
        except psutil.Error: pass
    if procs:
        time.sleep(1); new.remove_when_free(out / "x")
        for d in out.glob("edge_profile_*"): new.remove_when_free(d)
    print(f"  after cleanup: procs {len(ours(out))}, folders {len(list(out.glob('edge_profile_*')))}")
