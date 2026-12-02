"""Run one pytest node id and report wall time and the peak RSS of the process tree (sampled every 0.5 s)."""
import subprocess, sys, threading, time
import psutil

p = subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *sys.argv[1:]])
ps = psutil.Process(p.pid)
peak = 0.0
t0 = time.time()
while p.poll() is None:
    try:
        peak = max(peak, sum(c.memory_info().rss for c in [ps, *ps.children(recursive=True)]) / 2**30)
    except psutil.Error:
        pass
    if peak > 8:
        p.kill(); print("KILLED over 8 GB"); break
    time.sleep(0.5)
print(f"wall {time.time() - t0:.1f} s, peak RSS (tree) {peak:.2f} GB, exit {p.returncode}")
