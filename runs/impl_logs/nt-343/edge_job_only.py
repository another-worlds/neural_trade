"""NT-462: which processes does a real Edge call's job hold while the picture is awaited, and are they gone after?
(QueryInformationJobObject, JobObjectBasicProcessIdList; a psutil scan takes up to 19 s on this loaded machine.)"""
import ctypes, sys, time
from ctypes import wintypes
from pathlib import Path
import plotly.graph_objects as go
from neural_trade.visualization import leaderboard_fig as lf

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = wintypes.HANDLE

class PidList(ctypes.Structure):
    _fields_ = [("Assigned", wintypes.DWORD), ("InList", wintypes.DWORD), ("Ids", ctypes.c_size_t * 256)]

def job_pids(job):
    buf = PidList()
    k32.QueryInformationJobObject(wintypes.HANDLE(job), 3, ctypes.byref(buf), ctypes.sizeof(buf), None)
    return list(buf.Ids[:buf.InList])

def image(pid):
    h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return None
    try:
        code = wintypes.DWORD()
        k32.GetExitCodeProcess(wintypes.HANDLE(h), ctypes.byref(code))
        n = wintypes.DWORD(1024); b = ctypes.create_unicode_buffer(1024)
        k32.QueryFullProcessImageNameW(wintypes.HANDLE(h), 0, b, ctypes.byref(n))
        return Path(b.value).name, code.value == 259   # STILL_ACTIVE
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))

out = Path(sys.argv[1]) / "edge_job_only"; out.mkdir(exist_ok=True)
seen = {}
real_adopt = lf._KillJob.adopt_and_resume
def adopt(self, proc):
    seen["job"] = self.handle
    return real_adopt(self, proc)
lf._KillJob.adopt_and_resume = adopt
lf.stop_profile_processes = lambda *a, **k: True          # the job alone
real_wait = lf.wait_for_file
def wait(path, **kw):
    peak = []
    t0 = time.monotonic()
    while not Path(path).exists() and time.monotonic() - t0 < 20:
        pids = job_pids(seen["job"])
        if len(pids) > len(peak):
            peak = pids
        time.sleep(0.05)
    seen["pids"] = peak
    return real_wait(path, **kw)
lf.wait_for_file = wait
for k in range(3):
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, k]), layout=dict(width=500, height=300))
    ok = lf.write_png(fig, out / f"j{k}.png", edge=lf.find_edge(), tries=1)
    pids = seen.get("pids", [])
    after = [(p, image(p)) for p in pids]
    print(f"fig {k}: ok {ok}; most processes in the job at once {len(pids)}; after the call, still running: "
          f"{[a for a in after if a[1] and a[1][1]]}; folders {len(list(out.glob('edge_profile_*')))}")
