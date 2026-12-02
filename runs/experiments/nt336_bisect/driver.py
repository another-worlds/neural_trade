"""NT-336 timing driver. Usage: driver.py <jobs.txt>
Each job line: <label> <sha> [worktree] [extra: epochs=N | nb]
Runs jobs sequentially: GPU-free check, checkout, HIGH-priority training, 15 s samples, result row.
"""
import json, os, statistics, subprocess, sys, time, datetime
import psutil

PY = "C:/Users/Step/miniforge3/envs/nt/python"
OUT = "D:/Разобрать/nt/neural_trade/runs/experiments/nt336_bisect"
WT = "D:/Разобрать/nt/nt_exp_bisect336"
os.makedirs(OUT + "/samples", exist_ok=True)


def log(msg):
    with open(OUT + "/driver.log", "a", encoding="utf-8") as f:
        f.write(f"{msg} {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")


def gpu_free():
    p = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "5"], capture_output=True, text=True)
    sm, fb = [], []
    for l in p.stdout.splitlines():
        if l.startswith("#") or not l.strip():
            continue
        c = l.split()
        sm.append(float(c[1])); fb.append(float(c[7]))
    return (statistics.median(sm) <= 30 and max(fb) <= 2000), (statistics.median(sm), max(fb))


def gpu_now():
    p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    a = p.stdout.strip().split(",")
    return float(a[0]), float(a[1])


def n_pytest():
    n = 0
    for pr in psutil.process_iter(["cmdline", "name"]):
        try:
            c = " ".join(pr.info["cmdline"] or [])
        except Exception:
            continue
        nm = (pr.info.get("name") or "").lower()
        if nm.startswith("python") and ("pytest" in c or "execnet" in c or "xdist" in c or "exec(eval(sys.stdin" in c or "training.preflight" in c):
            n += 1
    return n


def run_job(label, sha, wt, extra):
    while True:
        ok, info = gpu_free()
        if ok:
            break
        log(f"BUSY before {label} {info}")
        time.sleep(30)
    for _q in range(540):
        q = psutil.cpu_percent(interval=10)
        if q < 20:
            break
        log(f"QUIET-WAIT before {label} cpu={q}")
    if sha != "-":
        r = subprocess.run(["git", "-C", wt, "checkout", "--detach", sha], capture_output=True, text=True)
        if r.returncode:
            log(f"CHECKOUT FAIL {label} {r.stderr}")
            return
    head = subprocess.run(["git", "-C", wt, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, PYTHONPATH=wt + "/src", PYTHONIOENCODING="utf-8")
    epochs = 4
    for e in extra:
        if e.startswith("epochs="):
            epochs = int(e.split("=")[1])
    if "nb" in extra:
        cmd = [PY, "scripts/notebooks/execute.py", "01"]
    else:
        cmd = [PY, "-m", "neural_trade.cli", "train", "--epochs", str(epochs), "--no-baselines",
               "--runs-dir", OUT, "--name", label]
    log(f"START {label} sha={head} gpu_free_check={info}")
    t0 = time.time()
    con = open(f"{OUT}/{label}.console.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=wt, env=env, stdout=con, stderr=subprocess.STDOUT,
                            creationflags=subprocess.HIGH_PRIORITY_CLASS)
    samples = []
    psutil.cpu_percent(None)
    sf = open(f"{OUT}/samples/{label}.jsonl", "w")
    while proc.poll() is None:
        for _ in range(15):
            if proc.poll() is not None:
                break
            time.sleep(1)
        sm, fb = gpu_now()
        s = dict(t=time.time(), cpu=psutil.cpu_percent(None), pytest=n_pytest(), sm=sm, fb=fb)
        try:
            ct = psutil.Process(proc.pid).cpu_times(); s['proc_cpu'] = ct.user + ct.system
        except Exception:
            pass
        samples.append(s); sf.write(json.dumps(s) + "\n"); sf.flush()
    rc = proc.returncode
    con.close(); sf.close()
    log(f"END {label} rc={rc} wall={time.time()-t0:.0f}s")
    pc = [x['proc_cpu'] for x in samples if 'proc_cpu' in x]
    row = dict(proc_cpu_last=(pc[-1] if pc else None), label=label, sha=head, rc=rc, wall=time.time() - t0, extra=extra)
    if "nb" not in extra:
        dirs = sorted(d for d in os.listdir(OUT) if d.endswith("-" + label) and os.path.isdir(OUT + "/" + d))
        if dirs:
            rd = dirs[-1]
            row["run_id"] = rd
            ms = [json.loads(l) for l in open(f"{OUT}/{rd}/metrics.jsonl")]
            sps = [m["sec_per_step"] for m in ms]
            if len(sps) < 3 or rc:
                row['crashed'] = True; row['sps'] = sps; row['run_id'] = rd
                open(OUT + '/results.jsonl', 'a').write(json.dumps(row) + chr(10)); print('CRASH', label, rc, flush=True); return
            row["sps"] = sps
            row["median"] = statistics.median(sps[1:])
            row["spread"] = (max(sps[1:]) - min(sps[1:])) / row["median"]
            t_end1 = ms[0]["time"]
            late = [s for s in samples if s["t"] > t_end1]
            row["n_late"] = len(late)
            row["pytest_frac"] = (sum(1 for s in late if s["pytest"] > 0) / len(late)) if late else None
            row["cpu_mean"] = statistics.mean(s["cpu"] for s in late) if late else None
            row["flag"] = bool((row["pytest_frac"] or 0) > 0.5 or row["spread"] > 0.02 or (row["cpu_mean"] or 0) > 30)
    with open(OUT + "/results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row.get(k) for k in ("label", "sha", "median", "spread", "pytest_frac", "flag")}), flush=True)


for line in open(sys.argv[1], encoding="utf-8"):
    p = line.split()
    if not p or p[0].startswith("#"):
        continue
    label, sha = p[0], p[1]
    wt = p[2] if len(p) > 2 and not p[2].startswith(("epochs=", "nb")) else WT
    extra = [x for x in p[2:] if x.startswith(("epochs=", "nb"))]
    run_job(label, sha, wt, extra)
log("ALLDONE " + sys.argv[1])
