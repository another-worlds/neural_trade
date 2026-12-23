"""step_ab.py: does the new code make a training step slower (D-018)? Two trainings, one per code version, take turns on
one GPU in blocks of STEPS steps, so a change of the machine's state falls on both arms alike.

    python step_ab.py run <out_dir> <old_src> <new_src> [--epochs 2] [--cpu] [--fake] [--set KEY=VALUE ...]
    python step_ab.py report <out_dir>

``run`` starts two worker processes (the same shipped defaults, the bundled data file, loss calibration and the knob
census skipped: neither touches the step), each with its own PYTHONPATH. A worker runs the project's own CLI ``train``;
a callback added last hands a baton (a file) over after every block and waits for its turn. A block is timed from the
moment the baton arrives to the end of its last step, with a read of a GPU variable at both ends, so queued kernels
count. The first 10 steps of an epoch, the validation pass and the epoch-end callbacks run while the baton is held and
are not timed. After ``fit`` the worker stops (no scoring).

Nothing in src/ is edited; the patches live in the worker processes only. Results: blocks_<arm>.json, report.json.
"""
import argparse
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

STEPS, WARM = 20, 10
ARMS = ("old", "new")


# --------------------------------------------------------------------------------------------- the baton
class Baton:
    """``turn`` holds the arm whose turn it is; ``done_<arm>`` says that an arm has left."""

    def __init__(self, d, arm):
        self.d, self.arm = Path(d), arm
        self.other = ARMS[1 - ARMS.index(arm)]

    def wait(self, timeout=1500.0):
        t0 = time.perf_counter()
        while True:
            if (self.d / f"done_{self.other}").exists():
                return time.perf_counter() - t0
            try:
                if (self.d / "turn").read_text(encoding="utf-8") == self.arm:
                    return time.perf_counter() - t0
            except OSError:
                pass                                                    # being replaced
            if time.perf_counter() - t0 > timeout:
                raise SystemExit(f"{self.arm}: no baton for {timeout:.0f} s")
            time.sleep(0.002)

    def give(self):
        if (self.d / f"done_{self.other}").exists():
            return
        tmp = self.d / f"turn.{self.arm}.tmp"
        tmp.write_text(self.other, encoding="utf-8")
        for _ in range(200):
            try:
                os.replace(tmp, self.d / "turn")
                return
            except OSError:
                time.sleep(0.005)
        raise SystemExit("the baton could not be handed over")

    def leave(self):
        (self.d / f"done_{self.arm}").write_text("1", encoding="utf-8")


def worker(a):
    out, arm = Path(a.out), a.arm
    if not a.fake:
        import neural_trade  # noqa: F401  (the CUDA DLLs go on PATH before tensorflow)
    import tensorflow as tf
    if a.fake:
        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)
    baton = Baton(out, arm)
    rec = {"arm": arm, "src": os.environ.get("PYTHONPATH"), "blocks": [], "epochs": [], "steps_per_epoch": None}

    class Turns(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self._supports_tf_logs = True                               # no numpy conversion is forced on anyone
            self.t0 = None

        def sync(self):
            self.model.trainable_variables[0].numpy()

        def on_train_begin(self, logs=None):
            (out / f"ready_{arm}").write_text("1", encoding="utf-8")
            baton.wait()                                                # the graph is traced while holding the baton

        def on_epoch_begin(self, epoch, logs=None):
            self.epoch, self.n, self.t0 = int(epoch), 0, None
            self.e0 = time.perf_counter()

        def on_train_batch_end(self, batch, logs=None):
            self.n += 1
            if self.n < WARM or (self.n - WARM) % STEPS:
                return
            self.sync()
            now = time.perf_counter()
            if self.t0 is not None:
                rec["blocks"].append({"epoch": self.epoch, "last_step": self.n, "sec": now - self.t0,
                                      "clock": time.time()})
            baton.give()
            waited = baton.wait()
            self.sync()
            self.t0 = time.perf_counter()
            if rec["blocks"]:
                rec["blocks"][-1]["waited_after"] = waited

        def on_epoch_end(self, epoch, logs=None):
            rec["steps_per_epoch"] = self.n
            rec["epochs"].append({"epoch": int(epoch), "steps": self.n})
            dump()

    def dump():
        (out / f"blocks_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")

    fit0 = tf.keras.Model.fit

    def fit(self, *args, callbacks=None, **kw):
        try:
            fit0(self, *args, callbacks=list(callbacks or []) + [Turns()], **kw)
        finally:
            dump()
            baton.leave()
        sys.stdout.flush()
        os._exit(0)

    tf.keras.Model.fit = fit
    if a.fake:
        import numpy as np
        x = np.random.default_rng(0).normal(size=(110 * 64, 32)).astype("float32")
        width = 64 if arm == "old" else 512
        m = tf.keras.Sequential([tf.keras.layers.Dense(width, activation="relu"), tf.keras.layers.Dense(width),
                                 tf.keras.layers.Dense(1)])
        m.compile("adam", "mse")
        m.fit(x, x[:, :1], batch_size=64, epochs=a.epochs, verbose=0)
        return
    from neural_trade.cli import main
    argv = ["train", "--epochs", str(a.epochs), "--no-calibrate", "--no-baselines", "--runs-dir", str(out / f"store_{arm}"),
            "--set", "EARLY=99"]
    for kv in a.set or []:
        argv += ["--set", kv]
    main(argv)


def run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for f in ("turn", "done_old", "done_new", "ready_old", "ready_new"):
        (out / f).unlink(missing_ok=True)
    (out / "turn").write_text(a.first, encoding="utf-8")
    t0 = time.time()
    procs, logs = [], []
    for arm, src in (("old", a.old_src), ("new", a.new_src)):
        env = dict(os.environ, PYTHONPATH=src, PYTHONIOENCODING="utf-8", NT_PREFLIGHT_CENSUS="skip",
                   NT_PREFLIGHT_WORKERS="1")
        if a.cpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        else:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        cmd = [sys.executable, os.path.abspath(__file__), "worker", str(out), arm, "--epochs", str(a.epochs)]
        cmd += ["--fake"] if a.fake else []
        for kv in a.set or []:
            cmd += ["--set", kv]
        logs.append(open(out / f"log_{arm}.txt", "w", encoding="utf-8"))
        cwd = str(out) if a.fake else str(Path(src).parent)
        procs.append(subprocess.Popen(cmd, env=env, cwd=cwd, stdout=logs[-1], stderr=subprocess.STDOUT))
        print(arm, "pid", procs[-1].pid, flush=True)
    try:
        while any(p.poll() is None for p in procs):
            if time.time() - t0 > a.max_minutes * 60:
                raise SystemExit(f"over {a.max_minutes} minutes: stopped")
            for p, arm in zip(procs, ARMS):
                if p.poll() not in (None, 0):
                    raise SystemExit(f"{arm} ended with {p.returncode}: see log_{arm}.txt")
            time.sleep(0.5)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for f in logs:
            f.close()
    print(f"both arms done in {time.time() - t0:.0f} s", flush=True)
    report(out)


T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20, 12: 2.18,
       13: 2.16, 14: 2.14, 15: 2.13, 19: 2.09, 24: 2.06, 29: 2.05}


def interval(v):
    n = len(v)
    m, s = st.mean(v), st.stdev(v)
    t = T95.get(n - 1) or T95[max(k for k in T95 if k <= n - 1)]
    return m, m - t * s / math.sqrt(n), m + t * s / math.sqrt(n)


def report(out):
    out = Path(out)
    b = {arm: json.loads((out / f"blocks_{arm}.json").read_text(encoding="utf-8")) for arm in ARMS}
    ms = {arm: [1000 * x["sec"] / STEPS for x in b[arm]["blocks"]] for arm in ARMS}
    n = min(len(ms["old"]), len(ms["new"]))
    logr = [math.log(y / x) for x, y in zip(ms["old"][:n], ms["new"][:n])]
    m, lo, hi = interval(logr)
    res = {"blocks_per_arm": n, "steps_per_block": STEPS,
           "ms_per_step": {k: {"median": round(st.median(v), 1), "min": round(min(v), 1), "max": round(max(v), 1),
                               "all": [round(x, 1) for x in v]} for k, v in ms.items()},
           "ratio_new_over_old": {"geometric_mean": round(math.exp(m), 4), "ci95": [round(math.exp(lo), 4), round(math.exp(hi), 4)],
                                  "median": round(math.exp(st.median(logr)), 4), "per_pair": [round(math.exp(x), 3) for x in logr]}}
    (out / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out"), r.add_argument("old_src"), r.add_argument("new_src")
    r.add_argument("--first", choices=ARMS, default="old")
    r.add_argument("--max-minutes", type=float, default=12)
    w = sub.add_parser("worker")
    w.add_argument("out"), w.add_argument("arm", choices=ARMS)
    for q in (r, w):
        q.add_argument("--epochs", type=int, default=2)
        q.add_argument("--fake", action="store_true")
        q.add_argument("--set", action="append")
    r.add_argument("--cpu", action="store_true")
    sub.add_parser("report").add_argument("out")
    a = ap.parse_args()
    {"run": run, "worker": worker, "report": lambda x: report(x.out)}[a.cmd](a)
