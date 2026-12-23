"""Live demonstration of the machine gate on this machine (NT-169): several processes ask at once, with real readings, in
a state directory of their own (so the live gate of the night is not disturbed). Nothing is started on a GO.

    python runs/impl_logs/nt-169/demo_concurrent.py D:/Разобрать/nt/nt_scratch_1223/nt-169/demo_state > demo.log
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "machine_gate.py"


def burst(state: Path, kind: str, n: int, timeout: float, extra=()) -> None:
    env = dict(os.environ, NT_MACHINE_STATE=str(state))
    go = state / "go"
    starter = ("import os,sys,time,runpy\n"
               f"while not os.path.exists({str(go)!r}): time.sleep(0.005)\n"
               f"sys.argv=['machine_gate.py','start','--kind',{kind!r},'--timeout',{str(timeout)!r},"
               "'--label',sys.argv[1]]+" + repr(list(extra)) + "\n"
               f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n")
    procs = [subprocess.Popen([sys.executable, "-I", "-c", starter, f"demo-{kind}-{i}"], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
             for i in range(n)]
    time.sleep(2.0)
    t0 = time.time()
    go.write_text("x")
    for i, p in enumerate(procs):
        out, err = p.communicate(timeout=timeout + 120)
        print(f"  demo-{kind}-{i}: exit {p.returncode} after {time.time() - t0:.1f} s: {out.strip()}")
    go.unlink()


def main():
    state = Path(sys.argv[1])
    state.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, NT_MACHINE_STATE=str(state))
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} state {state}")
    t = time.time()
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "status"], env=env, capture_output=True, text=True,
                       encoding="utf-8")
    print(f"status ({time.time() - t:.2f} s, exit {r.returncode}): {r.stdout.strip()}")
    relaxed = ["--max-commit", "95", "--ours-max", "200", "--min-disk", "1"]
    for name, kind, n, timeout, extra in (("test", "test", 5, 15, []), ("cell", "cell", 5, 15, []),
                                          ("relaxed", "test", 5, 15, relaxed)):
        print(f"{time.strftime('%H:%M:%S')} {n} processes ask at once for a '{kind}' start (--timeout {timeout} "
              f"{' '.join(extra)}):")
        (state / name).mkdir(exist_ok=True)
        burst(state / name, kind, n, timeout, extra)   # a state of its own per burst: the spacing does not carry over
        print(f"gate.log of the '{name}' burst:")
        print((state / name / "gate.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
