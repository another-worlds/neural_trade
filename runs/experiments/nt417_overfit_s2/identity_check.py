"""nt417_overfit_s2: the code-identity check of SPEC "The stored control cells are reused" (CPU, before any GPU time).

The wide golden run of scripts/golden_run.py (2 epochs on the CPU on the bundled 30-day file, the timed walk-forward
layout; history, predictions, calibration, periods and split, NT-312 point 4), for the default configuration:
  1. `record --setup wide --repo D:/Разобрать/nt/nt_exp_s2`: the src of the stored control cells (nt_exp_s2's src/ is
     4d604034's; checked below);
  2. `verify --repo <this worktree> --atol 0 --rtol 0`: this worktree's src, every array bit for bit.
The same golden_run.py (this worktree's, identical to 4d604034's; checked below) runs both, so only the src under test
differs. Each process gets PYTHONPATH at its repo's src (the preflight's census subprocesses inherit it), its own
preflight cache and a temp folder under logs/ (D:, git-ignored).

One golden run at a time, each after the machine gate (commit under 45 GB and C: at least 10 GB, twice 60 s apart;
nt417_machine.py). A verify that fails is tried again once with a fresh record (NT-411's rare load flake); a second
failure voids the reuse (exit 1): the screen stops before any GPU time and the lead decides. C: below 5 GB stops
everything (exit 4).

Run (Git Bash): PYTHONIOENCODING=utf-8 python identity_check.py
Writes identity_check.json and identity_check.txt next to this file; records and logs go to logs/identity/.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from nt417_machine import KILLED, TIMEOUT, MachineStop, c_free_gb, commit_gb, run_watched, wait_tf_gate

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
S2_REPO = Path("D:/Разобрать/nt/nt_exp_s2")
PY = "C:/Users/Step/miniforge3/envs/nt/python"
GOLDEN = WT / "scripts" / "golden_run.py"
OUT = HERE / "logs" / "identity"
ARMS = {"control": []}
STORED_SRC = "4d604034"
TXT = []


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    TXT.append(line)


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def env_for(repo: Path, cache: Path):
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, PYTHONPATH=str(repo / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
                NT_PREFLIGHT_CACHE=str(cache), TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))


def summary(log_path: Path):
    """The verify's own summary lines and its final JSON verdict."""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    verdict, keep = None, []
    for ln in lines:
        s = ln.strip()
        if s.startswith("[golden]") or s.startswith("FAIL") or s.startswith("by prefix"):
            keep.append(s)
        if s.startswith("{") and "golden_equal" in s:
            try:
                verdict = json.loads(s)
            except json.JSONDecodeError:
                pass
    return verdict, keep


def step(arm, attempt, kind, repo, cache, extra):
    npz = OUT / f"ident_{arm}_a{attempt}.npz"
    gate = wait_tf_gate(log)
    lp = OUT / f"{arm}_a{attempt}_{kind}.log"
    if kind == "record":
        cmd = [PY, str(GOLDEN), "record", str(npz), "--setup", "wide", "--repo", str(repo), *extra]
    else:
        cmd = [PY, str(GOLDEN), "verify", str(npz), "--repo", str(repo), "--atol", "0", "--rtol", "0", *extra]
    log(f"{arm} attempt {attempt}: {kind} with {repo / 'src'} (gate {gate})")
    code, wall, peak = run_watched(cmd, cwd=OUT, env=env_for(repo, cache), log_path=lp, timeout=3600, log=log)
    if code == KILLED:
        raise MachineStop(f"C: fell below 5 GB during the {arm} {kind}; its process tree was killed")
    rec = {"cmd": " ".join(cmd), "exit": code, "wall_s": wall, "gate": gate, "log": str(lp.relative_to(HERE)),
           "commit_gb_peak": peak, "commit_gb_after": round(commit_gb(), 1), "c_free_gb_after": round(c_free_gb(), 1)}
    if kind == "verify":
        verdict, keep = summary(lp)
        rec.update({"verdict": verdict, "summary": keep})
        for s in keep:
            log("    " + s)
    log(f"{arm} attempt {attempt}: {kind} exit {code} in {wall} s (peak commit {peak} GB)" +
        (f"; {rec['verdict']}" if kind == "verify" else ""))
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s2_head = git(S2_REPO, "rev-parse", "HEAD")
    s2_same = subprocess.run(["git", "-C", str(S2_REPO), "diff", "--quiet", STORED_SRC, "HEAD", "--", "src"]).returncode
    s2_dirty = git(S2_REPO, "status", "--porcelain", "--", "src")
    own_head = git(WT, "rev-parse", "HEAD")
    own_dirty = git(WT, "status", "--porcelain", "--", "src")
    own_changed = git(WT, "diff", "--stat", STORED_SRC, "HEAD", "--", "src").splitlines()
    result = {"spec": "runs/experiments/nt417_overfit_s2/SPEC.md (b776b820)", "golden_run": "scripts/golden_run.py",
              "stored_src": {"repo": str(S2_REPO), "head": s2_head, "src_equals": STORED_SRC if s2_same == 0 else None,
                             "src_modified": bool(s2_dirty)},
              "own_src": {"repo": str(WT), "head": own_head, "src_modified": bool(own_dirty),
                          "src_diff_stat_vs_stored": own_changed},
              "golden_run_same_in_both": subprocess.run(
                  ["git", "-C", str(WT), "diff", "--quiet", STORED_SRC, "HEAD", "--", "scripts/golden_run.py"]
              ).returncode == 0,
              "arms": {}}
    log(f"stored src: {S2_REPO} at {s2_head[:8]} (src/ equals {STORED_SRC}: {s2_same == 0}, modified: "
        f"{bool(s2_dirty)}); own src: {WT} at {own_head[:8]} (src/ modified: {bool(own_dirty)})")
    if s2_same != 0 or s2_dirty or own_dirty or not result["golden_run_same_in_both"]:
        log("the sources are not the ones the SPEC names: stop")
        result["verdict"] = "not run"
        return result, 1
    ok_all = True
    try:
        for arm, extra in ARMS.items():
            attempts = []
            equal = False
            for attempt in (1, 2):
                rec = step(arm, attempt, "record", S2_REPO, OUT / "cache_s2", extra)
                ver = step(arm, attempt, "verify", WT, OUT / "cache_417", extra) \
                    if rec["exit"] == 0 else None
                attempts.append({"record": rec, "verify": ver})
                equal = bool(ver and ver["exit"] == 0 and (ver.get("verdict") or {}).get("golden_equal") is True)
                if equal:
                    break
                if rec["exit"] == TIMEOUT or (ver and ver["exit"] == TIMEOUT):
                    log(f"{arm} attempt {attempt}: a step ran past its timeout")
                log(f"{arm} attempt {attempt}: not equal" + ("; trying once more" if attempt == 1 else ""))
            result["arms"][arm] = {"golden_equal": equal, "attempts": attempts}
            ok_all &= equal
    except MachineStop as e:
        log(f"STOP: {e}")
        result["verdict"] = f"stopped: {e}"
        return result, 4
    result["verdict"] = "equal: the reuse holds" if ok_all else "not equal: the reuse is void"
    log(result["verdict"])
    return result, 0 if ok_all else 1


if __name__ == "__main__":
    res, code = main()
    json.dump(res, open(HERE / "identity_check.json", "w", encoding="utf-8"), indent=1)
    (HERE / "identity_check.txt").write_text("\n".join(TXT) + "\n", encoding="utf-8", newline="\n")
    sys.exit(code)
