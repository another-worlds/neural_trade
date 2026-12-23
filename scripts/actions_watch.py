"""One watcher of GitHub Actions for every agent on this machine, and a local wait for one commit's result (NT-439,
D-091).

The unauthenticated API allows 60 requests an hour per address, shared by every session and agent here (RUNBOOK
"Rate limit"). So one process reads the API and everybody else reads its files:

    python scripts/actions_watch.py run [--until 11:30] [--period 180] [--once]
        polls the run list of the ``ci`` workflow at most every 3 minutes and writes, in the state directory's ``ci/``:
          runs.json        the last 40 runs (id, branch, sha, status, conclusion, whether the message has [ci], times)
          <sha>.json       for each finished run's head: its outcome, each job with its minutes, and the annotations
                           of the failed jobs (the failing tests' names)
          <sha7>.txt       the same as text
          errors.log       network errors and rate-limit answers
        It keeps a reserve of requests for the run list, slows down near the limit (it sleeps until the limit's reset),
        survives network errors, stops at --until (local time, HH:MM or ISO), and refuses to start beside a live
        watcher (an OS lock on ci/watcher.lock).
    python scripts/actions_watch.py wait <sha> [--timeout 2700] [--now]
        reads only those files. The first word and the exit code tell the outcome:
          GREEN 0, RED 1 (with the failing tests' names), UNKNOWN 2 (no result yet, or no run for the commit),
          CANCELLED 3 (a later push to the branch cancelled it), SKIPPED 4 (a work branch's head without [ci]).

The requests carry a generic user agent and nothing else: no name, address or token. The repository comes from the
``origin`` remote in the git config (``--repo owner/name`` overrides it). The directory is
``scripts/machine_gate.py``'s state directory plus ``ci/`` (``--dir`` overrides it).
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"
HEADERS = {"User-Agent": "ci-watcher", "Accept": "application/vnd.github+json"}   # never a name, address or token
WORKFLOW = "ci"
#: The shortest poll period (RUNBOOK "Rate limit": a run at most every 3 minutes).
MIN_PERIOD_S = 180.0
#: Requests kept back for the run list itself: job and annotation reads stop at this many left.
RESERVE = 10
#: At or below this many requests left, the watcher sleeps until the limit's reset after the round.
SLOW_AT = 15
#: Without a reset time, a slow-down or an error waits this long.
BACKOFF_S = 600.0
#: How long ``wait`` sleeps between two reads of the files (local files: free).
WAIT_POLL_S = 20.0
#: A watcher reading older than this is reported as stale by ``wait``.
STALE_S = 900.0
#: Jobs and annotations are read only for the newest this many finished runs: a fresh state directory would spend
#: about 43 requests on old runs in its first round (QA of NT-439), most of the hour's 60.
JOBS_FOR_NEWEST = 10

GREEN, RED, UNKNOWN, CANCELLED, SKIPPED = "GREEN", "RED", "UNKNOWN", "CANCELLED", "SKIPPED"
EXIT = {GREEN: 0, RED: 1, UNKNOWN: 2, CANCELLED: 3, SKIPPED: 4}


def _machine_gate():
    mod = sys.modules.get("machine_gate")
    if mod is None:
        spec = importlib.util.spec_from_file_location("machine_gate", Path(__file__).with_name("machine_gate.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["machine_gate"] = mod
        spec.loader.exec_module(mod)
    return mod


def default_dir() -> Path:
    d = _machine_gate().state_dir() / "ci"
    d.mkdir(parents=True, exist_ok=True)
    return d


def repo_from_git() -> str | None:
    """``owner/name`` of the ``origin`` remote, read from the repository's git config (no git process)."""
    common = _machine_gate().git_common_dir()
    try:
        text = (common / "config").read_text(encoding="utf-8")
    except (OSError, TypeError):
        return None
    m = re.search(r'\[remote "origin"\][^\[]*?url\s*=\s*(\S+)', text)
    if not m:
        return None
    u = re.search(r"github\.com[:/]+([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", m.group(1))
    return f"{u.group(1)}/{u.group(2)}" if u else None


def http_get(url: str, timeout: float = 30.0):
    """(status, headers, parsed body). A 4xx/5xx answer is returned, not raised; a network error raises."""
    req = urllib.request.Request(url, headers=dict(HEADERS))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers.items()), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8") or "{}")
        except ValueError:
            body = {}
        return e.code, dict(e.headers.items()) if e.headers else {}, body


def minutes(job: dict) -> float:
    try:
        a = dt.datetime.fromisoformat(job["started_at"].replace("Z", "+00:00"))
        b = dt.datetime.fromisoformat(job["completed_at"].replace("Z", "+00:00"))
        return round((b - a).total_seconds() / 60, 1)
    except (AttributeError, KeyError, TypeError, ValueError):
        return float("nan")


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class RateLimited(RuntimeError):
    def __init__(self, reset: float | None, text: str):
        super().__init__(text)
        self.reset = reset


def _int(h: dict, key: str):
    for k, v in h.items():
        if k.lower() == key.lower():
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
    return None


class Watcher:
    def __init__(self, out: Path, repo: str, *, fetch=http_get, clock=time.time, sleep=time.sleep,
                 period: float = MIN_PERIOD_S, say=None):
        self.out, self.repo, self.fetch = Path(out), repo, fetch
        self.clock, self.sleep = clock, sleep
        self.period = max(MIN_PERIOD_S, float(period))
        self.left: int | None = None
        self.reset: float | None = None
        self.requests = 0
        self.say = say or (lambda m: print(m, flush=True))
        self.out.mkdir(parents=True, exist_ok=True)

    # ---- one request
    def get(self, path: str):
        status, headers, body = self.fetch(f"{API}/repos/{self.repo}{path}")
        self.requests += 1
        left, reset = _int(headers, "X-RateLimit-Remaining"), _int(headers, "X-RateLimit-Reset")
        if left is not None:
            self.left = left
        if reset is not None:
            self.reset = float(reset)
        if status in (403, 429) and (left == 0 or "rate limit" in str(body.get("message", "")).lower()):
            raise RateLimited(self.reset, f"rate limit: HTTP {status} {body.get('message', '')}".strip())
        if status != 200:
            raise OSError(f"HTTP {status} for {path}: {body.get('message', '')}")
        return body

    def error(self, text: str) -> None:
        with open(self.out / "errors.log", "a", encoding="utf-8") as fh:
            fh.write(f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S} {text}\n")

    def spare(self) -> bool:
        return self.left is None or self.left > RESERVE

    # ---- one round
    def round(self) -> None:
        data = self.get("/actions/runs?per_page=40")
        runs = []
        for r in data.get("workflow_runs", []):
            if r.get("name") != WORKFLOW:
                continue
            msg = (r.get("head_commit") or {}).get("message") or ""
            runs.append({"id": r["id"], "branch": r.get("head_branch"), "sha": r.get("head_sha"),
                         "status": r.get("status"), "conclusion": r.get("conclusion"), "event": r.get("event"),
                         "created": r.get("created_at"), "updated": r.get("updated_at"),
                         "attempt": int(r.get("run_attempt") or 1),
                         "ci_marker": "[ci]" in msg, "message": msg[:300]})
        _write(self.out / "runs.json", json.dumps({"read_at": dt.datetime.now().isoformat(timespec="seconds"),
                                                   "read_at_epoch": self.clock(), "left": self.left,
                                                   "reset": self.reset, "runs": runs}, indent=1, ensure_ascii=False))
        newest = {x["id"] for x in sorted((x for x in runs if x["status"] == "completed"), key=lambda x: -x["id"])
                  [:JOBS_FOR_NEWEST]}
        for r in sorted(runs, key=lambda x: x["id"]):
            if r["status"] != "completed":
                continue
            old = _read(self.out / f"{r['sha']}.json")
            if old and (old.get("run_id", 0) > r["id"] or (old.get("run_id") == r["id"] and old.get("complete")
                                                           and int(old.get("attempt", 1)) >= r["attempt"])):
                continue                              # a re-run (a newer attempt) replaces the older result
            res = {"run_id": r["id"], "attempt": r["attempt"], "branch": r["branch"], "sha": r["sha"],
                   "conclusion": r["conclusion"], "jobs": [], "complete": True}
            if r["conclusion"] == "cancelled":
                res["outcome"] = CANCELLED
            elif str(r["branch"]).startswith("nt-") and not r["ci_marker"]:
                res["outcome"] = SKIPPED              # D-091: a work branch's head without [ci] skips every job
            elif not self.spare() or r["id"] not in newest:
                continue                              # the reserve, or an old run: read its jobs later, if ever
            else:
                jobs = self.get(f"/actions/runs/{r['id']}/jobs?per_page=30").get("jobs", [])
                for j in jobs:
                    job = {"name": j.get("name"), "conclusion": j.get("conclusion"), "minutes": minutes(j),
                           "annotations": []}
                    if j.get("conclusion") == "failure":
                        if self.spare():
                            notes = self.get(f"/check-runs/{j['id']}/annotations?per_page=50")
                            job["annotations"] = [{"level": n.get("annotation_level"),
                                                   "title": (n.get("title") or "")[:300],
                                                   "message": (n.get("message") or "")[:900]} for n in notes]
                        else:
                            res["complete"] = False   # annotations not read yet: re-read in a later round
                    res["jobs"].append(job)
                res["outcome"] = outcome_of(r["conclusion"], res["jobs"])
            _write(self.out / f"{r['sha']}.json", json.dumps(res, indent=1, ensure_ascii=False))
            _write(self.out / f"{r['sha'][:7]}.txt", result_text(res))

    def next_sleep(self) -> float:
        if self.left is not None and self.left <= SLOW_AT:
            if self.reset is not None:
                return max(self.period, min(3600.0, self.reset - self.clock() + 5.0))
            return max(self.period, BACKOFF_S)
        return self.period

    def run(self, until: float | None, once: bool = False) -> None:
        while True:
            try:
                self.round()
                pause = self.next_sleep()
            except RateLimited as e:
                self.error(str(e))
                pause = max(self.period, min(3600.0, (e.reset - self.clock() + 5.0) if e.reset else BACKOFF_S))
            except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, KeyError, TypeError) as e:
                self.error(f"{type(e).__name__}: {e}")
                pause = self.period
            if once or (until is not None and self.clock() + pause >= until):
                return
            self.sleep(pause)


def outcome_of(conclusion, jobs) -> str:
    if conclusion == "cancelled":
        return CANCELLED
    if jobs and all(j.get("conclusion") == "skipped" for j in jobs):
        return SKIPPED
    if conclusion == "success":
        return GREEN
    if conclusion == "skipped":
        return SKIPPED
    return RED


def failing_tests(res: dict) -> list:
    out = []
    for j in res.get("jobs", []):
        for n in j.get("annotations", []):
            t = (n.get("title") or "").strip()
            if n.get("level") == "failure" and t and t not in out:
                out.append(t)
    return out


def result_text(res: dict) -> str:
    lines = [f"run {res['run_id']} branch {res['branch']} head {res['sha'][:10]}: {res['conclusion']} "
             f"({res.get('outcome')})"]
    for j in res.get("jobs", []):
        lines.append(f"  {j['name']}: {j['conclusion']} ({j['minutes']} min)")
        for n in j.get("annotations", []):
            lines.append(f"    [{n['level']}] {n['title'][:200]} | {n['message'][:900]}")
    if not res.get("complete", True):
        lines.append("  (the failed jobs' annotations are not read yet: the watcher kept its reserve)")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------- wait <sha>


def look(out: Path, sha: str, now: float) -> tuple[str, str, bool]:
    """(outcome, text, final) for one commit, from the watcher's files only."""
    sha = sha.strip().lower()
    found = sorted(out.glob(f"{sha}*.json")) if len(sha) >= 7 else []
    results = [r for r in (_read(p) for p in found) if isinstance(r, dict) and "outcome" in r]
    data = _read(out / "runs.json") or {}
    if results:
        res = max(results, key=lambda r: (r.get("run_id", 0), int(r.get("attempt", 1))))
        newer = [r for r in data.get("runs", []) if r.get("id") == res.get("run_id")
                 and int(r.get("attempt", 1)) > int(res.get("attempt", 1))]
        if newer:
            r = newer[0]
            return UNKNOWN, (f"{UNKNOWN} run {r['id']} on {r.get('branch')} is re-run (attempt {r.get('attempt')}, "
                             f"{r.get('status')}); the result of attempt {res.get('attempt', 1)} "
                             f"({res['outcome']}) no longer counts"), False
        o = res["outcome"]
        text = f"{o} run {res['run_id']} on {res['branch']} head {res['sha'][:10]}: {res['conclusion']}"
        if o == RED:
            bad = [j["name"] for j in res["jobs"] if j.get("conclusion") == "failure"]
            names = failing_tests(res)
            text += f"; failed jobs: {', '.join(bad) or 'none'}"
            text += ("; failing tests:\n  " + "\n  ".join(names)) if names else "; no failing test names read"
            if not res.get("complete", True):
                text += "\n  (annotations not read yet; wait again for the names)"
        elif o == CANCELLED:
            text += " (a later push to the same branch cancelled it)"
        elif o == SKIPPED:
            text += " (every job skipped: the head commit's message has no [ci], D-091)"
        return o, text, o != RED or res.get("complete", True)
    if not data:
        return UNKNOWN, f"{UNKNOWN} the watcher has written nothing in {out} (is `actions_watch.py run` running?)", False
    age = now - float(data.get("read_at_epoch", now))
    stale = f"; the watcher's last reading is {age / 60:.0f} min old (is it running?)" if age > STALE_S else ""
    mine = [r for r in data.get("runs", []) if str(r.get("sha", "")).lower().startswith(sha)]
    if not mine:
        return UNKNOWN, (f"{UNKNOWN} no run for {sha[:10]} in the list read at {data.get('read_at')} (not pushed yet, "
                         f"or a push that changes only ignored paths starts none){stale}"), False
    r = max(mine, key=lambda x: x["id"])
    if r["status"] == "completed" and str(r["branch"]).startswith("nt-") and not r.get("ci_marker"):
        return SKIPPED, f"{SKIPPED} run {r['id']} on {r['branch']}: the head commit's message has no [ci] (D-091)", True
    if r["status"] == "completed" and r["conclusion"] == "cancelled":
        return CANCELLED, f"{CANCELLED} run {r['id']} on {r['branch']}: a later push cancelled it", True
    return UNKNOWN, (f"{UNKNOWN} run {r['id']} on {r['branch']}: {r['status']} {r.get('conclusion') or ''} "
                     f"(read at {data.get('read_at')}){stale}"), False


def wait(out: Path, sha: str, timeout: float, *, clock=time.time, sleep=time.sleep) -> tuple[str, str]:
    end = clock() + timeout
    while True:
        o, text, final = look(out, sha, clock())
        if final or clock() >= end:
            return o, text
        sleep(WAIT_POLL_S)


# ---------------------------------------------------------------------------------------------------------- the CLI


def parse_until(text: str | None, now: dt.datetime | None = None) -> float | None:
    """``HH:MM`` (the next such local time) or an ISO time, as epoch seconds; None for no end."""
    if not text:
        return None
    now = now or dt.datetime.now()
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        h, m = map(int, text.split(":"))
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if t <= now:
            t += dt.timedelta(days=1)
        return t.timestamp()
    return dt.datetime.fromisoformat(text).timestamp()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--until", default=None, help="stop at this local time (HH:MM or ISO)")
    r.add_argument("--period", type=float, default=MIN_PERIOD_S, help=f"seconds between rounds (at least {MIN_PERIOD_S:g})")
    r.add_argument("--once", action="store_true")
    r.add_argument("--repo", default=None, help="owner/name (default: the origin remote)")
    w = sub.add_parser("wait")
    w.add_argument("sha")
    w.add_argument("--timeout", type=float, default=45 * 60)
    w.add_argument("--now", action="store_true", help="one look, no waiting")
    for p in (r, w):
        p.add_argument("--dir", default=None)
    a = ap.parse_args(argv)
    out = Path(a.dir) if a.dir else default_dir()
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "wait":
        o, text = wait(out, a.sha, 0 if a.now else a.timeout)
        print(text)
        return EXIT[o]
    repo = a.repo or repo_from_git()
    if not repo:
        print("no GitHub origin remote in the git config: pass --repo owner/name")
        return 2
    lock = _machine_gate().FileLock(out / "watcher.lock")
    if not lock.try_acquire():
        info = _read(out / "watcher.json") or {}
        print(f"a watcher already runs (pid {info.get('pid', '?')}, since {info.get('since', '?')}, until "
              f"{info.get('until', '?')}): read its files with `wait`, do not start a second one")
        return 3
    try:
        until = parse_until(a.until)
        _write(out / "watcher.json", json.dumps({"pid": os.getpid(), "since": dt.datetime.now().isoformat(
            timespec="seconds"), "until": a.until, "repo": repo}))
        Watcher(out, repo, period=a.period).run(until, once=a.once)
    finally:
        lock.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
