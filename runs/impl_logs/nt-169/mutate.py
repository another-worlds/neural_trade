"""Mutation checks of NT-169/428/439's tests: apply one change at a time to the script under test, run the three test
files, and record whether they catch it; the file is restored from git after each mutation.

    python runs/impl_logs/nt-169/mutate.py > runs/impl_logs/nt-169/mutations.txt
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
GATE, WATCH = "scripts/machine_gate.py", "scripts/actions_watch.py"
TESTS = ["tests/test_machine_gate.py", "tests/test_suite_lock.py", "tests/test_actions_watch.py"]

MUTATIONS = [
    (GATE, "spacing: no wait between GOs", "if last is not None and now - last < limits.spacing_s:",
     "if False:"),
    (GATE, "the cell's growth not reserved",
     "_decay(h.get(\"expect_gb\", 0), h.get(\"growth_s\", 0), now - float(h.get(\"start\", now))) for h in holders)",
     "0.0 for h in holders)"),
    (GATE, "recent starts not reserved", "             for s in state.starts if s.get(\"t\") not in held_gos)",
     "             for s in state.starts if False)"),
    (GATE, "decision without the OS mutex", "        if not self.mutex.acquire(wait):",
     "        if not True:"),
    (GATE, "a failed reading counts as free", "        return Verdict(False, [f\"the machine could not be read",
     "        return Verdict(True, [] and [f\"the machine could not be read"),
    (GATE, "disk line ignored", "    if reading.disk_free_gb < limits.min_disk_free_gb:", "    if False:"),
    (GATE, "commit line off by >=", "    if load >= top:", "    if load > top + 0.05:"),
    (GATE, "dead holders count as alive", "    p = procs_by_pid.get(int(pid))\n    if p is None:\n        return False",
     "    p = procs_by_pid.get(int(pid))\n    if p is None:\n        return True"),
    (GATE, "pid reuse not detected", "abs(float(created) - p.created) > 2.0", "abs(float(created) - p.created) > 1e9"),
    (GATE, "a targeted -n 2 run blocks a cell", "        elif _workers(a.workers) > max_workers:",
     "        elif _workers(a.workers) > 0:"),
    (GATE, "many workers with paths do not block", "        elif _workers(a.workers) > max_workers:",
     "        elif _workers(a.workers) > 10 ** 7:"),
    (GATE, "-k does not narrow", "    return not args.keyword and not any(", "    return not any("),
    (GATE, "a sub-folder does not narrow", "    return \"tests\" in parts[:-1]", "    return False"),
    (GATE, "suite does not wait for a cell", "    if kind == \"suite\" and cells:", "    if False:"),
    (GATE, "cell does not wait for a suite holder", "        if suites:\n            why.append(f\"a full suite holds",
     "        if False:\n            why.append(f\"a full suite holds"),
    (GATE, "workers take the suite lock", "    if hasattr(config, \"workerinput\"):\n        return None",
     "    if False:\n        return None"),
    (GATE, "CI takes the lock", "    if env.get(\"CI\") or env.get(\"GITHUB_ACTIONS\")", "    if env.get(\"NOPE_CI\")"),
    (GATE, "a nested pytest waits for its parent", "    if want == \"off\" or env.get(SUITE_HELD_ENV):",
     "    if want == \"off\":"),
    (GATE, "the lock is not released on interruption", "        except BaseException:          # interrupted",
     "        except ValueError:          # interrupted"),
    (GATE, "the waiter marker is never written", "                    waiter = self._add_waiter(label)",
     "                    waiter = None"),
    (GATE, "a waiter does not hold tests back", "        if waiting:\n            why.append(f\"a GPU cell waits",
     "        if False:\n            why.append(f\"a GPU cell waits"),
    (GATE, "abandoned holders are not removed", "            if id(h) not in alive and not h.get(\"foreign\"):",
     "            if False:"),
    (GATE, "a running golden run is not counted", "        load += max(0.0, gb - has)", "        load += 0.0"),
    (GATE, "a golden run's census counted twice", "    return sum(p.private_gb for p in procs if p.pid in t)",
     "    return 0.0"),
    (GATE, "--needs holders decay like the others", "if h.get(\"needs\") else", "if False else"),
    (GATE, "the golden reserve never ends", "                census = (p.created is None or",
     "                census = True or (p.created is None or"),
    (GATE, "big runs are not counted", "    if kind in OURS_KINDS and n_big >= limits.max_runs:", "    if False:"),
    # repair round 1 (QA of 2026-12-23) and QA's own eight
    (GATE, "QA: --numprocesses=N not parsed", '            if k == "--numprocesses":\n                workers = v\n',
     "            pass\n"),
    (GATE, "QA: the decision goes ahead when the gate lock stays busy", "        if not self.mutex.acquire(wait):",
     "        if not (self.mutex.acquire(wait) or True):"),
    (WATCH, "QA: incomplete annotations never re-read",
     'old.get("run_id") == r["id"] and old.get("complete")', 'old.get("run_id") == r["id"]'),
    (GATE, "QA: GITHUB_ACTIONS alone does not switch the lock off",
     'if env.get("CI") or env.get("GITHUB_ACTIONS") or', 'if env.get("CI") or'),
    (WATCH, "QA: wait never times out", "        if final or clock() >= end:\n", "        if final:\n"),
    (WATCH, "QA: jobs read with no reserve", '            elif not self.spare() or r["id"] not in newest:',
     '            elif r["id"] not in newest:'),
    (GATE, "QA: tests/ as the only argument narrows", 'return "tests" in parts[:-1]', 'return "tests" in parts'),
    (GATE, "QA: own holders not excluded",
     "    holders_other = [h for h in holders if not (set(map(int, h.get(\"pids\", []))) & me)]\n",
     "    holders_other = holders\n"),
    (WATCH, "IncompleteRead kills the watcher", "urllib.error.URLError, http.client.HTTPException, OSError",
     "urllib.error.URLError, OSError"),
    (WATCH, "a re-run keeps the first attempt", '                                                           and int(old.get("attempt", 1)) >= r["attempt"])):',
     '                                                           )):'),
    (WATCH, "a running re-run reads the old result", "        if newer:\n", "        if False:\n"),
    (WATCH, "jobs read for every old run", '            elif not self.spare() or r["id"] not in newest:',
     "            elif not self.spare():"),
    (GATE, "a waiting suite blocks cells", "exclude=me | waiting_suites | launchers)", "exclude=me)"),
    (GATE, "a suite starts beside a waiting cell", "        if waiting_cells:\n", "        if False:\n"),
    (GATE, "the suite never marks itself waiting", "            self.waiting = self._gate().add_suite_waiter(self.label)",
     "            self.waiting = None"),
    (GATE, "a let-go suite stays marked waiting", "        self._stop_waiting()                   # let go",
     "        pass                   # let go"),
    (GATE, "starts never count as big runs", "        if shown is None:\n            n += 1", "        if False:\n            n += 1"),
    (GATE, "a start counts for ever", "or now - t0 >= START_SHOW_S or", "or"),
    (GATE, "an unreadable holder file is dropped", "                st.broken.append(path)", "                pass"),
    (GATE, "a broken worktree link is followed", "            if not gitdir.is_dir():\n", "            if False:\n"),
    (GATE, "a waiter's reused pid by any program is alive", "    return p is not None and _is_python(p.name) and _alive(",
     "    return p is not None and _alive("),
    (GATE, "foreign locks without a pid never expire", "else x.get(\"age_s\", 0.0) < FOREIGN_NO_PID_MAX_AGE_S)",
     "else True)"),
    (GATE, "--markers takes the lock", '"collectonly", "markers", "showfixtures",', '"collectonly", "showfixtures",'),
    (GATE, "pytest's own parse ignored", "    if source is not None:                     # pytest's own parse",
     "    if False:                     # pytest's own parse"),
    (GATE, "no way out in the waiting message", "s so far; {WAY_OUT}\")", "s so far\")"),
    (WATCH, "an Authorization header", "HEADERS = {\"User-Agent\": \"ci-watcher\", \"Accept\": \"application/vnd.github+json\"}",
     "HEADERS = {\"User-Agent\": \"ci-watcher\", \"Accept\": \"application/vnd.github+json\", \"Authorization\": \"x\"}"),
    (WATCH, "a period below 3 minutes", "        self.period = max(MIN_PERIOD_S, float(period))",
     "        self.period = float(period)"),
    (WATCH, "no reserve", "        return self.left is None or self.left > RESERVE", "        return True"),
    (WATCH, "no slow-down near the limit", "        if self.left is not None and self.left <= SLOW_AT:",
     "        if False:"),
    (WATCH, "a rate limit not waited out",
     "                pause = max(self.period, min(3600.0, (e.reset - self.clock() + 5.0) if e.reset else BACKOFF_S))",
     "                pause = self.period"),
    (WATCH, "network errors stop the watcher", "            except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:",
     "            except (KeyError,) as e:"),
    (WATCH, "until is ignored", "            if once or (until is not None and self.clock() + pause >= until):",
     "            if once:"),
    (WATCH, "a skipped head is fetched and judged green", "            elif str(r[\"branch\"]).startswith(\"nt-\") and not r[\"ci_marker\"]:",
     "            elif False:"),
    (WATCH, "red without the names", "            if n.get(\"level\") == \"failure\" and t and t not in out:",
     "            if False:"),
    (WATCH, "cancelled read as red", "    if conclusion == \"cancelled\":\n        return CANCELLED",
     "    if conclusion == \"nope\":\n        return CANCELLED"),
    (WATCH, "a second watcher is allowed", "    if not lock.try_acquire():", "    if not lock.try_acquire() and False:"),
]


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", PYTHONPATH=str(REPO / "src"))
    caught = ran = 0
    only = set(sys.argv[1:])
    for path, name, old, new in MUTATIONS:
        if only and name not in only:
            continue
        f = REPO / path
        text = f.read_text(encoding="utf-8")
        if text.count(old) != 1:
            print(f"SKIP  {name}: the pattern is found {text.count(old)} times")
            continue
        f.write_text(text.replace(old, new), encoding="utf-8")
        try:
            r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-n", "2", *TESTS],
                               cwd=str(REPO), env=env, capture_output=True, text=True, encoding="utf-8", timeout=300)
            tail = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")][:1]
            ok = r.returncode != 0
        except subprocess.TimeoutExpired:
            r = None
            tail, ok = ["the tests hung (a loop that never ends) and were stopped after 300 s"], True
        finally:
            subprocess.run(["git", "checkout", "--", path], cwd=str(REPO), check=True)
        caught += ok
        ran += 1
        print(f"{'CAUGHT' if ok else 'MISSED'} {name}: {tail[0] if tail else r.stdout.strip().splitlines()[-1]}",
              flush=True)
    print(f"{caught} of {ran} mutations caught")


if __name__ == "__main__":
    main()
