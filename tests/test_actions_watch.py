"""The one watcher of GitHub Actions (NT-439): scripts/actions_watch.py with stubbed HTTP answers (shaped like the
runs the scratch watcher saved on 2026-12-23) and a fake clock; it never calls the real API."""
from __future__ import annotations

import http.client
import importlib.util
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.test_machine_gate import mg  # noqa: F401  (registers machine_gate for the watcher)

REPO = Path(__file__).resolve().parent.parent


def _load():
    mod = sys.modules.get("actions_watch")
    if mod is None:
        spec = importlib.util.spec_from_file_location("actions_watch", REPO / "scripts" / "actions_watch.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["actions_watch"] = mod
        spec.loader.exec_module(mod)
    return mod


aw = _load()
SHA_GREEN = "f711bd86" + "0" * 32
SHA_RED = "217da5ab35" + "1" * 30
SHA_SKIP = "8917121d5e" + "2" * 30
SHA_CANCEL = "9e7b09ee96fa5cad437ef208bd87d681f120ef55"
SHA_RUNNING = "9a5978b40e7e10e0ca84d6a9ac965884191a9e2a"


def run(id_, branch, sha, status, conclusion, message):
    return {"id": id_, "name": "ci", "head_branch": branch, "head_sha": sha, "status": status,
            "conclusion": conclusion, "event": "push", "created_at": "2026-12-22T21:24:44Z",
            "updated_at": "2026-12-22T21:44:52Z", "head_commit": {"message": message}}


RUNS = {"workflow_runs": [
    run(48208782642, "remediation/plan", SHA_GREEN, "completed", "success", "NT-419 merged"),
    run(48197793166, "remediation/plan", SHA_RED, "completed", "failure", "NT-417's card"),
    run(51170321534, "nt-055", SHA_SKIP, "completed", "success", "NT-055: work in progress"),
    run(51171588103, "remediation/plan", SHA_CANCEL, "completed", "cancelled", "STATUS"),
    run(51173275503, "nt-387", SHA_RUNNING, "in_progress", None, "NT-387: full suite on GitHub [ci]"),
    {**run(1, "x", "a" * 40, "completed", "success", "x"), "name": "nightly"},
]}


def job(id_, name, conclusion, minutes=10):
    return {"id": id_, "name": name, "conclusion": conclusion, "started_at": "2026-12-09T06:00:00Z",
            "completed_at": f"2026-12-09T06:{minutes:02d}:00Z"}


JOBS = {
    48208782642: {"jobs": [job(1, "lint", "success", 1), job(2, "unit (shard 1)", "success", 12),
                           job(3, "coverage", "success", 1)]},
    48197793166: {"jobs": [job(11, "lint", "success", 1), job(12, "unit (shard 2)", "failure", 11),
                           job(13, "coverage", "skipped", 0)]},
}
NOTES = {12: [
    {"annotation_level": "failure", "title": "tests.test_hub_cards::test_the_committed_cards_newest_first",
     "message": "AssertionError: assert ['nt417_overf...ol_sizing_s1'] == ['nt107_nt395...ol_sizing_s1']"},
    {"annotation_level": "failure", "title": "tests.test_hub_cards::test_headline_arms_are_the_ones_the_reports_name",
     "message": "AssertionError"},
    {"annotation_level": "failure", "title": "", "message": "Process completed with exit code 1."},
]}


class FakeAPI:
    def __init__(self, left=50, reset=2_000_000.0):
        self.urls, self.left, self.reset = [], left, reset
        self.fail_next = []          # exceptions or (status, body) to answer with, in order

    def __call__(self, url):
        self.urls.append(url)
        if self.fail_next:
            f = self.fail_next.pop(0)
            if isinstance(f, BaseException):
                raise f
            return f[0], {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(self.reset))}, f[1]
        self.left -= 1
        h = {"X-RateLimit-Remaining": str(self.left), "X-RateLimit-Reset": str(int(self.reset))}
        assert url.startswith("https://api.github.com/repos/owner/repo/")
        if url.endswith("/actions/runs?per_page=40"):
            return 200, h, RUNS
        if "/jobs" in url:
            return 200, h, JOBS[int(url.split("/runs/")[1].split("/")[0])]
        if "/annotations" in url:
            return 200, h, NOTES[int(url.split("/check-runs/")[1].split("/")[0])]
        raise AssertionError(url)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t, self.slept = t, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def watcher(tmp_path, api=None, clock=None, **kw):
    clock = clock or Clock()
    api = api or FakeAPI()
    return aw.Watcher(tmp_path / "ci", "owner/repo", fetch=api, clock=clock, sleep=clock.sleep, say=lambda m: None,
                      **kw), api, clock


def test_one_round_writes_the_run_list_and_each_finished_runs_result(tmp_path):
    w, api, _ = watcher(tmp_path)
    w.run(None, once=True)
    out = tmp_path / "ci"
    data = json.loads((out / "runs.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["runs"]] == [48208782642, 48197793166, 51170321534, 51171588103, 51173275503]
    assert data["left"] == 49 and data["runs"][4]["ci_marker"] is True   # read with the list, before the job reads
    green = json.loads((out / f"{SHA_GREEN}.json").read_text())
    assert green["outcome"] == "GREEN" and [j["minutes"] for j in green["jobs"]] == [1.0, 12.0, 1.0]
    red = json.loads((out / f"{SHA_RED}.json").read_text())
    assert red["outcome"] == "RED" and red["complete"] and len(red["jobs"][1]["annotations"]) == 3
    assert "unit (shard 2): failure (11.0 min)" in (out / f"{SHA_RED[:7]}.txt").read_text()
    # skipped and cancelled runs cost no request; the run in progress has no result yet
    assert json.loads((out / f"{SHA_SKIP}.json").read_text())["outcome"] == "SKIPPED"
    assert json.loads((out / f"{SHA_CANCEL}.json").read_text())["outcome"] == "CANCELLED"
    assert not (out / f"{SHA_RUNNING}.json").exists()
    assert len(api.urls) == 4                     # the list, two job lists, one annotation list
    # a second round reads only the list again
    w.run(None, once=True)
    assert len(api.urls) == 5


def test_the_requests_carry_a_generic_user_agent_and_nothing_else(monkeypatch):
    seen = []

    class Resp:
        status = 200
        headers = {"X-RateLimit-Remaining": "59"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout):
        seen.append(req)
        return Resp()
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    status, headers, body = aw.http_get("https://api.github.com/repos/owner/repo/actions/runs?per_page=40")
    assert status == 200 and body == {}
    (req,) = seen
    sent = {k.lower(): v for k, v in req.header_items()}
    assert sent == {"user-agent": "ci-watcher", "accept": "application/vnd.github+json"}
    assert not any(k in sent for k in ("authorization", "from", "cookie"))
    assert aw.HEADERS == {"User-Agent": "ci-watcher", "Accept": "application/vnd.github+json"}


def test_a_rate_limit_answer_is_logged_and_the_watcher_sleeps_until_the_reset(tmp_path):
    clock = Clock()
    api = FakeAPI(reset=clock.t + 1500)
    api.fail_next = [(403, {"message": "API rate limit exceeded for 1.2.3.4."})]
    w, _, _ = watcher(tmp_path, api, clock)
    w.run(until=clock.t + 1600)
    log = (tmp_path / "ci" / "errors.log").read_text(encoding="utf-8")
    assert "rate limit: HTTP 403" in log
    assert clock.slept[0] == pytest.approx(1505.0)          # until the reset, not the 3-minute period
    assert len(api.urls) == 1 + 4                           # then one full round after the reset, then --until


def test_near_the_limit_it_keeps_the_reserve_and_slows_down(tmp_path):
    clock = Clock()
    api = FakeAPI(left=aw.RESERVE + 1, reset=clock.t + 2000)   # the run list leaves exactly the reserve
    w, _, _ = watcher(tmp_path, api, clock)
    w.run(None, once=True)
    assert len(api.urls) == 1                               # no job list read into the reserve
    assert not (tmp_path / "ci" / f"{SHA_GREEN}.json").exists()
    assert (tmp_path / "ci" / f"{SHA_SKIP}.json").exists()  # skipped and cancelled need no request
    assert w.next_sleep() == pytest.approx(2005.0)


def test_annotations_left_for_later_are_read_in_a_later_round(tmp_path):
    clock = Clock()
    api = FakeAPI(left=aw.RESERVE + 2)             # the list and the red run's jobs; no annotations
    w, _, _ = watcher(tmp_path, api, clock)
    w.run(None, once=True)
    red = json.loads((tmp_path / "ci" / f"{SHA_RED}.json").read_text())
    assert red["outcome"] == "RED" and red["complete"] is False
    o, text = aw.wait(tmp_path / "ci", SHA_RED[:7], 0, clock=clock, sleep=clock.sleep)
    assert o == "RED" and "annotations not read yet" in text
    api.left = 50
    w.run(None, once=True)
    red = json.loads((tmp_path / "ci" / f"{SHA_RED}.json").read_text())
    assert red["complete"] is True and red["jobs"][1]["annotations"]


def test_a_network_error_is_survived(tmp_path):
    clock = Clock()
    api = FakeAPI()
    api.fail_next = [urllib.error.URLError("getaddrinfo failed"), TimeoutError("timed out")]
    w, _, _ = watcher(tmp_path, api, clock)
    w.run(until=clock.t + 3 * aw.MIN_PERIOD_S + 1)
    log = (tmp_path / "ci" / "errors.log").read_text(encoding="utf-8").splitlines()
    assert "URLError" in log[0] and "TimeoutError" in log[1]
    assert (tmp_path / "ci" / "runs.json").exists()          # the third round succeeded
    assert clock.slept == [aw.MIN_PERIOD_S] * 3


def test_the_period_is_never_below_three_minutes(tmp_path):
    w, _, _ = watcher(tmp_path, period=10)
    assert w.period == aw.MIN_PERIOD_S


def test_it_stops_at_until(tmp_path):
    clock = Clock()
    w, api, _ = watcher(tmp_path, clock=clock)
    w.run(until=clock.t + 2 * aw.MIN_PERIOD_S + 1)
    assert api.urls.count("https://api.github.com/repos/owner/repo/actions/runs?per_page=40") == 3
    assert clock.slept == [aw.MIN_PERIOD_S] * 2


def test_a_second_watcher_is_refused(tmp_path, monkeypatch, capsys):
    out = tmp_path / "ci"
    out.mkdir()
    live = mg.FileLock(out / "watcher.lock")
    assert live.try_acquire()
    (out / "watcher.json").write_text(json.dumps({"pid": 4242, "since": "02:00", "until": "11:30"}))
    try:
        code = aw.main(["run", "--dir", str(out), "--repo", "owner/repo", "--once"])
    finally:
        live.release()
    assert code == 3 and "a watcher already runs (pid 4242" in capsys.readouterr().out


def test_parse_until_takes_the_next_such_time():
    import datetime as dt
    now = dt.datetime(2026, 12, 23, 10, 0)
    assert aw.parse_until("11:30", now) == dt.datetime(2026, 12, 23, 11, 30).timestamp()
    assert aw.parse_until("09:00", now) == dt.datetime(2026, 12, 24, 9, 0).timestamp()
    assert aw.parse_until(None) is None


def test_repo_from_the_git_config(tmp_path, monkeypatch):
    git = tmp_path / ".git"
    git.mkdir()
    (git / "config").write_text('[core]\n\tbare = false\n[remote "origin"]\n\turl = https://github.com/owner/repo.git\n'
                                '\tfetch = +refs/heads/*:refs/remotes/origin/*\n')
    monkeypatch.setattr(mg, "git_common_dir", lambda *a, **k: git)
    assert aw.repo_from_git() == "owner/repo"
    (git / "config").write_text('[remote "origin"]\n\turl = git@github.com:owner/other\n')
    assert aw.repo_from_git() == "owner/other"


# ------------------------------------------------------------------------------------------------------- wait <sha>


@pytest.fixture()
def files(tmp_path):
    clock = Clock()
    w, _, _ = watcher(tmp_path, clock=clock)
    w.run(None, once=True)
    return tmp_path / "ci", clock


@pytest.mark.parametrize("sha, outcome, needles", [
    (SHA_GREEN[:7], "GREEN", ["run 48208782642 on remediation/plan"]),
    (SHA_RED, "RED", ["failed jobs: unit (shard 2)", "tests.test_hub_cards::test_the_committed_cards_newest_first",
                      "tests.test_hub_cards::test_headline_arms_are_the_ones_the_reports_name"]),
    (SHA_CANCEL[:10], "CANCELLED", ["cancelled it"]),
    (SHA_SKIP[:7], "SKIPPED", ["no [ci]"]),
    ("deadbee", "UNKNOWN", ["no run for deadbee"]),
    (SHA_RUNNING[:7], "UNKNOWN", ["in_progress"]),
])
def test_wait_tells_each_outcome_by_text_and_exit_code(files, sha, outcome, needles, capsys):
    out, clock = files
    o, text = aw.wait(out, sha, 0, clock=clock, sleep=clock.sleep)
    assert o == outcome and text.startswith(outcome)
    for n in needles:
        assert n in text, text
    code = aw.main(["wait", sha, "--now", "--dir", str(out)])
    assert code == aw.EXIT[outcome] and capsys.readouterr().out.startswith(outcome)


def test_wait_exit_codes_are_distinct():
    assert sorted(aw.EXIT.values()) == [0, 1, 2, 3, 4] and aw.EXIT["GREEN"] == 0 and aw.EXIT["RED"] == 1


def test_wait_waits_until_the_run_finishes(files):
    out, clock = files
    calls = []

    def sleep(s):
        calls.append(s)
        clock.t += s
        if len(calls) == 3:          # the watcher writes the result meanwhile
            res = {"run_id": 51173275503, "branch": "nt-387", "sha": SHA_RUNNING, "conclusion": "success",
                   "complete": True, "outcome": "GREEN",
                   "jobs": [{"name": "lint", "conclusion": "success", "minutes": 0.3, "annotations": []}]}
            (out / f"{SHA_RUNNING}.json").write_text(json.dumps(res))
    o, text = aw.wait(out, SHA_RUNNING[:7], 3600, clock=clock, sleep=sleep)
    assert o == "GREEN" and calls == [aw.WAIT_POLL_S] * 3


def test_wait_reports_a_stale_watcher_and_an_absent_one(tmp_path, files):
    out, clock = files
    o, text = aw.wait(out, "deadbee", 0, clock=Clock(clock.t + aw.STALE_S + 60), sleep=clock.sleep)
    assert o == "UNKNOWN" and "min old (is it running?)" in text
    o, text = aw.wait(tmp_path / "empty", "deadbee", 0)
    assert o == "UNKNOWN" and "written nothing" in text


def test_a_skipped_run_on_a_branch_whose_jobs_all_skipped_reads_skipped():
    assert aw.outcome_of("success", [{"conclusion": "skipped"}, {"conclusion": "skipped"}]) == "SKIPPED"
    assert aw.outcome_of("success", [{"conclusion": "success"}, {"conclusion": "skipped"}]) == "GREEN"
    assert aw.outcome_of("failure", [{"conclusion": "failure"}]) == "RED"
    assert aw.outcome_of("cancelled", []) == "CANCELLED"


def test_a_round_on_the_run_list_saved_on_the_night_of_2026_12_23(tmp_path):
    """The 40 runs the scratch watcher saved (tests/fixtures/actions_watch_runs_20261223.json), served back in the
    API's shape with only the list's request to spare: cancelled runs and a work branch's head without [ci] get their
    outcome at no cost; nothing else is read into the reserve."""
    saved = json.loads((REPO / "tests" / "fixtures" / "actions_watch_runs_20261223.json").read_text(encoding="utf-8"))
    api_runs = {"workflow_runs": [run(r["id"], r["branch"], r["sha"], r["status"], r["conclusion"], r["message"])
                                  for r in saved["runs"]]}
    urls = []

    def fetch(url):
        urls.append(url)
        return 200, {"X-RateLimit-Remaining": str(aw.RESERVE), "X-RateLimit-Reset": "2000000"}, api_runs
    clock = Clock()
    w = aw.Watcher(tmp_path / "ci", "owner/repo", fetch=fetch, clock=clock, sleep=clock.sleep, say=lambda m: None)
    w.run(None, once=True)
    assert len(urls) == 1
    cancelled = {r["sha"] for r in saved["runs"] if r["conclusion"] == "cancelled"}
    skipped = {r["sha"] for r in saved["runs"] if r["status"] == "completed" and r["conclusion"] != "cancelled"
               and str(r["branch"]).startswith("nt-") and "[ci]" not in r["message"]}
    written = {p.stem: json.loads(p.read_text())["outcome"] for p in (tmp_path / "ci").glob("*.json")
               if p.name not in ("runs.json",)}
    assert written == {**{s: "CANCELLED" for s in cancelled}, **{s: "SKIPPED" for s in skipped}}
    assert len(cancelled) >= 5 and len(skipped) >= 1
    running = next(r["sha"] for r in saved["runs"] if r["status"] != "completed")
    o, text = aw.wait(tmp_path / "ci", running[:7], 0, clock=clock, sleep=clock.sleep)
    assert o == "UNKNOWN" and text.startswith("UNKNOWN run ")


# ------------------------------------------------------------------------------------------ repair round 1 (QA)


def test_a_dropped_connection_mid_body_is_survived(tmp_path):
    """http.client.IncompleteRead is no OSError: it killed the watcher (QA of NT-439)."""
    clock = Clock()
    api = FakeAPI()
    api.fail_next = [http.client.IncompleteRead(b"{\"workflow_runs\": [", 4000), http.client.BadStatusLine("")]
    w, _, _ = watcher(tmp_path, api, clock)
    w.run(until=clock.t + 3 * aw.MIN_PERIOD_S + 1)
    log = (tmp_path / "ci" / "errors.log").read_text(encoding="utf-8").splitlines()
    assert "IncompleteRead" in log[0] and "BadStatusLine" in log[1]
    assert (tmp_path / "ci" / "runs.json").exists()


def test_a_re_run_replaces_the_first_attempts_result(tmp_path):
    api = FakeAPI()
    w, _, _ = watcher(tmp_path, api)
    w.run(None, once=True)
    out = tmp_path / "ci"
    assert aw.look(out, SHA_RED, 1_000_000.0)[0] == "RED"
    red = next(r for r in RUNS["workflow_runs"] if r["head_sha"] == SHA_RED)
    rerun = {**red, "status": "in_progress", "conclusion": None, "run_attempt": 2}
    api_runs = {"workflow_runs": [rerun if r is red else r for r in RUNS["workflow_runs"]]}

    def fetch(url, base=api):
        if url.endswith("/actions/runs?per_page=40"):
            base.urls.append(url)
            return 200, {"X-RateLimit-Remaining": "40"}, api_runs
        return base(url)
    w.fetch = fetch
    w.run(None, once=True)
    o, text, final = aw.look(out, SHA_RED, 1_000_000.0)
    assert o == "UNKNOWN" and not final and "attempt 2" in text, text
    api_runs["workflow_runs"] = [{**rerun, "status": "completed", "conclusion": "success"} if r is rerun else r
                                 for r in api_runs["workflow_runs"]]
    JOBS_GREEN = {"jobs": [job(21, "lint", "success", 1), job(22, "unit (shard 2)", "success", 11)]}

    def fetch2(url):
        if "/runs/48197793166/jobs" in url:
            return 200, {"X-RateLimit-Remaining": "38"}, JOBS_GREEN
        return fetch(url)
    w.fetch = fetch2
    w.run(None, once=True)
    o, text, final = aw.look(out, SHA_RED, 1_000_000.0)
    assert o == "GREEN" and final, text
    assert json.loads((out / f"{SHA_RED}.json").read_text())["attempt"] == 2


def test_a_fresh_watcher_reads_jobs_only_for_the_newest_runs(tmp_path):
    many = {"workflow_runs": [run(1000 + i, "remediation/plan", f"{i:040x}", "completed", "success", "x")
                              for i in range(40)]}
    calls = []

    def fetch(url):
        calls.append(url)
        if url.endswith("/actions/runs?per_page=40"):
            return 200, {"X-RateLimit-Remaining": "59"}, many
        return 200, {"X-RateLimit-Remaining": "50"}, {"jobs": [job(1, "lint", "success", 1)]}
    w = aw.Watcher(tmp_path / "ci", "owner/repo", fetch=fetch, clock=lambda: 1.0, sleep=lambda s: None,
                   say=lambda m: None)
    w.run(None, once=True)
    assert len(calls) == 1 + aw.JOBS_FOR_NEWEST
    assert all(f"/runs/{1000 + i}/jobs" in "".join(calls) for i in range(30, 40))
