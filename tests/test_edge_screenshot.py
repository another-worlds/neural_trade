"""NT-427: a headless-Edge screenshot waits for the browser's PNG after the launcher has returned.

On the owner's machine ``msedge.exe`` (the launcher) returns within about 0.05 s and a separate browser process writes
the PNG about 1-2 s later; ``write_png`` used to look right after the call, find nothing, return False and delete the
HTML under the running browser. The stub browser here does the same: the launcher spawns a detached child and exits at
once; the child reads the HTML, writes the PNG in two chunks after a delay, and records what it saw. No real browser
runs, so these tests pass on Linux CI too."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from neural_trade.visualization import leaderboard_fig as lf

CHILD = r'''
import json, sys, time
from pathlib import Path
from urllib.parse import unquote, urlparse
args, delay, log = sys.argv[1:-2], float(sys.argv[-2]), Path(sys.argv[-1])
png = Path(next(a.split("=", 1)[1] for a in args if a.startswith("--screenshot=")))
profile = Path(next(a.split("=", 1)[1] for a in args if a.startswith("--user-data-dir=")))
url = args[-1]
html = Path(unquote(urlparse(url).path.lstrip("/") if sys.platform == "win32" else urlparse(url).path))
time.sleep(delay)
seen = {"html_exists": html.is_file(), "profile_exists": profile.is_dir(), "window": [a for a in args if a.startswith("--window-size=")]}
if delay >= 0 and seen["html_exists"]:
    with open(png, "wb") as f:          # written in two parts, so a reader must wait for a stable size
        f.write(b"\x89PNG\r\n\x1a\n")
        f.flush()
        time.sleep(0.3)
        f.write(b"\0" * 4096)
log.write_text(json.dumps(seen))
'''

LAUNCHER = r'''
import os, subprocess, sys
child, delay, log = sys.argv[1], sys.argv[2], sys.argv[3]
flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
elsewhere = os.path.join(os.path.dirname(child), "elsewhere")   # Edge's browser does not run in the caller's folder
os.makedirs(elsewhere, exist_ok=True)
subprocess.Popen([sys.executable, child] + sys.argv[4:] + [delay, log], creationflags=flags, cwd=elsewhere,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 close_fds=True)
'''


def _stub_edge(tmp_path, delay: float):
    """A launcher command that returns at once and leaves a child to write the PNG ``delay`` s later (never when
    ``delay`` is negative)."""
    child = tmp_path / "stub_browser.py"
    child.write_text(CHILD, encoding="utf-8")
    launcher = tmp_path / "stub_launcher.py"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    log = tmp_path / "browser_saw.json"
    return [sys.executable, str(launcher), str(child), str(delay), str(log)], log


def _wait_for(path: Path, s: float = 10.0) -> None:
    t0 = time.monotonic()
    while not path.is_file() and time.monotonic() - t0 < s:
        time.sleep(0.05)


def _fig():
    import plotly.graph_objects as go

    return go.Figure(go.Scatter(x=[0, 1], y=[1, 0]), layout=dict(width=400, height=300))


def test_the_stub_launcher_returns_before_the_png_exists(tmp_path):
    """The stub reproduces the defect: right after the launcher returns there is no file yet."""
    cmd, log = _stub_edge(tmp_path, 1.0)
    html = tmp_path / "page.html"
    html.write_text("<html></html>")
    png = tmp_path / "out.png"
    subprocess.run(cmd + [f"--screenshot={png}", f"--user-data-dir={tmp_path}", html.resolve().as_uri()], timeout=30)
    assert not png.exists()
    _wait_for(log)


def test_write_png_waits_for_a_browser_that_writes_after_the_launcher_returned(tmp_path):
    cmd, log = _stub_edge(tmp_path, 1.0)
    png = tmp_path / "board.png"
    t0 = time.monotonic()
    assert lf.write_png(_fig(), png, edge=cmd, wait_s=20) is True
    took = time.monotonic() - t0
    assert png.is_file() and png.stat().st_size == 8 + 4096          # the whole file, not the first chunk
    assert took >= 1.0 + lf.SCREENSHOT_STABLE_S
    _wait_for(log)
    seen = json.loads(log.read_text())
    # the browser still had its HTML and its profile when it wrote the PNG (the old code deleted both under it)
    assert seen["html_exists"] is True and seen["profile_exists"] is True
    assert seen["window"] == ["--window-size=420,320"]
    # and the temporary files are gone afterwards
    assert not png.with_suffix(".png.html").exists()
    assert not list(tmp_path.glob("edge_profile_*"))


def test_a_relative_png_is_written_where_the_caller_asked(tmp_path, monkeypatch):
    """QA of NT-462: the browser does not run in the caller's folder, so a relative path was looked up elsewhere."""
    cmd, _ = _stub_edge(tmp_path, 0.0)
    (tmp_path / "page.html").write_text("<html></html>")
    monkeypatch.chdir(tmp_path)
    assert lf.edge_screenshot(cmd, "page.html", "board.png", width=100, height=100, tries=1, wait_s=20) is True
    assert (tmp_path / "board.png").stat().st_size == 8 + 4096
    assert not list(tmp_path.glob("edge_profile_*"))


def test_write_png_gives_up_within_its_bound_when_no_png_appears(tmp_path):
    cmd, _ = _stub_edge(tmp_path, -1.0)
    png = tmp_path / "board.png"
    t0 = time.monotonic()
    assert lf.write_png(_fig(), png, edge=cmd, wait_s=0.5, tries=2) is False
    assert time.monotonic() - t0 < 2 * (0.5 + 5.0) + lf.CLEANUP_WAIT_S
    assert not png.exists() and not png.with_suffix(".png.html").exists()
    assert not list(tmp_path.glob("edge_profile_*"))


def test_edge_screenshot_retries_and_a_missing_browser_is_false(tmp_path):
    html = tmp_path / "page.html"
    html.write_text("<html></html>")
    assert lf.edge_screenshot([str(tmp_path / "no_such_browser.exe")], html, tmp_path / "x.png", width=100,
                              height=100, tries=2, wait_s=0.2) is False


def test_wait_for_file_needs_a_stable_nonzero_size(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"")
    assert lf.wait_for_file(p, wait_s=0.4, stable_s=0.1) is False        # empty never counts
    p.write_bytes(b"x" * 10)
    assert lf.wait_for_file(p, wait_s=2.0, stable_s=0.2) is True


def test_remove_when_free_deletes_files_and_folders(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "f").write_text("x")
    f = tmp_path / "f.html"
    f.write_text("x")
    assert lf.remove_when_free(d, wait_s=1) and lf.remove_when_free(f, wait_s=1) and not d.exists() and not f.exists()
    assert lf.remove_when_free(tmp_path / "never_existed", wait_s=0)


@pytest.mark.parametrize("is_html", [False, True])
def test_render_shot_uses_the_same_wait(tmp_path, monkeypatch, is_html):
    """scripts/notebooks/render.py's shot() goes through edge_screenshot, so it waits as write_png does."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "notebooks"))
    try:
        import render
    finally:
        sys.path.pop(0)
    cmd, log = _stub_edge(tmp_path, 0.8)
    png = tmp_path / "01_c3_0.png"
    content = "<div>tiles</div>" if is_html else _fig()
    if is_html:
        monkeypatch.setattr(render, "crop_background", lambda p: None)   # the stub's bytes are no image
    assert render.shot(cmd, content, png, width=400) is True
    assert png.stat().st_size == 8 + 4096 and not png.with_suffix(".html").exists()
    _wait_for(log)
    assert json.loads(log.read_text())["html_exists"] is True


# --------------------------------------------------------------------------- NT-462: no browser outlives the call
LINGER = r'''
import os, subprocess, sys, time
from pathlib import Path
args, delay, beat = sys.argv[1:-2], float(sys.argv[-2]), Path(sys.argv[-1])
with open(str(beat) + ".pids", "a") as f:   # so that the test can stop it even when the code under test did not
    f.write(f"{os.getpid()}\n")
png = next((a.split("=", 1)[1] for a in args if a.startswith("--screenshot=")), None)
if png and delay >= 0:                  # the browser: start a renderer-like child with the same profile, write the PNG
    profile = next(a for a in args if a.startswith("--user-data-dir="))
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, __file__, profile, "-1", str(beat) + ".child"], creationflags=flags,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    time.sleep(delay)
    Path(png).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 4096)
while True:                             # and then never exits by itself, as Edge did on the loaded machine
    with open(beat, "a") as f:
        f.write(".")
    time.sleep(0.05)
'''


def _lingering_edge(tmp_path, delay: float, name="b"):
    """A launcher that returns at once and leaves a browser (and its child) running with the call's profile."""
    child = tmp_path / f"linger_{name}.py"
    child.write_text(LINGER, encoding="utf-8")
    launcher = tmp_path / "stub_launcher.py"
    launcher.write_text(LAUNCHER, encoding="utf-8")
    beat = tmp_path / f"beat_{name}"
    return [sys.executable, str(launcher), str(child), str(delay), str(beat)], beat


@pytest.fixture(autouse=True)
def _no_stub_left_behind(tmp_path):
    """Whatever happens in a test, every lingering stub it started is stopped afterwards (by the ids they wrote)."""
    yield
    for record in tmp_path.glob("*.pids"):
        for line in record.read_text().split():
            lf._kill(int(line))


def _alive(beat: Path, wait: float = 0.6) -> bool:
    """A heartbeat file that still grows (the process writes to it every 0.05 s)."""
    size = beat.stat().st_size if beat.exists() else -1
    time.sleep(wait)
    return (beat.stat().st_size if beat.exists() else -1) != size


@pytest.fixture
def other_browser(tmp_path):
    """A process with ANOTHER profile folder (another call's browser, or the user's Edge): must survive."""
    script = tmp_path / "other.py"
    script.write_text(LINGER, encoding="utf-8")
    beat = tmp_path / "beat_other"
    proc = subprocess.Popen([sys.executable, str(script), f"--user-data-dir={tmp_path / 'edge_profile_other'}",
                             "-1", str(beat)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_for(beat)
    yield beat
    proc.kill()
    proc.wait()


def _html(tmp_path):
    html = tmp_path / "page.html"
    html.write_text("<html></html>")
    return html


def _settle(beat):
    """Give the child heartbeat a moment to exist, so its absence later means it was stopped, not never started."""
    _wait_for(Path(str(beat) + ".child"), 5.0)


@pytest.fixture(params=["job", "profile_scan"])
def stop_by(request, monkeypatch):
    """Both ways a call stops its browser: the Windows job object (elsewhere create() is None anyway) and the
    scan by profile folder that every other system, and a failed job, uses."""
    if request.param == "profile_scan":
        monkeypatch.setattr(lf._KillJob, "create", classmethod(lambda cls: None))
    return request.param


def test_a_browser_that_keeps_running_after_its_picture_is_stopped(tmp_path, other_browser, stop_by):
    cmd, beat = _lingering_edge(tmp_path, 1.0)
    png = tmp_path / "out.png"
    assert lf.edge_screenshot(cmd, _html(tmp_path), png, width=100, height=100, tries=1, wait_s=20, stable_s=0.3)
    assert png.is_file()
    assert Path(str(beat) + ".child").exists(), "the stub's child did start"
    assert not _alive(beat) and not _alive(Path(str(beat) + ".child"))
    assert not [p for p in tmp_path.glob("edge_profile_*") if p.is_dir()]          # the profile folder is gone
    assert _alive(other_browser), "a process with another profile was stopped"


def test_a_browser_that_writes_nothing_is_stopped_when_the_wait_runs_out(tmp_path, other_browser, stop_by):
    cmd, beat = _lingering_edge(tmp_path, -1.0)
    assert lf.edge_screenshot(cmd, _html(tmp_path), tmp_path / "out.png", width=100, height=100, tries=1,
                              wait_s=1.0) is False
    assert beat.exists() and not _alive(beat)
    assert not [p for p in tmp_path.glob("edge_profile_*") if p.is_dir()]
    assert _alive(other_browser)


def test_an_interrupted_call_still_stops_its_browser(tmp_path, monkeypatch, other_browser, stop_by):
    cmd, beat = _lingering_edge(tmp_path, 0.2)

    def interrupted(path, **kw):
        _wait_for(Path(path), 10.0)                             # the browser runs and wrote its picture
        _settle(beat)
        raise KeyboardInterrupt

    monkeypatch.setattr(lf, "wait_for_file", interrupted)
    with pytest.raises(KeyboardInterrupt):
        lf.edge_screenshot(cmd, _html(tmp_path), tmp_path / "out.png", width=100, height=100, tries=1)
    assert not _alive(beat) and not _alive(Path(str(beat) + ".child"))
    assert not [p for p in tmp_path.glob("edge_profile_*") if p.is_dir()]
    assert _alive(other_browser)


def test_concurrent_calls_stop_only_their_own_browsers(tmp_path, stop_by):
    import threading

    slow_cmd, slow_beat = _lingering_edge(tmp_path, 2.5, name="slow")
    fast_cmd, fast_beat = _lingering_edge(tmp_path, 0.2, name="fast")
    results = {}

    def call(name, cmd):
        results[name] = lf.edge_screenshot(cmd, _html(tmp_path), tmp_path / f"{name}.png", width=100, height=100,
                                           tries=1, wait_s=20, stable_s=0.3)

    slow = threading.Thread(target=call, args=("slow", slow_cmd))
    slow.start()
    time.sleep(0.5)
    call("fast", fast_cmd)                       # finishes (and cleans up) while the slow browser still works
    assert results["fast"] is True and slow.is_alive()
    slow.join(60)
    assert results["slow"] is True, "the fast call's cleanup stopped the slow call's browser"
    assert not _alive(slow_beat) and not _alive(fast_beat)
    assert not [p for p in tmp_path.glob("edge_profile_*") if p.is_dir()]


def test_processes_are_found_without_psutil(tmp_path, monkeypatch, other_browser):
    """psutil is not needed (not in the CI requirements): the listing finds the stub browser without it."""
    monkeypatch.setitem(sys.modules, "psutil", None)            # import psutil now raises ImportError
    assert lf.processes_holding("edge_profile_other"), "the fallback did not see the stub browser"
    assert lf.processes_holding("edge_profile_no_such_folder_0f3a") == []


def test_a_listing_slower_than_the_wait_still_stops_what_it_found(tmp_path, monkeypatch):
    """NT-462 repair: one listing took over 10 s on the loaded machine, and the old loop gave up before its first stop.
    Every process a listing finds is stopped at least once; the deadline only limits the retries."""
    profile = tmp_path / "edge_profile_slow"
    script = tmp_path / "linger_slow.py"
    script.write_text(LINGER, encoding="utf-8")
    beat = tmp_path / "beat_slow"
    proc = subprocess.Popen([sys.executable, str(script), f"--user-data-dir={profile}", "-1", str(beat)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_for(beat)
    real = lf.processes_holding

    def slow(token, **kw):
        time.sleep(1.0)                                  # longer than the whole wait below
        return real(token, **kw)

    monkeypatch.setattr(lf, "processes_holding", slow)
    t0 = time.monotonic()
    assert lf.stop_profile_processes(profile, wait_s=0.5) is True
    assert proc.wait(timeout=10) is not None and not _alive(beat)
    assert time.monotonic() - t0 < 300                   # no endless listing (one listing took up to a minute here)


def test_a_process_that_will_not_stop_is_reported_by_its_id(tmp_path, monkeypatch):
    """After the stops, the found ids are judged one by one: a process that survives makes the call False."""
    monkeypatch.setattr(lf, "processes_holding", lambda token, **kw: [4242])
    monkeypatch.setattr(lf, "_kill", lambda pid: None)
    monkeypatch.setattr(lf, "_start_mark", lambda pid: 7)
    assert lf.stop_profile_processes(tmp_path / "edge_profile_x", wait_s=0.3, poll_s=0.05) is False


def test_a_reused_id_is_not_taken_for_the_stopped_process(tmp_path, monkeypatch):
    marks = iter([1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2])  # the id now belongs to a process that started later
    calls = []
    monkeypatch.setattr(lf, "processes_holding", lambda token, **kw: [] if calls else [4242])
    monkeypatch.setattr(lf, "_kill", calls.append)
    monkeypatch.setattr(lf, "_start_mark", lambda pid: next(marks))
    assert lf.stop_profile_processes(tmp_path / "edge_profile_y", wait_s=0.3, poll_s=0.05) is True
    assert calls == [4242]


# --------------------------------------------------------------------------- NT-462 repair 3: no listing with a job
@pytest.mark.skipif(sys.platform != "win32", reason="the job object exists on Windows only")
def test_a_call_whose_browser_is_in_a_job_lists_no_process(tmp_path, monkeypatch, other_browser):
    """The job holds the whole tree, so stopping it needs no listing (QA: one listing of 799 processes took 162-250 s
    on the loaded machine, on every try)."""
    listings = []                       # recorded, not raised: the cleanup swallows a failing listing

    def no_listing(*a, **kw):
        listings.append(a)
        return []

    monkeypatch.setattr(lf, "processes_holding", no_listing)
    monkeypatch.setattr(lf, "_command_lines", no_listing)
    cmd, beat = _lingering_edge(tmp_path, 0.3)
    assert lf.edge_screenshot(cmd, _html(tmp_path), tmp_path / "out.png", width=100, height=100, tries=1,
                              wait_s=20, stable_s=0.3)
    _settle(beat)
    assert not _alive(beat) and not _alive(Path(str(beat) + ".child"))
    assert not [p for p in tmp_path.glob("edge_profile_*") if p.is_dir()]
    assert _alive(other_browser)
    assert listings == [], "a process listing ran although the job held the browser"


@pytest.mark.skipif(sys.platform != "win32", reason="image names filter the listing on Windows only")
def test_the_windows_listing_reads_only_the_named_images_and_is_quick(tmp_path, other_browser):
    t0 = time.monotonic()
    assert lf.processes_holding("edge_profile_other", names={Path(sys.executable).name.upper()})
    assert time.monotonic() - t0 < 30, "one snapshot and a few command lines, not every process's"
    assert lf.processes_holding("edge_profile_other", names={"no_such_image.exe"}) == []


def test_leftover_profile_folders_are_swept_and_nothing_else(tmp_path):
    for name in ("edge_profile_a1", "edge_profile_b2"):
        (tmp_path / name / "Default").mkdir(parents=True)
        (tmp_path / name / "Default" / "Cookies").write_bytes(b"x")
    (tmp_path / "keep_me").mkdir()
    (tmp_path / "edge_profile_file.txt").write_text("a file, not a profile")
    assert lf.remove_leftover_profiles(tmp_path, wait_s=1.0) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["edge_profile_file.txt", "keep_me"]


# --------------------------------------------------------------------------- render.py: one browser for a render
def _render_module():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "notebooks"))
    try:
        import render
    finally:
        sys.path.pop(0)
    return render


def test_the_renderer_falls_back_to_one_browser_per_figure_after_two_failed_sessions(tmp_path, monkeypatch):
    render = _render_module()
    starts, closes, shots = [], [], []

    def failing_start(self):
        starts.append(self)
        raise ConnectionError("no DevTools")

    monkeypatch.setattr(render.EdgeSession, "start", failing_start)
    monkeypatch.setattr(render.EdgeSession, "close", lambda self: closes.append(self))
    monkeypatch.setattr(render, "shot", lambda edge, content, png, **kw: shots.append(png.name) or True)
    r = render.Renderer("msedge.exe", tmp_path)
    assert r.draw(_fig(), tmp_path / "a.png", width=400) is True
    assert r.draw(_fig(), tmp_path / "b.png", width=400) is True
    assert len(starts) == 2 and closes == starts, "every session that failed to start was closed"
    assert shots == ["a.png", "b.png"]
    r.close()


def test_a_relative_output_folder_gives_the_browser_an_absolute_profile(tmp_path, monkeypatch):
    """QA of NT-462: with ``--out out`` the browser wrote its DevTools port elsewhere, and no figure was drawn."""
    render = _render_module()
    monkeypatch.setitem(sys.modules, "websocket", types.ModuleType("websocket"))   # not needed before the launch
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shots").mkdir()
    launched = []

    def popen(argv, **kw):
        launched.append(argv)
        raise InterruptedError("the launch is all this test needs")

    monkeypatch.setattr(render.subprocess, "Popen", popen)
    session = render.EdgeSession("msedge.exe", Path("shots"))
    with pytest.raises(InterruptedError):
        session.start()
    session.close()
    folders = [a.split("=", 1)[1] for a in launched[0] if a.startswith("--user-data-dir=")]
    assert [Path(f).parent for f in folders] == [tmp_path / "shots"]
    assert not any(a.startswith("--remote-allow-origins") for a in launched[0]), "no web page may drive the browser"


def test_the_renderer_draws_every_figure_in_one_session(tmp_path, monkeypatch):
    render = _render_module()
    started, drawn = [], []
    monkeypatch.setattr(render.EdgeSession, "start", lambda self: started.append(self) or self)
    monkeypatch.setattr(render.EdgeSession, "close", lambda self: None)
    monkeypatch.setattr(render.EdgeSession, "figure", lambda self, fig, png, width: drawn.append(png.name) or True)
    monkeypatch.setattr(render.EdgeSession, "html", lambda self, html, png, width: drawn.append(png.name) or True)
    monkeypatch.setattr(render, "shot", lambda *a, **kw: pytest.fail("fell back to one browser per figure"))
    r = render.Renderer("msedge.exe", tmp_path)
    for k in range(3):
        assert r.draw(_fig(), tmp_path / f"f{k}.png", width=400)
    assert r.draw("<div>Training health</div>", tmp_path / "h.png", width=400)
    assert len(started) == 1 and drawn == ["f0.png", "f1.png", "f2.png", "h.png"]
    r.close()


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "win32" or lf.find_edge() is None, reason="needs Windows and Microsoft Edge")
def test_one_real_edge_draws_figures_and_html_and_leaves_nothing(tmp_path):
    pytest.importorskip("websocket")
    render = _render_module()
    session = render.EdgeSession(lf.find_edge(), tmp_path)
    try:
        session.start()
        pids = lf.processes_holding(str(session.profile), names={"msedge.exe"})
        assert pids, "the session's browser carries its profile folder"
        fig = _fig()
        fig.update_layout(width=400, height=300, paper_bgcolor="#123456")
        assert session.figure(fig, tmp_path / "f.png", width=400)
        assert session.figure(fig, tmp_path / "g.png", width=400)       # the same page draws a second figure
        assert session.html("<div style='height:500px;background:#fff'>Training health</div>", tmp_path / "h.png",
                            width=400)
    finally:
        session.close()
    from PIL import Image

    with Image.open(tmp_path / "f.png") as img:
        assert img.size == (400, 300) and img.convert("RGB").getpixel((2, 2)) == (0x12, 0x34, 0x56)
    with Image.open(tmp_path / "h.png") as img:
        assert img.size[1] >= 500
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(lf._start_mark(p) is not None for p in pids):
        time.sleep(0.2)
    assert all(lf._start_mark(p) is None for p in pids), "a browser process outlived the session"
    # a terminated browser holds its folder until Windows has torn it down (40 s and more on the loaded machine)
    assert lf.remove_leftover_profiles(tmp_path, wait_s=180) == 0
