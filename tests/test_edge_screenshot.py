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
import subprocess, sys
child, delay, log = sys.argv[1], sys.argv[2], sys.argv[3]
flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
subprocess.Popen([sys.executable, child] + sys.argv[4:] + [delay, log], creationflags=flags,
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
