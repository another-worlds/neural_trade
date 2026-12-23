"""Render every figure saved in the notebooks to a PNG, so each one can be LOOKED at without Jupyter.

    python scripts/notebooks/render.py                      # every notebook in notebooks/
    python scripts/notebooks/render.py 01 04 --out D:/nb_png

WINDOWS + MICROSOFT EDGE ONLY. Covered: every plotly figure in a cell output, plus the
training-health tiles (an HTML output) of 01 and 04, plus every plotly figure held in a widget's saved state (an `Output` widget that a button callback or a background thread drew into, notebook 06; PNGs `<nb>_w<model id>_<k>.png`, cell column `widget <model id>`). An HTML output is captured at its full height and
cropped to its content (Pillow). PNGs are named <nb>_c<cell>_<k>.png
(k counts the figures in the notebook) and <nb>_c<cell>_health.png. The script
prints a manifest (PNG, notebook, cell, title), and manifest.json next to the PNGs adds each cell's source.

Default output folder: <drive D:>/neural_trade_renders when C: has less than 5 GB free, else
<system temp>/neural_trade_renders. PNGs from an earlier render in that folder are deleted first, so it
holds only the current render.

ONE headless Edge draws the whole render (NT-462 repair): it starts once, with its own --user-data-dir and
--remote-debugging-port=0, loads plotly.js once, and is driven over its DevTools protocol (websocket-client, in
requirements.txt): each figure is drawn into the same page (Plotly.newPlot, awaited) and captured clipped to the
figure; an HTML output becomes the page's body. A browser per figure cost minutes per figure on the loaded machine
of 2026-12-23. The browser runs in a Windows job object that is terminated at the end, and every `edge_profile_*`
folder this script left in the output folder is swept at the end (one still held is reported and removed by the next
render). If the session fails, a new one is tried once; after that, and with --per-figure, each figure goes through
neural_trade.visualization.leaderboard_fig.edge_screenshot: one headless Edge per figure with a fresh profile,
--headless=new, the PNG waited for until its size is stable (NT-427), 3 tries, every process of the call stopped
through its job object (NT-462).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))   # this checkout's package, not the editable install's
from neural_trade.visualization.leaderboard_fig import (  # noqa: E402
    _KillJob, edge_screenshot, remove_leftover_profiles, remove_when_free)
NB_DIR = REPO / "notebooks"
PLOTLY = "application/vnd.plotly.v1+json"
WIDGET_STATE = "application/vnd.jupyter.widget-state+json"
EDGE_CANDIDATES = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                   r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
PAPER = "#121211"   # neural_trade.visualization.theme.PAPER: the page behind an HTML output
TAG = re.compile(r"^\d\d_(c\d+|w[0-9a-f]+)_(\d+|health)\.png$")


def resolve(names, nb_dir: Path = NB_DIR) -> list[Path]:
    """Notebook files from full names, number prefixes or paths; every notebook in nb_dir when empty."""
    every = sorted(nb_dir.glob("*.ipynb"))
    if not names:
        return every
    out = []
    for arg in names:
        if Path(arg).is_file():
            out.append(Path(arg))
            continue
        stem = Path(arg).stem
        hits = [p for p in every if p.stem == stem] or [p for p in every if p.stem.startswith(stem)]
        if len(hits) != 1:
            raise SystemExit(f"unknown or ambiguous notebook {arg!r}; one of: {', '.join(p.stem for p in every)}")
        out.append(hits[0])
    return out


def default_out_dir() -> Path:
    """D:/neural_trade_renders when C: is short of space (< 5 GB free) and D: exists; else the system temp dir."""
    try:
        c_free = shutil.disk_usage("C:\\").free
    except OSError:
        c_free = None
    if c_free is not None and c_free < 5e9 and Path("D:\\").exists():
        return Path("D:\\") / "neural_trade_renders"
    return Path(tempfile.gettempdir()) / "neural_trade_renders"


def find_edge() -> str | None:
    found = shutil.which("msedge") or shutil.which("msedge.exe")
    return found or next((p for p in EDGE_CANDIDATES if Path(p).is_file()), None)


def crop_background(png: Path, margin: int = 16) -> None:
    """Cut the empty page below the content: an HTML output has no known height, so it is screenshotted in a
    tall window. Needs Pillow (installed with matplotlib); without it the PNG keeps the empty part."""
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return
    with Image.open(png) as img:
        rgb = img.convert("RGB")
    box = ImageChops.difference(rgb, Image.new("RGB", rgb.size, PAPER)).getbbox()
    if box and box[3] + margin < rgb.height:
        rgb.crop((0, 0, rgb.width, box[3] + margin)).save(png)


def shot(edge: str, content, png: Path, *, width: int = 1500, height: int | None = None, tries: int = 3) -> bool:
    """Screenshot a plotly figure (or an HTML string) to ``png`` with headless Edge. True when the PNG exists."""
    html_path = png.with_suffix(".html")
    is_html = isinstance(content, str)
    if is_html:
        html_path.write_text(f"<html><body style='margin:0;background:{PAPER}'>{content}</body></html>",
                             encoding="utf-8")
        height = height or 4000   # cropped to the content afterwards
    else:
        content.write_html(str(html_path), include_plotlyjs=True, full_html=True,
                           default_width=f"{width}px", config={"displayModeBar": False})
        height = height or int(content.layout.height or 600) + 20
    try:
        # NT-427: the launcher returns before the browser writes the PNG; edge_screenshot waits for the file
        # (bounded, size stable) and deletes the profile only once the browser has released it
        if edge_screenshot(edge, html_path, png, width=width + 20, height=height, tries=tries):
            if is_html:
                crop_background(png)
            return True
        return False
    finally:
        remove_when_free(html_path)


FIGURE_JS = """async (spec) => {
    const f = spec.fig;
    if (window.Plotly) { for (const old of document.querySelectorAll('.js-plotly-plot')) Plotly.purge(old); }
    document.body.innerHTML = "<div id='g'></div>";
    const g = document.getElementById('g');
    g.style.width = spec.w + 'px';
    g.style.height = spec.h + 'px';
    await Plotly.newPlot(g, f.data || [], f.layout || {}, Object.assign({}, f.config || {}, {displayModeBar: false}));
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    return [g.offsetWidth, g.offsetHeight];
}"""
HTML_JS = """(html) => {
    document.body.innerHTML = html;
    return [document.documentElement.scrollWidth, document.documentElement.scrollHeight];
}"""


class EdgeSession:
    """ONE headless Edge for a whole render, driven over its DevTools protocol (NT-462 repair).

    A browser per figure cost seconds when the machine was quiet and minutes when it was loaded (a launch, a profile,
    plotly.js parsed again, and a browser tree that tears down slowly). Here the browser starts once with plotly.js
    loaded; each figure is drawn into the same page (``Plotly.newPlot``, awaited) and captured with
    ``Page.captureScreenshot`` clipped to the figure; an HTML output is set as the page's body and captured whole.
    Needs ``websocket-client`` (in requirements.txt; a dependency of Jupyter); :meth:`start` raises when it or the
    browser is missing, and the render falls back to one browser per figure (:func:`shot`). The browser runs in a
    Windows job object, which :meth:`close` terminates, and its profile folder is created in ``workdir``."""

    def __init__(self, edge: str, workdir: Path, *, start_s: float = 90.0, call_s: float = 180.0):
        # absolute: the browser has a working directory of its own, and with a relative profile folder it writes
        # its DevTools port where nobody looks (NT-462)
        self.edge, self.workdir = edge, Path(os.path.abspath(workdir))
        self.start_s, self.call_s = start_s, call_s
        self.proc = self.job = self.ws = self.profile = None
        self._id = 0

    # ------------------------------------------------------------------ the browser
    def start(self) -> "EdgeSession":
        import websocket   # websocket-client; ImportError -> the caller falls back to one browser per figure

        self.profile = Path(tempfile.mkdtemp(prefix="edge_profile_", dir=self.workdir))
        self.job = _KillJob.create()
        self.proc = subprocess.Popen(
            [self.edge, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
             "--no-default-browser-check", "--disable-extensions", f"--user-data-dir={self.profile}",
             "--remote-debugging-port=0", "about:blank"],   # no origin is allowed in: ours sends none
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=_KillJob.CREATE_SUSPENDED if self.job is not None else 0)
        if self.job is not None and not self.job.adopt_and_resume(self.proc):
            self.job.terminate()
            self.job = None
        port_file, t0 = self.profile / "DevToolsActivePort", time.monotonic()
        while not (port_file.is_file() and port_file.read_text(errors="replace").strip()):
            if time.monotonic() - t0 > self.start_s:
                raise TimeoutError(f"Edge wrote no DevToolsActivePort in {self.start_s:.0f} s")
            time.sleep(0.1)
        port = int(port_file.read_text(errors="replace").split()[0])
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 127.0.0.1, never a proxy
        pages = []
        while not pages:
            with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=self.call_s) as r:
                pages = [t for t in json.loads(r.read()) if t.get("type") == "page"]
            if not pages:
                if time.monotonic() - t0 > self.start_s:
                    raise TimeoutError("Edge shows no page to draw in")
                time.sleep(0.2)
        self.ws = websocket.create_connection(pages[0]["webSocketDebuggerUrl"], timeout=self.call_s,
                                              suppress_origin=True)
        import plotly

        base = self.profile / "plotly_page.html"
        base.write_text(f"<html><body style='margin:0;background:{PAPER}'><script>"
                        + (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")
                        + "</script></body></html>", encoding="utf-8")
        self.call("Page.navigate", {"url": base.resolve().as_uri()})
        while True:
            try:
                if self.evaluate("typeof Plotly") == "object":
                    break
            except RuntimeError:          # the page is still being replaced
                pass
            if time.monotonic() - t0 > self.start_s:
                raise TimeoutError("plotly.js did not load in the render page")
            time.sleep(0.1)
        return self

    def close(self) -> None:
        """Close the browser and remove its profile; never raises."""
        try:
            if self.ws is not None:
                try:
                    self.ws.settimeout(5)
                    self.call("Browser.close")
                except Exception:
                    pass
                self.ws.close()
        except Exception:
            pass
        finally:
            self.ws = None
            if self.job is not None:
                self.job.terminate()
                self.job = None
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()
            if self.profile is not None:
                remove_when_free(self.profile, wait_s=10.0)   # a held folder is left to the sweep at the end

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ the protocol
    def call(self, method: str, params: dict | None = None) -> dict:
        """Send one DevTools command and return its result (events in between are skipped)."""
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def evaluate(self, expression: str):
        res = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True,
                                              "returnByValue": True})
        if "exceptionDetails" in res:
            raise RuntimeError(f"page script failed: {res['exceptionDetails'].get('text')} "
                               f"{(res['exceptionDetails'].get('exception') or {}).get('description', '')[:300]}")
        return (res.get("result") or {}).get("value")

    def _capture(self, png: Path, width: int, height: int) -> None:
        self.call("Emulation.setDeviceMetricsOverride", {"width": int(width), "height": int(height),
                                                         "deviceScaleFactor": 1, "mobile": False})
        shot = self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True,
                                                   "clip": {"x": 0, "y": 0, "width": int(width),
                                                            "height": int(height), "scale": 1}})
        png.write_bytes(base64.b64decode(shot["data"]))

    # ------------------------------------------------------------------ the pictures
    def figure(self, fig, png: Path, *, width: int) -> bool:
        """Draw a plotly figure at ``width`` (its layout's height, else 600) and write it to ``png``."""
        height = int(fig.layout.height or 600)
        self.call("Emulation.setDeviceMetricsOverride", {"width": width + 20, "height": height + 20,
                                                         "deviceScaleFactor": 1, "mobile": False})
        w, h = self.evaluate(f"({FIGURE_JS})({{fig: {fig.to_json()}, w: {int(width)}, h: {height}}})")
        self._capture(png, w, h)
        return png.is_file() and png.stat().st_size > 0

    def html(self, html: str, png: Path, *, width: int) -> bool:
        """Set an HTML output as the page and write all of it to ``png``, cropped to its content."""
        self.call("Emulation.setDeviceMetricsOverride", {"width": width + 20, "height": 900,
                                                         "deviceScaleFactor": 1, "mobile": False})
        w, h = self.evaluate(f"({HTML_JS})({json.dumps(html)})")
        self._capture(png, max(int(w), width + 20), min(int(h), 16000))
        crop_background(png)
        return png.is_file() and png.stat().st_size > 0


class Renderer:
    """Every picture of one render through one :class:`EdgeSession`; a picture the session fails is retried in a new
    session once, and after two failed sessions the rest go through one browser per picture (:func:`shot`)."""

    def __init__(self, edge: str, workdir: Path, *, one_browser: bool = True):
        self.edge, self.workdir = edge, Path(workdir)
        self.session, self.failures = None, 0 if one_browser else 2

    def draw(self, content, png: Path, *, width: int) -> bool:
        while self.failures < 2:
            try:
                if self.session is None:
                    self.session = EdgeSession(self.edge, self.workdir)   # assigned first: close() reaches it
                    self.session.start()
                if isinstance(content, str):
                    return self.session.html(content, png, width=width)
                return self.session.figure(content, png, width=width)
            except Exception as exc:  # the browser, the protocol or a missing websocket-client
                self.failures += 1
                print(f"one-browser render failed for {png.name} ({type(exc).__name__}: {exc}); "
                      + ("restarting the browser" if self.failures < 2 else "one browser per figure from now on"),
                      file=sys.stderr)
                self.close()
        return shot(self.edge, content, png, width=width)

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="notebooks (full name, number prefix or path); default: all")
    ap.add_argument("--out", default=None, help="output folder (default: see above)")
    ap.add_argument("--width", type=int, default=1500, help="page width in px (default 1500)")
    ap.add_argument("--per-figure", action="store_true",
                    help="one headless Edge per figure (the old way) instead of one browser for the whole render")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    edge = find_edge() if os.name == "nt" else None
    if edge is None:
        print("render.py needs Windows and Microsoft Edge (msedge.exe); none found. "
              "Look at the figures in Jupyter instead.")
        return 2
    out_dir = Path(os.path.abspath(args.out)) if args.out else default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():   # only this script's own files
        if TAG.match(old.name) or old.name == "manifest.json":
            old.unlink()
    remove_leftover_profiles(out_dir, wait_s=0.5)   # profiles an earlier render's browser still held then

    manifest, failed = [], []
    renderer = Renderer(edge, out_dir, one_browser=not args.per_figure)
    try:
        _render_all(args, renderer, manifest, failed)
    finally:
        renderer.close()
        left = remove_leftover_profiles(out_dir)   # profiles a terminated browser still held (NT-462)
        if left:
            print(f"{left} browser profile folder(s) still held in {out_dir}; the next render removes them")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for m in manifest:
        print(f"{m['png']}  | {m['notebook']} cell {m['cell']} | {m['title'][:90]}")
    for m in failed:
        print(f"FAILED {m['png']}  | {m['notebook']} cell {m['cell']} | {m['title'][:90]}")
    print(f"{len(manifest)} rendered to {out_dir}" + (f", {len(failed)} FAILED" if failed else "")
          + ". Look at every one (open the PNG) before committing.")
    return 1 if failed else 0


def _render_all(args, renderer: Renderer, manifest: list, failed: list) -> None:
    """Draw every figure saved in the chosen notebooks; each lands in ``manifest`` (written) or ``failed``."""
    import plotly.graph_objects as go

    out_dir = renderer.workdir
    for path in resolve(args.names):
        nb = json.loads(path.read_text(encoding="utf-8"))
        prefix, k = path.stem[:2], 0
        for i, cell in enumerate(nb["cells"]):
            source = "".join(cell.get("source", ""))[:400]
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                html = "".join(data.get("text/html", ""))
                if PLOTLY in data:
                    fig = go.Figure(data[PLOTLY])
                    title = re.sub(r"<[^>]+>", " ", fig.layout.title.text or "").split("  ")[0].strip()
                    png = out_dir / f"{prefix}_c{i}_{k}.png"
                    k += 1
                    ok = renderer.draw(fig, png, width=int(fig.layout.width or args.width))
                elif "Training health" in html:
                    title = "Training health tiles and the served epoch's numbers (HTML)"
                    png = out_dir / f"{prefix}_c{i}_health.png"
                    ok = renderer.draw(html, png, width=args.width)
                else:
                    continue
                (manifest if ok else failed).append({"png": str(png), "notebook": path.stem, "cell": i,
                                                     "title": title[:200], "source": source})
        # figures a button callback or a background thread drew into an Output widget (notebook 06): they are
        # in the saved widget state, not in any cell's outputs
        state = ((nb.get("metadata") or {}).get("widgets") or {}).get(WIDGET_STATE) or {}
        for model_id, model in (state.get("state") or {}).items():
            for output in (model.get("state") or {}).get("outputs") or ():
                data = output.get("data", {})
                if PLOTLY not in data:
                    continue
                fig = go.Figure(data[PLOTLY])
                title = re.sub(r"<[^>]+>", " ", fig.layout.title.text or "").split("  ")[0].strip()
                png = out_dir / f"{prefix}_w{model_id[:8]}_{k}.png"
                k += 1
                ok = renderer.draw(fig, png, width=int(fig.layout.width or args.width))
                (manifest if ok else failed).append({"png": str(png), "notebook": path.stem, "cell": f"widget {model_id[:8]}",
                                                     "title": title[:200], "source": ""})

if __name__ == "__main__":
    sys.exit(main())
