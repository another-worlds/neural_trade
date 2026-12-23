"""Render every figure saved in the notebooks to a PNG, so each one can be LOOKED at without Jupyter.

    python scripts/notebooks/render.py                      # every notebook in notebooks/
    python scripts/notebooks/render.py 01 04 --out D:/nb_png

WINDOWS + MICROSOFT EDGE ONLY. Each figure is written to a standalone HTML file, and headless Edge
(msedge.exe --screenshot) takes the screenshot. Covered: every plotly figure in a cell output, plus the
training-health tiles (an HTML output) of 01 and 04, plus every plotly figure held in a widget's saved state (an `Output` widget that a button callback or a background thread drew into, notebook 06; PNGs `<nb>_w<model id>_<k>.png`, cell column `widget <model id>`). An HTML output has no known height, so it is
screenshotted in a 4000 px window and cropped to its content (Pillow). PNGs are named <nb>_c<cell>_<k>.png
(k counts the figures in the notebook) and <nb>_c<cell>_health.png. The script
prints a manifest (PNG, notebook, cell, title), and manifest.json next to the PNGs adds each cell's source.

Default output folder: <drive D:>/neural_trade_renders when C: has less than 5 GB free, else
<system temp>/neural_trade_renders. PNGs from an earlier render in that folder are deleted first, so it
holds only the current render.

Headless Edge needs the following, and this script does all of it. Each call gets a fresh --user-data-dir,
otherwise a running Edge takes the call over and writes no screenshot. It uses --headless=new. The PNG is
waited for after each call: the msedge.exe launcher returns before the headless browser writes it, so
the PNG counts only once its size is stable, up to 30 s per try (NT-427; the shared helper
neural_trade.visualization.leaderboard_fig.edge_screenshot). The call is retried (3 tries). The HTML (about
4 MB, plotly.js inlined) and the profile folder are deleted once the browser has released them. The browser
outlives the launcher, so after each call every process of that call is stopped (a Windows job object around the
launcher, or a stop by the call's unique profile folder; NT-462): a render of 100 figures leaves no Edge behind,
and no other Edge window is touched.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))   # this checkout's package, not the editable install's
from neural_trade.visualization.leaderboard_fig import edge_screenshot, remove_when_free  # noqa: E402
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="notebooks (full name, number prefix or path); default: all")
    ap.add_argument("--out", default=None, help="output folder (default: see above)")
    ap.add_argument("--width", type=int, default=1500, help="page width in px (default 1500)")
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
    import plotly.graph_objects as go

    out_dir = Path(args.out) if args.out else default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():   # only this script's own files
        if TAG.match(old.name) or old.name == "manifest.json":
            old.unlink()

    manifest, failed = [], []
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
                    ok = shot(edge, fig, png, width=int(fig.layout.width or args.width))
                elif "Training health" in html:
                    title = "Training health tiles and the served epoch's numbers (HTML)"
                    png = out_dir / f"{prefix}_c{i}_health.png"
                    ok = shot(edge, html, png, width=args.width)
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
                ok = shot(edge, fig, png, width=int(fig.layout.width or args.width))
                (manifest if ok else failed).append({"png": str(png), "notebook": path.stem, "cell": f"widget {model_id[:8]}",
                                                     "title": title[:200], "source": ""})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for m in manifest:
        print(f"{m['png']}  | {m['notebook']} cell {m['cell']} | {m['title'][:90]}")
    for m in failed:
        print(f"FAILED {m['png']}  | {m['notebook']} cell {m['cell']} | {m['title'][:90]}")
    print(f"{len(manifest)} rendered to {out_dir}" + (f", {len(failed)} FAILED" if failed else "")
          + ". Look at every one (open the PNG) before committing.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
