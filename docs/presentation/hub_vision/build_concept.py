"""Build the concept file of the new hub (the vision board's screens) into the local nt_qa folder.

Inputs: <data>/project.json (data_gen.py, from repository files), <data>/owner_work.json and <data>/portfolio.json (the
owner's personal aggregates; local only, because the repository is public). Style and chart helpers come from
../strategy_vision/template.html, as for the owner's report pages; the chart kit is docs/hub/viz.js (shared with the board and the hub).

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_vision/build_concept.py D:/Разобрать/nt/nt_qa/hub_vision
"""
import importlib.util
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
SV = HERE.parent / "strategy_vision" / "template.html"


def board_decisions():
    spec = importlib.util.spec_from_file_location("board_content", HERE / "board_content.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    return bc.DECISIONS


def main(base):
    base = Path(base)
    d = base / "data"
    sha = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    data = {"now": date.today().isoformat(), "sha": sha,
            "gh": f"https://github.com/another-worlds/neural_trade/blob/{sha}/",
            "project": json.loads((d / "project.json").read_text(encoding="utf-8")),
            "owner_work": json.loads((d / "owner_work.json").read_text(encoding="utf-8")),
            "portfolio": json.loads((d / "portfolio.json").read_text(encoding="utf-8")),
            # the board's decisions (board_content.py), for the screens that ask one of them
            "board_decisions": board_decisions()}
    sv = SV.read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", sv, re.S).group(1)
    helpers = sv[sv.index('const NS = "http://www.w3.org/2000/svg";'):sv.index("const RENDER = {};")]
    page = (HERE / "concept.html").read_text(encoding="utf-8")
    viz = (HERE.parents[1] / "hub" / "viz.js").read_text(encoding="utf-8")   # the chart kit shared with the board
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__VIZ__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"concept.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = base / "concept.html"
    out.write_text(page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__VIZ__*/", viz)
                   .replace("/*__DATA__*/{}", blob),
                   encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/Разобрать/nt/nt_qa/hub_vision")
