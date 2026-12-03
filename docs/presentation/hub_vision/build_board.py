"""Build the hub's G0 vision board (2026-12-03) into the local nt_qa folder as one self-contained HTML file.

Inputs, all read at build time:
- <base>/data/project.json: data_gen.py, from repository files;
- <base>/data/owner_work.json, <base>/data/portfolio.json: the owner's personal aggregates. They stay local, because the
  repository is public;
- <base>/data/standards.json: the standards research, docs/research/2026-12-03-hub-vision;
- <base>/review_round*.json: the newest round of the independent reviewer's grades;
- <base>/data/visual_round5.json, visual_now.json: the text budget of the concept screens (text_budget.py) before the
  owner's critique and now;
- docs/hub/viz.js: the chart kit, shared with the concept and the hub; board.js: the chapters' script;
- <base>/img/{vision,today,phone}/*.png: shots.py; embedded as JPEG data URIs;
- board_content.py: the lead's curated text;
- board.html: the template.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_vision/build_board.py D:/Разобрать/nt/nt_qa/hub_vision
"""
import base64
import importlib.util
import io
import json
import re
import sys
from datetime import date
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CRITIQUE = REPO / "docs/research/2026-12-03-hub-critique/wf_synth.json"


def jpeg_uri(path, quality=80):
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True, progressive=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main(base):
    base = Path(base)
    d = base / "data"
    spec = importlib.util.spec_from_file_location("board_content", HERE / "board_content.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    project = json.loads((d / "project.json").read_text(encoding="utf-8"))
    standards = json.loads((d / "standards.json").read_text(encoding="utf-8"))
    # chip links the standards research did not give: the hub critique's sources
    crit = json.loads(CRITIQUE.read_text(encoding="utf-8"))
    for key, needle in {"Living Documentation": "living documentation", "docs-as-code": "techdocs", "Backstage": "backstage",
                        "Stage-Gate": "stage-gate"}.items():
        if key in standards["links"]:
            continue
        for p in crit["practices"]:
            if needle in (p["name"] + " " + " ".join(p["sources"])).lower() and p["sources"]:
                standards["links"][key] = p["sources"][0].split(" ")[0]
                break
    rounds = sorted(base.glob("review_round*.json"))
    review = json.loads(rounds[-1].read_text(encoding="utf-8")) if rounds else None
    if review is not None:
        review["round"] = int(re.search(r"round(\d+)", rounds[-1].name).group(1))
    history = []
    for f in rounds:
        r = json.loads(f.read_text(encoding="utf-8"))
        vis = [s["avg"] for s in r["screens"] if not s["id"].startswith("today:") and s["id"] in {x["id"] for x in bc.SCREENS}]
        tod = [s["avg"] for s in r["screens"] if s["id"].startswith("today:")]
        history.append({"round": int(re.search(r"round(\d+)", f.name).group(1)), "vision": sum(vis) / len(vis),
                        "today": sum(tod) / len(tod), "at": sum(v >= 4 for v in vis), "n": len(vis)})
    imgs = {}
    for f in sorted((base / "img/vision").glob("*.png")):
        imgs[f.stem] = jpeg_uri(f)
    for f in sorted((base / "img/today").glob("*.png")):
        imgs["today:" + f.stem] = jpeg_uri(f)
    for f in sorted((base / "img/phone").glob("*.png")):
        imgs["phone:" + f.stem] = jpeg_uri(f)
    missing = [s["id"] for s in bc.SCREENS if s["id"] not in imgs] + [f"today:{s['today']}" for s in bc.SCREENS
                                                                     if s["today"] and f"today:{s['today']}" not in imgs]
    if missing:
        raise SystemExit(f"pictures missing: {missing}")
    content = {k.lower(): getattr(bc, k) for k in ("THESIS", "THESIS_SHORT", "MAP", "PRINCIPLES", "ROLES", "RELAYS", "RULES",
                                                  "RULES_SHORT", "SCREENS", "JOURNEYS", "PHASES", "GATES", "RISKS", "DECISIONS",
                                                  "STD_TAKE")}
    # the text budget of the concept screens before the owner's critique (round 5) and now (text_budget.py)
    visual = {k: json.loads((d / f"visual_{k}.json").read_text(encoding="utf-8")) for k in ("round5", "now")
              if (d / f"visual_{k}.json").exists()}
    data = {"now": date.today().isoformat(), "content": content,
            "project": {k: project[k] for k in ("questions", "backlog", "milestones", "networks", "agent_calls")}, "visual": visual,
            "owner": json.loads((d / "owner_work.json").read_text(encoding="utf-8")),
            "portfolio": json.loads((d / "portfolio.json").read_text(encoding="utf-8")),
            "review": review, "review_history": history, "standards": standards, "imgs": imgs}
    page = (HERE / "board.html").read_text(encoding="utf-8")
    for marker in ("/*__DATA__*/{}", "/*__VIZ__*/", "/*__BOARD_JS__*/"):
        if page.count(marker) != 1:
            raise SystemExit(f"board.html must contain {marker} exactly once")
    # the chart kit (shared with the concept) and the chapters' script
    page = (page.replace("/*__VIZ__*/", (HERE.parents[1] / "hub" / "viz.js").read_text(encoding="utf-8"))
            .replace("/*__BOARD_JS__*/", (HERE / "board.js").read_text(encoding="utf-8")))
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out = base / "hub_vision_board.html"
    out.write_text(page.replace("/*__DATA__*/{}", blob), encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB; {len(imgs)} pictures; review round {review['round'] if review else '—'}; "
          f"{len(standards['items'])} standard elements, {len(standards['links'])} links")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/Разобрать/nt/nt_qa/hub_vision")
