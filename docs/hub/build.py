"""Build the project hub (owner request 2026-12-02): docs/hub/out/hub.html, the advanced HTML page published as an
Artifact, and docs/hub/out/plan_rows.json, the rows of the shared "План и история" Sheet.

Content: docs/hub/content.py (curated, Russian). Statuses: from docs/BACKLOG.md through scripts/backlog_items.py, run
first in this process, so every rebuild follows the backlog. The page's style is page 5's (the owner's report format,
CLAUDE.md "Reports for the owner"), read from docs/presentation/strategy_vision/template.html at build time.
Optional: data/canvas.json, the board snapshot written by scripts/canvas_snapshot.py.

Checks (the build fails on any): every feature's backlog items exist; no digit in the plan's texts (owner: numbers only
on the stack part); every number on the stack part is found in the file its `src` names (D-074).

    C:/Users/Step/miniforge3/envs/nt/python docs/hub/build.py

At the end of every session the /handoff skill rebuilds this page and republishes it to the same link (README.md).
"""
import importlib.util
import json
import re
import subprocess
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out"
STYLE_FROM = REPO / "docs" / "presentation" / "strategy_vision" / "template.html"

# The shared documents (Artifacts). The hub links to them; /handoff keeps them in step (docs/hub/README.md).
LINKS = {
    "hub": "https://claude.ai/artifact/3dCtHYn7JJb8Cm1xAfiUWo",
    "plan": "https://claude.ai/artifact/DMbU5CBJxdakGgPfNPDr7G",
    "stack": "https://claude.ai/artifact/2KhVZ6SM6Qq8kPP2an7eqw",
    "canvas": "https://claude.ai/artifact/J52p7zRBKJ1nnvbBb9V1Mk",
}

STATUSES = ("готово", "в работе", "в планах")
REF = re.compile(r"\b(?:D|NT|H|R|MVP)-?\d+\b")          # decision, item and hypothesis ids are names, not numbers
RU_NUM = re.compile(r"(?<![\w.])\d+(?:,\d+)?")           # numbers as the page writes them: 0,055 · 18
SRC_NUM = re.compile(r"(?<![\w])\d+(?:\.\d+)?")           # numbers as the English sources write them: 0.0554 · 18


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def backlog():
    _load("backlog_items", HERE / "scripts" / "backlog_items.py").main()
    return json.loads((HERE / "data" / "backlog_items.json").read_text(encoding="utf-8"))["items"]


def item_ids(f, items):
    ids = list(f.get("items") or [])
    for digit in f.get("desk", ""):
        ids += [i for i, v in items.items() if v["title"].startswith(f"DESK-{digit}.")]
    return ids


def status_of(f, items):
    """A feature's status: its own, or from its backlog items (dropped items do not count)."""
    if f.get("status"):
        return f["status"]
    missing = [i for i in f.get("items") or [] if i not in items]
    if missing:
        raise SystemExit(f"feature {f['name']!r}: items {missing} are not in the backlog")
    sts = [items[i]["status"] for i in item_ids(f, items) if i in items and items[i]["status"] != "dropped"]
    if not sts:
        raise SystemExit(f"feature {f['name']!r}: none of its items {item_ids(f, items)} is in the backlog")
    if all(s == "done" for s in sts):
        return "готово"
    if any(s in ("done", "in-progress", "blocked") for s in sts):
        return "в работе"
    return "в планах"


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def source_text(src):
    """The text of a `src`: a repo path, or "<branch>:<path>" read with git show."""
    if re.match(r"^[A-Za-z][\w.-]+:[^/\\]", src):
        text = git("show", src)
        if not text:
            raise SystemExit(f"source {src!r}: git show returned nothing")
        return text
    path = REPO / src
    if not path.exists():
        raise SystemExit(f"source {src!r} does not exist")
    return path.read_text(encoding="utf-8")


def numbers(text):
    return RU_NUM.findall(REF.sub(" ", text))


def check_numbers(where, texts, src):
    """Every number in `texts` must be in `src`, rounded to the digits written (signs ignored)."""
    found = [n for t in texts for n in numbers(t)]
    if not found:
        return 0
    if not src:
        raise SystemExit(f"{where}: numbers {found} but no source")
    pool = [float(x) for x in SRC_NUM.findall(source_text(src))]
    ints = {int(x) for x in SRC_NUM.findall(source_text(src)) if "." not in x}
    for n in found:
        if "," not in n:
            if int(n) not in ints:
                raise SystemExit(f"{where}: {n} is not in {src}")
            continue
        q, d = float(n.replace(",", ".")), len(n.split(",")[1])
        if not any(abs(abs(s) - q) <= 0.5 * 10 ** -d + 1e-12 for s in pool):
            raise SystemExit(f"{where}: {n} (to {d} decimals) is not in {src}")
    return len(found)


def check_no_digits(where, text):
    left = re.findall(r"\d", REF.sub(" ", text))
    if left:
        raise SystemExit(f"{where}: {text!r} holds a number; the plan's texts carry none (owner, 2026-12-02)")


def main():
    c = _load("hub_content", HERE / "content.py")
    items = backlog()
    vnames = {v["id"]: v for v in c.VERSIONS}
    if c.NOW not in vnames:
        raise SystemExit(f"NOW {c.NOW!r} is not a version")
    for v in c.VERSIONS:
        check_no_digits(f"version {v['id']}", v["name"] + " " + v["text"])
    sections, rows = [], []
    for s in c.SECTIONS:
        check_no_digits(f"section {s['id']}", s["name"] + " " + s["goal"])
        feats = []
        for f in s["features"]:
            check_no_digits(f"feature {f['name']!r}", f["name"] + " " + f["what"])
            if f["v"] not in vnames and f["v"] != "после MVP":
                raise SystemExit(f"feature {f['name']!r}: version {f['v']!r} is unknown")
            st = status_of(f, items)
            if st not in STATUSES:
                raise SystemExit(f"feature {f['name']!r}: status {st!r} is not one of {STATUSES}")
            ids = item_ids(f, items)
            feats.append({"name": f["name"], "what": f["what"], "v": f["v"], "status": st, "items": ids})
            v = vnames.get(f["v"])
            rows.append({"section": s["name"], "feature": f["name"], "status": st,
                         "version": f"{f['v']} · {v['name']}" if v else f["v"], "what": f["what"],
                         "items": ", ".join(ids) if len(ids) <= 6 else f"{', '.join(ids[:3])} и ещё {len(ids) - 3}"})
        sections.append({"id": s["id"], "name": s["name"], "goal": s["goal"], "features": feats})
    upcoming = []
    for u in c.UPCOMING:
        check_no_digits(f"upcoming {u['name']!r}", u["name"] + " " + u["what"])
        upcoming.append({"name": u["name"], "what": u["what"], "status": status_of(u, items)})
    for t, d in list(c.ONBOARDING) + list(c.GLOSSARY) + list(c.CANVAS_SEED):
        check_no_digits(f"text {t!r}", t + " " + d)
    for d in c.DOCS:
        check_no_digits(f"doc {d['key']}", d["what"])
    checked = 0
    for n in c.NETWORKS:
        checked += check_numbers(f"network {n['name']!r}", [n["name"], n["kind"], n["result"]], n["src"])
    for b in c.BUILDS:
        checked += check_numbers(f"build {b['topic']!r}", [b["options"], b["choice"], b["why"]], b.get("src"))
    canvas_snap = None
    snap = HERE / "data" / "canvas.json"
    if snap.exists():
        canvas_snap = json.loads(snap.read_text(encoding="utf-8"))
    counts = {st: sum(1 for r in rows if r["status"] == st) for st in STATUSES}
    head = {"sha": git("rev-parse", "--short=8", "HEAD"), "date": date.today().isoformat()}
    data = {"versions": c.VERSIONS, "now": c.NOW, "sections": sections, "upcoming": upcoming, "arch": c.ARCH,
            "networks": c.NETWORKS, "builds": c.BUILDS, "onboarding": c.ONBOARDING, "glossary": c.GLOSSARY,
            "canvas": c.CANVAS_SEED, "canvas_snapshot": canvas_snap, "docs": c.DOCS, "links": LINKS,
            "counts": counts, "head": head}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan_rows.json").write_text(json.dumps({"rows": rows, "versions": c.VERSIONS, "upcoming": upcoming},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", STYLE_FROM.read_text(encoding="utf-8"), re.S).group(1)
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (OUT / "hub.html").write_text(page.replace("/*__STYLE__*/", style).replace("/*__DATA__*/{}", blob), encoding="utf-8")
    print(f"docs/hub/out: {len(rows)} features ({counts}), {len(upcoming)} upcoming, {checked} numbers checked "
          f"against their sources, canvas snapshot {'yes' if canvas_snap else 'no'}, HEAD {head['sha']}")


if __name__ == "__main__":
    main()
