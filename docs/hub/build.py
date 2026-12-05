"""Build the project hub (owner request 2026-12-02): docs/hub/out/hub.html, the advanced HTML page published as an
Artifact, and docs/hub/out/plan_rows.json, the rows of the shared "План и история" Sheet.

Content: docs/hub/content.py (curated, Russian). Statuses: from docs/BACKLOG.md through scripts/backlog_items.py, run
first in this process, so every rebuild follows the backlog. The page's style is page 5's (the owner's report format,
CLAUDE.md "Reports for the owner"), read from docs/presentation/strategy_vision/template.html at build time.
Optional: data/canvas.json, the board snapshot written by scripts/canvas_snapshot.py.

Checks (the build fails on any): every feature's backlog items exist; no digit in the plan's texts (owner: numbers only
on the stack part); every number on the stack part is found in the file its `src` names (D-074); the «Вопросы» tab
(D-077) lists the same questions as STATUS "Waiting for the owner", in the same group (live or parked) and with the same
date asked, and every number in a question is found in that question's own lines in STATUS; the hub's data model
(model.py, NT-349) builds from repository files and validates against its JSON Schemas (schema/), and is written to
data/model.json; every experiment card (cards.py, NT-389) reads its numbers from its study's results file and matches it.
The cards' figures are embedded in the page as WebP (FIG_WIDTH, FIG_QUALITY); the build fails when they pass FIG_BUDGET.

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

STATUSES = ("готово", "в работе", "стоит", "в планах")
REF = re.compile(r"\b(?:D|NT|H|R|MVP)-?\d+\b")          # decision, item and hypothesis ids are names, not numbers
RU_NUM = re.compile(r"(?<![\w.])\d+(?:,\d+)?")           # numbers as the page writes them: 0,055 · 18
SRC_NUM = re.compile(r"(?<![\w])\d+(?:\.\d+)?")           # numbers as the English sources write them: 0.0554 · 18
# The experiment cards' figures (NT-389): embedded once each, as WebP at most FIG_WIDTH px wide, used both as the thumbnail
# and as the full-size view; the original PNG is linked at the build commit. FIG_BUDGET caps their total bytes, so the
# published page stays light as cards accumulate (raise it, or lower the quality, deliberately).
FIG_WIDTH, FIG_QUALITY, FIG_BUDGET = 1620, 80, 1_500_000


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
    if "blocked" in sts:     # a blocked item stops the feature, as the page shows it (NT-347 (9), NT-353)
        return "стоит"
    if any(s in ("done", "in-progress") for s in sts):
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


def in_source(n, src):
    """Is the page number `n` (0,055 · 18) in the file `src`, rounded to the digits written (signs ignored)?"""
    return in_text(n, source_text(src))


def in_text(n, text):
    """Is the page number `n` in `text`, rounded to the digits written (signs ignored)?"""
    found = SRC_NUM.findall(text)
    if "," not in n:
        return int(n) in {int(x) for x in found if "." not in x}
    q, d = float(n.replace(",", ".")), len(n.split(",")[1])
    return any(abs(abs(float(s)) - q) <= 0.5 * 10 ** -d + 1e-12 for s in found)


def check_numbers(where, texts, srcs):
    """Every number in `texts` must be in one of the files `srcs` names (one path or a list)."""
    srcs = [s for s in ([srcs] if isinstance(srcs, str) else srcs or []) if s]
    found = [n for t in texts for n in numbers(t)]
    if not found:
        return 0
    if not srcs:
        raise SystemExit(f"{where}: numbers {found} but no source")
    for n in found:
        if not any(in_source(n, s) for s in srcs):
            raise SystemExit(f"{where}: {n} (to the digits written) is in none of {srcs}")
    return len(found)


def check_no_digits(where, text):
    left = re.findall(r"\d", REF.sub(" ", text))
    if left:
        raise SystemExit(f"{where}: {text!r} holds a number; the plan's texts carry none (owner, 2026-12-02)")


QID = re.compile(r"^- \*\*([A-Z]{1,2}\d*|NT-\d+)\*\* \((20\d\d-\d\d-\d\d)\)")


def status_questions():
    """STATUS "Waiting for the owner": {id: (group, date asked, the question's own lines)}; the group comes from the
    'Live' or 'Parked' line above it, the lines are the question's bullet and its indented continuation."""
    text = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    m = re.search(r"^## Waiting for the owner([^\n]*)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise SystemExit("docs/STATUS.md has no 'Waiting for the owner' section")
    out, group, cur = {}, None, None
    for line in m.group(2).splitlines():
        if line.startswith("Live"):
            group = "live"
        elif line.startswith("Parked"):
            group = "parked"
        q = QID.match(line)
        if q:
            if not group:
                raise SystemExit(f"STATUS question {q.group(1)} is under neither a 'Live' nor a 'Parked' line")
            cur = q.group(1)
            out[cur] = [group, q.group(2), line]
        elif cur and line.startswith("  "):
            out[cur][2] += "\n" + line
        else:
            cur = None
    n = re.search(r"(\d+) open: (\d+) live, (\d+) parked", m.group(1))
    got = (len(out), sum(v[0] == "live" for v in out.values()), sum(v[0] == "parked" for v in out.values()))
    if n and tuple(int(x) for x in n.groups()) != got:
        raise SystemExit(f"STATUS heading says {n.group(0)!r}, its question lines give {got} (open, live, parked)")
    return {k: tuple(v) for k, v in out.items()}


def questions(c):
    """content.QUESTIONS for the «Вопросы» tab, checked against STATUS and the number rule (D-074, D-077)."""
    st = status_questions()
    ids = [q["id"] for q in c.QUESTIONS]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"QUESTIONS: an id repeats in {ids}")
    if set(ids) != set(st):
        raise SystemExit(f"QUESTIONS and STATUS differ: only in the hub {sorted(set(ids) - set(st))}, "
                         f"only in STATUS {sorted(set(st) - set(ids))}")
    out, checked = [], 0
    for q in c.QUESTIONS:
        where = f"question {q['id']}"
        group, asked, lines = st[q["id"]]
        if (q["state"], q["asked"]) != (group, asked):
            raise SystemExit(f"{where}: the hub says {(q['state'], q['asked'])}, STATUS says {(group, asked)}")
        keys = [o[0] for o in q["options"]]
        if not keys or len(set(keys)) != len(keys) or sum(bool(o[2]) for o in q["options"]) > 1:
            raise SystemExit(f"{where}: no options, a repeated letter, or more than one recommended")
        texts = [q["title"], q["text"], q["blocks"]] + [o[1] for o in q["options"]]
        for n in (n for t in texts for n in numbers(t)):     # the question's own STATUS lines are its source
            if not in_text(n, lines):
                raise SystemExit(f"{where}: {n} is not in the question's lines in STATUS:\n{lines}")
            checked += 1
        out.append({"id": q["id"], "state": q["state"], "asked": q["asked"], "title": q["title"], "text": q["text"],
                    "blocks": q["blocks"], "options": [{"key": k, "text": t, "rec": bool(r)} for k, t, r in q["options"]]})
    return out, checked


def data_model():
    """Build the hub's data model (model.py), validate it against schema/ and write data/model.json; fail on an error."""
    hm = _load("hub_model", HERE / "model.py")
    model = hm.build_model(REPO)
    errors = hm.validate(model, REPO)
    if errors:
        raise SystemExit("data/model.json does not validate:\n" + "\n".join(errors))
    hm.write(model)
    return model


def raid_titles(c, model):
    """Russian titles of the model's RAID entries (criterion 12), keyed by the entry's stable id. A dependency on an owner
    question without its own title is titled from the question's Russian title. The build fails on an entry without one."""
    qs = {q["id"]: q for q in model["questions"]}
    out, missing = {}, []
    for r in model["raid"]:
        t = c.RAID_TITLES.get(r["id"])
        if not t and r["kind"] == "dependency" and r.get("question") in qs:
            t = f"Ответ на вопрос {r['question']}: {qs[r['question']]['title']}"
        if not t:
            missing.append(r["id"])
        out[r["id"]] = t
    if missing:
        raise SystemExit(f"content.py RAID_TITLES has no Russian title for the model's RAID entries {missing} (criterion 12)")
    return out


def newcomer():
    """The newcomer module's facts from their sources: the fast-suite command and $PY from RUNBOOK, the first-task rule
    from OPERATING_MODEL "Roles" (criterion 9). The build fails when a source no longer holds them."""
    rb = (REPO / "docs" / "RUNBOOK.md").read_text(encoding="utf-8")
    fast = re.search(r"^\| Fast suite \| `([^`]+)`", rb, re.M)
    py = re.search(r"^(PY=\S+)", rb, re.M)
    enc = re.search(r"^(export PYTHONIOENCODING=\S+)", rb, re.M)
    shell = re.search(r"^Commands are for (Git Bash)", rb, re.M)
    opm = (REPO / "docs" / "OPERATING_MODEL.md").read_text(encoding="utf-8")
    rule = re.search(r"A \*\*newcomer's first task\*\* (is .*?\));", re.sub(r"\s+", " ", opm))
    if not (fast and py and enc and shell and rule):
        raise SystemExit("docs/RUNBOOK.md (the 'Fast suite' row, the PY= and PYTHONIOENCODING lines, 'Commands are for Git "
                         "Bash') or docs/OPERATING_MODEL.md (the newcomer's first task) changed: the «Новичку» module "
                         "cannot quote them")
    return {"fast": fast.group(1), "py": py.group(1), "enc": enc.group(1), "shell": shell.group(1),
            "rule": "A newcomer's first task " + rule.group(1) + "."}


def shown_titles(c, model):
    """Russian titles of every item and decision the page names (criterion 12): the milestones' exit items, the items in
    flight, the recent and the since-handoff done items, the first task, the yardstick, the items of RAID entries,
    questions and tolerance use, and every decision. The build fails on an id without one, as for RAID."""
    ids = {i["id"] for m in model["milestones"] for i in m["items"]} | {f["id"] for f in model["flight"]}
    ids |= {x["id"] for x in model["backlog"]["done_recent"]} | set(model["backlog"]["done_since_handoff"]["ids"])
    ids |= set(c.YARDSTICK) | {i for r in model["raid"] for i in r["items"]} | {i for q in model["questions"] for i in q["items"]}
    ids |= {u["item"] for t in model["tolerances"] for u in t["use"]}
    if model["facts"].get("first_task"):
        ids.add(model["facts"]["first_task"]["id"])
    miss = sorted(i for i in ids if i not in c.ITEM_TITLES)
    dmiss = [d["id"] for d in model["decisions"] if d["id"] not in c.DECISION_TITLES]
    mmiss = [m["id"] for m in model["milestones"] if m["id"] not in c.MILESTONE_TITLES]
    if miss or dmiss or mmiss:
        raise SystemExit(f"content.py has no Russian title for items {miss}, decisions {dmiss}, milestones {mmiss} that the "
                         f"page shows (criterion 12)")
    return len(ids), len(model["decisions"])


def figures(model):
    """{study: data URI} of every experiment card's figure, as WebP; the build fails past FIG_BUDGET bytes in all."""
    import base64
    import io

    from PIL import Image
    out, total = {}, 0
    for e in model["experiments"]:
        im = Image.open(REPO / e["figure"]).convert("RGB")
        if im.width > FIG_WIDTH:
            im = im.resize((FIG_WIDTH, round(im.height * FIG_WIDTH / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=FIG_QUALITY, method=6)
        total += buf.tell()
        out[e["study"]] = {"src": "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                           "w": im.width, "h": im.height}
    if total > FIG_BUDGET:
        raise SystemExit(f"the experiment cards' figures take {total} bytes, over FIG_BUDGET {FIG_BUDGET}: the published page "
                         f"would grow too heavy (build.py FIG_*)")
    return out, total


def github_base():
    url = git("remote", "get-url", "origin")
    m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
    return f"https://github.com/{m.group(1)}" if m else "https://github.com/another-worlds/neural_trade"


def main():
    c = _load("hub_content", HERE / "content.py")
    items = backlog()
    model = data_model()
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
    check_no_digits("FIRST_TASK_RULE", c.FIRST_TASK_RULE.replace("P3", ""))
    for name in ("RAID_TITLES", "ITEM_TITLES", "MILESTONE_TITLES", "DECISION_TITLES"):
        for k, t in getattr(c, name).items():
            check_no_digits(f"{name} {k}", t)
    for d in c.DOCS:
        check_no_digits(f"doc {d['key']}", d["what"])
    checked = 0
    for n in c.NETWORKS:
        checked += check_numbers(f"network {n['name']!r}", [n["name"], n["kind"], n["result"]], n["src"])
    for b in c.BUILDS:
        checked += check_numbers(f"build {b['topic']!r}", [b["options"], b["choice"], b["why"]], b.get("src"))
    qs, qchecked = questions(c)
    checked += qchecked
    raid_ru = raid_titles(c, model)
    canvas_snap = None
    snap = HERE / "data" / "canvas.json"
    if snap.exists():
        canvas_snap = json.loads(snap.read_text(encoding="utf-8"))
    counts = {st: sum(1 for r in rows if r["status"] == st) for st in STATUSES}
    full = git("rev-parse", "HEAD")
    head = {"sha": full[:8], "full": full, "date": date.today().isoformat()}
    dsh = model["backlog"]["done_since_handoff"]
    if not dsh["commit"]:
        raise SystemExit("no commit whose message starts with 'Handoff:': the first visit has nothing to count from")
    hand = [dsh["commit"], dsh["date"]]
    n_items, n_dec = shown_titles(c, model)
    base = github_base()
    figs, fig_bytes = figures(model)
    # the page reads the model and curated Russian texts only; no personal data (the repository is public)
    data = {"model": model, "built": head, "handoff": {"sha": hand[0], "date": hand[1]},
            "gh": f"{base}/blob/{full}/", "tree": f"{base}/tree/{full}/", "links": LINKS, "docs": c.DOCS,
            "canvas": canvas_snap, "glossary": [list(g) for g in c.GLOSSARY], "raid_ru": raid_ru,
            "item_ru": c.ITEM_TITLES, "ms_ru": c.MILESTONE_TITLES, "dec_ru": c.DECISION_TITLES, "yardstick": c.YARDSTICK,
            "newcomer": dict(newcomer(), rule_ru=c.FIRST_TASK_RULE), "figs": figs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan_rows.json").write_text(json.dumps({"rows": rows, "versions": c.VERSIONS, "upcoming": upcoming},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    sv = STYLE_FROM.read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", sv, re.S).group(1)
    helpers = sv[sv.index('const NS = "http://www.w3.org/2000/svg";'):sv.index("const RENDER = {};")]
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__VIZ__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers)
            .replace("/*__VIZ__*/", (HERE / "viz.js").read_text(encoding="utf-8")).replace("/*__DATA__*/{}", blob))
    (OUT / "hub.html").write_text(page, encoding="utf-8", newline="\n")
    live = sum(q["state"] == "live" for q in qs)
    print(f"docs/hub/out: {len(rows)} features ({counts}), {len(upcoming)} upcoming, {len(qs)} questions ({live} live), "
          f"{checked} numbers checked against their sources, {len(raid_ru)} RAID titles, Russian titles for {n_items} items and {n_dec} decisions, canvas snapshot "
          f"{'yes' if canvas_snap else 'no'}, HEAD {head['sha']}, last handoff {hand[1]}; data/model.json valid "
          f"({len(model['roles'])} roles, {len(model['tolerances'])} tolerances, {len(model['raid'])} RAID); "
          f"{len(model['experiments'])} experiment cards, figures {fig_bytes // 1024} KB")


if __name__ == "__main__":
    main()
