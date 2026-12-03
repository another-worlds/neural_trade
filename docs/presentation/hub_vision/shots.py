"""Pictures for the hub vision board: every concept screen (and its states) at 1440 x 900 and at phone width (390 px,
where a horizontal overflow fails the run), and today's hub tabs, all into <base>/img. It also measures the text budget
of every screen (docs/presentation/text_budget.py) into <base>/data/visual_now.json and fails on a breach. Run with the desk_venv interpreter (Playwright, the installed Chrome).

    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/presentation/hub_vision/shots.py D:/Разобрать/nt/nt_qa/hub_vision
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import text_budget  # noqa: E402  (docs/presentation/text_budget.py: the owner's graphics-first budget)
SCREENS = ["s1", "s2", "s2:after", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10"]
PHONE = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10"]
TODAY = ["obzor", "vopr", "plan", "stack", "holst", "start"]


def main(base):
    base = Path(base)
    concept = (base / "concept.html").resolve().as_uri()
    hub = (REPO / "docs/hub/out/hub.html").resolve().as_uri()
    for sub in ("vision", "phone", "today"):
        (base / "img" / sub).mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1440, "height": 900})
        pg.on("pageerror", lambda e: errors.append(("concept", str(e))))
        pg.on("console", lambda m: errors.append(("concept", m.text)) if m.type == "error" else None)
        marks = {}
        for s in SCREENS:
            pg.goto(concept + "#" + s)
            pg.wait_for_timeout(350)
            marks[s] = pg.evaluate("[...document.querySelectorAll('[data-k]')].map(e => [e.dataset.k, e.dataset.v])")
            name = s.replace(":", "-")
            pg.screenshot(path=str(base / "img/vision" / f"{name}.png"))
            pg.screenshot(path=str(base / "img/vision" / f"{name}-full.png"), full_page=True)
            over = pg.evaluate("document.documentElement.scrollWidth - innerWidth")
            if over > 0:
                errors.append((s, f"horizontal overflow {over}px"))
        ph = br.new_page(viewport={"width": 390, "height": 844})
        for s in PHONE:
            ph.goto(concept + "#" + s)
            ph.wait_for_timeout(350)
            ph.screenshot(path=str(base / "img/phone" / f"{s}.png"), full_page=True)
            over = ph.evaluate("document.documentElement.scrollWidth - innerWidth")
            if over > 1:
                errors.append((f"phone {s}", f"horizontal overflow {over}px"))
        td = br.new_page(viewport={"width": 1440, "height": 900})
        for t in TODAY:
            td.goto(hub + "#" + t)
            td.wait_for_timeout(350)
            td.screenshot(path=str(base / "img/today" / f"{t}.png"))
        br.close()
    errors += consistency(marks)
    # the text budget of every concept screen (fails the run); the board reads the numbers from visual_now.json
    budget = text_budget.measure(base / "concept.html", "concept")
    (base / "data" / "visual_now.json").write_text(json.dumps(budget, ensure_ascii=False, indent=1), encoding="utf-8")
    errors += [("text budget", v) for v in text_budget.violations(budget, "concept")]
    print("text budget:", {k: (v["words"], v["charts"], v["share"]) for k, v in budget.items()})
    print("shots done;", "problems:", errors or "none")
    if errors:
        raise SystemExit(1)


def consistency(marks):
    """Every count must agree on every screen of one state, and the 'after' state must move by exactly the answered
    question: one live question fewer, one stuck item fewer, one item more in work."""
    out = []

    def values(screens):
        vals = {}
        for s in screens:
            for k, v in marks.get(s, []):
                vals.setdefault(k, set()).add(v)
        return vals

    base = values([s for s in marks if ":" not in s])
    after = values([s for s in marks if s.endswith(":after")])
    for k, vs in list(base.items()) + list(after.items()):
        if len(vs) != 1:
            out.append(("consistency", f"'{k}' differs across screens of one state: {sorted(vs)}"))
    one = {k: next(iter(v)) for k, v in base.items() if len(v) == 1}
    if {"inprog", "stop", "relay"} <= set(one) and one["relay"] != f"{one['inprog']} · {one['stop']}":
        out.append(("consistency", f"relay badge {one['relay']} != in work {one['inprog']} · stuck {one['stop']}"))
    aft = {k: next(iter(v)) for k, v in after.items() if len(v) == 1}
    if {"live", "stop"} <= set(aft) and {"live", "stop", "inprog"} <= set(one):
        if int(aft["live"]) != int(one["live"]) - 1 or int(aft["stop"]) != int(one["stop"]) - 1:
            out.append(("consistency", f"after the answer: live {aft['live']}, stuck {aft['stop']}; expected "
                                       f"{int(one['live']) - 1} and {int(one['stop']) - 1}"))
        if "relay" in aft and aft["relay"] != f"{int(one['inprog']) + 1} · {int(one['stop']) - 1}":
            out.append(("consistency", f"after the answer: relay badge {aft['relay']}"))
    print("counts:", one, "| after:", aft)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/Разобрать/nt/nt_qa/hub_vision")
