"""The text budget of an owner page: graphics first, words on demand (owner, 2026-12-03: «Очень мало визуализаций и
графики. Перегруз текстом»; CLAUDE.md "Reports for the owner").

Measures each section of a page in a headless browser at 1440 px and fails when a section breaks its budget:
- words: visible words of prose (a token with a letter), counting only rendered text outside charts; text folded in a
  closed <details>, hidden tabs and tooltips does not count;
- charts: svg, canvas, img, or an element with a background picture, at least 120 x 80 px;
- visual share: the charts' summed area over the section's area;
- prose in a chart: one svg text of more than 8 words is a paragraph hidden in a chart, and fails.

Budgets were fixed before the hub vision's round 6 was drawn, from page 5 (the owner's approved format: its analytical
tabs carry 4-13 charts and a visual share of 0.23-0.55):

    profile  section                          words  charts  visual share
    concept  one screen of the hub concept     <=150     >=2         >=0.35
    hub      one built module of the hub       <=150     >=2         >=0.35   (NT-350: the concept's budgets)
    board    one chapter of a vision board     <=250     >=1         >=0.30

Run with the desk_venv interpreter (Playwright and the installed Chrome):

    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/presentation/text_budget.py concept <concept.html> [--json out]
    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/presentation/text_budget.py board <board.html> [--json out]
    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/presentation/text_budget.py hub docs/hub/out/hub.html [--json out]
"""
import json
import sys
from pathlib import Path

BUDGET = {"concept": {"words": 150, "charts": 2, "share": 0.35}, "board": {"words": 250, "charts": 1, "share": 0.30},
          "hub": {"words": 150, "charts": 2, "share": 0.35}}
CONCEPT_SCREENS = [f"s{i}" for i in range(1, 11)]
# the hub's built modules (NT-350); s3, s7 and s9 belong to phases P2 and P3 and are not built
HUB_MODULES = ["s1", "s2", "s4", "s5", "s6", "s8", "s10"]
SCREENS = {"concept": CONCEPT_SCREENS, "hub": HUB_MODULES}

JS = r"""(root) => {
  const R = root.getBoundingClientRect();
  const area = Math.max(1, root.scrollWidth * Math.max(root.scrollHeight, R.height));
  const pic = e => { const cs = getComputedStyle(e); return e.matches('svg, canvas, img') || /url\(/.test(cs.backgroundImage); };
  const vis = [...root.querySelectorAll('*')].filter(e => { if (!pic(e) || e.parentElement.closest('svg')) return false;
    const d = e.closest('details'); if (d && !d.open && !e.closest('summary')) return false;
    const r = e.getBoundingClientRect(); return r.width >= 120 && r.height >= 80; });
  let va = 0; for (const e of vis) { const r = e.getBoundingClientRect(); va += r.width * r.height; }
  const tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let words = 0, prose = [], n;
  const count = s => s.split(/\s+/).filter(w => /[A-Za-zА-Яа-яЁё]/.test(w)).length;
  while ((n = tw.nextNode())) {
    const p = n.parentElement; if (!p || p.closest('script, style')) continue;
    if (p.closest('svg')) { const k = count(n.textContent); if (k > 8) prose.push(n.textContent.trim().slice(0, 60)); continue; }
    if (!p.getClientRects().length) continue;
    const dt = p.closest('details'); if (dt && !dt.open && !p.closest('summary')) continue;
    const cs = getComputedStyle(p); if (cs.visibility === 'hidden' || +cs.opacity === 0) continue;
    words += count(n.textContent);
  }
  return {words, charts: vis.length, share: +(va / area).toFixed(3), height: Math.round(root.scrollHeight), prose};
}"""


def measure(page_path, profile):
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri()
    rows = {}
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1440, "height": 900})
        # a section that throws while it draws is measured half-drawn: its error fails the budget (NT-350 QA)
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        if profile in SCREENS:
            for s in SCREENS[profile]:
                del errors[:]
                pg.goto(uri + "#" + s)
                pg.wait_for_timeout(350)
                rows[s] = pg.evaluate(JS, pg.query_selector("#screen"))
                rows[s]["errors"] = list(errors)
        else:
            pg.goto(uri)
            pg.wait_for_timeout(900)
            for el in pg.query_selector_all("header.chapter[id], section.chapter[id]"):
                rows[el.get_attribute("id")] = pg.evaluate(JS, el)
                rows[el.get_attribute("id")]["errors"] = []
            if errors:
                rows.setdefault("page", {"words": 0, "charts": b_min(profile), "share": 1.0, "height": 0, "prose": []})
                rows["page"]["errors"] = list(errors)
        br.close()
    return rows


def b_min(profile):
    return BUDGET[profile]["charts"]


def violations(rows, profile):
    b, out = BUDGET[profile], []
    for k, v in rows.items():
        if v["words"] > b["words"]:
            out.append(f"{k}: {v['words']} words > {b['words']}")
        if v["charts"] < b["charts"]:
            out.append(f"{k}: {v['charts']} charts < {b['charts']}")
        if v["share"] < b["share"]:
            out.append(f"{k}: visual share {v['share']:.2f} < {b['share']:.2f}")
        for t in v["prose"]:
            out.append(f"{k}: prose inside a chart: '{t}'")
        for e in v.get("errors", []):
            out.append(f"{k}: page error while it draws: {e}")
    return out


def main(argv):
    if len(argv) < 2 or argv[0] not in BUDGET:
        raise SystemExit(__doc__)
    profile, page = argv[0], argv[1]
    rows = measure(page, profile)
    for k, v in rows.items():
        print(f"  {k:<10} words {v['words']:>4}  charts {v['charts']:>2}  visual share {v['share']:.2f}  height {v['height']}")
    print(f"  total words {sum(v['words'] for v in rows.values())}")
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = violations(rows, profile)
    print("text budget:", "; ".join(bad) if bad else f"every {profile} section within budget")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
