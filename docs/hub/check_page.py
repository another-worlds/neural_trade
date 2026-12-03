"""Check the built hub page (NT-350 criterion 4) in a headless browser and write a log.

Checks, every one on every built module (text_budget.HUB_MODULES):
1. the text budget, `hub` profile (docs/presentation/text_budget.py): words, charts and visual share at 1440 px, with the
   concept's budgets (D-078);
2. one value per count key: every element with `data-k` carries `data-v`; a key shows one value across all modules and
   both widths (the same count never differs between two places);
3. no horizontal overflow at 390 px: the document does not scroll sideways, and no rendered element of the module
   reaches past the viewport's right edge (the body hides overflow, so the element check is what catches it);
4. no console error and no uncaught page error, at 1440 and 390 px;
plus the page's basics: the three shared documents are linked, and the modules of later phases are shown disabled.

Each run starts from an empty browser profile (a first visit). With --shots DIR it saves a full-page screenshot of every
module at both widths. Run with the desk_venv interpreter (Playwright and the installed Chrome):

    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/hub/check_page.py docs/hub/out/hub.html \
        [--shots <dir>] [--log runs/impl_logs/nt-350/check_page.log]

Exit code 0 when every check passes, 1 otherwise.
"""
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WIDTHS = (1440, 390)

_spec = importlib.util.spec_from_file_location("text_budget", REPO / "docs" / "presentation" / "text_budget.py")
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)
MODULES = tb.HUB_MODULES

# elements of the module that reach past the viewport's right edge; an element inside a horizontal scroller is the
# scroller's business, and the tip (position fixed, hidden) is not part of the module
OVERFLOW_JS = r"""() => {
  const vw = document.documentElement.clientWidth, out = [];
  const doc = document.documentElement.scrollWidth;
  for (const e of document.querySelectorAll('#screen *, .topbar *, .pnav *')) {
    const r = e.getBoundingClientRect(); if (!r.width && !r.height) continue;
    let p = e.parentElement, inScroll = false;
    while (p && p !== document.body) { const ox = getComputedStyle(p).overflowX; if (ox === 'auto' || ox === 'scroll') { inScroll = true; break; } p = p.parentElement; }
    if (inScroll) continue;
    if (r.right > vw + 1) out.push(`${e.tagName.toLowerCase()}${e.id ? '#' + e.id : ''}${e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : ''} right ${Math.round(r.right)} > ${vw}` + (e.textContent ? ` '${e.textContent.trim().slice(0, 40)}'` : ''));
  }
  return {doc, vw, out: out.slice(0, 12), n: out.length};
}"""
COUNTS_JS = r"""() => [...document.querySelectorAll('[data-k]')].map(e => [e.dataset.k, e.dataset.v == null ? null : String(e.dataset.v)])"""
BASICS_JS = r"""() => ({
  docs: [...document.querySelectorAll('#docl a, #nav a.ext')].map(a => [a.textContent.trim(), a.getAttribute('href')]),
  off: [...document.querySelectorAll('#nav span.off')].map(s => s.textContent.trim()),
  built: [...document.querySelectorAll('#nav a[href^="#"]')].map(a => a.getAttribute('href').slice(1)),
  fresh: document.querySelector('#fresh') ? document.querySelector('#fresh').textContent.trim() : '',
  badge: !!document.querySelector('.cbadge')})"""


def check(page_path, shots=None):
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri()
    lines, bad = [], []
    # 1. the text budget (its own browser)
    rows = tb.measure(page_path, "hub")
    lines.append("1. text budget, profile hub (words <= 150, charts >= 2, visual share >= 0.35), at 1440 px:")
    for k, v in rows.items():
        lines.append(f"   {k:<4} words {v['words']:>4}  charts {v['charts']:>2}  visual share {v['share']:.2f}  height {v['height']}")
    tbad = tb.violations(rows, "hub")
    missing = [m for m in MODULES if m not in rows]
    bad += [f"text budget: {x}" for x in tbad] + [f"text budget: module {m} not measured" for m in missing]
    lines.append("   " + ("PASS" if not tbad and not missing else "FAIL: " + "; ".join(tbad + missing)))
    counts, overflow, errors, basics = {}, [], [], None
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        for w in WIDTHS:
            ctx = br.new_context(viewport={"width": w, "height": 900})   # an empty profile: a first visit
            pg = ctx.new_page()
            errs = []
            pg.on("console", lambda m, errs=errs: errs.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e, errs=errs: errs.append(f"page error: {e}"))
            for m in MODULES:
                pg.goto(uri + "#" + m)
                pg.wait_for_timeout(400)
                for k, v in pg.evaluate(COUNTS_JS):
                    counts.setdefault(k, {}).setdefault(v, []).append(f"{m}@{w}")
                if w == 390:
                    o = pg.evaluate(OVERFLOW_JS)
                    if o["doc"] > o["vw"] or o["n"]:
                        overflow.append(f"{m}@390: document {o['doc']} px wide in {o['vw']}; {o['n']} elements past the edge: "
                                        + "; ".join(o["out"]))
                if basics is None:
                    basics = pg.evaluate(BASICS_JS)
                if shots:
                    Path(shots).mkdir(parents=True, exist_ok=True)
                    pg.screenshot(path=str(Path(shots) / f"{m}_{w}.png"), full_page=True)
            errors += [f"@{w}: {e}" for e in errs]
            ctx.close()
        br.close()
    # 2. one value per count key
    lines.append("2. one value per count key (data-k) across modules and widths:")
    for k in sorted(counts):
        vals = counts[k]
        lines.append(f"   {k:<10} " + ", ".join(f"{v!r} ({len(at)} places)" for v, at in vals.items()))
        if len(vals) != 1 or None in vals:
            bad.append(f"count key {k!r} has {len(vals)} values: " + "; ".join(f"{v!r} at {at}" for v, at in vals.items()))
    if not counts:
        bad.append("no count keys found")
    lines.append("   " + ("PASS" if not any(b.startswith("count key") for b in bad) and counts else "FAIL"))
    # 3. horizontal overflow at 390 px
    lines.append("3. no horizontal overflow at 390 px: " + ("PASS" if not overflow else "FAIL"))
    lines += ["   " + o for o in overflow]
    bad += overflow
    # 4. console errors
    lines.append("4. no console error or page error at 1440 and 390 px: " + ("PASS" if not errors else "FAIL"))
    lines += ["   " + e for e in errors]
    bad += errors
    # basics
    docs = {n.replace(" ↗", ""): h for n, h in basics["docs"]}
    want_docs = ["План и история", "Стек", "Холст"]
    bmiss = [d for d in want_docs if not (docs.get(d) or "").startswith("https://claude.ai/artifact/")]
    off_ok = all(any(o.startswith(n) and ph in o for o in basics["off"])
                 for n, ph in (("Исследования", "P2"), ("Модели", "P2"), ("Все проекты", "P3")))
    built_ok = basics["built"] == MODULES
    lines.append(f"5. basics: shared documents linked {sorted(docs)}; disabled modules {basics['off']}; built modules "
                 f"{basics['built']}; top bar '{basics['fresh']}'; concept badge {'present' if basics['badge'] else 'absent'}")
    bbad = [msg for cond, msg in (
        (not bmiss, f"documents not linked: {bmiss}"), (off_ok, "the P2/P3 modules are not shown disabled"),
        (built_ok, f"the built modules are {basics['built']}, not {MODULES}"),
        (not basics["badge"], "the «концепт» badge is still on the page"),
        (basics["fresh"].startswith("собрано") and "из коммита" in basics["fresh"], "the top bar lacks the build line"))
        if not cond]
    bad += bbad
    lines.append("   " + ("PASS" if not bbad else "FAIL: " + "; ".join(bbad)))
    vlines, vbad = visits(page_path)
    lines += vlines
    bad += vbad
    return lines, bad


def visits(page_path):
    """6. «С прошлого визита» (criterion 2): a first visit counts from the last handoff commit; a stored visit counts from
    that date; a reload in the same browser session keeps the reference; with the browser's storage blocked the page still
    renders without an error and counts from the handoff. Nothing but the date is stored."""
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri() + "#s1"
    sub = "() => document.querySelector('.hd p').textContent"
    out, bad = [], []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context()
        pg = ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(uri)
        pg.wait_for_timeout(300)
        hand = pg.evaluate("() => DATA.handoff.date")
        first = pg.evaluate(sub)
        stored = pg.evaluate("() => ({...localStorage})")
        pg.evaluate("() => { localStorage.setItem('nt_hub_last_visit', '2026-11-28'); sessionStorage.clear(); }")
        pg.reload()
        pg.wait_for_timeout(300)
        second = pg.evaluate(sub)
        pg.reload()
        pg.wait_for_timeout(300)
        third = pg.evaluate(sub)
        ctx.close()
        ctx = br.new_context()
        ctx.add_init_script("for (const k of ['localStorage', 'sessionStorage']) Object.defineProperty(window, k, "
                            "{get() { throw new Error('storage blocked'); }});")
        pg = ctx.new_page()
        perr = []
        pg.on("pageerror", lambda e: perr.append(str(e)))
        pg.goto(uri)
        pg.wait_for_timeout(300)
        blocked = pg.evaluate(sub)
        ctx.close()
        br.close()
    out.append("6. since the last visit (criterion 2):")
    out.append(f"   first visit: '{first}' (last handoff {hand}); stored: {stored}")
    out.append(f"   stored visit 2026-11-28: '{second}'; reload in the same session: '{third}'")
    out.append(f"   storage blocked: '{blocked}'; page errors {perr or 'none'}")
    want_first = "передачи смены"
    for cond, msg in ((want_first in first, "a first visit does not count from the handoff"),
                      (set(stored) <= {"nt_hub_last_visit"}, f"the page stores more than the visit date: {stored}"),
                      ("прошлого визита" in second and "28 ноября" in second, "a stored visit is not the reference"),
                      (third == second, "a reload in the same session moved the reference"),
                      (want_first in blocked and not perr and not errs, "the page fails with storage blocked")):
        if not cond:
            bad.append("last visit: " + msg)
    out.append("   " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    return out, bad


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    page = argv[0]
    shots = argv[argv.index("--shots") + 1] if "--shots" in argv else None
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    lines, bad = check(page, shots)
    out = [head, f"docs/hub/check_page.py {page} at {datetime.now().isoformat(timespec='seconds')}"] + lines
    out.append("RESULT: " + ("PASS, every check" if not bad else f"FAIL, {len(bad)} problems:"))
    out += ["  - " + b for b in bad]
    text = "\n".join(out) + "\n"
    print(text, end="")
    if "--log" in argv:
        log = Path(argv[argv.index("--log") + 1])
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
