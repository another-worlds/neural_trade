"""Check the built hub page (NT-350 criterion 4) in a headless browser and write a log.

Checks, every one on every built module (text_budget.HUB_MODULES):
1. the text budget, `hub` profile (docs/presentation/text_budget.py): words, charts and visual share at 1440 px, with the
   concept's budgets (D-078);
2. one value per count key: every element with `data-k` carries `data-v`; a key shows one value across all modules and
   both widths (the same count never differs between two places);
3. no horizontal overflow at 390 px: the document does not scroll sideways, and no rendered element of the module
   reaches past the viewport's right edge (the body hides overflow, so the element check is what catches it);
4. no console error and no uncaught page error, at 1440 and 390 px;
plus the page's basics: the three shared documents are linked, and the modules of later phases are shown disabled;
and (8, NT-389) the «Эксперименты» module: one card per experiment of the model, newest first, each with its thumbnail and
both material-line charts; a click on a thumbnail opens the figure at full size, and Escape closes it. The newest six cards
are open and the older ones wait in one fold (NT-518). The text budget measures the page as it opens; the overflow, language
and card checks open every fold first, so a folded card is checked like an open one.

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
# the built modules in the rail's order: text_budget.HUB_MODULES (NT-350) plus «Эксперименты» (s11, NT-389) after «Задачи»;
# the text budget measures the same list
MODULES = list(tb.HUB_MODULES)
if "s11" not in MODULES:
    MODULES.insert(MODULES.index("s2") + 1, "s11")
tb.SCREENS["hub"] = MODULES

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
# open every fold of the module; a folded chart is drawn on the first opening, so the caller waits after it
UNFOLD_JS = "() => { const d = [...document.querySelectorAll('#screen details:not([open])')]; d.forEach(x => { x.open = true; }); " \
            "return d.length; }"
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
                if shots:
                    Path(shots).mkdir(parents=True, exist_ok=True)
                    pg.screenshot(path=str(Path(shots) / f"{m}_{w}.png"), full_page=True)
                if pg.evaluate(UNFOLD_JS):
                    pg.wait_for_timeout(400)
                if w == 390:
                    o = pg.evaluate(OVERFLOW_JS)
                    if o["doc"] > o["vw"] or o["n"]:
                        overflow.append(f"{m}@390: document {o['doc']} px wide in {o['vw']}; {o['n']} elements past the edge: "
                                        + "; ".join(o["out"]))
                if basics is None:
                    basics = pg.evaluate(BASICS_JS)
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
    for part in (visits, language, experiments):
        plines, pbad = part(page_path)
        lines += plines
        bad += pbad
    return lines, bad


def visits(page_path):
    """6. «С прошлого визита» (criterion 2), counted by item ids, not dates:
    - a first visit counts the model's done_since_handoff ids (done now, not done in BACKLOG at the handoff commit);
    - a stored visit counts today's done ids minus the ids the page stored then (nt_hub_seen_done), under that date;
    - a reload in the same browser session keeps the reference;
    - with storage blocked the page renders without an error and counts the handoff set.
    The page stores only the visit date and the done ids."""
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri() + "#s1"
    sub = "() => document.querySelector('.hd p').textContent"
    num = "() => document.querySelector('[data-k=done_since]').dataset.v"
    out, bad = [], []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context()
        pg = ctx.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(uri)
        pg.wait_for_timeout(300)
        dsh = pg.evaluate("() => DATA.model.backlog.done_since_handoff")
        done = pg.evaluate("() => DATA.model.backlog.done_ids")
        first, n_first = pg.evaluate(sub), pg.evaluate(num)
        stored = pg.evaluate("() => ({...localStorage})")
        drop = done[-2:]       # pretend the last visit saw everything but the two newest done ids
        pg.evaluate("([ids]) => { localStorage.setItem('nt_hub_last_visit', '2026-11-28'); "
                    "localStorage.setItem('nt_hub_seen_done', JSON.stringify(ids)); sessionStorage.clear(); }",
                    [[i for i in done if i not in drop]])
        pg.reload()
        pg.wait_for_timeout(300)
        second, n_second = pg.evaluate(sub), pg.evaluate(num)
        pg.reload()
        pg.wait_for_timeout(300)
        third, n_third = pg.evaluate(sub), pg.evaluate(num)
        ctx.close()
        ctx = br.new_context()
        ctx.add_init_script("for (const k of ['localStorage', 'sessionStorage']) Object.defineProperty(window, k, "
                            "{get() { throw new Error('storage blocked'); }});")
        pg = ctx.new_page()
        perr = []
        pg.on("pageerror", lambda e: perr.append(str(e)))
        pg.goto(uri)
        pg.wait_for_timeout(300)
        blocked, n_blocked = pg.evaluate(sub), pg.evaluate(num)
        ctx.close()
        br.close()
    out.append("6. since the last visit, by item ids (criterion 2):")
    out.append(f"   handoff {dsh['commit']} ({dsh['date']}): done since then {dsh['ids']}")
    out.append(f"   first visit: '{first}', count {n_first}; stored keys {sorted(stored)}")
    out.append(f"   stored visit 2026-11-28 that saw all but {drop}: '{second}', count {n_second}; reload: '{third}', count {n_third}")
    out.append(f"   storage blocked: '{blocked}', count {n_blocked}; page errors {perr or 'none'}")
    for cond, msg in (("передачи смены" in first and int(n_first) == len(dsh["ids"]), "a first visit does not count the handoff set"),
                      (set(stored) <= {"nt_hub_last_visit", "nt_hub_seen_done"}, f"the page stores more than the visit: {sorted(stored)}"),
                      ("прошлого визита" in second and "28 ноября" in second and int(n_second) == len(drop),
                       "a stored visit does not count today's done ids minus the stored ones"),
                      ((third, n_third) == (second, n_second), "a reload in the same session moved the reference"),
                      ("передачи смены" in blocked and int(n_blocked) == len(dsh["ids"]) and not perr and not errs,
                       "the page fails, or does not count the handoff set, with storage blocked")):
        if not cond:
            bad.append("last visit: " + msg)
    out.append("   " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    return out, bad


# 7. the page is in Russian (criterion 12): no run of LATIN_RUN or more Latin-alphabet words in any visible text or tip.
# A word is Latin letters, possibly joined by single hyphens or slashes ("re-run", "cross-check", "fix/merge/push" are
# one word each, NT-353). A token with a digit, a dot, an underscore, `=`, `$`, or a hyphen or slash at its start or end
# or doubled (code, paths, ids, versions, flags) breaks a run, while the names in ALLOW (proper names and fixed terms the
# glossary defines), a slashed pair of them ("BTC/USDT") and one-letter labels are skipped: they neither count nor break
# a run. <pre> and <code> are code.
LATIN_RUN = 3
LATIN_WORD = r"[A-Za-z][A-Za-z'’]*(?:[-/][A-Za-z][A-Za-z'’]*)*"
ALLOW = {"PASS", "FAIL", "CI", "GPU", "AUC", "HAR", "MVP", "LR", "Opus", "Sonnet", "Haiku", "Binance", "BTC", "USDT",
         "GitHub", "Explore", "Claude", "TensorFlow", "Keras", "Plotly", "MIT", "OHLCV", "EWMA", "Holm", "STATUS",
         "DECISIONS", "BACKLOG", "ROADMAP", "RUNBOOK", "VISION", "README", "OPERATING_MODEL", "Optuna", "Spearman"}
LATIN_JS = r"""() => {
  const texts = [];
  const tw = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n; while ((n = tw.nextNode())) { const p = n.parentElement; if (!p || p.closest('script, style, pre, code, #tip')) continue;
    if (!p.getClientRects().length) continue; const t = n.textContent.trim(); if (t) texts.push(['text', t]); }
  // every tip: focus each element the chart kit made focusable and read the tip it opens
  const tip = document.getElementById('tip');
  for (const e of document.querySelectorAll('[tabindex]')) { tip.innerHTML = ''; e.dispatchEvent(new FocusEvent('focus'));
    const t = tip.innerText.trim(); if (t) texts.push(['tip', t]); e.dispatchEvent(new FocusEvent('blur')); }
  return texts; }"""


def latin_runs(text):
    """Runs of LATIN_RUN or more consecutive Latin-alphabet words in `text`."""
    import re
    runs, cur = [], []
    for tok in re.split(r"\s+", text):
        w = tok.strip("()[]{}«»\"',.:;!?—–·•…*")
        if w in ALLOW or re.fullmatch(r"[A-Za-z]", w) or ("/" in w and all(x in ALLOW for x in w.split("/"))):
            continue   # a name or a one-letter label is skipped: it neither counts nor breaks a run (qa-deep, round 2)
        word = len(w) > 1 and bool(re.fullmatch(LATIN_WORD, w))
        if word:
            cur.append(w)
            continue
        if len(cur) >= LATIN_RUN:
            runs.append(" ".join(cur))
        cur = []
    if len(cur) >= LATIN_RUN:
        runs.append(" ".join(cur))
    return runs


def language(page_path):
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri()
    found, n = [], 0
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        for w in WIDTHS:
            pg = br.new_page(viewport={"width": w, "height": 900})
            for m in MODULES:
                pg.goto(uri + "#" + m)
                pg.wait_for_timeout(350)
                if pg.evaluate(UNFOLD_JS):
                    pg.wait_for_timeout(400)
                for kind, t in pg.evaluate(LATIN_JS):
                    n += 1
                    for r in latin_runs(t):
                        found.append(f"{m}@{w} {kind}: '{r}' in '{t[:90]}'")
            pg.close()
        br.close()
    found = sorted(set(found))
    lines = [f"7. the page is in Russian: no run of {LATIN_RUN}+ Latin words in {n} visible texts and tips at 1440 and 390 px: "
             + ("PASS" if not found else f"FAIL ({len(found)})")] + ["   " + f for f in found[:40]]
    return lines, [f"English text: {f}" for f in found]


XP_OPEN = 6   # the template's XP_OPEN: the cards shown before the fold
XP_JS = r"""() => ({
  model: DATA.model.experiments.map(e => [e.study, e.seq, DATA.figs[e.study] ? DATA.figs[e.study].w : null]),
  cards: [...document.querySelectorAll('#screen section.pn .xh')].map(h => h.querySelector('b').textContent),
  titles: DATA.model.experiments.map(e => e.title),
  thumbs: [...document.querySelectorAll('#screen .thumb img')].map(i => [i.naturalWidth, Math.round(i.getBoundingClientRect().width)]),
  charts: [...document.querySelectorAll('#screen [id^=xs] svg, #screen [id^=xp] svg')].length})"""


def experiments(page_path):
    """8. «Эксперименты» (NT-389 criterion 2): every card of the model, newest first, a thumbnail and two material-line
    charts each; a thumbnail opens the figure at full size, and Escape closes it."""
    from playwright.sync_api import sync_playwright
    uri = Path(page_path).resolve().as_uri() + "#s11"
    out, bad = [], []
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1440, "height": 900})
        pg.goto(uri)
        pg.wait_for_timeout(500)
        # Chrome gives boxes to the content of a closed fold too, so the fold itself is asked, not the card's box
        shown = pg.evaluate("() => [...document.querySelectorAll('#screen .xh')].filter(h => !h.closest('details:not([open])')).length")
        if pg.query_selector("#screen .xold > summary"):
            pg.click("#screen .xold > summary")
            pg.wait_for_timeout(500)
        x = pg.evaluate(XP_JS)
        full = []
        for i in range(len(x["thumbs"])):
            pg.click(f"#screen .thumb[data-i='{i}']")
            pg.wait_for_timeout(150)
            full.append(pg.evaluate("() => [document.querySelector('#lb').classList.contains('on'), "
                                    "document.querySelector('#lbimg').naturalWidth, document.querySelector('#lborig').href]"))
            pg.keyboard.press("Escape")
            pg.wait_for_timeout(100)
            if pg.evaluate("() => document.querySelector('#lb').classList.contains('on')"):
                bad.append(f"experiments: Escape does not close the figure of card {i}")
        br.close()
    seqs = [s for _, s, _ in x["model"]]
    out.append(f"8. experiments: model {[(s, q) for s, q, _ in x['model']]}; {shown} cards before the fold is opened; cards "
               f"{x['cards']}; thumbnails "
               f"(natural, shown px) {x['thumbs']}; charts {x['charts']}; full size {[(o, w) for o, w, _ in full]}")
    for cond, msg in ((x["model"], "the model has no experiment cards"),
                      (seqs == sorted(seqs, reverse=True), f"the cards are not newest first: {seqs}"),
                      (shown == min(XP_OPEN, len(x["model"])), f"{shown} cards are open at first, not the newest {XP_OPEN}"),
                      (x["cards"] == x["titles"], f"the cards shown {x['cards']} are not the model's {x['titles']}"),
                      (len(x["thumbs"]) == len(x["model"]) and all(n > 0 and n > s for n, s in x["thumbs"]),
                       f"a card lacks its thumbnail, or the thumbnail is not smaller than the figure: {x['thumbs']}"),
                      (x["charts"] == 2 * len(x["model"]), f"{x['charts']} material-line charts for {len(x['model'])} cards"),
                      (all(o and w == m[2] and "/runs/experiments/" in h for (o, w, h), m in zip(full, x["model"])),
                       f"a thumbnail does not open its figure at full size: {full}")):
        if not cond:
            bad.append("experiments: " + msg)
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
