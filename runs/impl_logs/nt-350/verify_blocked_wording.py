"""Criterion 11 and the s5 subtitle: how NT-336 (blocked, waits for G) reads in the 390 px cards and the 1440 px tips."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

u = Path(sys.argv[1]).resolve().as_uri()
TIPS = r"""() => { const tip = document.getElementById('tip'), out = [];
  for (const e of document.querySelectorAll('#screen [tabindex]')) { e.dispatchEvent(new FocusEvent('focus'));
    if (tip.innerText.includes('NT-336')) out.push(tip.innerText.split('\n').join(' | ')); }
  return out; }"""
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 390, "height": 900})
    pg.goto(u + "#s2")
    pg.wait_for_timeout(400)
    cards = pg.eval_on_selector_all(".cd", "es => es.map(e => e.innerText.split('\\n').join(' | '))")
    print("390 px cards:", [c for c in cards if "NT-336" in c or "NT-308" in c])
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    for m in ("s1", "s2", "s5"):
        pg.goto(u + "#" + m)
        pg.wait_for_timeout(400)
        print(f"{m} 1440 tips with NT-336:", sorted(set(pg.evaluate(TIPS))))
    pg.goto(u + "#s5")
    pg.wait_for_timeout(300)
    print("s5 subtitle:", repr(pg.inner_text(".hd p")))
    b.close()
