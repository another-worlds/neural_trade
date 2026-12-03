"""NT-353: screenshots of the s1 tiles, the s10 first-task tip and the s6 calls panel at 390 and 1440 px.

    D:/Разобрать/nt/desk_venv/Scripts/python.exe runs/impl_logs/nt-353/tips_shots.py docs/hub/out/hub.html <out_dir>
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

uri = Path(sys.argv[1]).resolve().as_uri()
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True)
    for w in (390, 1440):
        pg = br.new_page(viewport={"width": w, "height": 900})
        pg.goto(uri + "#s1")
        pg.wait_for_timeout(400)
        pg.locator(".g4").first.screenshot(path=str(out / f"s1_tiles_{w}.png"))
        pg.goto(uri + "#s10")
        pg.wait_for_timeout(400)
        e = pg.locator("#ftrule")
        e.scroll_into_view_if_needed()
        e.tap() if False else e.click()
        pg.wait_for_timeout(200)
        pg.screenshot(path=str(out / f"s10_ftip_{w}.png"))
        pg.goto(uri + "#s6")
        pg.wait_for_timeout(400)
        c = pg.locator("#calls6")
        if c.count():
            c.locator("xpath=..").screenshot(path=str(out / f"s6_calls_{w}.png"))
        pg.close()
    br.close()
