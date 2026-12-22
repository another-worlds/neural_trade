"""Print every annotation (title, location, message) of a saved CI run page:
python dump_page_annotations.py PAGE.html  (the page: https://github.com/<repo>/actions/runs/<id>, no auth)"""
import html
import re
import sys
from pathlib import Path

PAT = re.compile(r"<strong>(.*?)</strong>(.*?)</a>.*?annotation-message\.annotationContainer[^>]*>\s*<div>(.*?)</div>", re.S)
page = Path(sys.argv[1]).read_text(encoding="utf-8")
found = PAT.findall(page)
print(f"# {len(found)} annotations")
for title, where, msg in found:
    where = " ".join(html.unescape(where).split())
    print(f"== {html.unescape(title).strip().rstrip(':')}" + (f"   [file: {where}]" if where else ""))
    print(html.unescape(msg) + "\n")
