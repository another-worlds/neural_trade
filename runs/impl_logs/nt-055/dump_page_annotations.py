"""Print every annotation (title, message) of a saved CI run page: python dump_page_annotations.py PAGE.html"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import ci_shards  # noqa: E402

anns = ci_shards.page_annotations(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"# {len(anns)} annotations")
for title, msg in anns:
    print(f"== {title}\n{msg}\n")
