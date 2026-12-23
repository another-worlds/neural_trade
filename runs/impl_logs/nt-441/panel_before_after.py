"""NT-441 round 2: the comparator and the control panel's verdict view (``panel_compare.result_html``) before
(c8ad9125, the head QA checks) and after this round, on every stored comparison of a checkout.

For each stored result (``runs/compares/*/result.json`` and ``runs/<store>/compares/*/result.json``):
- ``comparator equal``: c8ad9125's comparator and this branch's, recomputing the comparison from the checkout's run
  files, give the same ``result.json`` text and the same ``report.md`` (this round moved report.md's two new sections
  into functions the panel shares, and changed no output);
- ``stored view``: both versions render the stored file (no new fields) with its ``report.md``; the HTML must be equal
  byte for byte;
- ``recomputed``: the comparison recomputed by this branch's comparator from the checkout's run files (its registration
  sidecar redirected to a scratch copy, nothing written into the checkout), as ``result.json`` stores it, rendered by
  this branch: the old view of the same result without the three new keys plus the two new parts, and nothing else
  (``pure insertion``); the new parts' text is printed for the comparisons with a supersede record.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/panel_before_after.py <checkout> <scratch> \
        <c8ad9125 panel_compare.py> <c8ad9125 comparator.py>
"""
from __future__ import annotations

import html
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

NEW_KEYS = ("superseded", "break_even_correlation", "folds_share")


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def text_of(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def main(checkout: str, scratch: str, base: str, base_comparator: str) -> int:
    checkout, scratch = Path(checkout).resolve(), Path(scratch).resolve()
    import neural_trade.experiments.comparator as C
    import neural_trade.notebook.panel_compare as new

    old = load(Path(base), "nt441_panel_compare_base")
    old_c = load(Path(base_comparator), "nt441_comparator_c8ad9125")

    def redirect(mod, tag):
        def sidecar(spec):
            stored = checkout / spec.root / "compares" / spec.name / "registration.json"
            target = scratch / "panel" / tag / Path(spec.root).as_posix().replace("/", "__").replace(":", "") / \
                spec.name / "registration.json"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                if stored.is_file():
                    shutil.copyfile(stored, target)
            return target
        mod._registration_path = sidecar

    redirect(C, "new")
    redirect(old_c, "old")
    os.chdir(checkout)
    results = sorted(Path("runs").glob("compares/*/result.json")) + sorted(Path("runs").glob("*/compares/*/result.json"))
    print(f"checkout {checkout}; base panel_compare {base}; {len(results)} stored comparisons\n")
    print("| stored result | comparator equal | stored view equal | recomputed: new keys | pure insertion | records |")
    print("|---|---|---|---|---|---|")
    bad, shown = 0, []
    def rebuild(mod, doc):
        spec = mod.CompareSpec.from_dict(doc["spec"])
        reg = doc.get("registration") or {}
        spec.registered_utc_effective = reg.get("effective") or spec.registered_utc
        spec.registered_utc_source = reg.get("source") or "declared"
        return spec

    for p in results:
        doc = json.loads(p.read_text(encoding="utf-8"))
        spec = rebuild(C, doc)
        same = old.result_html(doc, spec, p.parent) == new.result_html(doc, spec, p.parent)
        res = C.compare(spec)
        res_old = old_c.compare(rebuild(old_c, doc))
        res.generated_utc = res_old.generated_utc = doc.get("generated_utc")
        equal = (json.dumps(res.to_dict(), indent=2, default=str) == json.dumps(res_old.to_dict(), indent=2, default=str)
                 and res.to_markdown() == res_old.to_markdown())
        fresh = json.loads(json.dumps(res.to_dict(), default=str))
        plain = {k: v for k, v in fresh.items() if k not in NEW_KEYS}
        before = old.result_html(plain, spec)
        page = new.result_html(fresh, spec)
        sup = C.superseded_markdown(fresh["superseded"])
        dep = C.fold_dependence_markdown(fresh["break_even_correlation"], fresh["folds_share"])
        expect = before
        if dep:
            expect = expect.replace("<br>registered", "<br>" + new._report_md_html(dep) + "<br>registered", 1)
        if sup:
            expect = new._report_md_html(sup) + "<br>" + expect
        pure = page == expect
        bad += (not same) or (not pure) or (not equal)
        keys = ", ".join(k for k in NEW_KEYS if fresh.get(k))
        print(f"| {p.as_posix()} | {'yes' if equal else 'NO'} | {'yes' if same else 'NO'} | {keys or 'none'} | "
              f"{'yes' if pure else 'NO'} | {len(fresh['superseded'])} |")
        if fresh["superseded"]:
            shown.append((p, new._report_md_html(sup), new._report_md_html(dep)))
    for p, sup_html, dep_html in shown:
        print(f"\n## {p.as_posix()} (recomputed): the view's new parts, as text")
        print("  " + text_of(sup_html))
        print("  " + text_of(dep_html))
    print(f"\n{bad} comparison(s) whose comparator output or stored view changed, or whose recomputed view is not the "
          "old view plus the new parts")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
