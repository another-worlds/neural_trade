"""NT-445: every difference between the boards of 54f1cc5f (before, nt-168 as QA'd) and nt-445 (after).

Two comparisons, so each allowed change is checked on its own:
  1. before  vs  after with criterion 5 switched off (after_noshort.json). Allowed, stripped from the AFTER side:
       M  "; matched by run id and time order: no predictions hash recorded" / "; matched by predictions hash" after
          a rescore's configuration id (criterion 1: which rule matched);
       W  "(the cell's: " -> "(the cells': " in the cost column's random-null note (criterion 6).
     The rest must be equal: every row field and number, the spec, the whole Markdown. Refusals (new bar-size or
     hash rules) would show in the Markdown header and count as OTHER.
  2. after_noshort  vs  after: the only allowed difference is inside the guard-rails cell of a row whose status
     guard-rail carries a failure (criterion 5); the row records (guard_rails) must be equal.
Exit 1 on any OTHER."""
import json
import re
import sys

S = "D:/Разобрать/nt/nt_scratch_1223/nt-445/"
b = json.load(open(S + "before.json", encoding="utf-8"))["boards"]
n = json.load(open(S + "after_noshort.json", encoding="utf-8"))["boards"]
a = json.load(open(S + "after.json", encoding="utf-8"))["boards"]
RULE = re.compile(r"; matched by (run id and time order: no predictions hash recorded|predictions hash)\)")
OLD_W, NEW_W = "(the cell's: ", "(the cells': "


def strip(text, kinds):
    if RULE.search(text):
        kinds.add("M")
        text = RULE.sub(")", text)
    return text


def norm_w(text, kinds, side_after):
    # before used "the cell's" in the cost column only; after uses "the cells'" everywhere
    if not side_after and OLD_W in text:
        kinds.add("W")
        text = text.replace(OLD_W, NEW_W)
    return text


other, out = [], {}
for name in sorted(set(b) | set(n)):
    kinds = set()
    if name not in b or name not in n:
        other.append(f"{name}: board only on one side")
        continue
    if "error" in b[name] or "error" in n[name]:
        if b[name] != n[name]:
            other.append(f"{name}: error {b[name].get('error')!r} -> {n[name].get('error')!r}")
        out[name] = "error"
        continue
    rb = {r["configuration"]: r for r in b[name]["rows"]}
    rn = {r["configuration"]: r for r in n[name]["rows"]}
    if set(rb) != set(rn):
        other.append(f"{name}: rows differ")
    for c in rb:
        x, y = dict(rb[c]), dict(rn.get(c, {}))
        x["cost_text"] = norm_w(x.get("cost_text", ""), kinds, False)
        y["cost_text"] = strip(y.get("cost_text", ""), kinds)
        x["guard_rails"] = [[g[0], g[1], norm_w(strip(g[2], set()), kinds, False)] for g in x.get("guard_rails", [])]
        y["guard_rails"] = [[g[0], g[1], strip(g[2], kinds)] for g in y.get("guard_rails", [])]
        for k in sorted(set(x) | set(y)):
            if x.get(k) != y.get(k):
                other.append(f"{name}/{c}.{k}: {x.get(k)!r} -> {y.get(k)!r}")
    if b[name].get("spec") != n[name].get("spec"):
        other.append(f"{name}: spec")
    mb = norm_w(b[name]["markdown"], kinds, False)
    mn = strip(n[name]["markdown"], kinds)
    if mb != mn:
        lb, ln = mb.splitlines(), mn.splitlines()
        diffs = [(i, u, v) for i, (u, v) in enumerate(zip(lb, ln)) if u != v][:3]
        other.append(f"{name}: markdown differs ({len(lb)} vs {len(ln)} lines) {[(i, u[:300], v[:300]) for i, u, v in diffs]}")
    # 2. criterion 5 alone
    ra = {r["configuration"]: r for r in a[name]["rows"]}
    for c in rn:
        if rn[c] != ra.get(c):
            other.append(f"{name}/{c}: a row record changed with criterion 5")
    # the full status detail (noshort) and the short one (after) both become a placeholder; the rest must be equal
    mn5, ma5 = n[name]["markdown"], a[name]["markdown"]
    for r in n[name]["rows"]:
        for g in r.get("guard_rails", []):
            if g[0] == "status" and g[2] in mn5 and "(shortened: the whole text" in ma5:
                mn5 = mn5.replace(f"status FAIL ({g[2]})", "status FAIL (<X>)")
    ma5, k = re.subn(r"status FAIL \((?:failed|incomplete): [^\n]*?\(shortened: the whole text is in each cell's "
                     r"result\.json and in the picture's hover\)\)", "status FAIL (<X>)", ma5)
    if k:
        kinds.add("S")
    if mn5 != ma5:
        other.append(f"{name}: criterion 5 changed more than the failed rows' status text")
    out[name] = "".join(sorted(kinds))
groups = {}
for k, ns in out.items():
    groups.setdefault(ns, []).append(k)
for k, ns in sorted(groups.items()):
    print(f"[{k}] {len(ns)} boards: {', '.join(ns)}")
print(f"OTHER: {len(other)}")
for o in other:
    print("  ", str(o)[:900])
# the failed rows' cells, before and after, for the report
for name in sorted(a):
    if "error" in a[name]:
        continue
    if n[name]["markdown"] != a[name]["markdown"]:
        for line in a[name]["markdown"].splitlines():
            if "(shortened: the whole text" in line:
                cell = re.search(r"status FAIL \((?:failed|incomplete): [^\n]*?hover\)\)", line).group(0)
                print(f"S {name}: {cell}")
        print(f"S {name}: Markdown {len(n[name]['markdown'].splitlines())} -> "
              f"{len(a[name]['markdown'].splitlines())} lines (the traceback's line breaks no longer split the table)")
sys.exit(1 if other else 0)
