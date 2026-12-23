"""Repair round 1: every difference between the boards of e2a37c5f (before) and the fixed branch (after).
The allowed changes are stripped from the AFTER board; the result must equal the BEFORE board exactly, numbers,
rows and Markdown. Allowed:
  H  the cost-profile column's header text;
  R  " [r]" after the ranking value of a rescore-fed row;
  N  " (random null of ... rescored cell(s))" after the random-null percentile and in the beat_random_null rail;
  E  the note explaining [r] (and the "Notes:" block it opens when the board had no notes);
  F  the new row field rescore_null.
Prints per board which of these appear, and every remaining difference (OTHER). Exit 1 on any OTHER."""
import json
import re
import sys

S = "D:/Разобрать/nt/nt_scratch_1223/nt-168/"
b = json.load(open(S + "r1_before.json", encoding="utf-8"))["boards"]
a = json.load(open(S + "r1_after.json", encoding="utf-8"))["boards"]
OLD_H = "cost profile of the stored net Sharpe"
NEW_H = "cost profile of the net Sharpe (stored, or a recorded rescore's [r])"
NULL = re.compile(r" \(random null of [^()]*\([^()]*\) in \d+ of \d+ rescored cells?\)")
MARK = " [r]"
NOTE = re.compile(r"^- \[r\] marks a row.*$", re.M)


def strip_md(md, kinds):
    if NEW_H in md:
        kinds.add("H")
    md = md.replace(NEW_H, OLD_H)
    if NOTE.search(md):
        kinds.add("E")
        md = NOTE.sub("", md)
        md = re.sub(r"\nNotes:\n\n+", "\n", md) if re.search(r"Notes:\n\n+(?!- )", md) else md
        md = re.sub(r"\n\n\n+", "\n\n", md)
    if NULL.search(md):
        kinds.add("N")
        md = NULL.sub("", md)
    if MARK + " |" in md:
        kinds.add("R")
        md = md.replace(MARK + " |", " |")
    return md


other, out = [], {}
for name in sorted(b):
    kinds = set()
    rb = {r["configuration"]: r for r in b[name]["rows"]}
    ra = {r["configuration"]: r for r in a[name]["rows"]}
    if set(rb) != set(ra):
        other.append(f"{name}: rows differ")
    for c in rb:
        x, y = dict(rb[c]), dict(ra.get(c, {}))
        if "rescore_null" in y and "rescore_null" not in x:
            if y["rescore_null"]:
                kinds.add("F")
            y.pop("rescore_null")
        if "guard_rails" in y:
            rails = []
            for g in y["guard_rails"]:
                g = list(g)
                if g[0] == "beat_random_null" and NULL.search(g[2]):
                    kinds.add("N")
                    g[2] = NULL.sub("", g[2])
                rails.append(g)
            y["guard_rails"] = rails
        for k in sorted(set(x) | set(y)):
            if x.get(k) != y.get(k):
                other.append(f"{name}/{c}.{k}: {x.get(k)!r} -> {y.get(k)!r}")
    if b[name].get("spec") != a[name].get("spec"):
        other.append(f"{name}: spec")
    mb, ma = b[name]["markdown"], strip_md(a[name]["markdown"], kinds)
    if mb.strip() != ma.strip():
        la, lb = ma.strip().splitlines(), mb.strip().splitlines()
        diffs = [(i, u, v) for i, (u, v) in enumerate(zip(lb, la)) if u != v][:3]
        other.append(f"{name}: markdown differs ({len(lb)} vs {len(la)} lines) {diffs}")
    out[name] = "".join(sorted(kinds))
groups = {}
for n, k in out.items():
    groups.setdefault(k, []).append(n)
for k, ns in sorted(groups.items()):
    print(f"[{k}] {len(ns)} boards: {', '.join(ns)}")
print(f"OTHER: {len(other)}")
for o in other:
    print("  ", str(o)[:600])
sys.exit(1 if other else 0)
