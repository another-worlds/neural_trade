"""Compare two identity_baseline.py outputs (base source against branch source): every scenario spec's spec hash,
settings hash, normalised spec, settings, cells (config hash and run name) and cell order, and every stored spec's
recomputed spec and settings hash, must be equal. Exit 0 when they all are.

    python identity_diff.py <base.json> <branch.json>
"""
import json
import sys

base = json.load(open(sys.argv[1], encoding="utf-8"))
branch = json.load(open(sys.argv[2], encoding="utf-8"))
diffs = []
if set(base["scenarios"]) != set(branch["scenarios"]):
    diffs.append(f"scenario files differ: {sorted(set(base['scenarios']) ^ set(branch['scenarios']))}")
n_cells = 0
for name in sorted(set(base["scenarios"]) & set(branch["scenarios"])):
    a, b = base["scenarios"][name], branch["scenarios"][name]
    for key in ("error", "spec_hash", "settings_hash", "to_dict", "settings", "cells", "cell_order"):
        if a.get(key) != b.get(key):
            diffs.append(f"{name}: {key} differs")
    n_cells += len(a.get("cells", {}))
if set(base["stored"]) != set(branch["stored"]):
    diffs.append(f"stored spec files differ: {sorted(set(base['stored']) ^ set(branch['stored']))}")
def error_of(entry):
    # A file that is not a spec fails on both sources; its message lists the known keys, which the branch extends
    # (seeds_by_fold, lambda_calibration). Compare the message without that list.
    err = entry.get("error")
    return err.split("; known: ")[0] if err else err


n_errors = 0
for name in sorted(set(base["stored"]) & set(branch["stored"])):
    a, b = base["stored"][name], branch["stored"][name]
    n_errors += "error" in a
    for key in ("spec_hash", "settings_hash"):
        if a.get(key) != b.get(key):
            diffs.append(f"{name}: {key} differs ({a.get(key)!r} -> {b.get(key)!r})")
    if error_of(a) != error_of(b):
        diffs.append(f"{name}: error differs ({a.get('error')!r} -> {b.get('error')!r})")
print(f"base source {base['source']}\nbranch source {branch['source']}")
print(f"{len(base['scenarios'])} scenario specs, {n_cells} cells; {len(base['stored'])} stored specs compared "
      f"({n_errors} of them not specs on the base source: compared by their error without its list of known keys)")
if diffs:
    print(f"{len(diffs)} DIFFERENCES:")
    for d in diffs:
        print("  " + d)
    sys.exit(1)
print("IDENTICAL: every spec hash, settings hash, normalised spec, settings, cell, config hash, run name and cell "
      "order, and every stored spec's recomputed hashes")
