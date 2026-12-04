"""NT-355: diff two count_ops.py results (totals and the per-op-type histograms).

    python compare_ops.py A.json B.json [C.json ...]

Prints, for train_step and test_step, each file's top / library / total op counts, then the op types whose count
changed between consecutive files (top-level and library separately), so each step of a change shows the ops it
removed or added.
"""
from __future__ import annotations

import json
import sys

#: Ops that launch no device kernel of their own (constants, function inputs, aliases, control-only nodes, variable
#: reads); the rest is the proxy for kernel launches, the cost D-010 says training is bound by.
NO_KERNEL = {"Const", "Placeholder", "Identity", "NoOp", "ReadVariableOp"}


def _kernels(step):
    return sum(v for k, v in step["total_by_type"].items() if k not in NO_KERNEL)


def main(paths):
    runs = [json.load(open(p, encoding="utf-8")) for p in paths]
    for step in ("train_step", "test_step"):
        print(f"== {step}")
        for r in runs:
            s = r[step]
            print(f"  {r['label']:38s} top {s['top_ops']:6d}  library {s['library_ops']:5d}  total {s['total_ops']:6d}"
                  f"  (kernel ops {_kernels(s):6d})")
        for a, b in zip(runs, runs[1:]):
            print(f"  -- {a['label']}  ->  {b['label']}: total {b[step]['total_ops'] - a[step]['total_ops']:+d},"
                  f" kernel ops {_kernels(b[step]) - _kernels(a[step]):+d}")
            for part in ("top_by_type", "library_by_type"):
                ta, tb = a[step][part], b[step][part]
                diff = {k: tb.get(k, 0) - ta.get(k, 0) for k in set(ta) | set(tb)}
                diff = {k: v for k, v in diff.items() if v}
                if diff:
                    items = sorted(diff.items(), key=lambda kv: (kv[1], kv[0]))
                    print(f"     {part[:-8]:8s} " + ", ".join(f"{k} {v:+d}" for k, v in items)
                          + f"   (net {sum(diff.values()):+d})")


if __name__ == "__main__":
    main(sys.argv[1:])
