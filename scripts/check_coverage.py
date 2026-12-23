"""Per-package coverage gates (plan C1, NT-132).

    pytest --cov=neural_trade --cov-report=json:coverage.json -m "not gpu"
    python scripts/check_coverage.py coverage.json [--notice]

Exit 1 when:
- a gated package's line coverage is below its gate;
- a gated package has no file in the report (a moved or renamed package must not drop its gate silently);
- a package is in neither GATES nor UNGATED (a new package needs a gate or a stated reason for none).

A module directly under ``src/neural_trade`` (``cli.py``, ``__init__.py``) is its own unit, named with its ``.py``, and
needs a gate or a reason like a package (NT-447).

Gates are floors: raise them as the suite grows, never lower them to make a run pass. A new gate is set
2-3 points below what a real CI run measured. ``--notice`` also prints the table as a GitHub ``::notice``
annotation (readable through the public checks API, RUNBOOK "CI").
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

GATES = {                      # package under src/neural_trade -> minimum line coverage (%)
    "losses": 85, "evaluation": 85, "strategy": 85, "calibration": 80, "data": 75, "core": 95,
    "training": 50, "models": 50,
    # NT-132: 2-3 points below CI run 51170321534 (2026-12-23, sharded, combined): serving 78.0, indicators 97.1,
    # metrics 89.9, experiments 90.6, desk 97.2, notebook 90.4, registries 92.6, telemetry 96.8, utils 90.5,
    # visualization 92.0
    "serving": 75, "indicators": 94, "metrics": 87, "experiments": 88, "desk": 94, "notebook": 88,
    "registries": 90, "telemetry": 94, "utils": 88, "visualization": 89,
}

UNGATED: dict[str, str] = {    # package or top-level module -> why it has no gate
    "__init__.py": "import-time setup only (the CUDA DLL path, environment flags); no CI run has measured it on its own"
                   " yet (NT-447): set a gate 2-3 points below the first measurement",
    "cli.py": "the command-line entry points; no CI run has measured it on its own yet (NT-447): set a gate 2-3 points"
              " below the first measurement",
}


def package_of(path: str):
    """The package directly under ``neural_trade`` (``losses``), or the module file itself when it sits there
    (``cli.py``); None outside ``neural_trade``."""
    parts = Path(path).as_posix().split("/")
    if "neural_trade" not in parts:
        return None
    rest = parts[parts.index("neural_trade") + 1:]
    return rest[0] if rest else None


def measure(data: dict) -> dict[str, tuple[int, int]]:
    covered, total = defaultdict(int), defaultdict(int)
    for path, info in data["files"].items():
        pkg = package_of(path)
        if pkg is None:
            continue
        covered[pkg] += info["summary"]["covered_lines"]
        total[pkg] += info["summary"]["num_statements"]
    return {pkg: (covered[pkg], total[pkg]) for pkg in total}


def check(data: dict, gates: dict | None = None, ungated: dict | None = None) -> tuple[list[str], bool]:
    """The report lines and whether any check failed."""
    gates = GATES if gates is None else gates
    ungated = UNGATED if ungated is None else ungated
    found = measure(data)
    lines, failed = [], False
    for pkg in sorted(set(found) | set(gates)):
        gate = gates.get(pkg)
        if pkg not in found:
            lines.append(f"{'MISSING':8s} {pkg:15s}   -    no file in the report (gate {gate}%)")
            failed = True
            continue
        cov, tot = found[pkg]
        pct = 100.0 * cov / tot if tot else 100.0
        if gate is not None:
            status = "ok" if pct >= gate else "FAIL"
            note = f"(gate {gate}%)"
        elif pkg in ungated:
            status, note = "ungated", f"(ungated: {ungated[pkg]})"
        else:
            status, note = "UNLISTED", "(in neither GATES nor UNGATED of scripts/check_coverage.py)"
        failed |= status in ("FAIL", "UNLISTED")
        lines.append(f"{status:8s} {pkg:15s} {pct:5.1f}%  {note}")
    return lines, failed


def notice_line(data: dict, lines: list[str]) -> str:
    total = data.get("totals", {}).get("percent_covered")
    head = "line coverage per package" + ("" if total is None else f"; total {total:.3f}%")
    body = "\n".join([head] + lines)
    return "::notice title=coverage per package::" + body.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    notice = "--notice" in argv
    args = [a for a in argv if a != "--notice"]
    data = json.loads(Path(args[0] if args else "coverage.json").read_text(encoding="utf-8"))
    lines, failed = check(data)
    for line in lines:
        print(line)
    if notice:
        print(notice_line(data, lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
