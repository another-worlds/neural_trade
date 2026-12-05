"""The experiment cards of the hub's «Эксперименты» module (NT-389, D-084 reading 2): one card per study, with one
picture and its material line.

A card is `runs/experiments/<study>/card.json` (schema: docs/hub/schema/card.schema.json). It holds the study's Russian
title, its funnel stage and verdict, the figure, the REPORT, the headline arm and the benchmark (buy-and-hold), and for
every cost (0 and 10 bps per side) the KEY PATHS of the numbers in the study's results file: net Sharpe and P&L per
block, each as [point, low, high]. It holds no number of its own (D-074): `load(root)` reads every value from the results
file at build time.

A key path is dot-separated. A segment is a dict key (`arms`, `H-LONG`, `sharpe_c0`), a list index (`arms[3]`) or a
selector that picks the one list element whose fields equal the given values (`arms[arm=VT-net,band=0.1,cost_bps=0]`).

The build fails (SystemExit) on a card
- that does not validate against its schema, names another study than its folder, or repeats another card's `seq`;
- whose REPORT, results file or figure is missing;
- with a key path that is missing in the results file, ambiguous, or leads to something other than a finite number;
- whose interval does not hold its point (low <= point <= high);
- whose numbers do not match that file's records: every path of a line must show the line's cost (a record field
  `cost_bps`, or a key ending in `_c<cost>`), and every path must name its own arm (the arm's or the benchmark's name as a
  key or a selector value, or a record field `arm`); a path that reads another arm or another cost fails;
- whose numbers, rounded as the page shows them (Sharpe to 2 decimals, P&L in percent to 2 decimals), are not in the
  study's REPORT, to the digits shown (the REPORT is where the study states them);
- whose Russian texts hold a digit (numbers on the page come from files; ids such as NT-388 are names).
"""
import json
import math
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDIES = "runs/experiments"
SCHEMA = HERE / "schema" / "card.schema.json"
VERDICTS = ("lead", "win", "stopped", "reversed")
METRICS = {"sharpe": (1, 2), "pnl": (100, 2)}       # the page shows: value x scale, to this many decimals
REF = re.compile(r"\b(?:D|NT|H|R|MVP)-?\d+\b")
SEG = re.compile(r"^(?P<key>[^\[\]]*)(?:\[(?P<sel>[^\[\]]+)\])?$")
SRC_NUM = re.compile(r"(?<![\w])\d+(?:\.\d+)?")


def fail(card, msg):
    raise SystemExit(f"experiment card {card}: {msg}")


def _scalar(text):
    """A selector value as JSON when it parses (0.1, 10, true), else the string itself."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _segments(path):
    """Split a key path on the dots that are outside brackets (a selector may hold `band=0.1`)."""
    out, cur, depth = [], "", 0
    for ch in path:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "." and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def resolve(data, path):
    """The value at `path` and the records it passed through; raises KeyError with the reason when it is missing."""
    node, trail = data, []
    for seg in _segments(path):
        m = SEG.match(seg)
        if not m or (not m.group("key") and not m.group("sel")):
            raise KeyError(f"bad segment {seg!r}")
        key, sel = m.group("key"), m.group("sel")
        if key:
            if not isinstance(node, dict) or key not in node:
                raise KeyError(f"no key {key!r}")
            node = node[key]
        if sel is not None:
            if not isinstance(node, list):
                raise KeyError(f"{seg!r}: not a list")
            if re.fullmatch(r"-?\d+", sel.strip()):
                i = int(sel)
                if not -len(node) <= i < len(node):
                    raise KeyError(f"{seg!r}: index out of range")
                node = node[i]
            else:
                want = {}
                for part in sel.split(","):
                    if "=" not in part:
                        raise KeyError(f"{seg!r}: a selector is field=value")
                    k, v = part.split("=", 1)
                    want[k.strip()] = _scalar(v.strip())
                hits = [x for x in node if isinstance(x, dict) and all(k in x and x[k] == v for k, v in want.items())]
                if len(hits) != 1:
                    raise KeyError(f"{seg!r}: {len(hits)} elements match, not one")
                node = hits[0]
        if isinstance(node, dict):
            trail.append(node)
    return node, trail


def _names(path, trail, field):
    """The names a path shows for `field`: dict keys and selector values on the way, plus that field of every record."""
    out = set()
    for seg in _segments(path):
        m = SEG.match(seg)
        if m and m.group("key"):
            out.add(m.group("key"))
        if m and m.group("sel") and "=" in m.group("sel"):
            out |= {str(_scalar(p.split("=", 1)[1].strip())) for p in m.group("sel").split(",") if "=" in p}
    out |= {str(r[field]) for r in trail if field in r}
    return out


def _costs(path, trail):
    """The costs a path shows: `cost_bps` of a record on the way, or a key ending in _c<cost>."""
    out = {r["cost_bps"] for r in trail if isinstance(r.get("cost_bps"), (int, float))}
    for seg in _segments(path):
        m = re.search(r"_c(\d+)(?:\[|$)", seg)
        if m:
            out.add(int(m.group(1)))
    return out


def in_text(n, text):
    """Is the page number `n` ("0,78", "12") in `text`, rounded to the digits written (signs ignored)?"""
    found = SRC_NUM.findall(text)
    if "," not in n:
        return int(n) in {int(x) for x in found if "." not in x}
    q, d = float(n.replace(",", ".")), len(n.split(",")[1])
    return any(abs(abs(float(s)) - q) <= 0.5 * 10 ** -d + 1e-12 for s in found)


def shown(value, metric):
    """`value` as the page writes it, without the sign: "0,78" for a Sharpe of -0.7813, "0,75" for a P&L of 0.0075."""
    scale, d = METRICS[metric]
    return f"{abs(value * scale):.{d}f}".replace(".", ",")


def _schema_errors(card):
    from jsonschema import Draft202012Validator
    v = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    return ["/".join(str(p) for p in e.absolute_path) + ": " + e.message for e in v.iter_errors(card)]


def first_reported(root, rel):
    """The date of the commit that added the REPORT (git), or None when git cannot tell (a shallow clone, no repo)."""
    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%cs", "--", rel], cwd=root, capture_output=True,
                             text=True, encoding="utf-8", timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return out[-1] if out else None


def load_card(root, path):
    """One card: validated, every number read from its results file and checked; the record the hub's model keeps."""
    root, path = Path(root), Path(path)
    study = path.parent.name

    def rel(name):
        return f"{STUDIES}/{study}/{name}"
    where = rel("card.json")
    try:
        card = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        fail(where, f"not JSON: {e}")
    errs = _schema_errors(card)
    if errs:
        fail(where, "does not validate against card.schema.json:\n  " + "\n  ".join(errs))
    if card["study"] != study:
        fail(where, f"names the study {card['study']!r}, its folder is {study!r}")
    for key in ("report", "results", "figure"):
        if not (path.parent / card[key]).is_file():
            fail(where, f"its {key} {rel(card[key])} does not exist")
    for key, text in [("title", card["title"]), ("reason", card["reason"]), ("arm.ru", card["arm"]["ru"]),
                      ("benchmark.ru", card["benchmark"]["ru"])]:
        if re.search(r"\d", REF.sub(" ", text)):
            fail(where, f"{key} {text!r} holds a number; the card's numbers come from its results file (D-074)")
    data = json.loads((path.parent / card["results"]).read_text(encoding="utf-8"))
    report = (path.parent / card["report"]).read_text(encoding="utf-8")
    costs = [ln["cost_bps"] for ln in card["lines"]]
    if sorted(costs) != [0, 10]:
        fail(where, f"its lines are at costs {costs}; the material line is at 0 and at 10 bps per side (D-084 reading 2)")
    lines = []
    for ln in sorted(card["lines"], key=lambda x: x["cost_bps"]):
        out = {"cost_bps": ln["cost_bps"]}
        for who in ("arm", "benchmark"):
            name = card[who]["name"]
            rec = {}
            for metric in METRICS:
                paths = ln[who][metric]
                vals = []
                for part, p in zip(("point", "low", "high"), paths):
                    try:
                        v, trail = resolve(data, p)
                    except KeyError as e:
                        fail(where, f"{who} {metric} {part} at {ln['cost_bps']} bps: key path {p!r} is missing in "
                                    f"{card['results']}: {e}")
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        fail(where, f"key path {p!r} leads to {v!r}, not a finite number")
                    if ln["cost_bps"] not in _costs(p, trail):
                        fail(where, f"key path {p!r} does not read the {ln['cost_bps']} bps line of {card['results']} "
                                    f"(it shows costs {sorted(_costs(p, trail)) or 'none'})")
                    if name not in _names(p, trail, "arm"):
                        fail(where, f"key path {p!r} does not read the {who} {name!r} of {card['results']}")
                    vals.append(float(v))
                est, lo, hi = vals
                if not lo <= est <= hi:
                    fail(where, f"{who} {metric} at {ln['cost_bps']} bps: the interval [{lo}, {hi}] does not hold {est}")
                for part, v in zip(("point", "low", "high"), vals):
                    if not in_text(shown(v, metric), report):
                        fail(where, f"{who} {metric} {part} at {ln['cost_bps']} bps: {shown(v, metric)} (from "
                                    f"{paths[('point', 'low', 'high').index(part)]!r}) is not in {card['report']}; the "
                                    f"card's numbers do not match the study's")
                rec[metric] = {"est": est, "lo": lo, "hi": hi, "paths": list(paths)}
            out[who] = rec
        lines.append(out)
    return {"study": study, "item": card.get("item"), "seq": card["seq"], "stage": card["stage"],
            "verdict": card["verdict"], "title": card["title"], "reason": card["reason"],
            "date": first_reported(root, rel(card["report"])),
            "report": rel(card["report"]), "results": rel(card["results"]), "figure": rel(card["figure"]),
            "card": where, "arm": dict(card["arm"]), "benchmark": dict(card["benchmark"]), "lines": lines}


def load(root=REPO):
    """Every card under runs/experiments, newest first (by `seq`, the experiment's place in the D-084 loop)."""
    root = Path(root)
    cards = [load_card(root, p) for p in sorted((root / STUDIES).glob("*/card.json"))]
    seqs = [c["seq"] for c in cards]
    if len(set(seqs)) != len(seqs):
        raise SystemExit(f"experiment cards: a seq repeats in {seqs}")
    return sorted(cards, key=lambda c: -c["seq"])
