"""Keep the shared "План и история" Sheet and the hub build in step without overwriting the owner's edits.

The Sheet is maintained by the owner and the lead together (owner request 2026-12-02). Three tables:
- Функции: section, feature, status, version, what, items (A:F, header in row 1);
- Версии: id, name, when, what changed (A:D);
- Впереди: task, status, what it gives (A:C).

First `readSheets`: data/sheet_pushed.json records the revision our last push left.

- **The revision has not moved** (nobody edited the Sheet since our push):

      python docs/hub/scripts/sheet_sync.py payload
          Writes out/sheet_payload.json from the build against the pushed state (whole tables that changed).

- **The revision moved** (the owner edited it): read the three tables with `readCells` (ranges A1:F400, A1:D100,
  A1:C100), save the `rows` objects into one JSON file {"Функции": {...}, "Версии": {...}, "Впереди": {...}}, then

      python docs/hub/scripts/sheet_sync.py check <that file>
          Compares each cell with what was last pushed and with the new build (out/plan_rows.json). A cell that
          differs from both is an owner edit not yet merged: it is listed and the script exits 2. The lead brings it
          into content.py (or the backlog), rebuilds and runs check again. With no unmerged edits it writes the payload.

Right before sending, check that the payload was made from the build as it is now (NT-347: a payload written before the
final build must not be sent):

    python docs/hub/scripts/sheet_sync.py verify
        Exits 2 when out/plan_rows.json changed after the payload was written; run payload (or check) again then.

Send the payload with `update` (set "base" to the Sheet's revision), then record what landed (it makes the same check
first, because it records the present build's rows):

    python docs/hub/scripts/sheet_sync.py mark-pushed <the revision the update returned>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUB = HERE.parent
PUSHED = HUB / "data" / "sheet_pushed.json"
BUILD = HUB / "out" / "plan_rows.json"
PAYLOAD = HUB / "out" / "sheet_payload.json"
PAYLOAD_BUILD = HUB / "out" / "sheet_payload.build"    # the sha256 of the build the payload was made from

SHEETS = {"Функции": 6, "Версии": 4, "Впереди": 3}
STATUS_COL = {"Функции": "C", "Впереди": "B"}
STATUS_OPTIONS = [{"label": "готово", "color": {"kind": "standard", "hue": "green", "shade": 200}},
                  {"label": "в работе", "color": {"kind": "standard", "hue": "blue", "shade": 200}},
                  {"label": "стоит", "color": {"kind": "standard", "hue": "red", "shade": 200}},
                  {"label": "в планах", "color": {"kind": "standard", "hue": "gray", "shade": 200}}]
COLS = "ABCDEF"


def _cell(v):
    """A cell for writeCells: an empty string becomes null (clear), anything else is written as it is."""
    return None if v == "" else v


def build_hash():
    """The sha256 of the built rows (out/plan_rows.json), line endings aside."""
    return hashlib.sha256(BUILD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    """Exit 2 when the payload was made from another build than the present one, or its build is not recorded."""
    made = PAYLOAD_BUILD.read_text(encoding="utf-8").strip() if PAYLOAD_BUILD.exists() else None
    if made != build_hash():
        print("the payload was not made from the present build (out/plan_rows.json): run payload or check again, then send")
        sys.exit(2)
    print("the payload matches the present build")


def build_tables():
    b = json.loads(BUILD.read_text(encoding="utf-8"))
    return {
        "Функции": [[r["section"], r["feature"], r["status"], r["version"], r["what"], r["items"]] for r in b["rows"]],
        "Версии": [[v["id"], v["name"], v["when"], v["text"]] for v in b["versions"]],
        "Впереди": [[u["name"], u["status"], u["what"]] for u in b["upcoming"]],
    }


def norm(v):
    if v is None:
        return ""
    if isinstance(v, dict):  # a formula or a typed value from readCells
        v = v.get("value", "")
    return str(v).strip()


def from_read(rows, ncol):
    """readCells `rows` ({"1": [...], "2": [...]}) to a list of data rows (header dropped), padded to ncol."""
    out = []
    last = max((int(k) for k in rows), default=1)
    for i in range(2, last + 1):
        r = rows.get(str(i), [])
        out.append([norm(x) for x in (list(r) + [""] * ncol)[:ncol]])
    while out and not any(out[-1]):
        out.pop()
    return out


def check(read_path):
    read = json.loads(Path(read_path).read_text(encoding="utf-8"))
    pushed = json.loads(PUSHED.read_text(encoding="utf-8")) if PUSHED.exists() else None
    build = build_tables()
    unmerged = []
    for name, ncol in SHEETS.items():
        now = from_read(read[name], ncol)
        new = [[norm(x) for x in r] for r in build[name]]
        old = [[norm(x) for x in r] for r in pushed[name]] if pushed else now
        for i in range(max(len(now), len(old), len(new))):
            for j in range(ncol):
                cur = now[i][j] if i < len(now) else ""
                was = old[i][j] if i < len(old) else ""
                will = new[i][j] if i < len(new) else ""
                if cur != was and cur != will:
                    unmerged.append(f"{name}!{COLS[j]}{i + 2}: in the Sheet {cur!r}; last pushed {was!r}; build {will!r}")
    if unmerged:
        print("Owner edits not merged into content.py or the backlog yet:")
        print("\n".join("  " + u for u in unmerged))
        sys.exit(2)
    write_payload({name: from_read(read[name], ncol) for name, ncol in SHEETS.items()}, build)


def write_payload(current, build):
    """Edits that turn `current` (the Sheet as it is) into `build`: every table that changed is written whole.

    An empty cell is written as null: the Sheet refuses "" over a filled cell (2026-12-03, `emptyText`), which happens
    whenever inserted rows shift a filled cell under an empty one."""
    edits, changed = [], 0
    for name, ncol in SHEETS.items():
        rows, now = build[name], current[name]
        cells = [(i, j) for i in range(max(len(rows), len(now))) for j in range(ncol)
                 if (norm(rows[i][j]) if i < len(rows) else "") != (now[i][j] if i < len(now) else "")]
        if not cells:
            continue
        changed += len(cells)
        if len(rows) == len(now) and len(cells) <= 40:  # a few cells: write just those, so the page marks only them
            for i, j in cells:
                edits.append({"kind": "writeCells", "sheet": name, "topLeft": f"{COLS[j]}{i + 2}",
                              "rows": [[_cell(rows[i][j])]]})
            continue
        edits.append({"kind": "writeCells", "sheet": name, "topLeft": "A2", "rows": [[_cell(c) for c in r] for r in rows]})
        if len(now) > len(rows):  # rows the build no longer has: clear them (only reached when nothing is unmerged)
            edits.append({"kind": "writeCells", "sheet": name, "topLeft": f"A{len(rows) + 2}",
                          "rows": [[None] * ncol for _ in range(len(now) - len(rows))]})
        if name in STATUS_COL and len(rows) != len(now):
            c = STATUS_COL[name]
            edits.append({"kind": "makeDropdown", "sheet": name, "range": f"{c}2:{c}{len(rows) + 1}",
                          "options": STATUS_OPTIONS})
    PAYLOAD_BUILD.write_text(build_hash() + "\n", encoding="utf-8")
    if not edits:
        PAYLOAD.unlink(missing_ok=True)     # an older payload must not be sent in its place
        print("the Sheet already matches the build; nothing to send")
        return
    PAYLOAD.write_text(json.dumps({"kind": "applyEdits", "base": None, "edits": edits}, ensure_ascii=False),
                       encoding="utf-8")
    print(f"{changed} cells change in {len(edits)} edits; payload: {PAYLOAD.relative_to(HUB.parents[1])} (set base)")


def payload_from_pushed():
    pushed = json.loads(PUSHED.read_text(encoding="utf-8"))
    current = {name: [[norm(x) for x in r] for r in pushed[name]] for name in SHEETS}
    print(f"assuming the Sheet is unchanged since revision {pushed.get('revision')} (check it with readSheets)")
    write_payload(current, build_tables())


def mark_pushed(revision):
    verify()
    PUSHED.parent.mkdir(parents=True, exist_ok=True)
    PUSHED.write_text(json.dumps({"revision": revision, **build_tables()}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print(f"recorded the build's rows as pushed at revision {revision}: {PUSHED.relative_to(HUB.parents[1])}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "mark-pushed":
        mark_pushed(int(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "payload":
        payload_from_pushed()
    elif len(sys.argv) == 2 and sys.argv[1] == "verify":
        verify()
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        raise SystemExit(__doc__)
