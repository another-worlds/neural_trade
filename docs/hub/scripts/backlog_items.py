"""Read docs/BACKLOG.md and docs/ROADMAP.md into data/backlog_items.json for the project hub.

Per item: id, title, status (done, in-progress, todo, blocked, dropped), the first date in its status line,
priority, type, role, and the ROADMAP sections that name it. The hub's curated feature map
(docs/hub/content.py) links features to these ids, so a feature's status follows the backlog at every rebuild.

    C:/Users/Step/miniforge3/envs/nt/python docs/hub/scripts/backlog_items.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def parse_backlog(text=None):
    """The items of a BACKLOG text: today's docs/BACKLOG.md, or an older one (`git show <commit>:docs/BACKLOG.md`)."""
    if text is None:
        text = (REPO / "docs" / "BACKLOG.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^### (NT-\d+)\b", text)
    items = {}
    for i in range(1, len(parts) - 1, 2):
        nt, body = parts[i], parts[i + 1]
        title = re.search(r"\*\*(.+?)\*\*", body)
        st = re.search(r"\*\*status:\*\*\s*([^\n]*)", body)
        prio = re.search(r"\*\*priority / type / role:\*\*\s*([^\n]*)", body)
        status_line = st.group(1).strip() if st else ""
        word = re.match(r"(done|in-progress|todo|blocked|dropped|owner)", status_line)
        date = re.search(r"(20\d\d-\d\d-\d\d)", status_line)
        p = [x.strip() for x in prio.group(1).split("/")] if prio else []
        items[nt] = {"id": nt, "title": title.group(1).strip() if title else "", "status": word.group(1) if word else "?",
                     "date": date.group(1) if date else None, "status_line": status_line[:200],
                     "priority": p[0] if p else None, "type": p[1] if len(p) > 1 else None, "role": p[2] if len(p) > 2 else None}
    return items


def roadmap_sections():
    text = (REPO / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
    out = {}
    for head, body in re.findall(r"(?m)^## (.+?)\n(.*?)(?=^## |\Z)", text, re.S):
        out[head.strip()] = sorted(set(re.findall(r"NT-\d+", body)))
    return out


def main():
    items = parse_backlog()
    sections = roadmap_sections()
    for head, ids in sections.items():
        for nt in ids:
            if nt in items:
                items[nt].setdefault("roadmap", []).append(head)
    out = HERE.parent / "data" / "backlog_items.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"items": items, "roadmap": sections}, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {}
    for it in items.values():
        counts[it["status"]] = counts.get(it["status"], 0) + 1
    print(f"{len(items)} items: {counts}")
    for head, ids in sections.items():
        st = [items[i]["status"] for i in ids if i in items]
        if st:
            print(f"  {head[:70]:70s} " + ", ".join(f"{s} {st.count(s)}" for s in sorted(set(st))))


if __name__ == "__main__":
    main()
