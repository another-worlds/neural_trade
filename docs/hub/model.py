"""The hub's data model (NT-349, phase P0 of the hub redesign, D-079): one validated JSON that every hub module reads.

`build_model(repo_root)` reads repository files only (D-074: numbers come from files, never typed by hand):

- docs/STATUS.md, docs/BACKLOG.md (through scripts/backlog_items.py, as data/backlog_items.json), docs/DECISIONS.md,
  docs/ROADMAP.md, docs/OPERATING_MODEL.md, configs/default.yaml, .claude/skills/research/SKILL.md;
- the frontmatter of .claude/agents/*.md (each agent role's model and effort);
- docs/hub/content.py (the Russian texts of the questions, the network passports), docs/hub/roles.json,
  docs/hub/delegation.json and its log;
- `git ls-files runs` (run directories per week) and `git rev-parse HEAD` (the build commit);
- the experiment cards `runs/experiments/*/card.json` with their studies' results files and REPORTs (cards.py, NT-389);
- .claude/agent_ledger.jsonl when it exists (it is local and gitignored; absent in CI, and the model says so).

`validate(model)` checks every record against its JSON Schema (draft 2020-12, docs/hub/schema/) and returns the errors;
with `repo_root` it also checks that every tolerance's quoted source line is in its file and holds the limit.

    C:/Users/Step/miniforge3/envs/nt/python docs/hub/model.py      # writes docs/hub/data/model.json; exit 1 on an error
"""
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCHEMA_DIR = HERE / "schema"
OUT = HERE / "data" / "model.json"

# model.json's parts: key -> (schema name, list of records or one object)
KINDS = {
    "meta": ("meta", False),
    "questions": ("question", True),
    "decisions": ("decision", True),
    "milestones": ("milestone", True),
    "flight": ("flight_item", True),
    "raid": ("raid", True),
    "roles": ("role", True),
    "delegation": ("delegation", False),
    "tolerances": ("tolerance", True),
    "networks": ("network", True),
    "ci_runs": ("ci_run", True),
    "runs_per_week": ("runs_week", True),
    "agent_calls": ("agent_calls", False),
    "backlog": ("backlog", False),
    "ledger": ("ledger_row", True),
    "model_table": ("model_row", True),
    "facts": ("facts", False),
    "experiments": ("experiment", True),
}

RECENT_DAYS = 14   # backlog["done_recent"]: items done in this many days before the STATUS date

WORDS = {"one": 1, "once": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

# Words in a question's STATUS lines that put it on the delegation's never-list (docs/hub/delegation.json `never`).
# A question that touches one is not delegable: the owner's delegate never takes it (OPERATING_MODEL "Role holders and
# delegation"). The match ignores case ("Budget" is "budget"). Delegable is not reversible: reversibility is the lead's
# judgement, in content.py.
NEVER_MATCH = {
    "gpu_over_limit": r"GPU-h|GPU time|GPU for|over the cap",
    "publish": r"publish",
    "delete": r"\bdelet|\bremov",
    "master_history": r"\bmaster\b|history|force-push",
    "environment": r"`nt` env|\benv\b|environment|editable install|settings\.json|permissions",
    "reserved_cost": r"\bcosts?\b|D-018|\bbps\b|budget",
    "direction": r"VISION|architecture path|\bMVP\b|yardstick",
    "delegation": r"delegat",
}

# The numeric limits (criterion 4): id, Russian name, unit, max|min, file, section heading, pattern (group 1 = the limit,
# matched on the section's whitespace-normalised text), further sources of the same limit.
TOLERANCES = [
    ("gpu_item", "GPU на одну задачу или исследование", "GPU-h", "max", "docs/OPERATING_MODEL.md",
     "Escalate to the owner", r"GPU time over about \*\*(\d+) hours for one pre-registered study or other backlog item", []),
    ("sweep_launch", "GPU на один запуск перебора", "GPU-h", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"one launch runs at most one night, about (\d+) GPU-hours",
     [("docs/OPERATING_MODEL.md", "Escalate to the owner", r"budget over one night \(about (\d+) GPU-hours\)")]),
    ("quick_sweep", "быстрый перебор целиком", "min", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"quick sweep\*\* takes about (\d+) minutes wall-clock", []),
    ("parallel_trials", "параллельных проб перебора", "trials", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"until then N = (\d+)\)", []),
    ("top_rerun", "лучших строк перебора на перепроверку", "rows", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"the top (\d+) are re-run with \d+ seeds", []),
    ("top_rerun_seeds", "сидов на перепроверку лучших строк", "seeds", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"the top \d+ are re-run with (\d+) seeds", []),
    ("study_variants", "вариантов в одном исследовании", "variants", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"The SPEC states the hypothesis, at most (three) variants",
     [("docs/OPERATING_MODEL.md", "Sweeps and pre-registered studies", r"instead of at most (three) variants")]),
    ("judgement_folds", "фолдов для вердикта", "folds", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"at least (\d+) distinct judgement folds that no choice used",
     [("docs/OPERATING_MODEL.md", "Sweeps and pre-registered studies", r"and at least (\d+) folds \(D-046\)")]),
    ("seeds_per_fold", "сидов на фолд в вердикте между вариантами сети", "seeds", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"uses at least (\d+) seeds per judgement fold",
     [("docs/OPERATING_MODEL.md", "Sweeps and pre-registered studies", r"At least (\d+) seeds per fold \(D-070\)")]),
    ("folds_one_seed", "фолдов, если сид один", "folds", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"or at least (\d+) judgement folds with one seed", []),
    ("ablation_rerun", "повторов неопределённой абляции", "re-runs", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"re-run at most (once) before the owner decides", []),
    ("screen_folds", "фолдов в коротком отборе на GPU", "folds", "min", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"1 seed on at least (\d+) dev folds", []),
    ("confirm_gpu", "GPU на подтверждение в воронке", "GPU-h", "max", "docs/OPERATING_MODEL.md",
     "Sweeps and pre-registered studies", r"Stage 3 keeps the (\d+)-hour cap", []),
    ("repair_rounds", "раундов ремонта на задачу за сессию", "rounds", "max", "docs/OPERATING_MODEL.md",
     "The work loop", r"At most (two) repair rounds per item per session", []),
    ("research_tokens", "токенов на исследование без вопроса владельцу", "M tokens", "max",
     ".claude/skills/research/SKILL.md", None, r"above about (\d+)M projected tokens, ask the owner first", []),
]


# ---------------------------------------------------------------- helpers

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(root, rel):
    return (Path(root) / rel).read_text(encoding="utf-8")


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def ids_in(text):
    """NT ids named in a text, with ranges such as 'NT-030 to NT-035' expanded, in the text's order, without repeats."""
    out = []
    for a, b, one in re.findall(r"NT-(\d+)\s+to\s+NT-(\d+)|(NT-\d+)", text):
        out += [one] if one else [f"NT-{n:03d}" for n in range(int(a), int(b) + 1)]
    return list(dict.fromkeys(out))


def queue_ids(status):
    """The ids of STATUS "Next" in its pick order (NT-518). The ids of its point "0. **Owner gates" wait for the owner's
    answers, so they come last."""
    m = re.search(r"(?ms)^## Next\n(.*?)(?=^## |\Z)", status)
    body = m.group(1) if m else ""
    gates = re.search(r"(?ms)^0\. \*\*Owner gates.*?(?=^\d+\. |\Z)", body)
    if gates:
        body = body.replace(gates.group(0), "") + "\n" + gates.group(0)
    return ids_in(body)


def section(text, heading):
    """(the body of the '## <heading>...' section, the line number of its first body line); heading None = whole file."""
    if heading is None:
        return text, 1
    m = re.search(r"(?m)^## " + re.escape(heading) + r"[^\n]*\n", text)
    if not m:
        raise KeyError(f"no section '## {heading}'")
    end = re.search(r"(?m)^## ", text[m.end():])
    body = text[m.end():m.end() + end.start()] if end else text[m.end():]
    return body, text[:m.end()].count("\n") + 1


def _normalised_with_lines(body, first_line):
    """The body's whitespace-normalised text and, per word, (its offset in that text, its line number)."""
    words, offs, pos = [], [], 0
    for k, line in enumerate(body.splitlines()):
        for w in line.split():
            offs.append((pos, first_line + k))
            words.append(w)
            pos += len(w) + 1
    return " ".join(words), offs


def sentence_at(text, s, e):
    """The sentence (or list entry) of the normalised `text` that holds the span s..e."""
    start = max(text.rfind(". ", 0, s) + 2, text.rfind(" - ", 0, s) + 3, 0)
    stop = text.find(". ", e)
    return text[start:(stop + 1 if stop >= 0 else len(text))].strip()


def frontmatter(path):
    text = Path(path).read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---", text.replace("\r\n", "\n"), re.S)
    out = {}
    for line in (m.group(1).splitlines() if m else []):
        k, _, v = line.partition(":")
        if v and not line.startswith(" "):
            out[k.strip()] = v.strip()
    return out


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8").stdout


def role_of(role_field):
    """The role id an item's backlog role field names first ('implementer-maths (D-077)' -> 'implementer-maths')."""
    first = re.split(r"[\s(;,/]", (role_field or "").strip())[0]
    known = {"implementer", "implementer-maths", "experimenter", "experimenter-maths", "lead", "qa", "qa-deep", "owner"}
    return first if first in known else "lead"


IMPACT = {"P0": 3, "P1": 3, "P2": 2, "P3": 1}


def impact_of(ids, items, default=2):
    vals = [IMPACT.get((items.get(i, {}).get("priority") or "")[:2]) for i in ids]
    vals = [v for v in vals if v]
    return max(vals) if vals else default


# ---------------------------------------------------------------- sources

def backlog_items(root):
    """docs/hub/data/backlog_items.json's content, built in memory by scripts/backlog_items.py from BACKLOG and ROADMAP."""
    bi = _load("hub_backlog_items", HERE / "scripts" / "backlog_items.py")
    bi.REPO = Path(root)
    items = bi.parse_backlog()
    for head, ids in bi.roadmap_sections().items():
        for nt in ids:
            if nt in items:
                items[nt].setdefault("roadmap", []).append(head)
    return items


def done_since_handoff(root, items):
    """The items done in today's BACKLOG that were not done at the newest commit whose subject starts with "Handoff:"
    (NT-350 criterion 2: what a first visit to the desk counts). The older BACKLOG is read with `git show` and parsed by
    the same parser. Without that commit or its BACKLOG (a shallow clone, as in CI) the commit and date are null and the
    list is empty."""
    # the newest commit whose subject (not a body line) starts with "Handoff:"
    head = next(([h, d] for h, d, *sub in (ln.split(" ", 2) for ln in git(root, "log", "--format=%H %cs %s").splitlines())
                 if sub and sub[0].startswith("Handoff:")), [])
    old = git(root, "show", f"{head[0]}:docs/BACKLOG.md") if len(head) == 2 else ""
    if not old:
        return {"commit": None, "date": None, "ids": []}
    bi = _load("hub_backlog_items_old", HERE / "scripts" / "backlog_items.py")
    before = bi.parse_backlog(old)
    ids = [k for k, v in items.items() if v["status"] == "done" and before.get(k, {}).get("status") != "done"]
    return {"commit": head[0][:8], "date": head[1], "ids": sorted(ids, key=lambda x: int(x[3:]))}


QID = re.compile(r"^- \*\*([A-Z]{1,2}\d*|NT-\d+)\*\* \((20\d\d-\d\d-\d\d)\)")


def status_questions(status):
    """STATUS "Waiting for the owner": [(id, live|parked, date asked, the question's own lines)] in order."""
    m = re.search(r"(?ms)^## Waiting for the owner[^\n]*\n(.*?)(?=^## |\Z)", status)
    out, group, open_ = [], None, False
    for line in (m.group(1).splitlines() if m else []):
        if line.startswith("Live"):
            group = "live"
        elif line.startswith("Parked"):
            group = "parked"
        q = QID.match(line)
        if q:
            out.append([q.group(1), group, q.group(2), line])
            open_ = True
        elif open_ and line.startswith("  "):
            out[-1][3] += "\n" + line
        else:
            open_ = False
    return [tuple(x) for x in out]


def status_date(status):
    m = re.search(r"Last update: (20\d\d-\d\d-\d\d)", status)
    return m.group(1) if m else date.today().isoformat()


def reserved_hits(qid, rules, delegation, owner_decisions):
    """A question's explicit reserved rules (content.py `never`, NT-350 criterion 14) as never-list ids.

    A rule is a never-list id itself, or a recorded owner decision (`D-050`), which reserves a choice to the owner and so
    maps to `reserved_cost`. Anything else fails the build: an unknown id would silently leave the question delegable."""
    ids = {n["id"] for n in delegation["never"]}
    out = []
    for r in rules or []:
        if r in ids:
            out.append(r)
        elif re.fullmatch(r"D-\d{3}", r) and r in owner_decisions:
            out.append("reserved_cost")
        else:
            raise SystemExit(f"question {qid}: reserved rule {r!r} is neither a never-list id {sorted(ids)} nor an owner "
                             f"decision in DECISIONS")
    return out


def questions(c, status, delegation, items, today, owner_decisions=frozenset()):
    st = status_questions(status)
    by_id = {q["id"]: q for q in c.QUESTIONS}
    out = []
    for qid, group, asked, lines in st:
        q = by_id.get(qid, {})
        opts = [{"key": k, "text": t, "rec": bool(r)} for k, t, r in q.get("options", [])]
        rec = next((o["key"] for o in opts if o["rec"]), None)
        # never-list hits: whether the owner's delegate may take the question at all (delegable), a property apart from
        # reversibility, which is the lead's judgement in content.py. The regexes miss a reservation that the lines do
        # not spell out (question B's option (c) against D-050), so content.py may list the rules (`never`); the hits
        # are the union of both, in the never-list's order.
        found = {n["id"] for n in delegation["never"]
                 if re.search(NEVER_MATCH.get(n["id"], r"(?!)"), norm(lines), re.IGNORECASE)}
        found |= set(reserved_hits(qid, q.get("never"), delegation, owner_decisions))
        hits = [n["id"] for n in delegation["never"] if n["id"] in found]
        rec_ = {"id": qid, "state": group, "asked": asked, "title": q.get("title", ""), "text": q.get("text", ""),
                "blocks": q.get("blocks", ""), "options": opts, "recommendation": rec,
                "delegable": not hits, "never_hits": hits,
                "items": [i for i in ids_in(lines) if i in items],
                "age_days": max(0, (today - date.fromisoformat(asked)).days)}
        # `default` and `reversible` come only from content.py; a question without them fails validation (required)
        for key in ("default", "reversible"):
            if key in q:
                rec_[key] = q[key]
        out.append(rec_)
    return out


def decisions(dec):
    rows = re.findall(r"^\| (D-\d+) \| ([^|]+) \| ([^|]+) \|([^|]*)\|", dec, re.M)
    index = {a: (b.strip(), cc.strip(), re.findall(r"D-\d{3}", d)) for a, b, cc, d in rows}
    out = []
    for i, t, d in re.findall(r"(?m)^## (D-\d+) ([^\n]*?)\(.*?(\d{4}-\d{2}-\d{2})", dec):
        title, by, see = index.get(i, (t.strip(), "lead", []))
        out.append({"id": i, "title": title, "by": "owner" if by.startswith("owner") else "lead", "by_note": by,
                    "date": d, "see": see})
    return out


def milestones(road, items):
    miles = []
    for head, body in re.findall(r"(?m)^## (MVP-\d+[^\n]*)\n(.*?)(?=^## |\Z)", road, re.S):
        exit_line = (re.search(r"\*\*Exit:\*\*([^\n]*(?:\n  [^\n]*)*)", body) or [None, ""])[1]
        ex = ids_in(exit_line)
        miles.append({"id": head.split(":")[0], "name": head.split(":", 1)[1].split("(")[0].strip(),
                      "done": "(done" in head, "exit": ex,
                      "items": [{"id": i, "status": items.get(i, {}).get("status", "?"),
                                 "title": items.get(i, {}).get("title", "")[:90],
                                 "off": "off-plan" in items.get(i, {}).get("status_line", "")} for i in ex]})
    miles.sort(key=lambda m: int(m["id"].split("-")[1]))
    return miles


def flight(status, backlog_text, items, qs):
    """Items in flight, in this order: in progress or blocked (not off-plan), then STATUS "Next", then the items a live
    owner question names. Who holds the ball and on which step follows the item's status line."""
    waits = {}
    for q in qs:
        if q["state"] == "live":
            for i in q["items"]:
                waits.setdefault(i, q["id"])
    order = [(k, "in progress" if v["status"] == "in-progress" else "blocked") for k, v in items.items()
             if v["status"] in ("in-progress", "blocked")]
    order += [(i, "STATUS Next") for i in queue_ids(status)]
    order += [(i, "owner question") for i in waits]
    out, seen = [], set()
    for i, why in order:
        v = items.get(i)
        if i in seen or not v or v["status"] in ("done", "dropped") or "off-plan" in v.get("status_line", ""):
            continue
        seen.add(i)
        sec = re.search(r"(?ms)^### " + i + r"\n.*?- \*\*status:\*\*(.*?)\n- \*\*priority", backlog_text)
        line = norm(sec.group(1)) if sec else v["status_line"]
        w = waits.get(i) or (re.search(r"owner's question ([A-Z])\b", line) or [None, None])[1]
        worker = role_of(v["role"])
        if v["status"] == "in-progress":
            step, holder = ("fix" if re.search(r"FAIL|repair", line) else "impl"), worker
        elif v["status"] == "blocked":
            # a blocked item goes back to the lead unless it waits for the owner's answer; it stays at its step
            step = ("fix" if re.search(r"two attempts|repair round|not fixed", line)
                    else "qa" if re.search(r"failed \w+ qa", line) else "impl")
            holder = "owner" if w else "lead"
        else:
            step, holder = "crit", "owner" if w else "lead"
        out.append({"id": i, "title": v["title"][:110], "status": v["status"], "priority": v["priority"],
                    "role": v["role"], "line": line[:160], "waits": w, "holder": holder, "worker": worker, "step": step,
                    "why": why})
    return out


def _status_bullet(status, label):
    m = re.search(r"(?m)^- \*\*" + re.escape(label) + r"[^\n]*(?:\n  [^\n]*)*", status)
    return norm(m.group(0)) if m else ""


def slug(text, words=5):
    """A stable id part from a text: its first `words` words, lower case, letters and digits joined by '-'."""
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "x"


def raid(status, items, qs, deadline_days, today_status):
    """RAID entries derived from STATUS by fixed rules (likelihood and impact on a 1-3 scale are the rule's estimate).

    Each entry's `id` is stable between builds (NT-350 keys its Russian titles by it):

    - `issue:<NT id>`: an entry of "Known defects" that names an item, or a blocked item (one id per item);
      `issue:defect-<first words>` for a defect without an item. Likelihood 3; impact by the item's priority:
      P0/P1 3, P2 2, P3 1, none 2; owner role: the item's role; review: the STATUS date.
    - `assumption:data`: the "Data:" line (likelihood 2; owner: the owner when it names a question).
    - `risk:model-quality`: "Model quality" when it says the network is level with the simple models, not above them
      (likelihood 2, impact 3, owner: the owner; the question about the architecture path is its response).
    - `dependency:question-<id>`: each live owner question (likelihood 3 once it waited `deadline_days`, else 2;
      impact by the priority of the items it names; review: the date asked plus `deadline_days`).
    """
    out = []

    def add(rid, kind, title, lik, imp, owner, response, review, ids, question, quote, rule):
        if rid in {r["id"] for r in out}:
            return
        out.append({"id": rid, "kind": kind, "title": title, "likelihood": lik, "impact": imp,
                    "owner_role": owner, "response": response, "review": review, "items": ids, "question": question,
                    "source": {"file": "docs/STATUS.md", "section": None, "line": None, "quote": quote}, "rule": rule})

    def item_response(ids):
        return "; ".join(f"задача {i} ({items[i]['status']})" for i in ids if i in items) or "задачи нет"

    defects = _status_bullet(status, "Known defects")
    body = re.sub(r"^- \*\*Known defects:\*\*\s*", "", defects).rstrip(".")
    for part in [p.strip() for p in body.split(";") if p.strip()]:
        ids = [i for i in ids_in(part) if i in items]
        add(f"issue:{ids[0]}" if ids else f"issue:defect-{slug(part)}", "issue", part, 3, impact_of(ids, items),
            role_of(items[ids[0]]["role"]) if ids else "lead", item_response(ids), today_status, ids, None, defects,
            "known defect")
    for k, v in items.items():
        if v["status"] == "blocked" and "off-plan" not in v.get("status_line", ""):
            add(f"issue:{k}", "issue", f"{k} blocked: {v['title'][:80]}", 3, impact_of([k], items), "lead",
                item_response([k]), today_status, [k], None, v["status_line"][:200] or k, "blocked item")
    data = _status_bullet(status, "Data:")
    if data:
        first = re.sub(r"^- \*\*Data:\*\*\s*", "", data).split(". ")[0]
        ids = [i for i in ids_in(first) if i in items]
        qm = re.search(r"question ([A-Z])\b", first)
        add("assumption:data", "assumption", first, 2, impact_of(ids, items), "owner" if qm else "lead",
            (f"вопрос {qm.group(1)}; " if qm else "") + item_response(ids), today_status, ids,
            qm.group(1) if qm else None, data, "data caveat")
    quality = _status_bullet(status, "Model quality")
    if re.search(r"level with .*?not above them", quality):
        arch = next((q for q in qs if q["state"] == "live" and re.search(r"архитектур", q["title"])), None)
        add("risk:model-quality", "risk", re.search(r"level with [^.]*?not above them", quality).group(0), 2, 3, "owner",
            f"вопрос {arch['id']}" if arch else "вопрос не задан", today_status, [], arch["id"] if arch else None,
            quality[:300], "model quality level with the baselines")
    for q in qs:
        if q["state"] != "live":
            continue
        review = (date.fromisoformat(q["asked"]) + timedelta(days=deadline_days)).isoformat()
        add(f"dependency:question-{q['id']}", "dependency", f"ответ владельца на вопрос {q['id']}: {q['title']}",
            3 if q["age_days"] >= deadline_days else 2, impact_of(q["items"], items), "owner",
            f"вопрос {q['id']}; без ответа: " + q.get("default", "не указано"),
            review, q["items"], q["id"], f"- **{q['id']}** ({q['asked']})", "live owner question")
    return out


def roles(root, opm):
    reg = json.loads(_read(root, "docs/hub/roles.json"))["roles"]
    lead = re.search(r"(?m)^\s*\| lead:[^|]*\| ([^|]+) \| ([^|]+) \|", opm)
    out = []
    for r in reg:
        r = dict(r)
        if r["agent_file"]:
            fm = frontmatter(Path(root) / r["agent_file"]) if (Path(root) / r["agent_file"]).exists() else {}
            r["model"], r["effort"], r["model_from"] = fm.get("model"), fm.get("effort"), r["agent_file"]
        elif r["id"] == "lead" and lead:
            r["model"], r["effort"] = lead.group(1).strip(), lead.group(2).strip()
            r["model_from"] = "docs/OPERATING_MODEL.md (the models table, row 'lead')"
        else:
            r["model"], r["effort"], r["model_from"] = None, None, None
        out.append(r)
    return out


def delegation(root):
    d = json.loads(_read(root, "docs/hub/delegation.json"))
    d.pop("_about", None)
    log = Path(root) / d["log"]
    d["log_entries"] = len(json.loads(log.read_text(encoding="utf-8"))) if log.exists() else 0
    return d


def _match_source(root, file, heading, pattern):
    text = _read(root, file)
    body, first = section(text, heading)
    flat, offs = _normalised_with_lines(body, first)
    m = re.search(pattern, flat)
    if not m:
        raise ValueError(f"{file} '{heading}': pattern {pattern!r} not found")
    line = max((ln for off, ln in offs if off <= m.start()), default=first)
    raw = m.group(1)
    value = WORDS.get(raw.lower(), None) if not raw.isdigit() else int(raw)
    return value, {"file": file, "section": heading, "line": line, "quote": sentence_at(flat, m.start(), m.end())}


def tolerances(root, status, ledger_rows, ledger_file="docs/STATUS.md"):
    gpu_use = []
    gl = re.search(r"- \*\*GPU:\*\* ([^\n]*)", status)
    for part in (gl.group(1).split(";") if gl else []):
        mm = re.search(r"(NT-\d+)\D*?(\d+(?:\.\d+)?) (GPU-h|min)", part)
        if mm:
            v = float(mm[2]) if mm[3] == "GPU-h" else round(float(mm[2]) / 60, 3)
            gpu_use.append({"item": mm[1], "value": v, "from": "docs/STATUS.md 'GPU:' line"})
    repair_use = [{"item": r["item"], "value": r["fails"], "from": f"{ledger_file} agent ledger (QA FAIL rounds)"}
                  for r in ledger_rows if r["fails"]]
    token_use, label = [], None
    for line in status.splitlines():
        lm = re.match(r"^- \*\*([^*(:]+)", line)
        if lm:
            label = lm.group(1).strip()
        for mm in re.finditer(r"(\d+(?:\.\d+)?)M tokens", line):
            if label:
                token_use.append({"item": label, "value": float(mm.group(1)), "from": "docs/STATUS.md"})
    uses = {"gpu_item": gpu_use, "repair_rounds": repair_use, "research_tokens": token_use}
    out = []
    for tid, ru, unit, kind, file, heading, pattern, also in TOLERANCES:
        value, src = _match_source(root, file, heading, pattern)
        out.append({"id": tid, "ru": ru, "limit": value, "unit": unit, "kind": kind, "source": src,
                    "also": [_match_source(root, f, h, p)[1] for f, h, p in also], "use": uses.get(tid, [])})
    return out


def runs_per_week(root):
    tracked = git(root, "ls-files", "runs")
    stamps = set(re.findall(r"(?:^|/)(\d{8}T\d{6}Z[^/]*)", tracked, re.M))   # one per run directory
    weeks = Counter()
    for s in stamps:
        d0 = date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        weeks[(d0 - timedelta(days=d0.weekday())).isoformat()] += 1
    return [{"week": k, "n": weeks[k]} for k in sorted(weeks)]


def agent_calls(root):
    f = Path(root) / ".claude" / "agent_ledger.jsonl"
    rec = {"source": "absent", "file": ".claude/agent_ledger.jsonl", "with_session": 0, "without_session": 0,
           "note": "журнал агентов локальный и не в git; здесь его нет", "calls": []}
    if not f.exists():
        return rec
    calls = Counter()
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        # a harness call carries its session id; an entry without one comes from running the hook by hand
        if not e.get("session"):
            rec["without_session"] += 1
            continue
        rec["with_session"] += 1
        if e.get("decision") == "allow":
            calls[(e.get("ts", "")[:10], e.get("agent_type", "?"))] += 1
    rec["source"] = "present"
    rec["note"] = ("считаются только вызовы с номером сессии; записи без него — ручной запуск хука, "
                   f"их {rec['without_session']}")
    rec["calls"] = [{"day": d, "agent_type": t, "n": n} for (d, t), n in sorted(calls.items()) if re.match(r"20\d\d-", d)]
    return rec


LEDGER_TABLE = re.compile(r"\| item \| implementer \| QA rounds \|\n *\|[-| ]+\|\n((?: *\|.*\|\n)+)")


def ledger_source(root, status):
    """``(file, text)`` of the session's agent ledger table: STATUS itself, or the file under runs/ that its "Agent ledger"
    bullet names (NT-518: a night of 70 agents does not fit STATUS, and without the table the page showed zero tokens).
    A named file without the table fails the build; no table and no file is an empty ledger."""
    if LEDGER_TABLE.search(status):
        return "docs/STATUS.md", status
    named = re.search(r"`(runs/[^`]+\.md)`", _status_bullet(status, "Agent ledger"))
    if not named:
        return "docs/STATUS.md", ""
    text = _read(root, named[1])
    if not LEDGER_TABLE.search(text):
        raise ValueError(f"STATUS names {named[1]} as the agent ledger, which has no table "
                         "'| item | implementer | QA rounds |'")
    return named[1], text


def ledger_rows(text):
    out = []
    m = LEDGER_TABLE.search(text)
    for line in (m.group(1).splitlines() if m else []):
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        ks = [float(x) for x in re.findall(r"(\d+)k", " ".join(cells[1:]))]
        out.append({"item": cells[0], "tokens_k": sum(ks), "fails": len(re.findall(r"FAIL", cells[2])),
                    "impl_k": sum(float(x) for x in re.findall(r"(\d+)k", cells[1])),
                    "qa_k": sum(float(x) for x in re.findall(r"(\d+)k", cells[2])),
                    "rounds": len(re.findall(r"PASS|FAIL", cells[2]))})
    return out


def model_table(opm):
    rows = []
    table = opm[opm.index("| role or task | model | effort |"):]
    for line in table.splitlines()[2:]:
        line = line.strip()
        if not line.startswith("|"):
            break
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) >= 4:
            rows.append({"role": cells[0], "model": cells[1], "effort": cells[2], "pinned": cells[3]})
    return rows


def ci_runs(status):
    block = _status_bullet(status, "CI:")
    out = []
    for mm in re.finditer(r"green on ([0-9a-f]{7,8})\**\s*\(run (\d{8,})\)|CI on ([0-9a-f]{7,8}) failed", block):
        sha = mm[1] or mm[3]
        if sha not in {x["sha"] for x in out}:
            out.append({"sha": sha, "run": mm[2], "ok": bool(mm[1])})
    return out


def qa_first(dec, ledger):
    """How many works failed their first QA: this session's from its ledger, the earlier ones from D-077's record.

    A ledger row counts when it has a QA verdict, and it failed its first round when any of its rounds did (a repair
    round follows a FAIL only). Without a ledger both pairs are D-077's, as before NT-518."""
    m = re.search(r"QA failed (\d+) of (\d+) items on their first round\.\s+That is \d+%,\s+against (\d+) of (\d+) items before",
                  dec)
    if not m:
        return None
    bad, n, bad0, n0 = (int(x) for x in m.groups())
    judged = [r for r in ledger if r["rounds"]]
    if not judged:
        return {"session": [bad, n], "before": [bad0, n0]}
    return {"session": [sum(r["fails"] > 0 for r in judged), len(judged)], "before": [bad + bad0, n + n0]}


def facts(root, status, dec, items, ledger=()):
    m73 = re.search(r"Size \(h1 Spearman[^)]*\): \+(\d\.\d+), 97\.5% \[\+(\d\.\d+), \+(\d\.\d+)\]", dec)
    m73d = re.search(r"(\d+) never-scored Binance folds × (\d+) seeds", dec)
    m73dir = re.search(r"Direction \(mean AUC h0-h2\): \+(\d\.\d+) \[\+(\d\.\d+), \+(\d\.\d+)\], against \+(\d\.\d+)", dec)
    m73min = re.search(r"against a minimum effect of \+(\d\.\d+)", dec)
    mq = re.search(r"On (\w+)\s+stored cells.*?Spearman gap (-\d\.\d+) to (-\d\.\d+), z (-\d+) to\s+(-\d+)", status, re.S)
    vs_har = ({"cells": WORDS.get(mq[1], mq[1]), "gap": [float(mq[2]), float(mq[3])], "z": [int(mq[4]), int(mq[5])]}
              if mq else None)
    gpu_items = []
    gl = re.search(r"- \*\*GPU:\*\* ([^\n]*)", status)
    for part in (gl.group(1).split(";") if gl else []):
        mm = re.search(r"(NT-\d+|notebook routine)\D*?(\d+(?:\.\d+)?) (GPU-h|min)", part)
        if mm:
            gpu_items.append({"what": mm[1], "value": float(mm[2]), "unit": "h" if mm[3] == "GPU-h" else "min"})
    cfg = _read(root, "configs/default.yaml")
    setup = {"lookback": int(re.search(r"^LOOKBACK: (\d+)", cfg, re.M).group(1)),
             "horizons": [int(x) for x in re.search(r"^HORIZON_STEPS: \[([^\]]+)\]", cfg, re.M).group(1).split(",")],
             "bar_minutes": int(re.search(r"^RESAMPLE_MINUTES: (\d+)", cfg, re.M).group(1))}
    msp = re.search(r"\((\d\.\d+) against (\d\.\d+) s/step", status)
    gs = re.search(r"(\d+\.\d+) of the item's\s+(\d+\.\d+) GPU-h", status)
    pct = re.search(r"(\d+\.\d+)% slower", status)
    greens = re.findall(r"green on ([0-9a-f]{7,8})\**\s*\(run (\d{8,})\)", status)
    latest = max([{"sha": s, "run": r} for s, r in greens] or [{"sha": "", "run": "0"}], key=lambda x: int(x["run"]))
    first = next(({"id": k, "title": v["title"][:90], "status": v["status"], "role": role_of(v["role"]), "priority": v["priority"]}
                  for k, v in sorted(items.items(), key=lambda kv: -int(kv[0][3:]))
                  if v["status"] == "todo" and (v.get("priority") or "").startswith("P3")
                  # The implementer role itself (OPERATING_MODEL "Roles"): a maths item (implementer-maths, D-077) is
                  # not a newcomer's first task.
                  and re.match(r"implementer(?!-)", v.get("role") or "")
                  and "off-plan" not in v.get("status_line", "")), None)
    return {
        "d073_size": [float(x) for x in m73.groups()] if m73 else None,
        "d073_size_min": float(m73min[1]) if m73min else None,
        "d073_design": [int(x) for x in m73d.groups()] if m73d else None,
        "d073_dir": [float(x) for x in m73dir.groups()] if m73dir else None,
        "vs_har": vs_har,
        "qa_first": qa_first(dec, ledger),
        "gpu_items": gpu_items, "setup": setup,
        "speed_steps": [float(msp[1]), float(msp[2])] if msp else None,
        "speed_pct": float(pct.group(1)) if pct else None,
        "gpu_spent": [float(gs[1]), float(gs[2])] if gs else None,
        "health": {"ci": _status_bullet(status, "CI:"), "speed": _status_bullet(status, "Speed"),
                   "defects": _status_bullet(status, "Known defects"), "data": _status_bullet(status, "Data:"),
                   "quality": _status_bullet(status, "Model quality")},
        "ci_latest": latest,
        "ci_run": max(re.findall(r"run (\d{8,})", status) or ["0"], key=int),
        "first_task": first,
        "status_date": status_date(status),
    }


# ---------------------------------------------------------------- the model

def build_model(repo_root=REPO):
    root = Path(repo_root)
    c = _load("hub_content_model", root / "docs" / "hub" / "content.py")
    status, dec = _read(root, "docs/STATUS.md"), _read(root, "docs/DECISIONS.md")
    road, opm = _read(root, "docs/ROADMAP.md"), _read(root, "docs/OPERATING_MODEL.md")
    backlog_text = _read(root, "docs/BACKLOG.md")
    items = backlog_items(root)
    today = date.today()
    dlg = delegation(root)
    owner_decisions = {d["id"] for d in decisions(dec) if d["by"] == "owner"}
    qs = questions(c, status, dlg, items, today, owner_decisions)
    ledger_file, ledger_text = ledger_source(root, status)
    ledger = ledger_rows(ledger_text)
    counts = Counter(v["status"] for v in items.values())
    sha = git(root, "rev-parse", "--short=8", "HEAD").strip()
    recent_from = (date.fromisoformat(status_date(status)) - timedelta(days=RECENT_DAYS)).isoformat()
    agents = sorted(p.relative_to(root).as_posix() for p in (root / ".claude" / "agents").glob("*.md"))
    exps = _load("hub_cards", root / "docs" / "hub" / "cards.py").load(root)   # fails the build on a bad card (NT-389)
    return {
        "meta": {"sha": sha, "date": today.isoformat(), "generator": "docs/hub/model.py",
                 "sources": {
                     "questions": ["docs/STATUS.md", "docs/hub/content.py", "docs/hub/delegation.json", "docs/BACKLOG.md"],
                     "decisions": ["docs/DECISIONS.md"],
                     "milestones": ["docs/ROADMAP.md", "docs/hub/data/backlog_items.json"],
                     "flight": ["docs/STATUS.md", "docs/BACKLOG.md", "docs/hub/data/backlog_items.json"],
                     "raid": ["docs/STATUS.md", "docs/hub/data/backlog_items.json", "docs/hub/delegation.json"],
                     "roles": ["docs/hub/roles.json", "docs/OPERATING_MODEL.md"] + agents,
                     "delegation": ["docs/hub/delegation.json", dlg["log"]],
                     "tolerances": sorted({t[4] for t in TOLERANCES}) + ["docs/STATUS.md"],
                     "networks": ["docs/hub/content.py"],
                     "ci_runs": ["docs/STATUS.md"],
                     "runs_per_week": ["git ls-files runs"],
                     "agent_calls": [".claude/agent_ledger.jsonl"],
                     "backlog": ["docs/BACKLOG.md", "docs/ROADMAP.md"],
                     "ledger": sorted({"docs/STATUS.md", ledger_file}),
                     "model_table": ["docs/OPERATING_MODEL.md"],
                     "facts": ["docs/STATUS.md", "docs/DECISIONS.md", "configs/default.yaml",
                               "docs/hub/data/backlog_items.json"],
                     "experiments": sorted({x for e in exps for x in (e["card"], e["results"], e["report"])})
                     or ["runs/experiments/*/card.json"]}},
        "questions": qs,
        "decisions": decisions(dec),
        "milestones": milestones(road, items),
        "flight": flight(status, backlog_text, items, qs),
        "raid": raid(status, items, qs, dlg["deadline_days"], status_date(status)),
        "roles": roles(root, opm),
        "delegation": dlg,
        "tolerances": tolerances(root, status, ledger, ledger_file),
        "networks": [{"name": n["name"], "kind": n["kind"], "verdict": n["verdict"], "result": n["result"],
                      "source": n["src"]} for n in c.NETWORKS],
        "ci_runs": ci_runs(status),
        "runs_per_week": runs_per_week(root),
        "agent_calls": agent_calls(root),
        "backlog": {"counts": dict(counts), "off_plan": sum("off-plan" in v.get("status_line", "") for v in items.values()),
                    "total": len(items),
                    # done in the RECENT_DAYS before the STATUS date
                    "done_recent": sorted([{"id": k, "date": v["date"]} for k, v in items.items()
                                           if v["status"] == "done" and (v.get("date") or "") >= recent_from],
                                          key=lambda x: int(x["id"][3:])),
                    # every done id (the page stores what it showed; done since a visit is the difference)
                    "done_ids": sorted([k for k, v in items.items() if v["status"] == "done"], key=lambda x: int(x[3:])),
                    "done_since_handoff": done_since_handoff(root, items)},
        "ledger": ledger,
        "model_table": model_table(opm),
        "facts": facts(root, status, dec, items, ledger),
        "experiments": exps,
    }


def load_schemas():
    return {name: json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
            for name, _ in KINDS.values()}


def validate(model, repo_root=None):
    """Every error of `model` against the schemas, as 'part[i].path: message'; with `repo_root`, also the tolerances'
    source quotes (each in its file, holding its limit) and the roles' consistency (ids unique, stand-ins known)."""
    from jsonschema import Draft202012Validator

    errors = []
    if not isinstance(model, dict):
        return ["the model is not an object"]
    for k in sorted(set(model) ^ set(KINDS)):
        errors.append(f"{k}: {'missing' if k in KINDS else 'unknown part'}")
    schemas = load_schemas()
    for key, (name, many) in KINDS.items():
        if key not in model:
            continue
        v = Draft202012Validator(schemas[name])
        records = model[key] if many else [model[key]]
        if many and not isinstance(model[key], list):
            errors.append(f"{key}: not a list")
            continue
        for i, rec in enumerate(records):
            for e in v.iter_errors(rec):
                path = "/".join(str(p) for p in e.absolute_path)
                errors.append(f"{key}[{i}]{'.' + path if path else ''}: {e.message}")
    raid_ids = [r.get("id") for r in model.get("raid", []) if isinstance(r, dict)]
    if len(set(raid_ids)) != len(raid_ids):
        errors.append(f"raid: an id repeats in {raid_ids}")
    role_ids = [r.get("id") for r in model.get("roles", []) if isinstance(r, dict)]
    if len(set(role_ids)) != len(role_ids):
        errors.append(f"roles: an id repeats in {role_ids}")
    for r in model.get("roles", []):
        if isinstance(r, dict) and r.get("stand_in") not in set(role_ids) | {"person", None}:
            errors.append(f"roles: {r.get('id')} stands in by unknown role {r.get('stand_in')!r}")
    if repo_root is not None:
        for t in model.get("tolerances", []):
            if not isinstance(t, dict):
                continue    # the schema check above reports it
            srcs = ([t["source"]] if "source" in t else []) + list(t.get("also") or [])
            if "source" not in t:
                errors.append(f"tolerances {t.get('id')}: no source to check its limit against")
            for src in srcs:
                if not isinstance(src, dict) or not {"file", "quote"} <= set(src) or "limit" not in t:
                    continue    # the schema check above reports the missing field
                text = norm(_read(repo_root, src["file"]))
                if norm(src["quote"]) not in text:
                    errors.append(f"tolerances {t['id']}: the quote is not in {src['file']}: {src['quote']!r}")
                words = {w for w, n in WORDS.items() if n == t["limit"]}
                if not (re.search(rf"(?<![\d.]){t['limit']:g}(?![\d.])", src["quote"])
                        or any(re.search(rf"\b{w}\b", src["quote"], re.I) for w in words)):
                    errors.append(f"tolerances {t['id']}: the limit {t['limit']} is not in its quote {src['quote']!r}")
        for r in model.get("roles", []):
            if r.get("agent_file") and not (Path(repo_root) / r["agent_file"]).exists():
                errors.append(f"roles {r['id']}: agent file {r['agent_file']} does not exist")
    return errors


def write(model, out=OUT):
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(model, ensure_ascii=False, indent=1) + "\n")


def main(argv=None):
    model = build_model(REPO)
    errors = validate(model, REPO)
    if errors:
        for e in errors:
            print("model.json:", e, file=sys.stderr)
        return 1
    write(model)
    print(f"{OUT.relative_to(REPO).as_posix()}: {len(model['questions'])} questions, {len(model['decisions'])} decisions, "
          f"{len(model['milestones'])} milestones, {len(model['flight'])} in flight, {len(model['raid'])} RAID, "
          f"{len(model['roles'])} roles, {len(model['tolerances'])} tolerances, {len(model['experiments'])} experiment cards, agent ledger "
          f"{model['agent_calls']['source']}; valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
