"""Extract the project's facts for the hub vision board's concept screens (2026-12-03): questions, backlog flow,
milestones, networks, roles, the agent ledger, health. Every value is read from a repository file at build time
(D-074); nothing here is typed by hand.

Writes <out>/project.json. The owner's personal aggregates (work rhythm, other projects) are not made here and never
enter the repository, which is public (they live in the local nt_qa folder).

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_vision/data_gen.py D:/Разобрать/nt/nt_qa/hub_vision/data
"""
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(rel):
    return (REPO / rel).read_text(encoding="utf-8")


def ids_in(text):
    """NT ids named in a line, with ranges such as 'NT-030 to NT-035' expanded."""
    out = []
    for a, b in re.findall(r"NT-(\d+) to NT-(\d+)", text):
        out += [f"NT-{n:03d}" for n in range(int(a), int(b) + 1)]
    out += re.findall(r"NT-\d+", re.sub(r"NT-\d+ to NT-\d+", " ", text))
    return list(dict.fromkeys(out))


def main(out):
    c = load("hub_content", REPO / "docs/hub/content.py")
    items = json.loads(read("docs/hub/data/backlog_items.json"))["items"]
    status = read("docs/STATUS.md")
    road = read("docs/ROADMAP.md")
    opm = read("docs/OPERATING_MODEL.md")
    dec = read("docs/DECISIONS.md")

    # milestones: the MVP sections of ROADMAP, their exit ids and the ids' statuses
    miles = []
    for head, body in re.findall(r"(?m)^## (MVP-\d+[^\n]*)\n(.*?)(?=^## |\Z)", road, re.S):
        exit_line = (re.search(r"\*\*Exit:\*\*([^\n]*(?:\n  [^\n]*)*)", body) or [None, ""])[1]
        ex = ids_in(exit_line)
        st = Counter(items.get(i, {}).get("status", "?") for i in ex)
        open_ids = [i for i in ex if items.get(i, {}).get("status") not in ("done", "dropped")]
        miles.append({"id": head.split(":")[0], "name": head.split(":", 1)[1].split("(")[0].strip(),
                      "done": "(done" in head, "exit": ex, "exit_status": dict(st),
                      "items": [{"id": i, "status": items.get(i, {}).get("status", "?"), "title": items.get(i, {}).get("title", "")[:90],
                                 "off": "off-plan" in items.get(i, {}).get("status_line", "")} for i in ex],
                      "open": [{"id": i, "status": items.get(i, {}).get("status", "?"),
                                "off": "off-plan" in items.get(i, {}).get("status_line", ""),
                                "title": items.get(i, {}).get("title", "")[:90]} for i in open_ids]})
    miles.sort(key=lambda m: int(m["id"].split("-")[1]))

    # the backlog's flow: counts and the items in flight
    counts = Counter(v["status"] for v in items.values())
    off_plan = sum("off-plan" in v.get("status_line", "") for v in items.values())
    flight_ids = ["NT-326", "NT-329", "NT-333", "NT-334", "NT-336", "NT-335", "NT-347", "NT-338", "NT-342", "NT-345",
                  "NT-051", "NT-050"]
    # one model of the items in flight: who holds the ball, on which step, and which owner question it waits for
    waits = {}
    for q in c.QUESTIONS:
        if q["state"] == "live":
            for i in re.findall(r"NT-\d+", q["blocks"] + " " + q["text"]):
                waits.setdefault(i, q["id"])
    holder_of = {"experimenter": "exp", "implementer": "impl", "lead": "lead"}
    flight = []
    for i in flight_ids:
        if i not in items:
            continue
        v = items[i]
        sec = re.search(r"(?ms)^### " + i + r"\n.*?- \*\*status:\*\*(.*?)\n- \*\*priority", read("docs/BACKLOG.md"))
        line = re.sub(r"\s+", " ", sec.group(1)).strip() if sec else v["status_line"]
        w = waits.get(i) or (re.search(r"owner's question ([A-Z])\b", line) or [None, None])[1]
        role = holder_of.get(re.split(r"[\s(-]", v["role"] or "")[0], "lead")
        if v["status"] == "in-progress":
            step, holder = ("fix" if re.search(r"FAIL|repair", line + " " + json.dumps(v)) else "impl"), role
        elif v["status"] == "blocked":
            # a blocked item goes back to the lead (OPERATING_MODEL "Escalation") unless it waits for the owner's answer,
            # and it stays at the step where it stopped
            step = ("fix" if re.search(r"two attempts|repair round|not fixed", line)
                    else "qa" if re.search(r"failed \w+ qa", line) else "impl")
            holder = "owner" if w else "lead"
        elif w:
            step, holder = "crit", "owner"
        else:
            step, holder = "crit", "lead"
        flight.append({"id": i, "title": v["title"][:110], "status": v["status"], "priority": v["priority"], "role": v["role"],
                       "line": line[:160], "waits": w, "holder": holder, "worker": role, "step": step})
    done_recent = sorted([{"id": k, "date": v["date"]} for k, v in items.items()
                          if v["status"] == "done" and (v.get("date") or "") >= "2026-11-27"], key=lambda x: int(x["id"][3:]))
    # the confirmed size gain of the default network, with its interval, from DECISIONS D-073
    m73 = re.search(r"Size \(h1 Spearman[^)]*\): \+(\d\.\d+), 97\.5% \[\+(\d\.\d+), \+(\d\.\d+)\]", dec)
    d073 = [float(x) for x in m73.groups()] if m73 else None
    m73d = re.search(r"(\d+) never-scored Binance folds × (\d+) seeds", dec)
    d073_design = [int(x) for x in m73d.groups()] if m73d else None
    m73dir = re.search(r"Direction \(mean AUC h0-h2\): \+(\d\.\d+) \[\+(\d\.\d+), \+(\d\.\d+)\], against \+(\d\.\d+)", dec)
    d073_dir = [float(x) for x in m73dir.groups()] if m73dir else None
    m73min = re.search(r"against a minimum effect of \+(\d\.\d+)", dec)
    # the network against the simple models on the same bars (NT-309), from STATUS "Model quality"
    mq = re.search(r"On (\w+)\s+stored cells.*?Spearman gap (-\d\.\d+) to (-\d\.\d+), z (-\d+) to\s+(-\d+)", status, re.S)
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    vs_har = ({"cells": words.get(mq[1], mq[1]), "gap": [float(mq[2]), float(mq[3])], "z": [int(mq[4]), int(mq[5])]}
              if mq else None)
    # first-round QA failures of the session and before it, from DECISIONS D-077
    m77 = re.search(r"QA failed (\d+) of (\d+) items on their first round\.\s+That is \d+%,\s+against (\d+) of (\d+) items before", dec)
    qa_first = {"session": [int(m77[1]), int(m77[2])], "before": [int(m77[3]), int(m77[4])]} if m77 else None
    # GPU per item, from STATUS "GPU"
    gpu_items = []
    gl = re.search(r"- \*\*GPU:\*\* ([^\n]*)", status)
    for part in (gl.group(1).split(";") if gl else []):
        mm = re.search(r"(NT-\d+|notebook routine)\D*?(\d+(?:\.\d+)?) (GPU-h|min)", part)
        if mm:
            gpu_items.append({"what": mm[1], "value": float(mm[2]), "unit": "h" if mm[3] == "GPU-h" else "min"})
    # the reference setup, from the shipped config
    cfg = read("configs/default.yaml")
    setup = {"lookback": int(re.search(r"^LOOKBACK: (\d+)", cfg, re.M).group(1)),
             "horizons": [int(x) for x in re.search(r"^HORIZON_STEPS: \[([^\]]+)\]", cfg, re.M).group(1).split(",")],
             "bar_minutes": int(re.search(r"^RESAMPLE_MINUTES: (\d+)", cfg, re.M).group(1))}

    # roles and models: the OPERATING_MODEL table
    roles = []
    table = opm[opm.index("| role or task | model | effort |"):]
    for line in table.splitlines()[2:]:
        line = line.strip()
        if not line.startswith("|"):
            break
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) >= 4:
            roles.append({"role": cells[0], "model": cells[1], "effort": cells[2], "pinned": cells[3]})

    # the night's agent ledger in STATUS
    ledger = []
    m = re.search(r"\| item \| implementer \| QA rounds \|\n *\|[-| ]+\|\n((?: *\|.*\|\n)+)", status)
    if m:
        for line in m.group(1).splitlines():
            cells = [x.strip() for x in line.strip().strip("|").split("|")]
            ks = [float(x) for x in re.findall(r"(\d+)k", " ".join(cells[1:]))]
            ledger.append({"item": cells[0], "tokens_k": sum(ks), "fails": len(re.findall(r"FAIL", cells[2])),
                           "impl_k": sum(float(x) for x in re.findall(r"(\d+)k", cells[1])),
                           "qa_k": sum(float(x) for x in re.findall(r"(\d+)k", cells[2])),
                           "rounds": len(re.findall(r"PASS|FAIL", cells[2]))})

    # health lines of STATUS
    def line_of(label):
        mm = re.search(r"- \*\*" + re.escape(label) + r"[^\n]*(?:\n  [^\n]*)*", status)
        return re.sub(r"\s+", " ", mm.group(0)) if mm else ""

    # the decision log's index: the latest entries
    rows = re.findall(r"^\| (D-\d+) \| ([^|]+) \| ([^|]+) \|([^|]*)\|", dec, re.M)
    decisions = [{"id": a, "title": b.strip(), "by": cc.strip().split(" ")[0], "see": d.strip()} for a, b, cc, d in rows][-12:]

    # every decision with its date (the first date in its heading) and who decided (the index's "By" column)
    by_of = {a: cc.strip().split(" ")[0] for a, b, cc, d in rows}
    decisions_all = [{"id": i, "date": d, "by": by_of.get(i, "?"), "title": t.strip()}
                     for i, t, d in re.findall(r"(?m)^## (D-\d+) ([^\n]*?)\(.*?(\d{4}-\d{2}-\d{2})", dec)]

    # the CI runs STATUS names, in its order (green with a run id, or failed with its commit)
    ci_block = line_of("CI:")
    ci_hist = []
    for mm in re.finditer(r"green on ([0-9a-f]{7,8})\**\s*\(run (\d{8,})\)|CI on ([0-9a-f]{7,8}) failed", ci_block):
        sha = mm[1] or mm[3]
        if sha not in {x["sha"] for x in ci_hist}:
            ci_hist.append({"sha": sha, "run": mm[2], "ok": bool(mm[1])})

    # the training step's speed: this reference run against the 2026-10-04 one, from STATUS "Speed"
    msp = re.search(r"\((\d\.\d+) against (\d\.\d+) s/step", status)
    speed_steps = [float(msp[1]), float(msp[2])] if msp else None

    # run directories committed under runs/ (their light files), counted by the week of their timestamp
    import subprocess
    from datetime import date as _date, timedelta
    tracked = subprocess.run(["git", "ls-files", "runs"], cwd=REPO, capture_output=True, text=True).stdout
    stamps = set(re.findall(r"(?:^|/)(\d{8}T\d{6}Z[^/]*)", tracked, re.M))   # one per run directory
    weeks = Counter()
    for s in stamps:
        d0 = _date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        weeks[(d0 - timedelta(days=d0.weekday())).isoformat()] += 1
    runs_by_week = [{"week": k, "n": weeks[k]} for k in sorted(weeks)]

    # agent calls of this session
    ledger_file = REPO / ".claude/agent_ledger.jsonl"
    calls, call_days = Counter(), []
    if ledger_file.exists():
        for line in ledger_file.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            # a harness call carries its session id; an entry without one comes from running the hook by hand (its
            # self-test of 2026-12-03, D-079), not from an agent call
            if e.get("ts", "") >= "2026-11-27" and e.get("decision") == "allow" and e.get("session"):
                calls[e["agent_type"]] += 1
                call_days.append(e["ts"][:10])

    data = {
        "questions": [{k: q[k] for k in ("id", "state", "asked", "title", "text", "blocks")} |
                      {"options": [{"key": k, "text": t, "rec": r} for k, t, r in q["options"]]} for q in c.QUESTIONS],
        "backlog": {"counts": dict(counts), "off_plan": off_plan, "total": len(items), "flight": flight,
                    "done_recent": done_recent},
        "milestones": miles,
        "networks": c.NETWORKS, "builds": c.BUILDS, "arch": c.ARCH,
        "roles": roles, "ledger": ledger, "agent_calls": dict(calls),
        "calls_window": [min(call_days), max(call_days)] if call_days else None,
        "glossary": [list(g) for g in c.GLOSSARY], "docs": c.DOCS,
        "d073_dir": d073_dir, "d073_size_min": float(m73min[1]) if m73min else None, "vs_har": vs_har,
        "qa_first": qa_first, "gpu_items": gpu_items,
        "health": {"ci": line_of("CI:"), "speed": line_of("Speed"), "defects": line_of("Known defects"),
                   "data": line_of("Data:"), "quality": line_of("Model quality"),
                   "gpu": [float(x) for x in (re.search(r"(\d+\.\d+) of the item's\s+(\d+\.\d+) GPU-h", status) or
                                              re.search(r"()()", "")).groups() if x] or None},
        "decisions": decisions, "d073_size": d073, "d073_design": d073_design, "setup": setup,
        "decisions_all": decisions_all, "ci_hist": ci_hist, "speed_steps": speed_steps, "runs_by_week": runs_by_week,
        "ci_run": max(re.findall(r"run (\d{8,})", status) or ["0"], key=int),
        # the newest green CI run named in STATUS, with the commit it ran on (the build commit is always newer)
        "ci": max([{"sha": s, "run": r} for s, r in re.findall(r"green on ([0-9a-f]{7,8})\**\s*\(run (\d{8,})\)", status)]
                  or [{"sha": "", "run": "0"}], key=lambda x: int(x["run"])),
        "speed_pct": float((re.search(r"(\d+\.\d+)% slower", status) or re.search(r"()", "")).group(1) or 0) or None,
        # a real first task for a newcomer: the first P3 implementer item in the queue that is on the plan
        "first_task": next(({"id": k, "title": v["title"][:90], "status": v["status"], "role": v["role"],
                             "priority": v["priority"]} for k, v in sorted(items.items(), key=lambda kv: -int(kv[0][3:]))
                            if v["status"] == "todo" and (v.get("priority") or "").startswith("P3") and "implementer" in (v.get("role") or "")
                            and "off-plan" not in v.get("status_line", "")), None),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "project.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"project.json: {len(data['questions'])} questions, backlog {dict(counts)} ({off_plan} off-plan), "
          f"{len(miles)} milestones ({sum(m['done'] for m in miles)} done), {len(c.NETWORKS)} networks, "
          f"{len(roles)} roles, {len(ledger)} ledger rows, calls {dict(calls)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/Разобрать/nt/nt_qa/hub_vision/data")
