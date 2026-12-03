"""The concept screens' data (hub vision board, 2026-12-03), read from the hub's data model (NT-349).

Every fact comes from `docs/hub/model.py` (`build_model`, validated against `docs/hub/schema/`), which reads repository
files only (D-074). This script only reshapes the model into the keys the concept page (`concept.html`) reads, and adds
the curated texts of `docs/hub/content.py` that are not facts (glossary, docs, builds, architecture).

Writes <out>/project.json. The owner's personal aggregates (work rhythm, other projects) are not made here and never
enter the repository, which is public (they live in the local nt_qa folder).

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_vision/data_gen.py D:/Разобрать/nt/nt_qa/hub_vision/data
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CALLS_SINCE = "2026-11-27"   # the concept's agent-call window: the session of D-069 onward

# the concept's short codes for who holds an item in flight
SHORT = {"implementer": "impl", "implementer-maths": "impl", "experimenter": "exp", "experimenter-maths": "exp",
         "owner": "owner"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def project(model, c):
    """The concept's project.json from the model and the curated content."""
    miles = []
    for m in model["milestones"]:
        st = Counter(i["status"] for i in m["items"])
        miles.append(dict(m, exit_status=dict(st),
                          open=[i for i in m["items"] if i["status"] not in ("done", "dropped")]))
    flight = [dict({k: v for k, v in f.items() if k != "why"}, holder=SHORT.get(f["holder"], "lead"),
                   worker=SHORT.get(f["worker"], "lead")) for f in model["flight"]]
    ac = model["agent_calls"]
    calls, days = Counter(), []
    for e in ac["calls"]:
        if e["day"] >= CALLS_SINCE:
            calls[e["agent_type"]] += e["n"]
            days.append(e["day"])
    f = model["facts"]
    by_dec = model["decisions"]
    return {
        "questions": [{k: q[k] for k in ("id", "state", "asked", "title", "text", "blocks", "options")}
                      for q in model["questions"]],
        "backlog": dict(model["backlog"], flight=flight),
        "milestones": miles,
        "networks": [dict(n, src=n["source"]) for n in model["networks"]], "builds": c.BUILDS, "arch": c.ARCH,
        "roles": model["model_table"], "ledger": model["ledger"], "agent_calls": dict(calls),
        "calls_window": [min(days), max(days)] if days else None,
        "glossary": [list(g) for g in c.GLOSSARY], "docs": c.DOCS,
        "d073_dir": f["d073_dir"], "d073_size_min": f["d073_size_min"], "vs_har": f["vs_har"],
        "qa_first": f["qa_first"], "gpu_items": f["gpu_items"],
        "health": dict(f["health"], gpu=f["gpu_spent"]),
        "decisions": [{"id": d["id"], "title": d["title"], "by": d["by"], "see": ", ".join(d["see"])} for d in by_dec][-12:],
        "d073_size": f["d073_size"], "d073_design": f["d073_design"], "setup": f["setup"],
        "decisions_all": [{"id": d["id"], "date": d["date"], "by": d["by"], "title": d["title"]} for d in by_dec],
        "ci_hist": model["ci_runs"], "speed_steps": f["speed_steps"], "runs_by_week": model["runs_per_week"],
        "ci_run": f["ci_run"], "ci": f["ci_latest"], "speed_pct": f["speed_pct"], "first_task": f["first_task"],
    }


def main(out):
    hm = load("hub_model", REPO / "docs/hub/model.py")
    model = hm.build_model(REPO)
    errors = hm.validate(model, REPO)
    if errors:
        raise SystemExit("the hub model does not validate:\n" + "\n".join(errors))
    c = load("hub_content", REPO / "docs/hub/content.py")
    data = project(model, c)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "project.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    b = data["backlog"]
    print(f"project.json: {len(data['questions'])} questions, backlog {b['counts']} ({b['off_plan']} off-plan), "
          f"{len(data['milestones'])} milestones ({sum(m['done'] for m in data['milestones'])} done), "
          f"{len(data['networks'])} networks, {len(data['roles'])} roles, {len(data['ledger'])} ledger rows, "
          f"calls {data['agent_calls']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "D:/Разобрать/nt/nt_qa/hub_vision/data")
