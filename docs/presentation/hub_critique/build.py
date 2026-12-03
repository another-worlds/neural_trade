"""Build presentations/9_hub_critique.html: the hub critique and the practice of comparable systems (owner request of
2026-12-03: "прокритикуй хаб ... глубоко исследуй инструментарий и практики подобных систем"). Russian, for the owner.

Sources:
- the research: docs/research/2026-12-03-hub-critique/wf_*.json (workflow wf_ea525545-5c7; SCOPE.md has its criteria);
- the Russian layer: ru.py (the lead's translation), checked here: every item has a translation, and every number in a
  Russian text is in its English source (D-074: a translation may not add or change a number);
- the four tiles are recomputed at build time from the project's files (docs/hub/content.py, docs/hub/data/
  backlog_items.json, docs/hub/out/hub.html, docs/ROADMAP.md), not copied from the research;
- question H comes from docs/hub/content.py QUESTIONS, the same entry the hub's «Вопросы» tab shows.
Style and chart helpers come from ../strategy_vision/template.html at build time.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/hub_critique/build.py
"""
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
RES = REPO / "docs" / "research" / "2026-12-03-hub-critique"
HUB = REPO / "docs" / "hub"
OUT = REPO / "presentations" / "9_hub_critique.html"
REPORT_PAGES = ["5_strategy_vision", "6_architecture_paths", "7_night_funnel", "8_training_control"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def j(name):
    return json.loads((RES / f"wf_{name}.json").read_text(encoding="utf-8"))


hb = load_module("hub_build", HUB / "build.py")      # its number regexes and status rules, so both pages agree
ru = load_module("hub_critique_ru", HERE / "ru.py")


def same_numbers(where, ru_texts, en_text):
    """Every number in the Russian texts must be in the English source text (to the digits written). The English text
    quotes Russian strings at times ("«+0,055 … подтверждено»"), so a decimal comma there counts as a decimal point too."""
    en_dot = re.sub(r"(\d),(\d)", r"\1.\2", en_text)
    for t in ru_texts:
        for n in hb.numbers(t):
            if not (hb.in_text(n, en_text) or hb.in_text(n, en_dot)):
                raise SystemExit(f"{where}: {n} is not in its English source")


def tiles():
    """Four facts recomputed from the project's files at build time."""
    c = load_module("hub_content", HUB / "content.py")
    items = json.loads((HUB / "data" / "backlog_items.json").read_text(encoding="utf-8"))["items"]
    feats = [f for s in c.SECTIONS for f in s["features"]]
    wip = [f for f in feats if hb.status_of(f, items) == "в работе"]
    wip_real = [f for f in wip if any(items.get(i, {}).get("status") == "in-progress" for i in hb.item_ids(f, items))]
    acc = next(s for s in c.SECTIONS if s["name"] == "Точность прогноза")
    acc_done = sum(hb.status_of(f, items) == "готово" for f in acc["features"])
    page = (HUB / "out" / "hub.html").read_text(encoding="utf-8")
    linked = [p for p in REPORT_PAGES if p in page]
    road = (REPO / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
    mvp = re.findall(r"^## (MVP-\d+)[^\n]*", road, re.M)
    mvp_done = [m for m in re.findall(r"^## (MVP-\d+[^\n]*)", road, re.M) if "(done" in m]
    return [
        {"big": f"{len(wip_real)} из {len(wip)}", "cls": "b",
         "lbl": "функций с пометкой «в работе» действительно в работе: у остальных задачи заблокированы, остановлены или "
                "статус выставлен вручную",
         "how": "посчитано при сборке: статусы функций по правилу хаба (docs/hub/build.py) и статусы задач из "
                "docs/hub/data/backlog_items.json"},
        {"big": f"{round(100 * acc_done / len(acc['features']))}%", "cls": "a",
         "lbl": "зелёной полосы у раздела «Точность прогноза», хотя его цель «лучше простых моделей» не достигнута",
         "how": "доля готовых функций раздела в docs/hub/content.py; цель и вывод о ней — STATUS «Model quality»"},
        {"big": f"{len(linked)} из {len(REPORT_PAGES)}", "cls": "d",
         "lbl": "ваших страниц-отчётов 5–8 связаны с хабом",
         "how": "поиск имён файлов presentations/5…8 в опубликованной странице docs/hub/out/hub.html"},
        {"big": f"{len(mvp_done)} из {len(set(mvp))}", "cls": "c",
         "lbl": "вех MVP закрыта, а на «Обзоре» вех нет вовсе — только счётчики функций",
         "how": "заголовки вех в docs/ROADMAP.md с пометкой «done»"},
    ]


def marks(lesson):
    """The research's own comparison marks in a practice's lesson: (better), (equal), (worse)."""
    return [m for m in ("better", "equal", "worse") if f"({m})" in lesson]


def main():
    synth, audit, verify, meta = j("synth"), j("audit"), j("verify"), j("meta")
    # coverage of the translation
    if len(ru.STRENGTHS) != len(synth["strengths"]) or len(ru.WEAKNESSES) != len(synth["weaknesses"]):
        raise SystemExit("ru.py: strengths or weaknesses do not match the research in number")
    if len(ru.JOBS) != len(audit["jobs"]) or len(ru.CRITERIA) != len(synth["criteria"]):
        raise SystemExit("ru.py: jobs or criteria do not match the research in number")
    pnames = [p["name"] for p in synth["practices"]]
    if set(pnames) != set(ru.PRACTICES):
        raise SystemExit(f"ru.py PRACTICES differ: missing {sorted(set(pnames) - set(ru.PRACTICES))}, "
                         f"extra {sorted(set(ru.PRACTICES) - set(pnames))}")
    ranks = sorted(r["rank"] for r in synth["recommendations"])
    if ranks != sorted(ru.RECS):
        raise SystemExit(f"ru.py RECS ranks {sorted(ru.RECS)} differ from the research's {ranks}")
    if {p["area"] for p in synth["practices"]} - set(ru.AREAS):
        raise SystemExit("ru.py AREAS lacks an area")
    # numbers in the translation come from the English source of the same item
    same_numbers("verdict", [ru.VERDICT], synth["answer"])
    for i, (x, (t, d)) in enumerate(zip(synth["strengths"], ru.STRENGTHS)):
        same_numbers(f"strength {i}", [t, d], x["title"] + " " + x["detail"])
    for i, (x, (t, d)) in enumerate(zip(synth["weaknesses"], ru.WEAKNESSES)):
        same_numbers(f"weakness {i}", [t, d], x["title"] + " " + x["detail"] + " " + " ".join(x["evidence"]))
    for i, (x, (q, g)) in enumerate(zip(audit["jobs"], ru.JOBS)):
        same_numbers(f"job {i}", [q, g], x["question"] + " " + x["where_or_gap"])
    for p in synth["practices"]:
        same_numbers(f"practice {p['name']}", [ru.PRACTICES[p["name"]]], p["name"] + " " + p["lesson"])
    recs = {r["rank"]: r for r in synth["recommendations"]}
    for k, r in ru.RECS.items():
        e = recs[k]
        same_numbers(f"rec {k}", list(r.values()), " ".join(str(e[f]) for f in ("title", "what", "why", "risks", "decision_check")))
    same_numbers("refuted", ru.REFUTED, " ".join(synth["refuted"]))
    same_numbers("unverified", ru.UNVERIFIED, " ".join(synth["unverified"]))
    for i, (x, t) in enumerate(zip(synth["criteria"], ru.CRITERIA)):
        same_numbers(f"criterion {i}", [t], x["criterion"] + " " + x["note"])
    # question H, as the hub shows it
    c = load_module("hub_content_q", HUB / "content.py")
    qh = next(q for q in c.QUESTIONS if q["id"] == "H")
    # the research's cost
    agents = [a for a in meta["workflowProgress"] if a.get("type") == "workflow_agent"]
    t0 = min(a["startedAt"] for a in agents)
    t1 = max(a["startedAt"] + a["durationMs"] for a in agents)
    ceiling = float(re.search(r"about (\d+(?:\.\d+)?)M tokens", (RES / "SCOPE.md").read_text(encoding="utf-8")).group(1))
    cost = {"agents": meta["agentCount"], "tokens": meta["totalTokens"], "tools": meta["totalToolCalls"],
            "minutes": round((t1 - t0) / 60000), "ceiling_m": ceiling,
            "per_agent": [{"label": a["label"], "tokens": a["tokens"], "minutes": round(a["durationMs"] / 60000),
                           "tools": a["toolCalls"]} for a in agents]}
    # sources, numbered
    srcs, seen = [], {}

    def cite(urls):
        out = []
        for u in urls:
            m = re.match(r"(\S+)(?:\s+\((.+)\))?$", u.strip())
            url, note = m.group(1), m.group(2) or ""
            if url not in seen:
                seen[url] = len(srcs) + 1
                srcs.append({"url": url, "note": note})
            out.append(seen[url])
        return out

    practices = [{"area": ru.AREAS[p["area"]], "name": p["name"], "lesson": ru.PRACTICES[p["name"]],
                  "marks": marks(p["lesson"]), "src": cite(p["sources"])} for p in synth["practices"]]
    recs_out = [dict(rank=k, impact=recs[k]["impact"], effort=recs[k]["effort"], owner=recs[k]["needs_owner"],
                     viewpoints=recs[k]["viewpoints"], src=cite(recs[k]["sources"]), **ru.RECS[k]) for k in sorted(ru.RECS)]
    data = {
        "verdict": ru.VERDICT, "tiles": tiles(), "viewpoints": ru.VIEWPOINTS,
        "jobs": [{"vp": x["viewpoint"], "ans": x["answered"], "q": q, "gap": g} for x, (q, g) in zip(audit["jobs"], ru.JOBS)],
        "strengths": [{"title": t, "line": d, "vps": x["viewpoints"], "ev": x["evidence"]}
                      for x, (t, d) in zip(synth["strengths"], ru.STRENGTHS)],
        "weaknesses": [{"title": t, "line": d, "vps": x["viewpoints"], "sev": x["severity"], "ev": x["evidence"]}
                       for x, (t, d) in zip(synth["weaknesses"], ru.WEAKNESSES)],
        "practices": practices, "recs": recs_out,
        "verify": [[k, v, n] for (k, v), n in sorted(Counter((c["kind"], c["verdict"]) for c in verify["checks"]).items())],
        "refuted": ru.REFUTED, "unverified": ru.UNVERIFIED,
        "criteria": [{"text": t, "met": x["met"]} for x, t in zip(synth["criteria"], ru.CRITERIA)],
        "question": {"id": qh["id"], "title": qh["title"], "text": qh["text"],
                     "options": [{"key": k, "text": t, "rec": bool(r)} for k, t, r in qh["options"]]},
        "cost": cost, "sources": srcs,
    }
    page_sv = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page_sv, re.S).group(1)
    helpers = page_sv[page_sv.index('const NS = "http://www.w3.org/2000/svg";'):page_sv.index("const RENDER = {};")]
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__DATA__*/{}", blob),
                   encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; tiles {[t['big'] for t in data['tiles']]}; "
          f"{len(data['jobs'])} jobs, {len(data['weaknesses'])} weaknesses, {len(practices)} practices, {len(recs_out)} recs, "
          f"{len(srcs)} sources; cost {cost['tokens']} tokens in {cost['minutes']} min")


if __name__ == "__main__":
    main()
