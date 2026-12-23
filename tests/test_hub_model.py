"""The hub's data model (NT-349, D-079): it builds from the repository, validates against its JSON Schemas, catches
mutated records, carries every owner question, every numeric tolerance with its source line, and the roles whose agents'
model and effort equal their files' frontmatter. Reads repository files only (no agent ledger, no git history)."""
import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HUB = REPO / "docs" / "hub"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def hm():
    pytest.importorskip("jsonschema")
    return _load("hub_model_under_test", HUB / "model.py")


@pytest.fixture(scope="module")
def model(hm):
    return hm.build_model(REPO)


def test_model_builds_on_the_repository_and_validates(hm, model):
    assert hm.validate(model, REPO) == []
    assert set(model) == set(hm.KINDS)
    for key in ("questions", "decisions", "milestones", "flight", "roles", "tolerances", "networks", "ci_runs",
                "runs_per_week", "raid"):
        assert model[key], key


def test_every_schema_is_draft_2020_12_and_closed(hm):
    from jsonschema import Draft202012Validator

    for name, _ in hm.KINDS.values():
        schema = json.loads((HUB / "schema" / f"{name}.schema.json").read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema", name
        assert schema["additionalProperties"] is False, name
        Draft202012Validator.check_schema(schema)


def test_committed_model_json_validates(hm):
    committed = json.loads((HUB / "data" / "model.json").read_text(encoding="utf-8"))
    assert hm.validate(committed) == []


@pytest.mark.parametrize("part, mutate, expect", [
    ("questions", lambda r: r.pop("asked"), "'asked' is a required property"),
    ("roles", lambda r: r.pop("holder"), "'holder' is a required property"),
    ("decisions", lambda r: r.pop("by"), "'by' is a required property"),
    ("roles", lambda r: r.__setitem__("kind", "robot"), "'robot' is not one of"),
    ("questions", lambda r: r.__setitem__("state", "maybe"), "'maybe' is not one of"),
    ("raid", lambda r: r.__setitem__("likelihood", 4), "4 is greater than the maximum of 3"),
    ("raid", lambda r: r.__setitem__("kind", "worry"), "'worry' is not one of"),
    ("networks", lambda r: r.__setitem__("extra", 1), "Additional properties are not allowed"),
])
def test_a_mutated_record_fails_validation(hm, model, part, mutate, expect):
    bad = copy.deepcopy(model)
    mutate(bad[part][0])
    errors = hm.validate(bad)
    assert any(e.startswith(f"{part}[0]") and expect in e for e in errors), errors


def test_a_mutated_object_part_fails_validation(hm, model):
    bad = copy.deepcopy(model)
    bad["delegation"]["level"] = "full"
    assert any(e.startswith("delegation") and "'full' is not one of" in e for e in hm.validate(bad))
    bad = copy.deepcopy(model)
    del bad["facts"]
    assert "facts: missing" in hm.validate(bad)


def _status_questions():
    text = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    sec = re.search(r"(?ms)^## Waiting for the owner[^\n]*\n(.*?)(?=^## )", text).group(1)
    out, group = {}, None
    for line in sec.splitlines():
        if line.startswith("Live"):
            group = "live"
        elif line.startswith("Parked"):
            group = "parked"
        m = re.match(r"^- \*\*([A-Z]{1,2}\d*|NT-\d+)\*\* \((20\d\d-\d\d-\d\d)\)", line)
        if m:
            out[m.group(1)] = (group, m.group(2))
    return out


def test_every_status_question_is_in_the_model_with_its_date(model):
    st = _status_questions()
    assert st, "STATUS lists no question"
    got = {q["id"]: (q["state"], q["asked"]) for q in model["questions"]}
    assert got == st
    assert {"live", "parked"} <= {g for g, _ in st.values()} or len(st) < 2


def test_tolerances_cover_every_numeric_limit_with_its_source_line(hm, model):
    """Every limit phrase in OPERATING_MODEL "Escalate to the owner" and "Sweeps and pre-registered studies", and the
    repair-round limit of "The work loop", falls inside the quoted source sentence of a tolerance."""
    opm = (REPO / "docs" / "OPERATING_MODEL.md").read_text(encoding="utf-8")
    ids = {t["id"] for t in model["tolerances"]}
    assert {"gpu_item", "sweep_launch", "repair_rounds", "research_tokens"} <= ids
    limit = re.compile(r"\b(?:at most|at least|about|N =)\s*\**\s*(\d+|one|two|three|once)\b(?! night)|(\d+)-hour cap",
                       re.I)
    words = {"one": 1, "once": 1, "two": 2, "three": 3}
    found = 0
    for heading in ("Escalate to the owner", "Sweeps and pre-registered studies", "The work loop"):
        body = re.search(r"(?ms)^## " + re.escape(heading) + r"[^\n]*\n(.*?)(?=^## )", opm).group(1)
        flat = hm.norm(body)
        spans = []   # (start, end, limit) of every quoted source sentence in this section
        for t in model["tolerances"]:
            for s in [t["source"]] + t["also"]:
                if s["file"] == "docs/OPERATING_MODEL.md" and s["section"] == heading:
                    q = hm.norm(s["quote"])
                    spans.append((flat.index(q), flat.index(q) + len(q), t["limit"]))
        mentions = [m for m in limit.finditer(flat)
                    if heading != "The work loop" or "repair" in flat[m.start():m.start() + 40]]
        found += len(mentions)
        for m in mentions:
            raw = (m.group(1) or m.group(2)).lower()
            value = words.get(raw) or int(raw)
            assert any(a <= m.start() < b and lim == value for a, b, lim in spans), \
                f"{heading}: {m.group(0)!r} at {flat[m.start() - 60:m.end() + 40]!r}"
    assert found >= 15, found   # the scan sees the limits, so the check above is not vacuous
    gpu = next(t for t in model["tolerances"] if t["id"] == "gpu_item")
    assert gpu["limit"] == 3 and gpu["source"]["line"] and "GPU" in gpu["source"]["quote"]
    rr = next(t for t in model["tolerances"] if t["id"] == "repair_rounds")
    assert rr["limit"] == 2


LEDGER = ("| item | implementer | QA rounds |\n|---|---|---|\n"
          "| NT-901 | implementer: 300k (with NT-902, 437 (3)) | qa: 120k, FAIL, PASS |\n"
          "| NT-903 | implementer-maths: 200k | qa-deep: 80k, PASS |\n"
          "| NT-904 | implementer: 50k | lead-verified |\n")


def test_the_agent_ledger_is_read_from_the_file_status_names(hm, tmp_path):
    """NT-518: a night of 70 agents does not fit STATUS; without its table the owner's page showed zero tokens."""
    f = tmp_path / "runs" / "impl_logs" / "night" / "agents.md"
    f.parent.mkdir(parents=True)
    f.write_text("# Agents\n\n" + LEDGER + "\n## By agent\n\n| agent | role |\n|---|---|\n| x 999k | qa |\n", encoding="utf-8")
    status = "- **Agent ledger:** 3 agents, one row per work in\n  `runs/impl_logs/night/agents.md`.\n- **Other:** `runs/x.md`\n"
    file, text = hm.ledger_source(tmp_path, status)
    assert file == "runs/impl_logs/night/agents.md"
    assert [tuple(r[k] for k in ("item", "impl_k", "qa_k", "tokens_k", "fails", "rounds")) for r in hm.ledger_rows(text)] == [
        ("NT-901", 300, 120, 420, 1, 2), ("NT-903", 200, 80, 280, 0, 1), ("NT-904", 50, 0, 50, 0, 0)]
    # STATUS's own table wins; no table and no file is an empty ledger; a named file without the table fails the build
    assert hm.ledger_source(tmp_path, status + LEDGER)[0] == "docs/STATUS.md"
    assert hm.ledger_rows(hm.ledger_source(tmp_path, "- **Agent ledger:** none\n")[1]) == []
    f.write_text("# Agents\n", encoding="utf-8")
    with pytest.raises(ValueError, match="agents.md.*no table"):
        hm.ledger_source(tmp_path, status)


def test_first_round_counts_come_from_the_session_ledger(hm):
    dec = "QA failed 6 of 14 items on their first round.\n  That is 43%, against 26 of 95 items before (x)"
    assert hm.qa_first(dec, hm.ledger_rows(LEDGER)) == {"session": [1, 2], "before": [32, 109]}
    assert hm.qa_first(dec, []) == {"session": [6, 14], "before": [26, 95]}      # no ledger: D-077's own pair
    assert hm.qa_first("nothing", []) is None


def test_the_newcomers_first_task_carries_a_role_the_page_can_name(model):
    """The page prints the role by its Russian name. The item's backlog role field may say more than the role
    ('implementer; lead-verified by its tests (D-060)', NT-522), and its English words then reached the page."""
    first = model["facts"]["first_task"]
    assert first is None or first["role"] in {r["id"] for r in model["roles"]}


def test_tolerance_use_comes_from_status(model):
    status = (REPO / "docs" / "STATUS.md").read_text(encoding="utf-8")
    gpu = next(t for t in model["tolerances"] if t["id"] == "gpu_item")
    line = re.search(r"- \*\*GPU:\*\* ([^\n]*)", status)
    if line and re.search(r"NT-\d+\D*?\d+(?:\.\d+)? GPU-h", line.group(1)):
        assert gpu["use"], "STATUS records GPU per item, the model does not"
        for u in gpu["use"]:
            assert u["item"] in line.group(1)


def _frontmatter(path):
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    head = text.split("\n---", 1)[0]
    return dict((k.strip(), v.strip()) for k, _, v in (ln.partition(":") for ln in head.splitlines()[1:]) if v)


def test_every_agent_role_names_an_existing_file_with_its_model_and_effort(model):
    roles = {r["id"]: r for r in model["roles"]}
    for need in ("owner", "lead", "implementer", "implementer-maths", "experimenter", "experimenter-maths", "qa",
                 "qa-deep", "tracker", "newcomer", "owner-delegate"):
        assert need in roles, need
    for r in roles.values():
        if r["agent_file"]:
            path = REPO / r["agent_file"]
            assert path.exists(), r["agent_file"]
            fm = _frontmatter(path)
            assert fm.get("name") == r["id"], r["id"]
            assert r["model"] == fm.get("model"), r["id"]
            assert r["effort"] == fm.get("effort"), r["id"]
        elif r["kind"] == "agent" and r["id"] != "newcomer-test":
            assert r["id"] == "lead" and r["model"] and r["effort"]
    # every agent file in .claude/agents/ has its role
    files = {p.stem for p in (REPO / ".claude" / "agents").glob("*.md")}
    assert files <= set(roles)


def test_roles_holders_and_stand_ins(model):
    roles = {r["id"]: r for r in model["roles"]}
    assert roles["owner"]["accountable"] and roles["owner"]["stand_in"] == "owner-delegate"
    assert roles["newcomer"]["stand_in"] == "newcomer-test" and roles["newcomer-test"]["holder"] == "встроенный агент Explore"
    assert sum(r["accountable"] for r in roles.values()) == 1
    for r in roles.values():
        if r["kind"] == "agent":
            assert r["stand_in"] == "person", r["id"]


def test_delegation(model):
    d = model["delegation"]
    assert d["level"] == "off" and d["deadline_days"] == 21
    assert [x["id"] for x in d["levels"]] == ["off", "precedent", "precedent_and_defaults"]
    assert len(d["never"]) == 8 and all(x["rule"] for x in d["never"])
    assert (REPO / d["log"]).exists()


def test_never_list_matchers_cover_the_delegation(hm, model):
    assert {n["id"] for n in model["delegation"]["never"]} == set(hm.NEVER_MATCH)
    qs = {q["id"]: q for q in model["questions"]}
    if "J" in qs:   # the delegation question touches the delegation itself, so it is never the delegate's
        assert "delegation" in qs["J"]["never_hits"]
    for qid in ("J", "G", "D", "A"):   # reserved to the owner: the delegation, GPU over the cap, direction, the machine
        if qid in qs:
            assert qs[qid]["delegable"] is False and qs[qid]["never_hits"], qid
    for q in qs.values():
        assert q["delegable"] is (not q["never_hits"]), q["id"]


def test_default_and_reversible_come_from_content_py_only(hm, model):
    content = {q["id"]: q for q in hm._load("hub_content_t", HUB / "content.py").QUESTIONS}
    for q in model["questions"]:
        assert q["default"] == content[q["id"]]["default"], q["id"]
        assert q["reversible"] is content[q["id"]]["reversible"], q["id"]
    # reversible and delegable are separate properties: some question is reversible yet not delegable
    assert any(q["reversible"] and not q["delegable"] for q in model["questions"])


def test_the_queue_keeps_the_order_of_status_next(hm):
    """NT-518: the page's «Дальше» shows the first items of STATUS "Next". Ranges used to come before single ids, so
    the small items of a range at the end of the list stood first."""
    assert hm.ids_in("NT-516, NT-497 to NT-499 and NT-062; NT-497") == ["NT-516", "NT-497", "NT-498", "NT-499", "NT-062"]
    assert hm.ids_in("NT-031 to\n  NT-032, NT-030") == ["NT-031", "NT-032", "NT-030"]
    status = ("## In progress\n\n- NT-001\n\n## Next\n\n0. **Owner gates:**\n   - question B: opens NT-514;\n"
              "1. **Lead, first:** CI.\n2. **Implementer slot:** NT-516 (with NT-458); NT-497 to NT-498;\n"
              "3. **Experimenter slot:** NT-482, after question B NT-514.\n\n## Later\n\n- NT-002\n")
    assert hm.queue_ids(status) == ["NT-516", "NT-458", "NT-497", "NT-498", "NT-482", "NT-514"]
    gates_only = "## Next\n\n0. **Owner gates:** NT-514.\n1. **Implementer slot:** NT-516.\n"
    assert hm.queue_ids(gates_only) == ["NT-516", "NT-514"]
    assert hm.queue_ids("no such section") == []


@pytest.mark.parametrize("key", ["reversible", "default"])
def test_a_question_without_default_or_reversible_fails(hm, model, key):
    bad = copy.deepcopy(model)
    del bad["questions"][0][key]
    assert any(e.startswith("questions[0]") and f"'{key}' is a required property" in e for e in hm.validate(bad))


def test_a_content_question_without_reversible_fails_the_build(hm, monkeypatch):
    """The model does not invent a missing `reversible`: built from a content.py that lacks it, it fails validation."""
    real = hm._load

    def patched(name, path):
        mod = real(name, path)
        if Path(path).name == "content.py":
            mod.QUESTIONS = [dict(q) for q in mod.QUESTIONS]
            del mod.QUESTIONS[0]["reversible"]
        return mod

    monkeypatch.setattr(hm, "_load", patched)
    errors = hm.validate(hm.build_model(REPO))
    assert any("'reversible' is a required property" in e for e in errors), errors


def test_raid_ids_are_stable_and_unique(hm, model):
    ids = [r["id"] for r in model["raid"]]
    assert len(ids) == len(set(ids))
    for r in model["raid"]:
        assert r["id"].split(":")[0] == r["kind"], r["id"]
    assert ids == [r["id"] for r in hm.build_model(REPO)["raid"]]   # the same on a second build
    live = [q["id"] for q in model["questions"] if q["state"] == "live"]
    assert {f"dependency:question-{q}" for q in live} <= set(ids)
    bad = copy.deepcopy(model)
    bad["raid"][1]["id"] = bad["raid"][0]["id"]
    assert any(e.startswith("raid: an id repeats") for e in hm.validate(bad))


def test_agent_calls_count_only_entries_with_a_session(hm, tmp_path):
    root = tmp_path
    (root / ".claude").mkdir()
    assert hm.agent_calls(root)["source"] == "absent"
    lines = [{"ts": "2026-12-03T10:00:00", "agent_type": "qa", "decision": "allow", "session": "s1"},
             {"ts": "2026-12-03T10:01:00", "agent_type": "qa", "decision": "allow", "session": "s1"},
             {"ts": "2026-12-03T10:02:00", "agent_type": "implementer", "decision": "allow"},
             {"ts": "2026-12-03T10:03:00", "agent_type": "general-purpose", "decision": "deny", "session": "s1"}]
    (root / ".claude" / "agent_ledger.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    rec = hm.agent_calls(root)
    assert rec["source"] == "present" and rec["with_session"] == 3 and rec["without_session"] == 1
    assert rec["calls"] == [{"day": "2026-12-03", "agent_type": "qa", "n": 2}]
    assert "1" in rec["note"]


def test_explicit_reserved_rules_join_the_regex_hits(hm, model):
    """NT-350 criterion 14: content.py may list a question's reserved rules (`never`); the model unions them with the
    NEVER_MATCH hits. Question B's option (c) is an exception to the owner's D-050, which no regex sees."""
    content = {q["id"]: q for q in hm._load("hub_content_t14", HUB / "content.py").QUESTIONS}
    assert content["B"]["never"] == ["D-050"]
    assert content["NT-050"]["never"] == ["D-024"]
    qs = {q["id"]: q for q in model["questions"]}
    for qid in ("B", "NT-050"):
        if qid in qs:
            assert qs[qid]["delegable"] is False, qid
            assert "reserved_cost" in qs[qid]["never_hits"], qid


def test_never_match_ignores_case(hm, model):
    """QA of NT-349: the case-sensitive `budget` missed NT-050's "Budget heads-up"."""
    dlg = model["delegation"]
    for text, rule in (("Budget heads-up for the first sweep", "reserved_cost"), ("PUBLISH the page", "publish"),
                       ("the Architecture Path", "direction")):
        assert hm.re.search(hm.NEVER_MATCH[rule], hm.norm(text), hm.re.IGNORECASE), text
    # the model's own matching ignores case too: a question whose only hit is an upper-case word is not delegable
    status = ("## Waiting for the owner (1 open: 0 live, 1 parked)\n\nParked (x):\n\n"
              "- **Z9** (2026-10-07) BUDGET heads-up for a sweep.\n")

    class C:
        QUESTIONS = [{"id": "Z9", "options": [("a", "да", True)], "default": "нет", "reversible": True}]
    qs = hm.questions(C, status, dlg, {}, hm.date(2026, 12, 3))
    assert qs[0]["never_hits"] == ["reserved_cost"] and qs[0]["delegable"] is False


def test_validate_reports_a_tolerance_without_source(hm, model):
    bad = copy.deepcopy(model)
    del bad["tolerances"][0]["source"]
    errors = hm.validate(bad, REPO)     # an error list, not a KeyError
    assert any(e.startswith("tolerances[0]") and "'source' is a required property" in e for e in errors), errors
    assert any("no source" in e for e in errors), errors


def test_reserved_hits_map_rules_and_refuse_unknown_ones(hm, model):
    dlg = model["delegation"]
    owner = {d["id"] for d in model["decisions"] if d["by"] == "owner"}
    lead = next(d["id"] for d in model["decisions"] if d["by"] == "lead")
    assert hm.reserved_hits("X", ["publish"], dlg, owner) == ["publish"]
    assert hm.reserved_hits("X", ["D-050"], dlg, owner) == ["reserved_cost"]
    assert hm.reserved_hits("X", None, dlg, owner) == []
    for bad in (lead, "D-999", "no_such_rule"):
        with pytest.raises(SystemExit, match="reserved rule"):
            hm.reserved_hits("X", [bad], dlg, owner)


def test_reserved_rules_are_a_union_not_a_replacement(hm, monkeypatch):
    """A question with regex hits keeps them when content.py adds a rule; the order follows the never-list."""
    real = hm._load

    def patched(name, path):
        mod = real(name, path)
        if Path(path).name == "content.py":
            mod.QUESTIONS = [dict(q) for q in mod.QUESTIONS]
            for q in mod.QUESTIONS:
                if q["id"] == "G":
                    q["never"] = ["delete"]
        return mod

    monkeypatch.setattr(hm, "_load", patched)
    model = hm.build_model(REPO)
    qs = {q["id"]: q for q in model["questions"]}
    if "G" not in qs:
        pytest.skip("question G is answered")
    order = [n["id"] for n in model["delegation"]["never"]]
    hits = qs["G"]["never_hits"]
    assert "delete" in hits and "gpu_over_limit" in hits
    assert hits == [i for i in order if i in hits]


def test_done_since_handoff_compares_with_the_handoff_backlog(hm, tmp_path):
    """NT-350 criterion 2: a first visit counts the items done now that were not done at the newest "Handoff:" commit,
    parsed from that commit's BACKLOG by the same parser (an item done before the handoff does not count again)."""
    import subprocess

    def run(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "docs").mkdir()
    backlog = ("### NT-101\n\n**Old done**\n\n- **status:** done (2026-12-01)\n\n"
               "### NT-102\n\n**Then todo**\n\n- **status:** todo\n\n"
               "### NT-103\n\n**Then blocked**\n\n- **status:** blocked (2026-12-02)\n")
    (tmp_path / "docs" / "BACKLOG.md").write_text(backlog, encoding="utf-8")
    run("init", "-q")
    run("-c", "user.name=t", "-c", "user.email=t@t", "add", "docs/BACKLOG.md")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "Handoff: test")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "later work")
    now = {"NT-101": {"status": "done"}, "NT-102": {"status": "done"}, "NT-103": {"status": "blocked"},
           "NT-104": {"status": "done"}}
    got = hm.done_since_handoff(tmp_path, now)
    assert got["ids"] == ["NT-102", "NT-104"]
    assert re.fullmatch(r"[0-9a-f]{8}", got["commit"]) and re.fullmatch(r"20\d\d-\d\d-\d\d", got["date"])


def test_done_since_handoff_without_history_is_empty(hm, tmp_path):
    assert hm.done_since_handoff(tmp_path, {"NT-101": {"status": "done"}}) == {"commit": None, "date": None, "ids": []}


def test_model_counts_done_since_the_last_handoff(model):
    d = model["backlog"]["done_since_handoff"]
    assert set(d["ids"]) <= set(model["backlog"]["done_ids"])
    if d["commit"] is None:
        pytest.skip("no Handoff: commit in this clone (shallow)")
    assert len(d["ids"]) < len(model["backlog"]["done_ids"])
