"""The hub page's build and check rules (NT-353): the language guard counts hyphenated and slashed words and still lets
code, paths and ids through; a feature with a blocked item reads «стоит» in the Sheet's План rows; the «Новичку»
command block quotes its shell and the console encoding from RUNBOOK. Pure functions only: no browser, no git."""
import importlib.util
import json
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
def cp():
    return _load("hub_check_page_under_test", HUB / "check_page.py")


@pytest.fixture(scope="module")
def build():
    return _load("hub_build_under_test", HUB / "build.py")


@pytest.mark.parametrize("text", [
    "re-run the cross-check now",                 # hyphenated words are words
    "fix/merge/push the branch",                  # a slashed run of words is a word
    "итог: the re-run is done",
    "ждёт: waits for GPU time, see STATUS",       # names are skipped, not run breakers (qa-deep, NT-350 round 2)
])
def test_english_runs_with_hyphens_and_slashes_fail(cp, text):
    assert cp.latin_runs(text), text


@pytest.mark.parametrize("text", [
    "ветка nt-353 от remediation/plan",           # an id with a digit breaks a run
    "файл docs/hub/check_page.py и scripts/notebooks/build.py",   # a path with a dot or an underscore
    "флаг --no-verify запрещён",                  # a flag starts with a hyphen
    "сеть на BTC/USDT, вердикт PASS/FAIL",        # slashed pairs of allowed names
    "Opus 5.5 · medium / max",                    # two Latin words
    "Сеть против HAR на Binance; CI зелёный, GPU свободен",
    "run_id 20261203T223511Z-0d2047cd fold -1",   # underscores and digits
])
def test_russian_text_code_paths_and_ids_pass(cp, text):
    assert cp.latin_runs(text) == [], text


def test_code_tokens_break_a_run_of_hyphenated_words(cp):
    # two words, a path, two words: no run of three on either side
    assert cp.latin_runs("re-run cross-check docs/hub/build.py fix/merge push-now") == []
    assert cp.latin_runs("re-run cross-check fix/merge docs/hub/build.py") == ["re-run cross-check fix/merge"]


ITEMS = {"NT-1": {"status": "done"}, "NT-2": {"status": "in-progress"}, "NT-3": {"status": "blocked"},
         "NT-4": {"status": "todo"}, "NT-5": {"status": "dropped"}}


@pytest.mark.parametrize("ids, want", [
    (["NT-1"], "готово"),
    (["NT-1", "NT-5"], "готово"),           # dropped items do not count
    (["NT-1", "NT-2"], "в работе"),
    (["NT-1", "NT-4"], "в работе"),
    (["NT-4"], "в планах"),
    (["NT-3"], "стоит"),
    (["NT-1", "NT-3"], "стоит"),            # NT-347 (9): a blocked item stops the feature, as the page shows it
    (["NT-2", "NT-3", "NT-4"], "стоит"),
])
def test_status_of_a_feature_follows_its_items(build, ids, want):
    st = build.status_of({"name": "f", "items": ids}, {k: dict(v, title=k) for k, v in ITEMS.items()})
    assert st == want
    assert st in build.STATUSES


def test_sheet_dropdown_offers_every_build_status(build):
    ss = _load("hub_sheet_sync_under_test", HUB / "scripts" / "sheet_sync.py")
    assert {o["label"] for o in ss.STATUS_OPTIONS} == set(build.STATUSES)


def test_newcomer_command_names_its_shell_and_the_console_encoding(build):
    nc = build.newcomer()
    assert nc["shell"] == "Git Bash"
    assert nc["enc"] == "export PYTHONIOENCODING=utf-8"
    assert nc["py"].startswith("PY=")
    tpl = (HUB / "template.html").read_text(encoding="utf-8")
    assert "nc.shell" in tpl and "nc.enc" in tpl


def test_every_module_the_architecture_names_exists():
    """NT-347 (2): the page once named the modules `heads` and `sweeps`, which do not exist."""
    c = _load("hub_content_under_test", HUB / "content.py")
    src = REPO / "src" / "neural_trade"
    have = {p.stem for p in src.rglob("*.py")} | {p.name for p in src.rglob("*") if p.is_dir()}
    named = [name for layer in c.ARCH for _, name in layer["parts"]]
    assert named and [n for n in named if n not in have] == []


def test_sheet_payload_made_before_the_final_build_is_refused(tmp_path, monkeypatch, capsys):
    """NT-347 (7): a payload is sent only with the build it was made from; mark-pushed makes the same check."""
    ss = _load("hub_sheet_sync_payload", HUB / "scripts" / "sheet_sync.py")
    rows = {"rows": [{"section": "s", "feature": "f", "status": "готово", "version": "v1", "what": "w", "items": "NT-1"}],
            "versions": [{"id": "v1", "name": "n", "when": "w", "text": "t"}], "upcoming": []}
    build, hub = tmp_path / "plan_rows.json", tmp_path / "docs" / "hub"
    (hub / "out").mkdir(parents=True)
    build.write_text(json.dumps(rows), encoding="utf-8")
    for name, path in {"BUILD": build, "HUB": hub, "PAYLOAD": hub / "out" / "p.json", "PAYLOAD_BUILD": hub / "out" / "p.build",
                       "PUSHED": hub / "data" / "pushed.json"}.items():
        monkeypatch.setattr(ss, name, path)
    with pytest.raises(SystemExit) as e:        # no payload yet: its build is not recorded
        ss.verify()
    assert e.value.code == 2
    ss.write_payload({"Функции": [], "Версии": [], "Впереди": []}, ss.build_tables())
    ss.verify()
    rows["rows"][0]["status"] = "в работе"      # the final build comes after the payload
    build.write_text(json.dumps(rows), encoding="utf-8")
    for call in (ss.verify, lambda: ss.mark_pushed(7)):
        with pytest.raises(SystemExit) as e:
            call()
        assert e.value.code == 2
    assert not ss.PUSHED.exists()
    ss.write_payload({"Функции": [], "Версии": [], "Впереди": []}, ss.build_tables())
    ss.mark_pushed(7)
    assert json.loads(ss.PUSHED.read_text(encoding="utf-8"))["revision"] == 7
    current = {n: [[ss.norm(x) for x in r] for r in t] for n, t in ss.build_tables().items()}
    ss.write_payload(current, ss.build_tables())    # nothing to send: the older payload is gone
    assert not ss.PAYLOAD.exists()
