"""The CI helper scripts (NT-055, NT-132, NT-348, NT-375): scripts/ci_annotate.py, scripts/ci_shards.py and
scripts/check_coverage.py. Plain files and strings, no TensorFlow; the junit file comes from a real pytest run."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"


def _load(name):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


ann = _load("ci_annotate")
shards = _load("ci_shards")
cov = _load("check_coverage")

BAD_MODULE = "import nonexistent_module_for_nt055\n"
FAILING = '''import pytest


class TestInClass:
    def test_method(self):
        assert 1 == 2, "class failure"


@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x):
    assert x == 0


def test_ok():
    pass
''' + "".join(f"\n\ndef test_fail_{i}():\n    assert False, 'plain {i}'\n" for i in range(8))


@pytest.fixture(scope="module")
def junit(tmp_path_factory):
    """A junit file from a real pytest run: a class test, a parametrised test, a collection error, 12 failures."""
    d = tmp_path_factory.mktemp("junit_probe")
    (d / "tests").mkdir()
    (d / "tests" / "test_many.py").write_text(FAILING, encoding="utf-8")
    (d / "tests" / "test_broken.py").write_text(BAD_MODULE, encoding="utf-8")
    (d / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "--continue-on-collection-errors", "--junitxml", "junit.xml", "tests"],
                         cwd=d, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 1, res.stdout + res.stderr
    return d


# ------------------------------------------------------------------ ci_annotate: failures

def test_failures_name_the_module_for_class_tests_and_collection_errors(junit):
    fails = ann.read_failures(junit / "junit.xml", root=junit)
    by_id = {f.test_id: f for f in fails}
    assert len(fails) == 13  # 1 in a class, 3 parametrised, 8 plain, 1 collection error
    klass = by_id["tests/test_many.py::TestInClass::test_method"]
    assert klass.path == "tests/test_many.py" and "class failure" in klass.message
    assert {"tests/test_many.py::test_param[1]", "tests/test_many.py::test_param[3]"} <= set(by_id)
    coll = by_id["tests/test_broken.py"]
    assert coll.kind == "collection" and coll.path == "tests/test_broken.py"
    assert coll.message == "ModuleNotFoundError: No module named 'nonexistent_module_for_nt055'"
    assert all(f.path == "tests/test_many.py" for f in fails if f.kind != "collection")


def test_more_than_ten_failures_keep_every_id_in_the_ten_annotations(junit):
    fails = ann.read_failures(junit / "junit.xml", root=junit)
    lines = ann.failure_lines(fails)
    assert len(lines) == ann.MAX_ERRORS and all(line.startswith("::error ") for line in lines)
    assert all("file=tests/test_many.py" in line or "file=tests/test_broken.py" in line for line in lines[:-1])
    text = "\n".join(lines).replace("%0A", "\n")
    for f in fails:
        assert f.test_id in text, f.test_id
    assert "4 more failed tests" in lines[-1]
    for line in lines:  # every message under 4 KB, properties escaped
        assert len(line.split("::", 2)[2].encode()) < 4096
        props = line.split("::", 2)[1]
        assert "%3A%3A" in props or "title=" in props


def test_ten_or_fewer_failures_get_one_annotation_each(junit):
    fails = ann.read_failures(junit / "junit.xml", root=junit)[:10]
    lines = ann.failure_lines(fails)
    assert len(lines) == 10 and not any("more failed tests" in line for line in lines)


def test_failures_command_writes_every_id_to_the_job_summary(junit, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(junit)
    summary = tmp_path / "summary.md"
    assert ann.main(["failures", "junit.xml", "--summary", str(summary), "--label", "shard 2/5"]) == 0
    out = capsys.readouterr().out
    assert out.count("::error ") == 10
    md = summary.read_text(encoding="utf-8")
    assert md.startswith("### Failed tests (shard 2/5): 13")
    for f in ann.read_failures(junit / "junit.xml", root=junit):
        assert f"`{f.test_id}`" in md


def test_no_junit_is_not_an_error(tmp_path, capsys):
    assert ann.main(["failures", str(tmp_path / "missing.xml")]) == 0
    assert "::error" not in capsys.readouterr().out


def test_module_path_without_the_file_drops_the_class(tmp_path):
    assert ann.module_path("tests.desk.test_x.TestK", tmp_path) == "tests/desk/test_x.py"
    assert ann.module_path("tests.test_y", tmp_path) == "tests/test_y.py"
    assert ann.module_path("", tmp_path) == ""


# ------------------------------------------------------------------ ci_annotate: timings

def _messages(lines):
    out = []
    for line in lines:
        props, msg = line.split("::", 2)[1:]
        title = props.split("title=", 1)[1].replace("%2C", ",").replace("%3A", ":").replace("%25", "%")
        out.append((title, msg.replace("%0A", "\n").replace("%0D", "\r").replace("%25", "%")))
    return out


def test_timing_notices_round_trip_into_the_shard_table(junit):
    lines = ann.timing_lines(junit / "junit.xml", label="shard 1/5", root=junit)
    msgs = _messages(lines)
    assert msgs[0][0] == "slowest tests (shard 1/5)"
    files = [m for t, m in msgs if t.startswith(ann.FILES_TITLE)]
    parsed = {}
    for m in files:
        parsed.update(shards.parse_files_notice(m))
    _, want = ann.read_times(junit / "junit.xml", root=junit)
    assert set(parsed) == {"tests/test_many.py"}  # the collection error carries no time
    assert parsed["tests/test_many.py"] == pytest.approx(want["tests/test_many.py"], abs=0.051)


def test_long_timing_lists_split_under_the_size_and_count_caps(tmp_path):
    cases = "".join(f'<testcase classname="tests.test_f{i:03d}" name="test_{j}" time="{i + j / 10:.3f}"/>'
                    for i in range(300) for j in range(2))
    (tmp_path / "j.xml").write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>", encoding="utf-8")
    lines = ann.timing_lines(tmp_path / "j.xml", root=tmp_path)
    assert len(lines) <= ann.MAX_NOTICES
    msgs = _messages(lines)
    assert all(len(line.split("::", 2)[2].encode()) < 4096 for line in lines)
    files = [m for t, m in msgs if t.startswith(ann.FILES_TITLE)]
    assert len(files) > 1 and all("part" in t for t, _ in msgs if t.startswith(ann.FILES_TITLE))
    parsed = {}
    for m in files:
        parsed.update(shards.parse_files_notice(m))
    assert len(parsed) == 300 and parsed["tests/test_f299.py"] == pytest.approx(598.1, abs=0.05)
    slow = [m for t, m in msgs if t.startswith(ann.SLOWEST_TITLE)][0].splitlines()
    assert len(slow) == 25 and slow[0].endswith("tests/test_f299.py::test_1")


# ------------------------------------------------------------------ ci_shards

def test_the_shards_partition_the_test_files():
    files = shards.list_test_files()
    assert "tests/test_ci_scripts.py" in files and not any(f.endswith("conftest.py") for f in files)
    n = shards.shard_count()
    assign = shards.assign(files, n)
    assert set(assign) == set(files) and set(assign.values()) == set(range(1, n + 1))


def test_select_prints_the_other_shards_files(capsys):
    files = shards.list_test_files()
    n = shards.shard_count()
    kept = []
    for k in range(1, n + 1):
        assert shards.main(["select", "--shard", str(k), "--shards", str(n)]) == 0
        ignored = {line.split("=", 1)[1] for line in capsys.readouterr().out.split()}
        kept.append(set(files) - ignored)
    assert sum(len(s) for s in kept) == len(files) and set().union(*kept) == set(files)


def test_a_new_file_lands_in_exactly_one_shard():
    files = ["tests/a.py", "tests/b.py", "tests/new_file.py"]
    assign = shards.assign(files, 2, {"tests/a.py": 50, "tests/b.py": 40})
    assert assign == {"tests/a.py": 1, "tests/b.py": 2, "tests/new_file.py": 2}


def test_shard_count_reads_the_unit_matrix(tmp_path):
    assert shards.shard_count() == 5
    wf = tmp_path / "ci.yml"
    wf.write_text("jobs:\n  lint:\n    x: 1\n  unit:\n    strategy:\n      matrix:\n        shard: [1, 2, 3]\n"
                  "  other:\n    strategy:\n      matrix:\n        shard: [1]\n", encoding="utf-8")
    assert shards.shard_count(wf) == 3


def test_the_table_is_in_the_format_a_refresh_writes():
    text = (SCRIPTS / "ci_shards.py").read_text(encoding="utf-8")
    assert shards.table_text(text) == shards.render(shards.WEIGHTS)
    assert shards.rewrite(text, shards.WEIGHTS) == text


def test_a_refresh_from_junit_reproduces_the_current_table(tmp_path, monkeypatch):
    """A junit file whose per-file times are the table's own seconds (and a few files under MIN_SECONDS, which stay
    out) rewrites a copy of ci_shards.py byte for byte."""
    monkeypatch.chdir(REPO)  # junit classnames resolve to files under the repository root
    cases = []
    for f, s in shards.WEIGHTS.items():
        cls = f[:-3].replace("/", ".")
        cases.append(f'<testcase classname="{cls}" name="a" time="{s * 0.4:.3f}"/>')
        cases.append(f'<testcase classname="{cls}.TestK" name="b" time="{s * 0.6:.3f}"/>')
    cases.append('<testcase classname="tests.test_ci_scripts" name="tiny" time="2.0"/>')
    cases.append('<testcase classname="" name="tests.test_whatever" time="0"><error message="collection failure"/>'
                 '</testcase>')
    junit = tmp_path / "j.xml"
    junit.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>", encoding="utf-8")
    copy = tmp_path / "ci_shards_copy.py"
    original = (SCRIPTS / "ci_shards.py").read_bytes()
    copy.write_bytes(original)
    assert shards.main(["refresh", str(junit), "--file", str(copy)]) == 0
    assert copy.read_bytes() == original


def test_a_refresh_writes_a_new_table_in_place(tmp_path):
    copy = tmp_path / "c.py"
    copy.write_text((SCRIPTS / "ci_shards.py").read_text(encoding="utf-8"), encoding="utf-8")
    new = shards.rewrite(copy.read_text(encoding="utf-8"), {"tests/x.py": 12.4, "tests/y.py": 30.6, "tests/z.py": 9.4})
    assert shards.table_text(new) == 'WEIGHTS = {\n    "tests/y.py": 31, "tests/x.py": 12,\n}\n'
    ns: dict = {}
    exec(shards.table_text(new), ns)
    assert ns["WEIGHTS"] == {"tests/y.py": 31, "tests/x.py": 12}


def _page(annotations):
    """A run page in the markup GitHub serves (one row per annotation; trimmed)."""
    rows = "".join(
        '<tr role="row"><td><annotation-message class="d-flex"><div class="ml-1 overflow-hidden">'
        f'<a class="d-block" href="/x/job/1#step:8:42">\n  <strong>{t}</strong>\n</a>'
        '<div class="color-fg-muted"><div data-target="annotation-message.annotationContainer" '
        f'class="text-small text-mono annotation--contracted">\n  <div>{m}</div>\n</div></div></div>'
        "</annotation-message></td></tr>" for t, m in annotations)
    return f"<html><body><table>{rows}</table></body></html>"


def test_seconds_from_a_run_page_read_every_shards_notices():
    page = _page([("slowest tests (shard 1/2)", "  9.00 s  tests/a.py::test_x"),
                  ("seconds per test file (shard 1/2), part 1/2", "40.5 tests/a.py\n3.0 tests/b&amp;c.py"),
                  ("seconds per test file (shard 1/2), part 2/2", "1.0 tests/c.py\n# total 44.5 s over 3 files, 9 tests"),
                  ("seconds per test file (shard 2/2)", "20.0 tests/d.py")])
    assert [t for t, _ in shards.page_annotations(page)][0] == "slowest tests (shard 1/2)"
    want = {"tests/a.py": 40.5, "tests/b&c.py": 3.0, "tests/c.py": 1.0, "tests/d.py": 20.0}
    assert shards.seconds_from_page(page) == want
    assert shards.seconds_from_run(123, fetch=lambda run_id: page) == want


def test_several_runs_give_each_file_its_mean(tmp_path):
    p1, p2 = tmp_path / "r1.html", tmp_path / "r2.html"
    p1.write_text(_page([("seconds per test file (shard 1/1)", "10.0 tests/a.py\n30.0 tests/b.py")]), encoding="utf-8")
    p2.write_text(_page([("seconds per test file (shard 1/1)", "20.0 tests/a.py\n5.0 tests/c.py")]), encoding="utf-8")
    copy = tmp_path / "c.py"
    copy.write_text((SCRIPTS / "ci_shards.py").read_text(encoding="utf-8"), encoding="utf-8")
    assert shards.main(["refresh", "--from-page", str(p1), "--from-page", str(p2), "--file", str(copy)]) == 0
    assert shards.table_text(copy.read_text(encoding="utf-8")) == \
        'WEIGHTS = {\n    "tests/b.py": 30, "tests/a.py": 15,\n}\n'


def test_a_run_page_with_a_missing_shard_is_refused():
    page = _page([("seconds per test file (shard 1/3)", "1.0 tests/a.py"),
                  ("seconds per test file (shard 3/3)", "2.0 tests/b.py")])
    with pytest.raises(SystemExit, match="2 of 3 shards"):
        shards.seconds_from_page(page)


@pytest.mark.parametrize("names, rc", [([1, 2, 3, 4, 5], 0), ([1, 2, 3, 4], 1), ([1, 2, 3, 4, 5, 6], 1)])
def test_check_data_wants_one_coverage_file_per_shard(tmp_path, names, rc, capsys):
    for k in names:
        (tmp_path / f"coverage-data.{k}").write_bytes(b"x")
    assert shards.main(["check-data", str(tmp_path)]) == rc
    assert ("::error" in capsys.readouterr().out) == bool(rc)


# ------------------------------------------------------------------ check_coverage

def _report(pkgs):
    files = {f"src/neural_trade/{p}/m.py": {"summary": {"covered_lines": c, "num_statements": t}}
             for p, (c, t) in pkgs.items()}
    files["src/neural_trade/cli.py"] = {"summary": {"covered_lines": 0, "num_statements": 10}}
    return {"files": files, "totals": {"percent_covered": 77.5}}


def _run(tmp_path, data, *extra):
    p = tmp_path / "coverage.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return cov.main([str(p), *extra])


def _full():
    return {p: (100, 100) for p in list(cov.GATES) + list(cov.UNGATED)}


def test_coverage_passes_when_every_package_is_listed_and_above_its_gate(tmp_path, capsys):
    assert _run(tmp_path, _report(_full())) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_coverage_fails_on_a_gated_package_missing_from_the_report(tmp_path, capsys):
    pkgs = _full()
    del pkgs["losses"]
    assert _run(tmp_path, _report(pkgs)) == 1
    assert "MISSING losses" in capsys.readouterr().out


def test_coverage_fails_on_a_package_in_neither_list(tmp_path, capsys):
    pkgs = _full()
    pkgs["brand_new"] = (100, 100)
    assert _run(tmp_path, _report(pkgs)) == 1
    assert "UNLISTED" in capsys.readouterr().out


def test_coverage_fails_below_a_gate(tmp_path, capsys):
    pkgs = _full()
    pkgs["core"] = (90, 100)
    assert _run(tmp_path, _report(pkgs)) == 1
    out = capsys.readouterr().out
    assert "FAIL    core" in out and "90.0%" in out


def test_coverage_lists_do_not_overlap_and_cover_the_package():
    assert not set(cov.GATES) & set(cov.UNGATED)
    real = {p.name for p in (REPO / "src" / "neural_trade").iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    assert real <= set(cov.GATES) | set(cov.UNGATED), real - set(cov.GATES) - set(cov.UNGATED)
    assert all(reason.strip() for reason in cov.UNGATED.values())


def test_coverage_notice_carries_the_table(tmp_path, capsys):
    assert _run(tmp_path, _report(_full()), "--notice") == 0
    out = capsys.readouterr().out.splitlines()
    notice = [line for line in out if line.startswith("::notice title=coverage per package::")]
    assert len(notice) == 1 and "total 77.500%25" in notice[0] and "%0Aok      core" in notice[0]
