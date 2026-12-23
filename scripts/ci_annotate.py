"""GitHub Actions annotations from a pytest junit file (NT-055, NT-348; the `unit` shards of ci.yml).

    python scripts/ci_annotate.py failures junit.xml [--summary PATH]
        one ``::error`` per failed test or collection error, at most 10 in all (GitHub keeps about 10 error
        annotations per step): with more than 10, the first 9 stand alone and the 10th lists the rest. Every
        failed test id also goes to the job summary (``--summary``, default ``$GITHUB_STEP_SUMMARY``).
    python scripts/ci_annotate.py timings junit.xml [--label "shard 1/5"] [--top 25]
        two kinds of ``::notice``: the slowest tests, and the seconds per test file (the input of
        ``scripts/ci_shards.py refresh --from-run``). Each message stays under ``MAX_MESSAGE`` bytes; a longer
        list is split into numbered parts.

Annotations are readable without auth through the checks API (RUNBOOK "CI"); job logs and artifacts are not.
Paths: a junit ``classname`` is the dotted module path, followed by the class for a test in a class
(``tests.test_x.TestK``); the annotation's ``file=`` is the module file (``tests/test_x.py``). A collection error
has an empty classname and the module as its name; its message is the first ``E`` line of the cause.
"""
from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

MAX_ERRORS = 10          # GitHub's documented cap of error annotations per step
MAX_NOTICES = 10         # the same cap for notices
MAX_MESSAGE = 3800       # bytes of an annotation message after escaping (kept under 4 KB)
SLOWEST_TITLE = "slowest tests"
FILES_TITLE = "seconds per test file"


@dataclass(frozen=True)
class Failure:
    test_id: str      # pytest-style node id: tests/test_x.py::TestK::test_m, or the module path for a collection error
    path: str         # the module file, for file=
    message: str      # one line
    kind: str         # "failure", "error" or "collection"


def escape_data(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_prop(s: str) -> str:
    return escape_data(s).replace(":", "%3A").replace(",", "%2C")


def module_path(classname: str, root: Path | str = ".") -> str:
    """The test module's file for a junit classname: the longest dotted prefix that is a file under ``root``;
    without one, the prefix before the first component that starts with a capital (a class name)."""
    parts = [p for p in classname.split(".") if p]
    if not parts:
        return ""
    root = Path(root)
    for cut in range(len(parts), 0, -1):
        cand = Path(*parts[:cut]).with_suffix(".py")
        if (root / cand).is_file():
            return cand.as_posix()
    cut = next((i for i, p in enumerate(parts) if i > 0 and p[:1].isupper()), len(parts))
    return Path(*parts[:cut]).with_suffix(".py").as_posix()


def _one_line(s: str, limit: int = 300) -> str:
    return " ".join(s.split())[:limit]


def _cause(text: str, fallback: str) -> str:
    """The first ``E`` line of a pytest traceback (the exception), else the first non-empty line."""
    lines = [ln.strip() for ln in (text or "").splitlines()]
    for ln in lines:
        if ln.startswith("E ") or ln == "E":
            return _one_line(ln[1:]) or fallback
    return next((_one_line(ln) for ln in lines if ln), fallback)


def read_failures(junit: Path | str, root: Path | str = ".") -> list[Failure]:
    out = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        cls, name = case.get("classname") or "", case.get("name") or ""
        for bad in list(case.findall("failure")) + list(case.findall("error")):
            if not cls:  # a collection error: the module is the name
                path = module_path(name, root) if name else "?"
                out.append(Failure(path, path, _cause(bad.text or "", bad.get("message") or "collection failure"),
                                   "collection"))
                continue
            path = module_path(cls, root)
            mod_dotted = Path(path).with_suffix("").as_posix().replace("/", ".")
            klass = cls[len(mod_dotted) + 1:] if cls.startswith(mod_dotted + ".") else ""
            test_id = "::".join(p for p in (path, klass.replace(".", "::"), name) if p)
            msg = bad.get("message") or _cause(bad.text or "", bad.tag)
            out.append(Failure(test_id, path, _one_line(msg), bad.tag))
    return out


def _fit(s: str, limit: int = MAX_MESSAGE) -> str:
    """Cut ``s`` so that its escaped form stays under ``limit`` bytes."""
    if len(escape_data(s).encode("utf-8")) <= limit:
        return s
    tail = " ... (cut; every id is in the job summary)"
    while s and len(escape_data(s + tail).encode("utf-8")) > limit:
        s = s[: int(len(s) * 0.9)]
    return s + tail


def failure_lines(failures: list[Failure]) -> list[str]:
    """The ``::error`` workflow commands, at most MAX_ERRORS."""
    if len(failures) <= MAX_ERRORS:
        single, rest = failures, []
    else:
        single, rest = failures[: MAX_ERRORS - 1], failures[MAX_ERRORS - 1:]
    lines = []
    for f in single:
        title = f"{'collection error' if f.kind == 'collection' else 'failed'}: {f.test_id}"
        lines.append(f"::error file={escape_prop(f.path)},title={escape_prop(title)}::"
                     f"{escape_data(_fit(f.test_id + ' - ' + f.message))}")
    if rest:
        body = f"{len(failures)} tests failed; {len(rest)} more besides the {len(single)} above:\n" + \
            "\n".join(f"{f.test_id} - {f.message[:120]}" for f in rest)
        title = f"{len(rest)} more failed tests"
        lines.append(f"::error title={escape_prop(title)}::{escape_data(_fit(body))}")
    return lines


def summary_markdown(failures: list[Failure], label: str = "") -> str:
    head = f"### Failed tests{' (' + label + ')' if label else ''}: {len(failures)}\n\n"
    if not failures:
        return head + "None.\n"
    rows = "\n".join(f"- `{f.test_id}`{' (collection error)' if f.kind == 'collection' else ''}: "
                     f"{f.message.replace('|', '/')}" for f in failures)
    return head + rows + "\n"


def read_times(junit: Path | str, root: Path | str = ".") -> tuple[list[tuple[float, str]], dict[str, float]]:
    """(per test: seconds and node id, slowest first) and seconds per test file; collection errors left out."""
    tests, files = [], defaultdict(float)
    for case in ET.parse(junit).getroot().iter("testcase"):
        cls, name = case.get("classname") or "", case.get("name") or ""
        if not cls:
            continue
        t = float(case.get("time") or 0.0)
        path = module_path(cls, root)
        mod_dotted = Path(path).with_suffix("").as_posix().replace("/", ".")
        klass = cls[len(mod_dotted) + 1:] if cls.startswith(mod_dotted + ".") else ""
        tests.append((t, "::".join(p for p in (path, klass.replace(".", "::"), name) if p)))
        files[path] += t
    tests.sort(key=lambda x: (-x[0], x[1]))
    return tests, dict(files)


def _chunks(lines: list[str], limit: int = MAX_MESSAGE) -> list[list[str]]:
    out, cur = [], []
    for ln in lines:
        if cur and len(escape_data("\n".join(cur + [ln])).encode("utf-8")) > limit:
            out.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        out.append(cur)
    return out


def _notices(title: str, lines: list[str]) -> list[str]:
    parts = _chunks(lines)
    out = []
    for i, part in enumerate(parts, 1):
        t = title if len(parts) == 1 else f"{title}, part {i}/{len(parts)}"
        out.append(f"::notice title={escape_prop(t)}::{escape_data(chr(10).join(part))}")
    return out


def timing_lines(junit: Path | str, label: str = "", top: int = 25, root: Path | str = ".") -> list[str]:
    tests, files = read_times(junit, root)
    sfx = f" ({label})" if label else ""
    slow = [f"{t:8.2f} s  {tid}" for t, tid in tests[:top]]
    per_file = [f"{s:.1f} {f}" for f, s in sorted(files.items(), key=lambda kv: (-kv[1], kv[0]))]
    per_file.append(f"# total {sum(files.values()):.1f} s over {len(files)} files, {len(tests)} tests")
    out = _notices(f"{SLOWEST_TITLE}{sfx}", slow or ["no tests"]) + _notices(f"{FILES_TITLE}{sfx}", per_file)
    if len(out) > MAX_NOTICES:  # never silently past the cap: say so in the last one GitHub keeps
        out = out[: MAX_NOTICES - 1] + [f"::notice title={escape_prop('timings cut')}::"
                                         f"{len(out) - MAX_NOTICES + 1} timing notices over the cap were left out"]
    return out


def junit_problem(junit: Path | str) -> str:
    """Why ``junit`` holds no usable results ("" when it does): missing, empty, or not whole XML (a killed run)."""
    p = Path(junit)
    if not p.is_file():
        return f"{junit}: no junit file (the test step did not get far enough to write one)"
    if p.stat().st_size == 0:
        return f"{junit}: the junit file is empty (the test step was stopped while writing it)"
    try:
        ET.parse(p)
    except ET.ParseError as exc:
        return f"{junit}: the junit file is not whole XML ({exc}; the test step was stopped while writing it)"
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("failures")
    f.add_argument("junit")
    f.add_argument("--summary", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    f.add_argument("--label", default="")
    t = sub.add_parser("timings")
    t.add_argument("junit")
    t.add_argument("--label", default="")
    t.add_argument("--top", type=int, default=25)
    a = ap.parse_args(argv)
    problem = junit_problem(a.junit)
    if problem:
        # the test step failed before it wrote whole results: one error line says so (NT-447), not silence
        print(problem, file=sys.stderr)
        if a.cmd == "failures":
            title = f"no test results{' (' + a.label + ')' if a.label else ''}"
            print(f"::error title={escape_prop(title)}::{escape_data(_fit(problem))}")
        return 0
    if a.cmd == "failures":
        fails = read_failures(a.junit)
        for line in failure_lines(fails):
            print(line)
        if a.summary:
            with open(a.summary, "a", encoding="utf-8") as fh:
                fh.write(summary_markdown(fails, a.label))
        return 0
    for line in timing_lines(a.junit, a.label, a.top):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
