"""The CI test shards (NT-374, NT-375): which test files each `unit` shard of ci.yml runs, and the table it uses.

    python scripts/ci_shards.py select [--shard K --shards N]
        the --ignore options for the files of the other shards (ci.yml's step "Select this shard's test files";
        K and N default to $NT_SHARD and $NT_SHARDS); the shard's files go to stderr
    python scripts/ci_shards.py plan (JUNIT.xml ... | --from-run RUN_ID)
        every shard's files and its measured seconds, with the table as it stands
    python scripts/ci_shards.py weights (JUNIT.xml ... | --from-run RUN_ID)
        prints the WEIGHTS table those seconds give, in the format this file holds it
    python scripts/ci_shards.py refresh (JUNIT.xml ... | --from-run RUN_ID [--from-run RUN_ID ...])
        rewrites the WEIGHTS table of this file in place; several sources give each file its mean seconds
    python scripts/ci_shards.py check-data DIR
        exit 1 unless DIR holds exactly one coverage-data.<k> file per shard (the `coverage` job)
    python scripts/ci_shards.py count
        the shard count: the length of the `shard: [...]` matrix list of ci.yml's `unit` job

Run from the repository root (the paths it prints are relative to it). Seconds per test file come from junit files (the sum of their testcase times) or
from a CI run: each shard publishes them as a notice titled "seconds per test file" (scripts/ci_annotate.py),
which the run's public web page shows in full (one page request, no auth, outside the API's rate limit).
Every .py file under tests/ (conftest.py and __init__.py aside) goes to exactly one shard, so the shards
partition the suite by construction; a file missing from the table weighs DEFAULT. The split is greedy: heaviest
file first, to the lightest shard. Standard library only (the coverage job installs nothing else).
"""
from __future__ import annotations

import argparse
import html
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_annotate import module_path  # noqa: E402  (a sibling script, not a package)

REPO = "another-worlds/neural_trade"
ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
DEFAULT = 3        # seconds a file not in the table weighs (new or renamed)
MIN_SECONDS = 10   # files that round below this stay out of the table and weigh DEFAULT
FILES_TITLE = "seconds per test file"
BEGIN, END = "# --- WEIGHTS begin (scripts/ci_shards.py refresh) ---", "# --- WEIGHTS end ---"

# Seconds per test file in the per-push selection: the mean of CI runs 51175136683 and 51184613439 (2026-12-23, the shards' notices, NT-375),
# after 51170321534 (shards 8.8-16.6 min under NT-374's local table); `refresh` rewrites everything between the markers.
# --- WEIGHTS begin (scripts/ci_shards.py refresh) ---
WEIGHTS = {
    "tests/test_sweep.py": 868, "tests/test_control_panel_repair2.py": 672,
    "tests/test_stability_harness.py": 653, "tests/test_preflight_maths.py": 285,
    "tests/test_attention_head_pool.py": 242, "tests/test_stability.py": 232,
    "tests/test_preflight.py": 228, "tests/test_lr_range.py": 223,
    "tests/test_model_variants.py": 167, "tests/test_cpu_pins_nt354.py": 148,
    "tests/test_nt041_repair.py": 129, "tests/test_control_panel.py": 128,
    "tests/test_stored_config_fill.py": 123, "tests/test_horizons_n.py": 122,
    "tests/test_experiment_engine.py": 117, "tests/test_train_smoke.py": 117,
    "tests/desk/test_strategy_api.py": 106, "tests/test_training_monitor.py": 100,
    "tests/test_parallel_gpu_nt424.py": 97, "tests/test_calib_fail_loud.py": 90,
    "tests/test_monitor_mode.py": 81, "tests/test_parallel_gpu_nt422.py": 79,
    "tests/test_stored_prediction_checks_nt367.py": 71, "tests/test_window_sigma.py": 71,
    "tests/test_calib_zero_weights.py": 70, "tests/test_viz_indicators.py": 70,
    "tests/test_viz_training.py": 69, "tests/test_masked_steps_nt385.py": 63,
    "tests/test_calib_gradient_mode.py": 62, "tests/test_pnl_utility.py": 61,
    "tests/test_parallel_gpu_nt425.py": 56, "tests/test_eval_metrics.py": 55,
    "tests/test_monitor_lr_clock_nt426.py": 54, "tests/test_control_panel_repair.py": 51,
    "tests/test_rescore.py": 48, "tests/test_nt033_baselines.py": 44,
    "tests/test_variance_context.py": 44, "tests/test_deterministic_gru.py": 43,
    "tests/test_preflight_run.py": 43, "tests/test_monitor_layouts.py": 40,
    "tests/test_viz_confidence.py": 36, "tests/test_data_plan.py": 33,
    "tests/test_probe_values_nt340.py": 33, "tests/desk/test_lab_figures.py": 30,
    "tests/test_bench_window_free.py": 30, "tests/test_viz_trading.py": 27,
    "tests/test_horizons_n_viz.py": 24, "tests/test_ohlcv_input.py": 24,
    "tests/test_direction_skip_init.py": 23, "tests/desk/test_execution.py": 22,
    "tests/registries/test_indicators_ohlcv.py": 20, "tests/test_calibration_pass.py": 20,
    "tests/test_nt309_honest_baselines.py": 19, "tests/test_viz_variance.py": 19,
    "tests/test_custom_loss.py": 18, "tests/test_direction_signal.py": 18,
    "tests/test_served_epoch.py": 18, "tests/test_indicator_ratio_floor.py": 17,
    "tests/test_indicator_report.py": 17, "tests/test_frozen_twin.py": 16,
    "tests/test_layering.py": 16, "tests/test_trunk_input_norm.py": 16,
    "tests/test_epoch_metrics.py": 15, "tests/registries/test_models.py": 14,
    "tests/test_gpu_regime.py": 14, "tests/test_screen_output_checks_nt423.py": 14,
    "tests/desk/test_market_store.py": 11, "tests/registries/test_contracts.py": 11,
    "tests/test_edge_screenshot.py": 11, "tests/test_nt182_run_id_collision.py": 11,
    "tests/test_viz_direction.py": 11, "tests/test_viz_trade_analytics.py": 11,
    "tests/test_comparator.py": 10, "tests/test_live_panel.py": 10,
    "tests/test_physics_terms_bounded.py": 10, "tests/test_temperature_scaling.py": 10,
}
# --- WEIGHTS end ---


# ------------------------------------------------------------------ the split

def list_test_files(root: Path | str = ROOT) -> list[str]:
    """The repository-relative paths of the test files (run from the root, they are what pytest takes)."""
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in (root / "tests").rglob("*.py")
                  if p.name not in ("conftest.py", "__init__.py"))


def assign(files: list[str], n: int, weights: dict[str, float] | None = None) -> dict[str, int]:
    """File -> shard (1..n): greedy, heaviest file first (ties by path), to the lightest shard (ties: lowest)."""
    weights = WEIGHTS if weights is None else weights
    load, shard = [0.0] * n, {}
    for f in sorted(files, key=lambda f: (-weights.get(f, DEFAULT), f)):
        i = min(range(n), key=lambda j: (load[j], j))
        load[i] += weights.get(f, DEFAULT)
        shard[f] = i + 1
    return shard


def shard_count(workflow: Path | str = WORKFLOW) -> int:
    """The length of the `shard: [...]` list in the `unit` job's matrix (the only place the count is set)."""
    text = Path(workflow).read_text(encoding="utf-8")
    unit = re.search(r"^  unit:\s*$(.*?)(?=^  \S)", text + "\n  end:\n", re.M | re.S)
    m = re.search(r"^\s+shard:\s*\[([^\]]*)\]", unit.group(1) if unit else "", re.M)
    if not m:
        raise SystemExit(f"{workflow}: no `shard: [...]` matrix list in the unit job")
    return len([x for x in m.group(1).split(",") if x.strip()])


# ------------------------------------------------------------------ seconds per file

def seconds_from_junit(junits) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for j in junits:
        for case in ET.parse(j).getroot().iter("testcase"):
            cls = case.get("classname") or ""
            if cls:  # a collection error has no classname and no time worth counting
                out[module_path(cls)] += float(case.get("time") or 0.0)
    return dict(out)


def parse_files_notice(message: str) -> dict[str, float]:
    """The lines "<seconds> <path>" of a "seconds per test file" notice; comment lines start with '#'."""
    out = {}
    for line in message.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sec, _, path = line.partition(" ")
        out[path.strip()] = float(sec)
    return out


def page_annotations(page: str) -> list[tuple[str, str]]:
    """(title, message) of every annotation on a run's public web page (github.com/<repo>/actions/runs/<id>), which
    shows each annotation's whole message and needs neither auth nor an API request."""
    pat = re.compile(r"<strong>(.*?)</strong>.*?annotation-message\.annotationContainer[^>]*>\s*<div>(.*?)</div>", re.S)
    return [(html.unescape(t.strip()), html.unescape(m)) for t, m in pat.findall(page)]


def seconds_from_page(page: str) -> dict[str, float]:
    """Seconds per test file from the "seconds per test file" notices of every `unit` shard on a run page."""
    out: dict[str, float] = {}
    labels = set()
    for title, msg in page_annotations(page):
        if title.startswith(FILES_TITLE):
            labels.add(re.sub(r", part \d+/\d+$", "", title))
            for f, sec in parse_files_notice(msg).items():
                out[f] = out.get(f, 0.0) + sec
    if not out:
        raise SystemExit(f"no '{FILES_TITLE}' notice on the page")
    shards = {re.search(r"shard (\d+)/(\d+)", lab).groups() for lab in labels if re.search(r"shard (\d+)/(\d+)", lab)}
    want = {n for _, n in shards}
    if len(want) == 1 and len(shards) != int(next(iter(want))):
        raise SystemExit(f"the page has the notices of {len(shards)} of {next(iter(want))} shards")
    return out


def _fetch_page(run_id: int | str) -> str:
    url = f"https://github.com/{REPO}/actions/runs/{run_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ci-shards)"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (a fixed https host)
        return r.read().decode("utf-8")


def seconds_from_run(run_id: int | str, fetch=_fetch_page) -> dict[str, float]:
    """Seconds per test file from a CI run's public web page (one page request, no API request)."""
    return seconds_from_page(fetch(run_id))


# ------------------------------------------------------------------ the table

def render(weights: dict[str, float]) -> str:
    """The table as this file holds it: whole seconds, heaviest first (ties by path), two entries per line,
    files that round below MIN_SECONDS left out."""
    rows = sorted(((round(s), f) for f, s in weights.items() if round(s) >= MIN_SECONDS), key=lambda x: (-x[0], x[1]))
    items = [f'"{f}": {s},' for s, f in rows]
    lines = ["    " + " ".join(items[i:i + 2]) for i in range(0, len(items), 2)]
    return "WEIGHTS = {\n" + "".join(ln + "\n" for ln in lines) + "}\n"


def rewrite(text: str, weights: dict[str, float]) -> str:
    head, rest = text.split(BEGIN + "\n", 1)
    _, tail = rest.split(END, 1)
    return head + BEGIN + "\n" + render(weights) + END + tail


def table_text(text: str) -> str:
    return text.split(BEGIN + "\n", 1)[1].split(END, 1)[0]


# ------------------------------------------------------------------ commands

def mean_seconds(sources: list[dict[str, float]]) -> dict[str, float]:
    """Per file, the mean over the runs that measured it (one CI run's per-file seconds vary by up to 3x)."""
    seen: dict[str, list[float]] = defaultdict(list)
    for src in sources:
        for f, sec in src.items():
            seen[f].append(sec)
    return {f: sum(v) / len(v) for f, v in seen.items()}


def _seconds(a) -> dict[str, float]:
    sources = [seconds_from_run(r) for r in a.from_run or []]
    sources += [seconds_from_page(Path(p).read_text(encoding="utf-8")) for p in a.from_page or []]
    if a.junit:
        sources.append(seconds_from_junit(a.junit))
    if not sources:
        raise SystemExit("give junit files, --from-run RUN_ID or --from-page FILE")
    return mean_seconds(sources)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--shard", type=int, default=int(os.environ.get("NT_SHARD", "0") or 0))
    s.add_argument("--shards", type=int, default=int(os.environ.get("NT_SHARDS", "0") or 0))
    for name in ("plan", "weights", "refresh"):
        p = sub.add_parser(name)
        p.add_argument("junit", nargs="*")
        p.add_argument("--from-run", action="append", help="a CI run id: its public web page is read (no API "
                       "request); repeat it for several runs, and each file gets its mean")
        p.add_argument("--from-page", action="append", help="a saved copy of a run's web page (repeatable)")
        p.add_argument("--file", default=str(Path(__file__)), help="refresh: the file whose table is rewritten")
    c = sub.add_parser("check-data")
    c.add_argument("dir")
    sub.add_parser("count")
    a = ap.parse_args(argv)

    if a.cmd == "select":
        n, k = a.shards, a.shard
        if not (n >= 1 and 1 <= k <= n):
            raise SystemExit(f"bad shard {k}/{n} (set --shard/--shards or NT_SHARD/NT_SHARDS)")
        files = list_test_files()
        shard = assign(files, n)
        mine = [f for f in files if shard[f] == k]
        load = sum(WEIGHTS.get(f, DEFAULT) for f in mine)
        print(f"shard {k}/{n}: {len(mine)} of {len(files)} files, {load:.0f} weighted s", file=sys.stderr)
        for f in mine:
            print(f"  {f}", file=sys.stderr)
        for f in files:
            if shard[f] != k:
                print(f"--ignore={f}")
        return 0
    if a.cmd == "count":
        print(shard_count())
        return 0
    if a.cmd == "check-data":
        n = shard_count()
        # sorted by shard number, not by text: coverage-data.10 comes after coverage-data.9 (NT-447)
        got = sorted((p.name for p in Path(a.dir).glob("coverage-data.*")),
                     key=lambda x: (0, int(x.rsplit(".", 1)[1]), x) if x.rsplit(".", 1)[1].isdigit() else (1, 0, x))
        want = [f"coverage-data.{k}" for k in range(1, n + 1)]
        print(f"coverage data files: {len(got)} ({', '.join(got) or 'none'}); shards: {n}")
        if got != want:
            print(f"::error title=coverage data::expected {', '.join(want)}; got {', '.join(got) or 'none'}")
            return 1
        return 0

    secs = _seconds(a)
    if a.cmd == "weights":
        sys.stdout.write(render(secs))
        print(f"# total {sum(secs.values()):.0f} s over {len(secs)} files")
        return 0
    if a.cmd == "refresh":
        path = Path(a.file)
        text = path.read_text(encoding="utf-8")
        new = rewrite(text, secs)
        path.write_text(new, encoding="utf-8", newline="\n")
        print(f"{path}: table {'unchanged' if new == text else 'rewritten'} ({len(secs)} files measured)")
        return 0
    # plan: the table as it stands, judged by the measured seconds
    n, files = shard_count(), list_test_files()
    shard = assign(files, n)
    total = sum(secs.values()) or 1.0
    for k in range(1, n + 1):
        mine = sorted((f for f in files if shard[f] == k), key=lambda f: (-secs.get(f, 0.0), f))
        t = sum(secs.get(f, 0.0) for f in mine)
        print(f"shard {k}/{n}: {len(mine):3d} files, measured {t:7.0f} s ({100 * t / total:5.1f}% of {total:.0f} s)")
        for f in mine:
            print(f"    {secs.get(f, 0.0):7.1f}  {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
