"""NT-426: the merged gate against NT-421's CPU helper (``runs/experiments/monitor_v6/nt356_shares.py`` and its output
``nt356_shares.json``, commit 73ae61a5 on ``nt-421``), on NT-356's 19 done cells.

For every done cell and every epoch row e of its ``metrics.jsonl``, the monitor's own functions of THIS checkout
(``EPOCH_DETECTORS["grad_share_low" | "grad_share_high"].fn`` on the rows up to e, at v5's params for the cell's
layout, without and with ``min_lr_sum`` 0.125; ``_lr_clock`` for the clock) are compared with the helper's record of
that epoch: ``grad_share_<x>_v5`` and ``grad_share_<x>_gated`` ([value, term] or null) and ``clock_start``. Then each
cell's ``statistics_v5`` and ``statistics_gated`` (the extreme value, its epoch index and term, and the evaluated
indices) are recomputed from the monitor's per-epoch results. SPEC Order 4(c) asks for a relative 1e-9; the
differences are reported as they are.

Usage (from the checkout root):
    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python \
        runs/impl_logs/nt-426/check_nt356_shares.py
Writes ``runs/impl_logs/nt-426/check_nt356_shares.txt``."""
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("check_nt356_shares.txt")
HELPER = "73ae61a5:runs/experiments/monitor_v6/nt356_shares.json"
CELLS_TSV = ROOT / "runs" / "experiments" / "monitor_v5" / "cells_wall.tsv"
SCEN = ROOT / "runs" / "scenarios"
GATE = 0.125
REL = 1e-9

import neural_trade.training.monitor as monitor  # noqa: E402
from neural_trade.training.monitor import EPOCH_DETECTORS, Skip, load_thresholds  # noqa: E402


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


def jsonl(p: Path):
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def rel(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def term_of(detail: str) -> str:
    m = re.match(r"gradient share of '([^']+)'", detail)
    assert m, detail
    return m.group(1)


def main():
    assert Path(monitor.__file__).resolve() == (ROOT / "src" / "neural_trade" / "training" / "monitor.py").resolve(), \
        f"the monitor must come from this checkout, not {monitor.__file__}"
    spec = importlib.util.spec_from_file_location("calibrate_monitor", ROOT / "scripts" / "calibrate_monitor.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    head = git("rev-parse", "HEAD").strip()
    dirty = git("status", "--porcelain", "--", "src").strip()
    mon_sha = hashlib.sha256(Path(monitor.__file__).read_bytes()).hexdigest()
    blob = git("rev-parse", HELPER).strip()
    helper = json.loads(git("show", HELPER))
    v5 = load_thresholds(str(ROOT / "configs" / "monitor_thresholds_v5.yaml"))

    lines = CELLS_TSV.read_text(encoding="utf-8").splitlines()
    hd = lines[0].split("\t")
    done = [dict(zip(hd, ln.split("\t"))) for ln in lines[1:] if ln.strip()]
    done = {f"{r['scenario']}/{r['cell_dir']}" for r in done if r.get("status") == "done"}
    hcells = {c["id"]: c for c in helper["cells"] if c["done"]}
    assert set(hcells) == done and len(done) == 19, (sorted(set(hcells) ^ done), len(done))
    assert helper["min_lr_sum"] == GATE and helper["group"] == "trunk"

    n_epochs = n_judged = 0
    worst_value = worst_clock = 0.0
    mismatches = []
    skips = set()
    stats_ok = 0
    per_cell = []
    for cid in sorted(done):
        cell, hc = SCEN / cid, hcells[cid]
        rows = jsonl(cell / "metrics.jsonl")
        assert len(rows) == len(hc["epochs"]) == hc["n_epochs"], cid
        ctx = cm.run_context(cell, thresholds=v5)
        layout = ctx.get("layout")                  # as MonitorCore reads it (run_context matched it, NT-357)
        res = {f"{n}_{k}": [] for n in ("grad_share_low", "grad_share_high") for k in ("v5", "gated")}
        for e, he in enumerate(hc["epochs"]):
            assert he["index"] == e
            h = rows[: e + 1]
            clock = monitor._lr_clock(h)
            assert not isinstance(clock, Skip), (cid, e, clock)
            worst_clock = max(worst_clock, rel(clock, he["clock_start"]))
            if rel(clock, he["clock_start"]) > REL:
                mismatches.append(f"{cid} epoch {e}: clock {clock!r} against {he['clock_start']!r}")
            for n in ("grad_share_low", "grad_share_high"):
                params = dict(v5.spec(n, layout=layout).get("params") or {})
                assert "min_lr_sum" not in params
                for k, p in (("v5", params), ("gated", {**params, "min_lr_sum": GATE})):
                    r = EPOCH_DETECTORS[n].fn(h, p, ctx)
                    # the helper's convention: "skip" (a Skip), None (not evaluated) or [value, term]
                    mine = "skip" if isinstance(r, Skip) else None if r is None else [float(r[0]), term_of(r[1])]
                    if isinstance(r, Skip):
                        skips.add(f"{cid} {n} {k}: {r}")
                    want = he[f"{n}_{k}"]
                    res[f"{n}_{k}"].append(mine if isinstance(mine, list) else None)
                    if not isinstance(mine, list) or not isinstance(want, list):
                        if mine != want:
                            mismatches.append(f"{cid} epoch {e} {n} {k}: monitor {mine} against helper {want}")
                    else:
                        n_judged += 1
                        worst_value = max(worst_value, rel(mine[0], want[0]))
                        if rel(mine[0], want[0]) > REL or mine[1] != want[1]:
                            mismatches.append(f"{cid} epoch {e} {n} {k}: monitor {mine} against helper {want}")
            n_epochs += 1
        ok = True
        for n, pick in (("grad_share_low", min), ("grad_share_high", max)):
            for k in ("v5", "gated"):
                ev = [i for i, x in enumerate(res[f"{n}_{k}"]) if x is not None]
                want = hc[f"statistics_{k}"][n]
                if not ev:
                    got = None
                    good = want is None or not want.get("evaluated_indices")
                else:
                    i = pick(ev, key=lambda j: res[f"{n}_{k}"][j][0])
                    got = {"value": res[f"{n}_{k}"][i][0], "index": i, "term": res[f"{n}_{k}"][i][1],
                           "evaluated_indices": ev}
                    good = (want is not None and want.get("value") is not None
                            and rel(got["value"], want["value"]) <= REL and got["index"] == want["index"]
                            and got["term"] == want["term"] and got["evaluated_indices"] == want["evaluated_indices"])
                if not good:
                    ok = False
                    mismatches.append(f"{cid} statistics_{k} {n}: monitor {got} against helper {want}")
        stats_ok += ok
        g = hc["statistics_gated"]

        def show(s, fmt):
            if not s or s.get("value") is None:
                return f"none (judged {s.get('evaluated_indices') if s else None})"
            return f"{s['value']:{fmt}} at {s['index']} ({s['term']})"

        per_cell.append(f"  {cid}: {len(rows)} epochs; gated low {show(g.get('grad_share_low'), '.5f')}, high "
                        f"{show(g.get('grad_share_high'), '.4f')}; judged "
                        f"{(g.get('grad_share_low') or {}).get('evaluated_indices')}")
    out = [f"git rev-parse HEAD: {head}" + (f"  (src not clean: {dirty})" if dirty else ""),
           f"monitor.py sha256: {mon_sha}",
           f"helper output: {HELPER} (blob {blob})",
           f"thresholds: v5, sha256 {v5.sha256}; gated = v5's params plus min_lr_sum {GATE}",
           "",
           f"cells: {len(done)} done (cells_wall.tsv), all in the helper's output",
           f"epoch rows compared: {n_epochs}; detector results compared with a value: {n_judged} "
           f"(2 detectors x v5 and gated)",
           f"largest relative difference: values {worst_value:.3g}, clocks {worst_clock:.3g} (SPEC Order 4(c): 1e-9)",
           f"per-cell statistics (statistics_v5, statistics_gated) equal: {stats_ok} of {len(done)} cells",
           f"mismatches: {len(mismatches)}"]
    out += [f"  {m}" for m in mismatches]
    out += [f"skipped (the helper says skip at the same epochs): {len(skips)} cell-detector-variant(s)"]
    out += [f"  {m}" for m in sorted(skips)]
    out += ["", "per cell (the helper's gated statistics, which the monitor reproduced):"] + per_cell
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))
    assert not mismatches


if __name__ == "__main__":
    main()
