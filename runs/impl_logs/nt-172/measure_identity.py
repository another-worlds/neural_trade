"""NT-172 (1): which Config fields differ between a stored cell's config.yaml and today's spec cell.

For every scenario with stored run directories (``<store>/scenarios/<name>/``) and a spec, every stored run directory
is matched to the spec cell with its cell key (meta.json ``engine.cell_key``). Its identity (``config_identity`` of
``Config.from_stored_yaml`` plus ``engine.spec_values``, as ``config_hash_of_dir`` computes it) is compared field by
field with the spec cell's identity. Writes, under ``--out``:

* ``fields.csv``: one row per (scenario, field): how many stored cells differ in it, the stored and spec values seen;
* ``scenarios.csv``: one row per scenario: stored run dirs, cells of the spec, run dirs whose identity matches;
* ``matches.json``: the set of matching (scenario, run dir) pairs under the code it runs on (``--tag``), so a run
  before and after a change can be compared (criterion 3: no identity moves for a cell that matches today).

Specs: the ``configs/scenarios/*.yaml`` whose ``name`` is the scenario's, in the checkout this script imports; a scenario without one is measured
against each of its stored specs (``specs/<hash>.json``) and reported per spec.

Usage (no TensorFlow is loaded)::

    NT_BLOCK_TF=1 PYTHONPATH=<checkout>/src python measure_identity.py --store <main>/runs --out <dir> --tag before
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

from neural_trade.core.config import Config
from neural_trade.experiments import scenario as scn
from neural_trade.experiments.scenario import Scenario


def _short(v, n=60):
    t = json.dumps(v, default=str, sort_keys=True)
    return t if len(t) <= n else t[: n - 3] + "..."


def stored_identity(run_dir: Path):
    cfg = Config.from_stored_yaml(run_dir / "config.yaml")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    sv = (meta.get("engine") or {}).get("spec_values")
    if isinstance(sv, dict) and sv:
        cfg = cfg.copy(**sv)
    return scn.config_identity(cfg), meta


def specs_of(name: str, sdir: Path, repo: Path):
    import yaml

    for yml in sorted((repo / "configs" / "scenarios").glob("*.yaml")):
        data = yaml.safe_load(yml.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("name") == name:
            return [(f"yaml:{yml.name}", Scenario.from_yaml(yml))]
    out = []
    for p in sorted((sdir / "specs").glob("*.json")):
        try:
            out.append((f"store:{p.stem}", Scenario.from_dict(json.loads(p.read_text(encoding="utf-8")),
                                                               source=p, base_dir=repo / "configs" / "scenarios")))
        except Exception as exc:          # noqa: BLE001 - a record
            out.append((f"store:{p.stem}", exc))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--repo", default=str(Path(scn.__file__).resolve().parents[3]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="now")
    a = ap.parse_args(argv)
    t0 = time.time()
    store, repo, out = Path(a.store), Path(a.repo), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    field_rows = collections.OrderedDict()
    scen_rows, matches = [], []
    for sdir in sorted((store / "scenarios").iterdir()):
        if not sdir.is_dir():
            continue
        runs = sorted(d for d in sdir.iterdir() if d.is_dir() and (d / "config.yaml").is_file())
        if not runs:
            continue
        for label, sc in specs_of(sdir.name, sdir, repo):
            row = {"scenario": sdir.name, "spec": label, "stored_dirs": len(runs), "spec_cells": 0, "keyed": 0,
                   "match_now": 0, "settings_match": 0, "unreadable": 0, "note": ""}
            if isinstance(sc, Exception):
                row["note"] = f"spec does not load: {type(sc).__name__}: {str(sc)[:120]}"
                scen_rows.append(row)
                continue
            try:
                pairs = sc.validate()
            except Exception as exc:      # noqa: BLE001
                row["note"] = f"spec does not validate: {type(exc).__name__}: {str(exc)[:120]}"
                scen_rows.append(row)
                continue
            cells = {c.key: cfg for c, cfg in pairs}
            row["spec_cells"] = len(cells)
            settings = sc.settings_hash
            for d in runs:
                try:
                    ident, meta = stored_identity(d)
                except Exception as exc:  # noqa: BLE001
                    row["unreadable"] += 1
                    key = ("<unreadable>", f"{type(exc).__name__}: {str(exc)[:80]}")
                    fr = field_rows.setdefault((sdir.name, label) + key, {"n": 0, "stored": set(), "spec": set()})
                    fr["n"] += 1
                    continue
                eng = meta.get("engine") or {}
                key = eng.get("cell_key")
                if key not in cells:
                    continue
                row["keyed"] += 1
                if eng.get("settings_hash") == settings:
                    row["settings_match"] += 1
                want = scn.config_identity(cells[key])
                if scn.short_hash(ident) == scn.short_hash(want):
                    row["match_now"] += 1
                    matches.append([sdir.name, label, d.name])
                    continue
                for f in sorted(set(ident) | set(want)):
                    sv, wv = ident.get(f, "<default>"), want.get(f, "<default>")
                    if sv != wv:
                        fr = field_rows.setdefault((sdir.name, label, f, ""), {"n": 0, "stored": set(), "spec": set()})
                        fr["n"] += 1
                        fr["stored"].add(_short(sv))
                        fr["spec"].add(_short(wv))
            scen_rows.append(row)
    with open(out / f"scenarios_{a.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scen_rows[0]))
        w.writeheader()
        w.writerows(scen_rows)
    with open(out / f"fields_{a.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "spec", "field", "detail", "n_cells_differ", "stored_values", "spec_values"])
        for (s, lab, f, det), v in field_rows.items():
            w.writerow([s, lab, f, det, v["n"], " | ".join(sorted(v["stored"])), " | ".join(sorted(v["spec"]))])
    (out / f"matches_{a.tag}.json").write_text(json.dumps(sorted(matches), indent=0), encoding="utf-8")
    tot = collections.Counter()
    for r in scen_rows:
        for k in ("stored_dirs", "keyed", "match_now", "unreadable"):
            tot[k] += r[k]
    print(f"[{a.tag}] scenarios/specs {len(scen_rows)}; " + ", ".join(f"{k} {v}" for k, v in tot.items())
          + f"; {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
