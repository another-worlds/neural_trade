"""monitor_v6 (NT-421): the scenario files, one spec per cell and the launch order (SPEC.md "The cells"). CPU, no TensorFlow.

1. Writes the seven scenario files `configs/scenarios/monitor_v6_*.yaml` from NT-356's (monitor_v5_*): the same
   population overrides with `MONITOR_THRESHOLDS: configs/monitor_thresholds_v6.yaml` added, so the live monitor is v6.
   - monitor_v6_pc: NT-356's injected scenario with `EPOCHS` 4 (one more than NT-356's 3), variant dir_x0001
     (`LAMBDA_DIR_OUTER` 0.001), `PREFLIGHT` warn, window B:-10, seed 0;
   - monitor_v6_stress_a: grid A, seed 0, variants pe10 (`PROBE_EVERY` 10) and lr5e4 (`LR` 0.0005);
   - monitor_v6_ho_b, _ho_a, _ho_bp, _ho_h1, _ho_h2: the held-out windows, variant probe ({}), seeds as NT-356's grids.
2. Writes `cell_specs/<scenario>__<variant>__f<fold>__s<seed>.yaml`: the scenario with one variant, `folds: [f]`,
   `seeds: [s]` and an absolute `base_config`. The scenario name, the overrides and the variant are unchanged, so each
   copy's one cell is the scenario's own cell.
3. Writes `order.json`: the 27 items in the SPEC's launch order (PC, S1, S2, H1-H4, S3, S4, H5-H22).

Checks (each an assert): every grid's FOLD_STARTS equal the stored scenario that defines the grid (SPEC appendix) and
NT-356's scenario of that grid; the population equals NT-356's except FOLD_STARTS and MONITOR_THRESHOLDS; the PC equals
NT-356's injected scenario except EPOCHS and MONITOR_THRESHOLDS; the held-out order equals heldout_order.py's
SPEC_ORDER; no fold -1; H2 only folds -10..-6; no window of NT-356's 15 calibration cells is held out here.

Run: python make_cell_specs.py
"""
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SC = WT / "configs" / "scenarios"
V6_REL = "configs/monitor_thresholds_v6.yaml"

GRID_SCEN_V5 = {"B": "monitor_v5_cal_b", "A": "monitor_v5_cal_a", "B'": "monitor_v5_cal_bp", "H1": "monitor_v5_ho_h1",
                "H2": "monitor_v5_ho_h2"}
DEFINED_BY = {"B": "monitor_v2_noprobe", "A": "funnel_night_v1_screen", "B'": "funnel_night_v1_confirm",
              "H1": "monitor_oos_v1_bt_h1", "H2": "monitor_oos_v1_bt_h2"}
SEED_OF_GRID = {"B": 0, "A": 0, "B'": 0, "H1": 11, "H2": 12}
HO_SCEN = {"B": "monitor_v6_ho_b", "A": "monitor_v6_ho_a", "B'": "monitor_v6_ho_bp", "H1": "monitor_v6_ho_h1",
           "H2": "monitor_v6_ho_h2"}
V5_CAL_WINDOWS = {"B:-10", "B:-7", "B:-6", "B:-5", "B:-4", "B:-2", "A:-10", "A:-9", "A:-8", "A:-6", "A:-3", "A:-2",
                  "H1:-10", "H1:-6", "H2:-8"}

# SPEC "The items, in launch order"
STRESS = {"S1": ("pe10", "A:-6"), "S2": ("lr5e4", "A:-10"), "S3": ("pe10", "A:-3"), "S4": ("lr5e4", "A:-8")}
HELD = ["H2:-10", "H2:-7", "B':-9", "A:-5", "B:-9", "H2:-6", "B':-8", "B:-3", "B':-10", "B':-7", "B:-8", "H1:-4",
        "H2:-9", "H1:-5", "H1:-7", "H1:-3", "H1:-9", "B':-6", "H1:-8", "A:-4", "A:-7", "H1:-2"]
LAUNCH = ["PC", "S1", "S2", "H1", "H2", "H3", "H4", "S3", "S4"] + [f"H{i}" for i in range(5, 23)]
KIND = {"pe10": "pe10", "lr5e4": "lr"}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dump(head: str, spec: dict, path: Path) -> None:
    path.write_text(head + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8",
                    newline="\n")
    assert load(path) == spec, path


def main() -> None:
    import heldout_order
    assert HELD == heldout_order.SPEC_ORDER, "the held-out order differs from heldout_order.py"
    assert len(HELD) == 22 == len(set(HELD)) and not (set(HELD) & V5_CAL_WINDOWS)
    assert all(int(w.split(":")[1]) in range(-10, -5) for w in HELD if w.startswith("H2:"))
    assert all(w.split(":")[1] != "-1" for w in HELD)

    v5 = {g: load(SC / f"{n}.yaml") for g, n in GRID_SCEN_V5.items()}
    inj = load(SC / "monitor_v5_inject.yaml")
    for g, s in v5.items():
        stored = load(SC / f"{DEFINED_BY[g]}.yaml")
        assert s["overrides"]["FOLD_STARTS"] == stored["overrides"]["FOLD_STARTS"], g
        assert s["overrides"]["FOLD_STARTS"][9] == "2026-07-22T20:12:00", g
        assert s["seeds"] == [SEED_OF_GRID[g]], g
    pop = v5["B"]
    pop_ov = {k: v for k, v in pop["overrides"].items() if k != "FOLD_STARTS"}
    assert pop_ov["PROBE_GRADIENTS"] is True and pop_ov["PROBE_EVERY"] == 50 and pop_ov["EPOCHS"] == 14
    assert pop_ov["MONITOR_MODE"] == "soft" and "DETERMINISTIC_GRU" not in pop_ov and "MONITOR_THRESHOLDS" not in pop_ov
    assert "LR" not in pop_ov and "PREFLIGHT" not in pop_ov
    for g, s in v5.items():
        assert {k: v for k, v in s["overrides"].items() if k != "FOLD_STARTS"} == pop_ov, g
        for key in ("strategy", "backtest", "run", "schema_version", "base_config"):
            assert s[key] == pop[key], (g, key)
    assert {k: v for k, v in inj["overrides"].items() if k != "FOLD_STARTS"} == dict(pop_ov, EPOCHS=3, PREFLIGHT="warn")
    assert inj["overrides"]["FOLD_STARTS"] == pop["overrides"]["FOLD_STARTS"]
    assert inj["variants"]["dir_x0001"] == {"LAMBDA_DIR_OUTER": 0.001}

    def scenario(name, desc, grid, overrides_extra, variants, folds, seed):
        ov = dict(v5[grid]["overrides"])
        ov.update(overrides_extra)
        ov["MONITOR_THRESHOLDS"] = V6_REL
        return {"schema_version": pop["schema_version"], "name": name, "description": desc,
                "base_config": pop["base_config"], "overrides": ov, "variants": variants, "folds": folds,
                "seeds": [seed], "strategy": pop["strategy"], "backtest": pop["backtest"], "run": pop["run"]}

    head0 = ("# NT-421 monitor_v6 (SPEC: runs/experiments/monitor_v6/SPEC.md, b9e799e8, and SPEC_addendum_1.md, 8b2315f7).\n"
             "# Written by runs/experiments/monitor_v6/make_cell_specs.py from NT-356's scenario of the same grid: the "
             "same\n# population (the default network, probe on, Binance timed layout, fast path), with MONITOR_THRESHOLDS "
             "v6 (by path),\n# so the live monitor is v6 (mode soft: every alarm recorded, none stops a run). The 10th "
             "FOLD_STARTS entry\n# is the lockbox (fold -1), never run. The driver runs one cell per process from "
             "per-cell copies (cell_specs/).\n")
    scen = {}
    pc_ov = {"EPOCHS": 4, "PREFLIGHT": "warn"}
    scen["monitor_v6_pc"] = (scenario("monitor_v6_pc", "NT-421 positive control: LAMBDA_DIR_OUTER x0.001, probe on, "
                                      "4 epochs, Binance timed layout, window B:-10, seed 0, live monitor v6.", "B", pc_ov,
                                      {"dir_x0001": {"LAMBDA_DIR_OUTER": 0.001}}, [-10], 0),
                             "# Positive control (SPEC slot 1): NT-356's injected dir_x0001 cell, one epoch longer; "
                             "expected under v6:\n# grad_share_low fires at epoch index 3 (alarm epoch 4, step 172) and "
                             "not at 0-2.\n")
    stress_folds = [int(STRESS[s][1].split(":")[1]) for s in ("S1", "S2", "S3", "S4")]
    scen["monitor_v6_stress_a"] = (scenario("monitor_v6_stress_a", "NT-421 stress cells: PROBE_EVERY 10 or LR 0.0005, "
                                            "probe on, Binance timed layout, grid A, seed 0, live monitor v6.", "A", {},
                                            {"pe10": {"PROBE_EVERY": 10}, "lr5e4": {"LR": 0.0005}}, stress_folds, 0),
                                   "# Stress cells (SPEC slots 2, 3, 8, 9): S1 pe10 A:-6, S2 lr5e4 A:-10, S3 pe10 A:-3, "
                                   "S4 lr5e4 A:-8; only these\n# four (variant, fold) cells are run.\n")
    for g in ("B", "A", "B'", "H1", "H2"):
        folds = [int(w.split(":")[1]) for w in HELD if w.split(":")[0] == g]
        scen[HO_SCEN[g]] = (scenario(HO_SCEN[g], f"NT-421 held-out cells: the default network, probe on, Binance timed "
                                     f"layout, grid {g}, seed {SEED_OF_GRID[g]}, live monitor v6.", g, {},
                                     {"probe": {}}, folds, SEED_OF_GRID[g]),
                            f"# Held-out cells of grid {g} (SPEC \"The cells\"), folds in launch order.\n")
    for name, (s, head) in scen.items():
        dump(head0 + head, s, SC / f"{name}.yaml")
        back = load(SC / f"{name}.yaml")
        ov = {k: v for k, v in back["overrides"].items() if k not in ("FOLD_STARTS", "MONITOR_THRESHOLDS")}
        if name == "monitor_v6_pc":
            assert ov == dict(pop_ov, EPOCHS=4, PREFLIGHT="warn"), ov
        else:
            assert ov == pop_ov, name
        assert back["overrides"]["MONITOR_THRESHOLDS"] == V6_REL

    out = HERE / "cell_specs"
    out.mkdir(exist_ok=True)
    base = (WT / "configs" / "default.yaml").as_posix()

    def write_cell(n: str, variant: str, fold: int, seed: int) -> str:
        s = dict(scen[n][0])
        s["base_config"] = base
        s["variants"] = {variant: scen[n][0]["variants"][variant]}
        s["folds"] = [fold]
        s["seeds"] = [seed]
        name = f"{n}__{variant}__f{fold}__s{seed}.yaml"
        head = (f"# monitor_v6 (NT-421): one cell of configs/scenarios/{n}.yaml, written by make_cell_specs.py.\n"
                f"# Only base_config (absolute), variants, folds and seeds differ from the scenario file.\n")
        dump(head, s, out / name)
        back = load(out / name)
        assert {k: v for k, v in back.items() if k not in ("base_config", "variants", "folds", "seeds")} == \
               {k: v for k, v in scen[n][0].items() if k not in ("base_config", "variants", "folds", "seeds")}
        assert fold in scen[n][0]["folds"] and seed in scen[n][0]["seeds"]
        return (out / name).relative_to(WT).as_posix()

    items = []
    for slot, label in enumerate(LAUNCH, start=1):
        if label == "PC":
            x = {"kind": "pc", "scenario": "monitor_v6_pc", "variant": "dir_x0001", "fold": -10, "seed": 0,
                 "window": "B:-10"}
        elif label.startswith("S"):
            variant, w = STRESS[label]
            x = {"kind": KIND[variant], "scenario": "monitor_v6_stress_a", "variant": variant,
                 "fold": int(w.split(":")[1]), "seed": 0, "window": w}
        else:
            w = HELD[int(label[1:]) - 1]
            g, f = w.split(":")
            x = {"kind": "heldout", "scenario": HO_SCEN[g], "variant": "probe", "fold": int(f), "seed": SEED_OF_GRID[g],
                 "window": w}
        x = {"id": f"{label}:{x['window']}", "slot": slot, "label": label, **x}
        x["spec"] = write_cell(x["scenario"], x["variant"], x["fold"], x["seed"])
        items.append(x)
    assert [x["window"] for x in items if x["kind"] == "heldout"] == HELD
    assert len(items) == 27 and len({x["spec"] for x in items}) == 27
    assert [x["id"] for x in items[:9]] == ["PC:B:-10", "S1:A:-6", "S2:A:-10", "H1:H2:-10", "H2:H2:-7", "H3:B':-9",
                                            "H4:A:-5", "S3:A:-3", "S4:A:-8"], [x["id"] for x in items[:9]]
    (HERE / "order.json").write_text(json.dumps(items, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {len(scen)} scenario files and {len(items)} items: " + ", ".join(x["id"] for x in items))


if __name__ == "__main__":
    main()
