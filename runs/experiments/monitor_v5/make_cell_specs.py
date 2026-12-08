"""monitor_v5 (NT-356): write one spec per cell and the launch order (SPEC "The cells"). CPU only, no TensorFlow.

For each of the seven scenario files `configs/scenarios/monitor_v5_*.yaml` it writes
`cell_specs/<scenario>__<variant>__f<fold>__s<seed>.yaml`: the scenario with `folds: [f]`, `seeds: [s]`, one variant and an absolute `base_config`. The
scenario name, the overrides and the variant are unchanged, so each copy's one cell is the scenario's own cell. Then it
writes `order.json`: the driver's items in the SPEC's order (phase P, phase I, then the calibration and held-out cells
interleaved three to one).

Checks (each an assert):
- every grid's FOLD_STARTS equal the stored scenario that defines the grid (SPEC appendix);
- the five C/H scenario files differ only in FOLD_STARTS, name, description, folds and seeds;
- the pilot equals the population except EPOCHS 3, DETERMINISTIC_GRU and the probe in the variants; the injected
  scenario equals it except EPOCHS 3 and PREFLIGHT warn, with the two outer multipliers in the variants;
- the fold lists and the C/H order are the SPEC's; no fold -1 anywhere; H2 only folds -10..-6.

Run: python make_cell_specs.py
"""
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SC = WT / "configs" / "scenarios"
MAIN_SC = Path("D:/Разобрать/nt/neural_trade/configs/scenarios")

# SPEC appendix: the grid each scenario uses, and the stored scenario that defines that grid
GRID_OF = {"monitor_v5_pilot": "B", "monitor_v5_inject": "B", "monitor_v5_cal_b": "B", "monitor_v5_cal_a": "A",
           "monitor_v5_cal_bp": "B'", "monitor_v5_ho_h1": "H1", "monitor_v5_ho_h2": "H2"}
DEFINED_BY = {"B": "monitor_v2_noprobe", "A": "funnel_night_v1_screen", "B'": "funnel_night_v1_confirm",
              "H1": "monitor_oos_v1_bt_h1", "H2": "monitor_oos_v1_bt_h2"}
SCEN_OF_GRID = {"B": "monitor_v5_cal_b", "A": "monitor_v5_cal_a", "B'": "monitor_v5_cal_bp",
                "H1": "monitor_v5_ho_h1", "H2": "monitor_v5_ho_h2"}
SEED_OF_GRID = {"B": 0, "A": 0, "B'": 0, "H1": 11, "H2": 12}

# SPEC "The order of phases C and H"
C_ORDER = ["B:-10", "A:-6", "B:-2", "A:-8", "B:-4", "A:-9", "B:-5", "A:-3", "B:-7", "A:-10", "B:-6", "A:-2", "B:-8",
           "A:-4", "B:-9", "A:-5", "B:-3", "A:-7", "B':-10"]
H_ORDER = ["H1:-10", "H2:-8", "H1:-6", "H2:-10", "H1:-2", "H2:-6", "H1:-8", "H2:-9", "H1:-4", "H2:-7", "H1:-9",
           "H1:-5", "H1:-3", "H1:-7"]

POP_ONLY = {"FOLD_STARTS"}
EXPECTED_FOLDS = {"monitor_v5_cal_b": [-10, -2, -4, -5, -7, -6, -8, -9, -3],
                  "monitor_v5_cal_a": [-6, -8, -9, -3, -10, -2, -4, -5, -7],
                  "monitor_v5_cal_bp": [-10],
                  "monitor_v5_ho_h1": [-10, -6, -2, -8, -4, -9, -5, -3, -7],
                  "monitor_v5_ho_h2": [-8, -10, -6, -9, -7],
                  "monitor_v5_pilot": [-10], "monitor_v5_inject": [-10]}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    specs = {n: load(SC / f"{n}.yaml") for n in GRID_OF}
    for n, s in specs.items():
        assert s["name"] == n, (n, s["name"])
        assert s["base_config"] == "../default.yaml", n
        assert s["folds"] == EXPECTED_FOLDS[n], (n, s["folds"])
        assert -1 not in s["folds"], n
        grid = GRID_OF[n]
        stored = load(MAIN_SC / f"{DEFINED_BY[grid]}.yaml")
        assert s["overrides"]["FOLD_STARTS"] == stored["overrides"]["FOLD_STARTS"], (n, grid)
        assert s["overrides"]["FOLD_STARTS"][9] == "2026-07-22T20:12:00", n
    assert all(f in range(-10, -5) for f in specs["monitor_v5_ho_h2"]["folds"])

    pop = specs["monitor_v5_cal_b"]
    pop_ov = {k: v for k, v in pop["overrides"].items() if k not in POP_ONLY}
    for n in ("monitor_v5_cal_a", "monitor_v5_cal_bp", "monitor_v5_ho_h1", "monitor_v5_ho_h2"):
        s = specs[n]
        assert {k: v for k, v in s["overrides"].items() if k not in POP_ONLY} == pop_ov, n
        assert s["variants"] == {"probe": {}}, n
        for key in ("strategy", "backtest", "run", "schema_version"):
            assert s[key] == pop[key], (n, key)
        assert s["seeds"] == [SEED_OF_GRID[GRID_OF[n]]], n
    assert pop["variants"] == {"probe": {}} and pop["seeds"] == [0]
    assert pop_ov["PROBE_GRADIENTS"] is True and pop_ov["PROBE_EVERY"] == 50 and pop_ov["EPOCHS"] == 14
    assert pop_ov["MONITOR_MODE"] == "soft" and "DETERMINISTIC_GRU" not in pop_ov and "PREFLIGHT" not in pop_ov

    pil = specs["monitor_v5_pilot"]
    want = {k: v for k, v in pop_ov.items() if k not in ("PROBE_GRADIENTS", "PROBE_EVERY")}
    want.update(EPOCHS=3, DETERMINISTIC_GRU=True)
    assert {k: v for k, v in pil["overrides"].items() if k not in POP_ONLY} == want, pil["overrides"]
    assert pil["overrides"]["FOLD_STARTS"] == pop["overrides"]["FOLD_STARTS"]
    assert pil["variants"] == {"det_off": {"PROBE_GRADIENTS": False},
                               "det_on": {"PROBE_GRADIENTS": True, "PROBE_EVERY": 50}}, pil["variants"]
    assert pil["seeds"] == [0]

    inj = specs["monitor_v5_inject"]
    want = dict(pop_ov, EPOCHS=3, PREFLIGHT="warn")
    assert {k: v for k, v in inj["overrides"].items() if k not in POP_ONLY} == want, inj["overrides"]
    assert inj["overrides"]["FOLD_STARTS"] == pop["overrides"]["FOLD_STARTS"]
    assert inj["variants"] == {"nll_x1000": {"LAMBDA_NLL_OUTER": 1000.0}, "dir_x0001": {"LAMBDA_DIR_OUTER": 0.001}}
    assert inj["seeds"] == [0]

    # every C/H window exactly once, in the scenario files' fold order per grid
    for order, grids in ((C_ORDER, ("B", "A", "B'")), (H_ORDER, ("H1", "H2"))):
        assert len(order) == len(set(order))
        for g in grids:
            folds = [int(w.split(":")[1]) for w in order if w.split(":")[0] == g]
            assert folds == specs[SCEN_OF_GRID[g]]["folds"], (g, folds)
    assert len(C_ORDER) == 19 and len(H_ORDER) == 14

    out = HERE / "cell_specs"
    out.mkdir(exist_ok=True)
    base = (WT / "configs" / "default.yaml").as_posix()

    def write_cell(n: str, variant: str, fold: int, seed: int) -> str:
        s = dict(specs[n])
        s["base_config"] = base
        s["variants"] = {variant: specs[n]["variants"][variant]}
        s["folds"] = [fold]
        s["seeds"] = [seed]
        name = f"{n}__{variant}__f{fold}__s{seed}.yaml"
        head = (f"# monitor_v5 (NT-356): one cell of configs/scenarios/{n}.yaml, written by make_cell_specs.py.\n"
                f"# Only base_config (absolute), variants, folds and seeds differ from the scenario file.\n")
        (out / name).write_text(head + yaml.safe_dump(s, sort_keys=False, allow_unicode=True), encoding="utf-8",
                                newline="\n")
        back = load(out / name)
        assert {k: v for k, v in back.items() if k not in ("base_config", "variants", "folds", "seeds")} == \
               {k: v for k, v in specs[n].items() if k not in ("base_config", "variants", "folds", "seeds")}
        return (out / name).relative_to(WT).as_posix()

    items = []
    for v in ("det_off", "det_on"):
        items.append({"id": f"P:{v}", "phase": "P", "scenario": "monitor_v5_pilot", "variant": v, "fold": -10,
                      "seed": 0, "window": "B:-10", "spec": write_cell("monitor_v5_pilot", v, -10, 0)})
    for v in ("nll_x1000", "dir_x0001"):
        items.append({"id": f"I:{v}", "phase": "I", "scenario": "monitor_v5_inject", "variant": v, "fold": -10,
                      "seed": 0, "window": "B:-10", "spec": write_cell("monitor_v5_inject", v, -10, 0)})

    def ch_item(phase: str, w: str) -> dict:
        g, f = w.split(":")
        n, seed = SCEN_OF_GRID[g], SEED_OF_GRID[g]
        return {"id": f"{phase}:{w}", "phase": phase, "scenario": n, "variant": "probe", "fold": int(f),
                "seed": seed, "window": w, "spec": write_cell(n, "probe", int(f), seed)}

    ch, ci, hi = [], 0, 0
    while ci < len(C_ORDER) or hi < len(H_ORDER):
        for _ in range(3):
            if ci < len(C_ORDER):
                ch.append(ch_item("C", C_ORDER[ci]))
                ci += 1
        if hi < len(H_ORDER):
            ch.append(ch_item("H", H_ORDER[hi]))
            hi += 1
    # SPEC: C1 C2 C3 H1 ... C16 C17 C18 H6 C19 H7, then H8..H14
    assert [x["window"] for x in ch[:4]] == ["B:-10", "A:-6", "B:-2", "H1:-10"]
    assert [x["id"] for x in ch[24:27]] == ["C:B':-10", "H:H1:-8", "H:H2:-9"], [x["id"] for x in ch[24:27]]
    assert len(ch) == 33 and sum(x["phase"] == "C" for x in ch[:24]) == 18
    items += ch
    (HERE / "order.json").write_text(json.dumps(items, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {len(items)} items: " + ", ".join(x["id"] for x in items))


if __name__ == "__main__":
    main()
