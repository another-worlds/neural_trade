"""The hub's experiment cards (NT-389, D-084 reading 2): the card schema, the numbers read from each study's results file
by key path and checked against it (a planted mismatch fails the build), the figure budget, and the «Эксперименты»
module's presence in the page, the check and the model. No browser: docs/hub/check_page.py checks the rendered module."""
import copy
import importlib.util
import inspect
import json
import re
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HUB = REPO / "docs" / "hub"
# the committed cards, read from the study folders, newest first: a new card needs no edit here (NT-405, point 6)
COMMITTED = {p.parent.name: json.loads(p.read_text(encoding="utf-8"))
             for p in (REPO / "runs" / "experiments").glob("*/card.json")}
STUDIES = sorted(COMMITTED, key=lambda s: -COMMITTED[s]["seq"])


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cards():
    return _load("hub_cards_under_test", HUB / "cards.py")


@pytest.fixture(scope="module")
def loaded(cards):
    return cards.load(REPO)


def _study(tmp_path, study="nt388_big_moves_s1"):
    """A copy of one study folder (card, results, REPORT, figure) under a fake repository root; returns (root, card)."""
    src = REPO / "runs" / "experiments" / study
    dst = tmp_path / "runs" / "experiments" / study
    dst.mkdir(parents=True)
    card = json.loads((src / "card.json").read_text(encoding="utf-8"))
    for name in ("card.json", card["results"], card["report"], card["figure"]):
        shutil.copy(src / name, dst / name)
    return tmp_path, card


def _write(root, card, study=None):
    (root / "runs" / "experiments" / (study or card["study"]) / "card.json").write_text(json.dumps(card, ensure_ascii=False),
                                                                            encoding="utf-8")


# ---- the committed cards

def test_the_committed_cards_newest_first(cards, loaded):
    assert len(STUDIES) >= 6 and [c["study"] for c in loaded] == STUDIES
    seqs = [c["seq"] for c in loaded]
    assert seqs == sorted(set(seqs), reverse=True)
    assert {c["verdict"] for c in loaded} <= set(cards.VERDICTS) and {c["stage"] for c in loaded} <= {1, 2, 3, 4}


def test_every_number_is_the_results_file_value_at_its_key_path(cards, loaded):
    n = 0
    for c in loaded:
        data = json.loads((REPO / c["results"]).read_text(encoding="utf-8"))
        assert [ln["cost_bps"] for ln in c["lines"]] == [0, 10]
        for ln in c["lines"]:
            for who in ("arm", "benchmark"):
                for metric in ("sharpe", "pnl"):
                    r = ln[who][metric]
                    got = [cards.resolve(data, p)[0] for p in r["paths"]]
                    assert got == [r["est"], r["lo"], r["hi"]]
                    assert r["lo"] <= r["est"] <= r["hi"]
                    n += 3
    assert n == len(STUDIES) * 2 * 2 * 2 * 3


def test_headline_arms_are_the_ones_the_reports_name(loaded):
    # nt408_arm_lr_s2 writes its arms "window_sigma 5e-4" in the REPORT and "window_sigma@5e-4" in the results
    for c in loaded:
        report = (REPO / c["report"]).read_text(encoding="utf-8")
        assert c["arm"]["name"].replace("@", " ") in report, (c["study"], c["arm"]["name"])
        assert c["benchmark"]["name"].split("_")[0] in {"BH", "BH1"} and c["arm"]["name"] != c["benchmark"]["name"]


def test_nt408_card_rows_are_the_studys_own_numbers():
    """nt408's card reads card_results.json, a copy of two rows of results.json (make_card.py)."""
    folder = REPO / "runs" / "experiments" / "nt408_arm_lr_s2"
    full = json.loads((folder / "results.json").read_text(encoding="utf-8"))["material"]["window_sigma@5e-4"]
    rows = json.loads((folder / "card_results.json").read_text(encoding="utf-8"))["arms"]
    for who, prefix in (("window_sigma@5e-4", ""), ("BH1", "bh_")):
        for key, row in rows[who].items():
            stored = full[prefix + key]
            assert [row.get("point", row.get("mean")), row["lo"], row["hi"]] == [stored[k] for k in ("mean", "lo", "hi")]


def test_committed_cards_validate_and_hold_no_numbers(cards):
    from jsonschema import Draft202012Validator
    schema = json.loads((HUB / "schema" / "card.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    for study in STUDIES:
        card = json.loads((REPO / "runs" / "experiments" / study / "card.json").read_text(encoding="utf-8"))
        assert not list(Draft202012Validator(schema).iter_errors(card)), study
        texts = [card["title"], card["reason"], card["arm"]["ru"], card["benchmark"]["ru"]]
        assert not any(re.search(r"\d", cards.REF.sub(" ", t)) for t in texts), study
        # no value of its own: every leaf under lines is a key path string (or the cost label)
        for ln in card["lines"]:
            for who in ("arm", "benchmark"):
                assert all(isinstance(p, str) for m in ln[who].values() for p in m)


# ---- key paths

def test_resolve_keys_indices_and_selectors(cards):
    data = {"arms": [{"arm": "A", "band": 0.1, "cost_bps": 0, "s": {"point": 1.5}},
                     {"arm": "A", "band": 0.25, "cost_bps": 0, "s": {"point": 2.5}}], "refs": {"BH1": {"x_c10": 3}}}
    assert cards.resolve(data, "arms[arm=A,band=0.1,cost_bps=0].s.point")[0] == 1.5
    assert cards.resolve(data, "arms[1].s.point")[0] == 2.5
    assert cards.resolve(data, "refs.BH1.x_c10")[0] == 3
    for bad in ("arms[arm=A].s.point", "arms[arm=B].s.point", "refs.BH2.x_c10", "arms[7].s", "refs[0]"):
        with pytest.raises(KeyError):
            cards.resolve(data, bad)


# ---- the build fails on a bad card

def test_the_copied_card_loads(cards, tmp_path):
    root, _ = _study(tmp_path)
    assert [c["study"] for c in cards.load(root)] == ["nt388_big_moves_s1"]


@pytest.mark.parametrize("plant, expect", [
    # a path that reads the 10 bps line under the cost-0 line
    (lambda c: c["lines"][0]["arm"]["sharpe"].__setitem__(0, "arms.H-LONG.sharpe_c10.point"), "does not read the 0 bps line"),
    # a path that reads another arm than the card's headline arm
    (lambda c: c["lines"][0]["arm"]["pnl"].__setitem__(0, "arms.H-NET.pnl_block_c0.mean"), "does not read the arm"),
    # a path that reads the arm under the benchmark
    (lambda c: c["lines"][1]["benchmark"]["sharpe"].__setitem__(0, "arms.H-LONG.sharpe_c10.point"), "does not read the benchmark"),
    # a key path that is not in the results file
    (lambda c: c["lines"][0]["arm"]["sharpe"].__setitem__(1, "arms.H-LONG.sharpe_c0.nope"), "is missing"),
    # an interval that does not hold its point
    (lambda c: c["lines"][0]["arm"]["sharpe"].reverse(), "does not hold"),
    # a typed number in a Russian text
    (lambda c: c.__setitem__("title", "Редкие сделки: Шарп 4,7"), "holds a number"),
    # only one cost
    (lambda c: c["lines"][1].__setitem__("cost_bps", 0), "costs"),
    # another study's name
    (lambda c: c.__setitem__("study", "vol_sizing_s1"), "folder"),
    # a field the schema does not know
    (lambda c: c.__setitem__("sharpe", 4.7), "card.schema.json"),
    # a figure that does not exist
    (lambda c: c.__setitem__("figure", "none.png"), "does not exist"),
])
def test_a_planted_defect_fails_the_build(cards, tmp_path, plant, expect):
    root, card = _study(tmp_path)
    card = copy.deepcopy(card)
    plant(card)
    _write(root, card, "nt388_big_moves_s1")
    with pytest.raises(SystemExit, match=expect):
        cards.load(root)


def test_a_card_whose_numbers_do_not_match_the_study_fails(cards, tmp_path):
    """The planted mismatch: the results file says one Sharpe, the study's REPORT another. The card reads the file, so
    its number no longer matches what the study states, and the build fails."""
    root, card = _study(tmp_path)
    res = root / "runs" / "experiments" / card["study"] / card["results"]
    data = json.loads(res.read_text(encoding="utf-8"))
    data["arms"]["H-LONG"]["sharpe_c0"]["point"] = 4.9137        # the REPORT says +4.70; 4.91 appears nowhere in it
    res.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit, match="do not match"):
        cards.load(root)


def test_a_repeated_seq_fails(cards, tmp_path):
    root, card = _study(tmp_path)
    root2, card2 = _study(tmp_path, "nt398_hour_holds_s1")
    card2["seq"] = card["seq"]
    _write(root2, card2)
    with pytest.raises(SystemExit, match="seq repeats"):
        cards.load(root)


# ---- the build's figures and the module's presence

def test_figures_are_embedded_within_the_budget_and_fail_past_it(monkeypatch, loaded):
    build = _load("hub_build_cards_under_test", HUB / "build.py")
    figs, total = build.figures({"experiments": loaded})
    assert list(figs) == STUDIES and 0 < total <= build.FIG_BUDGET
    assert all(f["src"].startswith("data:image/webp;base64,") and f["w"] <= build.FIG_WIDTH for f in figs.values())
    monkeypatch.setattr(build, "FIG_BUDGET", total - 1)
    with pytest.raises(SystemExit, match="FIG_BUDGET"):
        build.figures({"experiments": loaded})


def test_the_module_is_in_the_model_the_page_and_the_check():
    hm = _load("hub_model_cards_under_test", HUB / "model.py")
    assert hm.KINDS["experiments"] == ("experiment", True)
    page = (HUB / "template.html").read_text(encoding="utf-8")
    assert '["s11", "Эксперименты"' in page and re.search(r"const SCREENS = \{[^}]*\bs11\b", page)
    cp = _load("hub_check_page_cards_under_test", HUB / "check_page.py")
    assert cp.MODULES.index("s11") == cp.MODULES.index("s2") + 1 and cp.tb.SCREENS["hub"] == cp.MODULES
    assert "(visits, language, experiments)" in inspect.getsource(cp.check)


def test_older_cards_fold_and_the_page_check_opens_the_fold():
    """NT-518: the section's text budget holds as studies are added, and a folded card is still checked."""
    page = (HUB / "template.html").read_text(encoding="utf-8")
    cp = _load("hub_check_page_fold_under_test", HUB / "check_page.py")
    assert int(re.search(r"const XP_OPEN = (\d+);", page).group(1)) == cp.XP_OPEN
    assert 'class="xold"' in page and all("UNFOLD_JS" in inspect.getsource(f) for f in (cp.check, cp.language))
    assert ".xold > summary" in inspect.getsource(cp.experiments)


def test_the_committed_model_and_page_carry_the_cards():
    model = json.loads((HUB / "data" / "model.json").read_text(encoding="utf-8"))
    assert [e["study"] for e in model["experiments"]] == STUDIES
    html = (HUB / "out" / "hub.html").read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    data = json.loads(m.group(1).replace("<\\/", "</"))
    assert [e["study"] for e in data["model"]["experiments"]] == STUDIES and set(data["figs"]) == set(STUDIES)
