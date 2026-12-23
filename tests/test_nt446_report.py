"""NT-446: the report's ranked-metric noise test (the delete-a-chunk jackknife), the names a stored report keeps,
and the cells no test could resolve.

The ranked metrics (MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman) were tested by a paired
moving-block bootstrap of 80 bars on a normal reference until NT-446; under persistent volatility it rejected a true
null of the var / err^2 Spearman in about 0.11 of real blocks (QA of NT-127; runs/impl_logs/nt-446/). Since NT-446
they use NT-127's chunks: each chunk left out in turn, the margin over its jackknife standard error as a t on
chunks - 1 degrees of freedom. ECE gets none: the jackknife cannot test a sum of absolute values.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from neural_trade.core.config import Config
from neural_trade.evaluation.baselines import BaselineSet
from neural_trade.evaluation.frame import HORIZONS, PredictionFrame
from neural_trade.evaluation.report import (BOOT_Z_MBB_RULE, NOISE_TESTS, NOT_RESOLVED_CELL, EvalReport, evaluate,
                                            margin_z, noise_suffix)
from neural_trade.metrics.direction_labels import direction_labels_np
from neural_trade.metrics.statistics import auc_score, chunk_labels, t_to_normal_z

SCALE, LC = 250.0, 110_000.0


def _frame(n, seed, signal=0.5):
    """As tests/test_eval_metrics.py: y = a + e, the model predicts a with the honest residual sigma."""
    rng = np.random.default_rng(seed)
    sig = rng.uniform(100, 300, (n, 3))
    a = rng.normal(0, 1, (n, 3)) * sig * signal
    resid_sd = sig * math.sqrt(1 - signal ** 2)
    y = a + rng.normal(0, 1, (n, 3)) * resid_sd
    prob = 1 / (1 + np.exp(-a / 60.0))
    close = LC + np.cumsum(rng.normal(0, 100, n + 60))
    X = np.stack([close[i:i + 60] for i in range(n)])
    return PredictionFrame(y, X[:, -1], {h: a[:, i] for i, h in enumerate(HORIZONS)},
                           {h: prob[:, i] for i, h in enumerate(HORIZONS)},
                           {h: (resid_sd[:, i] / SCALE) ** 2 for i, h in enumerate(HORIZONS)}, SCALE, 0.0,
                           (10, 15, 20), "test", X_raw=X)


@pytest.fixture(scope="module")
def scored():
    """A 6,000-bar test block (8 chunks of 750 bars) scored against baselines fit on another block."""
    train, test = _frame(6000, 41), _frame(6000, 42)
    base = BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0)
    return test, base, evaluate(test, Config(), baselines=base)


def test_ranked_metrics_use_the_delete_a_chunk_jackknife_recomputed_independently(scored):
    test, base, rep = scored
    assert rep.meta["boot_chunks"] == 8 and "boot_block" not in rep.meta
    assert rep.meta["noise_tests"]["boot_z"] == NOISE_TESTS["boot_z"]
    assert rep.meta["noise_tests"]["boot_z"].startswith("paired delete-a-chunk jackknife")
    chunk = chunk_labels(len(test), 8)
    labels = direction_labels_np(test.y, test.last_close, 5.0)
    logreg = base.predict(test)["logreg_lags"]
    for i, h in enumerate(HORIZONS):
        lab, mask = labels[h]
        # AUC: the model's and the baseline's AUC with each chunk left out, by sklearn, then the jackknife by hand
        diffs = []
        for k in range(8):
            keep = mask & (chunk != k)
            diffs.append(auc_score(lab[keep], test.prob(h)[keep]) - auc_score(lab[keep], logreg.prob(h)[keep]))
        diffs = np.array(diffs)
        se = math.sqrt(7 / 8 * ((diffs - diffs.mean()) ** 2).sum())
        mg = rep.baseline_margins["logreg_lags"]["direction/auc"][h]
        assert mg["boot_se"] == pytest.approx(se, rel=1e-9), h
        assert mg["boot_df"] == 7
        assert mg["boot_z"] == pytest.approx(t_to_normal_z(mg["margin"] / se, 7), rel=1e-9)
        # corr of the price delta, by numpy
        d = []
        for k in range(8):
            keep = chunk != k
            y = test.y[keep, i]
            d.append(np.corrcoef(y, test.delta[h][keep])[0, 1] - np.corrcoef(y, logreg.delta[h][keep])[0, 1])
        d = np.array(d)
        mg = rep.baseline_margins["logreg_lags"]["delta/corr"][h]
        assert mg["boot_se"] == pytest.approx(math.sqrt(7 / 8 * ((d - d.mean()) ** 2).sum()), rel=1e-7), h
    # the t on 7 df is wider than a normal: the stored z is closer to 0 than margin / se
    mg = rep.baseline_margins["logreg_lags"]["direction/auc"]["h1"]
    assert 0 < mg["boot_z"] < mg["margin"] / mg["boot_se"]


def test_a_new_report_names_the_chunk_rule_and_a_stored_old_one_keeps_its_bootstrap(scored):
    """NT-446 (3): a report keeps the name of the rule it was scored with, through its JSON."""
    from neural_trade.visualization.analytics_tables import baseline_table

    _, _, rep = scored
    new = EvalReport.from_json(rep.to_json())
    md = new.to_markdown()
    assert "\"chunk z\" (MCC, AUC" in md and "paired delete-a-chunk jackknife" in md
    assert "(chunk z " in md and "(boot z " not in md
    cap = baseline_table(new.to_dict()).attrs["caption"]
    assert "chunk: paired delete-a-chunk jackknife" in cap and "(8 chunks in this report)" in cap

    # the same report as the bootstrap rule stored it before NT-446: its words, its block, no boot_df
    old = json.loads(rep.to_json())
    old["meta"]["noise_tests"]["boot_z"] = BOOT_Z_MBB_RULE
    old["meta"].pop("boot_chunks")
    old["meta"]["boot_block"] = 80
    for per_key in old["baseline_margins"].values():
        for per_h in per_key.values():
            for mg in per_h.values():
                mg.pop("boot_df", None)
    old_rep = EvalReport.from_json(json.dumps(old))
    md = old_rep.to_markdown()
    assert "\"boot z\" (MCC, AUC" in md and "paired moving-block bootstrap" in md
    assert "(boot z " in md and "(chunk z " not in md and "jackknife" not in md
    cap = baseline_table(old).attrs["caption"]
    assert "boot: paired moving-block bootstrap" in cap and "(80-bar blocks in this report)" in cap
    assert margin_z(old["baseline_margins"]["logreg_lags"]["direction/auc"]["h1"])[1] == "boot"
    assert margin_z(rep.baseline_margins["logreg_lags"]["direction/auc"]["h1"])[1] == "chunk"


def test_a_cell_no_test_could_resolve_does_not_read_like_an_established_win():
    """NT-446 (6): on a block under 2 x 720 bars no cell gets a z; a "beats" there says "not resolved"."""
    from neural_trade.visualization.analytics_tables import baseline_table

    train, test = _frame(6000, 43), _frame(1200, 44)
    rep = evaluate(test, Config(), baselines=BaselineSet.fit(train.X_raw, train.y, train.last_close, 5.0))
    assert rep.meta["boot_chunks"] == 0
    zs = [mg.get(k) for per_key in rep.baseline_margins.values() for per_h in per_key.values()
          for mg in per_h.values() for k in ("dm_z", "boot_z")]
    assert all(z is None for z in zs)
    md = rep.to_markdown()
    cells = [c.strip() for line in md.splitlines() if line.startswith("| zero_delta |") for c in line.split("|")[3:-1]]
    beats = [c for c in cells if ": beats" in c]
    assert beats and all(c.endswith("beats" + NOT_RESOLVED_CELL) for c in beats)
    assert "\"not resolved\": no noise test could be run on this cell" in md
    table = baseline_table(rep.to_dict())
    verdicts = table.xs("verdict", axis=1, level=1).to_numpy().ravel()
    assert {v for v in verdicts if v.startswith("beats")} == {"beats (not resolved: no noise test)"}
    assert "(no chunks: the block is too short)" in table.attrs["caption"]
    # a report scored before any noise test existed has no "not resolved": it never claimed a test
    legacy = json.loads(rep.to_json())
    legacy["meta"].pop("noise_tests")
    md = EvalReport.from_json(json.dumps(legacy)).to_markdown()
    assert "not resolved (no noise test" not in md
    assert noise_suffix(None, "") == "" and noise_suffix(None, "", untested=NOT_RESOLVED_CELL) == NOT_RESOLVED_CELL
    assert noise_suffix(0.5, "chunk") == ", noise (chunk z +0.50)"


def test_ece_gets_no_jackknife_z_and_its_cells_read_not_resolved(scored):
    """NT-446: ECE is a sum of absolute bin deviations, which the delete-a-chunk jackknife cannot test: where the model
    and a baseline sit on the same side of every bin's up-rate the margin does not move when a chunk is left out, and
    the jackknife se is 0 (z +10.8 against +0.8 under the bootstrap on a stored run; rescore_boot_latest.md)."""
    _, _, rep = scored
    assert "none for ECE" in rep.meta["noise_tests"]["boot_z"]
    seen = 0
    for name, per_key in rep.baseline_margins.items():
        for h, mg in (per_key.get("direction/ece_pos") or {}).items():
            assert mg["boot_z"] is None and "boot_se" not in mg, (name, h)
            seen += 1
        for h, mg in (per_key.get("direction/auc") or {}).items():
            assert mg["boot_z"] is not None, (name, h)            # the smooth metrics keep their z
    assert seen >= 2 * len(HORIZONS)
    row = next(ln for ln in rep.to_markdown().splitlines() if ln.startswith("| class_prior | direction/ece_pos |"))
    assert row.count("not resolved (no noise test)") == len(HORIZONS) and "chunk z" not in row
