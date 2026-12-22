"""NT-391: the value-share detectors' skip reason names an all-masked epoch.

``value_share_low`` and ``value_share_high`` read the epoch's ``contrib_*`` (the weighted loss terms as they entered the
loss the optimizer minimised, NT-385). When every one is 0, the loss guards replaced every term on every step (an
all-masked epoch, counted in ``masked_*``) or every loss weight is 0. They used to skip with "no contrib_* in the logs",
which reads as a run that does not log the terms. Pinned here: the reason names the epoch, the masked counts and the
steps; a run without ``contrib_*`` keeps its old reason word for word; ``MonitorCore`` records the reason once.
"""
from __future__ import annotations

import pytest

from neural_trade.training.monitor import EPOCH_DETECTORS, MonitorCore, Skip, load_thresholds

TERMS = ("point", "dir", "crps", "nll")
SHARES = ("value_share_low", "value_share_high")


def _row(e: int, *, contrib=None, masked=None, n_steps=40):
    r = {"epoch": e, "loss": 1.0, "val_loss": 1.1, "n_steps": n_steps}
    if contrib is not None:
        r.update({f"contrib_{t}": contrib.get(t, 0.0) for t in TERMS})
    if masked is not None:
        r.update({f"masked_{t}": masked.get(t, 0.0) for t in TERMS})
    return r


def _eval(name, rows):
    return EPOCH_DETECTORS[name].fn(rows, {"core_terms": list(TERMS)}, {})


@pytest.mark.parametrize("name", SHARES)
def test_an_all_masked_epoch_is_named_with_its_counts_and_steps(name):
    rows = [_row(0, contrib={t: 1.0 for t in TERMS}),
            _row(1, contrib={}, masked={"point": 40, "dir": 40, "crps": 40, "nll": 40}, n_steps=40)]
    res = _eval(name, rows)
    assert isinstance(res, Skip)
    assert res == ("every contrib_* is 0 in epoch 2, an all-masked epoch: the weighted loss entered as 0 on every step "
                   "of its 40 steps (loss-term guards fired: crps 40, dir 40, nll 40, point 40)")
    assert "no contrib_* in the logs" not in res


@pytest.mark.parametrize("name", SHARES)
def test_the_masked_counts_are_listed_most_first(name):
    res = _eval(name, [_row(0, contrib={}, masked={"nll": 7, "dir": 40, "point": 0}, n_steps=40)])
    assert isinstance(res, Skip) and "(loss-term guards fired: dir 40, nll 7)" in res and "epoch 1" in res
    assert "point 0" not in res                      # a term no guard replaced is not listed


@pytest.mark.parametrize("name", SHARES)
def test_all_zero_without_a_masked_step_says_so(name):
    for masked in (None, {}):
        res = _eval(name, [_row(0, contrib={}, masked=masked, n_steps=12)])
        assert res == ("every contrib_* is 0 in epoch 1 and no loss-term guard counted a masked step: the weighted "
                       "loss was 0 on every step of its 12 steps (are all the loss weights 0?)")
    row = _row(0, contrib={})
    del row["n_steps"]
    assert _eval(name, [row]).endswith("the weighted loss was 0 on every step (are all the loss weights 0?)")


@pytest.mark.parametrize("name", SHARES)
def test_a_run_without_contrib_keeps_its_reason_word_for_word(name):
    assert _eval(name, [_row(0)]) == Skip("no contrib_* in the logs")
    assert _eval(name, [_row(0, masked={"dir": 40})]) == "no contrib_* in the logs"


#: the core terms' loss weights in an epoch row: ``value_share_low`` judges only the terms whose weight is above 0
WEIGHTS = {"lambda_point": 1.0, "lambda_dir": 1.0, "lambda_crps": 1.0, "lambda_nll_outer": 1.0}


@pytest.mark.parametrize("name", SHARES)
def test_finite_shares_and_a_non_finite_term_are_unchanged(name):
    """The paths NT-385 pinned: finite shares give a value; a non-finite contrib_* gives no shares (None)."""
    res = _eval(name, [{**_row(0, contrib={"point": 1.0, "dir": 1.0, "crps": 1.0, "nll": 1.0}), **WEIGHTS}])
    assert not isinstance(res, Skip) and res[0] == pytest.approx(0.25)
    nan_row = {**_row(0, contrib={"point": float("nan"), "dir": 1.0, "crps": 1.0, "nll": 1.0}), **WEIGHTS}
    assert _eval(name, [nan_row]) is None


def test_monitor_core_records_the_all_masked_reason_once():
    core = MonitorCore(load_thresholds("v2"), {}, mode="soft")
    core.observe_epoch(_row(0, contrib={}, masked={"dir": 40, "point": 40, "crps": 40, "nll": 40}))
    core.observe_epoch(_row(1, contrib={}, masked={"dir": 40, "point": 40, "crps": 40, "nll": 40}))
    skipped = {a.detector: a for a in core.log.alarms if a.severity == "skipped" and a.detector in SHARES}
    assert set(skipped) == set(SHARES)
    for a in skipped.values():
        assert a.epoch == 1 and "an all-masked epoch" in a.detail and "epoch 1" in a.detail
    assert len([a for a in core.log.alarms if a.detector in SHARES]) == 2      # once per detector
