"""The stability harness's verdicts as cells finish, a stopped launch, a failure the re-run did not reproduce and
repeated cells (NT-208, NT-206, NT-207 (5)). The engine runs for real with tests/test_stability_harness.py's fake
trainer, which writes the telemetry a real run writes."""
from __future__ import annotations

import json
import logging

import pytest

from neural_trade.experiments import stability as st

from .test_stability_harness import HarnessFake


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("partial_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def _partial(res_or_dir):
    d = getattr(res_or_dir, "out_dir", res_or_dir)
    return json.loads((d / st.PARTIAL_FILE).read_text(encoding="utf-8"))


def _launch_dir(store):
    (d,) = [p for p in (store / "stability").iterdir() if p.is_dir()]
    return d


class Stop(HarnessFake):
    """HarnessFake that records the partial file as each cell starts and is killed (KeyboardInterrupt, as a timeout or
    Ctrl-C reaches the runner) at its ``kill_at``-th call."""

    def __init__(self, behaviour=None, kill_at=None, store=None):
        super().__init__(behaviour)
        self.kill_at, self.store, self.seen = kill_at, store, []

    def __call__(self, ctx, *, calibrate, save_artifacts):
        if self.store is not None and (self.store / "stability").is_dir():
            doc = _partial(_launch_dir(self.store))
            self.seen.append((len(doc["verdicts"]), doc["complete"], doc["phase"]))
        if self.kill_at is not None and len(self.calls) + 1 == self.kill_at:
            self.calls.append("killed")
            raise KeyboardInterrupt
        return super().__call__(ctx, calibrate=calibrate, save_artifacts=save_artifacts)


# ------------------------------------------------------------------ NT-206: a failure the re-run did not reproduce
def test_a_passing_probe_rerun_blames_no_term_and_says_the_failure_was_not_reproduced(tmp_path, bars_csv):
    res = st.run_harness(profile="tiny", csv=bars_csv, store=tmp_path / "runs", seeds=[0], case_ids=["control"],
                         trainer=HarnessFake({"control": "probe_fixes"}), probe="failed")
    (v,), (rr,) = res.verdicts, res.reruns
    assert rr.passed and not v.passed                        # the re-run passes, the first run's FAIL still counts
    assert v.blamed is None and v.blame_source == ""
    assert v.blame_reason.startswith(st.NOT_REPRODUCED) and rr.run_id in v.blame_reason
    doc = json.loads((res.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    (dv,) = doc["verdicts"]
    assert dv["blamed"] is None and dv["blame_reason"].startswith("failure not reproduced on the re-run; no blame")
    files = {json.loads(p.read_text(encoding="utf-8"))["run_id"]: json.loads(p.read_text(encoding="utf-8"))
             for p in (tmp_path / "runs").rglob(st.VERDICT_FILE)}
    assert files[v.run_id]["blamed"] is None                          # the first run's own verdict file too
    text = res.report.read_text(encoding="utf-8")
    assert "failure not reproduced on the re-run; no blame" in text
    assert st.PROBE_SOURCE not in text.split("## Failures")[1].split("##")[0]     # no probe-sample blame is shown
    assert st.Verdict.from_dict(dv).blamed is None                                 # survives a reload (a retry)


def test_a_rerun_that_also_fails_still_blames_its_probe_sample(tmp_path, bars_csv):
    res = st.run_harness(profile="tiny", csv=bars_csv, store=tmp_path / "runs", seeds=[0], case_ids=["control"],
                         trainer=HarnessFake({"control": "bigloss"}), probe="failed")
    (v,), (rr,) = res.verdicts, res.reruns
    assert not rr.passed and v.blamed == ["crps"] and v.blame_source == st.PROBE_SOURCE
    doc = json.loads((res.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert doc["verdicts"][0]["blamed"] == ["crps"]


# ------------------------------------------------------------------ NT-208: verdicts as cells finish
def test_the_partial_file_holds_the_verdicts_so_far_before_each_cell_and_all_of_them_at_the_end(tmp_path, bars_csv):
    store = tmp_path / "runs"
    fake = Stop(store=store)
    res = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0, 1, 2], case_ids=["control"], trainer=fake)
    assert fake.seen == [(0, False, "primary"), (1, False, "primary"), (2, False, "primary")]
    doc = _partial(res)
    assert doc["complete"] is True and doc["phase"] == "done"
    final = json.loads((res.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert sorted(v["run_id"] for v in doc["verdicts"]) == sorted(v["run_id"] for v in final["verdicts"])
    assert doc["harness_id"] == res.harness_id and doc["thresholds_sha256"] == res.thresholds_sha256


def test_every_file_the_harness_writes_goes_through_the_atomic_writer(tmp_path, bars_csv, monkeypatch):
    import neural_trade.utils.atomic as atomic

    written, real = [], atomic.atomic_write_text

    def spy(path, text, **kw):
        written.append(str(path).replace("\\", "/").rsplit("/", 1)[-1])
        return real(path, text, **kw)

    monkeypatch.setattr(atomic, "atomic_write_text", spy)
    st.run_harness(profile="tiny", csv=bars_csv, store=tmp_path / "runs", seeds=[0], case_ids=["control"],
                   trainer=HarnessFake({"control": "bigloss"}), probe="failed")
    for name in ("scenario.json", st.PARTIAL_FILE, st.VERDICT_FILE, "failing_regions.json", "verdicts.json",
                 "REPORT.md"):
        assert name in written, name
    assert not list((tmp_path / "runs").rglob("*.tmp"))


def test_a_launch_killed_mid_way_keeps_its_verdicts_is_reported_from_them_and_its_retry_runs_only_the_rest(
        tmp_path, bars_csv):
    # the engine trains a fold's arms in ABBA order (NT-324): seed 0 control, vol; seed 1 vol, control
    store = tmp_path / "runs"
    fake = Stop({"vol_x0.1": "bigloss"}, kill_at=4, store=store)
    with pytest.raises(KeyboardInterrupt):
        st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0, 1], case_ids=["control", "vol_x0.1"],
                       trainer=fake, probe="off")
    d = _launch_dir(store)
    assert not (d / "verdicts.json").is_file() and not (d / "REPORT.md").is_file()
    doc = _partial(d)
    assert doc["complete"] is False and len(doc["verdicts"]) == 3        # the three cells that finished
    res = st.report_partial(store=store)                                 # `latest`: this launch
    assert res.harness_id == d.name and res.partial_note
    not_run = [v for v in res.verdicts if v.run_id.startswith(st.NOT_RUN_PREFIX)]
    assert [(v.case, v.seed) for v in not_run] == [("control", 1)] and all(v.non_verdict for v in not_run)
    assert res.case_status == {"control": "PASS", "vol_x0.1": "FAIL"} and res.exit_code == 1
    (failed,) = [v for v in res.verdicts if not v.passed and not v.non_verdict]
    assert "probe off" in failed.blame_reason
    text = res.report.read_text(encoding="utf-8")
    assert "a stopped launch" in text and f"--retry-non-verdict {d.name}" in text
    assert json.loads((d / "verdicts.json").read_text(encoding="utf-8"))["reported_from_partial"]
    with pytest.raises(ValueError, match="finished"):
        st.report_partial(store=store, harness_id=d.name)
    again = HarnessFake()
    retry = st.run_harness(store=store, retry_non_verdict_of=d.name, trainer=again)
    assert len(again.calls) == 1 and again.calls[0].startswith("control") and again.calls[0].endswith("s1")
    assert {(v.case, v.seed) for v in retry.verdicts} == {("control", 0), ("control", 1), ("vol_x0.1", 0),
                                                           ("vol_x0.1", 1)}
    assert not any(v.non_verdict for v in retry.verdicts)
    assert any(v.run_id.startswith(st.NOT_RUN_PREFIX) for v in retry.superseded)


def test_a_launch_killed_in_its_probe_reruns_is_reported_with_every_primary_verdict_and_no_blame(tmp_path, bars_csv):
    store = tmp_path / "runs"
    fake = Stop({"control": "bigloss"}, kill_at=2, store=store)          # the 2nd call is the probe re-run
    with pytest.raises(KeyboardInterrupt):
        st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0], case_ids=["control"], trainer=fake,
                       probe="failed")
    assert fake.seen[-1] == (1, False, "probe re-runs")
    res = st.report_partial(store=store, harness_id=_launch_dir(store).name)
    (v,) = res.verdicts
    assert not v.passed and not v.non_verdict and v.blamed == []
    assert "stopped before this cell's probe re-run" in v.blame_reason and res.case_status == {"control": "FAIL"}


def test_report_only_on_the_command_line_and_a_retry_of_an_unreported_launch_says_what_to_do(tmp_path, bars_csv,
                                                                                            monkeypatch, capsys):
    from neural_trade.cli import main

    store = tmp_path / "runs"
    with pytest.raises(KeyboardInterrupt):
        st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0, 1], case_ids=["control"],
                       trainer=Stop(kill_at=2))
    d = _launch_dir(store)
    with pytest.raises(ValueError, match="--report-only"):
        st.run_harness(store=store, retry_non_verdict_of=d.name, trainer=HarnessFake())
    capsys.readouterr()
    assert main(["stability", "--store", str(store), "--report-only"]) == 2      # one cell never finished
    out = json.loads(capsys.readouterr().out)
    assert out["harness_id"] == d.name and out["non_verdict_cells"] == 1 and out["reported_from_partial"]
    assert main(["stability", "--store", str(store), "--report-only", d.name]) == 64      # already reported
    assert main(["stability", "--store", str(store), "--report-only", "--cases", "control"]) == 64


# ------------------------------------------------------------------ NT-207 (5): a repeated (case, seed)
def test_a_second_launch_of_a_judged_case_and_seed_warns_and_lists_the_earlier_verdict(tmp_path, bars_csv, caplog):
    store = tmp_path / "runs"
    first = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0], case_ids=["control"],
                           trainer=HarnessFake({"control": "bigloss"}))
    assert first.repeats == {}
    st.logger.addHandler(caplog.handler)            # the package logger may not propagate to the root logger
    try:
        with caplog.at_level(logging.WARNING, logger="neural_trade.experiments.stability"):
            second = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0, 1], case_ids=["control"],
                                    trainer=HarnessFake())
    finally:
        st.logger.removeHandler(caplog.handler)
    assert "already hold a verdict" in caplog.text
    (earlier,) = second.repeats["control:s0"]
    assert set(second.repeats) == {"control:s0"}                       # seed 1 is new
    assert earlier == {"launch": first.harness_id, "run_id": first.verdicts[0].run_id, "passed": False,
                       "thresholds_sha256": first.thresholds_sha256}
    doc = json.loads((second.out_dir / "verdicts.json").read_text(encoding="utf-8"))
    assert doc["repeats"] == second.repeats
    text = second.report.read_text(encoding="utf-8")
    assert "Cells judged in an earlier launch" in text and first.harness_id in text and "| control:s0 |" in text
    # another dataset spec or profile is another setup: no repeat
    other = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0], case_ids=["control"],
                           trainer=HarnessFake(), dataset={"SYMBOL": "ETH/USDT"})
    assert other.repeats == {}


def test_a_cell_that_was_not_a_verdict_is_no_repeat_and_its_retry_is_none_either(tmp_path, bars_csv):
    store = tmp_path / "runs"
    crashed = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0], case_ids=["control"],
                             trainer=HarnessFake({"control": "oom"}))
    retry = st.run_harness(store=store, retry_non_verdict_of=crashed.harness_id, trainer=HarnessFake())
    assert retry.repeats == {}
    again = st.run_harness(profile="tiny", csv=bars_csv, store=store, seeds=[0], case_ids=["control"],
                           trainer=HarnessFake())
    assert [e["launch"] for e in again.repeats["control:s0"]] == [retry.harness_id]     # the retry's verdict counts
