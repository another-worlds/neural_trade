"""NT-138 (2) and (3): a TrainingSession trains once. A second start() raises instead of training again into the same
run, wait() only ever returns (or re-raises) the session's one outcome, and a run directory that already holds a
training record is refused. The trainer is a stub: nothing trains."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("tensorflow")   # the session's Keras callback imports it


@pytest.fixture
def trainer(monkeypatch):
    """A stub ``train_and_evaluate`` that writes metrics.jsonl into the run directory (as the epoch logger does)
    and returns a fresh result per call; ``fail`` makes it raise, ``gate`` makes it wait for an event."""
    import neural_trade.serving.indicator_report as IR
    import neural_trade.training.trainer as TR

    state = SimpleNamespace(calls=0, fail=None, gate=None)

    def fake(*, config, run_context, epochs, extra_callbacks, **kw):
        state.calls += 1
        if state.gate is not None:
            state.gate.wait(30)
        if run_context is not None:
            with open(run_context.run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": 0, "call": state.calls}) + "\n")
        if state.fail is not None:
            raise state.fail
        return SimpleNamespace(weights_epoch=1, call=state.calls)

    monkeypatch.setattr(TR, "train_and_evaluate", fake)
    monkeypatch.setattr(IR, "write_indicator_report", lambda *a, **k: None)
    return state


def _session(tmp_path, name="run"):
    from neural_trade.core.config import Config
    from neural_trade.notebook import TrainingSession

    d = tmp_path / name
    d.mkdir()
    cfg = Config(EPOCHS=1)
    return TrainingSession(cfg, run_context=SimpleNamespace(run_dir=d, config=cfg.copy()), epochs=1), d


def test_a_second_start_on_a_finished_session_raises_and_wait_keeps_the_one_result(tmp_path, trainer):
    s, d = _session(tmp_path)
    first = s.start().wait(30)
    assert first.call == 1 and s.status == "finished"
    with pytest.raises(RuntimeError, match=r"has already trained \(status: finished\).*new TrainingSession on a new "
                                           r"run context \(RunContext.create\)"):
        s.start()
    assert trainer.calls == 1, "the second start trained again"
    assert s.wait(30) is first
    assert len((d / "metrics.jsonl").read_text().splitlines()) == 1


def test_a_second_start_while_training_raises(tmp_path, trainer):
    trainer.gate = threading.Event()
    s, _ = _session(tmp_path)
    s.start()
    try:
        with pytest.raises(RuntimeError, match="is already training"):
            s.start()
    finally:
        trainer.gate.set()
    assert s.wait(30).call == 1 and trainer.calls == 1


def test_after_a_failed_training_a_second_start_raises_and_wait_re_raises_the_first_error(tmp_path, trainer):
    trainer.fail = ValueError("the first training broke")
    s, _ = _session(tmp_path)
    s.start()
    with pytest.raises(ValueError, match="the first training broke"):
        s.wait(30)
    assert s.status.startswith("failed")
    trainer.fail = None                        # a second training would now succeed: it must not run
    with pytest.raises(RuntimeError, match="has already trained"):
        s.start()
    with pytest.raises(ValueError, match="the first training broke"):
        s.wait(30)                              # never None, never a later result
    assert trainer.calls == 1


def test_after_a_stopped_training_a_second_start_raises_and_wait_keeps_its_result(tmp_path, trainer):
    trainer.gate = threading.Event()
    s, _ = _session(tmp_path)
    s.start()
    s.stop()
    trainer.gate.set()
    res = s.wait(30)
    assert res.call == 1 and s.stopped_by_user
    with pytest.raises(RuntimeError, match="has already trained"):
        s.start()
    assert s.wait(30) is res and trainer.calls == 1


def test_a_run_directory_that_already_has_metrics_is_refused(tmp_path, trainer):
    s, d = _session(tmp_path)
    s.start().wait(30)
    again, _ = _session(tmp_path, name="other")
    again.run_context = s.run_context         # a new session on the used run context
    with pytest.raises(RuntimeError, match=r"already holds a training record \(metrics.jsonl\).*new run context"):
        again.start()
    assert trainer.calls == 1 and again._thread is None
    assert len((d / "metrics.jsonl").read_text().splitlines()) == 1


def test_a_fresh_run_context_trains(tmp_path, trainer):
    s, _ = _session(tmp_path)
    s.start().wait(30)
    fresh, d2 = _session(tmp_path, name="fresh")
    assert fresh.start().wait(30).call == 2 and (d2 / "metrics.jsonl").exists()


def test_a_session_without_a_run_context_still_trains_once(tmp_path, trainer):
    from neural_trade.core.config import Config
    from neural_trade.notebook import TrainingSession

    s = TrainingSession(Config(EPOCHS=1), epochs=1)
    assert s.start().wait(30).call == 1
    with pytest.raises(RuntimeError, match="has already trained"):
        s.start()


def test_wait_before_start_raises_instead_of_blocking(tmp_path, trainer):
    s, _ = _session(tmp_path)
    with pytest.raises(RuntimeError, match=r"not been started: call start\(\) first"):
        s.wait()
