"""NT-502: the indicator figures mark the epoch whose weights the run serves.

EarlyStopping restores the best epoch's weights before the last epoch is logged, so the last row of metrics.jsonl repeats
that epoch's periods. The figures took the last matching row and called the stopping epoch the served one (run
20261202T122410Z-55554c6f: epoch 16 instead of 10)."""
import numpy as np
import pandas as pd
import pytest

from neural_trade.visualization.indicator_evolution import served_epoch

COLS = ["period/rsi_0", "period/ma_period_0"]


def _history(n=16, step=0.01):
    """Periods that drift by one ``step`` (relative) per epoch."""
    k = np.arange(n)
    return pd.DataFrame({COLS[0]: 14.0 * (1 + step * k), COLS[1]: 20.0 * (1 - step * k)})


def _applied(row):
    app = pd.DataFrame()
    app.attrs["base"] = {c: float(row[c]) for c in COLS}
    return app


@pytest.mark.parametrize("step", [1e-2, 1e-4])     # 1e-4: the neighbouring epochs also lie within the 1e-3 tolerance
def test_the_served_epoch_is_the_restored_one_not_the_row_logged_after_the_restore(step):
    df = _history(step=step)
    df.loc[15] = df.loc[9]                          # the stopping epoch logs the restored weights of epoch 10
    assert served_epoch(df, COLS, np.arange(1, 17), _applied(df.loc[9])) == 10.0


def test_a_run_that_was_not_stopped_early_keeps_its_own_epoch():
    df = _history()
    assert served_epoch(df, COLS, np.arange(1, 17), _applied(df.loc[15])) == 16.0


def test_no_epoch_is_named_when_none_matches_or_nothing_is_logged():
    df = _history()
    assert served_epoch(df, COLS, np.arange(1, 17), _applied(df.loc[3] * 1.004)) is None
    df[COLS] = np.nan
    assert served_epoch(df, COLS, np.arange(1, 17), _applied(_history().loc[3])) is None
    assert served_epoch(df.iloc[:0], COLS, np.arange(0), _applied(_history().loc[3])) is None
    assert served_epoch(_history(), COLS, np.arange(1, 17), None) is None
