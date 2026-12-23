"""The direction formula of length_s1 in one file that needs numpy and pandas only.

    A, B = inputs(open_, high, low, close, volume, minute)      # 29 signed inputs and 14 of the state, every minute, from that minute and the past
    f = Formula(scale)                                          # scale.json: spreads of the inputs in the first year of history (2017-01 to 2018-02)
    f.learn(A[rows], B[rows], sign, minute[rows], now)          # answers known before `now`; call it again whenever new minutes have come
    f.score(A[t], B[t])                                         # above zero: up. Half of it is roughly P(up) - 0.5; `up` gives the calibrated probability

``minute`` counts minutes since 1970 in UTC. The answer of minute t is the sign of close[t + 16] / close[t + 1] - 1, the move that starts one minute after the call, and only moves beyond 5 bps
are learned from. A minute's weight halves every 365 days. Nothing here looks ahead: an input of minute t reads bars up to t, and the caller passes only answers that are known.
"""
import numpy as np
import pandas as pd

DAY, HORIZONS, MOVE, WAIT, REACH = 1440, (10, 15, 20), 5e-4, 1, 15
RSI, BACK = (7, 14, 30, 60, 120, 240, 720), (1, 2, 5, 10, 15, 30, 60, 120, 240, 480, 1440)
SIGNED = [f"rsi{n}" for n in RSI] + [f"change{k}" for k in BACK] + ["stochastic", "cci", "bollinger", "donchian", "ema", "sma_cross", "macd", "dmi", "mfi", "flow", "vwap"]
STATE = ["size10", "size30", "size60", "size240", "size_day", "volume10", "volume60", "volume_day", "straight30", "straight60", "straight240", "hour_sin", "hour_cos", "weekend"]


def _mean(x, n):
    return pd.Series(x).rolling(n, min_periods=1).mean().to_numpy()


def _ema(x, alpha):
    return pd.Series(x).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def _rsi(change, n):
    """Wilder's RSI on a scale from -1 to 1; the averages start as the plain mean of the first n changes, and before that the RSI is 0."""
    up, down = np.maximum(change, 0.0), np.maximum(-change, 0.0)
    g, s = (np.concatenate([np.zeros(n), _ema(np.concatenate([[x[1:n + 1].mean()], x[n + 1:]]), 1 / n)]) for x in (up, down))
    total = g + s
    return np.divide(g - s, total, out=np.zeros_like(total), where=total > 0)


def inputs(open_, high, low, close, volume, minute):
    """(n x 29, n x 14). The signed ones change their sign when the market is turned over, the state does not."""
    c, v = np.asarray(close, float), np.asarray(volume, float)
    high, low, minute = np.asarray(high, float), np.asarray(low, float), np.asarray(minute)
    change, lc = np.diff(c, prepend=c[0]), np.log(c)
    r, eps = np.diff(lc, prepend=lc[0]), 1e-12
    since = lambda k: lc - np.concatenate([np.full(k, lc[0]), lc[:-k]])  # noqa: E731
    size = {n: np.sqrt(np.maximum(_mean(r * r, n), 0.0) + 1e-14) for n in (10, 30, 60, 240, DAY, 10 * DAY)}
    vol = {n: _mean(v, n) + eps for n in (10, 60, DAY, 10 * DAY)}
    day, tp = size[DAY], (high + low + c) / 3
    H, S = pd.Series(high), pd.Series(low)
    place = lambda n: (c - S.rolling(n, min_periods=1).min().to_numpy()) / np.maximum((H.rolling(n, min_periods=1).max() - S.rolling(n, min_periods=1).min()).to_numpy(), 1e-9) - .5  # noqa: E731
    m20 = _mean(tp, 20)
    spread = np.mean([np.abs(np.concatenate([np.full(k, tp[0]), tp[:len(tp) - k]]) - m20) for k in range(20)], 0)
    up, down = np.maximum(np.diff(high, prepend=high[0]), 0.0), np.maximum(-np.diff(low, prepend=low[0]), 0.0)
    plus, minus = _ema(np.where(up > down, up, 0.0), 1 / 14), _ema(np.where(down > up, down, 0.0), 1 / 14)
    step = np.diff(tp, prepend=tp[0])
    fp, fm = _mean(np.where(step > 0, tp * v, 0.0), 14), _mean(np.where(step < 0, tp * v, 0.0), 14)
    macd = _ema(c, 2 / 13) - _ema(c, 2 / 27)
    x = {f"rsi{n}": _rsi(change, n) for n in RSI}
    x.update({f"change{k}": since(k) / (day * np.sqrt(k)) for k in BACK})
    x.update(stochastic=place(14), cci=(tp - m20) / (0.015 * spread + 1e-9) / 100, bollinger=(c - _mean(c, 20)) / (pd.Series(c).rolling(20, min_periods=2).std(ddof=0).fillna(0.0).to_numpy() + 1e-9),
             donchian=place(20), ema=(c / _ema(c, 2 / 21) - 1) / day, sma_cross=(_mean(c, 9) / _mean(c, 30) - 1) / day, macd=(macd - _ema(macd, 2 / 10)) / c / day,
             dmi=(plus - minus) / (plus + minus + eps), mfi=(fp - fm) / (fp + fm + eps), flow=_mean(np.sign(change) * v, 20) / (_mean(v, 20) + 1e-9),
             vwap=(c / ((_mean(tp * v, 60) + 1e-9 * tp) / (_mean(v, 60) + 1e-9)) - 1) / day)
    s = {f"size{n}": np.log(size[n] / day) for n in (10, 30, 60, 240)}
    s.update(size_day=np.log(day / size[10 * DAY]), volume10=np.log(vol[10] / vol[DAY]), volume60=np.log(vol[60] / vol[DAY]), volume_day=np.log(vol[DAY] / vol[10 * DAY]))
    s.update({f"straight{k}": np.abs(since(k)) / (k * _mean(np.abs(r), k) + eps) for k in (30, 60, 240)})
    turn = 2 * np.pi * (minute % DAY) / DAY
    s.update(hour_sin=np.sin(turn), hour_cos=np.cos(turn), weekend=((minute // DAY + 3) % 7 >= 5).astype(float))
    return np.column_stack([np.clip(x[k], -30, 30).astype(np.float32) for k in SIGNED]), np.column_stack([np.clip(s[k], -12, 12).astype(np.float32) for k in STATE])


def scale_of(A, B):
    """The numbers of scale.json: spread of the signed inputs, mean and spread of the state."""
    return dict(signed=(A.std(0) + 1e-9).tolist(), mean=B.mean(0).tolist(), state=(B.std(0) + 1e-9).tolist())


def answer(close, t, horizon=REACH, wait=WAIT):
    """The relative move over ``horizon`` minutes, starting ``wait`` minutes after minute t."""
    return close[t + wait + horizon] / close[t + wait] - 1


class Formula:
    """Ridge on the sign of the move over the signed inputs and their products with the state, 435 columns, no constant; a minute's weight halves every ``half`` days."""

    def __init__(self, scale, half=365.0, penalty=1.0):
        self.signed, self.mean, self.state = (np.asarray(scale[k], float) for k in ("signed", "mean", "state"))
        self.half, self.penalty, self.now, n = half, penalty, None, len(SIGNED) * (1 + len(STATE))
        self.XX, self.Xy, self.weight, self.slope = np.zeros((n, n)), np.zeros(n), 0.0, None

    def columns(self, A, B):
        A, B = np.clip(np.asarray(A, float) / self.signed, -5, 5), np.clip((np.asarray(B, float) - self.mean) / self.state, -3, 3)
        return (A[:, None, :] * np.concatenate([np.ones((len(B), 1)), B], 1)[:, :, None]).reshape(len(A), -1)

    def learn(self, A, B, sign, minute, now, chunk=20000):
        """Fade what is known to ``now`` and add rows whose answers are known by then."""
        assert len(minute) == 0 or minute.max() + WAIT + REACH <= now, "an answer that is not known yet"
        if self.now is not None:
            k = .5 ** ((now - self.now) / DAY / self.half)
            self.XX, self.Xy, self.weight = k * self.XX, k * self.Xy, k * self.weight
        self.now = now
        for i in range(0, len(minute), chunk):
            X, w = self.columns(A[i:i + chunk], B[i:i + chunk]), .5 ** ((now - minute[i:i + chunk]) / DAY / self.half)
            self.XX, self.Xy, self.weight = self.XX + (X * w[:, None]).T @ X, self.Xy + X.T @ (w * sign[i:i + chunk]), self.weight + w.sum()
        self.w = np.linalg.solve(self.XX / self.weight + self.penalty * np.eye(len(self.Xy)), self.Xy / self.weight)

    def score(self, A, B):
        return self.columns(A, B) @ self.w

    def calibrate(self, scores, moves):
        """One slope per horizon from scores that were made before their answers were known: P(up) = 1 / (1 + exp(-slope * score)). ``moves``: n x 3, the relative moves of the horizons."""
        self.slope = np.array([slope(scores[k], moves[k, j] > 0) for j in range(moves.shape[1]) for k in [np.abs(moves[:, j]) > MOVE]])

    def up(self, A, B):
        """P(up) for each horizon, given that the price moves by more than 5 bps."""
        return 1 / (1 + np.exp(-self.score(A, B)[:, None] * self.slope))


def slope(z, up, steps=25):
    """Logistic regression with one number and no constant (Newton)."""
    a = 1.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-a * z))
        d = np.sum(z * (up - p)) / np.sum(z * z * p * (1 - p))
        a += np.clip(d, -2, 2)
        if abs(d) < 1e-10:
            break
    return float(a)
