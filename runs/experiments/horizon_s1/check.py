"""Checks of run.py before any result is read: no look at the future, the units, the rule with costs on an example made by hand."""
import importlib.util
from pathlib import Path

s = importlib.util.spec_from_file_location("horizon", Path(__file__).resolve().parent / "run.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
np = m.np
_, _, p = m.R.ME.setup()
q = {k: v[:260000].astype(float).copy() for k, v in p.items() if k.startswith("bit_")}
b = m.market(q, "bit")
F = m.Fit(b, np.arange(m.WARM, 150000, 50))
t = np.arange(160000, 200000, 5)
one = F.bps(b, t)
for k in q:
    q[k][200000:] *= 3.0 if "volume" in k else 1.7
two = F.bps(m.market(q, "bit"), t)
print("forecasts before minute 200000 when every price after it changes: largest difference", float(np.abs(one - two).max()))
Y, (M, S) = m.answers(b, t), m.moves(b, t)
print("answers against moves, largest difference in bps:", float(np.abs(1e4 * np.expm1(Y * b["u"][t][:, None] * np.sqrt(m.HS)) - M).max()))
c = np.exp(b["lc"])
print("a move by hand:", M[7, 4], 1e4 * (c[t[7] + 241] / c[t[7] + 1] - 1), "a step by hand:", S[7], 1e4 * (c[t[7] + 6] / c[t[7] + 1] - 1))
up, down = np.array([5, 25, 3, -1, 0, 30, 10, 1, 22.0]), np.array([5, 0, 19, 21, 0, 0, 25, -2, 23.0])
print("follow, with short sales:", m.follow(up, down, 10.0, True).tolist(), "by hand [0, 1, 1, -1, 0, 1, -1, 0, -1]")
print("follow, coins or cash:   ", m.follow(up, down, 10.0, False).tolist(), "by hand [0, 1, 1, 0, 0, 1, 0, 0, 0]")
say = np.column_stack([up, -down])
net, pos, turn = m.account(np.where(say == say.max(1, keepdims=True), say, say), np.arange(1.0, 10), 10.0, True)
print("account:", net.tolist(), "turnover", turn.tolist())
