"""direction_formula_s1, beside its rules, written after them: is the network's P(up) worth so little on the 23 Binance blocks because of its constant, its boldness or its ranking?
python constant.py -> out/constant.txt. The first training of each block; thousandths of a nat below a coin. Needs the scores that formula_net_s1/run.py stores."""
import glob
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("formula_net", HERE.parent / "formula_net_s1/run.py")
N = importlib.util.module_from_spec(s)
s.loader.exec_module(N)
import numpy as np  # noqa: E402

if __name__ == "__main__":
    cells, student = N.module(HERE.parent / "one_indicator_s1/run.py", "one_run").CELLS, N.module(HERE.parent / "beyond_rsi_s1/run.py", "beyond_run").student
    z, R = np.load(N.KEEP), {}
    for n in sorted({k.rsplit("|", 1)[0] for k in z.files if k.startswith("bin")}):
        k, move = n.split("|")[1], z[f"{n}|move"]
        d = Path(sorted(glob.glob(cells[k[0]].format(k[1:])))[0])
        x, _ = N.served(d, int(z[f"{n}|start"]), z[f"{n}|close"], 0)
        with np.load(d / "predictions_cal.npz") as c:
            p = np.column_stack([np.clip(c[f"direction_prob_calibrated__h{j}"].astype(float), 1e-7, 1 - 1e-7) for j in range(3)])
        there = (np.log(p) - np.log1p(-p)).mean(0)
        R[k] = {"as served": x, "without its mean on the calibration block": x - there, "without its mean on the block itself": x - x.mean(0), "and half as bold": .5 * (x - x.mean(0)), "the formula": z[f"{n}|z"][:, None] * z[f"{n}|slope"]}
        R[k] = {w: N.worth3(move, v) for w, v in R[k].items()} | {"mean P(up)": float(N.rise(x).mean()), "share up": float(np.mean([(move[np.abs(move[:, j]) > N.F.MOVE, j] > 0).mean() for j in range(3)]))}
    L = [f"{w:42} " + "{mean:+.2f} [{lo:+.2f}, {hi:+.2f}] above zero on {up} of {n}".format(**student(np.array([q[w] for q in R.values()]), .95)) for w in list(R["A-3"])[:5]]
    L += [f"block {k}: as served {q['as served']:+.2f}, mean P(up) {q['mean P(up)']:.3f}, {100 * q['share up']:.1f}% of the moves were up" for k, q in sorted(R.items(), key=lambda t: t[1]["as served"])[:4]]
    (HERE / "out/constant.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
