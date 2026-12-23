"""formula_net_s1, written after the rules were applied (17:55), from the blocks stored in out/report.json: each probability against a coin, and how much common correlation the rules bear (D-090). No rule.

python after.py -> out/after.{json,txt}"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent


def ci(x):
    x = np.asarray(x, float)
    w = float(student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5)
    return dict(mean=float(x.mean()), lo=float(x.mean()) - w, hi=float(x.mean()) + w, up=int((x > 0).sum()), n=len(x))


if __name__ == "__main__":
    J = json.load(open(HERE / "out/report.json", encoding="utf-8"))
    B, out, L = J["blocks"], dict(coin={}, bears={}), []
    for w, m in (("15 Bitstamp", "bit"), ("23 Binance", "bin"), ("all 38", "")):
        for n in ("network", "formula"):
            c = out["coin"][f"{n}, {w}"] = ci([q["worth"][n] for k, q in B.items() if k.startswith(m)])
            L.append(f"{n} against a coin, thousandths of a nat, {w}: {c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] up {c['up']} of {c['n']}")
    for n in ("N1", "N2", "N3"):
        c = J["rules"][n]["today"]
        q = c["mean"] / (c["mean"] - c["lo"])
        out["bears"][n] = (q * q - 1) / (q * q + c["n"] - 1)
        L.append(f"{n} stays above zero up to a common correlation of {out['bears'][n]:.2f}")
    c = out["formula - RSI 30"] = ci([q["auc"][0]["formula"] - q["auc"][0]["rsi"] for k, q in B.items() if k.startswith("bit")])
    L.append(f"formula - RSI 30, 15 Bitstamp, AUC: {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] up {c['up']} of {c['n']}")
    (HERE / "out/after.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(out, open(HERE / "out/after.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))
