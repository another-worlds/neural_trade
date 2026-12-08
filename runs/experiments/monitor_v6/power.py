"""NT-421 (monitor_v6): the held-out test of a 5% false-alarm budget, its power, and the honest design's size.

Pure Python (math only). Writes power.txt beside this file: the SPEC's power table (analysis 6), the sizes of "The
honest design, and what fits", and the BetaBin and Beta(1, 15) numbers of the stated budget.

The test (SPEC analysis 6): m healthy held-out cells evaluate a detector and y fire; p = P(Binomial(m, 0.05) >= y);
"over budget" when p < 0.05. The Clopper-Pearson 95% interval is two-sided (its upper end is the 97.5% one-sided
bound).

Run (from any directory):
    PYTHONIOENCODING=utf-8 C:/Users/Step/miniforge3/envs/nt/python runs/experiments/monitor_v6/power.py
"""
from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGET, ALPHA = 0.05, 0.05
W = 15                                     # v6's calibration windows (SPEC "Calibration set")


def sf(m: int, p: float, y: int) -> float:
    """P(Binomial(m, p) >= y)."""
    return sum(math.comb(m, j) * p ** j * (1 - p) ** (m - j) for j in range(max(y, 0), m + 1))


def crit(m: int, p0: float = BUDGET, alpha: float = ALPHA) -> int | None:
    """The smallest y with P(Binomial(m, p0) >= y) < alpha: the fire count from which the rate is over budget."""
    for y in range(0, m + 2):
        if sf(m, p0, y) < alpha:
            return y
    return None


def cp_upper(m: int, y: int, conf: float) -> float:
    """The Clopper-Pearson upper bound at one-sided level ``conf`` (bisection on P(Bin(m, q) <= y) = 1 - conf)."""
    if y >= m:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - sf(m, mid, y + 1) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def betabin_sf(m: int, a: float, b: float, y: int) -> float:
    """P(X >= y) for X ~ BetaBinomial(m, a, b)."""
    def lbeta(x, z):
        return math.lgamma(x) + math.lgamma(z) - math.lgamma(x + z)
    return sum(math.comb(m, j) * math.exp(lbeta(j + a, m - j + b) - lbeta(a, b)) for j in range(y, m + 1))


def main() -> None:
    lines = []
    p = lines.append
    p("NT-421 monitor_v6: the held-out test of a 5% budget (power.py).")
    p("Over budget when P(Binomial(m, 0.05) >= y) < 0.05. Power = P(Binomial(m, q) >= the over-budget count) at a true")
    p("rate q. CP = Clopper-Pearson; 'two-sided 95%' is its 97.5% one-sided upper end.")
    p("")
    p("m | over budget from | power at 10% | 15% | 20% | 30% | CP two-sided 95% upper at 0 fires | at 1 fire | "
      "CP one-sided 95% upper at 0 fires")
    for m in (3, 5, 8, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 25, 30, 40, 50, 59, 72):
        c = crit(m)
        pw = [sf(m, q, c) for q in (0.10, 0.15, 0.20, 0.30)]
        p(f"{m} | {c} | " + " | ".join(f"{x:.2f}" for x in pw)
          + f" | {cp_upper(m, 0, 0.975):.3f} | {cp_upper(m, 1, 0.975):.3f} | {cp_upper(m, 0, 0.95):.3f}")
    p("")
    p("The honest design:")
    for q in (0.10, 0.15, 0.20, 0.30):
        for m in range(3, 400):
            c = crit(m)
            if sf(m, q, c) >= 0.8:
                p(f"  power 0.8 against a true {q:.0%}: m = {m} (over budget from {c} fires; power {sf(m, q, c):.3f})")
                break
    for conf, lab in ((0.95, "one-sided 95%"), (0.975, "two-sided 95%")):
        for y in (0, 1):
            m = next(m for m in range(1, 400) if cp_upper(m, y, conf) <= BUDGET)
            p(f"  CP {lab} upper end at most 5% with {y} fire(s): from m = {m}")
    p("")
    p(f"The stated budget of R_W at W = {W}, k = -1: 1/(W + 1) = {1 / (W + 1):.4f}. Under exchangeable windows a new "
      f"window's chance to fall beyond the most extreme of W is Beta(1, {W})-distributed:")
    for qq in (0.05, 0.95):
        p(f"  Beta(1, {W}) {qq:.0%} quantile = {1 - (1 - qq) ** (1 / W):.4f}")
    p(f"  predictive fires on m new windows: BetaBinomial(m, 1, {W})")
    for m in (12, 13, 14, 15, 16, 18, 22):
        p(f"    m = {m}: P(>= 1) = {betabin_sf(m, 1, W, 1):.3f}, P(>= 2) = {betabin_sf(m, 1, W, 2):.3f}")
    (HERE / "power.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
