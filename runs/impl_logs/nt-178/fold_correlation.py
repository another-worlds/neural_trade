"""NT-178 / D-090: what a common correlation between the per-fold differences does to the paired t interval.

d_f = delta + sqrt(rho) c + sqrt(1 - rho) e_f, with c shared by every fold (shared training bars, one shared seed) and
e_f independent. The t interval over n folds is too narrow by k(rho) = sqrt((1 + (n - 1) rho) / (1 - rho)); an interval
widened by k covers at its nominal rate. A verdict with mean m, half-width h and minimum effect E holds up to the
break-even correlation rho* = (q^2 - 1) / (q^2 + n - 1), q = (m - E) / h.

    python runs/impl_logs/nt-178/fold_correlation.py > runs/impl_logs/nt-178/fold_correlation.txt
"""
import math

import numpy as np
from scipy import stats


def widen(rho, n):
    return math.sqrt((1 + (n - 1) * rho) / (1 - rho))


def break_even(mean, lower, effect, n):
    q = (mean - effect) / (mean - lower)
    return (q * q - 1) / (q * q + n - 1) if q > 0 else float("nan")


if __name__ == "__main__":
    rng, draws = np.random.default_rng(1), 200_000
    print("folds  rho   k(rho)  coverage of the plain 95% t interval  coverage of the widened one")
    for n in (5, 9, 15):
        tc = stats.t.ppf(0.975, n - 1)
        for rho in (0.0, 0.1, 0.2, 0.3, 0.5):
            x = rng.standard_normal((draws, 1)) * math.sqrt(rho) + rng.standard_normal((draws, n)) * math.sqrt(1 - rho)
            m, half = x.mean(1), tc * x.std(1, ddof=1) / math.sqrt(n)
            print(f"{n:5d}  {rho:.1f}  {widen(rho, n):6.2f}  {np.mean(np.abs(m) <= half):37.3f}  "
                  f"{np.mean(np.abs(m) <= half * widen(rho, n)):27.3f}")
    print("\nfunnel_night_v1 stage 3, size of the move, +0.0554, 97.5% [+0.0252, +0.0857], 5 folds:")
    print(f"  break-even correlation against the minimum effect +0.020: {break_even(0.0554, 0.0252, 0.020, 5):.2f}")
    print(f"  break-even correlation against 0:                         {break_even(0.0554, 0.0252, 0.0, 5):.2f}")
