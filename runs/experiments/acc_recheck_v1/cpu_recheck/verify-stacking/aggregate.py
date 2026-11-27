import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
    p = stats.ttest_1samp(x, 0).pvalue
    return f"{m:+.4f} [{m - h:+.4f}, {m + h:+.4f}] p={p:.3f} (min {x.min():+.4f}, max {x.max():+.4f}, n={n}, n_pos={int((x > 0).sum())})"


def load(names):
    rows = []
    for n in names:
        p = os.path.join(HERE, f"rows_{n}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    return rows


arms = sys.argv[1:] or ["control"]
for arm in arms + (["ALL_ARMS"] if len(arms) > 1 else []):
    rows = load(arms if arm == "ALL_ARMS" else [arm])
    if not rows:
        continue
    print(f"=== {arm} ({len(rows)} folds)")
    for hk in ("h0", "h1", "h2"):
        R = [r[f"dir_{hk}"] for r in rows]
        g = lambda k: np.array([r[k] for r in R])  # noqa: E731
        print(f" {hk} direction AUC means: net {g('net').mean():.4f} f13_cal {g('f13_cal').mean():.4f} "
              f"stack13_cal {g('stack13_cal').mean():.4f} lags8_train {g('lags8_train_repro').mean():.4f}")
        print(f"   stack13 - f13 (cal fit)       {tci(g('stack13_cal') - g('f13_cal'))}")
        print(f"   stack2  - f13 (train+val fit) {tci(g('stack2_trva') - g('f13_trva'))}")
        print(f"   stack8  - lags8 (cal fit)     {tci(g('stack8_cal') - g('lags8_cal'))}")
        print(f"   net - logreg_lags(train)      {tci(g('net') - g('lags8_train_repro'))}")
        print(f"   net - f13_cal                 {tci(g('net') - g('f13_cal'))}")
        print(f"   mean within-fold block-bootstrap se of stack13-f13: {g('se_stack13_minus_f13').mean():.4f}")
        V = [r[f"var_{hk}"] for r in rows]
        gv = lambda k: np.array([v[k] for v in V])  # noqa: E731
        print(f" {hk} variance Spearman means: net {gv('net').mean():.4f} har {gv('har').mean():.4f} "
              f"stack_har {gv('stack_har').mean():.4f} har_ext {gv('har_ext').mean():.4f} "
              f"stack_har_ext {gv('stack_har_ext').mean():.4f} rv15 {gv('rv15_raw').mean():.4f}")
        print(f"   stack_har - har               {tci(gv('stack_har') - gv('har'))}")
        print(f"   stack_har_ext - har_ext       {tci(gv('stack_har_ext') - gv('har_ext'))}")
        print(f"   net - har                     {tci(gv('net') - gv('har'))}")
