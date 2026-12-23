"""NT-446 (1), (2): the size of every remaining interval of the report and the figures under persistent volatility,
and the rule each one uses from now on. numpy only (TensorFlow is blocked); a few minutes on 6 processes.

PRE-REGISTERED: this docstring (the designs, the candidates and the selection rule) is committed alone, before the
first run of this script.

Designs (null hypotheses). Every interval is checked for covering a truth it should cover.
  sim   NT-127's simulator (runs/impl_logs/nt-127/dm_rule_study.py ``market``): 1-minute returns with Student t(5)
        innovations and a two-component log-volatility (AR 0.99 and 0.999) fitted to the bundled file's RV60
        persistence; overlapping h-bar targets, h = 15; returns in log units.
  real  the verifier's design (D:/Разобрать/nt/nt_scratch_1223/qa127/s2_real.py, s9_real.py): disjoint blocks of
        the long file Bitcoin_BTCUSDT.csv from 2018-01-01, real overlapping 15-bar targets as returns
        (close[t+h] - close[t]) / close[t] (scale-free, so a pooled truth is defined across the years), blocks with a
        missing minute skipped.
Every block gets forecasts that carry no information about the target:
  sigma  s_X = s_rv exp(k z_X - k^2 / 2), s_rv the trailing 60-bar realised vol scaled to h bars, z_X a unit AR(1)
         with phi 0.995, k 0.25, for X = A, B independent (exchangeable: equal expected scores);
  delta  m_X = 0.1 s_rv w_X, w_X a unit AR(1) phi 0.995;
  P(up)  p_X = 0.5 + 0.1 tanh(q_X), q_X a unit AR(1) phi 0.995.
Direction cells use the moves outside a 5 bps deadband, as the report does.
The truth an interval should cover: 0 for a paired comparison of A and B (boot_z, the rank-correlation difference)
and for a correlation or a confidence gap of a signal-free forecast; for a band of a mean (a reliability bin's
up-rate, a decile's mean move, a PIT bin's share, a tail rate, the trailing coverage, a bin's RMS error, the skill)
the population value, estimated by pooling every block of the design at that length.

Block lengths: 1,500, 3,000, 7,236 (the reference test block) and 14,851 (the timed layout's out-of-sample block).
Draws: 200 per design and length (120 at 14,851; fewer real blocks where the file has fewer disjoint ones); seed 446.
Size: the share of draws (for a binned band: of draw x bin pairs) in which the 95% interval misses its truth. The
Monte Carlo sd at a true 0.05 is about 0.015 at 200 draws (larger for binned bands, whose bins share a draw).
Bootstrap resamples: 300 (the report uses 500; the size moves by far less than its Monte Carlo sd).

Candidates per interval (all on the same draws; "chunks" = NT-127's: K = min(10, n // 720) contiguous chunks, the
standard error from the chunks (cluster-robust for a mean, the delete-a-chunk jackknife for a smooth statistic), a
Student t on K - 1 degrees of freedom; no interval when K < 2):
  boot_z (the report's ranked metrics AUC, MCC, corr, var/err^2 Spearman, PIT KS; paired model - baseline margin):
        MBB 80 (today), MBB 720 (both: moving-block bootstrap se, normal reference), chunks (jackknife).
  reliability bin up-rate: HAC lag h (calibration_plots today), clusters of max(80, 2h) bars (the direction figure
        today), chunks (never narrower than the binomial band, as both today's rules).
  delta decile mean (NW lag 2h today; never below one sample's worth), skill vs zero (NW lag 2h on the linearised
        ratio today), correlation band (Bartlett design effect today): each against chunks.
  PIT band (20 bins): one half-width from the mean Bartlett factor over 3h lags (today), that factor per bin, chunks
        per bin.
  tail rate |z| > k, k = 1, 2, 3: Wilson on n / the Bartlett factor over 3h lags (today), Wilson on n / the chunk
        factor with t on K - 1.
  trailing coverage band (windows of 500 samples, pointwise, five window ends per block): the Bartlett factor over 3h
        lags (today), the Bartlett factor over the window's own length (the variance of a window mean).
  RMS error per sigma bin (12 equal-count bins): circular block bootstrap of 3h bars, percentile (today), chunks
        (jackknife). Truth: the RMS error of the bars of the same sigma-quantile bin pooled over the draws. sim only: in
        real data the volatility level drifts over the years, so a sigma-quantile bin is not one population.
  rank-correlation difference (variance row 1): circular bootstrap of 200 bars, percentile (today), chunks.
  confidence gap (the report and the confidence figure): MBB 80 percentile (today), chunks.

The selection rule, per interval:
  1. A candidate passes at a length when its size is <= 0.08 in both designs at that length.
  2. Today's rule stays where it passes at 7,236 and 14,851 bars (no change without a measured failure).
  3. Otherwise the chosen rule is the candidate that passes at 7,236 and 14,851 with the highest power (boot_z: the
     share of z >= 1.96 in the power designs; bands: the narrowest median half-width); when two are within 0.02 of
     power or 10% of width, the chunk rule (one rule for the whole toolkit).
  4. Below the shortest length at which the chosen rule passes, the cell or band reads "not resolved". (The chunk
     rule gives no interval below 2 x 720 bars by construction.)
  5. If no candidate passes at 7,236 and 14,851, the interval keeps today's rule and its figure or report says that
     its size is not held (an item for the backlog).
Power designs (boot_z): the trailing-RV sigma against a constant sigma (the block's own RMS move; var/err^2 Spearman,
PIT KS); a P(up) that sees part of the first bar of the move against a signal-free one (AUC, MCC); a delta with a
share of the first bar's return against a signal-free one (corr).

Run:  PYTHONPATH=<worktree>/src python interval_rule_study.py [--draws 200] [--procs 6] [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # (operational) one BLAS thread per process: memory, not numbers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nt-127"))
import no_tf_plugin  # noqa: E402,F401  (blocks TensorFlow: this study is numpy only)

import numpy as np  # noqa: E402
from scipy.signal import lfilter  # noqa: E402
from scipy.special import ndtr  # noqa: E402

H = 15
DEADBAND = 5e-4                  # 5 bps on a return-unit target
PHI, K_SIG = 0.995, 0.25
NS = (1500, 3000, 7236, 14851)
CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
CACHE = Path("D:/Разобрать/nt/nt_scratch_1223/nt446/long_file_2018.npz")
PARTIAL = Path("D:/Разобрать/nt/nt_scratch_1223/nt446/partial")   # (operational) one file per finished task
ROWS = 100                       # (operational) bootstrap rows per call: the same numbers, a third of the memory
NB = 300                         # bootstrap resamples
WINDOW = 500                     # the variance figure's trailing window
Z = 1.959964
BOOT_METRICS = (("direction", "auc", +1), ("direction", "mcc", +1), ("delta", "corr", +1),
                ("variance", "corr_var_err2_spearman", +1), ("variance", "pit_ks", -1))
TAIL_K = (1.0, 2.0, 3.0)


# ------------------------------------------------------------------------------------------------------ the data
def ar1(rng, n, phi=PHI):
    e = rng.standard_normal(n)
    y, _ = lfilter([math.sqrt(1 - phi * phi)], [1.0, -phi], e, zi=[phi * rng.standard_normal()])
    return y


def load_real():
    if not CACHE.exists():
        import pandas as pd

        df = pd.read_csv(CSV, usecols=["timestamp", "close"])
        ts = pd.to_datetime(df["timestamp"])
        keep = ts >= pd.Timestamp("2018-01-01")
        close = df["close"].to_numpy(float)[keep.to_numpy()]
        mins = ts[keep].to_numpy("datetime64[m]").astype("int64")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, close=close, mins=mins)
    npy = [CACHE.with_name(f"long_file_2018_{k}.npy") for k in ("close", "mins")]
    if not all(p.exists() for p in npy):
        d = np.load(CACHE)
        for p, k in zip(npy, ("close", "mins")):
            np.save(p, d[k])
    return tuple(np.load(p, mmap_mode="r") for p in npy)


def real_starts(n, close, mins, rng, max_draws):
    span = 60 + n + H + 1
    gap_cum = np.concatenate([[0], np.cumsum(np.diff(mins) != 1)])
    starts = np.arange(0, len(close) - span, n)
    ok = [s for s in starts if gap_cum[s + span - 1] - gap_cum[s] == 0]
    ok = np.array(ok)
    rng.shuffle(ok)
    return ok[:max_draws]


def real_block(close, s0, n):
    """(y, s_rv, r1): returns over h bars, the trailing RV60 sigma (scaled to h bars), the first bar's return."""
    c = close[s0:s0 + 60 + n + H + 1]
    r = np.diff(c) / c[:-1]                                   # r[j]: the return from bar j to j + 1
    t = np.arange(60, 60 + n)
    y = (c[t + H] - c[t]) / c[t]
    R2 = np.concatenate([[0.0], np.cumsum(r * r)])
    rv60 = (R2[t] - R2[t - 60]) / 60.0                       # the 60 returns ending at bar t
    return y, np.sqrt(np.maximum(H * rv60, 1e-16)), r[t]


def sim_block(rng, n):
    from dm_rule_study import market

    y, _oracle, _const, trailing, first = market(rng, 1, n, H)
    return y[0], np.maximum(trailing[0], 1e-12), first[0]


# --------------------------------------------------------------------------------------------- the statistics
class Stub:
    """The few PredictionFrame attributes the report's resample metrics read."""

    horizons = ("h1",)

    def __init__(self, y, delta, sigma, prob):
        self.y = y[:, None]
        self.delta = {"h1": delta}
        self._s, self._p = sigma, prob

    def prob(self, h, *a):
        return self._p

    def sigma(self, h):
        return self._s


def oriented(sign, a, b):
    return (a - b) if sign > 0 else (b - a)


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 0 else float("nan")


def boot_rows(fn, W, *args):
    """``fn(..., W)`` computed on slices of ROWS rows of W and joined: each row's value depends on that row only."""
    if W.shape[0] <= ROWS:
        return fn(*args, W)
    return np.concatenate([fn(*args, W[i:i + ROWS]) for i in range(0, W.shape[0], ROWS)])


def one_draw(y, s_rv, r1, rng, seed):
    """Every candidate's (estimate, lo, hi) or (z) for one block; the misses are counted after the pooled truths."""
    from neural_trade.evaluation.report import _boot_metric, confidence_gap
    from neural_trade.metrics import statistics as ST
    from neural_trade.visualization.analytics_delta import (binned_means, corr_band, design_effect,
                                                            skill_half_width, skill_vs_zero)
    from neural_trade.visualization.analytics_direction import reliability_rows
    from neural_trade.visualization.analytics_variance import binned_rms, lrv_factor, spearman_diff_ci
    from neural_trade.visualization.calibration_plots import reliability_table

    n = len(y)
    zA, zB, wA, wB, qA, qB = (ar1(rng, n) for _ in range(6))
    sA = s_rv * np.exp(K_SIG * zA - K_SIG ** 2 / 2)
    sB = s_rv * np.exp(K_SIG * zB - K_SIG ** 2 / 2)
    mA, mB = 0.1 * s_rv * wA, 0.1 * s_rv * wB
    pA, pB = 0.5 + 0.1 * np.tanh(qA), 0.5 + 0.1 * np.tanh(qB)
    lab = (y > 0).astype(float)
    mask = np.abs(y) > DEADBAND
    labels = {"h1": (lab, mask)}
    chunk = ST.time_chunks(n, H)
    out = {}

    # ---- boot_z
    ones = np.ones((1, n))
    W80 = ST.block_bootstrap_counts(n, block=80, n_boot=NB, seed=seed)
    W720 = ST.block_bootstrap_counts(n, block=720, n_boot=NB, seed=seed + 1)
    WJ = ST.chunk_jackknife_weights(n, chunk) if chunk is not None else None
    sd1 = s_rv / math.sqrt(H)
    c_const = float(np.sqrt(np.mean(y * y)))
    pairs = {
        "null": (Stub(y, mA, sA, pA), Stub(y, mB, sB, pB)),
        "power": (Stub(y, 0.1 * s_rv * wA + 0.5 * r1, s_rv, 0.5 + 0.1 * np.tanh(qA + 0.5 * r1 / sd1)),
                  Stub(y, mB, np.full(n, c_const), pB)),
    }
    for kind, (fa, fb) in pairs.items():
        for group, metric, sign in BOOT_METRICS:
            if kind == "power" and metric in ("corr_var_err2_spearman", "pit_ks"):
                fb_ = Stub(y, np.zeros(n), np.full(n, c_const), pB)
                fa_ = Stub(y, np.zeros(n), s_rv, pA)
            else:
                fa_, fb_ = fa, fb
            va = _boot_metric(fa_, 0, group, metric, labels, ones)[0]
            vb = _boot_metric(fb_, 0, group, metric, labels, ones)[0]
            margin = float(oriented(sign, va, vb))
            zs = {}
            for name, W in (("MBB 80", W80), ("MBB 720", W720)):
                d = oriented(sign, boot_rows(_boot_metric, W, fa_, 0, group, metric, labels),
                             boot_rows(_boot_metric, W, fb_, 0, group, metric, labels))
                d = d[np.isfinite(d)]
                se = float(d.std(ddof=1)) if len(d) > 20 else float("nan")
                zs[name] = margin / se if se > 0 else float("nan")
            if WJ is not None:
                d = oriented(sign, _boot_metric(fa_, 0, group, metric, labels, WJ),
                             _boot_metric(fb_, 0, group, metric, labels, WJ))
                se, df = ST.jackknife_se(d)
                zs["chunks"] = ST.t_to_normal_z(margin / se, df) if se > 0 and df >= 1 else float("nan")
            else:
                zs["chunks"] = float("nan")
            out[f"boot_z|{kind}|{metric}"] = {"margin": margin, **zs}

    # ---- reliability (scored bars, 10 equal-count bins of P(up))
    t_index = np.flatnonzero(mask)
    ls, ps = lab[mask], pA[mask]
    hac = reliability_table(ls, ps, 10, lag=H)                   # (p, m, count, lo, hi)
    clu = reliability_rows(ls, ps, t_index, block=max(80, 2 * H), steps=H)
    order = np.argsort(ps, kind="mergesort")
    rel = {"HAC lag h": [], "clusters max(80, 2h)": [], "chunks": []}
    for b, idx in enumerate(np.array_split(order, 10)):
        m = float(ls[idx].mean())
        rel["HAC lag h"].append((m, hac[b, 3], hac[b, 4]))
        rel["clusters max(80, 2h)"].append((m, clu[b, 3], clu[b, 4]))
        members = np.zeros(n, bool)
        members[t_index[idx]] = True
        _, se, df = ST.chunk_mean_se(lab, chunk, members)
        se = max(se, math.sqrt(max(m * (1 - m), 1e-12) / len(idx))) if df >= 1 else float("nan")
        half = ST.t_critical(df) * se if df >= 1 else float("nan")
        rel["chunks"].append((m, m - half, m + half))
    out["reliability"] = rel
    out["pool_up"] = (float(ls.sum()), float(len(ls)))

    # ---- delta: decile means, skill, correlation band
    bm = binned_means(mA, y, steps=H)
    order = np.argsort(mA, kind="mergesort")
    dec = {"NW lag 2h": [], "chunks": []}
    for b, idx in enumerate(np.array_split(order, 10)):
        mu = float(y[idx].mean())
        dec["NW lag 2h"].append((mu, bm[b, 2], bm[b, 3]))
        members = np.zeros(n, bool)
        members[idx] = True
        _, se, df = ST.chunk_mean_se(y, chunk, members)
        se = max(se, float(y[idx].std()) / math.sqrt(len(idx))) if df >= 1 else float("nan")
        half = ST.t_critical(df) * se if df >= 1 else float("nan")
        dec["chunks"].append((mu, mu - half, mu + half))
    out["decile_mean"] = dec
    out["pool_y"] = (float(y.sum()), float(n))
    sk = skill_vs_zero(y, mA)
    hw_nw = skill_half_width(y, mA, steps=H)
    ey2 = float(np.mean(y * y))
    loss = mA * mA - 2.0 * y * mA
    zlin = (loss - float(np.mean(loss)) / ey2 * y * y) / ey2
    _, se, df = ST.chunk_mean_se(zlin, chunk)
    hw_ch = ST.t_critical(df) * se if df >= 1 else float("nan")
    out["skill"] = {"NW lag 2h": (sk, sk - hw_nw, sk + hw_nw), "chunks": (sk, sk - hw_ch, sk + hw_ch)}
    out["pool_skill"] = (float(np.sum((y - mA) ** 2)), float(np.sum(y * y)))
    r = pearson(mA, y)
    band = corr_band(n, design_effect(mA, y, H))
    a_, b_ = (mA - mA.mean()) / mA.std(), (y - y.mean()) / y.std()
    u = a_ * b_ - r * (a_ * a_ + b_ * b_) / 2.0
    _, se, df = ST.chunk_mean_se(u, chunk)
    hw_ch = ST.t_critical(df) * se if df >= 1 else float("nan")
    out["corr"] = {"Bartlett design effect": (r, r - band, r + band), "chunks": (r, r - hw_ch, r + hw_ch)}

    # ---- variance: PIT bins, tails, trailing coverage, RMS per sigma bin, rank-correlation difference
    e = y - mA
    zz = e / sA
    pit = ndtr(zz)
    lags = 3 * H
    edges = np.linspace(0, 1, 21)
    inds = [((pit >= a) & (pit < b)).astype(float) for a, b in zip(edges[:-1], edges[1:])]
    vifs = [lrv_factor(ind, lags) for ind in inds]
    vmean = float(np.mean(vifs))
    pitd = {"mean Bartlett factor 3h": [], "Bartlett factor 3h per bin": [], "chunks per bin": []}
    for ind, vif in zip(inds, vifs):
        sh = float(ind.mean())
        h0 = Z * math.sqrt(0.05 * 0.95 * vmean / n)
        h1 = Z * math.sqrt(0.05 * 0.95 * vif / n)
        _, se, df = ST.chunk_mean_se(ind, chunk)
        h2 = ST.t_critical(df) * se if df >= 1 else float("nan")
        pitd["mean Bartlett factor 3h"].append((sh, sh - h0, sh + h0))
        pitd["Bartlett factor 3h per bin"].append((sh, sh - h1, sh + h1))
        pitd["chunks per bin"].append((sh, sh - h2, sh + h2))
    out["pit"] = pitd
    out["pool_pit"] = [float(ind.sum()) for ind in inds] + [float(n)]
    tails = {"Wilson, Bartlett factor 3h": [], "Wilson, chunk factor, t": []}
    pool_tail = []
    for k in TAIL_K:
        ind = (np.abs(zz) > k).astype(float)
        rate = float(ind.mean())
        ne = n / lrv_factor(ind, lags)
        p_, lo, hi = _wilson(rate * ne, ne, Z)
        tails["Wilson, Bartlett factor 3h"].append((rate, lo, hi))
        f, df = ST.chunk_factor(ind, chunk)
        if df >= 1:
            ne = n / f
            p_, lo, hi = _wilson(rate * ne, ne, ST.t_critical(df))
        else:
            lo = hi = float("nan")
        tails["Wilson, chunk factor, t"].append((rate, lo, hi))
        pool_tail.append(float(ind.sum()))
    out["tails"] = tails
    out["pool_tail"] = pool_tail + [float(n)]
    g_in = (np.abs(e) <= 1.6448536 * sA).astype(float)
    pbar = float(g_in.mean())
    v3, vw = lrv_factor(g_in, lags), lrv_factor(g_in, WINDOW - 1)
    cov = {"Bartlett factor 3h": [], "Bartlett factor over the window": []}
    for end in np.linspace(WINDOW, n, 5).astype(int):
        wm = float(g_in[end - WINDOW:end].mean())
        for name, vif in (("Bartlett factor 3h", v3), ("Bartlett factor over the window", vw)):
            half = Z * math.sqrt(max(pbar * (1 - pbar), 1e-12) * vif / WINDOW)
            cov[name].append((wm, wm - half, wm + half))
    out["coverage"] = cov
    out["pool_cov"] = (float(g_in.sum()), float(n))
    # RMS error per sigma bin: (bin lo, bin hi, rms, lo, hi)
    t = binned_rms(sA, e, 12, block=3 * H, reps=200, seed=seed)
    order = np.argsort(sA, kind="mergesort")
    parts = [p for p in np.array_split(order, 12) if len(p)]
    rms = {"circular bootstrap 3h": [], "chunks": []}
    for b, p in enumerate(parts):
        rms["circular bootstrap 3h"].append((float(sA[p].min()), float(sA[p].max()), t[b, 3], t[b, 4], t[b, 5]))
        if chunk is not None:
            lab_c = chunk[p]
            e2 = e[p] ** 2
            tot, cnt = float(e2.sum()), len(p)
            s_c = np.bincount(lab_c, weights=e2, minlength=int(chunk.max()) + 1)
            n_c = np.bincount(lab_c, minlength=int(chunk.max()) + 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                th = np.sqrt((tot - s_c) / (cnt - n_c))
            lo, hi, _, _ = ST.chunk_jackknife_ci(math.sqrt(tot / cnt), th)
        else:
            lo = hi = float("nan")
        rms["chunks"].append((float(sA[p].min()), float(sA[p].max()), float(t[b, 3]), lo, hi))
    out["rms"] = rms
    lo, hi = spearman_diff_ci(sA, sB, e ** 2, block=200, reps=200, seed=seed)
    from neural_trade.metrics.statistics import w_spearman
    d0 = float(w_spearman(ones, sB, e ** 2)[0] - w_spearman(ones, sA, e ** 2)[0])
    if WJ is not None:
        dj = w_spearman(WJ, sB, e ** 2) - w_spearman(WJ, sA, e ** 2)
        jlo, jhi, _, _ = ST.chunk_jackknife_ci(d0, dj)
    else:
        jlo = jhi = float("nan")
    out["rank_diff"] = {"circular bootstrap 200": (d0, lo, hi), "chunks": (d0, jlo, jhi)}
    # confidence gap: accuracy above vs below the median confidence of a signal-free P(up)
    corr_ = ((pA > 0.5) == (lab > 0.5)).astype(float)
    conf = np.abs(pA - 0.5)
    thr = float(np.median(conf[mask]))
    cg = confidence_gap(corr_[mask], conf[mask], thr, block=80, n_boot=NB, seed=seed)
    hi_ = conf > thr
    g0 = cg["gap"]
    if chunk is not None:
        ths = []
        for k in range(int(chunk.max()) + 1):
            keep = mask & (chunk != k)
            a, b = keep & hi_, keep & ~hi_
            ths.append(corr_[a].mean() - corr_[b].mean() if a.any() and b.any() else np.nan)
        jlo, jhi, _, _ = ST.chunk_jackknife_ci(g0, ths)
    else:
        jlo = jhi = float("nan")
    out["confidence_gap"] = {"MBB 80 percentile": (g0, cg["ci"][0], cg["ci"][1]), "chunks": (g0, jlo, jhi)}
    return out


def _wilson(k, n, z):
    n = max(float(n), 1.0)
    p = float(k) / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, centre - half, centre + half


def run_task(args):
    """One slice [a, b) of the draws of one design and length (the draws are split over the processes)."""
    design, n, a, b, draws, seed = args
    t0 = time.time()
    part = PARTIAL / f"{design}_{n}_{a}_{b}_{draws}_{seed}.pkl"
    if part.exists():
        with open(part, "rb") as fh:
            return pickle.load(fh)
    rng = np.random.default_rng([seed, n, 0 if design == "sim" else 1, a])
    res = []
    if design == "real":
        close, mins = load_real()
        starts = real_starts(n, close, mins, np.random.default_rng([seed, n, 7]), draws)
        for j in range(a, min(b, len(starts))):
            y, s_rv, r1 = real_block(close, int(starts[j]), n)
            if not (np.all(np.isfinite(y)) and np.all(np.isfinite(s_rv))):
                continue
            res.append(one_draw(y, s_rv, r1, rng, seed + j))
    else:
        for j in range(a, b):
            y, s_rv, r1 = sim_block(rng, n)
            res.append(one_draw(y, s_rv, r1, rng, seed + j))
    import psutil

    mem = psutil.Process().memory_info()
    print(f"{design} {n} draws {a}-{b}: {len(res)} in {time.time() - t0:.0f} s; peak commit "
          f"{getattr(mem, 'peak_pagefile', 0) / 2**30:.2f} GB; tensorflow loaded: {'tensorflow' in sys.modules}",
          flush=True)
    out = (design, n, res, time.time() - t0)
    PARTIAL.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, part)
    return out


# ------------------------------------------------------------------------------------------------ the tables
def misses(rows, truth):
    """(misses, total, median half-width) over (estimate, lo, hi) rows against a scalar or per-row truth."""
    tot = mis = 0
    hw = []
    for i, (_est, lo, hi) in enumerate(rows):
        tr = truth[i] if isinstance(truth, (list, tuple, np.ndarray)) else truth
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        tot += 1
        mis += not (lo <= tr <= hi)
        hw.append((hi - lo) / 2)
    return mis, tot, (float(np.median(hw)) if hw else float("nan"))


def summarise(design, n, res):
    S = {}
    # boot_z: size on the null pairs, power on the power pairs
    for kind in ("null", "power"):
        for _, metric, _ in BOOT_METRICS:
            cells = [r[f"boot_z|{kind}|{metric}"] for r in res]
            for cand in ("MBB 80", "MBB 720", "chunks"):
                zs = np.array([c[cand] for c in cells], float)
                ok = np.isfinite(zs)
                if kind == "null":
                    v = float(np.mean(np.abs(zs[ok]) >= Z)) if ok.any() else float("nan")
                else:
                    v = float(np.mean(zs[ok] >= Z)) if ok.any() else float("nan")
                S[f"boot_z {metric}|{cand}|{'size' if kind == 'null' else 'power'}"] = (v, int(ok.sum()))
            if kind == "power":
                S[f"boot_z {metric}|median margin|power"] = (float(np.median([c["margin"] for c in cells])), len(cells))
    up = sum(r["pool_up"][0] for r in res) / sum(r["pool_up"][1] for r in res)
    ym = sum(r["pool_y"][0] for r in res) / sum(r["pool_y"][1] for r in res)
    skt = 1.0 - sum(r["pool_skill"][0] for r in res) / sum(r["pool_skill"][1] for r in res)
    pit_t = np.sum([r["pool_pit"][:-1] for r in res], 0) / sum(r["pool_pit"][-1] for r in res)
    tail_t = np.sum([r["pool_tail"][:-1] for r in res], 0) / sum(r["pool_tail"][-1] for r in res)
    cov_t = sum(r["pool_cov"][0] for r in res) / sum(r["pool_cov"][1] for r in res)
    fam = {"reliability": (lambda r: r["reliability"], up), "decile_mean": (lambda r: r["decile_mean"], ym),
           "pit": (lambda r: r["pit"], list(pit_t)), "tails": (lambda r: r["tails"], list(tail_t)),
           "coverage": (lambda r: r["coverage"], cov_t)}
    for f, (get, truth) in fam.items():
        for cand in get(res[0]):
            agg = [misses(get(r)[cand], truth) for r in res]
            mis, tot = sum(a[0] for a in agg), sum(a[1] for a in agg)
            hw = np.nanmedian([a[2] for a in agg]) if tot else float("nan")
            S[f"{f}|{cand}|size"] = (mis / tot if tot else float("nan"), tot)
            S[f"{f}|{cand}|half-width"] = (float(hw), tot)
    for f, truth in (("skill", skt), ("corr", 0.0), ("rank_diff", 0.0), ("confidence_gap", 0.0)):
        for cand in res[0][f]:
            agg = [misses([r[f][cand]], truth) for r in res]
            mis, tot = sum(a[0] for a in agg), sum(a[1] for a in agg)
            S[f"{f}|{cand}|size"] = (mis / tot if tot else float("nan"), tot)
            S[f"{f}|{cand}|half-width"] = (float(np.nanmedian([a[2] for a in agg])) if tot else float("nan"), tot)
    S["truths"] = {"up_rate": up, "mean_y": ym, "skill": skt, "coverage": cov_t, "tails": list(tail_t),
                   "pit_edge_centre": [float(pit_t[0]), float(pit_t[9]), float(pit_t[-1])]}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--split", type=int, default=4, help="slices of the draws per design and length")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--seed", type=int, default=446)
    ap.add_argument("--probe", action="store_true", help="(operational) two draws of the largest real block, here")
    ap.add_argument("--collect", action="store_true",
                    help="(operational) no new draws: the tables from the finished tasks' partial files")
    a = ap.parse_args()
    t0 = time.time()
    load_real()
    tasks = []
    for n in NS[::-1]:
        draws = a.draws if n < 14000 else max(2, int(a.draws * 0.6))
        step = max(1, -(-draws // a.split))
        for d in ("sim", "real"):
            tasks += [(d, n, lo, min(lo + step, draws), draws, a.seed) for lo in range(0, draws, step)]
    from multiprocessing import Pool

    if a.probe:                                   # (operational) one task in this process: its memory, then stop
        d_, n_, lo_, _hi, dr_, sd_ = next(t for t in tasks if t[0] == "real")
        print(run_task((d_, n_, lo_, lo_ + 2, dr_, sd_))[:2])
        return
    if a.collect:                                 # (operational) a stopped run's finished tasks, nothing new
        results = []
        for t in tasks:
            part = PARTIAL / f"{t[0]}_{t[1]}_{t[2]}_{t[3]}_{t[4]}_{t[5]}.pkl"
            if part.exists():
                with open(part, "rb") as fh:
                    results.append(pickle.load(fh))
        print(f"collected {len(results)} of {len(tasks)} tasks", flush=True)
    else:
        with Pool(a.procs) as pool:
            results = list(pool.imap_unordered(run_task, tasks, chunksize=1))
    merged = {}
    for design, n, res, secs in results:
        m = merged.setdefault((design, n), [[], 0.0])
        m[0].extend(res)
        m[1] += secs
    table = {}
    raw_rms = {}
    for (design, n), (res, secs) in merged.items():
        table[f"{design}|{n}"] = summarise(design, n, res)
        table[f"{design}|{n}"]["draws"] = len(res)
        table[f"{design}|{n}"]["cpu_seconds"] = round(secs, 1)
        if design == "sim":
            raw_rms[n] = [r["rms"] for r in res]
    # RMS per sigma bin (sim): equal-count bins, so the pooled RMS of bin i over the draws is sqrt(mean of rms_i^2)
    for n, rows in raw_rms.items():
        for cand in ("circular bootstrap 3h", "chunks"):
            est = np.array([[b[2] for b in r[cand]] for r in rows])        # [draws, 12]
            truth = np.sqrt(np.mean(est ** 2, 0))
            mis = tot = 0
            hw = []
            for r in rows:
                for i, b in enumerate(r[cand]):
                    lo, hi = b[3], b[4]
                    if math.isfinite(lo) and math.isfinite(hi):
                        tot += 1
                        mis += not (lo <= truth[i] <= hi)
                        hw.append((hi - lo) / 2 / max(truth[i], 1e-18))
            table[f"sim|{n}"][f"rms|{cand}|size"] = (mis / tot if tot else float("nan"), tot)
            table[f"sim|{n}"][f"rms|{cand}|half-width"] = (float(np.median(hw)) if hw else float("nan"), tot)
    out = Path(a.out)
    (out / "interval_rule_study.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if "size" in kk} for k, v in table.items()}, indent=1))
    print(f"wall {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
