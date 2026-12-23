"""NT-127: which long-run-variance rule should the report's Diebold-Mariano cells use?

A seeded Monte Carlo of the paired loss differences the report tests (CPU, numpy only, about a minute).

The data-generating process (one draw = one test block):

* 1-minute returns r_t = s0 exp(v_t) e_t, e_t Student t with 5 degrees of freedom scaled to unit variance;
  the log-volatility v_t = s_v (sqrt(0.4) a_t + sqrt(0.6) b_t), a and b unit-variance AR(1) with phi 0.99 and
  0.999. s_v = 0.47 and the mixture weights reproduce the bundled BTC/USDT file's 60-bar log realised
  volatility: sd 0.98 (0.30 of it sampling noise), autocorrelation 0.725 / 0.50 / 0.32 at lags 60 / 200 / 600
  (scratch calib_sv.py; the simulated values are printed below).
* Targets y_t = r_{t+1} + ... + r_{t+h}: overlapping h-bar moves, as the report's.
* Null (criterion 1): two forecasts with mean 0 and sigma_X = c exp(k z_X), z_A and z_B independent unit AR(1)
  (phi 0.995 in the main design), independent of y, k = 0.25 (the newest notebook run's sigma dispersion is
  0.19-0.26). A and B are exchangeable, so E[CRPS_A] = E[CRPS_B] and E[NLL_A] = E[NLL_B] exactly.
* Power (criterion 2): the oracle sigma (the true conditional sd of y_t given the volatility path) against the
  constant c (the unconditional sd of y_t).

Every rule gets the same draws. A rule's two-sided 5% rejection rate under a null is its size; the share of
draws in which it calls the better forecast better (z >= 1.96 on the normal scale) is its power.

How the rule is chosen (written and committed before the first run of this script):

1. It must pass the item's criteria in the main design: size <= 0.08 for CRPS and for NLL, oracle power >= 0.80.
2. It must hold the size where the rule could be tuned to one design: size <= 0.08 in every other size design (h 10
   and 20, n 3000 and 1500, forecasts phi 0.98, one persistent against one independent forecast, independent
   forecasts with and without volatility regimes). Forecasts with phi 0.999 persist about 1,000 bars, so a 7,236-bar
   block holds only a few independent stretches; that design is reported, and a rule closer to 0.05 there is
   preferred, but no rule is ruled out by it alone.
3. Among the rules left: the simplest, in this order: a fixed rule with an exact reference distribution (batch
   means, EWC: a t on known degrees of freedom), then a fixed bandwidth with an approximate critical value
   (fixed-b), then a data-dependent bandwidth. Within one family, the one with the higher power in the trailing-RV,
   noisy-oracle and delta-power designs.

Run:  PYTHONPATH=<checkout>/src python dm_rule_study.py [--draws 400] [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal import lfilter

from neural_trade.evaluation.report import gaussian_crps, gaussian_nll
from neural_trade.metrics.statistics import block_bootstrap_counts

S0 = 0.000637             # sd of a 1-minute log return on the bundled file
SV = 0.47                 # vol of vol (sd of the latent log sigma)
K_SIGMA = 0.25            # sd of a forecast's log sigma
Z95 = 1.959964


# ------------------------------------------------------------------------------------------- the process
def ar1(rng, R, n, phi):
    """[R, n] unit-variance AR(1) started from its stationary distribution (phi 0: white noise)."""
    e = rng.standard_normal((R, n))
    if phi == 0:
        return e
    x0 = rng.standard_normal(R)
    y, _ = lfilter([math.sqrt(1 - phi * phi)], [1.0, -phi], e, axis=1, zi=(phi * x0)[:, None])
    return y


def market(rng, R, n, h, *, sv=SV, prefix=60):
    """(y [R, n], oracle sigma [R, n], constant sigma, trailing-RV60 sigma [R, n], first-bar return [R, n])."""
    m = n + h + prefix
    v = sv * (math.sqrt(0.4) * ar1(rng, R, m, 0.99) + math.sqrt(0.6) * ar1(rng, R, m, 0.999)) if sv else np.zeros((R, m))
    e = rng.standard_t(5, (R, m)) / math.sqrt(5.0 / 3.0)
    sig1 = S0 * np.exp(v)
    r = sig1 * e
    C = np.cumsum(r, axis=1)
    t = np.arange(prefix, prefix + n)                       # decision bars
    y = C[:, t + h] - C[:, t]                              # r[t+1] + ... + r[t+h]
    V = np.cumsum(sig1 ** 2, axis=1)
    oracle = np.sqrt(V[:, t + h] - V[:, t])
    const = math.sqrt(h) * S0 * math.exp(sv * sv)          # sqrt(h E[exp(2v)] s0^2), v ~ N(0, sv^2)
    R2 = np.cumsum(r ** 2, axis=1)
    rv60 = (R2[:, t] - R2[:, t - 60]) / 60.0               # the 60 returns up to and including bar t
    trailing = np.sqrt(h * rv60)
    first = r[:, t + 1]
    return y, oracle, const, trailing, first


def losses(y, sigma, metric):
    fn = gaussian_crps if metric == "crps" else gaussian_nll
    return fn(y, 0.0, np.maximum(sigma, 1e-12))


# ------------------------------------------------------------------------------------------- the rules
def kv_cv(b):
    """Kiefer-Vogelsang (2005) two-sided 5% critical value of the Bartlett fixed-b t statistic."""
    return 1.9600 + 2.9694 * b + 0.4160 * b * b - 0.5324 * b ** 3


def acov(Z):
    """[R, n] autocovariances gamma_k = sum_t z_t z_{t+k} / n of the centred rows of Z (FFT)."""
    n = Z.shape[1]
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(Z, nfft, axis=1)
    return np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :n] / n


def bartlett_lrv(g, S):
    """Bartlett long-run variance g0 + 2 sum_k k(k / S) g_k with k(x) = max(0, 1 - x); S scalar or [R]."""
    R, n = g.shape
    k = np.arange(1, n)[None, :]
    S = np.broadcast_to(np.asarray(S, float).reshape(-1, 1), (R, 1))
    w = np.clip(1.0 - k / S, 0.0, None)
    return g[:, 0] + 2.0 * (w * g[:, 1:]).sum(1)


def t_to_z(t, df):
    """The normal z with the same two-sided p-value as t on df degrees of freedom (sign kept)."""
    if df is None:
        return t
    from scipy.special import ndtri_exp

    logp = stats.t.logsf(np.abs(t), df)
    return np.sign(t) * -ndtri_exp(logp)


class Rule:
    def __init__(self, name, family, doc):
        self.name, self.family, self.doc = name, family, doc

    def z(self, D, h):        # D: [R, n] loss differences (base - model, > 0: the model is better)
        raise NotImplementedError


class NW(Rule):
    """Bartlett, lag = mult x h bars (today's rule at mult 2), normal reference."""

    def __init__(self, mult):
        super().__init__(f"NW lag {mult}h, N(0,1)", "kernel", "today's rule" if mult == 2 else "")
        self.mult = mult

    def z(self, D, h):
        n = D.shape[1]
        Z = D - D.mean(1, keepdims=True)
        lrv = bartlett_lrv(acov(Z), self.mult * h + 1.0)       # weights 1 - k / (L + 1), as long_run_variance
        return D.mean(1) / np.sqrt(lrv / n)


class Andrews(Rule):
    """Bartlett with Andrews' (1991) AR(1) plug-in bandwidth 1.1447 (alpha n)^(1/3), normal reference."""

    def __init__(self, floor_mult=0):
        super().__init__("Andrews AR(1) plug-in" + (f", >= {floor_mult}h" if floor_mult else "") + ", N(0,1)",
                         "kernel", "data-dependent bandwidth")
        self.floor_mult = floor_mult

    def z(self, D, h):
        n = D.shape[1]
        Z = D - D.mean(1, keepdims=True)
        rho = (Z[:, 1:] * Z[:, :-1]).sum(1) / (Z[:, :-1] ** 2).sum(1)
        rho = np.clip(rho, -0.999, 0.999)
        alpha = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
        S = 1.1447 * (alpha * n) ** (1.0 / 3.0)
        S = np.maximum(S, self.floor_mult * h + 1.0)
        self.last_S = S
        return D.mean(1) / np.sqrt(bartlett_lrv(acov(Z), S) / n)


class NW94(Rule):
    """Newey-West (1994) automatic lag for the Bartlett kernel, normal reference."""

    def __init__(self):
        super().__init__("Newey-West 1994 automatic lag, N(0,1)", "kernel", "data-dependent lag")

    def z(self, D, h):
        n = D.shape[1]
        Z = D - D.mean(1, keepdims=True)
        g = acov(Z)
        p = int(4 * (n / 100.0) ** (2.0 / 9.0))
        j = np.arange(1, p + 1)
        s0 = g[:, 0] + 2 * g[:, 1:p + 1].sum(1)
        s1 = 2 * (j * g[:, 1:p + 1]).sum(1)
        gam = 1.1447 * np.abs(s1 / s0) ** (2.0 / 3.0)
        m = np.floor(gam * n ** (1.0 / 3.0))
        self.last_S = m
        return D.mean(1) / np.sqrt(bartlett_lrv(g, m + 1.0) / n)


class FixedB(Rule):
    """Bartlett with bandwidth S = b n and the Kiefer-Vogelsang fixed-b critical value (z scaled by 1.96 / cv)."""

    def __init__(self, b=None, llsw=False):
        name = "LLSW NW: S = 1.3 sqrt(n), fixed-b cv" if llsw else f"fixed-b Bartlett b = {b:g}, KV cv"
        super().__init__(name, "fixed-b", "")
        self.b, self.llsw = b, llsw

    def z(self, D, h):
        n = D.shape[1]
        S = 1.3 * math.sqrt(n) if self.llsw else max(self.b * n, 2 * h + 1.0)
        b = S / n
        Z = D - D.mean(1, keepdims=True)
        t = D.mean(1) / np.sqrt(bartlett_lrv(acov(Z), S) / n)
        return t * Z95 / kv_cv(b)


class EWC(Rule):
    """Equal-weighted cosine: B cosine projections, t on B degrees of freedom (LLSW: B = 0.4 n^(2/3))."""

    def __init__(self, B=None):
        super().__init__("EWC, B = 0.4 n^(2/3), t_B" if B is None else f"EWC, B = {B}, t_B", "series", "")
        self.B = B

    def z(self, D, h):
        n = D.shape[1]
        B = self.B or int(0.4 * n ** (2.0 / 3.0))
        tt = (np.arange(n) + 0.5) / n
        Phi = math.sqrt(2.0) * np.cos(np.pi * np.outer(tt, np.arange(1, B + 1)))   # [n, B]
        Lam = (D - D.mean(1, keepdims=True)) @ Phi / math.sqrt(n)
        omega = (Lam ** 2).mean(1)
        t = math.sqrt(n) * D.mean(1) / np.sqrt(omega)
        return t_to_z(t, B)


class BatchMeans(Rule):
    """K contiguous chunks; t of the K chunk means on K - 1 degrees of freedom (Ibragimov-Mueller 2010)."""

    def __init__(self, K):
        super().__init__(f"batch means K = {K}, t_{K - 1}", "series", "")
        self.K = K

    def z(self, D, h):
        n = D.shape[1]
        K = max(2, min(self.K, n // h))
        edges = np.linspace(0, n, K + 1).round().astype(int)
        m = np.stack([D[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
        t = D.mean(1) / (m.std(1, ddof=1) / math.sqrt(K))
        return t_to_z(t, K - 1)


class MBB(Rule):
    """The module's paired moving-block bootstrap (block_bootstrap_counts, 500 resamples, seed 0): mean / its
    bootstrap standard error, normal reference."""

    def __init__(self, block=None, frac=None):
        label = f"block bootstrap, {block} bars" if block else f"block bootstrap, {frac:g} n bars"
        super().__init__(label + ", N(0,1)", "bootstrap", "")
        self.block, self.frac = block, frac
        self._W = {}

    def z(self, D, h):
        n = D.shape[1]
        block = self.block or int(round(self.frac * n))
        if (n, block) not in self._W:
            self._W[(n, block)] = block_bootstrap_counts(n, block=block)      # the report's own resamples
        W = self._W[(n, block)]
        means = (W @ D.T) / n                                                   # [n_boot, R]
        return D.mean(1) / means.std(0, ddof=1)


RULES = [NW(2), NW(10), Andrews(), Andrews(2), NW94(), MBB(block=80), MBB(frac=0.1),
         FixedB(llsw=True), EWC(), FixedB(0.1), FixedB(0.2), FixedB(1.0), EWC(B=12), EWC(B=8),
         BatchMeans(20), BatchMeans(15), BatchMeans(12), BatchMeans(10), BatchMeans(8), BatchMeans(5)]


# ------------------------------------------------------------------------------------------- the designs
def null_sigma(rng, R, n, h, phi_a=0.995, phi_b=None, sv=SV):
    y, _, const, _, _ = market(rng, R, n, h, sv=sv)
    phi_b = phi_a if phi_b is None else phi_b
    sa = const * np.exp(K_SIGMA * ar1(rng, R, n, phi_a))
    sb = const * np.exp(K_SIGMA * ar1(rng, R, n, phi_b))
    return {m: losses(y, sb, m) - losses(y, sa, m) for m in ("crps", "nll")}


def power_sigma(rng, R, n, h, kind, tau=0.0):
    y, oracle, const, trailing, _ = market(rng, R, n, h)
    if kind == "oracle":
        sa = oracle
    elif kind == "noisy_oracle":
        sa = oracle * np.exp(tau * ar1(rng, R, n, 0.995) - 0.5 * tau * tau)
    else:                                   # trailing 60-bar realised volatility (an rv_gauss-like forecast)
        sa = np.maximum(trailing, 1e-12)
    return {m: losses(y, const, m) - losses(y, sa, m) for m in ("crps", "nll")}


def delta_design(rng, R, n, h, *, null, sv, kappa=0.005, omega=7.0):
    """RMSE / MAE cells. Null: two independent persistent delta forecasts (AR(1) 0.995, sd 0.1 c). Power: a
    forecast kappa x (the next bar's return + omega x S0 independent noise) against the zero prediction: a weak edge
    (about z 2.7 for an efficient test at n 7236 with constant volatility, by hand)."""
    y, _, const, _, first = market(rng, R, n, h, sv=sv)
    if null:
        da = 0.1 * const * ar1(rng, R, n, 0.995)
        db = 0.1 * const * ar1(rng, R, n, 0.995)
    else:
        da, db = kappa * (first + omega * S0 * rng.standard_normal(first.shape)), np.zeros_like(y)
    return {"rmse": (y - db) ** 2 - (y - da) ** 2, "mae": np.abs(y - db) - np.abs(y - da)}


def direction_null(rng, R, n, h, deadband_share=0.26):
    """Brier / accuracy cells: two independent persistent P(up) forecasts; bars inside the deadband are NaN."""
    y, _, const, _, _ = market(rng, R, n, h)
    db = np.quantile(np.abs(y), deadband_share)
    lab = (y > 0).astype(float)
    mask = np.abs(y) > db
    pa = 1 / (1 + np.exp(-0.2 * ar1(rng, R, n, 0.995)))
    pb = 1 / (1 + np.exp(-0.2 * ar1(rng, R, n, 0.995)))
    brier = (pb - lab) ** 2 - (pa - lab) ** 2
    acc = ((pb > 0.5) != (lab > 0.5)).astype(float) - ((pa > 0.5) != (lab > 0.5)).astype(float)
    return {"brier": np.where(mask, brier, np.nan), "acc": np.where(mask, acc, np.nan)}


SIZE_DESIGNS = [
    # (key, label, n, h, kwargs)
    ("main", "main: n 7236, h 15, phi 0.995", 7236, 15, {}),
    ("h10", "h 10", 7236, 10, {}),
    ("h20", "h 20", 7236, 20, {}),
    ("n3000", "n 3000 (n_eff 200), h 15", 3000, 15, {}),
    ("n1500", "n 1500 (n_eff 100), h 15", 1500, 15, {}),
    ("phi98", "forecasts phi 0.98", 7236, 15, {"phi_a": 0.98}),
    ("phi999", "forecasts phi 0.999", 7236, 15, {"phi_a": 0.999}),
    ("onesided", "A phi 0.995 vs B independent (same marginal)", 7236, 15, {"phi_a": 0.995, "phi_b": 0.0}),
    ("iid_fc", "independent forecasts (phi 0), vol regimes on", 7236, 15, {"phi_a": 0.0}),
    ("iid_all", "independent forecasts, constant vol (overlap only)", 7236, 15, {"phi_a": 0.0, "sv": 0.0}),
]
POWER_DESIGNS = [
    ("oracle", "oracle sigma vs constant (criterion 2)", 7236, 15, {"kind": "oracle"}),
    ("oracle_n1500", "oracle vs constant, n 1500", 1500, 15, {"kind": "oracle"}),
    ("trailing", "trailing RV60 sigma vs constant", 7236, 15, {"kind": "trailing"}),
    ("noisy", "noisy oracle (tau 0.55, persistent noise) vs constant", 7236, 15, {"kind": "noisy_oracle", "tau": 0.55}),
]


def rates(Z, two_sided=True):
    Z = np.asarray(Z, float)
    ok = np.isfinite(Z)
    hit = (np.abs(Z) >= Z95) if two_sided else (Z >= Z95)
    return float(hit[ok].mean()), int(ok.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--seed", type=int, default=127)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--only", default="", help="comma-separated design keys (default: all)")
    args = ap.parse_args(argv)
    R = args.draws
    only = set(filter(None, args.only.split(",")))
    out = {"draws": R, "seed": args.seed, "rules": [r.name for r in RULES], "size": {}, "power": {}, "other_cells": {}}
    t0 = time.time()

    # the process against the real file's facts
    rng = np.random.default_rng(args.seed)
    y, *_ = market(rng, 4, 40_000, 1, prefix=60)
    r1 = y                                                    # h = 1: single-bar returns
    lrv = []
    for row in r1:
        rv = np.convolve(row ** 2, np.ones(60) / 60, mode="valid")
        lrv.append(np.log(rv))
    lrv = np.stack(lrv)

    def acf(x, k):
        x = x - x.mean(1, keepdims=True)
        return float(np.mean((x[:, k:] * x[:, :-k]).sum(1) / (x * x).sum(1)))

    out["process_check"] = {"sd_log_rv60": float(lrv.std(1).mean()),
                            **{f"acf_log_rv60_{k}": acf(lrv, k) for k in (60, 200, 600)}}
    print("process: sd log RV60 %.3f (file 0.98); acf 60/200/600: %.3f %.3f %.3f (file 0.725 0.50 0.32)"
          % (out["process_check"]["sd_log_rv60"], *(out["process_check"][f"acf_log_rv60_{k}"] for k in (60, 200, 600))))

    for i, (key, label, n, h, kw) in enumerate(SIZE_DESIGNS):
        if only and key not in only:
            continue
        rng = np.random.default_rng([args.seed, 1, i])
        Ds = null_sigma(rng, R, n, h, **kw)
        res = {}
        for rule in RULES:
            for metric, D in Ds.items():
                res.setdefault(rule.name, {})[metric] = rates(rule.z(D, h))[0]
        out["size"][key] = {"label": label, "n": n, "h": h, "rates": res}
        print(f"[{time.time() - t0:5.1f}s] size {key}")

    for i, (key, label, n, h, kw) in enumerate(POWER_DESIGNS):
        if only and key not in only:
            continue
        rng = np.random.default_rng([args.seed, 2, i])
        Ds = power_sigma(rng, R, n, h, **kw)
        res, med = {}, {}
        for rule in RULES:
            for metric, D in Ds.items():
                z = rule.z(D, h)
                res.setdefault(rule.name, {})[metric] = rates(z, two_sided=False)[0]
                med.setdefault(rule.name, {})[metric] = float(np.median(z))
        out["power"][key] = {"label": label, "n": n, "h": h, "rates": res, "median_z": med}
        print(f"[{time.time() - t0:5.1f}s] power {key}")

    # the other DM cells (rmse, mae with persistent forecasts; brier, acc with the deadband's NaN), today's rule
    # and the chosen one through the production function (NaN keeps its place in time)
    from neural_trade.metrics import statistics as ST

    def prod(D, h, **kw):
        return np.array([np.nan if (z := ST.dm_z(np.zeros(D.shape[1]), d, h, **kw)) is None else z for d in D])

    other = {}
    for i, (key, label, build) in enumerate([
            ("delta_null", "RMSE / MAE null: two persistent delta forecasts, vol regimes",
             lambda rng: delta_design(rng, R, 7236, 15, null=True, sv=SV)),
            ("delta_power_iid", "RMSE / MAE power: a weak delta edge, constant vol (independent errors)",
             lambda rng: delta_design(rng, R, 7236, 15, null=False, sv=0.0)),
            ("delta_power_sv", "RMSE / MAE power: the same weak delta edge, vol regimes",
             lambda rng: delta_design(rng, R, 7236, 15, null=False, sv=SV)),
            ("direction_null", "Brier / accuracy null: two persistent P(up), deadband NaN",
             lambda rng: direction_null(rng, R, 7236, 15))]):
        if only and key not in only:
            continue
        rng = np.random.default_rng([args.seed, 3, i])
        Ds = build(rng)
        two = "null" in key
        res = {}
        for metric, D in Ds.items():
            res.setdefault("today (NW lag 2h)", {})[metric] = rates(prod(D, 15, lag=2 * 15), two)[0]
            res.setdefault("dm_z default (this code)", {})[metric] = rates(prod(D, 15), two)[0]
            if not np.isnan(D).any():                 # the vectorised rules take no NaN (the deadband's cells)
                for rule in RULES:
                    res.setdefault(rule.name, {})[metric] = rates(rule.z(D, 15), two)[0]
        other[key] = {"label": label, "two_sided": two, "rates": res}
        print(f"[{time.time() - t0:5.1f}s] other {key}")
    out["other_cells"] = other
    out["seconds"] = round(time.time() - t0, 1)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "dm_rule_study.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = to_markdown(out)
    (Path(args.out) / "dm_rule_study.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def to_markdown(out):
    R = out["draws"]
    se = math.sqrt(0.05 * 0.95 / R)
    L = [f"# NT-127: size and power of Diebold-Mariano rules ({R} draws per design, seed {out['seed']})", "",
         f"Size: two-sided 5% rejection rate under the null (Monte Carlo sd {se:.3f} at a true 0.05; criterion 1 "
         "needs <= 0.08 for CRPS and NLL in the main design). Power: share of draws with z >= 1.96 for the better "
         "forecast. Each cell: CRPS / NLL.", ""]
    pc = out.get("process_check") or {}
    if pc:
        L += [f"Process check: sd of log RV60 {pc['sd_log_rv60']:.3f} (file 0.98); acf at 60 / 200 / 600 bars "
              f"{pc['acf_log_rv60_60']:.3f} / {pc['acf_log_rv60_200']:.3f} / {pc['acf_log_rv60_600']:.3f} "
              "(file 0.725 / 0.50 / 0.32).", ""]
    keys = list(out["size"])
    L += ["## Size (CRPS / NLL)", "", "| rule | " + " | ".join(out["size"][k]["label"] for k in keys) + " |",
          "|---|" + "---|" * len(keys)]
    for rule in out["rules"]:
        cells = [f"{out['size'][k]['rates'][rule]['crps']:.3f} / {out['size'][k]['rates'][rule]['nll']:.3f}" for k in keys]
        L.append(f"| {rule} | " + " | ".join(cells) + " |")
    pk = list(out["power"])
    L += ["", "## Power (CRPS / NLL; median z in brackets)", "",
          "| rule | " + " | ".join(out["power"][k]["label"] for k in pk) + " |", "|---|" + "---|" * len(pk)]
    for rule in out["rules"]:
        cells = []
        for k in pk:
            p, m = out["power"][k]["rates"][rule], out["power"][k]["median_z"][rule]
            cells.append(f"{p['crps']:.3f} / {p['nll']:.3f} [{m['crps']:.1f} / {m['nll']:.1f}]")
        L.append(f"| {rule} | " + " | ".join(cells) + " |")
    if out.get("other_cells"):
        L += ["", "## The other DM cells", ""]
        for key, blk in out["other_cells"].items():
            L += [f"### {blk['label']} ({'two-sided size' if blk['two_sided'] else 'power, z >= 1.96'})", "",
                  "| rule | " + " | ".join(next(iter(blk["rates"].values()))) + " |",
                  "|---|" + "---|" * len(next(iter(blk["rates"].values())))]
            for rule, per in blk["rates"].items():
                L.append(f"| {rule} | " + " | ".join(f"{v:.3f}" for v in per.values()) + " |")
            L.append("")
    L += ["", f"Wall time {out.get('seconds')} s."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
