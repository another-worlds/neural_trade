"""NT-127, after the pre-registered study: a minimum chunk length for the batch-means Diebold-Mariano test.

Why this script exists (written and committed before its first run):

dm_rule_study.py (committed before its run, 5363dda9) found no rule that passed its selection rule 2. Batch means
with K = 10 chunks passed the item's criteria in the main design (size 0.050 / 0.033, oracle power 0.980 / 0.935)
but over-rejected on shorter blocks: 0.090 / 0.100 at n 3,000 and 0.185 / 0.180 at n 1,500. K = 5 held the size
there (0.060 / 0.058 and 0.077 / 0.085) but its oracle power in the main design, 0.877 / 0.805, sits on the 0.80
line of criterion 2. Across the study's rows the size follows the chunk length more than the number of chunks:
about 0.18 at 150-bar chunks, 0.08-0.10 at 300-375 bars, at most 0.06 from 600 bars up. So the rule chosen after the
study keeps K = 10 where the chunks are long enough and cuts fewer, longer chunks on a shorter block:

    K = min(10, n // max(720, h)); no z when K < 2 (a block under 1,440 scored bars).

720 bars (12 hours of 1-minute bars) is the shortest chunk the study's rows support with some margin; at the
reference block (7,236 bars) the rule is K = 10, the study's row. This choice was made after seeing the study's
results, so it is checked here on new draws (seed 1270, streams the study never used), at block lengths the study
did not have (2,200, 4,500, 6,000, 10,000 and 14,800 bars: the engine's out-of-sample blocks are 14,851 minutes).

What the rule must show here (fixed before the run; the rule is not re-tuned on this run's numbers):

A. Size <= 0.08 for CRPS and for NLL at every block length from 1,500 to 14,800 bars (h 15, forecasts phi 0.995),
   and at 7,236 bars with h 10, h 20, forecasts phi 0.98, one persistent against one independent forecast, and
   independent forecasts with and without volatility regimes. Forecasts with phi 0.999 are reported, as in the study.
B. Oracle power >= 0.80 for CRPS and for NLL at 7,236 bars (criterion 2).
C. The production function (neural_trade.metrics.statistics.dm_z) gives the same z as this script's vectorised rule
   on the same draws (max |difference| reported), so the numbers describe the code.

Reported beside it, for the same draws: today's rule (Bartlett lag 2h, normal reference) and batch means with a fixed
K of 10 and of 5; power at other block lengths, for the trailing-RV forecast and for a weak delta edge with
independent errors (where the test must not become useless). A failure of A or B is reported as found.

Run:  PYTHONPATH=<checkout>/src python dm_floor_check.py [--draws 400] [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dm_rule_study as S  # noqa: E402  (the study's process, designs and rules, unchanged)

MIN_CHUNK = 720
K_MAX = 10


class BatchMeansFloor(S.Rule):
    """K = min(K_MAX, n // max(MIN_CHUNK, h)) contiguous chunks (sizes as np.array_split: the first n % K chunks one
    bar longer), t of the chunk means on K - 1 degrees of freedom; NaN (no test) when K < 2."""

    def __init__(self, k_max=K_MAX, min_chunk=MIN_CHUNK):
        super().__init__(f"batch means, K = min({k_max}, n // {min_chunk}) (the rule)", "series", "post hoc")
        self.k_max, self.min_chunk = k_max, min_chunk

    def k(self, n, h):
        return min(self.k_max, n // max(self.min_chunk, h, 1))

    def z(self, D, h):
        R, n = D.shape
        K = self.k(n, h)
        if K < 2:
            return np.full(R, np.nan)
        sizes = [n // K + 1] * (n % K) + [n // K] * (K - n % K)
        edges = np.concatenate([[0], np.cumsum(sizes)])
        m = np.stack([D[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
        t = D.mean(1) / (m.std(1, ddof=1) / math.sqrt(K))
        return S.t_to_z(t, K - 1)


class BatchMeansFixed(BatchMeansFloor):
    def __init__(self, K):
        super().__init__(k_max=K, min_chunk=1)
        self.name = f"batch means, K = {K} fixed"

    def k(self, n, h):
        return max(2, min(self.k_max, n // max(h, 1)))


RULE = BatchMeansFloor()
RULES = [S.NW(2), BatchMeansFixed(10), BatchMeansFixed(5), RULE]

SIZE = [  # (key, label, n, h, kwargs of S.null_sigma)
    ("n1500", "n 1,500", 1500, 15, {}),
    ("n2200", "n 2,200", 2200, 15, {}),
    ("n3000", "n 3,000", 3000, 15, {}),
    ("n4500", "n 4,500", 4500, 15, {}),
    ("n6000", "n 6,000", 6000, 15, {}),
    ("main", "n 7,236 (main)", 7236, 15, {}),
    ("n10000", "n 10,000", 10000, 15, {}),
    ("n14800", "n 14,800", 14800, 15, {}),
    ("h10", "n 7,236, h 10", 7236, 10, {}),
    ("h20", "n 7,236, h 20", 7236, 20, {}),
    ("phi98", "n 7,236, forecasts phi 0.98", 7236, 15, {"phi_a": 0.98}),
    ("onesided", "n 7,236, phi 0.995 vs independent", 7236, 15, {"phi_a": 0.995, "phi_b": 0.0}),
    ("iid_fc", "n 7,236, independent forecasts, vol regimes", 7236, 15, {"phi_a": 0.0}),
    ("iid_all", "n 7,236, independent forecasts, constant vol", 7236, 15, {"phi_a": 0.0, "sv": 0.0}),
    ("phi999", "n 7,236, forecasts phi 0.999 (reported)", 7236, 15, {"phi_a": 0.999}),
    ("phi999_n14800", "n 14,800, forecasts phi 0.999 (reported)", 14800, 15, {"phi_a": 0.999}),
]
ACCEPT_SIZE = [k for k, *_ in SIZE if not k.startswith("phi999")]
POWER = [  # (key, label, n, h, kwargs of S.power_sigma)
    ("oracle_n1500", "oracle vs constant, n 1,500", 1500, 15, {"kind": "oracle"}),
    ("oracle_n3000", "oracle vs constant, n 3,000", 3000, 15, {"kind": "oracle"}),
    ("oracle_n4500", "oracle vs constant, n 4,500", 4500, 15, {"kind": "oracle"}),
    ("oracle", "oracle vs constant, n 7,236 (criterion 2)", 7236, 15, {"kind": "oracle"}),
    ("oracle_n14800", "oracle vs constant, n 14,800", 14800, 15, {"kind": "oracle"}),
    ("trailing", "trailing RV60 vs constant, n 7,236", 7236, 15, {"kind": "trailing"}),
    ("trailing_n14800", "trailing RV60 vs constant, n 14,800", 14800, 15, {"kind": "trailing"}),
]
DELTA = [  # (key, label, n, sv): a weak delta edge against the zero prediction (S.delta_design, power)
    ("delta_iid", "weak delta edge, constant vol, n 7,236", 7236, 0.0),
    ("delta_iid_n3000", "weak delta edge, constant vol, n 3,000", 3000, 0.0),
    ("delta_sv", "weak delta edge, vol regimes, n 7,236", 7236, S.SV),
]


def rate(z, two_sided):
    z = np.asarray(z, float)
    ok = np.isfinite(z)
    if not ok.any():
        return None, 0.0
    hit = (np.abs(z) >= S.Z95) if two_sided else (z >= S.Z95)
    return float(hit[ok].mean()), float(ok.mean())


def prod_z(D, h):
    from neural_trade.metrics.statistics import dm_z
    return np.array([np.nan if (z := dm_z(np.zeros(D.shape[1]), d, h)) is None else z for d in D])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1270)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args(argv)
    R, t0 = args.draws, time.time()
    out = {"draws": R, "seed": args.seed, "rule": RULE.name, "rules": [r.name for r in RULES],
           "size": {}, "power": {}, "delta": {}, "prod_check": {}}

    for i, (key, label, n, h, kw) in enumerate(SIZE):
        rng = np.random.default_rng([args.seed, 11, i])
        Ds = S.null_sigma(rng, R, n, h, **kw)
        res = {}
        for rule in RULES:
            for metric, D in Ds.items():
                r, share = rate(rule.z(D, h), True)
                res.setdefault(rule.name, {})[metric] = r
        if key in ("main", "n3000", "n2200", "n1500"):
            gaps = []
            for metric, D in Ds.items():
                a, b = prod_z(D, h), RULE.z(D, h)
                both = np.isfinite(a) & np.isfinite(b)
                gaps.append(float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
                assert (np.isfinite(a) == np.isfinite(b)).all(), (key, metric)
            out["prod_check"][key] = max(gaps)
        out["size"][key] = {"label": label, "n": n, "h": h, "K": RULE.k(n, h), "rates": res}
        print(f"[{time.time() - t0:6.1f}s] size {key}: K {RULE.k(n, h)}  " + "  ".join(
            f"{r}: {v['crps']} / {v['nll']}" for r, v in res.items()), flush=True)

    for i, (key, label, n, h, kw) in enumerate(POWER):
        rng = np.random.default_rng([args.seed, 12, i])
        Ds = S.power_sigma(rng, R, n, h, **kw)
        res = {}
        for rule in RULES:
            for metric, D in Ds.items():
                z = rule.z(D, h)
                r, _ = rate(z, False)
                res.setdefault(rule.name, {})[metric] = r
                res[rule.name][metric + "_median_z"] = float(np.nanmedian(z)) if np.isfinite(z).any() else None
        out["power"][key] = {"label": label, "n": n, "h": h, "K": RULE.k(n, h), "rates": res}
        print(f"[{time.time() - t0:6.1f}s] power {key}", flush=True)

    for i, (key, label, n, sv) in enumerate(DELTA):
        rng = np.random.default_rng([args.seed, 13, i])
        Ds = S.delta_design(rng, R, n, 15, null=False, sv=sv)
        res = {}
        for rule in RULES:
            for metric, D in Ds.items():
                res.setdefault(rule.name, {})[metric] = rate(rule.z(D, 15), False)[0]
        out["delta"][key] = {"label": label, "n": n, "K": RULE.k(n, 15), "rates": res}
        print(f"[{time.time() - t0:6.1f}s] delta {key}", flush=True)

    # the verdict against A, B and C
    worst = {k: max(v for v in out["size"][k]["rates"][RULE.name].values() if v is not None) for k in ACCEPT_SIZE}
    a_ok = all(v <= 0.08 for v in worst.values())
    pw = out["power"]["oracle"]["rates"][RULE.name]
    b_ok = pw["crps"] >= 0.80 and pw["nll"] >= 0.80
    c_gap = max(out["prod_check"].values())
    out["verdict"] = {"A_size_ok": a_ok, "A_worst": worst, "B_power_ok": b_ok, "B_power": [pw["crps"], pw["nll"]],
                      "C_max_abs_diff": c_gap}
    out["seconds"] = round(time.time() - t0, 1)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "dm_floor_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = to_markdown(out)
    (Path(args.out) / "dm_floor_check.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cell(v):
    return "no test" if v is None else f"{v:.3f}"


def to_markdown(out):
    R = out["draws"]
    L = [f"# NT-127: the minimum chunk length, checked on new draws ({R} draws per design, seed {out['seed']})", "",
         f"The rule: {out['rule']}; no z when K < 2. Chosen after dm_rule_study.md; the requirements A-C are in "
         "dm_floor_check.py's docstring, committed before this run. Size: two-sided 5% rejection rate under the null "
         f"(Monte Carlo sd {math.sqrt(0.05 * 0.95 / R):.3f} at a true 0.05). Power: share with z >= 1.96. Each cell: "
         "CRPS / NLL.", ""]
    v = out["verdict"]
    L += [f"- A (size <= 0.08 in every design but phi 0.999): {'met' if v['A_size_ok'] else 'NOT met'}; worst per "
          "design: " + ", ".join(f"{k} {x:.3f}" for k, x in v["A_worst"].items()),
          f"- B (oracle power >= 0.80 at n 7,236): {'met' if v['B_power_ok'] else 'NOT met'} "
          f"({v['B_power'][0]:.3f} / {v['B_power'][1]:.3f})",
          f"- C (the production dm_z equals the vectorised rule): max |z difference| {v['C_max_abs_diff']:.2e}", ""]
    for title, blk in (("Size", out["size"]), ("Power: sigma forecasts", out["power"])):
        L += [f"## {title}", "", "| design | K of the rule | " + " | ".join(out["rules"]) + " |",
              "|---|---|" + "---|" * len(out["rules"])]
        for key, d in blk.items():
            cells = []
            for rule in out["rules"]:
                r = d["rates"][rule]
                cell = f"{_cell(r['crps'])} / {_cell(r['nll'])}"
                if "crps_median_z" in r and r["crps_median_z"] is not None:
                    cell += f" [{r['crps_median_z']:.1f} / {r['nll_median_z']:.1f}]"
                cells.append(cell)
            L.append(f"| {d['label']} | {d['K']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Power: a weak delta edge (RMSE / MAE)", "", "| design | K of the rule | " + " | ".join(out["rules"]) + " |",
          "|---|---|" + "---|" * len(out["rules"])]
    for key, d in out["delta"].items():
        L.append(f"| {d['label']} | {d['K']} | " + " | ".join(
            f"{_cell(d['rates'][r]['rmse'])} / {_cell(d['rates'][r]['mae'])}" for r in out["rules"]) + " |")
    L += ["", f"Wall time {out['seconds']} s."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
