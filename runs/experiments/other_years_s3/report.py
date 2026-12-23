"""other_years_s3: the tests of SPEC.md. Written before any cell of the study ran; made stricter while the pilot was training, before any score (SPEC.md, "Corrections before any score").

python report.py selftest -> the same code on a stored Binance cell, against numbers that earlier studies stored for it
python report.py check    -> which cells are there, whether their minutes and closes are the planned ones and whether the engine's own numbers agree; differences only, no score
python report.py          -> out/scores.json, out/report.{json,txt}; a verdict only with all 15 cells
"""
import glob
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from scipy.stats import t as student  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, WT, MAIN = HERE.parent, HERE.parents[2], Path("D:/Разобрать/nt/neural_trade")
OOS, LAY, TRAIN, H, DB = 14851, 103437, 43200, (10, 15, 20), 5e-4
EFFECT, RAIL, EQUAL = dict(V1=.005, V2=.002), .002, .004


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


sys.path.insert(0, str(EXP / "ind_skip_s2"))
C, S1 = module(EXP / "har_plus_s1/run.py", "har_plus_run"), module(EXP / "ind_skip_s2/stage1.py", "ind_skip_stage1")   # HAR as the project serves it; the network's logistic start


def auc(ret, s):
    m = np.abs(ret) > DB
    r, up = rankdata(s[m]), ret[m] > 0
    n1, n0 = up.sum(), (~up).sum()
    return float((r[up].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cell(d, market, first, s, csv):
    """One trained network on one block: three variances and the direction. ``first``: where the cell's file begins in the market's arrays; ``s``: the first scored minute there."""
    M, res = C.load(market), json.load(open(d / "result.json", encoding="utf-8"))
    o, c = ({k: v for k, v in np.load(d / f"predictions_{q}.npz", allow_pickle=True).items()} for q in ("oos", "cal"))
    te, ca, tr = o["extra__anchor_bar"] + first, c["extra__anchor_bar"] + first, np.arange(s - LAY, s - LAY + TRAIN)
    close = np.asarray(M["close"][:max(te[-1], ca[-1]) + 30], float)
    ahead = lambda i, h, wait=0: close[i + wait + h] - close[i + wait]  # noqa: E731
    off = dict(rows=int(te[0] != s or te[-1] != s + OOS - 1 or len(te) != OOS or ca[0] != s - 30079 or ca[-1] != s - 80), close=float(np.abs(close[te] / o["last_close"] - 1).max()),
               move=float(max(np.abs(ahead(te, h) - o["y"][:, j]).max() / close[s] for j, h in enumerate(H))), usable=float(np.asarray(M["ok"][te]).mean()))
    Rc, Rt = C.raw(M, ca), C.raw(M, te)
    g = C.fit("served", M, ca, Rc)
    hc, ho = g(Rc) * c["last_close"][:, None], g(Rt) * o["last_close"][:, None]
    out = dict(none=[], scale=[], har=[], k=[], hold={}, crps={}, centred=dict(none=[], scale=[], har=[]))
    held, off["har"], off["net"], off["auc"] = {a: [] for a in ("none", "scale", "har")}, 0.0, 0.0, 0.0
    off["no_har"] = int(any(f"baseline/har/h{j}/variance/crps" not in res["scores"] for j in range(3)))                 # without the engine's own HAR there is nothing to compare with: said, not passed over
    for j, h in enumerate(H):
        y, dtr = o["y"][:, j], ahead(tr, h)
        c0 = float(np.mean(C.crps(y - dtr.mean(), np.full(len(y), dtr.std()))))
        so, sc = (np.sqrt(q[f"variance_scaled__h{j}"]) * float(q["pred_scale"]) for q in (o, c))
        k, k_har = C.fit_k(c["y"][:, j], sc), C.fit_k(c["y"][:, j], hc[:, j])
        yd, kd = y - o[f"delta__h{j}"], C.fit_k(c["y"][:, j] - c[f"delta__h{j}"], sc)          # beside the rules: both centred on the forecast of the move, as the network is served
        for a, x in (("none", so), ("scale", kd * so), ("har", k_har * ho[:, j])):
            out["centred"][a].append(1 - float(np.mean(C.crps(yd, x))) / c0)
        for a, x in (("none", so), ("scale", k * so), ("har", k_har * ho[:, j])):
            z = float(np.mean(C.crps(y, x)))
            out[a].append(1 - z / c0)
            out["crps"].setdefault(a, []).append(z)
            held[a].append([float(np.mean(np.abs(y) <= q * x)) for q in (1.6448536, 2.5758293)])
        out["k"].append(float(k))
        e = res["scores"]
        if f"baseline/har/h{j}/variance/crps" in e:                          # the engine reports HAR since NT-309
            off["har"] = max(off["har"], abs(out["crps"]["har"][-1] / e[f"baseline/har/h{j}/variance/crps"] - 1))
        off["net"] = max(off["net"], abs(float(np.mean(C.crps(y - o[f"delta__h{j}"], so))) / e[f"h{j}/variance/crps"] - 1))             # the engine centres the network's CRPS on its forecast of the move
        off["auc"] = max(off["auc"], abs(auc(y / o["last_close"], o[f"direction_prob_calibrated__h{j}"]) - e[f"h{j}/direction/auc"]))
    out["hold"] = held
    # direction: the network, the logistic on 8 returns that it starts from, and the logistic on 19 indicators, all from the same 30 training days
    lo_ = s - LAY - 200
    f = pd.read_csv(csv, usecols=["open", "high", "low", "close", "volume"], skiprows=range(1, lo_ - first + 1), nrows=s + OOS + 60 - lo_)
    p = {k: f[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    X8, X19 = S1.trailing(p["close"]), S1.indicators(p["open"], p["high"], p["low"], p["close"], p["volume"])
    out["auc"], out["auc_later"], out["like_start"] = {}, {}, []
    zs = {"network": [np.log(q) - np.log1p(-q) for q in (np.clip(o[f"direction_prob__h{j}"].astype(float), 1e-7, 1 - 1e-7) for j in range(3))]}
    for name, X in (("start", X8), ("indicators", X19)):
        a, b = tr - lo_, te - lo_
        m, sd = X[a].mean(0), np.maximum(X[a].std(0), 1e-3)
        zs[name] = []
        for h in H:
            r = ahead(tr, h) / close[tr]
            q = np.abs(r) > DB
            w = S1.newton(((X[a] - m) / sd)[q], (r[q] > 0).astype(float), S1.L2)
            zs[name].append((X[b] - m) / sd @ w[:-1])
    for name, z in zs.items():
        out["auc"][name] = [auc(ahead(te, h) / close[te], z[j]) for j, h in enumerate(H)]
        out["auc_later"][name] = [auc(ahead(te, h, 1) / close[te + 1], z[j]) for j, h in enumerate(H)]
    out["like_start"] = [float(spearmanr(zs["network"][j], zs["start"][j])[0]) for j in range(3)]
    q = {k.removeprefix("backtest/"): float(v) for k, v in res["scores"].items() if k.startswith("backtest/") and isinstance(v, (int, float))}
    out["money"] = {k: q[k] for k in ("total_return", "n_trades", "gross_edge_per_trade_bps", "turnover", "buy_and_hold/total_return", "random_same_freq/percentile_total_return")}
    return out, off


def ci(d, alpha=.05):
    d = np.asarray(d, float)
    w = student.ppf(1 - alpha / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), lo=float(d.mean() - w), hi=float(d.mean() + w), sd=float(d.std(ddof=1)), up=int((d > 0).sum()), n=len(d), worst=float(d.min()), level=1 - alpha)


def even(c, effect):
    """The largest common correlation of the block differences at which the lower bound still reaches ``effect`` (D-090)."""
    q = (c["mean"] - effect) / (c["mean"] - c["lo"])
    return float((q * q - 1) / (q * q + c["n"] - 1)) if q > 1 else None


def selftest():
    F, csv = json.load(open(EXP / "seriesnet_s1/folds.json", encoding="utf-8"))["A"]["-6"], "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
    d = Path(glob.glob(str(MAIN / "runs/scenarios/funnel_night_v1_screen/*-hygiene__f-6__s0-*"))[0])
    out, off = cell(d, "binance", 0, F["oos"][0], csv)
    off2 = cell(Path(glob.glob(str(WT / "runs/scenarios/ind_skip_s2/*-control_A__f-6__s0-*"))[0]), "binance", 0, F["oos"][0], csv)[1]                      # trained today: the engine's own HAR is there
    old, st = json.load(open(EXP / "deep_history_s1/out/extra.json", encoding="utf-8"))["size"]["A-6"], json.load(open(EXP / "ind_skip_s2/out/stage1.json", encoding="utf-8"))["A-6"]
    gap = {"as served": out["none"][1] - old["network as served"], "one scale": out["scale"][1] - old["network, one scale"], "HAR": out["har"][1] - old["HAR"],
           "start": max(abs(a - b) for a, b in zip(out["auc"]["start"], st["trailing 8 (today)"])), "indicators": max(abs(a - b) for a, b in zip(out["auc"]["indicators"], st["indicators 19"])),
           "network": max(abs(a - b) for a, b in zip(out["auc"]["network"], st["default network"]))}
    print("differences from the stored numbers of A-6:", {k: f"{v:+.1e}" for k, v in gap.items()})
    for x in (off, off2):
        print("against the engine's own numbers:", {k: f"{v:.1e}" for k, v in x.items()})
    fine = all(x["rows"] == 0 and max(x["close"], x["move"], x["har"], x["net"]) < 1e-6 and x["auc"] < 1e-9 for x in (off, off2)) and off["no_har"] == 1 and off2["no_har"] == 0
    return 0 if max(abs(v) for v in gap.values()) < 1e-5 and fine else 1


NONE = "not there"
OWN = ("MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR")                          # the run's own files
FREE = ("CSV_PATH", "FOLD_STARTS", "SEED") + OWN                             # what may differ between the cells


def odd(d, f, first):
    """What differs from the plan in how a cell was trained: every setting of the project's defaults and of the cell's file, every other setting against the first cell, the code, the training minutes."""
    cfg, spec = (yaml.safe_load(open(q, encoding="utf-8")) for q in (d / "config.yaml", HERE / f"cell_specs/b{f['block']}.yaml"))
    want = {**yaml.safe_load(open(WT / "configs/default.yaml", encoding="utf-8")), **spec["overrides"], "SEED": f["seed"], "FOLD_INDEX": -2}
    same = lambda a, b: a == b or str(a) == str(b) or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b))  # noqa: E731
    out = [f"{k} is {cfg.get(k)!r}, planned {v!r}" for k, v in want.items() if v is not None and k not in OWN and not same(cfg.get(k), v)]
    sha = json.load(open(d / "env.json", encoding="utf-8"))["git"].split("-")[0]
    tree = subprocess.run(["git", "-C", str(WT), "rev-parse", f"{sha}:src"], capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "-C", str(WT), "status", "--porcelain", "--", "src", "configs/default.yaml"], capture_output=True, text=True).stdout.strip()
    if first:
        out += [f"{k} is {cfg.get(k, NONE)!r}, in the first cell {first[0].get(k, NONE)!r}" for k in sorted(set(cfg) | set(first[0])) if k not in FREE and cfg.get(k, NONE) != first[0].get(k, NONE)]
        out += [] if tree == first[1] else [f"other code: src {tree[:8]}, in the first cell {first[1][:8]}"]
    out += [f"changed files: {changed}"] if changed or not tree else []
    b, minute = json.load(open(d / "meta.json", encoding="utf-8"))["blocks"]["train"], np.load(C.DEEP / "bitstamp/minute.npy", mmap_mode="r")
    day = lambda i: pd.Timestamp(int(minute[i]) * 60, unit="s")  # noqa: E731
    t0 = pd.Timestamp(b["first_timestamp"]).tz_localize(None)
    out += [] if b["n"] == TRAIN and t0 == day(f["oos"] - LAY) else [f"trained on {b['n']} minutes from {t0}, planned {TRAIN} from {day(f['oos'] - LAY)}"]
    return out, (cfg, tree)


def main(check):
    R, problems, first = {}, [], None
    for f in json.load(open(HERE / "folds.json", encoding="utf-8")):
        k = f"b{f['block']}"
        mode = yaml.safe_load(open(HERE / f"cell_specs/{k}.yaml", encoding="utf-8"))["overrides"]["DETERMINISTIC_GRU"]                  # the pilot of b182 was trained in the other mode and is no cell of the study
        ds = [Path(p) for p in sorted(glob.glob(str(WT / f"runs/scenarios/other_years_s3/*-{k}__f-2__s{f['seed']}-*"))) if Path(p, "result.json").exists() and json.load(open(Path(p, "result.json"), encoding="utf-8")).get("status") == "done"
              and yaml.safe_load(open(Path(p, "config.yaml"), encoding="utf-8"))["DETERMINISTIC_GRU"] is mode]
        if len(ds) != 1:
            problems.append(f"{k}: {len(ds)} finished cells")
            continue
        strange, mine = odd(ds[0], f, first)
        first = first or mine
        problems += [f"{k}: {q}" for q in strange]
        out, off = cell(ds[0], "bitstamp", f["first"], f["oos"], f["csv"])
        bad = [n for n, v, lim in (("rows", off["rows"], 0), ("close", off["close"], 1e-6), ("move", off["move"], 1e-6), ("auc", off["auc"], 1e-9), ("har", off["har"], 1e-6), ("net", off["net"], 1e-6), ("no_har", off["no_har"], 0)) if v > lim]
        if bad or off["usable"] < 1:
            problems.append(f"{k}: {bad} {({a: float(f'{b:.2g}') for a, b in off.items()})}")
        R[k] = dict(day=f["day"], run=ds[0].name, off=off, **out)
    print(f"{len(R)} of 15 cells; problems: {problems or 'none'}")
    if check:
        return
    K = list(R)
    pick = lambda k, a, j=1: R[k][a][j]  # noqa: E731
    mean3 = lambda k, a, m="auc": float(np.mean(R[k][m][a]))  # noqa: E731
    T = {"V1": ci([pick(k, "har") - pick(k, "none") for k in K], .025), "V2": ci([pick(k, "har") - pick(k, "scale") for k in K], .025),
         "scale - none": ci([pick(k, "scale") - pick(k, "none") for k in K]),
         **{f"har - {b}, both centred on the network's forecast of the move": ci([R[k]["centred"]["har"][1] - R[k]["centred"][b][1] for k in K]) for b in ("none", "scale")}}
    for j, h in enumerate(H):
        T[f"har - none, {h} min"], T[f"har - scale, {h} min"] = ci([pick(k, "har", j) - pick(k, "none", j) for k in K]), ci([pick(k, "har", j) - pick(k, "scale", j) for k in K])
    for m, w in (("auc", "today's move"), ("auc_later", "the later move")):
        T[f"direction, network - its start, {w}"] = ci([mean3(k, "network", m) - mean3(k, "start", m) for k in K])
        T[f"direction, 19 indicators - network, {w}"] = ci([mean3(k, "indicators", m) - mean3(k, "network", m) for k in K])
        T[f"direction, network - 0.5, {w}"] = ci([mean3(k, "network", m) - .5 for k in K])
    out = dict(cells=len(R), problems=problems, tests=T, verdicts={}, level={a: [float(np.mean([pick(k, a, j) for k in K])) for j in range(3)] for a in ("none", "scale", "har")},
               hold={a: np.mean([R[k]["hold"][a] for k in K], 0).round(4).tolist() for a in ("none", "scale", "har")}, k=np.mean([R[k]["k"] for k in K], 0).tolist(),
               like_start=np.mean([R[k]["like_start"] for k in K], 0).tolist())
    n, g = np.array([R[k]["money"]["n_trades"] for k in K]), np.array([R[k]["money"]["gross_edge_per_trade_bps"] for k in K])
    out["money"] = dict(trades_a_day=float(n.mean() / (OOS / 1440)), gross_per_round_trip_bps=float((n * g).sum() / n.sum()), growth_at_zero_cost=ci([R[k]["money"]["total_return"] for k in K]),
                        buy_and_hold=ci([R[k]["money"]["buy_and_hold/total_return"] for k in K]), rank_among_random_entries=float(np.mean([R[k]["money"]["random_same_freq/percentile_total_return"] for k in K])))
    if len(R) == 15 and not problems:
        rail = all(T[f"har - none, {h} min"]["lo"] > -RAIL for h in (10, 20))
        for v in ("V1", "V2"):
            T[v].update(effect=EFFECT[v], break_even_zero=even(T[v], 0.0), break_even_effect=even(T[v], EFFECT[v]))
            out["verdicts"][v] = "confirmed" if T[v]["lo"] >= EFFECT[v] and rail else "har is worse" if T[v]["hi"] <= -EFFECT[v] else "not confirmed"
        D = [T[f"direction, network - its start, {w}"] for w in ("today's move", "the later move")]                      # both: today's move carries the jump of the last price (bounce_audit_s1)
        out["verdicts"].update(rail=rail, D1="equal" if all(d["lo"] > -EQUAL and d["hi"] < EQUAL for d in D) else "not shown equal")
    json.dump(R, open(HERE / "out/scores.json", "w", encoding="utf-8"), indent=0)
    json.dump(out, open(HERE / "out/report.json", "w", encoding="utf-8"), indent=1)
    s = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] up {c['up']}/{c['n']}, worst {c['worst']:+.4f}, sd {c['sd']:.4f}"  # noqa: E731
    L = [f"{k}: {v}" for k, v in out["verdicts"].items()] or [f"no verdict: {len(R)} of 15 cells, problems {problems}"]
    L += ["", *(f"{k:62} {s(v)}" + (f"  ({100 * v['level']:.1f} %; break-even correlation {v.get('break_even_zero')} / {v.get('break_even_effect')})" if k in ("V1", "V2") else "") for k, v in T.items()), ""]
    L += [f"level, CRPSS at 10, 15, 20 min, {a:6}" + " ".join(f"{x:.4f}" for x in v) + "; central 90 and 99 % hold at 15 min " + " ".join(f"{100 * x:.1f}" for x in out["hold"][a][1]) for a, v in out["level"].items()]
    L += [f"the head's scale {[round(x, 3) for x in out['k']]}; rank correlation of the network's logit with its start {[round(x, 3) for x in out['like_start']]}", json.dumps(out["money"])]
    L += ["", "block, day, CRPSS at 15 min none / scale / har, AUC network / start / 19 indicators (mean of three horizons), growth at zero cost"]
    L += [f"{k} {R[k]['day']}  {pick(k, 'none'):.4f} {pick(k, 'scale'):.4f} {pick(k, 'har'):.4f}  {mean3(k, 'network'):.4f} {mean3(k, 'start'):.4f} {mean3(k, 'indicators'):.4f}  {100 * R[k]['money']['total_return']:+.1f} %" for k in K]
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    (HERE / "out").mkdir(exist_ok=True)
    if sys.argv[1:] == ["selftest"]:
        sys.exit(selftest())
    main(sys.argv[1:] == ["check"])
