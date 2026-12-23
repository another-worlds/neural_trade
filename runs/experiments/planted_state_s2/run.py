"""planted_state_s2: see SPEC.md. python run.py refs -> out/refs.json (no network); python run.py cells -> cell_specs/ and the lines for the queue; python run.py report -> out/report.{json,txt}"""
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, WT = HERE.parent, HERE.parents[2]
DATA = Path("D:/Разобрать/nt/nt_hyp_data/planted")
CELLS = {-9: 12, -7: 13, -5: 14, -3: 15}                          # fold: seed
NAMES = ("oracle", "start", "signed", "formula", "trees")
PEN = (.1, 1.0, 10.0, 100.0, 1000.0)
BLOCK, DRAWS = 240, 2000


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def old_cell(f):
    """A finished cell of planted_indicator_v1 on the same fold: its blocks are those of the new cells."""
    return next((WT / "runs/scenarios/planted_indicator_v1").glob(f"*default_X20__f{f}__*/meta.json")).parent


def rows(d, name):
    b = json.load(open(d / "meta.json", encoding="utf-8"))["blocks"][name]
    return np.arange(b["start"] + 59, b["start"] + 59 + b["n"])


def refs():
    """Learners on the network's thirty training days; a penalty is chosen on its validation block."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    V = module(EXP / "even_s1/run.py", "even_run")
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    V.R.ME.setup()                                                 # low priority, the slow cores
    t = pd.read_csv(DATA / "S20.csv")
    M = V.R.market({f"x_{k}": t[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}, "x", t["timestamp"][0])
    c, a, b, w, pool, out = M["c"], M["A"], M["B"], np.load(DATA / "S20_oracle.npy").astype(float), ThreadPoolExecutor(6), {}
    ret = r.S1.trailing(c)
    for f in CELLS:
        tr, va, te = (rows(old_cell(f), n) for n in ("train", "val", "test"))
        assert np.array_equal(te, np.load(EXP / "planted_indicator_v1/ref_scores" / f"X20_f{f}.npz")["anchor"]) and tr[-1] + 20 < va[0] and va[-1] + 20 < te[0]
        y = c[tr + 16] / c[tr + 1] - 1
        fit, sign = tr[np.abs(y) > 5e-4], np.sign(y[np.abs(y) > 5e-4])
        F = V.Odd(a[tr], b[tr])
        X, S = F(a[fit], b[fit]), {"oracle": w[te]}
        for name, k in (("signed", 29), ("formula", 435)):
            W = np.column_stack([V.solve(X[:, :k].T @ X[:, :k], X[:, :k].T @ sign, len(sign), e) for e in PEN])
            j = int(np.argmax(V.L.aucs(pool, c, va, F(a[va], b[va])[:, :k] @ W)[0]))
            S[name] = F(a[te], b[te])[:, :k] @ W[:, j]
            S[f"{name}, penalty"] = PEN[j]
        g = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=5.0, random_state=0).fit(np.hstack([a[fit], b[fit]]), sign > 0)
        S["trees"] = g.decision_function(np.hstack([a[te], b[te]]))
        mu, sd = ret[tr].mean(0), np.maximum(ret[tr].std(0), 1e-3)
        v = c[tr + 15] / c[tr] - 1
        q = r.S1.newton(((ret[tr] - mu) / sd)[np.abs(v) > 5e-4], (v[np.abs(v) > 5e-4] > 0).astype(float), r.S1.L2)
        S["start"] = (ret[te] - mu) / sd @ q[:-1]
        np.savez_compressed(DATA / f"S20_refs_f{f}.npz", anchor=te, **{n: S[n] for n in NAMES})
        out[str(f)] = {n: float(V.L.aucs(pool, c, te, S[n][:, None])[0][0]) for n in NAMES} | {k: v for k, v in S.items() if k.endswith("penalty")}
        print(f, json.dumps(out[str(f)]), flush=True)
    json.dump(out, open(HERE / "out/refs.json", "w", encoding="utf-8", newline="\n"), indent=0)
    m = {n: np.mean([q[n] for q in out.values()]) for n in NAMES}
    print("mean", " | ".join(f"{n} {v:.4f} (R {(v - .5) / (m['oracle'] - .5):.2f})" for n, v in m.items()))


def cells():
    P = module(EXP / "planted_indicator_v1/make_cells.py", "planted_cells")
    (HERE / "cell_specs").mkdir(exist_ok=True)
    for f, seed in CELLS.items():
        d = P.spec("default", "S20", f, seed, {})
        d.update(name="planted_state_s2", description="hyp_night_v1: the default network on a market whose rule needs the state (SPEC.md). One cell.")
        p = HERE / "cell_specs" / f"default_S20_f{f}_s{seed}.yaml"
        p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(json.dumps(dict(id=f"state_default_S20_f{f}", study="planted_state_s2", est_min=8.5, timeout_min=45, spec=str(p).replace("\\", "/"), max_commit=51), ensure_ascii=False))


def report():
    A = module(EXP / "planted_indicator_v1/analyse.py", "planted_analyse")
    S, small, G, T = {}, HERE / "out/small.json", {}, []
    names = ["net"] + list(NAMES)
    for f in CELLS:
        d = [p.parent for p in (WT / "runs/scenarios/planted_state_s2").glob(f"*default_S20__f{f}__*/result.json") if json.load(open(p, encoding="utf-8"))["status"] == "done"]
        assert len(d) == 1, (f, d)
        assert all(np.array_equal(rows(d[0], n), rows(old_cell(f), n)) for n in ("train", "val", "test"))
        z, q = np.load(DATA / f"S20_refs_f{f}.npz"), np.load(d[0] / "predictions_oos.npz")
        assert np.array_equal(q["extra__anchor_bar"], z["anchor"])
        S[f] = {f"{n}__h{h}": z[n].astype(float) for n in NAMES for h in range(3)}
        for h in range(3):
            S[f][f"net__h{h}"], S[f][f"y__h{h}"] = q[f"direction_prob__h{h}"].astype(float), q["y"][:, h] / q["last_close"]
        G[str(f)] = {n: A.mean_auc(S[f], n) for n in names} | A.epochs(d[0])
    m = {n: float(np.mean([G[str(f)][n] for f in CELLS])) for n in names}
    rng, nb, draws = np.random.default_rng(0), len(S[-9]["y__h0"]) // BLOCK, []
    for _ in range(DRAWS):
        x = []
        for f in rng.choice(list(CELLS), len(CELLS)):
            i = (rng.integers(0, nb, nb)[:, None] * BLOCK + np.arange(BLOCK)).ravel()
            x.append([A.mean_auc(S[f], n, i) for n in names])
        draws.append(np.mean(x, 0))
    D = {n: np.array(draws)[:, j] for j, n in enumerate(names)}
    ci = lambda v: [float(np.percentile(v, q)) for q in (2.5, 97.5)]  # noqa: E731
    R = {n: dict(auc=m[n], ci=ci(D[n]), R=(m[n] - .5) / (m["oracle"] - .5), R_ci=ci((D[n] - .5) / (D["oracle"] - .5))) for n in names}
    diff = {f"{x} - {y}": dict(mean=m[x] - m[y], ci=ci(D[x] - D[y])) for x, y in (("net", "signed"), ("formula", "signed"), ("formula", "net"), ("net", "start"), ("trees", "net"))}
    call = lambda n: "finds the connection" if R[n]["R"] >= .7 and diff[f"{n} - signed"]["ci"][0] > 0 else "partly" if diff[f"{n} - signed"]["ci"][0] > 0 else "does not find it"  # noqa: E731
    rules = dict(T1=call("net"), T2=call("formula"), T3=diff["formula - net"]["ci"][0] > 0)
    for n in names:
        T.append(f"{n:8} AUC {m[n]:.4f} [{R[n]['ci'][0]:.4f}, {R[n]['ci'][1]:.4f}]  R {R[n]['R']:+.2f} [{R[n]['R_ci'][0]:+.2f}, {R[n]['R_ci'][1]:+.2f}]  by fold " + " ".join(f"{G[str(f)][n]:.4f}" for f in CELLS))
    if small.exists():
        q = json.load(open(small, encoding="utf-8"))
        v = [float(np.mean([x["auc"] for x in q[str(f)]["info"]["prod"]])) for f in CELLS]
        G["small network"] = v
        T.append(f"beside: the small network with learned products (seriesnet_s1), mean of three seeds: AUC {np.mean(v):.4f}, R {(np.mean(v) - .5) / (m['oracle'] - .5):+.2f}, by fold " + " ".join(f"{x:.4f}" for x in v))
    T += [f"{k}: {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for k, v in diff.items()]
    T += [f"T1 the default network: {rules['T1']}", f"T2 the formula on the same thirty days: {rules['T2']}", f"T3 the formula is better than the network: {'HOLDS' if rules['T3'] else 'does not hold'}"]
    T += [f"served epoch, fold {f}: {G[str(f)].get('weights_epoch')} of {G[str(f)].get('epochs_run')}" for f in CELLS]
    (HERE / "out/report.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    json.dump(dict(folds=G, levels=R, differences=diff, rules=rules), open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    dict(refs=refs, cells=cells, report=report)[sys.argv[1]]()
