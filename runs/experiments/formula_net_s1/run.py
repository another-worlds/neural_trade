"""formula_net_s1: see SPEC.md. python run.py -> the formula's scores on the 38 blocks (D:/Разобрать/nt/nt_hyp_data/formula_net/scores.npz, not in git); python run.py check -> which cells are there, no score;
python run.py report -> out/report.{json,txt}, only with all 15 cells of other_years_s3"""
import glob
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP, WT, KEEP = HERE.parent, HERE.parents[2], Path("D:/Разобрать/nt/nt_hyp_data/formula_net/scores.npz")
sys.path.insert(0, str(EXP / "direction_formula_s1"))


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


Q = module(EXP / "direction_formula_s1/run.py", "formula_run")             # sets the number of threads before numpy is loaded; its AUC and its cross-entropy
import numpy as np  # noqa: E402
import yaml  # noqa: E402

F, OOS = Q.F, Q.OOS
FOLDS = json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8"))
S0 = FOLDS[0]["oos"] - FOLDS[0]["block"] * OOS


def walk():
    """The formula trained for every block on all that was known a day before it, as in direction_formula_s1; its score and P(up) on the 38 blocks that have cells of the network."""
    t0 = time.time()
    ONE = Q.module(EXP / "one_indicator_s1/run.py", "one_run")
    _, r, p = ONE.ME.setup()
    scale, M, rows, want = json.load(open(EXP / "direction_formula_s1/scale.json", encoding="utf-8")), {}, {}, {f["block"] for f in FOLDS}
    for m, first in Q.FIRST.items():
        q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
        minute = int(np.datetime64(first, "m").astype(np.int64)) + np.arange(len(q[3]))
        A, B = F.inputs(*q, minute)
        M[m] = dict(c=q[3], minute=minute, A=A, B=B)
        i = np.arange(Q.WARM, len(q[3]) - 20, Q.STEP)
        y = F.answer(q[3], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), minute[i[k]]
    f, used, past, out, gap = F.Formula(scale), dict(bit=0, bin=0), [], {}, []
    old = {(q["market"], q["block"]): q["auc"][0] for q in json.load(open(EXP / "direction_formula_s1/out/blocks.json", encoding="utf-8"))}
    for m, k, s in [("bit", k, S0 + k * OOS) for k in range(30, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2]):
        q, te = M[m], np.arange(s, s + OOS)
        now = int(q["minute"][s]) - F.DAY
        for n in ("bit", "bin"):
            i, y, when = rows[n]
            e = int(np.searchsorted(when, now - F.WAIT - F.REACH, "right"))
            j = slice(used[n], e)
            if e > used[n] or n == "bit":
                f.learn(M[n]["A"][i[j]], M[n]["B"][i[j]], y[j], when[j], now)
            used[n] = max(e, used[n])
        z, move = f.score(q["A"][te], q["B"][te]), np.column_stack([F.answer(q["c"], te, h, 0) for h in F.HORIZONS])
        if m == "bin" or k in want:
            f.calibrate(*(np.concatenate([x[j] for x in past[-Q.YEAR:]]) for j in (0, 1)))
            out.update({f"{m}|{k}|z": z, f"{m}|{k}|slope": f.slope, f"{m}|{k}|rsi": -q["A"][te, F.SIGNED.index("rsi30")].astype(float), f"{m}|{k}|move": move, f"{m}|{k}|close": q["c"][te], f"{m}|{k}|start": np.array(s),
                        f"{m}|{k}|later": np.column_stack([F.answer(q["c"], te, h, 1) for h in F.HORIZONS])})
            gap.append(abs(float(np.mean([Q.auc(move[:, j], z) for j in range(3)])) - old[m, k]))
        if m == "bit":
            past.append((z, move))
    KEEP.parent.mkdir(exist_ok=True)
    np.savez(KEEP, **out)
    print(f"{len(gap)} blocks, largest difference of the AUC to direction_formula_s1 {max(gap):.1e}, {time.time() - t0:.0f} s")


def cells():
    """The network's cells of every block: the 15 of other_years_s3 (the pilot of b182, trained in the other mode, is none) and the stored ones of Binance."""
    out, missing = {}, []
    for f in FOLDS:
        k = f"b{f['block']}"
        mode = yaml.safe_load(open(EXP / f"other_years_s3/cell_specs/{k}.yaml", encoding="utf-8"))["overrides"]["DETERMINISTIC_GRU"]
        d = [Path(p) for p in sorted(glob.glob(str(WT / f"runs/scenarios/other_years_s3/*-{k}__f-2__s{f['seed']}-*"))) if Path(p, "result.json").exists() and json.load(open(Path(p, "result.json"), encoding="utf-8")).get("status") == "done"
             and yaml.safe_load(open(Path(p, "config.yaml"), encoding="utf-8"))["DETERMINISTIC_GRU"] is mode]
        if len(d) == 1:
            out["bit", str(f["block"])] = d
        else:
            missing.append(f"{k}: {len(d)} cells")
    return out, missing


def served(d, start, close, first):
    """The network's log-odds of a rise on its scored minutes: calibrated, as served, and before the calibration."""
    with np.load(d / "predictions_oos.npz") as z:
        assert int(z["extra__anchor_bar"][0]) + first == start and len(z["y"]) == OOS and np.abs(z["last_close"] / close - 1).max() < 1e-6, d
        p = [np.column_stack([np.clip(z[f"direction_prob{w}__h{j}"].astype(float), 1e-7, 1 - 1e-7) for j in range(3)]) for w in ("_calibrated", "")]
    return [np.log(q) - np.log1p(-q) for q in p]


def logistic(X, up, steps=25):
    """Weights without a constant (Newton)."""
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        g = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(len(w)), X.T @ (up - p))
        w += np.clip(g, -3, 3)
        if np.abs(g).max() < 1e-9:
            break
    return w


def rise(x):
    return 1 / (1 + np.exp(-x))


def auc3(move, z):
    """Mean of the three horizons; ``z`` is one score for all of them or one for each."""
    return float(np.mean([Q.auc(move[:, j], z if z.ndim == 1 else z[:, j]) for j in range(3)]))


def worth3(move, x):
    return float(np.mean([Q.entropy(move[:, j], rise(x[:, j])) for j in range(3)]))


def report(check=False):
    C, missing = cells()
    print(f"{len(C)} of 15 cells of other_years_s3; missing: {missing or 'none'}")
    if check or missing:
        return
    student = module(EXP / "beyond_rsi_s1/run.py", "beyond_run").student
    ONE = module(EXP / "one_indicator_s1/run.py", "one_run")
    first = {str(f["block"]): f["first"] for f in FOLDS}
    with np.load(KEEP) as z:
        names = sorted({k.rsplit("|", 1)[0] for k in z.files})
        P = {tuple(n.split("|")): {k: z[f"{n}|{k}"] for k in ("z", "slope", "rsi", "move", "later", "close", "start")} for n in names}
    for (m, k), q in P.items():
        C[m, k] = C.get((m, k)) or [Path(d) for d in sorted(glob.glob(ONE.CELLS[k[0]].format(k[1:])))]
        q["net"] = [served(d, int(q["start"]), q["close"], first.get(k, 0) if m == "bit" else 0) for d in C[m, k]]
        q["formula"] = q["z"][:, None] * q["slope"]
        q["auc"] = [dict(formula=auc3(v, q["z"]), rsi=auc3(v, q["rsi"]), network=float(np.mean([auc3(v, n[1]) for n in q["net"]]))) for v in (q["move"], q["later"])]
        q["worth"] = dict(formula=worth3(q["move"], q["formula"]), network=float(np.mean([worth3(q["move"], n[0]) for n in q["net"]])))
    W = {"15 Bitstamp": [k for k in P if k[0] == "bit"], "23 Binance": [k for k in P if k[0] == "bin"]}
    assert [len(v) for v in W.values()] == [15, 23]
    # N4: both in one formula, weights from the other blocks of the same exchange; the first training of a block
    for K in W.values():
        for k in K:
            P[k]["both"], P[k]["weights"] = [], []
        for j in range(3):
            on = {k: np.abs(P[k]["move"][:, j]) > F.MOVE for k in K}
            X = {k: np.column_stack([P[k]["formula"][:, j], P[k]["net"][0][0][:, j]]) for k in K}
            for k in K:
                o = [q for q in K if q != k]
                x, up = np.concatenate([X[q][on[q]] for q in o]), np.concatenate([P[q]["move"][on[q], j] > 0 for q in o]).astype(float)
                a, b, c = logistic(x, up), logistic(x[:, :1], up), logistic(x[:, 1:], up)
                v = P[k]["move"][:, j]
                P[k]["both"].append([Q.entropy(v, rise(X[k] @ a)), Q.entropy(v, rise(X[k][:, :1] @ b)), Q.entropy(v, rise(X[k][:, 1:] @ c)), Q.auc(v, X[k] @ a), Q.auc(v, X[k][:, 0]), Q.auc(v, X[k][:, 1])])
                P[k]["weights"].append(a.tolist())
    ci = lambda x: student(np.asarray(x, float), .95)  # noqa: E731
    f = lambda b, d=4: f"{b['mean']:+.{d}f} [{b['lo']:+.{d}f}, {b['hi']:+.{d}f}] up {b['up']} of {b['n']}"  # noqa: E731
    J, L = dict(rules={}, beside={}, levels={}, blocks={}), []
    for w, K in W.items():
        d = {"N1": [ci([P[k]["auc"][t]["formula"] - P[k]["auc"][t]["network"] for k in K]) for t in (0, 1)], "N2": [ci([P[k]["auc"][t]["rsi"] - P[k]["auc"][t]["network"] for k in K]) for t in (0, 1)],
             "N3": [ci([P[k]["worth"]["formula"] - P[k]["worth"]["network"] for k in K])]}
        for n, x in d.items():
            to, dig = (J["rules"], 4) if w == "15 Bitstamp" else (J["beside"], 4), 2 if n == "N3" else 4
            q = dict(today=x[0], **(dict(later=x[1]) if len(x) > 1 else {}), holds=x[0]["lo"] > 0)
            to[0][n if w == "15 Bitstamp" else f"{n}, {w}"] = q
            L.append(f"{n if w == '15 Bitstamp' else 'beside, ' + n} {dict(N1='AUC, formula - network', N2='AUC, RSI 30 untrained - network', N3='cross-entropy, network - formula, thousandths of a nat')[n]}, {w}: {f(x[0], dig)}"
                     + (f"; later move {f(x[1])}" if len(x) > 1 else "") + (f" -> {'HOLDS' if q['holds'] else 'does not hold'}" if w == "15 Bitstamp" else ""))
        J["levels"][w] = {n: [float(np.mean([P[k]["auc"][t][n] for k in K])) for t in (0, 1)] for n in ("formula", "rsi", "network")} | {f"worth, {n}": float(np.mean([P[k]["worth"][n] for k in K])) for n in ("formula", "network")}
    G = lambda K, a, b: ci([float(np.mean([q[a] - q[b] for q in P[k]["both"]])) for k in K])  # noqa: E731
    every = [k for K in W.values() for k in K]
    for w, K in {"all 38": every, **W}.items():
        x = dict(worth=G(K, 0, 1), auc=G(K, 3, 4), formula_adds=G(K, 0, 2), formula_adds_auc=G(K, 3, 5))
        if w == "all 38":
            J["rules"]["N4"] = dict(x, holds=x["worth"]["lo"] > 0, nothing_that_matters=x["auc"]["hi"] < .005)
        else:
            J["beside"][f"N4, {w}"] = dict(x, weights=np.mean([P[k]["weights"] for k in K], 0).tolist())
        L.append(f"{'N4' if w == 'all 38' else 'beside, N4'} the network added to the formula, {w}: cross-entropy {f(x['worth'], 2)}, AUC {f(x['auc'])}" + (f" -> {'the network adds something' if x['worth']['lo'] > 0 else 'not shown'}{', nothing that matters in AUC' if x['auc']['hi'] < .005 else ''}" if w == "all 38" else ""))
        L.append(f"   the formula added to the network, {w}: cross-entropy {f(x['formula_adds'], 2)}, AUC {f(x['formula_adds_auc'])}")
    for w in W:
        L.append(f"   weights of the formula's and the network's log-odds, {w}: " + "; ".join(f"{h} min {a:.2f} and {b:.2f}" for h, (a, b) in zip(F.HORIZONS, J["beside"][f"N4, {w}"]["weights"])))
        L.append(f"   levels, {w}: " + "; ".join(f"{n} {v[0]:.4f} / {v[1]:.4f}" if isinstance(v, list) else f"{n} {v:.2f}" for n, v in J["levels"][w].items()))
    L += ["", "block: AUC today formula, RSI 30, network; worth of formula, network (thousandths of a nat); trainings"]
    for k in every:
        q = P[k]
        J["blocks"]["|".join(k)] = dict(auc=q["auc"], worth=q["worth"], both=q["both"], seeds=len(q["net"]))
        L.append(f"  {k[0]} {k[1]:5} " + " ".join(f"{q['auc'][0][n]:.4f}" for n in ("formula", "rsi", "network")) + f"  {q['worth']['formula']:+6.2f} {q['worth']['network']:+6.2f}  {len(q['net'])}")
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    walk() if not a else report(a == ["check"])
