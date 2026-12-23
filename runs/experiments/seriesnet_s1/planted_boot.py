"""seriesnet_s1: the test that planted_indicator_v1's SPEC asks for and the first report left out: is the arm with learned products above the linear
reference on the planted combinations? Paired block bootstrap (blocks of 240 bars, folds resampled with their blocks), the arm's AUC averaged over
its 3 seeds. The nets are trained again (the first run kept no predictions) and must reproduce the stored AUCs.
python planted_boot.py [processes] -> out/planted_boot.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_s1 as S

REF = S.HERE.parent / "planted_indicator_v1/ref_scores"
CELLS = [(mk, f) for mk, fs in (("X20", (-9, -7, -5, -3)), ("X35", (-8, -4))) for f in fs]
BLOCK, DRAWS = 240, 2000


def cell(a):
    from seriesnet import DIR_CH, DirNet, Rows, dir_targets, fit
    mk, f = a
    b = json.load(open(S.HERE / "folds.json", encoding="utf-8"))["A"][str(f)]
    M = S.Market(f"D:/Разобрать/nt/nt_hyp_data/planted/{mk}.csv")
    at = {k: S.rng(b[k]) for k in ("train", "val", "oos")}
    Y = {k: M.y(i) for k, i in at.items()}
    R = {k: Rows(M.bank, i, M.P, DIR_CH) for k, i in at.items()}
    Z = []
    for sd in (0, 1, 2):
        net = DirNet(3, seed=sd, **S.dir_arm("prod"))
        fit(net, R["train"], dir_targets(Y["train"]), R["val"], dir_targets(Y["val"]), seed=sd)
        Z.append(net.out(R["oos"]))
    ref = np.load(REF / f"{mk}_f{f}.npz")
    assert np.array_equal(ref["anchor"], at["oos"]), "other bars than the references"
    old = json.load(open(S.HERE / f"out/planted_{mk}.json", encoding="utf-8"))[str(f)]["info"]["prod"]
    moved = max(abs(S.auc(Y["oos"][:, i], z[:, i]) - r["auc"][i]) for z, r in zip(Z, old) for i in range(3))
    return mk, f, dict(y=Y["oos"], z=Z, lin=np.column_stack([ref[f"linear__h{i}"] for i in range(3)]).astype(float), moved=moved)


def diff(c, i=slice(None)):
    a = np.mean([S.auc(c["y"][i, h], z[i, h]) for z in c["z"] for h in range(3)])
    return a - np.mean([S.auc(c["y"][i, h], c["lin"][i, h]) for h in range(3)])


def draws(a):
    cells, seed, n = a
    r, out = np.random.default_rng(seed), []
    nb = len(cells[0]["y"]) // BLOCK
    for _ in range(n):
        out.append(np.mean([diff(cells[k], (r.integers(0, nb, nb)[:, None] * BLOCK + np.arange(BLOCK)).ravel()) for k in r.integers(0, len(cells), len(cells))]))
    return out


if __name__ == "__main__":
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = {}
    with ProcessPoolExecutor(P) as ex:
        C = list(ex.map(cell, CELLS))
        print("largest difference to the stored AUCs:", max(c["moved"] for _, _, c in C), flush=True)
        for mk in ("X20", "X35"):
            c = [x for m, _, x in C if m == mk]
            d = np.concatenate(list(ex.map(draws, [(c, s, DRAWS // 8) for s in range(8)])))
            out[mk] = dict(diff=float(np.mean([diff(x) for x in c])), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), by_fold=[float(diff(x)) for x in c], draws=len(d),
                           reproduced_to=float(max(x["moved"] for x in c)))
            print(mk, out[mk], flush=True)
    json.dump(out, open(S.HERE / "out/planted_boot.json", "w"), indent=1)
