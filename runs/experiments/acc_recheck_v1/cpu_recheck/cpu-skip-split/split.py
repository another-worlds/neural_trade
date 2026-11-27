"""Skip / deep split of every stored direction logit (part B Binance cells; part S seeds 1-2 + stored seed-0
capacity_v1 controls). Per cell and horizon, on the OOS block (and the cal block for the cal-refit):
AUC (scorer labels, 5 bps mask: metrics/direction_labels.direction_labels_np) of the skip part, the deep part and
the total; sd / mean of the parts; corr(skip, deep); the skip kernel; the -r15 contrarian and lr13 baselines on the
same block (same code as analyze_binance.py); a train-fitted logistic regression on the skip's own 8 features
('lr8': what the skip would score if trained); a cal-fitted logistic on [skip, deep] (how a re-weighting would
trust each part); block-bootstrap SEs (block = horizon bars)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import neural_trade  # noqa: F401
from neural_trade.experiments.scorer import load_block
from neural_trade.metrics.direction_labels import direction_labels_np

sys.path.insert(0, str(Path(__file__).parent))
from common import H, binance_cells, seed_cells, load_csv, skip_kernels, align_anchors, window_features, logit

HERE = Path(__file__).parent
DB = 5.0
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(12345)


def roll_mean(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


def roll_std(x, k):
    m = roll_mean(x, k)
    m2 = roll_mean(x * x, k)
    return np.sqrt(np.maximum(m2 - m * m, 0) * k / (k - 1))


_F = {}


def features13(csv):
    """analyze_binance.py's F13 and ret15 on the whole CSV (float64)."""
    if csv in _F:
        return _F[csv]
    df = load_csv(csv)
    C = df["close"].to_numpy(float)
    Hh, Ll, V = (df[k].to_numpy(float) for k in ("high", "low", "volume"))
    lc_ = np.log(C)
    r1 = np.concatenate([[0.0], np.diff(lc_)])
    r2 = r1 ** 2
    RV15, RV60 = roll_mean(r2, 15), roll_mean(r2, 60)
    ret = {k: lc_ - np.concatenate([np.full(k, np.nan), lc_[:-k]]) for k in (1, 5, 15, 60)}
    g = np.clip(r1, 0, None)
    l_ = np.clip(-r1, 0, None)
    ag, al = roll_mean(g, 14), roll_mean(l_, 14)
    rsi = ag / (ag + al + 1e-12)
    ma20, sd20 = roll_mean(C, 20), roll_std(C, 20)
    ma60, sd60 = roll_mean(C, 60), roll_std(C, 60)
    lv = np.log1p(V)
    volz = (lv - roll_mean(lv, 60)) / (roll_std(lv, 60) + 1e-9)
    mx = pd.Series(Hh).rolling(60).max().to_numpy()
    mn = pd.Series(Ll).rolling(60).min().to_numpy()
    pos60 = (C - mn) / (mx - mn + 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        F13 = np.stack([ret[1], ret[5], ret[15], ret[60], rsi, (C - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-9),
                        (C - ma20) / (sd20 + 1e-9), (C - ma60) / (sd60 + 1e-9), np.sqrt(RV15), np.sqrt(RV60),
                        np.log(Hh / Ll), volz, pos60], 1).astype(np.float32)
    _F[csv] = (F13, ret[15].astype(np.float64), C)
    return _F[csv]


def auc(t, s):
    t = np.asarray(t) > 0.5
    return float(roc_auc_score(t, s)) if 0 < t.sum() < len(t) else float("nan")


def boot_se(lab, m, scores, h_steps):
    """Block bootstrap (block = horizon bars, circular) of the AUC of each score, and of the paired differences."""
    n = len(lab)
    nb = int(math.ceil(n / h_steps))
    res = {k: [] for k in scores}
    for _ in range(NBOOT):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(h_steps)).reshape(-1)[:n] % n
        mm = m[idx]
        t = lab[idx][mm]
        for k, s in scores.items():
            res[k].append(auc(t, s[idx][mm]))
    return {k: np.asarray(v) for k, v in res.items()}


def cell_analysis(c):
    d = c["dir"]
    df = load_csv(c["csv"])
    res_json = json.load(open(d / "result.json"))
    S = res_json["scores"]
    meta = json.load(open(d / "meta.json"))
    b = meta["blocks"]
    F13, r15, Cfull = features13(c["csv"])
    K = skip_kernels(d)
    zo = np.load(d / "predictions_oos.npz", allow_pickle=True)
    zc = np.load(d / "predictions_cal.npz", allow_pickle=True)
    fo, _, _ = load_block(d / "predictions_oos.npz")
    fc, _, _ = load_block(d / "predictions_cal.npz")
    a_o = align_anchors(df, zo)
    a_c = align_anchors(df, zc)
    off = int(a_o[0]) - int(b["test"]["start"])
    a_t = b["train"]["start"] + off + np.arange(b["train"]["n"])
    scale = float(zo["pred_scale"])
    assert abs(scale - float(zc["pred_scale"])) < 1e-9
    Fo = window_features(df, a_o, scale)
    Fc = window_features(df, a_c, scale)
    Ft = window_features(df, a_t, scale)
    steps = [int(x) for x in fo.horizon_steps]
    lab_o = direction_labels_np(fo.y, fo.last_close, DB)
    lab_c = direction_labels_np(fc.y, fc.last_close, DB)
    close_tr = Cfull[a_t]
    y_tr = np.stack([Cfull[a_t + s] - close_tr for s in steps], 1)
    lab_t = direction_labels_np(y_tr, close_tr, DB)
    out = dict(group=c["group"], fold=c["fold"], seed=c["seed"], cell=d.name, role=res_json.get("role"),
               pred_scale=scale, n_oos=len(a_o), feat_sd_oos=Fo.std(0).tolist(), feat_mean_oos=Fo.mean(0).tolist(),
               feat_sd_train=Ft.std(0).tolist(), h={})
    for i, h in enumerate(H):
        s_h = steps[i]
        lab, m = lab_o[h]
        labc, mc = lab_c[h]
        labt, mt = lab_t[h]
        k = K[h]
        p_raw = np.asarray(zo["direction_prob__" + h], np.float64)
        p_cal_blk = np.asarray(zc["direction_prob__" + h], np.float64)
        sat_o = int(np.sum((p_raw <= 0) | (p_raw >= 1)))
        # float32 sigmoid saturates at p == 1 for logits above ~17: clip there (rank-preserving); moments and the
        # sensitivity AUCs use only rows whose logit is recoverable to < 0.06 (1 - p >= 1e-6)
        tot = logit(np.clip(p_raw, 1e-30, 1 - 3e-8))
        tot_c = logit(np.clip(p_cal_blk, 1e-30, 1 - 3e-8))
        pr = (1 - p_raw >= 1e-6) & (p_raw > 0)
        prc = (1 - p_cal_blk >= 1e-6) & (p_cal_blk > 0)
        sk, skc, skt = Fo @ k, Fc @ k, Ft @ k
        dp, dpc = tot - sk, tot_c - skc
        t = lab[m]
        r = dict(n_masked=int(m.sum()), n_eff=len(lab) // s_h, n_saturated=sat_o, kernel=k.tolist(),
                 kernel_norm=float(np.linalg.norm(k)))
        r["auc_stored"] = S[f"{h}/direction/auc"]
        r["auc_total"] = auc(t, tot[m])
        r["auc_total_calibrated_prob"] = auc(t, np.asarray(fo.prob(h), float)[m])
        r["auc_skip"] = auc(t, sk[m])
        r["auc_deep"] = auc(t, dp[m])
        r["n_imprecise"] = int((~pr).sum())
        r["auc_skip_precise"] = auc(lab[m & pr], sk[m & pr])
        r["auc_deep_precise"] = auc(lab[m & pr], dp[m & pr])
        r["auc_total_precise"] = auc(lab[m & pr], tot[m & pr])
        r["skip_mean"], r["skip_sd"] = float(sk[pr].mean()), float(sk[pr].std())
        r["deep_mean"], r["deep_sd"] = float(dp[pr].mean()), float(dp[pr].std())
        r["total_sd"] = float(tot[pr].std())
        r["skip_mean_train"], r["skip_sd_train"] = float(skt.mean()), float(skt.std())
        r["corr_skip_deep"] = float(np.corrcoef(sk[pr], dp[pr])[0, 1])
        r["share_var_skip"] = float(sk[pr].var() / tot[pr].var())
        # cal block
        tc = labc[mc]
        r["auc_skip_cal"], r["auc_deep_cal"], r["auc_total_cal"] = auc(tc, skc[mc]), auc(tc, dpc[mc]), auc(tc, tot_c[mc])
        # baselines on the same OOS block
        sc15_tr = -r15[a_t]
        okt = np.isfinite(sc15_tr) & mt
        sign = 1.0 if auc(labt[okt], sc15_tr[okt]) >= 0.5 else -1.0
        r["auc_contrarian"] = auc(t, sign * (-r15[a_o])[m])
        r["contrarian_sign"] = sign
        F_t, F_o = F13[a_t].astype(float), F13[a_o].astype(float)
        fin = np.all(np.isfinite(F_t), 1)
        scl = StandardScaler().fit(F_t[fin])
        ok = fin & mt
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(scl.transform(F_t[ok]), labt[ok])
        p13 = lr.predict_proba(np.nan_to_num(scl.transform(np.nan_to_num(F_o))))[:, 1]
        r["auc_lr13"] = auc(t, p13[m])
        r["auc_logreg_lags"] = S.get(f"baseline/logreg_lags/{h}/direction/auc")
        # lr8: the skip's own 8 features, trained on the training block (standardised; unpenalised-ish C=1)
        scs = StandardScaler().fit(Ft)
        lr8 = LogisticRegression(C=1.0, max_iter=2000).fit(scs.transform(Ft[mt]), labt[mt])
        s8 = scs.transform(Fo) @ lr8.coef_.ravel()
        r["auc_lr8_trained_skip"] = auc(t, s8[m])
        k8_raw = lr8.coef_.ravel() / scs.scale_  # in raw feature units, comparable to the kernel
        r["lr8_kernel_raw"] = k8_raw.tolist()
        r["cos_kernel_vs_lr8"] = float(k @ k8_raw / (np.linalg.norm(k) * np.linalg.norm(k8_raw) + 1e-300))
        # how far the stored kernel is from what minimising the skip's own BCE on train would prescribe:
        # the trained kernel's logit sd on OOS
        r["lr8_logit_sd_oos"] = float(np.std(Fo @ k8_raw))
        # cal-fitted re-weighting of the two parts (weak L2), scored on OOS
        Xc = np.stack([skc, dpc], 1)[mc & prc]
        tc = labc[mc & prc]
        Xo = np.stack([sk, dp], 1)
        lrc = LogisticRegression(C=1e4, max_iter=2000).fit(Xc, tc)
        r["cal_refit_coef_skip"], r["cal_refit_coef_deep"] = (float(x) for x in lrc.coef_.ravel())
        r["auc_cal_refit"] = auc(t, (Xo @ lrc.coef_.ravel())[m])
        # bootstrap SEs
        bs = boot_se(lab, m, {"total": tot, "skip": sk, "deep": dp, "lr13": p13, "contr": sign * np.nan_to_num(-r15[a_o])},
                     s_h)
        r["se_total"], r["se_skip"], r["se_deep"] = (float(np.nanstd(bs[x], ddof=1)) for x in ("total", "skip", "deep"))
        r["se_deep_minus_total"] = float(np.nanstd(bs["deep"] - bs["total"], ddof=1))
        r["se_deep_minus_lr13"] = float(np.nanstd(bs["deep"] - bs["lr13"], ddof=1))
        r["se_deep_minus_contr"] = float(np.nanstd(bs["deep"] - bs["contr"], ddof=1))
        out["h"][h] = r
    return out


cells = binance_cells() + seed_cells()
rows = []
for c in cells:
    o = cell_analysis(c)
    rows.append(o)
    print(o["group"], o["fold"], o["seed"], " | ".join(
        "%s tot %.3f (st %.3f) skip %.3f deep %.3f lr8 %.3f contr %.3f lr13 %.3f sd_s %.2f corr %+.2f" % (
            h, o["h"][h]["auc_total"], o["h"][h]["auc_stored"], o["h"][h]["auc_skip"], o["h"][h]["auc_deep"],
            o["h"][h]["auc_lr8_trained_skip"], o["h"][h]["auc_contrarian"], o["h"][h]["auc_lr13"],
            o["h"][h]["skip_sd"], o["h"][h]["corr_skip_deep"]) for h in H), flush=True)
json.dump(rows, open(HERE / "split_cells.json", "w"), indent=1)
