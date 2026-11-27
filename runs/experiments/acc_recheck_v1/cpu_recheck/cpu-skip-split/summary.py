"""Summaries: Binance 9 dev folds (paired t, 8 df) and fold -1 alone; part S 5 folds x 3 seeds (fold means of seeds,
t over 5 folds, 4 df; within-fold seed spread decomposition)."""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
rows = json.load(open(HERE / "split_cells.json"))
init = {(r["group"], r["fold"], r["seed"]): r for r in json.load(open(HERE / "initk.json"))}
extra = {(r["group"], r["fold"], r["seed"]): r for r in json.load(open(HERE / "extra.json"))}
fwd = json.load(open(HERE / "fwdcheck.json"))
SB = json.load(open("D:/Разобрать/nt/neural_trade/runs/experiments/acc_recheck_v1/summary_binance.json"))
H = ["h0", "h1", "h2"]
out = {}
lines = []


def P(*a):
    s = " ".join(str(x) for x in a)
    lines.append(s)
    print(s)


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    t = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    p = 2 * stats.t.sf(abs(t), n - 1)
    return dict(mean=float(m), lo=float(m - half), hi=float(m + half), sd=float(sd), n=n, t=float(t), p=float(p))


def fmt(c):
    return "%+.4f [%+.4f, %+.4f] (t %.2f, p %.3f)" % (c["mean"], c["lo"], c["hi"], c["t"], c["p"])


# ---------------- checks
mx_auc = max(max(abs(r["h"][h]["auc_total"] - r["h"][h]["auc_stored"]),
                 abs(r["h"][h]["auc_total_calibrated_prob"] - r["h"][h]["auc_stored"])) for r in rows for h in H)
P("CHECK max |recomputed total AUC - result.json| over 25 cells x 3 h:", "%.2e" % mx_auc)
ok = [r for r in fwd if r["status"] == "ok"]
P("CHECK forward pass (%d cells x 3 h x 1500 OOS rows, current code, CPU):" % len(ok))
P("  max |numpy skip part - model skip layer| = %.1e logits" % max(r[h]["max_err_skip_np_vs_model"] for r in ok for h in H))
for g in ("B", "S"):
    sub = [r for r in ok if r["group"] == g]
    P("  group %s: tower+skip vs stored logit: p99 max %.3f, max %.2f; residual deep part vs model tower layer: max %.2f; "
      "corr(deep residual, model tower) min %.5f; max |prob model - prob stored| %.3f" % (
          g, max(r[h]["p99_err_logit"] for r in sub for h in H),
          max(r[h]["max_err_logit_tower_plus_skip_vs_stored"] for r in sub for h in H),
          max(r[h]["max_err_deep_np_vs_model_tower"] for r in sub for h in H),
          min(r[h]["corr_tower_model_vs_deep_np"] for r in sub for h in H),
          max(r[h]["max_err_prob_model_vs_stored"] for r in sub for h in H)))
# baselines vs summary_binance.json
sbc = {(c["fold"] if isinstance(c, dict) else int(k)): (c if isinstance(c, dict) else SB["cells"][k]) for k, c in (SB["cells"].items() if isinstance(SB["cells"], dict) else enumerate(SB["cells"]))}
d_lr = max(abs(r["h"][h]["auc_lr13"] - sbc[r["fold"]]["h"][h]["auc_lr13"]) for r in rows if r["group"] == "B" for h in H)
d_co = max(abs(r["h"][h]["auc_contrarian"] - sbc[r["fold"]]["h"][h]["auc_contrarian"]) for r in rows if r["group"] == "B" for h in H)
P("CHECK lr13 / contrarian vs summary_binance.json: max diff %.2e / %.2e" % (d_lr, d_co))
d_prec = max(max(abs(r["h"][h]["auc_deep_precise"] - r["h"][h]["auc_deep"]), abs(r["h"][h]["auc_skip_precise"] - r["h"][h]["auc_skip"]))
             for r in rows for h in H)
P("CHECK saturated/imprecise logits (1-p < 1e-6): max rows %d of 14851; AUC change when dropped: max %.4f" % (
    max(r["h"][h]["n_imprecise"] for r in rows for h in H), d_prec))
out["checks"] = dict(max_auc_diff=mx_auc, lr13_diff=d_lr, contr_diff=d_co, imprecise_auc_change=d_prec)

# ---------------- Binance
B = sorted([r for r in rows if r["group"] == "B"], key=lambda r: r["fold"])
Bd = [r for r in B if r["fold"] != -1]
Bt = [r for r in B if r["fold"] == -1][0]
P("\n=== PART B (Binance, seed 0): 9 dev folds, means with 95% t intervals (8 df)")
out["binance"] = {}
for h in H:
    g = lambda k: np.array([r["h"][h][k] for r in Bd], float)  # noqa: E731
    o = {}
    for k in ("auc_total", "auc_skip", "auc_deep", "auc_lr8_trained_skip", "auc_contrarian", "auc_lr13",
              "auc_logreg_lags", "auc_cal_refit", "skip_sd", "skip_mean", "deep_sd", "total_sd", "corr_skip_deep",
              "share_var_skip", "skip_sd_train", "cal_refit_coef_skip", "cal_refit_coef_deep"):
        o[k] = tci(g(k))
    o["skip_minus_half"] = tci(g("auc_skip") - 0.5)
    o["deep_minus_total"] = tci(g("auc_deep") - g("auc_total"))
    o["deep_minus_lr13"] = tci(g("auc_deep") - g("auc_lr13"))
    o["deep_minus_contr"] = tci(g("auc_deep") - g("auc_contrarian"))
    o["deep_minus_logreg_lags"] = tci(g("auc_deep") - g("auc_logreg_lags"))
    o["calrefit_minus_lr13"] = tci(g("auc_cal_refit") - g("auc_lr13"))
    o["lr8_minus_contr"] = tci(g("auc_lr8_trained_skip") - g("auc_contrarian"))
    o["n_folds_skip_below_half"] = int(np.sum(g("auc_skip") < 0.5))
    o["n_folds_deep_gt_total"] = int(np.sum(g("auc_deep") > g("auc_total")))
    o["n_folds_deep_ge_lr13"] = int(np.sum(g("auc_deep") >= g("auc_lr13")))
    o["n_folds_deep_ge_contr"] = int(np.sum(g("auc_deep") >= g("auc_contrarian")))
    o["median_cell_se"] = {k: float(np.median(g(k))) for k in ("se_total", "se_skip", "se_deep", "se_deep_minus_total",
                                                               "se_deep_minus_lr13", "se_deep_minus_contr")}
    o["skip_auc_init"] = tci([extra[("B", r["fold"], 0)]["h"][h]["auc_skip_init"] for r in Bd])
    o["cos_trained_vs_init"] = [init[("B", r["fold"], 0)]["h"][h]["cos"] for r in Bd]
    o["max_abs_move"] = [init[("B", r["fold"], 0)]["h"][h]["max_abs_move"] for r in Bd]
    out["binance"][h] = o
    P("-- %s" % h)
    for k in ("auc_total", "auc_skip", "auc_deep", "auc_lr8_trained_skip", "auc_contrarian", "auc_lr13", "auc_logreg_lags",
              "auc_cal_refit"):
        c = o[k]
        P("   %-22s %.4f [%.4f, %.4f]" % (k, c["mean"], c["lo"], c["hi"]))
    for k in ("skip_minus_half", "deep_minus_total", "deep_minus_lr13", "deep_minus_contr", "deep_minus_logreg_lags",
              "calrefit_minus_lr13", "lr8_minus_contr"):
        P("   %-22s %s" % (k, fmt(o[k])))
    P("   skip below 0.5 in %d/9 folds; deep > total %d/9; deep >= lr13 %d/9; deep >= contrarian %d/9" % (
        o["n_folds_skip_below_half"], o["n_folds_deep_gt_total"], o["n_folds_deep_ge_lr13"], o["n_folds_deep_ge_contr"]))
    P("   skip sd %.2f (range %.2f-%.2f), skip mean %+.2f (range %+.2f..%+.2f), deep sd %.2f, total sd %.2f, corr(skip,deep) %.2f (range %.2f..%.2f), skip var share %.2f" % (
        o["skip_sd"]["mean"], min(r["h"][h]["skip_sd"] for r in Bd), max(r["h"][h]["skip_sd"] for r in Bd),
        o["skip_mean"]["mean"], min(r["h"][h]["skip_mean"] for r in Bd), max(r["h"][h]["skip_mean"] for r in Bd),
        o["deep_sd"]["mean"], o["total_sd"]["mean"], o["corr_skip_deep"]["mean"],
        min(r["h"][h]["corr_skip_deep"] for r in Bd), max(r["h"][h]["corr_skip_deep"] for r in Bd), o["share_var_skip"]["mean"]))
    P("   cal-refit coefs (skip, deep) mean %.2f, %.2f; skip AUC at the INITIAL kernel %.4f; cos(trained, init) %.3f-%.3f; max |weight move| %.3f-%.3f" % (
        o["cal_refit_coef_skip"]["mean"], o["cal_refit_coef_deep"]["mean"], o["skip_auc_init"]["mean"],
        min(o["cos_trained_vs_init"]), max(o["cos_trained_vs_init"]), min(o["max_abs_move"]), max(o["max_abs_move"])))
    P("   median per-cell block-bootstrap SE: %s" % {k: round(v, 4) for k, v in o["median_cell_se"].items()})
    t = Bt["h"][h]
    P("   fold -1 (test, shown only): total %.3f skip %.3f deep %.3f lr8 %.3f contr %.3f lr13 %.3f cal-refit %.3f" % (
        t["auc_total"], t["auc_skip"], t["auc_deep"], t["auc_lr8_trained_skip"], t["auc_contrarian"], t["auc_lr13"], t["auc_cal_refit"]))
out["binance_test_fold"] = {h: {k: Bt["h"][h][k] for k in ("auc_total", "auc_skip", "auc_deep", "auc_lr8_trained_skip",
                                                          "auc_contrarian", "auc_lr13", "auc_cal_refit", "skip_sd")} for h in H}
P("   Binance kernels (seed 0; one init shared by all 10 folds):")
for h in H:
    k0 = np.array(init[("B", -10, 0)]["h"][h]["init"])
    P("   %s init    %s" % (h, np.round(k0, 3).tolist()))
    K = np.array([r["h"][h]["kernel"] for r in B])
    P("   %s trained mean %s, sd over 10 folds %s" % (h, np.round(K.mean(0), 3).tolist(), np.round(K.std(0), 3).tolist()))
    C = K @ K.T / np.outer(np.linalg.norm(K, axis=1), np.linalg.norm(K, axis=1))
    P("   %s cos between folds' trained kernels: min %.3f" % (h, C[np.triu_indices(10, 1)].min()))

# ---------------- Part S
S = [r for r in rows if r["group"] == "S"]
folds = sorted({r["fold"] for r in S})
P("\n=== PART S (long file, capacity_v1 folds -96..-92; seeds 0 (stored, 61014d0), 1, 2 (034e70ee)); descriptive: folds used by capacity_v1's verdict")
out["seeds"] = {}
for h in H:
    def M(k):
        return np.array([[next(r for r in S if r["fold"] == f and r["seed"] == s)["h"][h][k] for s in (0, 1, 2)] for f in folds], float)
    tot, sk, dp, lr13, co, cr, l8 = (M(k) for k in ("auc_total", "auc_skip", "auc_deep", "auc_lr13", "auc_contrarian",
                                                    "auc_cal_refit", "auc_lr8_trained_skip"))
    o = {}
    for name, A in (("total", tot), ("skip", sk), ("deep", dp), ("cal_refit", cr)):
        o[name + "_by_seed_mean"] = A.mean(0).tolist()
        o[name + "_within_fold_seed_sd"] = float(np.sqrt(np.mean(A.var(1, ddof=1))))
        o[name + "_fold_mean_over_seeds"] = tci(A.mean(1))
    o["deep_minus_total"] = tci((dp - tot).mean(1))
    o["deep_minus_lr13"] = tci((dp - lr13).mean(1))
    o["deep_minus_contr"] = tci((dp - co).mean(1))
    o["skip_minus_half"] = tci((sk - 0.5).mean(1))
    o["lr13"] = tci(lr13[:, 0]); o["contr"] = tci(co[:, 0]); o["lr8"] = tci(l8[:, 0])
    # within-fold decomposition of the seed spread of the total AUC
    tc = (tot - tot.mean(1, keepdims=True)).ravel()
    sc = (sk - sk.mean(1, keepdims=True)).ravel()
    dc = (dp - dp.mean(1, keepdims=True)).ravel()
    r_ts = float(np.corrcoef(tc, sc)[0, 1])
    r_td = float(np.corrcoef(tc, dc)[0, 1])
    # OLS of total deviation on skip deviation (no intercept: centred), R^2 and slope
    b_ts = float(tc @ sc / (sc @ sc))
    X = np.stack([sc, dc], 1)
    beta, *_ = np.linalg.lstsq(X, tc, rcond=None)
    r2_both = float(1 - np.sum((tc - X @ beta) ** 2) / np.sum(tc ** 2))
    o.update(corr_dev_total_skip=r_ts, r2_total_on_skip=r_ts ** 2, slope_total_on_skip=b_ts,
             corr_dev_total_deep=r_td, r2_total_on_skip_and_deep=r2_both, beta_skip_deep=beta.tolist(),
             corr_dev_skip_deep=float(np.corrcoef(sc, dc)[0, 1]))
    # kernel similarity: seeds on the same fold, and one seed across folds
    cs_same_fold, cs_same_seed = [], []
    for f in folds:
        Ks = [np.array(next(r for r in S if r["fold"] == f and r["seed"] == s)["h"][h]["kernel"]) for s in (0, 1, 2)]
        for i in range(3):
            for j in range(i + 1, 3):
                cs_same_fold.append(float(Ks[i] @ Ks[j] / np.linalg.norm(Ks[i]) / np.linalg.norm(Ks[j])))
    for s in (0, 1, 2):
        Ks = [np.array(next(r for r in S if r["fold"] == f and r["seed"] == s)["h"][h]["kernel"]) for f in folds]
        for i in range(5):
            for j in range(i + 1, 5):
                cs_same_seed.append(float(Ks[i] @ Ks[j] / np.linalg.norm(Ks[i]) / np.linalg.norm(Ks[j])))
    o["cos_kernels_same_fold_diff_seed"] = [min(cs_same_fold), float(np.mean(cs_same_fold)), max(cs_same_fold)]
    o["cos_kernels_same_seed_diff_fold"] = [min(cs_same_seed), float(np.mean(cs_same_seed)), max(cs_same_seed)]
    ini = np.array([[extra[("S", f, s)]["h"][h]["auc_skip_init"] for s in (0, 1, 2)] for f in folds])
    o["skip_auc_init_vs_trained_max_abs_diff"] = float(np.max(np.abs(ini - sk)))
    o["corr_skip_auc_init_vs_trained"] = float(np.corrcoef(ini.ravel(), sk.ravel())[0, 1])
    sd_sk = M("skip_sd")
    o["skip_sd_by_seed_mean"] = sd_sk.mean(0).tolist()
    o["corr_skip_deep_by_seed_mean"] = M("corr_skip_deep").mean(0).tolist()
    o["per_fold"] = {int(f): dict(total=tot[i].tolist(), skip=sk[i].tolist(), deep=dp[i].tolist(), cal_refit=cr[i].tolist(),
                                  lr13=float(lr13[i, 0]), contr=float(co[i, 0])) for i, f in enumerate(folds)}
    out["seeds"][h] = o
    P("-- %s  (seed order 0 / 1 / 2)" % h)
    for name in ("total", "skip", "deep", "cal_refit"):
        c = o[name + "_fold_mean_over_seeds"]
        P("   %-9s by seed %s; 3-seed fold mean %.4f [%.4f, %.4f]; within-fold seed sd %.4f" % (
            name, np.round(o[name + "_by_seed_mean"], 4).tolist(), c["mean"], c["lo"], c["hi"], o[name + "_within_fold_seed_sd"]))
    P("   lr13 %.4f, contrarian %.4f, lr8 (trained skip features) %.4f" % (o["lr13"]["mean"], o["contr"]["mean"], o["lr8"]["mean"]))
    for k in ("skip_minus_half", "deep_minus_total", "deep_minus_lr13", "deep_minus_contr"):
        P("   %-18s %s  (4 df)" % (k, fmt(o[k])))
    P("   within-fold deviations (15 cells): corr(total, skip) %+.2f (R^2 %.2f, slope %.2f); corr(total, deep) %+.2f; corr(skip, deep) %+.2f; R^2 on both %.2f" % (
        r_ts, r_ts ** 2, b_ts, r_td, o["corr_dev_skip_deep"], r2_both))
    P("   cos(kernels) same fold, different seeds: min/mean/max %s; same seed across folds: %s" % (
        np.round(o["cos_kernels_same_fold_diff_seed"], 3).tolist(), np.round(o["cos_kernels_same_seed_diff_fold"], 3).tolist()))
    P("   skip AUC at the initial kernel vs trained: corr %.3f, max |diff| %.3f; skip sd by seed %s; corr(skip,deep) by seed %s" % (
        o["corr_skip_auc_init_vs_trained"], o["skip_auc_init_vs_trained_max_abs_diff"], np.round(o["skip_sd_by_seed_mean"], 2).tolist(),
        np.round(o["corr_skip_deep_by_seed_mean"], 2).tolist()))
    for f in folds:
        pf = o["per_fold"][int(f)]
        P("   fold %d: total %s skip %s deep %s cal-refit %s | lr13 %.3f contr %.3f" % (
            f, np.round(pf["total"], 3).tolist(), np.round(pf["skip"], 3).tolist(), np.round(pf["deep"], 3).tolist(),
            np.round(pf["cal_refit"], 3).tolist(), pf["lr13"], pf["contr"]))
P("   Part S kernels (trained) per seed, fold -92:")
for h in H:
    for s in (0, 1, 2):
        r = next(r for r in S if r["fold"] == -92 and r["seed"] == s)
        P("   %s s%d %s (init %s)" % (h, s, np.round(r["h"][h]["kernel"], 3).tolist(),
                                     np.round(init[("S", -92, s)]["h"][h]["init"], 3).tolist()))

# ---------------- pooled: what predicts the skip AUC
allk = [(r, h) for r in rows for h in H]
P("\n=== pooled 75 cell-horizons: init-vs-trained")
P("   cos(trained, init): min %.3f median %.3f; max |weight move| median %.3f max %.3f; skip AUC init vs trained max |diff| %.3f" % (
    min(init[(r["group"], r["fold"], r["seed"])]["h"][h]["cos"] for r, h in allk),
    float(np.median([init[(r["group"], r["fold"], r["seed"])]["h"][h]["cos"] for r, h in allk])),
    float(np.median([init[(r["group"], r["fold"], r["seed"])]["h"][h]["max_abs_move"] for r, h in allk])),
    max(init[(r["group"], r["fold"], r["seed"])]["h"][h]["max_abs_move"] for r, h in allk),
    max(abs(extra[(r["group"], r["fold"], r["seed"])]["h"][h]["auc_skip_init"] - r["h"][h]["auc_skip"]) for r, h in allk)))
cm = [extra[(r["group"], r["fold"], r["seed"])]["h"][h]["cos_move_vs_calgrad"] for r, h in allk]
P("   cos(kernel move, cal-block BCE gradient at the stored weights): median %.2f, %d/75 positive" % (float(np.median(cm)), int(np.sum(np.array(cm) > 0))))
json.dump(out, open(HERE / "summary.json", "w"), indent=1)
(HERE / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
