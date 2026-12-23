"""stored_audit_s1: the rules of SPEC.md on out/scores.json -> out/report.{json,txt}."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
R = {int(k): v for k, v in json.load(open(HERE / "out/scores.json")).items()}
OLD, NEW = [f for f in R if f < -90], [f for f in R if f > -90]
THREE = {f: list(R[f]["cells"])[:3] for f in R}
J = {"10": 0, "15": 1, "20": 2}


def ci(x):
    x = np.asarray(x, float)
    h = float(student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), per_fold=[round(float(v), 4) for v in x])


def at(f, name, pair, h):
    """AUC of one forecast at a horizon ("10", "15", "20" or their mean "all")."""
    v = R[f]["auc"][name][pair]
    return float(np.mean(v)) if h == "all" else v[J[h]]


net = lambda f, p, h: float(np.mean([at(f, n, p, h) for n in THREE[f]]))  # noqa: E731
FIND = {
    "three seeds averaged - the mean seed": (OLD, lambda f, p, h: at(f, "ensemble", p, h) - net(f, p, h)),
    "logistic - network": (OLD + NEW, lambda f, p, h: at(f, "logreg_lags", p, h) - net(f, p, h)),
    "network - 0.5": (OLD + NEW, lambda f, p, h: net(f, p, h) - 0.5),
    "logistic - 0.5": (OLD + NEW, lambda f, p, h: at(f, "logreg_lags", p, h) - 0.5),
    "logistic - three seeds averaged": (OLD, lambda f, p, h: at(f, "logreg_lags", p, h) - at(f, "ensemble", p, h)),
    "network - gru_small": (OLD, lambda f, p, h: at(f, "control", p, h) - at(f, "gru_small", p, h)),
    "network - linear_indicators": (OLD, lambda f, p, h: at(f, "control", p, h) - at(f, "linear_indicators", p, h)),
}
out = {k: {h: {p: ci([g(f, p, h) for f in F]) for p in "tl"} for h in ("15", "10", "20", "all")} for k, (F, g) in FIND.items()}
for part, F in (("2023-01 to 03", OLD), ("2023-12 to 2024-03", NEW)):
    for k in ("logistic - network", "network - 0.5", "logistic - 0.5"):
        out[f"{k}, {part}"] = {h: {p: ci([FIND[k][1](f, p, h) for f in F]) for p in "tl"} for h in ("15", "all")}
out["logistic fitted on the later move - 0.5"] = {h: dict(l=ci([at(f, "logreg_lags", "ll", h) - 0.5 for f in R])) for h in ("15", "all")}

c1, c2, c3 = (out[k]["15"]["l"] for k in ("three seeds averaged - the mean seed", "logistic - network", "network - 0.5"))


def even(c):
    """D-090: the largest common correlation of the folds' differences at which the lower bound stays above zero."""
    q, n = c["mean"] / (c["mean"] - c["lo"]), len(c["per_fold"])
    return (q * q - 1) / (q * q + n - 1)


def shared(F):
    """Mean over the pairs of folds of (common training bars) / sqrt(bars of one x bars of the other); the two groups of folds share nothing, inside a group the blocks are nested."""
    n = {f: R[f]["train_n"] for f in F}
    return float(np.mean([min(n[a], n[b]) / (n[a] * n[b]) ** 0.5 if (a < -90) == (b < -90) else 0.0 for i, a in enumerate(F) for b in F[i + 1:]]))


rules = {
    "C1 three seeds beat one": "stands" if c1["lo"] > 0 and c1["mean"] >= 0.008 else "shrinks" if c1["lo"] > 0 else "no longer shown",
    "C2 the logistic beats the network": "stands" if c2["lo"] > 0 else "no longer shown",
    "C3 the network has direction skill": "stands" if c3["lo"] > 0 else "no longer shown",
}
folds = dict(C1=(c1, OLD), C2=(c2, OLD + NEW), C3=(c3, OLD + NEW))
res = dict(rules=rules, break_even_correlation={k: even(c) for k, (c, _) in folds.items()}, shared_training_bars={k: shared(F) for k, (_, F) in folds.items()}, findings=out)
json.dump(res, open(HERE / "out/report.json", "w", encoding="utf-8"), indent=1)
s = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]"  # noqa: E731
L = [f"{k}: {v}" for k, v in rules.items()] + ["break-even correlation on the later move against the mean share of common training bars: " + ", ".join(f"{k} {res['break_even_correlation'][k]:.2f} against {res['shared_training_bars'][k]:.2f}" for k in folds), ""]
L += [f"{'finding (AUC)':48} {'min':>4}  {'today':28} {'later move':28}"]
for k, H in out.items():
    for h, p in H.items():
        L.append(f"{k:48} {h:>4}  {s(p['t']) if 't' in p else '':28} {s(p['l']):28}")
L += ["", "per fold, 15 minutes, today / later: three trainings | averaged | logistic | logistic fitted on the later move"]
for f in R:
    L.append(f"{f} {R[f]['days'][0]}  " + " ".join(f"{at(f, n, 't', '15'):.4f}/{at(f, n, 'l', '15'):.4f}" for n in THREE[f]) + " | "
             + " | ".join(f"{at(f, n, 't', '15'):.4f}/{at(f, n, 'l', '15'):.4f}" for n in ("ensemble", "logreg_lags")) + f" | {at(f, 'logreg_lags', 'll', '15'):.4f}")
Path(HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
