"""NT-337: which float32 summation orders of the validation total reproduce the observed batch totals?

usage: orders.py TERMS.json
TERMS.json is diag_val.py --terms (the per-term values of each validation batch, from a function traced with the
rewrite off). The addends are built as custom_loss builds them. Then the total is summed:
- ``source``: left to right over the 17 addends, as the code writes it (the rewrite-off graph);
- ``addn``: as Grappler's rewritten graph sums it (the dump of the test function: an inner AddN(point, trend, dir)
  as input 0 of an outer 12-input AddN in the order [inner, crps, soft_ece, t_perp, casimir, hd, ife, coherence, nll,
  0, inter_reg, vol]), with AddN's CPU arithmetic (Add4 of the first four inputs, then out += Add8 of the rest);
- every variant where one AddN reuses input k > 0's buffer and moves it to the front (swap 0 <-> k).
The observed totals of batch 0 and batch 1 (the loss accumulator / w) are compared with each.
"""
import itertools
import json
import sys

import numpy as np

F = np.float32
OBS = {0: [F(200.81390380859375)], 1: [F(161.105224609375), F(161.10523986816406)]}


def chain(xs):
    acc = F(xs[0])
    for x in xs[1:]:
        acc = F(acc + F(x))
    return acc


def addn(xs, fwd=0):
    """AddN's CPU kernel: input ``fwd`` reused and swapped to the front; then Add{r} of the first r inputs (r = n % 8,
    0 -> 8, 1 -> 9) and out += Add8 of each following block of eight."""
    xs = [F(x) for x in xs]
    idx = list(range(len(xs)))
    if fwd > 0:
        idx[0], idx[fwd] = fwd, 0
    v = [xs[i] for i in idx]
    n = len(v)
    r = n % 8
    r = 8 if r == 0 else (9 if r == 1 else r)
    out = chain(v[:r])
    while r < n:
        out = F(out + chain(v[r:r + 8]))
        r += 8
    return out


d = json.load(open(sys.argv[1]))
for b in d["terms"]:
    f = {k: F(v) for k, v in b["fields"].items()}
    L = {k: F(v) for k, v in b["lambdas"].items()}
    hs = ["h0", "h1", "h2"]
    trip = {name: [f[f"{name}_{h}"] for h in hs] for name in ("point", "extended", "dir", "nll", "crps", "soft_ece")}

    def terms(sub_fwd=None):
        """The addends; ``sub_fwd`` = (name, k): that per-term 3-input AddN reuses input k."""
        s = {name: (addn(v, sub_fwd[1]) if sub_fwd and sub_fwd[0] == name else addn(v)) for name, v in trip.items()}
        return {
            "point": s["point"], "trend": F(L["lambda_trend_outer"] * s["extended"]),
            "dir": F(L["lambda_dir_outer"] * F(L["lambda_dir"] * s["dir"])),
            "dir_align": F(L["lambda_dir_align_outer"] * f["dir_align_val"]), "reg": F(F(0.0) * f["reg_loss"]),
            "inter_reg": F(F(0.1) * f["inter_reg"]), "vol": F(F(0.1) * f["vol_loss"]),
            "coherence": F(L["lambda_coherence_outer"] * f["coherence_penalty_val"]),
            "nll": F(L["lambda_nll_outer"] * F(L["lambda_var"] * s["nll"])),
            "crps": F(L["lambda_crps"] * s["crps"]), "soft_ece": F(L["lambda_soft_ece"] * s["soft_ece"]),
            "t_perp": f["t_perp_total"], "casimir": f["casimir_val"], "vac": f["vac_val"], "hd": f["hd_val"],
            "ife": f["ife_val"], "vac_overflow": f["vac_overflow_val"]}

    t = terms()
    src_order = ["point", "trend", "dir", "dir_align", "reg", "inter_reg", "vol", "coherence", "nll", "crps",
                 "soft_ece", "t_perp", "casimir", "vac", "hd", "ife", "vac_overflow"]
    outer_order = ["crps", "soft_ece", "t_perp", "casimir", "hd", "ife", "coherence", "nll", None, "inter_reg", "vol"]
    print(f"== batch {b['batch']}: total from the rewrite-off function {f['total']!r}; observed {OBS.get(b['batch'])}")
    print("   addends:", {k: float(v) for k, v in t.items()})
    print("   source order:", repr(chain([t[k] for k in src_order])))

    def total_addn(tt, inner_fwd=0, outer_fwd=0):
        inner = addn([tt["point"], tt["trend"], tt["dir"]], inner_fwd)
        return addn([inner] + [F(0.0) if k is None else tt[k] for k in outer_order], outer_fwd)

    base = total_addn(t)
    print("   addn (Grappler's order, input 0 reused):", repr(base))
    hits = {}
    for k in range(1, 12):
        hits[f"outer reuses input {k} ({outer_order[k - 1]})"] = total_addn(t, outer_fwd=k)
    for k in (1, 2):
        hits[f"inner reuses input {k}"] = total_addn(t, inner_fwd=k)
    for name, k in itertools.product(trip, (1, 2)):
        hits[f"{name} sum reuses input {k}"] = total_addn(terms((name, k)))
    for label, v in hits.items():
        mark = ""
        obs = OBS.get(b["batch"], [])
        if obs and v == obs[0]:
            mark = "  = observed (usual)"
        elif len(obs) > 1 and v == obs[1]:
            mark = "  = observed (ALTERNATIVE)"
        elif v != base:
            mark = "  differs from the usual"
        print(f"   {label:40s} {v!r}{mark}")
