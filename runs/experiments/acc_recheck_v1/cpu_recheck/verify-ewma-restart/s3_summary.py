import json

d = json.load(open("s2_real_data.json"))
for key, res in d.items():
    rows = []
    for inst, chans in res["families"].items():
        for ch, r in chans.items():
            rows.append((inst.split(" ")[0], ch, r["rel_rmse_t59"], r["corr_t59"], r["n_pos_rel_lt_0.1"],
                         r["rel_rmse_mean_over_t"]))
    n = len(rows)
    over5 = [r for r in rows if r[2] > 0.05]
    over10 = [r for r in rows if r[2] > 0.10]
    pos_ok = sum(r[4] for r in rows) / (60.0 * n)
    print(f"== {key}: {n} channels; t59 rel_rmse>0.05: {len(over5)}, >0.10: {len(over10)}; "
          f"min corr_t59 {min(r[3] for r in rows):.4f}; share of (channel, position) with rel<0.1: {pos_ok:.2f}")
    for r in sorted(over5, key=lambda r: -r[2]):
        print(f"   {r[0]:12s} {r[1]:12s} t59 rel {r[2]:.3f} corr {r[3]:.4f}  positions ok {r[4]}/60")
