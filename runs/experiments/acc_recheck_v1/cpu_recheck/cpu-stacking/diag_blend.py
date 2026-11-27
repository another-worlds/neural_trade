"""Diagnose the corner solutions of the CRPS blend: cal and OOS CRPS of scaled net, scaled HAR and a grid of mixes."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import stack_binance as sb

for fold in (-10, -9, -6, -2):
    d = sb.cell_dir(fold)
    import json
    b = json.load(open(d / "meta.json"))["blocks"]
    fo, _, xo = sb.load_block(d / "predictions_oos.npz")
    fc, _, xc = sb.load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    Ho_, Hc_ = sb.har_design(a_o), sb.har_design(a_c)
    for i, h in enumerate(["h1"]):
        i = 1
        yc = fc.y[:, i] / fc.last_close
        har = sb.fit_ols_log(Hc_, np.log(yc ** 2 + sb.Q_RET))
        Vhc, Vho = har(Hc_) * fc.last_close ** 2, har(Ho_) * fo.last_close ** 2
        Vnc, Vno = fc.sigma(h) ** 2, fo.sigma(h) ** 2
        # CRPS-optimal scale for each alone and the 50/50 mix (in mean-normalised units)
        def best(vc, vo):
            g = np.exp(np.linspace(-1.5, 1.5, 301))
            cc = [sb.gaussian_crps(fc.y[:, i], 0, np.sqrt(k * vc)).mean() for k in g]
            k = g[int(np.argmin(cc))]
            return min(cc), sb.gaussian_crps(fo.y[:, i], 0, np.sqrt(k * vo)).mean(), k
        my2 = np.mean(fc.y[:, i] ** 2); un_c, un_o = Vnc / Vnc.mean() * my2, Vno / Vnc.mean() * my2
        uh_c, uh_o = Vhc / Vhc.mean() * my2, Vho / Vhc.mean() * my2
        print(f"fold {fold} h1: corr(log v_net, log v_har) cal {np.corrcoef(np.log(Vnc), np.log(Vhc))[0,1]:.3f}")
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            c, o, k = best(w * un_c + (1 - w) * uh_c, w * un_o + (1 - w) * uh_o)
            print(f"   net weight {w:.2f}: cal CRPS {c:.4f}  oos CRPS {o:.4f}  k {k:.3f}")
        print(f"   cal mean y^2/v: net {np.mean(fc.y[:, i]**2 / Vnc):.3f} har {np.mean(fc.y[:, i]**2 / Vhc):.3f}; "
              f"oos: net {np.mean(fo.y[:, i]**2 / Vno):.3f} har {np.mean(fo.y[:, i]**2 / Vho):.3f}")
