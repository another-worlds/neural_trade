"""NT-380/NT-386 exploration on the reference config (Config()): stages, escalation, relative changes.
Usage: python explore_reference.py <checkout>   (it produced ../explore_reference.log, run from the scratch
folder as explore_new.py)"""
import json
import sys
import time

sys.path.insert(0, sys.argv[1] + "/src")
import neural_trade  # noqa: F401,E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries import load_all  # noqa: E402
from neural_trade.training import preflight as pf  # noqa: E402

base = Config()
load_all(base, strict=False)


def show(label, cfg, fields):
    t0 = time.perf_counter()
    res = pf.census(cfg, fields=fields)
    print(f"== {label}: {time.perf_counter() - t0:.1f} s, findings {[(f['kind'], f['field']) for f in res['findings']]}",
          flush=True)
    for n, r in res["fields"].items():
        eff = r.get("effect") or {}
        print(f"   {n:22s} {r['status']:12s} {str(r.get('stage')):16s} moved_to={r.get('moved_to')!r} "
              f"escalated_to={r.get('escalated_to')!r} escalated={r.get('escalated')!r} {r.get('seconds')} s "
              f"{eff.get('observable')} {eff.get('base')} -> {eff.get('variant')}", flush=True)


def rel(a, b):
    """The largest relative change over the common observables, as _differs measures it, and where."""
    best, where = 0.0, None
    for k in a:
        if k not in b:
            continue
        x, y = a[k], b[k]
        r = (abs(x - y) - pf.ABS_TOL) / max(abs(x), abs(y), 1e-300)
        if r > best:
            best, where = r, k
    return best, where


t0 = time.perf_counter()
c = pf._Census(base, step=False)
print(f"base built in {time.perf_counter() - t0:.1f} s", flush=True)
g0 = c._grad_obs(c.cfg, c.base, keep=True)
print(f"base grad norms main {g0['grad.norm_main']:.4g} indicator {g0['grad.norm_indicator']:.4g}; "
      f"base clip obs {c._clip_obs(c.cfg, c.base)}; loss.total {c.base_obs['loss.total']!r}", flush=True)

# NT-380 criterion 4 and NT-386: where a weight shows (loss stage vs gradient stage) at several scales, on the reference
# model (the loss weights are not read by the build: the census observes them over the base model, as here)
W = ["LAMBDA_POINT", "LAMBDA_LOCAL_TREND", "LAMBDA_GLOBAL_TREND", "LAMBDA_EXTENDED_TREND", "LAMBDA_DIR",
     "LAMBDA_VAR", "LAMBDA_NLL_OUTER", "LAMBDA_DIR_OUTER"]
print("knob scale value: loss-stage rel change (observable) | gradient-stage rel change (observable); REL_TOL",
      pf.REL_TOL, flush=True)
for name in W:
    default = getattr(base, name)
    for scale in (1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-6):
        value = (default if default else 1.0) * scale
        try:
            a_cfg = base.copy(**{name: value})
            b_cfg = a_cfg.copy(**{name: value * 1.5})
        except Exception as exc:
            print(f"   {name} {scale:g}: invalid ({exc})", flush=True)
            continue
        t1 = time.perf_counter()
        la, lb = c._loss_obs(a_cfg, c.base), c._loss_obs(b_cfg, c.base)
        ga, gb = c._grad_obs(a_cfg, c.base), c._grad_obs(b_cfg, c.base)
        lr_, lw = rel(la, lb)
        gr_, gw = rel(ga, gb)
        print(f"   {name:22s} x{scale:<6g} {value:<10.4g} loss {lr_:.3g} ({lw}) | grad {gr_:.3g} ({gw}) "
              f"[{time.perf_counter() - t1:.1f} s]", flush=True)
del c

show("reference", base, ["GRAD_CLIP_NORM", "LAMBDA_VAR", "LAMBDA_NLL_OUTER"])
show("LAMBDA_VAR 1e-4", base.copy(LAMBDA_VAR=1e-4), ["LAMBDA_VAR", "LAMBDA_NLL_OUTER"])
show("LAMBDA_VAR 1e-6", base.copy(LAMBDA_VAR=1e-6), ["LAMBDA_VAR", "LAMBDA_NLL_OUTER"])
show("LAMBDA_NLL_OUTER 1e-6", base.copy(LAMBDA_NLL_OUTER=1e-6), ["LAMBDA_NLL_OUTER", "LAMBDA_VAR"])
show("GRAD_CLIP_NORM 0", base.copy(GRAD_CLIP_NORM=0.0), ["GRAD_CLIP_NORM"])
print(json.dumps({"done": True}))
