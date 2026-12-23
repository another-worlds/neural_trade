"""NT-438 criterion 1: the golden run, plus every served array a reader sees, recorded for a bit-for-bit comparison.

    python golden_extended.py record --repo PATH --setup wide --extended OUT.npz [--golden GOLDEN.npz]
    python golden_extended.py compare A.npz B.npz

``record`` runs ``scripts/golden_run.py``'s ``run()`` from the repo given (its ``src/`` must be the one on
PYTHONPATH), captures the TrainResult, and writes

* ``--golden``: the golden record exactly as ``golden_run.py record`` writes it (same keys, ``_setup``), so
  ``golden_run.py verify GOLDEN.npz`` checks another tree against it;
* ``--extended``: what the golden record leaves out and the variance calibration could touch:
  - ``cal/<kind>/<h>``: the test block's calibrated dict (``predictions_calibrated``: the served delta, P(up),
    variance and the interval bounds);
  - ``frame_test/<key>`` and ``frame_cal/<key>``: ``PredictionFrame.from_result(...).save_npz`` of both blocks,
    the stored predictions every report and strategy reads;
  - ``pipe/<file>``: every file ``CalibrationPipeline.save`` writes (bytes);
  - ``bundle/var_scale`` and ``bundle/weighted_direction_quantiles``: the bundle's strategy numbers.

``compare`` checks every key of two records bit for bit (NaN equal to NaN) and prints one line per key class.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DETERMINISTIC_OPS"] = "1"


def _load_golden_module(repo: Path):
    spec = importlib.util.spec_from_file_location("golden_run_nt438", str(repo / "scripts" / "golden_run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flatten_calibrated(cal: dict, out: dict) -> None:
    import numpy as np

    for kind, d in sorted((cal or {}).items()):
        if not isinstance(d, dict):
            continue
        for h, v in sorted(d.items()):
            if isinstance(v, (tuple, list)) and len(v) == 2:
                out[f"cal/{kind}/{h}/lo"] = np.asarray(v[0], dtype=np.float64)
                out[f"cal/{kind}/{h}/hi"] = np.asarray(v[1], dtype=np.float64)
            else:
                out[f"cal/{kind}/{h}"] = np.asarray(v, dtype=np.float64)


def record(args) -> int:
    import numpy as np

    repo = Path(args.repo).resolve()
    src = os.environ.get("PYTHONPATH", "")
    if str(repo / "src").replace("\\", "/").lower() not in src.replace("\\", "/").lower():
        raise SystemExit(f"PYTHONPATH must name {repo / 'src'} (it is {src!r})")
    gr = _load_golden_module(repo)
    captured = {}
    real = gr._train_and_evaluate

    def capture():
        fn = real()

        def wrapped(*a, **k):
            res = fn(*a, **k)
            captured["res"] = res
            return res
        return wrapped

    gr._train_and_evaluate = capture
    out = gr.run(repo, setup=args.setup) if args.setup != "tiny" else gr.run(repo)
    res = captured["res"]
    import neural_trade

    print(f"[extended] neural_trade imported from {Path(neural_trade.__file__).resolve().parent}")
    if args.golden:
        np.savez_compressed(Path(args.golden).resolve(), **out, **{gr.META_KEY: np.asarray(args.setup)})
        print(f"[extended] golden record ({len(out)} arrays, setup {args.setup}) -> {args.golden}")

    ext = {}
    _flatten_calibrated(res.predictions_calibrated, ext)
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.training.artifacts import ArtifactBundle

    work = Path(tempfile.mkdtemp(prefix="nt438_ext_"))
    for split in ("test", "cal"):
        fr = PredictionFrame.from_result(res, split)
        p = fr.save_npz(work / f"frame_{split}.npz")
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                ext[f"frame_{split}/{k}"] = np.asarray(z[k])
    pipe = res.calibration_pipeline
    if pipe is not None:
        pipe.save(str(work / "calibration"))
        for f in sorted((work / "calibration").iterdir()):
            ext[f"pipe/{f.name}"] = np.frombuffer(f.read_bytes(), dtype=np.uint8)
    meta = ArtifactBundle.from_result(res).meta
    ext["bundle/var_scale"] = np.asarray(np.nan if meta.get("var_scale") is None else meta["var_scale"], np.float64)
    q = meta.get("weighted_direction_quantiles") or {}
    ext["bundle/weighted_direction_quantiles"] = np.asarray([q[k] for k in sorted(q)], dtype=np.float64)
    np.savez_compressed(Path(args.extended).resolve(), **ext)
    print(f"[extended] {len(ext)} extended arrays -> {args.extended}")
    return 0


def compare(args) -> int:
    import numpy as np

    a = dict(np.load(args.a, allow_pickle=False).items())
    b = dict(np.load(args.b, allow_pickle=False).items())
    missing, extra = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    bad = []
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.dtype.kind in "fc" and y.dtype.kind in "fc":
            same = x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=True))
        else:
            same = x.shape == y.shape and x.dtype == y.dtype and bool(np.array_equal(x, y))
        if not same:
            bad.append(k)
    groups = {}
    for k in sorted(set(a) & set(b)):
        g = k.split("/")[0]
        groups.setdefault(g, [0, 0])[1 if k in bad else 0] += 1
    print(f"[compare] {args.a} vs {args.b}")
    print(f"   keys compared {len(set(a) & set(b))}; missing in B {missing}; extra in B {extra}")
    print("   by group (bit-identical, different): " + ", ".join(f"{g}={v[0]}/{v[1]}" for g, v in sorted(groups.items())))
    for k in bad[:20]:
        print(f"   DIFF {k}")
    ok = not bad and not missing and not extra
    print(f"[compare] bit_identical={ok}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("--repo", required=True)
    r.add_argument("--setup", choices=("tiny", "wide"), default="wide")
    r.add_argument("--extended", required=True)
    r.add_argument("--golden", default=None)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args(argv)
    return record(args) if args.mode == "record" else compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
