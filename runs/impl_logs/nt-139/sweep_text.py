"""Every analytics figure on the degenerate frames of repro.py: report errors, RuntimeWarnings (where), and
printed text (titles, annotations, table cells, subtitles) that contains nan / inf."""
import re
import sys
import warnings

sys.argv = sys.argv[:1]
import repro  # noqa: E402  (runs the crash table once; FIGS defaults to all)
from neural_trade.visualization import model_analytics as MA  # noqa: E402

PAT = re.compile(r"(?<![a-z])(nan|inf)(?![a-z])", re.I)


def texts(fig):
    out = [fig.layout.title.text or ""]
    out += [a.text or "" for a in fig.layout.annotations]
    for t in fig.data:
        if t.type == "table":
            for col in (t.cells.values or []):
                out += [str(v) for v in col]
            out += [str(v) for v in (t.header.values or [])]
    return out


for name, mk in repro.CASES.items():
    for f in ("variance", "direction", "delta", "confidence", "coherence"):
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            try:
                fig = getattr(MA, f + "_analytics")(mk(), None)
            except Exception as ex:  # noqa: BLE001
                print(f"ERR  {name:12s} {f}: {type(ex).__name__} {ex}")
                continue
        bad = sorted({m.group(0) + ": " + s[:110].replace("\n", " ") for s in texts(fig) for m in [PAT.search(s)] if m})
        wl = sorted({f"{w.category.__name__} {w.filename.split('neural_trade')[-1]}:{w.lineno}" for w in ws
                     if "neural_trade" in w.filename and issubclass(w.category, RuntimeWarning)})
        if bad or wl:
            print(f"--   {name:12s} {f}")
            for b in bad[:6]:
                print("       text", b)
            for w in wl[:6]:
                print("       warn", w)
