"""sha256 of the delta / confidence / coherence / direction / variance figures' JSON on a normal frame."""
import hashlib
import json
import sys

import numpy as np

sys.argv = sys.argv[:1]
import repro  # noqa: E402
from plotly.utils import PlotlyJSONEncoder  # noqa: E402

from neural_trade.visualization import model_analytics as MA  # noqa: E402

for f in ("variance", "direction", "delta", "confidence", "coherence"):
    for name, kw in (("n3000", {}), ("n200", dict(seed=4))):
        n = 3000 if name == "n3000" else 200
        fig = getattr(MA, f + "_analytics")(repro.frame(n, **kw), None)
        s = json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder, sort_keys=True)
        print(f, name, hashlib.sha256(s.encode()).hexdigest()[:16], np.int64(len(s)))
