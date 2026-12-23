"""Every model-analytics figure draws every panel it has data for."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from neural_trade.visualization import theme as T

H = ("h0", "h1", "h2")


@pytest.mark.parametrize("name", ["direction_analytics", "delta_analytics", "variance_analytics",
                                  "confidence_analytics", "coherence_analytics"])
def test_model_analytics_figures_have_no_empty_panel(viz_frame, viz_config, name):
    from neural_trade.registries.visualizations import Visualizations

    fig = Visualizations.build(name, viz_frame, viz_config)
    assert T.empty_panels(fig) == [], name


# ------------------------------------------------------------------ degenerate blocks (NT-139, NT-213)
_NAN = re.compile(r"(?<![a-z])(nan|inf)(?![a-z])", re.I)


def _degenerate(n, *, sigma=None, delta=None, y=None, p=None, seed=0):
    """A frame of n samples; ``sigma``, ``delta``, ``y``, ``p`` given as scalars make that input constant."""
    from neural_trade.evaluation.frame import PredictionFrame

    rng = np.random.default_rng(seed)
    def full(v):
        return np.full((n, 3), float(v))

    sig = rng.uniform(60, 240, (n, 3)) if sigma is None else full(sigma)
    yy = rng.normal(0, 150, (n, 3)) if y is None else full(y)
    d = 0.1 * yy if delta is None else full(delta)
    pp = 1 / (1 + np.exp(-yy / 300)) if p is None else full(p)
    return PredictionFrame(
        y=yy, last_close=np.full(n, 100_000.0), delta={h: d[:, i] for i, h in enumerate(H)},
        direction_prob={h: pp[:, i] for i, h in enumerate(H)},
        variance_scaled={h: (sig[:, i] / 100.0) ** 2 for i, h in enumerate(H)}, pred_scale=100.0,
        direction_prob_calibrated={h: pp[:, i] for i, h in enumerate(H)},
        intervals={h: (d[:, i] - 1.645 * sig[:, i], d[:, i] + 1.645 * sig[:, i]) for i, h in enumerate(H)})


def _printed(fig):
    """Every text the figure prints or shows on hover."""
    out = [fig.layout.title.text or ""] + [a.text or "" for a in fig.layout.annotations]
    for t in fig.data:
        if t.type == "table":
            out += [str(v) for col in (t.cells.values or []) for v in col]
        out.append(str(getattr(t, "hovertemplate", None) or ""))
    return out


@pytest.mark.parametrize("case", ["one_sample", "constant_sigma", "zero_sigma", "constant_heads",
                                  "every_move_in_the_deadband", "full_coverage"])
@pytest.mark.parametrize("name", ["direction_analytics", "delta_analytics", "variance_analytics",
                                  "confidence_analytics", "coherence_analytics"])
def test_model_analytics_figures_build_on_degenerate_blocks_and_print_no_nan(case, name):
    """A quantity that cannot be computed prints n/a (or is left out with a note), never "nan" and
    never a crash: one sample (delta: "± nan"), a constant sigma (confidence: "ρ +nan"), no scored move
    (coherence: a "nan%" up-rate line), full conformal coverage (variance: ZeroDivisionError)."""
    from neural_trade.registries.visualizations import Visualizations

    frame = {"one_sample": lambda: _degenerate(1),
             "constant_sigma": lambda: _degenerate(3000, sigma=100.0),
             "zero_sigma": lambda: _degenerate(3000, sigma=0.0),
             "constant_heads": lambda: _degenerate(3000, delta=0.0, p=0.5),
             "every_move_in_the_deadband": lambda: _degenerate(3000, y=0.0, delta=0.0),
             "full_coverage": lambda: _degenerate(3000)}[case]()
    if case == "full_coverage":
        frame.intervals = {h: (lo - 1e9, hi + 1e9) for h, (lo, hi) in frame.intervals.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # a constant input warns inside numpy and scipy
        fig = Visualizations.build(name, frame, None)
    bad = [s for s in _printed(fig) if _NAN.search(s)]
    assert bad == [], bad[:3]
