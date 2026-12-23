"""NT-403 diagnosis: why %K of the view and of the model's layer differ on the same input (test case window_sigma, seed 3).

For every window and Stochastic copy: the period each layer applies inside soft_rolling_extremum (2 / alpha - 1, as
that function computes it), the reported period, and the largest %K difference with its bar.
"""
import sys
from pathlib import Path

CHECKOUT = Path("D:/Разобрать/nt/nt_403")
sys.path.insert(0, str(CHECKOUT))
import neural_trade  # noqa: E402,F401  (before TensorFlow)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import tests.test_viz_indicators as T  # noqa: E402
from neural_trade.indicators import Indicators, indicator_instances  # noqa: E402
from neural_trade.indicators.base import soft_rolling_extremum  # noqa: E402
from neural_trade.visualization.indicator_channels import WindowIndicators, model_input  # noqa: E402
from neural_trade.visualization.indicator_evolution import applied_periods  # noqa: E402

kind = sys.argv[1] if len(sys.argv) > 1 else "window_sigma"
floor = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
cfg, norm, Xm, lc, quiet, model = T._nt403_case(tf, CHECKOUT, kind, floor)
series = list(cfg.INPUT_SERIES)
ci, hi_i, lo_i = series.index("close"), series.index("high"), series.index("low")
X_in = norm.transform(Xm, lc)
layer = model.get_layer("learnable_indicators")
got = tf.keras.Model(model.inputs, [layer.output, layer.input[0], layer.input[1]])(X_in, training=False)
chans, x_model, meta = got[0].numpy(), got[1].numpy(), got[2].numpy()
app = applied_periods(model, Xm, normalizer=norm, block="test")
cols = [(name, i, spec.name) for name, raw in indicator_instances(cfg).items() for i in range(len(raw))
        for spec in Indicators.get(name).channels]
mvars = list(layer.get_indicator_trainable_variables())
vnames = [v.name.split("/")[-1].split(":")[0] for v in mvars]
fam = Indicators.get("stoch")


def p_of(alpha):
    a = tf.clip_by_value(tf.cast(alpha, tf.float32), 1e-6, 1.0 - 1e-6)
    return 2.0 / a - 1.0


print(f"{kind}, floor {floor:g}; windows {len(Xm)} (the last: quiet start)")
for k in range(len(Xm)):
    x_view, _units = model_input(Xm[k], cfg, normalizer=norm)
    same = layer([tf.constant(x_view[None]), tf.constant(meta[k:k + 1])]).numpy()[0]
    periods = app.iloc[k].to_dict()
    view = WindowIndicators(Xm[k], cfg, normalizer=norm)
    lines = view.lines(periods)
    for i in range(3):
        col = vnames.index(fam.logit_name(i, "k_period"))
        a_m = layer._alpha(mvars[col], tf.constant(meta[k:k + 1]), col).numpy()
        a_v = view.layer._alpha(view._vars[col], view._meta, col).numpy()
        pm, pv = float(p_of(a_m).numpy()[0]), float(p_of(a_v).numpy()[0])
        j = cols.index(("stoch", i, "stoch_k"))
        d = np.abs(lines[f"stoch_{i}"]["stoch_k"] - same[:, j])
        rep = periods.get(fam.learned_name(i, "k_period"))
        hh_m = soft_rolling_extremum(tf.constant(x_view[None, :, hi_i]), a_m, +1.0).numpy()[0]
        hh_v = soft_rolling_extremum(tf.constant(x_view[None, :, hi_i]), a_v, +1.0).numpy()[0]
        ll_m = soft_rolling_extremum(tf.constant(x_view[None, :, lo_i]), a_m, -1.0).numpy()[0]
        ll_v = soft_rolling_extremum(tf.constant(x_view[None, :, lo_i]), a_v, -1.0).numpy()[0]
        rng = float(np.ptp(x_view[:, [hi_i, lo_i]]))
        print(f"w{k} stoch#{i}: reported {rep!r}; p model {pm!r} view {pv!r} (floors {int(np.floor(pm))}/"
              f"{int(np.floor(pv))}); alpha model {float(a_m[0])!r} view {float(a_v[0])!r}; max |dK| "
              f"{d.max():.4g} at bar {int(d.argmax())}; max |dHH| {np.abs(hh_m - hh_v).max() / rng:.3g}, "
              f"max |dLL| {np.abs(ll_m - ll_v).max() / rng:.3g} of the window's range", flush=True)
