"""NT-373: with the gradient probe on, gru_attention trains the same numbers as with it off, in graph mode.

qa-deep on NT-354 trained gru_attention in graph mode, probe off and probe on (PROBE_EVERY 2), same seed and batches, and
saw the weights part after the third step (42 of 162 variables, 8% on ``multi_head_attention_1/key/bias``). NT-373 found
the cause (``runs/impl_logs/nt-373/``):

- The probed step changes no state that training reads. A probe compiled into the step that never fires
  (PROBE_EVERY 10**6) drifts as one that fires every 2 steps. The same variables move, by the same largest relative
  differences (0.083, 0.151 and 0.291 on that bias after steps 3 to 5). The two builds differ only by the 1-ULP
  rebuild noise of ``meta_adjust`` that any two builds show under the rewrite.
- The drift comes from Grappler's arithmetic rewrite. A second forward pass of the model inside the training step's
  function changes how the rewrite rounds the step's own float sums. The second pass can be inlined, in a non-lowered
  ``If`` or in a non-inlined function, and it never has to run. QA's script left the rewrite at TensorFlow's default
  (on). The trainer sets it per config (``utils.seeding.set_arithmetic_rewrite``): off for every multi-series input,
  the default network's included, and on for a close-only input.
- With the rewrite off, the default network trained bit for bit the same with the probe off, never firing, and firing
  every step or every 2 steps. That covers 162 variables and the optimizer slots after each of 5 steps, in QA's setup,
  in a second one and through ``fit``.
- With the rewrite on, two probe-off builds already differ by about 1 ULP (``meta_adjust``, NT-337); in one setup they
  parted within 4 steps. The attention key biases, whose gradient is zero in exact arithmetic, turn such a difference
  into Adam steps of about the learning rate. So under the rewrite a probe-on run is its own trajectory, as any rebuild
  is, and the probe cannot be made bit-neutral there.

The test pins what the probe owes training: in graph mode, through ``fit`` (the trainer's path), with the rewrite as the
trainer sets it, the probe on at PROBE_EVERY 1 (the stability harness's re-run cadence) and at 2 gives every weight after
each of 5 steps, every optimizer variable and every logged key but ``probe_*`` bit for bit as the probe off. Loss terms
turn non-finite on some batches, so the probe's own objective calls must restore the mask counters they tally.
"""
from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

pytestmark = pytest.mark.stability

BATCH = 16
STEPS = 5
N_TRAIN, N_VAL = BATCH * STEPS, 30


def _config(**overrides):
    """A small gru_attention on the default multi-series (OHLCV) input, so ``set_arithmetic_rewrite`` turns the rewrite
    off for it as for the default network: LOOKBACK 32, two OHLCV families and the four close families with one instance
    each, CRPS on (it carries the injected non-finite values)."""
    from neural_trade.core.config import Config

    return Config(MODEL_NAME="gru_attention", LOOKBACK=32, INDICATOR_FAMILIES={"atr": [14], "obv": [10]},
                  MA_SPANS=[5], RSI_PERIODS=[14], BB_PERIODS=[20], MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}],
                  LAMBDA_CRPS=0.3, TRAIN_METRICS_EVERY=1, **overrides)


def _data(cfg, input_shape, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n,) + tuple(input_shape)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=(n, len(cfg.HORIZON_STEPS))).astype(np.float32)
    lc = (110_000.0 + rng.normal(0.0, 500.0, size=(n, 1))).astype(np.float32)
    ext = rng.normal(0.0, 200.0, size=(n, len(cfg.EXTENDED_TREND_PERIODS))).astype(np.float32)
    return x, y, lc, ext


def _inject_nonfinite_crps(monkeypatch, above=0.0):
    """CRPS turns NaN on a batch whose horizon's mean scaled target is above ``above`` (the gradients stay finite): the
    ``crps_loss`` mask counter then counts, in ``train_step``'s objective call and in each of the probe's."""
    import neural_trade.losses.functions as lf

    crps = lf.crps_gaussian_loss

    def crps_nan_on_some_batches(model, y_true_scaled, mu_scaled, var_scaled):
        value = crps(model, y_true_scaled, mu_scaled, var_scaled)
        return tf.where(tf.reduce_mean(y_true_scaled) > above, tf.constant(float("nan"), tf.float32), value)

    monkeypatch.setattr(lf, "crps_gaussian_loss", crps_nan_on_some_batches)


class _WeightsPerStep(tf.keras.callbacks.Callback):
    """The weights after every step, and how many steps the probe has sampled so far in the epoch (the sample count of
    one probe mean; ``_EpochTrainLogs`` resets it after the epoch's last step, before this callback reads it)."""

    def __init__(self):
        super().__init__()
        self.steps, self.probed = [], []

    def on_train_batch_end(self, batch, logs=None):
        self.steps.append([v.numpy().copy() for v in self.model.trainable_variables])
        self.probed.append(float(self.model._probe_means["probe_value_share_point"]._count.numpy()))


def _train(cfg):
    """Build from a fixed seed, train one epoch of STEPS steps on fixed batches through ``fit`` (graph mode:
    ``_EpochTrainLogs`` and the validation pass included), and return what training produced."""
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    from neural_trade.utils.seeding import seed_everything

    tf.keras.backend.clear_session()
    seed_everything(7)
    base = Models.build(cfg.MODEL_NAME, cfg)
    train, val = (_data(cfg, base.input_shape[1:], n, seed) for n, seed in ((N_TRAIN, 1), (N_VAL, 2)))
    pair = build_optimizers(cfg)
    model = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                             indicator_optimizer=pair.indicator, inputs=base.inputs, outputs=base.outputs)
    model.compile(optimizer=pair.main)
    assert not model.run_eagerly
    rec = _WeightsPerStep()
    ds = [tf.data.Dataset.from_tensor_slices(arrays).batch(BATCH) for arrays in (train, val)]
    hist = model.fit(ds[0], validation_data=ds[1], epochs=1, verbose=0, callbacks=[rec])
    return {"names": [v.name for v in model.trainable_variables], "steps": rec.steps, "probed": rec.probed,
            "optimizer": [np.asarray(v.numpy()).copy() for v in pair.main.variables() + pair.indicator.variables()],
            "history": {k: list(v) for k, v in hist.history.items()}}


def _same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def differences(off, on):
    """Every way the probe-on run ``on`` trained differently from the probe-off run ``off``, bit for bit: a weight after
    any step, an optimizer variable, a logged key the probe-off run has (``on`` may add ``probe_*`` keys, nothing
    else). Empty when the probe is neutral."""
    out = []
    if off["names"] != on["names"]:
        out.append("the trainable variables differ")
    if len(off["steps"]) != len(on["steps"]):
        out.append(f"{len(off['steps'])} steps against {len(on['steps'])}")
    for step, (wa, wb) in enumerate(zip(off["steps"], on["steps"]), start=1):
        bad = [n for n, a, b in zip(off["names"], wa, wb) if not _same_bits(a, b)]
        if bad:
            out.append(f"after step {step}: {len(bad)} of {len(wa)} weights differ, e.g. {bad[:3]}")
    if len(off["optimizer"]) != len(on["optimizer"]):
        out.append("the optimizers hold a different number of variables")
    out += [f"optimizer variable {i} differs" for i, (a, b) in enumerate(zip(off["optimizer"], on["optimizer"]))
            if not _same_bits(a, b)]
    ha, hb = off["history"], on["history"]
    extra = sorted(k for k in set(hb) - set(ha) if not k.startswith("probe_"))
    if extra:
        out.append(f"keys only with the probe: {extra[:5]}")
    for k in sorted(ha):
        if k not in hb:
            out.append(f"{k}: missing with the probe")
        elif not _same_bits(np.asarray(ha[k], np.float64), np.asarray(hb[k], np.float64)):
            out.append(f"{k}: {ha[k]} against {hb[k]}")
    return out


@pytest.mark.slow  # three trainings of gru_attention in graph mode, the probe-on graphs the costly ones; -m stability runs it
def test_the_probe_on_trains_gru_attention_bit_for_bit_like_the_probe_off_in_graph_mode(monkeypatch):
    from neural_trade.utils.seeding import set_arithmetic_rewrite

    _inject_nonfinite_crps(monkeypatch)
    before = tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True)
    runs = {}
    try:
        for label, probe in (("off", {}), ("every1", {"PROBE_EVERY": 1}), ("every2", {"PROBE_EVERY": 2})):
            cfg = _config(PROBE_GRADIENTS=bool(probe), **probe)
            assert set_arithmetic_rewrite(cfg) is False     # the trainer's own setting for a multi-series input
            runs[label] = _train(cfg)
    finally:
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": before})

    off = runs["off"]
    assert len(off["steps"]) == STEPS
    masked = off["history"]["masked_crps_loss"][0]       # one guard site per objective call: at most one per step
    assert 0 < masked <= STEPS, masked
    assert not any(k.startswith("probe_") for k in off["history"]) and off["probed"][:-1] == [0.0] * (STEPS - 1)
    # The probe tests optimizer.iterations after the update: at step k it fires when k % PROBE_EVERY == 0. Its samples
    # so far after steps 1-4 (the count is reset after step 5). A masked step gives NaN shares, as contrib_* is NaN
    # there: the probe reads the per-term values before the guard, so the shares are not summed here.
    assert runs["every1"]["probed"][:-1] == [1.0, 2.0, 3.0, 4.0]
    assert runs["every2"]["probed"][:-1] == [0.0, 1.0, 1.0, 2.0]
    for label in ("every1", "every2"):
        on = runs[label]
        assert any(k.startswith("probe_value_share_") for k in on["history"]), label
        diff = differences(off, on)
        assert not diff, f"probe {label}:\n" + "\n".join(diff[:20])


def test_differences_finds_a_one_ulp_change_anywhere_and_ignores_only_the_probes_own_keys():
    """The comparison above has teeth: one float32 ULP in one weight after one step, in one optimizer variable or in one
    logged key is reported; extra ``probe_*`` keys are not, any other extra key is."""
    rng = np.random.default_rng(0)
    w = [rng.normal(size=(3, 4)).astype(np.float32), rng.normal(size=(4,)).astype(np.float32)]
    base = {"names": ["k:0", "b:0"], "steps": [[a.copy() for a in w] for _ in range(STEPS)],
            "optimizer": [np.int64(5), rng.normal(size=(4,)).astype(np.float32)],
            "history": {"loss": [1.25], "val_loss": [2.5], "masked_crps_loss": [2.0]}}

    def copy(run):
        return {"names": list(run["names"]), "steps": [[a.copy() for a in s] for s in run["steps"]],
                "optimizer": [np.array(o, copy=True) for o in run["optimizer"]],
                "history": {k: list(v) for k, v in run["history"].items()}}

    assert differences(base, copy(base)) == []
    probed = copy(base)
    probed["history"]["probe_value_share_point"] = [0.5]
    assert differences(base, probed) == []

    def ulp(x):
        return np.nextafter(np.float32(x), np.float32(np.inf), dtype=np.float32)

    weight = copy(base)
    weight["steps"][3][1][2] = ulp(weight["steps"][3][1][2])
    assert any("after step 4" in d for d in differences(base, weight))
    slot = copy(base)
    slot["optimizer"][1][0] = ulp(slot["optimizer"][1][0])
    assert any("optimizer variable 1" in d for d in differences(base, slot))
    logged = copy(base)
    logged["history"]["val_loss"] = [float(ulp(2.5))]
    assert any(d.startswith("val_loss") for d in differences(base, logged))
    counted = copy(base)
    counted["history"]["masked_crps_loss"] = [4.0]                       # a probe that counted a mask twice
    assert any(d.startswith("masked_crps_loss") for d in differences(base, counted))
    other = copy(base)
    other["history"]["grad_norm"] = [1.0]
    assert any("keys only with the probe" in d for d in differences(base, other))
