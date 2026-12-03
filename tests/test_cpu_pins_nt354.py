"""NT-354: every int64 mod op of the traced training step asks for the CPU.

On this machine's TF 2.10 GPU build, an int64 FloorMod placed on the GPU runs a kernel that is compiled just in time,
which needs ptxas, and ptxas is not installed (RUNBOOK "Traps on this machine"). NT-333's probe-on pilot cell failed
on its first GPU step with ``UnknownError: JIT compilation failed`` at ``FloorMod_1``: the gradient probe's cadence,
``optimizer.iterations % PROBE_EVERY``, was not pinned, while the same op of the training diagnostics'
TRAIN_METRICS_EVERY cadence was. A CPU-only test cannot see that failure, so these tests read the placement: they
trace the step into a graph and check the device each integer mod op asks for, at the top level and in every function
the graph calls (cond branches, while bodies, the probe's Jacobian loop). A device scope around a ``tf.cond`` or a
``tf.while_loop`` reaches the ops inside it, so a pin there counts; a mod op inside a function counts as pinned only
when its own node asks for the CPU (``test_the_check_finds_an_unpinned_mod_at_every_depth``).

int32 is not guarded: FloorMod, Mod and TruncateMod each have an int32 GPU kernel that keeps its inputs and output in
host memory, and TF's own int32 shape arithmetic in the gradients (``gradient_tape/mod_*``) runs in every GPU training
today. Every other integer type is guarded like int64: this build registers device-memory GPU FloorMod kernels for
int8, int16, int64 and the unsigned types (``tensorflow.python.framework.kernels.get_registered_kernels_for_op``), and
the int64 one needed the JIT compiler. Mod and TruncateMod have no GPU kernel but the int32 one, so they would fall
back to the CPU; the rule asks for the pin all the same, so the graph says where they run.
"""
from __future__ import annotations

import contextlib

import pytest
import tensorflow as tf

pytestmark = pytest.mark.stability

MOD_OPS = frozenset({"FloorMod", "Mod", "TruncateMod"})


def _dtype(node):
    """The node's ``T`` attribute as a DType, or None (no ``T``, or a ``T`` that is a list of types)."""
    if "T" not in node.attr or node.attr["T"].WhichOneof("value") != "type":
        return None
    return tf.dtypes.as_dtype(node.attr["T"].type)


def _guarded(node) -> bool:
    """An integer mod op of any integer type but int32."""
    if node.op not in MOD_OPS:
        return False
    dt = _dtype(node)
    return dt is not None and dt.is_integer and dt != tf.int32


def _on_cpu(device: str) -> bool:
    return bool(device) and tf.DeviceSpec.from_string(device).device_type == "CPU"


def _graph_nodes(concrete):
    """(function name, NodeDef) for every node of a concrete function: '' for its top level, then the nodes of every
    function in its library (each nested function the graph calls, at any depth)."""
    graph_def = concrete.graph.as_graph_def()
    nodes = [("", nd) for nd in graph_def.node]
    for f in graph_def.library.function:
        nodes += [(f.signature.name, nd) for nd in f.node_def]
    return nodes


def _unpinned(nodes):
    """The guarded mod ops that do not ask for the CPU, one readable line each."""
    return [f"{fn or '<top level>'}: {nd.name} ({nd.op} {_dtype(nd).name}, device {nd.device!r})"
            for fn, nd in nodes if _guarded(nd) and not _on_cpu(nd.device)]


def _step_nodes(model, step="train"):
    """Trace ``model.train_step`` (or ``test_step``) on symbolic batches of any size, as ``fit`` does, and return
    the nodes of the traced graph. Nothing runs."""
    n = model.n_horizons
    batch = (tf.TensorSpec((None,) + tuple(model.base_model.input_shape[1:]), tf.float32),
             tf.TensorSpec((None, n), tf.float32), tf.TensorSpec((None, 1), tf.float32),
             tf.TensorSpec((None, n), tf.float32))
    fn = tf.function(model.train_step if step == "train" else model.test_step)
    return _graph_nodes(fn.get_concrete_function(batch))


def _tiny(make_loss_model, **overrides):
    """The cheapest CustomTrainModel the probe tests use (conftest ``make_loss_model``: ten Dense heads on a
    60-bar window), compiled as the trainer compiles it."""
    from neural_trade.core.config import Config

    model = make_loss_model(config=Config(**overrides))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return model


def _readers(top, name):
    return [nd for nd in top.values() if any(i.lstrip("^").split(":")[0] == name for i in nd.input)]


def test_the_probe_cadence_asks_for_the_cpu(make_loss_model):
    """NT-354 (1). With TRAIN_METRICS_EVERY 1 the training diagnostics trace no cadence op, so without the probe the
    step has no int64 FloorMod, and with it the only one is the probe's ``iterations % PROBE_EVERY``. That FloorMod,
    its constant divisor and the Equal that makes it the predicate of the probe's tf.cond all ask for /CPU:0. The
    variable read that feeds it stays with the variable, as every read of ``iterations`` does (the optimizer's own
    reads and the TRAIN_METRICS_EVERY pin's run on the GPU in every training).

    The pin covers the predicate only: the probe's tf.cond, and the forward pass and the Jacobian in its branch, must
    not ask for the CPU. A device scope around the tf.cond would reach every op of its branch functions and run the
    whole probe on the CPU (D-018)."""
    off = _step_nodes(_tiny(make_loss_model, TRAIN_METRICS_EVERY=1))
    assert not [nd.name for _, nd in off if _guarded(nd)]

    on = _step_nodes(_tiny(make_loss_model, TRAIN_METRICS_EVERY=1, PROBE_GRADIENTS=True))
    cadence = [(fn, nd) for fn, nd in on if nd.op == "FloorMod" and _dtype(nd) == tf.int64]
    assert len(cadence) == 1 and cadence[0][0] == "", [(fn, nd.name) for fn, nd in cadence]
    floormod = cadence[0][1]
    top = {nd.name: nd for fn, nd in on if fn == ""}
    divisor = top[floormod.input[1].split(":")[0]]
    (equal,) = _readers(top, floormod.name)
    (cond,) = _readers(top, equal.name)
    assert equal.op == "Equal" and cond.op in ("If", "StatelessIf")
    assert cond.input[0].split(":")[0] == equal.name          # the probe's tf.cond predicate
    for node in (floormod, divisor, equal):
        assert _on_cpu(node.device), f"{node.name} ({node.op}) asks for {node.device!r}, not the CPU"
    bad = _unpinned(on)
    assert not bad, "\n".join(bad)

    branch = cond.attr["then_branch"].func.name               # the probe itself: _run_gradient_probe
    probe_nodes = [nd for fn, nd in on if fn == branch]
    assert len(probe_nodes) > 100                             # the forward pass and the Jacobian loop, not a stub
    assert not _on_cpu(cond.device)
    assert not [nd.name for nd in probe_nodes if _on_cpu(nd.device)]


@pytest.mark.parametrize("probe", [False, True], ids=["probe_off", "probe_on"])
def test_every_int64_mod_in_the_training_step_asks_for_the_cpu(make_loss_model, probe):
    """NT-354 (2), the sweep: every integer mod op but int32 in the traced train_step asks for /CPU:0, with the probe
    off and on. TRAIN_METRICS_EVERY keeps its default (above 1), so the diagnostics' cadence pin is traced: the sweep
    finds it (one int64 FloorMod without the probe, two with it) and passes it."""
    model = _tiny(make_loss_model, PROBE_GRADIENTS=probe)
    assert int(model.config.TRAIN_METRICS_EVERY) > 1
    nodes = _step_nodes(model)
    int64_floormods = [nd.name for _, nd in nodes if nd.op == "FloorMod" and _dtype(nd) == tf.int64]
    assert len(int64_floormods) == (2 if probe else 1), int64_floormods
    bad = _unpinned(nodes)
    assert not bad, "\n".join(bad)


# The smallest overrides that make the shipped defaults valid for each registered model: D-073's VARIANCE_CONTEXT is
# built into gru_attention only, and TRUNK_INPUT_NORM needs a recurrent trunk (Config.validate).
MODEL_FIT = {"linear_indicators": {"TRUNK_INPUT_NORM": "none", "VARIANCE_CONTEXT": False},
             "gru_small": {"VARIANCE_CONTEXT": False}}


def _registered(model_name, **overrides):
    """A registered network with the shipped defaults, wrapped and compiled as the trainer does."""
    from neural_trade.core.config import Config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.utils.seeding import seed_everything

    seed_everything(0)          # a dropout layer is traced only with a seed under TF_DETERMINISTIC_OPS
    tf.keras.backend.clear_session()
    cfg = Config(MODEL_NAME=model_name, **MODEL_FIT.get(model_name, {}), **overrides)
    base = Models.build(cfg.MODEL_NAME, cfg)
    model = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                             inputs=base.inputs, outputs=base.outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return model


def _model_names():
    from neural_trade.registries.models import Models

    return Models.list_names()


@pytest.mark.slow
@pytest.mark.parametrize("probe, step", [(False, "train"), (True, "train"), (False, "test")],
                         ids=["train_step_probe_off", "train_step_probe_on", "test_step"])
@pytest.mark.parametrize("model_name", _model_names())
def test_every_int64_mod_in_each_registered_networks_steps_asks_for_the_cpu(model_name, probe, step):
    """NT-354 (2) on the networks themselves. The tiny model above has no indicator, recurrent or attention layer, so
    a mod op in a network would reach the GPU unseen by the fast tests. Each registered model, with the shipped
    defaults: train_step with the probe off and on, and test_step (the validation forward pass, the graph inference
    runs). A training step carries the diagnostics' cadence pin (and the probe's), so the sweep sees at least one
    pinned int64 FloorMod there (two with the probe). One trace per test: 6 to 68 s each on this machine's CPU under
    load (runs/impl_logs/nt-354/test_slow_sweep_after_fix.log)."""
    nodes = _step_nodes(_registered(model_name, PROBE_GRADIENTS=probe), step)
    if step == "train":
        int64_floormods = [nd.name for _, nd in nodes if nd.op == "FloorMod" and _dtype(nd) == tf.int64]
        assert len(int64_floormods) >= (2 if probe else 1), int64_floormods
    bad = _unpinned(nodes)
    assert not bad, "\n".join(bad)


def test_the_check_finds_an_unpinned_mod_at_every_depth():
    """The sweep's check fires: an unpinned int64 FloorMod at the top level, in a tf.cond branch and in a
    tf.while_loop body is reported, and so are an unpinned int64 Mod and an unpinned int16 FloorMod; under a /CPU:0
    scope around the ops, the cond and the loop, none is. An int32 FloorMod is never reported."""
    iterations = tf.Variable(0, dtype=tf.int64)

    def traced(pin):
        scope = (lambda: tf.device("/CPU:0")) if pin else contextlib.nullcontext

        @tf.function
        def step(p):
            with scope():
                a = tf.math.floormod(iterations, 3)
                b = tf.cond(p, lambda: tf.math.floormod(iterations, 5), lambda: tf.identity(iterations))
                _, c = tf.while_loop(lambda i, acc: i < 2,
                                     lambda i, acc: (i + 1, acc + tf.math.floormod(iterations, 7)),
                                     (tf.constant(0), tf.constant(0, tf.int64)))
                d = tf.raw_ops.Mod(x=iterations.read_value(), y=tf.constant(4, tf.int64))
                e = tf.math.floormod(tf.constant(9, tf.int16), tf.constant(4, tf.int16))
            f = tf.math.floormod(tf.size(iterations), 2)        # int32 shape arithmetic: not guarded
            return a + b + c + d, e, f

        return _graph_nodes(step.get_concrete_function(tf.TensorSpec((), tf.bool)))

    bad = _unpinned(traced(pin=False))
    assert len(bad) == 5, bad
    top = [line for line in bad if line.startswith("<top level>")]
    assert len(top) == 3 and sum("(Mod int64" in line for line in top) == 1 and sum("int16" in line for line in top) == 1
    assert any("cond" in line and "true" in line for line in bad)            # the cond branch
    assert any("while_body" in line for line in bad)                         # the loop body
    still = _unpinned(traced(pin=True))
    assert not still, still
