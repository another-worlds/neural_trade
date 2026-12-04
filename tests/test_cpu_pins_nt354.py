"""NT-354: the traced training step asks the GPU only for kernels this machine's GPU build can run.

Three ways a step that passes every CPU test fails on the GPU here, each read from the traced graph, at the top level
and in every function the graph calls (cond branches, while bodies, the probe's Jacobian loop). A CPU-only run cannot
see any of them, so these tests read the graph instead.

1. **An int64 mod op off the CPU.** On this machine's TF 2.10 GPU build an int64 FloorMod runs a kernel that is
   compiled just in time, which needs ptxas, and ptxas is not installed (RUNBOOK "Traps on this machine"). NT-333's
   probe-on pilot cell failed on its first GPU step with ``UnknownError: JIT compilation failed`` at ``FloorMod_1``:
   the gradient probe's cadence, ``optimizer.iterations % PROBE_EVERY``, was not pinned, while the same op of the
   training diagnostics' TRAIN_METRICS_EVERY cadence was. A device scope around a ``tf.cond`` or a ``tf.while_loop``
   reaches the ops inside it, so a pin there counts; a mod op inside a function counts as pinned only when its own
   node asks for the CPU (``test_the_check_finds_an_unpinned_mod_at_every_depth``).

   int32 is not guarded: FloorMod, Mod and TruncateMod each have an int32 GPU kernel that keeps its inputs and output
   in host memory, and TF's own int32 shape arithmetic in the gradients (``gradient_tape/mod_*``) runs in every GPU
   training today. Every other integer type is guarded like int64: this build registers device-memory GPU FloorMod
   kernels for int8, int16, int64 and the unsigned types (``tensorflow.python.framework.kernels``), and the int64 one
   needed the JIT compiler. Mod and TruncateMod have no GPU kernel but the int32 one, so they would fall back to the
   CPU; the rule asks for the pin all the same, so the graph says where they run.

2. **An op with no deterministic GPU kernel off the CPU.** ``import neural_trade`` sets ``TF_DETERMINISTIC_OPS=1``
   (D-025), and TF 2.10 then raises ``UnimplementedError`` on the GPU for every kernel in
   ``GPU_DETERMINISM_EXCEPTIONS``. NT-354's GPU run (``runs/experiments/nt354_gpu/REPORT.md``) failed at the first
   probed step on ``gradient_tape/cond_4/UnsortedSegmentSum``: TF's own non-pfor Jacobian takes row i of the targets
   with a gather, and the gather's gradient becomes dense through UnsortedSegmentSum.

3. **A backend-selectable layer's outputs captured into a loop or a branch.** A Keras GRU (or LSTM) is traced as the
   standard implementation, marked ``api_implements``; on the GPU, Grappler's implementation selector swaps it for
   cuDNN, whose outputs differ (the standard version hands its gradient TensorList accumulators, which are variants).
   A While, If or Case that took the standard version's outputs then holds an input of the wrong type: NT-354's GPU
   run logged ``function_optimizer failed: ... while/enter ... was passed float ... incompatible with expected
   variant`` for the probe's Jacobian loop, which captured the probe forward pass's GRU intermediates.
"""
from __future__ import annotations

import contextlib

import pytest
import tensorflow as tf

pytestmark = pytest.mark.stability

MOD_OPS = frozenset({"FloorMod", "Mod", "TruncateMod"})

# TF 2.10's determinism exceptions, as this build states them: each message below is in _pywrap_tensorflow_internal.pyd
# (extracted by runs/impl_logs/nt-354/round1/det/det_extract.sh into det_messages.txt), and maps to the ops whose GPU
# kernels raise it when op determinism is on. Two messages of that file name no op of a training graph and are left out:
# DepthwiseConvBackpropFilter (only with cuDNN older than 7.6.3; this env has 8.1) and "random ops must have a seed"
# (a missing seed fails the trace itself, on the CPU too). "GPU Scatter ops for dtype ... do not yet have a
# deterministic implementation" concerns ScatterNd-family kernels, which run deterministically through the host under
# this flag (NT-053 research A, FINDINGS.md), so they are not listed. Sorted segment ops raise on this Windows build
# (segment_reduction_ops_impl.h, NT-053); unsorted Max and Min are deterministic and not listed.
GPU_DETERMINISM_EXCEPTIONS = {
    "Deterministic GPU implementation of unsorted segment reduction op not available":
        ("UnsortedSegmentSum", "UnsortedSegmentProd"),
    "Deterministic GPU implementation of sorted segment reduction op not available":
        ("SegmentSum", "SegmentProd", "SegmentMean", "SparseSegmentSum", "SparseSegmentMean", "SparseSegmentSqrtN",
         "SparseSegmentSumWithNumSegments", "SparseSegmentMeanWithNumSegments", "SparseSegmentSqrtNWithNumSegments",
         "SparseSegmentMeanGrad", "SparseSegmentSqrtNGrad"),
    "A deterministic GPU implementation of fused batch-norm backprop, when training is disabled, is not currently "
    "available": ("FusedBatchNormGrad", "FusedBatchNormGradV2", "FusedBatchNormGradV3"),
    "A deterministic GPU implementation of SparseTensorDenseMatmulOp is not currently available":
        ("SparseTensorDenseMatMul",),
    "Deterministic GPU implementation of CropAndResizeBackpropImage not available": ("CropAndResizeGradImage",),
    "Deterministic GPU implementation of CropAndResizeBackpropBoxes not available": ("CropAndResizeGradBoxes",),
    "Determinism is not yet supported in GPU implementation of Bincount": ("Bincount",),
    "Determinism is not yet supported in GPU implementation of DenseBincount": ("DenseBincount",),
    "Determinism is not yet supported for Dilation2DBackpropFilter": ("Dilation2DBackpropFilter",),
    "Determinism is not yet supported for Dilation2DBackpropInput": ("Dilation2DBackpropInput",),
    "A deterministic GPU implementation of AdjustContrast is not currently available": ("AdjustContrast",),
    "A deterministic GPU implementation of AdjustContrastv2 is not currently available": ("AdjustContrastv2",),
    "A deterministic GPU implementation of ResizeNearestNeighborGrad is not currently available":
        ("ResizeNearestNeighborGrad",),
    "Determinism is not yet supported in GPU implementation of FakeQuantWithMinMaxVarsGradient":
        ("FakeQuantWithMinMaxVarsGradient",),
    "Determinism is not yet supported in GPU implementation of FakeQuantWithMinMaxVarsPerChannelGradient":
        ("FakeQuantWithMinMaxVarsPerChannelGradient",),
    "Determinism is not yet supported for MaxPoolGradWithArgmax": ("MaxPoolGradWithArgmax",),
    "Determinism is not yet supported for Svd": ("Svd",),
    "The GPU implementation of SoftmaxCrossEntropyWithLogits that would have been executed is not deterministic":
        ("SoftmaxCrossEntropyWithLogits",),
    "The GPU implementation of SparseSoftmaxCrossEntropyWithLogits that would have been executed is not deterministic":
        ("SparseSoftmaxCrossEntropyWithLogits",),
    "Timestamp cannot be called when determinism is enabled": ("Timestamp",),
    "Determinism is not yet supported for DebugNumericSummaryV2 when tensor_debug_mode is CONCISE_HEALTH":
        ("DebugNumericSummaryV2",),
    "Determinism is not yet supported in GPU implementation of Scatter ops with ref inputs":
        ("ScatterAdd", "ScatterSub", "ScatterMul", "ScatterDiv", "ScatterMin", "ScatterMax", "ScatterUpdate"),
}
_NO_DETERMINISTIC_GPU_KERNEL = {op: msg for msg, ops in GPU_DETERMINISM_EXCEPTIONS.items() for op in ops}
_FUSED_BN_GRADS = GPU_DETERMINISM_EXCEPTIONS["A deterministic GPU implementation of fused batch-norm backprop, when "
                                             "training is disabled, is not currently available"]
_CONTROL_FLOW = frozenset({"While", "StatelessWhile", "If", "StatelessIf", "Case", "StatelessCase"})
_CALLS = frozenset({"PartitionedCall", "StatefulPartitionedCall"})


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


def _graph_nodes(concrete_or_graph_def):
    """(function name, NodeDef) for every node of a concrete function (or a GraphDef): '' for its top level, then the
    nodes of every function in its library (each nested function the graph calls, at any depth)."""
    graph_def = getattr(concrete_or_graph_def, "graph", None)
    graph_def = graph_def.as_graph_def() if graph_def is not None else concrete_or_graph_def
    nodes = [("", nd) for nd in graph_def.node]
    for f in graph_def.library.function:
        nodes += [(f.signature.name, nd) for nd in f.node_def]
    return nodes


def _unpinned(nodes):
    """The guarded mod ops that do not ask for the CPU, one readable line each."""
    return [f"{fn or '<top level>'}: {nd.name} ({nd.op} {_dtype(nd).name}, device {nd.device!r})"
            for fn, nd in nodes if _guarded(nd) and not _on_cpu(nd.device)]


def _without_deterministic_gpu_kernel(nodes):
    """The nodes off the CPU whose GPU kernel raises under op determinism in TF 2.10, one readable line each. A fused
    batch-norm gradient counts only with ``is_training`` false: Keras's LayerNormalization runs as a fused batch norm
    in training mode at any ``training`` flag, and that gradient has a deterministic GPU kernel."""
    out = []
    for fn, nd in nodes:
        message = _NO_DETERMINISTIC_GPU_KERNEL.get(nd.op)
        if message is None or _on_cpu(nd.device):
            continue
        if nd.op in _FUSED_BN_GRADS and not ("is_training" in nd.attr and not nd.attr["is_training"].b):
            continue
        out.append(f"{fn or '<top level>'}: {nd.name} ({nd.op}, device {nd.device!r}): {message}")
    return out


def _backend_selectable_captures(graph_def):
    """Inputs of a While, If or Case op, at any depth, taken straight from a call to a function that Grappler's
    implementation selector may swap (a callee with ``api_implements``: the Keras GRU/LSTM backend selection), one
    readable line each."""
    library = {f.signature.name: f for f in graph_def.library.function}
    swappable = {name for name, f in library.items() if "api_implements" in f.attr}
    scopes = [("", list(graph_def.node))] + [(name, list(f.node_def)) for name, f in library.items()]
    out = []
    for fn, scope in scopes:
        by_name = {nd.name: nd for nd in scope}
        for nd in scope:
            if nd.op not in _CONTROL_FLOW:
                continue
            for inp in nd.input:
                producer = by_name.get(inp.lstrip("^").split(":")[0])
                if producer is not None and producer.op in _CALLS and producer.attr["f"].func.name in swappable:
                    out.append(f"{fn or '<top level>'}: {nd.op} {nd.name} <- {inp} ({producer.attr['f'].func.name})")
    return out


def _step_graph(model, step="train"):
    """Trace ``model.train_step`` (or ``test_step``) on symbolic batches of any size, as ``fit`` does, and return the
    traced graph's GraphDef (with its function library). Nothing runs."""
    n = model.n_horizons
    batch = (tf.TensorSpec((None,) + tuple(model.base_model.input_shape[1:]), tf.float32),
             tf.TensorSpec((None, n), tf.float32), tf.TensorSpec((None, 1), tf.float32),
             tf.TensorSpec((None, n), tf.float32))
    fn = tf.function(model.train_step if step == "train" else model.test_step)
    return fn.get_concrete_function(batch).graph.as_graph_def()


def _step_nodes(model, step="train"):
    return _graph_nodes(_step_graph(model, step))


def _tiny(make_loss_model, **overrides):
    """The cheapest CustomTrainModel the probe tests use (conftest ``make_loss_model``: ten Dense heads on a
    60-bar window), compiled as the trainer compiles it."""
    from neural_trade.core.config import Config

    model = make_loss_model(config=Config(**overrides))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return model


def _tiny_gru(**overrides):
    """A CustomTrainModel whose trunk is one small Keras GRU with the cuDNN-eligible defaults, so it is traced with
    backend selection (``api_implements``) as gru_attention's and gru_small's GRUs are; ten Dense heads."""
    from neural_trade.core.config import Config
    from neural_trade.training.custom_model import CustomTrainModel

    inp = tf.keras.Input(shape=(60,), name="close_window")
    trunk = tf.keras.layers.GRU(4, name="tiny_gru")(tf.keras.layers.Reshape((60, 1))(inp))
    outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(trunk) for i in range(10)]
    base = tf.keras.Model(inp, outs, name="tiny_gru_base")
    model = CustomTrainModel(base_model=base, pred_scale=261.0, pred_mean=3.2, config=Config(**overrides),
                             inputs=base.inputs, outputs=base.outputs)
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
    assert len(probe_nodes) > 100                             # the Jacobian loop and the shares, not a stub
    assert not _on_cpu(cond.device)
    assert not [nd.name for nd in probe_nodes if _on_cpu(nd.device)]


def test_the_probes_row_loop_runs_one_row_at_a_time(make_loss_model):
    """NT-354 repair round 2: the probe's row loop, the While in the probe cond's then-branch, runs one row at a time
    (its ``parallel_iterations`` attribute is 1). TF's for_loop otherwise lets tf.while_loop run up to 10 rows at once,
    each with its own forward and backward pass, and the first probed GPU step at batch 1024 ran out of memory in that
    loop (runs/experiments/nt354_gpu_r1/REPORT.md)."""
    nodes = _step_nodes(_tiny(make_loss_model, TRAIN_METRICS_EVERY=1, PROBE_GRADIENTS=True))
    top = {nd.name: nd for fn, nd in nodes if fn == ""}
    (floormod,) = [nd for nd in top.values() if nd.op == "FloorMod" and _dtype(nd) == tf.int64]
    (equal,) = _readers(top, floormod.name)
    (cond,) = _readers(top, equal.name)
    branch = cond.attr["then_branch"].func.name
    loops = [nd for fn, nd in nodes if fn == branch and nd.op in ("While", "StatelessWhile")]
    assert len(loops) == 1, [nd.name for nd in loops]
    assert loops[0].attr["parallel_iterations"].i == 1, loops[0].attr["parallel_iterations"]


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


def test_the_probe_on_step_asks_the_gpu_for_no_kernel_without_a_deterministic_implementation(make_loss_model):
    """NT-354 repair round 1 (2): the traced probe-on train_step has no op off the CPU whose GPU kernel raises under
    ``TF_DETERMINISTIC_OPS=1``, at any depth. Before the repair the probe's Jacobian loop held one
    (``gradient_tape/cond_3/UnsortedSegmentSum``, the gradient of the gather that picked a row), and NT-354's GPU run
    failed on it at the first probed step."""
    bad = _without_deterministic_gpu_kernel(_step_nodes(_tiny(make_loss_model, PROBE_GRADIENTS=True)))
    assert not bad, "\n".join(bad)


def test_no_loop_or_branch_of_the_probe_on_step_takes_a_backend_selectable_layers_outputs():
    """NT-354 repair round 1 (3): in the traced probe-on train_step of a model with a Keras GRU, no While, If or Case
    takes an output of the GRU's backend-selectable call. Before the repair the probe's Jacobian loop captured the
    probe forward pass's GRU intermediates (its TensorList accumulators), and on the GPU Grappler's implementation
    selector swapped that call for cuDNN under the loop: ``function_optimizer failed ... incompatible with expected
    variant`` (NT-354's GPU run). The probe now runs each row's forward pass inside the loop, so the GRU call and its
    gradient sit in one function, as they do in the training step itself."""
    graph_def = _step_graph(_tiny_gru(PROBE_GRADIENTS=True))
    assert any("api_implements" in f.attr for f in graph_def.library.function)    # the GRU is backend-selectable
    bad = _backend_selectable_captures(graph_def)
    assert not bad, "\n".join(bad)
    bad = _without_deterministic_gpu_kernel(_graph_nodes(graph_def))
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
    """NT-354 (2) and repair round 1 (2, 3) on the networks themselves. The tiny models above have no indicator or
    attention layer, so an op in a network would reach the GPU unseen by the fast tests. Each registered model, with
    the shipped defaults: train_step with the probe off and on, and test_step (the validation forward pass, the graph
    inference runs). Every int64 mod op asks for the CPU, no op off the CPU lacks a deterministic GPU kernel, and no
    loop or branch takes a backend-selectable call's outputs. A training step carries the diagnostics' cadence pin
    (and the probe's), so the sweep sees at least one pinned int64 FloorMod there (two with the probe). One trace per
    test: 6 to 68 s each on this machine's CPU under load (runs/impl_logs/nt-354/test_slow_sweep_after_fix.log)."""
    graph_def = _step_graph(_registered(model_name, PROBE_GRADIENTS=probe), step)
    nodes = _graph_nodes(graph_def)
    if step == "train":
        int64_floormods = [nd.name for _, nd in nodes if nd.op == "FloorMod" and _dtype(nd) == tf.int64]
        assert len(int64_floormods) >= (2 if probe else 1), int64_floormods
    bad = _unpinned(nodes) + _without_deterministic_gpu_kernel(nodes) + _backend_selectable_captures(graph_def)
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


def test_the_determinism_check_finds_a_kernel_without_a_deterministic_implementation_at_every_depth():
    """The determinism check fires: an UnsortedSegmentSum at the top level and in a while body, a SegmentSum in a
    cond branch and the gradient of a fused batch norm with training off are reported; the gradient of a fused batch
    norm with training on is not; under a /CPU:0 scope, none is."""
    values = tf.Variable([1.0, 2.0, 3.0])

    def traced(pin):
        scope = (lambda: tf.device("/CPU:0")) if pin else contextlib.nullcontext

        @tf.function
        def step(p):
            with scope():
                a = tf.math.unsorted_segment_sum(values, [0, 1, 0], 2)
                _, b = tf.while_loop(lambda i, acc: i < 2,
                                     lambda i, acc: (i + 1, acc + tf.math.unsorted_segment_sum(values, [1, 0, 1], 2)),
                                     (tf.constant(0), tf.zeros([2])))
                c = tf.cond(p, lambda: tf.math.segment_sum(values, [0, 0, 1]), lambda: tf.zeros([2]))
                x = tf.reshape(values, [1, 1, 1, 3])
                with tf.GradientTape() as tape:
                    tape.watch(x)
                    y_off, _, _ = tf.compat.v1.nn.fused_batch_norm(x, tf.ones([3]), tf.zeros([3]), mean=tf.zeros([3]),
                                                                   variance=tf.ones([3]), is_training=False)
                    y_on, _, _ = tf.compat.v1.nn.fused_batch_norm(x, tf.ones([3]), tf.zeros([3]), is_training=True)
                    total = tf.reduce_sum(y_off) + tf.reduce_sum(y_on)
                d = tape.gradient(total, x)
            return a + b + c, d

        return _graph_nodes(step.get_concrete_function(tf.TensorSpec((), tf.bool)))

    bad = _without_deterministic_gpu_kernel(traced(pin=False))
    assert len(bad) == 4, bad
    assert sum("UnsortedSegmentSum" in line for line in bad) == 2 and any("while_body" in line for line in bad)
    assert any("SegmentSum" in line and "cond" in line and "true" in line for line in bad)
    assert sum("FusedBatchNormGrad" in line for line in bad) == 1           # training off only
    still = _without_deterministic_gpu_kernel(traced(pin=True))
    assert not still, still


def test_the_capture_check_finds_a_gru_intermediate_captured_into_a_jacobian_loop():
    """The capture check fires: TF's own non-pfor Jacobian over a Keras GRU (a forward pass on a persistent tape, then
    one gradient per row in a while loop, as the probe did before the repair) hands the loop the GRU call's outputs.
    The same Jacobian with each row's forward pass inside the loop takes none."""
    inp = tf.keras.Input(shape=(6, 1))
    out = tf.keras.layers.Dense(2)(tf.keras.layers.GRU(3)(inp))
    net = tf.keras.Model(inp, out)
    spec = tf.TensorSpec((None, 6, 1), tf.float32)

    @tf.function
    def forward_outside(x):
        with tf.GradientTape(persistent=True) as tape:
            y = tf.reduce_sum(net(x), axis=0)
        return tape.jacobian(y, net.trainable_variables, experimental_use_pfor=False)

    @tf.function
    def forward_inside(x):
        from tensorflow.python.ops.parallel_for.control_flow_ops import for_loop

        def row(i):
            with tf.GradientTape() as tape:
                y = tf.reduce_sum(net(x), axis=0)
            return tape.gradient(y, net.trainable_variables, output_gradients=tf.one_hot(i, 2),
                                 unconnected_gradients=tf.UnconnectedGradients.ZERO)

        return for_loop(row, [tf.float32] * len(net.trainable_variables), 2)

    outside = forward_outside.get_concrete_function(spec).graph.as_graph_def()
    assert any("api_implements" in f.attr for f in outside.library.function)
    assert _backend_selectable_captures(outside)
    inside = forward_inside.get_concrete_function(spec).graph.as_graph_def()
    assert not _backend_selectable_captures(inside)
