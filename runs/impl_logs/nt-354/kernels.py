"""Which GPU kernels this TF build registers for the Mod family and Equal (evidence for NT-354)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402
from tensorflow.python.framework import kernels  # noqa: E402

print("tf", tf.__version__)
for op in ("FloorMod", "Mod", "TruncateMod", "Equal"):
    kl = kernels.get_registered_kernels_for_op(op)
    for k in kl.kernel:
        if k.device_type != "GPU":
            continue
        types = []
        for c in k.constraint:
            vals = c.allowed_values.list.type
            types.append(f"{c.name}=" + ",".join(tf.dtypes.as_dtype(t).name for t in vals))
        print(f"{op:12s} GPU label={k.label!r} host_memory_arg={list(k.host_memory_arg)} {' '.join(types)}")
