"""NT-415: the GPU's PCIe link under load. About 25 s of small GPU work (launch-bound) and a host-to-device copy
loop, while nvidia-smi samples the link generation and width. Prints the samples and the achieved copy bandwidth."""
import subprocess, time
import neural_trade  # noqa: F401
import numpy as np
print("start", flush=True)
import tensorflow as tf
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,clocks.sm,"
                        "utilization.gpu", "--format=csv,noheader", "-lms", "1000"], stdout=open("pcie_probe_smi.csv", "w"))
tf.random.set_seed(0)
x = tf.random.normal((256, 256))
f = tf.function(lambda a: tf.reduce_sum(tf.matmul(a, a)))
f(x).numpy()
t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < 10:
    f(x).numpy(); n += 1
print(f"small synced op: {1e6 * (time.perf_counter() - t0) / n:.0f} us per call ({n} calls)")
h = np.random.rand(64, 1024, 1024).astype(np.float32)  # 256 MB
with tf.device("/GPU:0"):
    tf.identity(tf.constant(h)).numpy().sum()
    t0 = time.perf_counter(); k = 0
    while time.perf_counter() - t0 < 10:
        tf.reduce_sum(tf.constant(h)).numpy(); k += 1
print(f"host to device: {k * h.nbytes / (time.perf_counter() - t0) / 1e9:.2f} GB/s ({k} copies of 256 MB)")
smi.kill()
print(open("pcie_probe_smi.csv").read())
