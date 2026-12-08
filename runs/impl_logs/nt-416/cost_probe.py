"""NT-416 cost check without a GPU job: the real nvidia-smi, a stubbed GPU call (0.336 ms, NT-415's slow-regime latency).
The link reads idle here (no load from this process), so the gen/width values are not a regime reading."""
import json
import time

from neural_trade.utils.gpu_regime import gpu_regime


def make():
    def call():
        t = time.perf_counter()
        while time.perf_counter() - t < 0.000336:
            pass
    return call


for i in range(5):
    rec = gpu_regime(["/physical_device:GPU:0"], make_call=make)
    print(json.dumps({"seconds": rec["seconds"], "pcie_seconds": rec["pcie"].get("seconds"), "status": rec["status"],
                      "n_calls": rec["synced_call"].get("n_calls"), "gpu0": rec["pcie"].get("gpus", [{}])[0]}))
print(json.dumps(rec, indent=1))
