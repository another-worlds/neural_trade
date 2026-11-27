"""probe_synth.part2 with a predictor as persistent as the real stored P(up) (lag-1 autocorrelation ~0.84-0.89,
probe_purge output), phi 0.85."""
import json
import sys

sys.path.insert(0, "D:/Разобрать/nt/acc_scratch/eval-audit")
from probe_synth import part2  # noqa: E402

if __name__ == "__main__":
    o = part2(phi=0.85)
    print(json.dumps(o, indent=1))
    json.dump(o, open("D:/Разобрать/nt/acc_scratch/eval-audit/synth_probe_phi085.json", "w"), indent=1)
