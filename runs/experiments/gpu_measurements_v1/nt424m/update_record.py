"""NT-424 criterion 3: write today's reference cell measurement into parallel_by_layout.json (history kept)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "parallel_by_layout.json"
lone = json.loads((HERE / "result_lone.json").read_text(encoding="utf-8"))
pair = json.loads((HERE / "result_pair.json").read_text(encoding="utf-8"))

CARD, RESERVE = 12282, 1100
per_cell = int(max(lone["per_cell_mib"], pair["per_cell_mib"]) + 0.999)       # 3282
memory_max_n = (CARD - RESERVE) // per_cell                                       # 3
RUNS = ["20261209T003311Z-c2aeef06-95df26da-nt424m_lone", "20261209T004111Z-c2aeef06-95df26da-nt424m_pair1",
        "20261209T004111Z-c2aeef06-95df26da-nt424m_pair2"]
when = "2026-12-09T00:33Z/2026-12-09T00:50Z"
src = (f"NT-424 criterion 3 (runs/experiments/gpu_measurements_v1/nt424m/, NOTES_nt424.md): today's default reference "
       f"cell (configs/default.yaml at c2aeef06, OHLCV input with 14 families (D-047), the hygiene bundle (D-073), "
       f"BATCH_SIZE 256), 4 epochs. Lone cell {RUNS[0]}: peak {lone['fb_peak_mib']:.0f} MiB with "
       f"{lone['fb_before_mib']:.0f} in use before, {lone['per_cell_mib']:.0f} MiB; N = 2 pair {RUNS[1]}, {RUNS[2]} "
       f"started together: peak {pair['fb_peak_mib']:.0f} MiB with {pair['fb_before_mib']:.0f} before, "
       f"{pair['per_cell_mib']:.1f} MiB each (nvidia-smi memory.used every 500 ms; TensorFlow created each device with a "
       f"9,404 MB limit and grew to about 3.3 GB). The larger of the two, rounded up")
n_note = (f"allowed_n 1, not the memory rule's {memory_max_n}: the N = 2 pair fits the card ({pair['fb_peak_mib']:.0f} of "
          f"{CARD} MiB) but each cell ran 1.89x and 1.90x slower than the lone cell (sec_per_step of epochs 1-3: lone "
          f"0.3761, pair 0.7096 and 0.7163), a throughput gain of 1.06x, and above the collapse line (1.5x), so a "
          f"--parallel 2 sweep would gain nothing and trip the watch. Measured in the machine's slow regime (NT-415, "
          f"PCIe gen 1 x8 under load in every sample); NT-035's 1.24x at N = 2 was the fast regime with close-only "
          f"input. Re-measure after question N.")

doc = json.loads(REC.read_text(encoding="utf-8"))
ent = doc["layouts"]["reference"]
for h in ent["history"]:
    h["current"] = False
ent["history"].append({"per_cell_gpu_mib": per_cell, "per_cell_batch_size": 256, "allowed_n": 1,
                       "memory_max_n": memory_max_n, "measured_utc": when,
                       "source": "NT-424 criterion 3 (nt424m: one lone cell, one N = 2 pair; slow regime, gen 1 x8)",
                       "runs": RUNS, "commit": "c2aeef06", "pcie_link_under_load": "gen 1 x8 (max gen 4 x16)",
                       "recorded_by": "NT-424", "current": True})
ent.update(per_cell_gpu_mib=per_cell, per_cell_batch_size=256, allowed_n=1, memory_max_n=memory_max_n,
           per_cell_source=src, allowed_n_note=n_note, measured_utc=when,
           setup=("BTC/USDT 1-minute (binance_btcusdt_1min_ccxt.csv), the reference tscv layout (MAX_SEQUENCE_COUNT "
                  "53,280, N_FOLDS 5), LOOKBACK 60, HORIZON_STEPS [10,15,20], BATCH_SIZE 256, OHLCV input (D-047), "
                  "the hygiene bundle (D-073), RTX 4070 Ti, TF 2.10"),
           source=("NT-424 criterion 3, runs/experiments/gpu_measurements_v1/NOTES_nt424.md; the older NT-035 record "
                   "(parallel_n.json, close-only input before D-047) stays in 'record' for its utilisation levels and "
                   "in 'history'"))
doc["item"] = "NT-424"
doc["written_utc"] = "2026-12-09"
REC.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(per_cell, memory_max_n)
