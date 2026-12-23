"""NT-445 criterion 4: the time of one poll's fingerprint (`store_fingerprint`) on the real store, for the board's
default sweeps and for every sweep at once (the widest board the panel can show). Read-only: the store's index is
only stat'ed. Run with PYTHONPATH set to the code under test."""
import statistics
import sys
import time
from pathlib import Path

import neural_trade
from neural_trade.experiments.store import RunStore
from neural_trade.notebook import panel_data as PD

store = RunStore(sys.argv[1], Path(sys.argv[2]))
sweeps = PD.list_sweeps(store.root)
default = PD.default_board_sweeps(sweeps)
every = [s.sweep_id for s in sweeps]
# the store holds no sweep: every scenario directory as a board id is the widest poll (records() reads
# <store>/scenarios/<id>/supersede.json and rescore/ for each id)
scen = sorted(p.name for p in (store.root / "scenarios").iterdir() if p.is_dir())
n_rescore = sum(1 for s in scen for _ in ((store.scenario_dir(s) / "rescore").glob("*")
                                         if (store.scenario_dir(s) / "rescore").is_dir() else ()))
print(f"code {Path(neural_trade.__file__).parent}; {len(sweeps)} sweeps, default board {default}; "
      f"{n_rescore} rescore folders under the {len(scen)} scenarios")
for label, ids in (("default board", default), ("every sweep", every), ("every scenario", scen)):
    PD.store_fingerprint(store, ids)          # warm the file-system cache once
    t = []
    for _ in range(50):
        t0 = time.perf_counter()
        PD.store_fingerprint(store, ids)
        t.append(time.perf_counter() - t0)
    print(f"{label} ({len(ids)} sweeps): median {statistics.median(t) * 1e3:.2f} ms, max {max(t) * 1e3:.2f} ms "
          f"over 50 polls")
