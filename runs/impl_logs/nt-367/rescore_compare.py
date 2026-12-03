import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8")); a = json.load(open(sys.argv[2], encoding="utf-8"))
print("before new_code", b["new_code"], "after new_code", a["new_code"])
for name in b["scenarios"]:
    x, y = b["scenarios"][name], a["scenarios"][name]
    print(f"{name}: cells {x['n_cells']}={y['n_cells']} rows {x['n_rows']}={y['n_rows']} "
          f"cells.csv identical {x['cells'] == y['cells']} leaderboard identical {x['leaderboard'] == y['leaderboard']} "
          f"wall {x['wall_s']} s -> {y['wall_s']} s (+{y['wall_s'] - x['wall_s']:.1f} s, {(y['wall_s'] - x['wall_s']) / x['n_cells']:.1f} s/cell)")
    top = x["leaderboard"][0]
    k = [c for c in top if "sharpe_net_mean" in c][0]
    print(f"   top row {top.get('id') or top.get('configuration')}: {k} {top[k]} (after {y['leaderboard'][0][k]})")
