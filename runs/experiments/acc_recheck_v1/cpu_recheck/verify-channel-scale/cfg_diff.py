import yaml
a = yaml.safe_load(open("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0/config.yaml", encoding="utf-8"))
b = yaml.safe_load(open("D:/Разобрать/nt/neural_trade/configs/default.yaml", encoding="utf-8"))
for k in sorted(set(a) | set(b)):
    if a.get(k, "<absent>") != b.get(k, "<absent>"):
        print(f"{k}: cell={a.get(k, '<absent>')!r}  default={b.get(k, '<absent>')!r}")
