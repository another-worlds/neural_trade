"""other_years_s3: which blocks, one market file and one settings file per cell (SPEC.md "Blocks").

python plan.py        -> folds.json, cell_specs/*.yaml, queue_lines.jsonl, and D:/Разобрать/nt/nt_hyp_data/wide/b<k>.csv. No score is computed here.
python plan.py verify -> the project's own code (neural_trade.data.plan) places every fold; its first and last minutes against folds.json (out/verify.txt)
The blocks lie on the grid of the 261 Bitstamp blocks that freshness_s1 and har_plus_s1 scored (14,851 minutes each, from 2018-03-01), so their stored baselines
stand for the same minutes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WT, DEEP, OUT = HERE.parents[2], Path("D:/Разобрать/nt/nt_hyp_data/deep/bitstamp"), Path("D:/Разобрать/nt/nt_hyp_data/wide")
OOS, LAY, TRAIN, BEFORE, AFTER = 14851, 103437, 43200, 4320, 1800      # LAY: from the first training minute to the first scored one, as on the Binance blocks
N, FIRST = 15, "2021-01-01"
# days that an earlier network study of the project scored on this market (UTC, a day wider on both sides): capacity_v1 and acc_recheck_v1, loss_prune_v1, long_360d_stab
USED = [("2023-01-11", "2023-03-07"), ("2023-12-06", "2024-03-04"), ("2025-06-23", "2025-07-21")]


def blocks(minute):
    """The grid numbers of the scored blocks: 15, as evenly spread as the grid allows; one that touches used days moves to the nearest free place."""
    m0 = int(minute[0])
    at = lambda q: int(pd.Timestamp(q).value // 60_000_000_000) - m0  # noqa: E731
    s0 = at("2018-03-01")
    used = [(at(a), at(b)) for a, b in USED]
    free = lambda k: (s0 + k * OOS - LAY >= at(FIRST)) and all(s0 + k * OOS + OOS + 20 <= a or s0 + k * OOS >= b for a, b in used)  # noqa: E731
    ok = [k for k in range(261) if free(k)]
    want = np.linspace(ok[0], ok[-1], N)
    pick = [min(ok, key=lambda k: (abs(k - w), k)) for w in want]
    assert len(set(pick)) == N and min(np.diff(pick)) * OOS >= LAY + OOS, "two folds would share minutes"
    return [(k, s0 + k * OOS) for k in pick]


def main():
    sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
    from prep import load
    minute = np.load(DEEP / "minute.npy", mmap_mode="r")
    df, miss = load("bitstamp")
    assert np.array_equal(df["m"].to_numpy(), minute) and np.array_equal(df["close"].to_numpy(), np.load(DEEP / "close.npy", mmap_mode="r"))
    OUT.mkdir(parents=True, exist_ok=True)
    (HERE / "cell_specs").mkdir(exist_ok=True)
    stamp = lambda i: pd.Timestamp(int(minute[i]) * 60, unit="s")  # noqa: E731
    F, lines = [], []
    for seed, (k, s) in enumerate(blocks(minute)):
        start, a, b = s - LAY, s - LAY - BEFORE, s + OOS + AFTER
        d = df.iloc[a:b][["open", "high", "low", "close", "volume"]]
        d.insert(0, "timestamp", pd.to_datetime(df["m"].iloc[a:b] * 60, unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"))
        path = OUT / f"b{k}.csv"
        d.to_csv(path, index=False)
        # the project keeps its last fold for the final test, so a second start, a day later, takes that place and is never trained
        starts = [stamp(start).isoformat(), stamp(start + 1440).isoformat()]
        spec = dict(schema_version=1, name="other_years_s3", description="Today's default network on days of 2021 to 2025 (SPEC.md). One cell.",
                    base_config=str(WT / "configs/default.yaml").replace("\\", "/"),
                    overrides=dict(CSV_PATH=str(path).replace("\\", "/"), FOLD_LAYOUT="timed", TRAIN_MINUTES=TRAIN, VAL_MINUTES=30000, CAL_MINUTES=30000, TEST_MINUTES=OOS,
                                   FOLD_STARTS=starts, N_FOLDS=2, SHUFFLE_BUFFER=0, BATCH_SIZE=1024, EPOCHS=14, DETERMINISTIC_GRU=False),
                    variants={f"b{k}": {}}, folds=[-2], seeds=[seed], strategy=dict(name="calibrated_quantile", params={}), backtest={}, run=dict(calibrate=True, save_artifacts=True))
        p = HERE / f"cell_specs/b{k}.yaml"
        p.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
        F.append(dict(block=k, seed=seed, oos=s, first=a, csv=str(path).replace("\\", "/"), bars=len(d), missing=int(miss[a:b].sum()), day=str(stamp(s).date()), train_from=str(stamp(start).date()),
                      usable=float(np.load(DEEP / "ok.npy", mmap_mode="r")[s:s + OOS].mean())))
        lines.append(json.dumps(dict(id=f"other_years_b{k}_fast", study="other_years_s3", est_min=8.5, timeout_min=45, spec=str(p).replace("\\", "/"), max_commit=51), ensure_ascii=False))
    json.dump(F, open(HERE / "folds.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    (HERE / "queue_lines.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for f in F:
        print(f"b{f['block']} seed {f['seed']}: trained from {f['train_from']}, scored from {f['day']}; {f['bars']} bars, {f['missing']} without a trade record, {f['usable']:.1%} of the scored minutes usable")
    print("blocks between neighbours:", np.diff([f["block"] for f in F]).tolist())


def verify():
    """The engine's own plan for every cell: does it train, tune, calibrate and score on the minutes of folds.json?"""
    sys.path.insert(0, str(WT / "src"))
    from neural_trade.core.config import Config
    from neural_trade.data.plan import make_plan
    base, minute, lines, bad, seen = yaml.safe_load(open(WT / "configs/default.yaml", encoding="utf-8")), np.load(DEEP / "minute.npy", mmap_mode="r"), [], 0, []
    for f in json.load(open(HERE / "folds.json", encoding="utf-8")):
        spec = yaml.safe_load(open(HERE / f"cell_specs/b{f['block']}.yaml", encoding="utf-8"))
        cfg = Config(**{**base, **spec["overrides"], "FOLD_INDEX": spec["folds"][0]})
        d = pd.read_csv(f["csv"], parse_dates=["timestamp"])
        plan = make_plan(cfg, d)
        fold = plan.fold(spec["folds"][0])
        at = {b: f["first"] + plan.anchors[getattr(fold, b)] - 1 for b in ("train", "val", "cal", "test")}      # decision bars, as positions in the market's arrays
        s = f["oos"]
        want = dict(train=(s - LAY, s - LAY + TRAIN - 1), test=(s, s + OOS - 1))
        ok = all((int(at[b][0]), int(at[b][-1])) == w for b, w in want.items()) and (int(at["cal"][0]), int(at["cal"][-1])) == (s - 30079, s - 80)
        ok &= all(len(at[b]) == n for b, n in (("train", TRAIN), ("val", 30000), ("cal", 30000), ("test", OOS))) and int(at["train"][-1]) + 20 < int(at["val"][0]) and int(at["val"][-1]) + 20 < int(at["cal"][0])
        ok &= bool(np.array_equal(pd.to_datetime(d["timestamp"]).to_numpy().astype("datetime64[m]").astype("int64"), np.asarray(minute[f["first"]:f["first"] + len(d)])))
        seen.append((int(at["train"][0]) - 60, int(at["test"][-1]) + 20))
        bad += not ok
        lines.append(f"b{f['block']}: " + ", ".join(f"{b} {pd.Timestamp(int(minute[a[0]]) * 60, unit='s'):%Y-%m-%d %H:%M} to {pd.Timestamp(int(minute[a[-1]]) * 60, unit='s'):%Y-%m-%d %H:%M} ({len(a)})" for b, a in at.items()) + (" as planned" if ok else " DIFFERENT"))
    apart = min(b[0] - a[1] for a, b in zip(seen, seen[1:]))
    lines.append(f"{len(lines) - bad} of {len(lines)} cells as planned; the smallest distance between the minutes that two folds read, targets and the 60 minutes before the first window included: {apart} minutes")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/verify.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 1 if bad or apart <= 0 else 0


if __name__ == "__main__":
    sys.exit(verify() if sys.argv[1:] == ["verify"] else main())
