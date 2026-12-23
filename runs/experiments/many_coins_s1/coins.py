"""Prices of many coins for the owner's idea of 2026-12-23 ("разные активы ... предсказатель для многих активов в параллели и ... метамодель").

    python -I coins.py daily <folder>      # every coin that ever traded against USDT on Binance, daily bars, the removed coins included -> daily.npz
    python -I coins.py minutes <folder>    # one-minute bars from 2018-11 of the coins that led by turnover at the start of a year -> minute/<coin>.npz
    python -I coins.py second <folder>     # for the second look (SPEC_second.md): the leaders of 2025 and 2026 up to 2026-09-22 08:38 -> second/plan.json, second/minute/<coin>.npz

Source: the open monthly archives of the exchange, as in binance_history_v1. ``daily`` and ``minutes`` keep only days before 2025-07-21.
The coins of a year are chosen by the turnover of the 90 days before it, so no list of today's survivors is used."""
import hashlib
import http.client
import io
import json
import os
import pathlib
import re
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

LIST, FILES = "s3-ap-northeast-1.amazonaws.com", "data.binance.vision"
ROOT = "data/spot/monthly/klines/"
LAST, END = "2025-07", np.datetime64("2025-07-21", "D")
DAY0 = np.datetime64("2017-08-17", "D")
# not a price of its own: dollars and other money, gold, wrapped copies of a coin
MONEY = set("USDC BUSD TUSD USDP PAX USDS USDSB DAI FDUSD UST USTC SUSD AEUR EUR EURI GBP AUD BRL TRY RUB UAH NGN ZAR IDRT BIDR BKRW XUSD USD1 BFUSD USDE RLUSD PAXG XAUT WBTC WBETH BETH BNSOL".split())
YEARS, TOP, OLD, WINDOW = (2019, 2020, 2021, 2022, 2023, 2024, 2025), 8, 120, 90
here = threading.local()


def fetch(host, path, tries=6):
    """The bytes behind a public address over a connection that each thread keeps open."""
    for k in range(tries):
        try:
            c = getattr(here, host.replace(".", "_").replace("-", "_"), None)
            if c is None:
                c = http.client.HTTPSConnection(host, timeout=60)
                setattr(here, host.replace(".", "_").replace("-", "_"), c)
            c.request("GET", path)
            r = c.getresponse()
            data = r.read()
            if r.status == 200:
                return data
            if r.status in (403, 404):
                return None
        except (OSError, http.client.HTTPException):
            setattr(here, host.replace(".", "_").replace("-", "_"), None)
        time.sleep(1.5 ** k)
    raise RuntimeError(f"{path}: no answer")


def listing(prefix, folders):
    """Names below a prefix of the archive, a thousand at a time."""
    out, after = [], ""
    while True:
        text = fetch(LIST, f"/data.binance.vision?prefix={prefix}" + ("&delimiter=/" if folders else "") + (f"&marker={after}" if after else "")).decode("utf-8")
        got = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>" if folders else r"<Key>([^<]+)</Key>", text)
        out += got
        if "<IsTruncated>true</IsTruncated>" not in text or not got:
            return out
        after = got[-1]


def coins():
    names = [p[len(ROOT):-1] for p in listing(ROOT, True)]
    base = {n[:-4] for n in names if n.endswith("USDT") and re.fullmatch(r"[A-Z0-9]+", n)}
    lever = {b for b in base if b.endswith(("BULL", "BEAR")) or b.endswith("UP") and b[:-2] + "DOWN" in base or b.endswith("DOWN") and b[:-4] + "UP" in base}
    return sorted(base - lever - MONEY - {""}), len(names), sorted(lever)


def table(data, name):
    """Open time in the exchange's own unit, and open, high, low, close, volume, turnover in USDT."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        inside = z.infolist()
        if len(inside) != 1 or inside[0].filename != name or inside[0].file_size > 60e6:
            raise RuntimeError(f"{name}: unexpected contents")
        text = z.read(inside[0])                        # reading checks the CRC of the archive
    t = pd.read_csv(io.BytesIO(text), header=None if text[:1].isdigit() else 0, usecols=[0, 1, 2, 3, 4, 5, 7]).to_numpy(float)
    ms = np.where(t[:, 0] > 1e14, t[:, 0] / 1000, t[:, 0])
    return ms, t[:, 1:]


def daily(root):
    t0 = time.time()
    names, every, lever = coins()
    print(f"{every} pairs in the archive, {len(names)} coins against USDT after leaving out {len(lever)} leveraged tokens and money; {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(16) as pool:
        keys = list(pool.map(lambda n: [k for k in listing(f"{ROOT}{n}USDT/1d/", False) if k.endswith(".zip") and k[-11:-4] <= LAST], names))
        jobs = [(n, k) for n, q in zip(names, keys) for k in q]
        print(f"{len(jobs)} monthly files, {time.time() - t0:.0f} s", flush=True)
        got = list(pool.map(lambda j: (j[0], table(fetch(FILES, "/" + j[1]), j[1].rsplit("/", 1)[1][:-4] + ".csv")), jobs))
    days, col = int((END - DAY0).astype(int)), {n: i for i, n in enumerate(names)}
    x = np.full((days, len(names), 6), np.nan)
    for n, (ms, v) in got:
        d = (ms // 86_400_000).astype(int) - int(DAY0.astype("datetime64[D]").astype(int))
        ok = (d >= 0) & (d < days)
        x[d[ok], col[n]] = v[ok]
    keep = np.isfinite(x[:, :, 3]).any(0)
    np.savez_compressed(root / "daily.npz", names=np.array(names)[keep], day0=str(DAY0), **{k: x[:, keep, i] for i, k in enumerate(("open", "high", "low", "close", "volume", "turnover"))})
    print(f"{int(keep.sum())} coins, {days} days, {time.time() - t0:.0f} s", flush=True)


def leaders(root, day, top=TOP, old=OLD):
    """The coins with the largest median turnover of the WINDOW days before ``day``; only coins listed for ``old`` days and still traded on the day before."""
    z = np.load(root / "daily.npz")
    i = int((np.datetime64(day, "D") - DAY0).astype(int))
    c, q = z["close"][:i], z["turnover"][i - WINDOW:i]
    ok = np.isfinite(c[-1]) & (np.isfinite(c).sum(0) >= old)
    size = np.where(ok, np.nanmedian(np.where(np.isfinite(q), q, 0.0), 0), -1.0)
    best = np.argsort(-size, kind="stable")[:top]
    return [(str(z["names"][k]), float(size[k])) for k in best if size[k] > 0]


def one_month(name, month):
    f = f"{name}USDT-1m-{month}"
    path = f"/{ROOT}{name}USDT/1m/{f}.zip"
    data = fetch(FILES, path)
    if data is None:
        return None
    if hashlib.sha256(data).hexdigest() != fetch(FILES, path + ".CHECKSUM").decode("ascii").split()[0]:
        raise RuntimeError(f"{f}: differs from its published checksum")
    return table(data, f + ".csv")


def minutes(root):
    """The leaders of every year, each with its whole history from 2018-11 on."""
    t0, plan, need = time.time(), {}, {}
    for y in YEARS:
        plan[y] = leaders(root, f"{y}-01-01")
        for n, _ in plan[y]:
            need[n] = [str(p) for p in pd.period_range("2018-11", LAST, freq="M")]
    need.pop("BTC")                                                   # already in binance_history_v1
    (root / "plan.json").write_text(json.dumps({str(y): p for y, p in plan.items()}, indent=1), encoding="utf-8")
    print({y: [n for n, _ in p] for y, p in plan.items()}, f"\n{len(need)} coins beside bitcoin", flush=True)
    (root / "minute").mkdir(exist_ok=True)
    a, b = np.datetime64("2018-11-01", "m").astype(int), END.astype("datetime64[m]").astype(int)
    if not (root / "minute/BTC.npz").exists():
        t = pd.read_csv(root.parent / "nt_binance_hist/BTCUSDT_1m_2017-08-17_2025-07-20.csv")
        k = t.pop("timestamp").to_numpy("datetime64[m]").astype(np.int64) - a
        x = np.full((int(b - a), 5), np.nan, np.float32)
        x[k[k >= 0]] = t.to_numpy(float)[k >= 0]
        np.savez(root / "minute/BTC.npz", first="2018-11-01", bars=x)
        print(f"BTC: {np.isfinite(x[:, 3]).sum()} minutes", flush=True)
    with ThreadPoolExecutor(8) as pool:
        for n in need:
            if (root / f"minute/{n}.npz").exists():
                continue
            if shutil.disk_usage(root).free < 10e9:
                raise SystemExit("less than 10 GB would stay free on the disk")
            x = np.full((int(b - a), 5), np.nan, np.float32)
            months = 0
            for got in pool.map(lambda m, n=n: one_month(n, m), need[n]):
                if got is None:                                       # not listed yet, or gone
                    continue
                months += 1
                k = (got[0] // 60_000).astype(np.int64) - a
                ok = (k >= 0) & (k < len(x))
                x[k[ok]] = got[1][ok, :5]
            np.savez(root / f"minute/{n}.npz", first="2018-11-01", bars=x)
            print(f"{n}: {months} months, {np.isfinite(x[:, 3]).sum()} minutes, {time.time() - t0:.0f} s", flush=True)


def second(root):
    """The list of 2026 needs the turnover of October to December 2025; its new coins need their whole history; the others only the months after June 2025."""
    t0, out = time.time(), root / "second"
    (out / "minute").mkdir(exist_ok=True, parents=True)
    names, _, _ = coins()
    months = [str(p) for p in pd.period_range("2025-08", "2025-12", freq="M")]
    with np.load(root / "daily.npz") as z:
        old = {str(n): int(np.isfinite(z["close"][:, i]).sum()) for i, n in enumerate(z["names"])}
    a, days = np.datetime64("2025-08-01", "D").astype(int), 153
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda j: fetch(FILES, f"/{ROOT}{j[0]}USDT/1d/{j[0]}USDT-1d-{j[1]}.zip"), [(n, m) for n in names for m in months]))
    size, seen = np.zeros((len(names), days)), np.zeros((len(names), days), bool)
    for k, data in enumerate(got):
        if data:
            n, m = names[k // len(months)], months[k % len(months)]
            ms, v = table(data, f"{n}USDT-1d-{m}.csv")
            d = (ms // 86_400_000).astype(int) - a
            size[k // len(months), d], seen[k // len(months), d] = v[:, 5], True
    ok = seen[:, -1] & (seen.sum(1) + np.array([old.get(n, 0) for n in names]) >= OLD)
    best = np.argsort(-np.where(ok, np.median(size[:, -WINDOW:], 1), -1.0), kind="stable")[:TOP]
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8")) | {"2026": [(names[k], float(np.median(size[k, -WINDOW:]))) for k in best]}
    (out / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    now = [n for n, _ in plan["2026"]]
    print(f"leaders of 2026: {now}, {time.time() - t0:.0f} s", flush=True)
    first, end = (int(np.datetime64(q, "m").astype(np.int64)) for q in ("2018-11-01", "2026-09-22T08:38"))        # from that minute on every day is closed
    with ThreadPoolExecutor(8) as pool:
        for n in sorted({n for p in plan.values() for n, _ in p}):
            have, new = root / f"minute/{n}.npz", out / f"minute/{n}.npz"
            if new.exists():
                continue
            if n not in now + [c for c, _ in plan["2025"]]:                                                          # it leads no year of this look: the same file
                os.link(have, new)
                continue
            x = np.full((end - first, 5), np.nan, np.float32)
            if have.exists():
                with np.load(have) as z:
                    x[:len(z["bars"])] = z["bars"]
            for data in pool.map(lambda m, n=n: one_month(n, m), [str(p) for p in pd.period_range("2025-07" if have.exists() else "2018-11", "2026-09", freq="M")]):
                if data is not None:
                    k = (data[0] // 60_000).astype(np.int64) - first
                    keep = (k >= 0) & (k < len(x))
                    x[k[keep]] = data[1][keep, :5]
            np.savez(new, first="2018-11-01", bars=x)
            t = np.nonzero(np.isfinite(x[:, 3]))[0]
            print(f"{n}: {len(t)} minutes to {np.datetime64(first + int(t[-1]), 'm')}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    folder = pathlib.Path(sys.argv[2])
    folder.mkdir(exist_ok=True)
    {"daily": daily, "minutes": minutes, "second": second}[sys.argv[1]](folder)
