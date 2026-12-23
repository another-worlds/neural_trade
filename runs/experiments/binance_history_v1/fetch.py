"""Binance's own minute bars of BTC/USDT, August 2017 to September 2025: the owner's answer to question B (2026-12-23).

Source: the public monthly archives of the exchange (data.binance.vision), each checked against its published SHA-256.
The archives are untrusted data, so run this with -I, from any other folder, and give the data folder as an argument:

    python -I fetch.py get <folder>      # 98 archives and their checksum files into <folder>/raw
    python -I fetch.py build <folder>    # checks every bar, writes the two price files, gaps.csv and manifest.json

Two price files, because the project keeps the summer of 2025 closed (D-020, docs/TACTICAL.md): the days before
2025-07-21 may be used; 2025-07-21 to 2025-09-30 lie in the folder "closed", and no forecast or rule may be scored on
them. For those days this script prints and stores counts only, never a price. Missing minutes stay missing: they are
listed in gaps.csv, and no row is invented. The format is the one of the project's other price files: timestamp (UTC,
the start of the minute), open, high, low, close, volume in BTC.

The exchange itself began its bars late twice, by 20.8 s from 2017-12-04 to 2017-12-18 and by 14.8 s on 2018-02-09 and
10. Such a bar gets the minute in which it began (manifest.json, "late"), so there its end lies that much after the end
of the minute. The first change put two bars into one minute, 2017-12-04 06:00, the first of them 20.8 s long: they are
joined into one ("joined").
"""
import hashlib
import io
import json
import pathlib
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/"
MONTHS = [str(p) for p in pd.period_range("2017-08", "2025-09", freq="M")]
CLOSED = np.datetime64("2025-07-21T00:00", "m")            # the first closed day
END = np.datetime64("2025-10-01T00:00", "m")
OPEN_FILE, CLOSED_FILE = "BTCUSDT_1m_2017-08-17_2025-07-20.csv", "closed/BTCUSDT_1m_2025-07-21_2025-09-30.csv"
FREE, BIGGEST = 5e9, 60e6                                   # bytes: left free on the disk; one archive's table at most
PRICES = ["open", "high", "low", "close"]
NOTE = """Минутные цены BTC/USDT биржи Binance, август 2017 - 20 июля 2025 года (время UTC). Скачано 2026-12-23 с согласия владельца.
Описание, проверки и пропуски: runs/experiments/binance_history_v1/README.md в проекте neural_trade.
The days from 2025-07-21 to 2025-09-30 are closed: see the folder "closed". gaps.csv lists the minutes that the exchange never published.
"""
SHUT = """ЗАКРЫТЫЕ ДНИ, 2025-07-21 - 2025-09-30. Не считать на них ни прогнозы, ни правила, ни доход: это последняя проверка проекта.
CLOSED DAYS. No forecast, rule or profit may be scored on this file, not even in a self-test (D-020).
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(url, tries=5):
    """The bytes behind a public address; a broken connection is tried again, a missing file is not."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or k == tries - 1:
                raise RuntimeError(f"{url}: {e.code}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
        time.sleep(2 ** k)


def one(month, raw):
    """One month's archive on the disk, equal to its published checksum; returns its size in bytes."""
    name = f"BTCUSDT-1m-{month}.zip"
    note = load(BASE + name + ".CHECKSUM").decode("ascii")
    want, named = note.split()
    if named != name:
        raise RuntimeError(f"{month}: the checksum file names {named}")
    goal = raw / name
    if not (goal.exists() and sha(goal.read_bytes()) == want):
        data = load(BASE + name)
        if sha(data) != want:
            raise RuntimeError(f"{month}: the archive differs from its published checksum")
        part = raw / (name + ".part")
        part.write_bytes(data)
        part.replace(goal)
    (raw / (name + ".CHECKSUM")).write_text(note, encoding="ascii")
    return goal.stat().st_size


def get(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < FREE + 1e9:
        raise SystemExit("not enough free space on the disk")
    start = time.time()
    with ThreadPoolExecutor(6) as pool:
        sizes = list(pool.map(lambda m: one(m, raw), MONTHS))
    print(f"{len(sizes)} archives, {sum(sizes) / 1e6:.1f} MB, every one equal to its published checksum; "
          f"{time.time() - start:.0f} s")


def month_table(month, raw):
    """One month's bars and a record of what was found; stops on anything that is not a whole, sane minute bar."""
    name = f"BTCUSDT-1m-{month}.zip"
    data = (raw / name).read_bytes()
    want = (raw / (name + ".CHECKSUM")).read_text(encoding="ascii").split()[0]
    if sha(data) != want:
        raise SystemExit(f"{month}: the archive differs from its published checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        inside = z.infolist()
        if len(inside) != 1 or inside[0].filename != f"BTCUSDT-1m-{month}.csv" or inside[0].file_size > BIGGEST:
            raise SystemExit(f"{month}: unexpected contents of the archive")
        text = z.read(inside[0])
    head = 0 if not text[:1].isdigit() else None
    t = pd.read_csv(io.BytesIO(text), header=head, usecols=range(7))
    t.columns = ["at", *PRICES, "volume", "end"]
    at, end = t["at"].to_numpy("int64"), t["end"].to_numpy("int64")
    unit = 60_000_000 if at.max() > 10 ** 14 else 60_000                # microseconds from 2025 on, milliseconds before
    late = at % unit
    minute = (at // unit).astype("datetime64[m]")
    a, b = np.datetime64(month, "m"), (np.datetime64(month, "M") + 1).astype("datetime64[m]")
    p, v = t[PRICES].to_numpy(float), t["volume"].to_numpy(float)
    sane = np.isfinite(p).all(1) & (p > 0).all(1) & np.isfinite(v) & (v >= 0)
    sane &= (p[:, 2] <= p.min(1)) & (p[:, 1] >= p.max(1))
    note = dict(month=month, sha256=want, bytes=len(data), rows=len(t), unit="us" if unit > 60_000 else "ms",
                header=head == 0, late=[], joined=[], cut_short=int((end - at + 1 != unit).sum()),
                outside=int(((minute < a) | (minute >= b)).sum()), overlap=int((at[1:] <= end[:-1]).sum()),
                not_sane=int((~sane).sum()))
    for s in np.unique(late[late > 0]):
        i = np.nonzero(late == s)[0]
        if i[-1] - i[0] + 1 != len(i):
            raise SystemExit(f"{month}: bars that begin {s} units late are not one stretch")
        note["late"].append(dict(first=str(minute[i[0]]), last=str(minute[i[-1]]), bars=len(i),
                                 seconds=round(float(s) * 60 / unit, 3)))
    twice = np.nonzero(np.diff(minute.astype("int64")) == 0)[0]
    for i in twice:                                                       # bar i ended before bar i + 1 began
        p[i + 1] = p[i, 0], max(p[i, 1], p[i + 1, 1]), min(p[i, 2], p[i + 1, 2]), p[i + 1, 3]
        v[i + 1] += v[i]
        note["joined"].append(str(minute[i]))
    x = pd.DataFrame(dict(minute=minute, open=p[:, 0], high=p[:, 1], low=p[:, 2], close=p[:, 3], volume=v))
    return x.drop(index=twice), note


def holes(minute):
    """(first missing minute, minutes missing) of every hole between neighbouring bars."""
    step = np.diff(minute.astype("int64"))
    at = np.nonzero(step > 1)[0]
    return [(str(minute[i] + 1), int(step[i] - 1)) for i in at]


def write(t, path):
    """The bars as text; read back, every number must be the same."""
    stamp = np.datetime_as_string(t["minute"].to_numpy().astype("datetime64[s]"))
    stamp = np.char.replace(stamp, "T", " ")
    out = pd.DataFrame({"timestamp": stamp, **{c: t[c].to_numpy() for c in [*PRICES, "volume"]}})
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    out.to_csv(part, index=False, lineterminator="\n")
    back = pd.read_csv(part, float_precision="round_trip")
    same = back["timestamp"].equals(out["timestamp"]) and all(np.array_equal(back[c], out[c])
                                                             for c in [*PRICES, "volume"])
    if not same:
        raise SystemExit(f"{path.name}: the file read back differs")
    part.replace(path)
    return dict(file=path.name, rows=len(out), bytes=path.stat().st_size, sha256=sha(path.read_bytes()),
                first=str(stamp[0]), last=str(stamp[-1]))


def build(root):
    raw, start = root / "raw", time.time()
    if shutil.disk_usage(root).free < FREE:
        raise SystemExit("not enough free space on the disk")
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda m: month_table(m, raw), MONTHS))
    notes = [n for _, n in got]
    for n in notes:
        if n["late"] or n["joined"] or n["outside"] or n["overlap"] or n["not_sane"] or n["header"]:
            print("look at:", {k: v for k, v in n.items() if k not in ("sha256", "bytes")})
    wrong = sum(n["outside"] + n["overlap"] + n["not_sane"] for n in notes)
    if wrong:
        raise SystemExit(f"{wrong} bars need a decision before a file is written")
    t = pd.concat([x for x, _ in got], ignore_index=True)
    minute = t["minute"].to_numpy().astype("datetime64[m]")
    if (np.diff(minute.astype("int64")) <= 0).any() or minute[-1] != END - 1:
        raise SystemExit("the months do not follow one another, or the last minute is missing")
    gaps = holes(minute)
    shut = minute >= CLOSED
    files = {"open": write(t[~shut], root / OPEN_FILE), "closed": write(t[shut], root / CLOSED_FILE)}
    pd.DataFrame(gaps, columns=["first_missing_minute", "minutes"]).to_csv(root / "gaps.csv", index=False)
    year = minute.astype("datetime64[Y]").astype(int) + 1970
    lost = pd.DataFrame(gaps, columns=["at", "n"])
    lost["year"] = lost["at"].str[:4].astype(int)
    by = {int(y): dict(rows=int((year == y).sum()), holes=int((lost.year == y).sum()),
                       minutes_missing=int(lost.n[lost.year == y].sum()),
                       longest=int(lost.n[lost.year == y].max()) if (lost.year == y).any() else 0,
                       minutes_without_trades=int(((year == y) & ~shut & (t["volume"].to_numpy() == 0)).sum()))
          for y in np.unique(year)}
    out = dict(source=BASE, months=len(MONTHS), first=str(minute[0]), last=str(minute[-1]), rows=len(t),
               late=[s for n in notes for s in n["late"]], joined=[s for n in notes for s in n["joined"]],
               bars_cut_short=sum(n["cut_short"] for n in notes), holes=len(gaps), minutes_missing=int(lost.n.sum()),
               longest=sorted(gaps, key=lambda g: -g[1])[:12], by_year=by, files=files, archives=notes)
    (root / "manifest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (root / "READ_FIRST.txt").write_text(NOTE, encoding="utf-8")
    (root / "closed" / "READ_FIRST.txt").write_text(SHUT, encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "archives"}, indent=1))
    print(f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"get": get, "build": build}[sys.argv[1]](pathlib.Path(sys.argv[2]))
