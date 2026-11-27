import datetime as dt
START, END, N = dt.datetime(2017, 3, 1), dt.datetime(2025, 7, 20), 50
span = (END - START).total_seconds()
allv = [(START + dt.timedelta(seconds=span * i / (N - 1))).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%S") for i in range(N)]
climb = [s for i, s in enumerate(allv) if i % 5 != 4]
CLIMB = climb[1::7][:6]
FINAL = climb[4::7][:6]
print("CLIMB (hc4/lab 6):", CLIMB)
print("FINAL (hc4 6):", FINAL)
pool = [s for s in climb if s not in FINAL and s not in CLIMB]
sl = CLIMB + [pool[round(i * (len(pool) - 1) / 23)] for i in range(24)]
sl = [s for s in sl if s in CLIMB or min(abs((dt.datetime.fromisoformat(s) - dt.datetime.fromisoformat(f)).days) for f in FINAL) >= 90]
print("--many (lab 24?):", len(sl), sl)
