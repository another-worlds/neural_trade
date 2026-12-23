# binance_history_v1: Binance's own minutes of BTC/USDT, August 2017 to September 2025

The owner's answer to question B (NT-308, option (c)): the data are downloaded and checked. Nothing was trained on them and no forecast or rule was scored.

**The owner's words,** passed on by another session of the owner's with the question they answer:
- 2026-12-23 18:57: «Да, пусть скачает».
- 19:19: «да», after a summary of what would be downloaded: the minute prices of BTC/USDT from August 2017 to September 2025, from Binance's open files, about 500 MB on disk D:.

The days after 2026-10-12, which `forward_v1` needs, were not part of the question. They are not downloaded, and they need the owner's word (not before 2027-01-24).

## Where it is

`D:/Разобрать/nt/nt_binance_hist/`, 480 MB, not in git. No existing file was changed; `Bitcoin_BTCUSDT.csv` stays as it is.

| file | what | rows | SHA-256 begins |
|---|---|---|---|
| `BTCUSDT_1m_2017-08-17_2025-07-20.csv` | the days that may be used | 4,159,998 | 85b01cfc |
| `closed/BTCUSDT_1m_2025-07-21_2025-09-30.csv` | **closed days** | 103,680 | 1114327c |
| `gaps.csv` | the minutes the exchange never published | 34 holes | |
| `raw/` | the 98 monthly archives with their published checksums | | |
| `manifest.json` | everything above in numbers, every archive's SHA-256 (a copy in `out/`) | | |

The format is the one of the project's other price files: `timestamp` (UTC, the start of the minute), `open`, `high`, `low`, `close`, `volume` in BTC.

**The closed days** are 2025-07-21 to 2025-09-30, the end of the old long file that the project protects (D-020, D-071 (3), `docs/TACTICAL.md`). They lie in a file of their own, because twice during this night a script of ours read other closed
days (of 2026) by mistake. No forecast, rule or profit may be scored on them. The scripts here print and store counts for those days, never a price.

## What was checked

- **Complete:** all 98 archives equal their published checksums. No bar overlaps the next one, none has an impossible price, and a second build gave the same two files bit for bit.
- **The same source as before:** June 2025, which another session downloaded in October, is equal in every number (43,200 rows). The later Binance file (`nt_fwd_data`) begins one minute after the last row here.
- **The right clock:** in 94 of 95 months the one-minute returns of Binance and Bitstamp agree best without any shift, searched over six hours to both sides. The exception is September 2017, when both correlations are near zero
  (0.08 against 0.07). So the repaired clock of the Bitstamp file, on which this night's studies stand, is right as well.
- **The project reads it:** its own loader takes all 4,159,998 rows and drops the 2,677 windows that touch a hole.

## What to know before using it

- **Holes.** 8,562 minutes are missing (0.2%), all but 80 of them before 2022: outages of the exchange, the longest 33.5 hours on 2018-02-08. No row was invented for them, so use `GAP_POLICY: drop` (the default).
- **Thin first months.** In 12% of the minutes of 2017 nobody traded; later that is rare.
- **Late bars.** From 2017-12-04 to 2017-12-18 the exchange began its bars 20.8 s after the whole minute, and on 2018-02-09 and 10 14.8 s after it. They carry the minute in which they began. Two bars that began in one minute
  (2017-12-04 06:00) are joined.
- **The same day on the other exchange is the same evidence.** Since 2021 the moves over 15 minutes of the two exchanges correlate by 0.99 (median month; 0.94 to 0.97 in 2018 to 2020).

## What these days can prove, and what not

- **A change of the network: yes.** With the night's layout (30 days of training, 41.7 days to choose and calibrate, 14,851 scored minutes) the file holds 35 folds that share no minute. On 30 of them neither
  `other_years_s3` nor an earlier network study that its `plan.py` names has scored a day on Bitstamp. If only the training minutes must differ, it is 91 folds, 73 of them new. The tactical session's short screens are not in that
  list.
- **HAR in the variance head's place (NT-438 (6)): yes, with one reserve.** The rule V1 of `other_years_s3` needs 25 to 31 new blocks. HAR itself has been scored on all these days on Bitstamp, the network has not. Thirty cells of about nine
  minutes are 4.5 GPU-hours (an estimate from that study's cells), above the limit of three for one study. Since the owner's word of 19:44 (as few checks as an adequate accuracy allows) these hours are not asked for; the lead can decide on the 38 blocks that are scored.
- **The night's trading leads and the direction formula: no.** They were found on the same days of the other exchange. They need days after 2026-10-12 (`forward_v1`).
- It opens NT-319 (2)(3), NT-382 (2), NT-396, NT-452 and NT-521, which waited for question B.

## Again

```bash
PY=C:/Users/Step/miniforge3/envs/nt/python; D=D:/Разобрать/nt/nt_binance_hist; E=runs/experiments/binance_history_v1
$PY -I $E/fetch.py get $D       # 2 minutes; keeps what is already there and whole
$PY -I $E/fetch.py build $D     # 30 s: every check, the two price files, gaps.csv, manifest.json
$PY -I $E/check.py $D D:/Разобрать/nt/nt_fwd_data D:/Разобрать/nt/nt_hyp_data/luck/prices.npz    # 10 s: out/check.json
PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 $PY $E/usable.py $D                                       # 12 s: out/usable.json
```
