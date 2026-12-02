# NT-336 bisection report (timing only, no verdict), night of 2026-12-02/03

Reference setup, bundled data, `--epochs 4 --no-baselines`, each commit's own defaults; value = median `sec_per_step` of epochs 2-4
(`metrics.jsonl`). Plan: `PLAN.md`. Driver `driver.py`, log `driver.log`, results `results.jsonl`, per-run samples `samples/`.
Pinned worktrees: `D:/Разобрать/nt/nt_exp_bisect336` (moved between probes), `D:/Разобрать/nt/nt_exp_nb336` (2fa04183, notebook scratch).

## Result in one paragraph
**The bisection did not isolate a commit.** The effect reproduces (anchors on a quiet machine: SLOW/FAST = 1.047). The slowdown is already
present at list position #6 (nt-106, first-parent merge of 2026-10-01) and the later probes show no further clear step: a plateau of about
+3.5 to +6% from #6 on. So the cause is among the first six candidates (#1 nt-037, #2 nt-104, #3 nt-108, #4 nt-101, #5 nt-097, #6 nt-106)
or in a base difference between d1f6fa9's line (the takeover line of 2026-10-03/04) and remediation/plan before the nt-099 merge (#13). No diff was
read to a conclusion. The machine was shared with other agents' CPU test suites for most of the night; that dominated the timing noise (+5 to +30% on loaded
runs), and the 2.75 GPU-hour stop came before #1 and #3 could be probed.

## 1 Anchors (quiet machine, system CPU 10-18%)
| run | commit | run id | median ep2-4 |
|---|---|---|---|
| A_F1 | d1f6fa9 | 20261202T172654Z-d1f6fa93-34f53647-A_F1 | 0.17081 |
| A_S1 | 63c72541 | 20261202T173036Z-63c72541-1dd21298-A_S1 | 0.17953 |
| A_F2 | d1f6fa9 | 20261202T173427Z-d1f6fa93-34f53647-A_F2 | 0.17198 |
| A_S2 | 63c72541 | 20261202T173811Z-63c72541-1dd21298-A_S2 | 0.17935 |

FAST mean 0.17140, SLOW mean 0.17944, **SLOW/FAST = 1.047** (at least 1.025: reproduced; it matches the 4.1% of nt323_speed round 2).

## 2 All timed runs
Flag = other-agent test processes present in more than half the post-epoch-1 samples, or spread over 2%, or mean system CPU over 30%.
Another agent's pytest was present in nearly every sample all night, so the "load frac" column is near 1.0 for most runs and does not discriminate; the system
CPU % and the spread do. My first load counter had a bug (it showed 0.0 for the B, C and D scans); the CPU % is the reliable column there.

| label | commit | run id | ep2 | ep3 | ep4 | median | spread % | cpu % | pytest/load frac | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| A_F1 | d1f6fa9 (FAST) | 20261202T172654Z-d1f6fa93-34f53647-A_F1 | 0.1708 | 0.1721 | 0.1708 | 0.1708 | 0.8 | 10 | 1.00 | FLAG |
| A_S1 | 63c72541 (SLOW) | 20261202T173036Z-63c72541-1dd21298-A_S1 | 0.1795 | 0.1804 | 0.1788 | 0.1795 | 0.9 | 12 | 1.00 | FLAG |
| A_F2 | d1f6fa9 (FAST) | 20261202T173427Z-d1f6fa93-34f53647-A_F2 | 0.1709 | 0.172 | 0.1731 | 0.1720 | 1.3 | 18 | 1.00 | FLAG |
| A_S2 | 63c72541 (SLOW) | 20261202T173811Z-63c72541-1dd21298-A_S2 | 0.179 | 0.1804 | 0.1794 | 0.1794 | 0.8 | 12 | 1.00 | FLAG |
| B_F1 | d1f6fa9 (FAST) | 20261202T174212Z-d1f6fa93-34f53647-B_F1 | 0.175 | 0.1756 | 0.1734 | 0.1750 | 1.3 | 20 | 0.00 | ok |
| P14_a | #14 feab7d8 nt-114 | 20261202T174601Z-feab7d87-65ee4ad4-P14_a | 0.1904 | 0.1959 | 0.1939 | 0.1939 | 2.8 | 40 | 0.00 | FLAG |
| P29_a | #29 b5127e3 nt-034 | 20261202T175021Z-b5127e35-b0096104-P29_a | 0.2099 | 0.1961 | 0.1963 | 0.1963 | 7.0 | 50 | 0.00 | FLAG |
| P43_a | #43 ea9fd5e nt-042 | 20261202T175518Z-ea9fd5ee-8a0ecc74-P43_a | 0.1798 | 0.1852 | 0.199 | 0.1852 | 10.3 | 34 | 0.00 | FLAG |
| P58_a | #58 abe61fe nt-289 | 20261202T175949Z-abe61fee-8a0ecc74-P58_a | 0.2033 | 0.23 | 0.2549 | 0.2300 | 22.4 | 50 | 0.00 | FLAG |
| C_F1 | d1f6fa9 (FAST) | 20261202T181612Z-d1f6fa93-34f53647-C_F1 | 0.226 | 0.2205 | 0.2062 | 0.2205 | 9.0 | 51 | 1.00 | FLAG |
| P14_c | #14 feab7d8 nt-114 | 20261202T182845Z-feab7d87-65ee4ad4-P14_c | 0.2142 | 0.2212 | 0.2188 | 0.2188 | 3.2 | 60 | 1.00 | FLAG |
| D_F1 | d1f6fa9 (FAST) | 20261202T184030Z-d1f6fa93-34f53647-D_F1 | 0.174 | 0.1795 | 0.184 | 0.1795 | 5.6 | 41 | 1.00 | FLAG |
| E_F1 | d1f6fa9 (FAST) | 20261202T190032Z-d1f6fa93-34f53647-E_F1 | 0.1716 | 0.172 | 0.1718 | 0.1718 | 0.2 | 23 | 1.00 | FLAG |
| P14_g | #14 feab7d8 nt-114 | 20261202T190536Z-feab7d87-65ee4ad4-P14_g | 0.1931 | 0.2156 | 0.2133 | 0.2133 | 10.6 | 52 | 1.00 | FLAG |
| P29_g | #29 b5127e3 nt-034 | 20261202T190957Z-b5127e35-b0096104-P29_g | 0.1795 | 0.1789 | 0.1788 | 0.1789 | 0.4 | 16 | 1.00 | FLAG |
| P43_g | #43 ea9fd5e nt-042 | 20261202T191400Z-ea9fd5ee-8a0ecc74-P43_g | 0.1809 | 0.1813 | 0.1802 | 0.1809 | 0.6 | 14 | 1.00 | FLAG |
| P58_g | #58 abe61fe nt-289 | 20261202T191804Z-abe61fee-8a0ecc74-P58_g | 0.1823 | 0.186 | 0.1823 | 0.1823 | 2.0 | 16 | 1.00 | FLAG |
| E_F2 | d1f6fa9 (FAST) | 20261202T192208Z-d1f6fa93-34f53647-E_F2 | 0.1751 | 0.1753 | 0.1738 | 0.1751 | 0.9 | 15 | 0.90 | FLAG |
| P14_h | #14 feab7d8 nt-114 | 20261202T192601Z-feab7d87-65ee4ad4-P14_h | 0.1905 | 0.1895 | 0.1871 | 0.1895 | 1.8 | 22 | 1.00 | FLAG |
| P29_h | #29 b5127e3 nt-034 | 20261202T193008Z-b5127e35-b0096104-P29_h | 0.1841 | 0.1842 | 0.1804 | 0.1841 | 2.1 | 20 | 0.78 | FLAG |
| P43_h | #43 ea9fd5e nt-042 | 20261202T193420Z-ea9fd5ee-8a0ecc74-P43_h | 0.1901 | 0.1939 | 0.1948 | 0.1939 | 2.4 | 39 | 1.00 | FLAG |
| P58_h | #58 abe61fe nt-289 | 20261202T194352Z-abe61fee-8a0ecc74-P58_h | 0.1878 | 0.1859 | 0.1799 | 0.1859 | 4.2 | 19 | 0.33 | FLAG |
| E_F3 | d1f6fa9 (FAST) | 20261202T194817Z-d1f6fa93-34f53647-E_F3 | 0.1835 | 0.185 | 0.1744 | 0.1835 | 5.8 | 29 | 0.56 | FLAG |
| G_F1 | d1f6fa9 (FAST) | 20261202T195756Z-d1f6fa93-34f53647-G_F1 | 0.1748 | 0.1878 | 0.178 | 0.1780 | 7.3 | 31 | 0.89 | FLAG |
| P12_a | #12 a24f52f nt-100 | 20261202T200211Z-a24f52fd-d1d9b985-P12_a | 0.194 | 0.1946 | 0.2266 | 0.1946 | 16.7 | 51 | 1.00 | FLAG |
| P6_a | #6 3299839 nt-106 | 20261202T201054Z-3299839a-b77751dd-P6_a | 0.1945 | 0.19 | 0.2052 | 0.1945 | 7.8 | 43 | 1.00 | FLAG |
| G_F2 | d1f6fa9 (FAST) | 20261202T201457Z-d1f6fa93-34f53647-G_F2 | 0.1805 | 0.1822 | 0.1859 | 0.1822 | 2.9 | 38 | 1.00 | FLAG |
| P12_b | #12 a24f52f nt-100 | 20261202T202328Z-a24f52fd-d1d9b985-P12_b | 0.1821 | 0.1816 | 0.1831 | 0.1821 | 0.8 | 15 | 0.00 | ok |
| P6_b | #6 3299839 nt-106 | 20261202T202626Z-3299839a-b77751dd-P6_b | 0.1823 | 0.1846 | 0.1824 | 0.1824 | 1.3 | 14 | 0.67 | FLAG |
| G_F3 | d1f6fa9 (FAST) | 20261202T202922Z-d1f6fa93-34f53647-G_F3 | 0.1807 | 0.1761 | 0.1733 | 0.1761 | 4.2 | 21 | 1.00 | FLAG |
| H_F1 | d1f6fa9 (FAST) | 20261202T204129Z-d1f6fa93-34f53647-H_F1 | 0.1729 | 0.1767 | 0.1756 | 0.1756 | 2.1 | 18 | 1.00 | FLAG |
| P12_c | #12 a24f52f nt-100 | 20261202T204527Z-a24f52fd-d1d9b985-P12_c | 0.2043 | 0.2084 | 0.2151 | 0.2084 | 5.2 | 52 | 1.00 | FLAG |
| H_F2 | d1f6fa9 (FAST) | 20261202T205031Z-d1f6fa93-34f53647-H_F2 | 0.1949 | 0.1825 | 0.1875 | 0.1875 | 6.6 | 38 | 1.00 | FLAG |
| P12_d | #12 a24f52f nt-100 | 20261202T205457Z-a24f52fd-d1d9b985-P12_d | 0.1931 | 0.1909 | 0.1996 | 0.1931 | 4.5 | 40 | 1.00 | FLAG |

## 3 Scan curve and bisect, read against the cleanest same-block pairs
Clean FAST runs (CPU 23% or less, spread under 2.5%): A_F1 .1708, A_F2 .1720, E_F1 .1718, E_F2 .1751, H_F1 .1756, G_F3 .1761. FAST drifts with load (.1708-.1761).
| probe | clean runs | ratio to the nearest FAST |
|---|---|---|
| #6 nt-106 (3299839) | P6_b .1824 | 1.036 (vs .1761) |
| #12 nt-100 (a24f52f) | P12_b .1821 | 1.034 (vs .1761) |
| #14 nt-114 (feab7d8) | P14_h .1895 (cpu 22, spread 1.8%); P14_a/c/g loaded | about 1.08, one run, discounted |
| #29 nt-034 (b5127e3) | P29_g .1789 (cpu 16); P29_h .1841 (cpu 20, spread 2.1%) | 1.041; 1.07 |
| #43 nt-042 (ea9fd5e) | P43_g .1809 (cpu 14); P43_h .1939 (cpu 39, flagged) | 1.053 |
| #58 nt-289 (abe61fe) | P58_g .1823 (cpu 16); P58_h .1859 (cpu 19, spread 3.3%) | 1.061; 1.06 |
| #72 = 63c72541 | A_S1 .1795, A_S2 .1794 (quiet block) | 1.047 |

Reading: no step between #6 and #72 stands out above the load noise; the curve is a plateau, not a ramp. #14, #43 and P58_h are above SLOW, but each rests
on one or two runs whose neighbours disagree; I do not read them as real steps. The step from FAST to the plateau lies in #1..#6 or in the base difference of the two
lines; closing it needs probes of #1 and #3 (not done).

## 4 Contention window and re-timed probes
- Other agents' CPU test suites (xdist workers, `training.preflight` census tests, the single 19 GB test): system CPU 34-60% from about 22:50 on 2026-12-02 with short
  gaps; the worst stretch was 00:01-01:50 (the lead's window), a lighter one 02:00-02:50. On the same commit the effect was up to +29% (C_F1 .2205 against .1718).
- Contaminated and not used in section 3 (kept in `results.jsonl` with flags): B_F1, P14_a, P29_a, P43_a, P58_a, C_F1, P14_c, D_F1, P14_g, P12_a, P6_a, G_F1, G_F2, P12_c, H_F2, P12_d, P43_h.
- Re-timed because repeats disagreed: every scan probe was timed a second time (the _g and _h rounds; _a, _c and _e were the discarded first attempts), #12 four times, #6 twice. Probes
  still resting on one clean run: #6, #12, #14.
- Crashes: P14_e died in epoch 2 with 0xC0000005 under load. B_F2 was killed by me. A stray second driver existed for about 5 minutes after a wrong kill (it only waited in its quiet gate,
  then ran P14_c alone); two training runs never overlapped.

## 5 Cause
Not isolated. Suspects from the interval only, unverified: NT-037 (per-run gradient health, #1), NT-097, NT-104 and NT-106 switches, or a base difference between the two lines
(d1f6fa9 sits on the takeover line, which lacks the 59 commits #1-#12). No code was changed.

## 6 Notebook gap (acceptance 3), 2fa04183, GPU shared with other agents' tests (system CPU 32-50% during these runs)
| run | what | epochs | median ep2+ s/step | per-epoch range | cpu % |
|---|---|---|---|---|---|
| NB1 | notebook 01 via execute.py (20 allowed, early stop at 11), run `nt_exp_nb336/runs/20261202T213019Z-2fa04183-09778eb4` | 11 | 0.2180 | .203-.241 | 40 |
| CLI1 | CLI `--epochs 11 --no-baselines` (stopped at 10) | 10 | 0.1994 | .193-.212 | 50 |
| CLI2 | same | 11 | 0.1854 | .182-.223 | 32 |

Only one notebook run fitted the budget. NB1/CLI1 = 1.093, NB1/CLI2 = 1.176, and CLI1 against CLI2 differ by 7.5% on identical code (load): **the gap is not measured to better than that**,
so this block neither confirms nor sizes the 4% notebook-over-CLI gap. What the code shows: the notebook trains in a background thread of the kernel process (`notebook/session.py`)
with a Keras callback that updates live widgets and a log handler each epoch, so the GIL and widget I/O are shared with the training step in one process; the CLI has neither. Epoch
count was equal. The monitor ran in both (epoch end). Not separated: callback vs thread vs load; it needs a quiet machine and a notebook with the dashboard off.

## 7 GPU time
Sum of run wall times in `results.jsonl` 143 min (35 rows incl. NB1), CLI1 and CLI2 about 15 min, killed or crashed partial runs about 4 min: about 2.75 GPU-h against 2.1 expected and the
3.0 cap; I stopped at the 2.75 line. Roughly 40% went on runs the load made unusable.

## 8 What went wrong
- Other agents' CPU suites for most of the night; a bug in my first load counter; the quiet gate (system CPU under 20%) gave up after its wait and let loaded runs through; a driver crash on
  an empty median; a stray second driver; a cp1251 read of a Cyrillic path (25 minutes wall, no GPU); one training crash (0xC0000005) under memory pressure.

## 9 For the backlog
1. Quiet-machine re-run (about 1 GPU-h): FAST, #1, #3, #6, #12, three repeats each, interleaved, to find the slowing merge inside #1..#6; then read its diff.
2. Notebook gap: 2 x notebook and 2 x CLI on a quiet machine, then a notebook with the dashboard disabled.
3. The experimenter harness needs a quiet gate that blocks; other sessions' suites cost as much CPU as the 4% effect.
