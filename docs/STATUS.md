# Status

_Rewritten at the end of every session by the `/handoff` skill. Last update: 2026-12-03 ~05:00 (the night of D-076)._

## Where things stand

- **Branch** `remediation/plan` (master untouched at 7002a71; D-054). **Working copy `D:/Разобрать/nt/neural_trade`**: the
  editable install points at the deleted `D:/nt` path, so every command sets `PYTHONPATH=<checkout>/src` (question A).
- **CI:** green on ddfd9be5 (run 46970116426). Before the night's last push, on 9846037b: fast suite 3766 passed after one
  evidence fix (`D:/Разобрать/nt/nt_qa/night_1203/fast_suite.log`), slow suite 79 passed (`slow_suite.log`), golden equal.
  - CI on 161c6b9b failed on two CI-only test issues, both fixed:
    - the panel-resume test raced a sweep that outran its 300 s wait (b539b0d1);
    - the NT-340 probe-value test compared Linux values with a Windows fixture (4ae1f974; NT-346).
  - CI on 4ae1f974 (run 47010990905) was still running at 07:00. **Next session, first:** check that run. If green,
    set NT-325, NT-328, NT-331, NT-309, NT-332 and NT-340 to done with that run id, and rebuild the hub (their features
    become «готово»).
- **Model quality** (unchanged tonight): the default network is the hygiene bundle (D-073, NT-323 done), level with HAR
  and a 13-feature logistic on the same bars, not above them. New: every report carries the honest yardsticks (NT-309):
  rv_gauss, HAR, contrarian, unmasked AUC, and the network-minus-baseline gaps with the report's own noise z. On four
  stored cells the network's variance head loses to rv_gauss (CRPS) and to HAR (Spearman gap -0.026 to -0.093, z -3 to
  -5; qa-deep recomputed them from raw bars).
- **Training safety (D-074):** NT-325 (the preflight: the effective config and a knob census before the first step,
  blocks by default, cold census about 23 s, cached 0.005 s), NT-327 (detectors) and NT-328 (live panel, notebook 10)
  are in. NT-326 and NT-329 are next.
- **Speed (D-018):** the reference step is 4.7% slower than on 2026-10-04 (0.1795 against 0.1714 s/step on a quiet
  machine). NT-336 narrowed it to the first six commits after d1f6fa9; nt-037 (per-step gradient health and the probe's
  `tf.cond`) is the first suspect by code. GPU cap reached: question G.
- **Known defects:** dollar units (NT-107); EWMA restarts at the window start; NT-322; `val_loss` flips 2 float32 ULP
  between processes (NT-337).
- **Data:** the long file is not Binance (NT-308, question B). Verdicts need 3 seeds per fold (D-070).

## Done this session (2026-12-02 22:20 to 2026-12-03 ~05:30, D-076; ultracode off)

- **Merged and pushed:**
  - NT-323 + NT-327 (CI 46952032251 green);
  - NT-332: the probe test now takes 116 s and 1.9 GB, against about 1,100 s and 19 GB;
  - NT-328: the live panel;
  - NT-331: the screen trains the default network; on the GPU it costs the same (ratio 0.998);
  - NT-309: the honest yardsticks;
  - NT-340: the gradient probe is one Jacobian, 1.7-2x the probe-off run and 2.8 GB, against over 8 GB before;
  - NT-325: the preflight.
- **Blocked:**
  - NT-335: `val_loss`'s float32 total flips per process. The lead's test rule (5952752c) judges it within 4 ULP; NT-337
    is filed.
  - NT-336: GPU cap.
- **Notebook routine:** 01, 04, 09 and 10 executed on run 20261202T223511Z-0d2047cd-dirty-09778eb4; `check.py` gives 61
  figures, all clean. The lead looked at notebook 10 and a sample of 04. Golden equal on the merged head (841a2fba).
- **The lead's error:** CPU-heavy suites ran in parallel with the NT-336 GPU timing and spoiled about 40% of its runs.
  RUNBOOK "GPU rules" and `experimenter.md` now require a quiet CPU for timing runs.
- **Filed:** NT-337 to NT-345 (follow-ups of tonight's QA). A note on D-026: the probe's cost was measured.
- **GPU:** NT-336 about 2.75 GPU-h (cap 3.0); the notebook routine about 8 min; the NT-331 timing about 17 min.
- **Agent ledger** (tokens; wall time):

  | item | implementer | QA rounds |
  |---|---|---|
  | NT-335 | Sonnet: 213k (2 h 28 min) and 166k (65 min), not fixed | - |
  | NT-336 | experimenter Sonnet: 214k (4.5 h), blocked | - |
  | NT-325 | Sonnet: 446k and 121k; Opus (round 2): 224k | qa-deep: 261k FAIL, 202k FAIL, 166k PASS |
  | NT-328 | Sonnet: 402k, 130k, 27k | qa-deep: 219k FAIL, 284k PASS |
  | NT-332 | Sonnet: 187k, 26k | qa Opus: 175k PASS (with the NT-335 rule) |
  | NT-309 | Sonnet: 237k, 41k | qa-deep: 247k FAIL (one import), 174k PASS |
  | NT-331 | Sonnet: 186k | qa Opus: 145k PASS |
  | NT-340 | Sonnet: 185k | qa Opus: 168k PASS |

  Earlier in the night: NT-323 re-QA 158k, NT-327 re-QA 128k, the D-018 speed experimenter 131k (about 71 GPU-min).

## In progress / blocked

- **NT-326 (contract part 2)** is implemented on `nt-326` (b2fa0809). qa-deep: FAIL on criterion 3 only.
  - Casimir and coherence are exempt from the gradient floor by name, so a dead Casimir passes.
  - A 4-horizon config is blocked falsely.
  - Repair round 1 is the next session's first implementer task (BACKLOG NT-326 lists every point). After a PASS:
    merge, then one slow suite (D-059).
- **Blocked:** NT-336 (question G) and NT-335 (the residual in-process weight gap is not reproduced with
  `DETERMINISTIC_GRU` on).
- **Waiting for CI** on the night's last push: NT-325, NT-328, NT-331, NT-309, NT-340 are merged with every criterion
  met. Each is set `done` when that run is green; if it is still red or running, the next session checks it first.
- **Pinned worktrees (keep):** `nt_exp_funnel_night`, `nt_exp_acc_seeds`, `nt_exp_acc_binance`, `nt_exp_acc_h`; merged
  branch worktrees `nt_305` to `nt_313`, `nt_323` to `nt_340`; NT-336's `nt_exp_bisect336` and `nt_exp_nb336`.
- **Not ours, left as they are:** untracked `runs/nt_l2_run.log` and `runs/screens_smoke_console.log`;
  `.claude/settings.json` (the owner's edit); `C:\Users\Step\AppData\Local\Programs\Git\tmp_edit.py`, a 1.5 KB scratch
  file an implementer left (the safety check refused the lead's delete; the owner may delete it).
- **Pull requests:** none open into `remediation/plan`. #1 and #8 into `master` are the owner's.

## Waiting for the owner (15 open)

- **G (new, 2026-12-03): GPU for NT-336.** The 4.7% slower step is narrowed to six commits, but 2.75 of the item's
  3.0 GPU-h are spent. Finishing it needs about 1.3 GPU-h more: a quiet re-run of d1f6fa9 and positions 1, 3, 6 and 12
  (three interleaved repeats each), plus the notebook-against-CLI gap.
  - (a) Approve, run in a quiet window with nothing else on the machine (recommended).
  - (b) First read the six diffs without the GPU, then probe only the suspects (about 0.5 GPU-h, still over the cap).
  - (c) Accept the 4.7% (D-018: the owner may accept a slower step).
- **D. Which architecture path** (page 6, sections 4.8 and 4.10): (a) staged with gates (recommended), (b) hygiene only,
  (c) a full rework.
- **F. What may the harness autopilot do on its own** (page 8): (a) stop and diagnose, (b) also roll back and lower the
  LR, at most twice per run (recommended), (c) also change the architecture in exploratory stages.
- **2026-11-28:** A, re-point the editable install (recommended yes); B, NT-308, download Binance 2017-08..2025-09
  (recommended).
- **Earlier (one line each):** desk Q1 VISION amendment, Q2 order, Q3 desk costs, Q5 security posture, Q6 chart spikes,
  Q7 scope v1 (2026-10-16); commit `.claude/settings.json` (D-061); NT-143 `permissions.deny`; NT-144 env security
  updates; NT-050 budget heads-up.
- **Not questions:** D-073 and D-074's readings are the lead's, and the owner may correct them.

## Next

1. **Implementer slot (training safety, D-074):** NT-326 repair round 1, then its re-QA (qa-deep); then NT-329 (the LR by
   measurement; it also edits `training/preflight.py`, so after NT-326). Then NT-334 (a per-run monitor switch), NT-338, NT-342 and NT-345
   (tonight's follow-ups), NT-322, NT-310, NT-107, NT-319, NT-320.
2. **Experimenter slot:** NT-333 (monitor thresholds v2 on hygiene runs with the probe on; NT-340 made the probe usable).
   NT-336 after question G, in a quiet window with no suites on the machine.
3. **Lead:** a code read of NT-336's six suspect diffs (no GPU) before any re-run.
